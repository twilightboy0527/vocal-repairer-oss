from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import stat
import sys
import time

from ..domain import utc_now
from .contracts import (
    AssetExecutionManifest,
    ExecutionEnvelope,
    ExecutionManifest,
    FailureCode,
    GenerationFailure,
    GenerationFailureRecord,
    JobOperation,
    RunnerStage,
    StagingManifest,
    WORKER_PROTOCOL_VERSION,
    WorkerEnvelope,
    canonical_json_bytes,
)


MAX_CONTROL_FILE_BYTES = 2 * 1024 * 1024
_FORBIDDEN_MODEL_SUFFIXES = {".pth", ".pt", ".ckpt", ".safetensors", ".onnx", ".index"}


def _install_phase2a4_audit_guard() -> None:
    forbidden_import_roots = {
        "torch",
        "faiss",
        "onnxruntime",
        "huggingface_hub",
        "applio",
    }

    def guard(event: str, args: tuple[object, ...]) -> None:
        if event.startswith("socket.") or event in {
            "subprocess.Popen",
            "os.system",
            "os.posix_spawn",
            "os.spawn",
        }:
            raise PermissionError("Phase 2-A.4 worker policy denies network and child process access")
        if event == "import" and args and isinstance(args[0], str):
            root = args[0].split(".", 1)[0].lower()
            if root in forbidden_import_roots:
                raise PermissionError("Phase 2-A.4 worker policy denies model runtime imports")
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            candidate = os.fsdecode(args[0]).lower()
            if any(candidate.endswith(suffix) for suffix in _FORBIDDEN_MODEL_SUFFIXES):
                raise PermissionError("Phase 2-A.4 worker policy denies model asset access")

    sys.addaudithook(guard)


def _read_bounded(path: Path) -> bytes:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "worker control file is missing") from exc
    attributes = getattr(metadata, "st_file_attributes", 0)
    if (
        path.is_symlink()
        or bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
        or (hasattr(os.path, "isjunction") and os.path.isjunction(path))
        or not stat.S_ISREG(metadata.st_mode)
        or getattr(metadata, "st_nlink", 1) != 1
        or metadata.st_size <= 0
        or metadata.st_size > MAX_CONTROL_FILE_BYTES
    ):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "worker control file has an invalid size")
    payload = path.read_bytes()
    if len(payload) != metadata.st_size:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "worker control file changed while reading")
    return payload


def _write_exclusive(path: Path, payload: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _write_result(job_directory: Path, envelope: WorkerEnvelope) -> None:
    target = job_directory / "worker-result.json"
    temporary = job_directory / "worker-result.json.part"
    _write_exclusive(temporary, canonical_json_bytes(envelope.to_dict()))
    os.replace(temporary, target)


def _load_protocol(
    job_directory: Path,
    expected_execution_sha256: str,
) -> tuple[ExecutionEnvelope, ExecutionManifest, StagingManifest, AssetExecutionManifest]:
    envelope_bytes = _read_bounded(job_directory / "execution-envelope.json")
    actual_execution_hash = sha256(envelope_bytes).hexdigest().upper()
    if actual_execution_hash != expected_execution_sha256:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution envelope launch hash mismatch")
    execution = ExecutionEnvelope.from_json_bytes(envelope_bytes)
    if execution.sha256() != expected_execution_sha256 or execution.job_id != job_directory.name:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution envelope identity mismatch")

    launch_bytes = _read_bounded(job_directory / "launch-manifest.json")
    staging_bytes = _read_bounded(job_directory / "staging-manifest.json")
    asset_bytes = _read_bounded(job_directory / "asset-execution-manifest.json")
    if sha256(launch_bytes).hexdigest().upper() != execution.launch_manifest_sha256:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "launch manifest hash mismatch")
    if sha256(staging_bytes).hexdigest().upper() != execution.staging_manifest_sha256:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging manifest hash mismatch")
    if sha256(asset_bytes).hexdigest().upper() != execution.asset_execution_manifest_sha256:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset execution manifest hash mismatch")

    manifest = ExecutionManifest.from_json_bytes(launch_bytes)
    staging = StagingManifest.from_json_bytes(staging_bytes)
    assets = AssetExecutionManifest.from_json_bytes(asset_bytes)
    if (
        manifest.job_id != execution.job_id
        or manifest.generation_spec_sha256 != execution.generation_spec_sha256
        or manifest.request_manifest_sha256 != execution.request_manifest_sha256
        or manifest.staging_manifest_sha256 != execution.staging_manifest_sha256
        or manifest.asset_execution_manifest_sha256 != execution.asset_execution_manifest_sha256
        or manifest.runner_id != execution.runner_id
    ):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution protocol bindings are inconsistent")
    return execution, manifest, staging, assets


def _wait_for_start(job_directory: Path, timeout_seconds: float) -> None:
    deadline = time.monotonic() + min(timeout_seconds, 60.0)
    start = job_directory / "control" / "start.signal"
    cancel = job_directory / "control" / "cancel.signal"
    while time.monotonic() < deadline:
        if cancel.exists():
            raise GenerationFailure(
                FailureCode.RUNNER_CANCELLED,
                "worker cancelled before start",
                stage=RunnerStage.PROCESS,
            )
        if start.exists():
            return
        time.sleep(0.01)
    raise GenerationFailure(
        FailureCode.RUNNER_TIMEOUT,
        "worker did not receive its start signal",
        stage=RunnerStage.PROCESS,
        retryable=True,
    )


def run_worker(job_directory: Path, expected_execution_sha256: str) -> int:
    _install_phase2a4_audit_guard()
    started_at = utc_now()
    execution: ExecutionEnvelope | None = None
    manifest: ExecutionManifest | None = None
    runner_id = "unknown"
    runner_version = "unknown"
    try:
        execution, manifest, staging, assets = _load_protocol(job_directory, expected_execution_sha256)
        runner_id = execution.runner_id
        runner_version = execution.runner_version
        _write_exclusive(job_directory / "control" / "ready.signal", b"ready\n")
        _wait_for_start(job_directory, manifest.timeout_seconds)

        # Runner modules are imported only after the parent has completed process
        # containment and released the explicit GO signal.
        from .runners import RunnerContext, create_runner

        runner = create_runner(runner_id)
        if runner.runner_version != runner_version:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runner version differs from the envelope")
        context = RunnerContext(job_directory, manifest, staging, assets)
        runner.prepare(context)
        runner.preflight(context)
        if manifest.operation == JobOperation.PREFLIGHT:
            result = WorkerEnvelope(
                protocol_version=WORKER_PROTOCOL_VERSION,
                job_id=manifest.job_id,
                runner_id=runner_id,
                runner_version=runner_version,
                execution_envelope_sha256=expected_execution_sha256,
                status="preflight_passed",
                started_at=started_at,
                finished_at=utc_now(),
            )
            _write_result(job_directory, result)
            return 0

        output = runner.execute(context)
        output = runner.verify(context, output)
        output = runner.publish(context, output)

        # Immutable launch inputs are checked once more before the worker reports
        # success. The parent repeats these checks after process reaping.
        _load_protocol(job_directory, expected_execution_sha256)
        result = WorkerEnvelope(
            protocol_version=WORKER_PROTOCOL_VERSION,
            job_id=manifest.job_id,
            runner_id=runner_id,
            runner_version=runner_version,
            execution_envelope_sha256=expected_execution_sha256,
            status="succeeded",
            started_at=started_at,
            finished_at=utc_now(),
            output=output,
        )
        _write_result(job_directory, result)
        return 0
    except GenerationFailure as exc:
        if execution is not None and manifest is not None:
            result = WorkerEnvelope(
                protocol_version=WORKER_PROTOCOL_VERSION,
                job_id=manifest.job_id,
                runner_id=runner_id,
                runner_version=runner_version,
                execution_envelope_sha256=expected_execution_sha256,
                status="failed",
                started_at=started_at,
                finished_at=utc_now(),
                failure=exc.record,
            )
            _write_result(job_directory, result)
        print(f"worker failed with {exc.code.value}", file=sys.stderr, flush=True)
        return 20
    except BaseException as exc:
        if execution is not None and manifest is not None:
            failure = GenerationFailureRecord(
                FailureCode.RUNNER_CRASH,
                RunnerStage.PROCESS,
                f"worker stopped with {type(exc).__name__}",
            )
            result = WorkerEnvelope(
                protocol_version=WORKER_PROTOCOL_VERSION,
                job_id=manifest.job_id,
                runner_id=runner_id,
                runner_version=runner_version,
                execution_envelope_sha256=expected_execution_sha256,
                status="failed",
                started_at=started_at,
                finished_at=utc_now(),
                failure=failure,
            )
            try:
                _write_result(job_directory, result)
            except BaseException:
                pass
        print(f"worker crashed with {type(exc).__name__}", file=sys.stderr, flush=True)
        return 21


def main() -> int:
    if len(sys.argv) != 3:
        return 64
    job_directory = Path(sys.argv[1]).resolve()
    expected_hash = sys.argv[2]
    if not job_directory.is_dir():
        return 64
    return run_worker(job_directory, expected_hash)


if __name__ == "__main__":
    raise SystemExit(main())
