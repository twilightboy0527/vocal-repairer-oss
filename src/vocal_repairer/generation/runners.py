from __future__ import annotations

from abc import ABC, abstractmethod
from array import array
from dataclasses import dataclass
import os
from pathlib import Path
import stat
import time

from ..artifacts import sha256_bytes
from ..audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav
from .contracts import (
    AssetExecutionManifest,
    BundleApprovalScope,
    ExecutionManifest,
    FailureCode,
    GenerationFailure,
    MAX_GUIDE_BYTES,
    RunnerOutput,
    RunnerStage,
    StagingManifest,
    strict_json_loads,
)


FAKE_RUNNER_ID = "fake.v1"
FAKE_RUNNER_VERSION = "1.0.0"
STRICT_RUNNER_ID = "strict_rvc_preflight.v1"
STRICT_RUNNER_VERSION = "0.1.0-preflight"


def _is_reparse_point(path: Path) -> bool:
    try:
        attributes = path.lstat().st_file_attributes
    except AttributeError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _read_regular_file(path: Path, *, maximum_bytes: int, stage: RunnerStage) -> bytes:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise GenerationFailure(
            FailureCode.INPUT_ARTIFACT_MISSING,
            "required job input is missing",
            stage=stage,
        ) from exc
    if path.is_symlink() or _is_reparse_point(path) or not stat.S_ISREG(metadata.st_mode):
        raise GenerationFailure(
            FailureCode.INVALID_REQUEST,
            "job input must be a regular non-reparse file",
            stage=stage,
        )
    if getattr(metadata, "st_nlink", 1) != 1 or metadata.st_size <= 0 or metadata.st_size > maximum_bytes:
        raise GenerationFailure(
            FailureCode.INVALID_REQUEST,
            "job input size or link count is invalid",
            stage=stage,
        )
    with path.open("rb") as handle:
        payload = handle.read(maximum_bytes + 1)
    if len(payload) != metadata.st_size or len(payload) > maximum_bytes:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "job input changed while reading", stage=stage)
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


@dataclass(frozen=True, slots=True)
class RunnerContext:
    job_directory: Path
    manifest: ExecutionManifest
    staging_manifest: StagingManifest
    asset_manifest: AssetExecutionManifest

    @property
    def content_path(self) -> Path:
        return self.job_directory / "input" / "content.wav"

    @property
    def output_path(self) -> Path:
        return self.job_directory / "staging" / "candidate.wav"


class RepairRunner(ABC):
    runner_id: str
    runner_version: str

    @abstractmethod
    def prepare(self, context: RunnerContext) -> None: ...

    @abstractmethod
    def preflight(self, context: RunnerContext) -> None: ...

    @abstractmethod
    def execute(self, context: RunnerContext) -> RunnerOutput: ...

    @abstractmethod
    def verify(self, context: RunnerContext, result: RunnerOutput) -> RunnerOutput: ...

    @abstractmethod
    def publish(self, context: RunnerContext, result: RunnerOutput) -> RunnerOutput: ...


def _verify_static_bindings(context: RunnerContext, runner_id: str) -> None:
    manifest = context.manifest
    if manifest.runner_id != runner_id:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest targets another runner")
    if manifest.staging_manifest_sha256 != context.staging_manifest.sha256():
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging manifest hash mismatch")
    if manifest.asset_execution_manifest_sha256 != context.asset_manifest.sha256():
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset execution manifest hash mismatch")
    if (
        context.staging_manifest.project_sample_rate != manifest.canonical_sample_rate
        or context.staging_manifest.project_render_span != manifest.render_span
        or context.staging_manifest.mapped_source_span != manifest.guide_crop_span
    ):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging manifest targets another render window")
    if (
        context.asset_manifest.model_bundle_id != manifest.model_bundle.bundle_id
        or context.asset_manifest.bundle_descriptor_sha256 != manifest.model_bundle.descriptor_sha256
        or context.asset_manifest.runtime_profile_sha256 != manifest.model_bundle.runtime_profile_sha256
        or context.asset_manifest.approval_snapshot_sha256 != manifest.bundle_approval.sha256()
    ):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset manifest targets another bundle")
    if tuple(sorted(context.asset_manifest.components, key=lambda item: item.logical_name)) != tuple(
        sorted(manifest.model_bundle.asset_hashes, key=lambda item: item.logical_name)
    ):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset component bindings differ")


def _verify_staged_content(context: RunnerContext) -> bytes:
    staged = context.staging_manifest.staged_artifact
    payload = _read_regular_file(
        context.content_path,
        maximum_bytes=MAX_GUIDE_BYTES,
        stage=RunnerStage.PREPARE,
    )
    if len(payload) != staged.byte_size or sha256_bytes(payload) != staged.sha256:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "staged content hash mismatch")
    try:
        audio = decode_pcm16_wav(payload)
    except Exception as exc:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "staged content is not PCM16 WAV") from exc
    if (
        audio.sample_rate != staged.sample_rate
        or audio.channels != 1
        or audio.frame_count != staged.sample_count
    ):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "staged content format mismatch")
    return payload


def _preflight_common(context: RunnerContext) -> None:
    manifest = context.manifest
    approval = manifest.bundle_approval
    if approval.approval_scope == BundleApprovalScope.DENIED or approval.approved_by != "user":
        raise GenerationFailure(
            FailureCode.BUNDLE_NOT_APPROVED,
            "model bundle is not approved for this operation",
            stage=RunnerStage.PREFLIGHT,
        )
    evidence = manifest.runtime_evidence
    if not evidence.runtime_exists or not evidence.required_packages_present:
        raise GenerationFailure(
            FailureCode.RUNTIME_NOT_READY,
            "declared runtime preflight evidence is incomplete",
            stage=RunnerStage.PREFLIGHT,
        )
    required_assets = {item.logical_name for item in manifest.model_bundle.asset_hashes}
    declared_assets = set(evidence.declared_asset_names)
    if required_assets != declared_assets:
        missing = required_assets - declared_assets
        unexpected = declared_assets - required_assets
        raise GenerationFailure(
            FailureCode.ASSET_MISSING,
            "runtime asset declarations do not exactly close the Model Bundle",
            stage=RunnerStage.PREFLIGHT,
            details={
                "missing_roles": ",".join(sorted(missing)),
                "unexpected_roles": ",".join(sorted(unexpected)),
            },
        )
    requested = manifest.execution_policy.requested_device
    if requested not in evidence.available_devices:
        raise GenerationFailure(
            FailureCode.DEVICE_UNAVAILABLE,
            "the exact requested device is unavailable; fallback is forbidden",
            stage=RunnerStage.PREFLIGHT,
            details={"requested_device": requested},
        )


def _fake_parameters(context: RunnerContext) -> dict[str, object]:
    parameters = strict_json_loads(context.manifest.runner_parameters_json, field="Fake Runner parameters")
    allowed = {"mode", "sleep_milliseconds", "output_mode", "transform_profile"}
    if not isinstance(parameters, dict) or set(parameters) - allowed:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "Fake Runner parameters contain unknown fields")
    mode = parameters.get("mode", "success")
    sleep_ms = parameters.get("sleep_milliseconds", 0)
    output_mode = parameters.get("output_mode", "valid")
    profile = parameters.get("transform_profile", "gain_v1")
    if mode not in {"success", "failure", "crash", "sleep"}:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "Fake Runner mode is invalid")
    if not isinstance(sleep_ms, int) or isinstance(sleep_ms, bool) or not 0 <= sleep_ms <= 60_000:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "Fake Runner sleep is invalid")
    if output_mode not in {"valid", "corrupt", "wrong_rate", "stereo", "wrong_length", "hash_mismatch"}:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "Fake Runner output mode is invalid")
    if profile != "gain_v1":
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "Fake Runner transform profile is invalid")
    return {
        "mode": mode,
        "sleep_milliseconds": sleep_ms,
        "output_mode": output_mode,
        "transform_profile": profile,
    }


class FakeRunner(RepairRunner):
    runner_id = FAKE_RUNNER_ID
    runner_version = FAKE_RUNNER_VERSION

    def prepare(self, context: RunnerContext) -> None:
        _verify_static_bindings(context, self.runner_id)
        _verify_staged_content(context)
        _fake_parameters(context)

    def preflight(self, context: RunnerContext) -> None:
        _preflight_common(context)
        if (
            context.manifest.bundle_approval.approval_scope != BundleApprovalScope.FAKE_EXECUTION
            or context.manifest.requested_device != "fake"
        ):
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "Fake Runner requires explicit fake-execution approval and fake device",
                stage=RunnerStage.PREFLIGHT,
            )

    def execute(self, context: RunnerContext) -> RunnerOutput:
        parameters = _fake_parameters(context)
        mode = parameters["mode"]
        if mode == "failure":
            raise GenerationFailure(
                FailureCode.RUNNER_CRASH,
                "Fake Runner emitted its requested controlled failure",
                stage=RunnerStage.EXECUTE,
            )
        if mode == "crash":
            os._exit(86)
        if mode == "sleep":
            time.sleep(int(parameters["sleep_milliseconds"]) / 1000)

        source = decode_pcm16_wav(_verify_staged_content(context))
        numerator = 6 + int(context.manifest.candidate_basis_sha256[0], 16) % 4
        transformed = array("h")
        for sample in source.samples:
            sign = -1 if sample < 0 else 1
            transformed.append(sign * ((abs(sample) * numerator + 5) // 10))
        candidate = PCM16Audio(source.sample_rate, 1, transformed)

        output_mode = parameters["output_mode"]
        if output_mode == "corrupt":
            payload = b"not-a-wave-file"
        elif output_mode == "wrong_rate":
            candidate.sample_rate = 44_100 if source.sample_rate == 48_000 else 48_000
            payload = encode_pcm16_wav(candidate)
        elif output_mode == "stereo":
            stereo = array("h")
            for sample in candidate.samples:
                stereo.extend((sample, sample))
            payload = encode_pcm16_wav(PCM16Audio(source.sample_rate, 2, stereo))
        elif output_mode == "wrong_length":
            shortened = array("h", candidate.samples[:-1])
            payload = encode_pcm16_wav(PCM16Audio(source.sample_rate, 1, shortened))
        else:
            payload = encode_pcm16_wav(candidate)

        part = context.output_path.with_suffix(".wav.part")
        _write_exclusive(part, payload)
        os.replace(part, context.output_path)
        digest = sha256_bytes(payload)
        if output_mode == "hash_mismatch":
            digest = "0" * 64
        try:
            decoded = decode_pcm16_wav(payload)
            sample_rate = decoded.sample_rate
            channels = decoded.channels
            sample_count = decoded.frame_count
        except Exception:
            sample_rate = context.manifest.canonical_sample_rate
            channels = 1
            sample_count = context.manifest.render_span.length
        return RunnerOutput(
            relative_path="staging/candidate.wav",
            sha256=digest,
            byte_size=len(payload),
            sample_rate=sample_rate,
            channels=channels,
            sample_count=sample_count,
        )

    def verify(self, context: RunnerContext, result: RunnerOutput) -> RunnerOutput:
        if result.relative_path != "staging/candidate.wav":
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "Fake Runner returned an unexpected path", stage=RunnerStage.VERIFY)
        payload = _read_regular_file(
            context.output_path,
            maximum_bytes=MAX_GUIDE_BYTES,
            stage=RunnerStage.VERIFY,
        )
        if sha256_bytes(payload) != result.sha256 or len(payload) != result.byte_size:
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "Fake Runner output hash mismatch", stage=RunnerStage.VERIFY)
        try:
            audio = decode_pcm16_wav(payload)
        except Exception as exc:
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "Fake Runner output is not PCM16 WAV", stage=RunnerStage.VERIFY) from exc
        if (
            audio.sample_rate != context.manifest.canonical_sample_rate
            or audio.channels != 1
            or audio.frame_count != context.manifest.render_span.length
            or result.sample_rate != audio.sample_rate
            or result.channels != audio.channels
            or result.sample_count != audio.frame_count
        ):
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "Fake Runner output format is invalid", stage=RunnerStage.VERIFY)
        return result

    def publish(self, context: RunnerContext, result: RunnerOutput) -> RunnerOutput:
        # Runner publish only closes the job-local staging contract. Project/Candidate
        # publication remains a trusted host responsibility.
        if result.relative_path != "staging/candidate.wav":
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "Fake Runner staging result is invalid", stage=RunnerStage.PUBLISH)
        return result


class StrictRvcPreflightRunner(RepairRunner):
    runner_id = STRICT_RUNNER_ID
    runner_version = STRICT_RUNNER_VERSION

    def prepare(self, context: RunnerContext) -> None:
        _verify_static_bindings(context, self.runner_id)
        _verify_staged_content(context)
        parameters = strict_json_loads(context.manifest.runner_parameters_json, field="Strict Runner parameters")
        if parameters != {}:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Strict Runner parameters are closed in Phase 2-A.4")

    def preflight(self, context: RunnerContext) -> None:
        _preflight_common(context)
        if context.manifest.bundle_approval.approval_scope != BundleApprovalScope.PREFLIGHT_ONLY:
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "Strict RVC is approved for preflight only",
                stage=RunnerStage.PREFLIGHT,
            )
        if not context.manifest.requested_device.startswith("cuda:"):
            raise GenerationFailure(
                FailureCode.DEVICE_UNAVAILABLE,
                "Strict RVC requires an explicit CUDA device",
                stage=RunnerStage.PREFLIGHT,
            )

    def execute(self, context: RunnerContext) -> RunnerOutput:
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "RVC checkpoint loading is denied in Phase 2-A.4",
            stage=RunnerStage.EXECUTE,
        )

    def verify(self, context: RunnerContext, result: RunnerOutput) -> RunnerOutput:
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "Strict RVC has no executable output in Phase 2-A.4",
            stage=RunnerStage.VERIFY,
        )

    def publish(self, context: RunnerContext, result: RunnerOutput) -> RunnerOutput:
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "Strict RVC has no publishable output in Phase 2-A.4",
            stage=RunnerStage.PUBLISH,
        )


_RUNNER_REGISTRY: dict[str, type[RepairRunner]] = {
    FAKE_RUNNER_ID: FakeRunner,
    STRICT_RUNNER_ID: StrictRvcPreflightRunner,
}


def create_runner(runner_id: str) -> RepairRunner:
    runner_type = _RUNNER_REGISTRY.get(runner_id)
    if runner_type is None:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "runner_id is not allowlisted")
    return runner_type()
