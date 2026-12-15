"""Standalone stdlib-only Phase 2-A.10 fake consumer.

Executed by exact path with ``python -I -S -B``. It deliberately has no
package, model-runtime, checkpoint, CUDA, or inference imports.
"""

from __future__ import annotations

from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import socket
import stat
import sys
import time
import wave


MAX_CONTROL_BYTES = 2 * 1024 * 1024
NETWORK_ISOLATION = "PARTIAL_BLOCKED"
NETWORK_BLOCKER = "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"
MANIFEST_SCHEMA = "vocal-repairer.secure-fake-preload/1.0"
EVIDENCE_SCHEMA = "vocal-repairer.secure-fake-consumption/1.0"
WORKER_MODULE = "vocal_repairer.generation.secure_fake_worker"
FORBIDDEN_MODEL_SUFFIXES = {".pth", ".pt", ".ckpt", ".safetensors", ".onnx", ".index"}
MODES = {"success", "crash", "sleep", "partial_output", "network_violation", "wrong_asset"}


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _parse_canonical(payload: bytes) -> dict[str, object]:
    value = json.loads(payload.decode("utf-8"), object_pairs_hook=_reject_duplicate_pairs)
    if not isinstance(value, dict) or _canonical_bytes(value) != payload:
        raise ValueError("non-canonical JSON object")
    return value


def _digest(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789ABCDEF" for character in value
    )


def _is_reparse(path: Path, metadata: os.stat_result) -> bool:
    return (
        path.is_symlink()
        or bool(
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
        or (hasattr(os.path, "isjunction") and os.path.isjunction(path))
    )


def _qualified_directory(path: Path) -> Path:
    metadata = path.lstat()
    if _is_reparse(path, metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise ValueError("worker input root must be a non-reparse directory")
    return path.resolve(strict=True)


def _read_regular_single_link(path: Path, *, limit: int = MAX_CONTROL_BYTES) -> bytes:
    metadata = path.lstat()
    if (
        _is_reparse(path, metadata)
        or not stat.S_ISREG(metadata.st_mode)
        or getattr(metadata, "st_nlink", 1) != 1
        or metadata.st_size <= 0
        or metadata.st_size > limit
    ):
        raise ValueError("worker input artifact is invalid")
    payload = path.read_bytes()
    if len(payload) != metadata.st_size:
        raise ValueError("worker input artifact changed while reading")
    return payload


def _portable_file(root: Path, value: object, suffix: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("worker artifact path is invalid")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or len(relative.parts) < 2
        or any(part in {"", ".", ".."} for part in relative.parts)
        or relative.suffix.lower() != suffix
    ):
        raise ValueError("worker artifact path escapes the input root")
    resolved = (root / Path(*relative.parts)).resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _install_audit_guard() -> None:
    forbidden_imports = {"torch", "faiss", "onnxruntime", "huggingface_hub", "applio"}

    def guard(event: str, args: tuple[object, ...]) -> None:
        if event.startswith("socket.") or event in {
            "subprocess.Popen",
            "os.system",
            "os.posix_spawn",
            "os.spawn",
        }:
            raise PermissionError("secure fake audit policy denied network/child-process access")
        if event == "import" and args and isinstance(args[0], str):
            if args[0].split(".", 1)[0].lower() in forbidden_imports:
                raise PermissionError("secure fake audit policy denied a model-runtime import")
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            if Path(os.fsdecode(args[0])).suffix.lower() in FORBIDDEN_MODEL_SUFFIXES:
                raise PermissionError("secure fake audit policy denied model-asset access")

    sys.addaudithook(guard)


def _native_identity(native_handle: int) -> tuple[int, str]:
    if sys.platform != "win32":
        raise ValueError("native identity requires Windows")
    import ctypes
    from ctypes import wintypes

    class FileId128(ctypes.Structure):
        _fields_ = (("identifier", ctypes.c_ubyte * 16),)

    class FileIdInfo(ctypes.Structure):
        _fields_ = (
            ("volume_serial_number", ctypes.c_ulonglong),
            ("file_id", FileId128),
        )

    query = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    query.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    query.restype = wintypes.BOOL
    info = FileIdInfo()
    if not query(native_handle, 18, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error(), "GetFileInformationByHandleEx failed")
    return int(info.volume_serial_number), bytes(info.file_id.identifier).hex().upper()


def _consume_inherited_handle(native_handle: int) -> tuple[bytes, int, str]:
    if sys.platform != "win32" or native_handle <= 0:
        raise ValueError("worker requires one inherited Windows handle")
    import msvcrt

    volume, file_id = _native_identity(native_handle)
    descriptor = msvcrt.open_osfhandle(
        native_handle,
        os.O_RDONLY | getattr(os, "O_BINARY", 0),
    )
    with os.fdopen(descriptor, "rb") as handle:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode) or getattr(metadata, "st_nlink", 1) != 1:
            raise ValueError("inherited asset is not a single-link regular file")
        payload = handle.read()
    return payload, volume, file_id


def _validate_wav(payload: bytes, request: dict[str, object]) -> None:
    span = request.get("render_span")
    if not isinstance(span, dict):
        raise ValueError("external-F0 render span is invalid")
    start = span.get("start_sample")
    end = span.get("end_sample")
    if not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int) or isinstance(end, bool):
        raise ValueError("external-F0 render span is invalid")
    with wave.open(io.BytesIO(payload), "rb") as reader:
        if (
            reader.getnchannels() != 1
            or reader.getsampwidth() != 2
            or reader.getframerate() != request.get("sample_rate")
            or reader.getnframes() != end - start
            or reader.getcomptype() != "NONE"
        ):
            raise ValueError("Guide WAV does not match external-F0 sample time")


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


def run_worker(input_root: Path, native_handle: int, expected_manifest_sha256: str, mode: str) -> int:
    root = _qualified_directory(input_root)
    _install_audit_guard()

    manifest_payload = _read_regular_single_link(root / "preload-manifest.json")
    manifest = _parse_canonical(manifest_payload)
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or _digest(manifest_payload) != expected_manifest_sha256
        or manifest.get("worker_mode") != mode
        or manifest.get("network_isolation") != NETWORK_ISOLATION
        or manifest.get("blocker") != NETWORK_BLOCKER
        or manifest.get("checkpoint_loading_permitted") is not False
        or manifest.get("production_approved") is not False
        or manifest.get("load_authority") != "DENIED"
    ):
        raise ValueError("preload manifest gate or identity mismatch")
    for name, value in manifest.items():
        if name.endswith("_sha256") and not _valid_sha256(value):
            raise ValueError("preload manifest contains an invalid SHA-256")

    executable_sha256 = _digest(Path(sys.executable).resolve(strict=True).read_bytes())
    worker_sha256 = _digest(Path(__file__).resolve(strict=True).read_bytes())
    if (
        executable_sha256 != manifest.get("python_executable_sha256")
        or worker_sha256 != manifest.get("worker_module_sha256")
    ):
        raise ValueError("worker runtime identity mismatch")

    runtime_payload = _read_regular_single_link(root / "runtime-manifest.json")
    bundle_payload = _read_regular_single_link(root / "model-bundle.json")
    request_payload = _read_regular_single_link(root / "external-f0-request.json")
    plan_payload = _read_regular_single_link(root / "external-f0-plan.json")
    runtime = _parse_canonical(runtime_payload)
    _parse_canonical(bundle_payload)
    request = _parse_canonical(request_payload)
    _parse_canonical(plan_payload)
    if (
        runtime.get("python_executable_sha256") != executable_sha256
        or runtime.get("worker_module") != WORKER_MODULE
        or runtime.get("worker_module_sha256") != worker_sha256
    ):
        raise ValueError("runtime manifest entrypoint mismatch")

    paths = request.get("paths")
    controls = request.get("control_artifacts")
    if not isinstance(paths, dict) or not isinstance(controls, dict):
        raise ValueError("external-F0 request artifact map is invalid")
    guide_payload = _read_regular_single_link(_portable_file(root, paths.get("guide_wav"), ".wav"))
    f0_payload = _read_regular_single_link(_portable_file(root, paths.get("f0"), ".f32le"))
    vuv_payload = _read_regular_single_link(_portable_file(root, paths.get("vuv"), ".u8"))
    rms_payload = _read_regular_single_link(_portable_file(root, paths.get("rms"), ".f32le"))
    output_value = paths.get("output_wav")
    if not isinstance(output_value, str):
        raise ValueError("external-F0 output path is invalid")
    output_relative = PurePosixPath(output_value)
    if output_relative.is_absolute() or ".." in output_relative.parts:
        raise ValueError("external-F0 output path is invalid")
    if (root / Path(*output_relative.parts)).exists():
        raise ValueError("external-F0 output pre-exists")

    observed = {
        "runtime_manifest_sha256": _digest(runtime_payload),
        "model_bundle_manifest_sha256": _digest(bundle_payload),
        "external_f0_request_sha256": _digest(request_payload),
        "external_f0_plan_sha256": _digest(plan_payload),
        "guide_audio_sha256": _digest(guide_payload),
        "f0_payload_sha256": _digest(f0_payload),
        "vuv_payload_sha256": _digest(vuv_payload),
        "rms_payload_sha256": _digest(rms_payload),
    }
    if any(manifest.get(name) != value for name, value in observed.items()):
        raise ValueError("staged secure fake input hash mismatch")
    if request.get("guide_audio_sha256") != observed["guide_audio_sha256"]:
        raise ValueError("external-F0 request Guide hash mismatch")
    for kind, payload in (("f0", f0_payload), ("vuv", vuv_payload), ("rms", rms_payload)):
        envelope = controls.get(kind)
        reference = envelope.get("reference") if isinstance(envelope, dict) else None
        if (
            not isinstance(reference, dict)
            or reference.get("sha256_digest") != _digest(payload)
            or reference.get("byte_size") != len(payload)
        ):
            raise ValueError("external-F0 control reference mismatch")
    _validate_wav(guide_payload, request)

    asset_payload, volume, file_id = _consume_inherited_handle(native_handle)
    if (
        _digest(asset_payload) != manifest.get("synthetic_asset_sha256")
        or len(asset_payload) != manifest.get("synthetic_asset_byte_size")
        or volume != manifest.get("native_volume_serial_number")
        or file_id != manifest.get("native_file_id_128_hex")
    ):
        raise ValueError("inherited synthetic asset identity mismatch")

    if mode == "crash":
        os._exit(97)
    if mode == "sleep":
        time.sleep(60)
    if mode == "partial_output":
        _write_exclusive(root.parent / "consumption-evidence.json", b"{")
        return 0

    network_attempt_detected = False
    if mode == "network_violation":
        try:
            socket.socket()
        except PermissionError:
            network_attempt_detected = True
        else:
            network_attempt_detected = True

    evidence = {
        "schema_version": EVIDENCE_SCHEMA,
        "preload_manifest_sha256": expected_manifest_sha256,
        "job_id": manifest["job_id"],
        "worker_process_id": os.getpid(),
        "consumed_asset_sha256": "0" * 64 if mode == "wrong_asset" else _digest(asset_payload),
        "consumed_asset_byte_size": len(asset_payload),
        "native_volume_serial_number": volume,
        "native_file_id_128_hex": file_id,
        **observed,
        "python_executable_sha256": executable_sha256,
        "worker_module_sha256": worker_sha256,
        "network_attempt_detected": network_attempt_detected,
        "network_isolation": NETWORK_ISOLATION,
        "blocker": NETWORK_BLOCKER,
        "model_loading_performed": False,
        "checkpoint_deserialization_performed": False,
        "cuda_model_initialization_performed": False,
        "rvc_inference_performed": False,
        "checkpoint_loading_permitted": False,
        "production_approved": False,
        "load_authority": "DENIED",
    }
    _write_exclusive(root.parent / "consumption-evidence.json", _canonical_bytes(evidence))
    return 76 if network_attempt_detected else 0


def main(argv: list[str] | None = None) -> int:
    values = sys.argv[1:] if argv is None else argv
    if len(values) != 4:
        return 2
    try:
        root = Path(values[0])
        native_handle = int(values[1], 10)
        expected_manifest_sha256 = values[2]
        mode = values[3]
        if not root.is_absolute() or not _valid_sha256(expected_manifest_sha256) or mode not in MODES:
            raise ValueError("invalid secure fake invocation")
        return run_worker(root, native_handle, expected_manifest_sha256, mode)
    except Exception:
        return 70


if __name__ == "__main__":
    raise SystemExit(main())
