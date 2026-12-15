"""Hash-bound, side-by-side FFmpeg support tools for model-free local audio work.

The runner accepts no URL and never searches PATH.  It intentionally records the
Phase 2-A.10 OS-network blocker; protocol restriction and offline environment are
defence in depth, not a claim of kernel-enforced network isolation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import threading
from uuid import uuid4

from ..artifacts import sha256_bytes
from ..audio import MAX_INPUT_SAMPLE_RATE, MIN_INPUT_SAMPLE_RATE, PCM16Audio, decode_pcm16_wav
from ..errors import ValidationError
from .authorization import open_win32_no_redirect_read_handle
from .contracts import canonical_json_bytes
from .process_control import ManagedSubprocessController, ProcessResult, _sanitized_environment


PHASE_2A10_NETWORK_BLOCKER = "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"
NETWORK_ISOLATION = "PARTIAL_BLOCKED"
_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


def _relative_file(value: str, field: str) -> str:
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValidationError(f"{field} must be a portable relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValidationError(f"{field} must remain relative")
    return path.as_posix()


@dataclass(frozen=True, slots=True)
class MediaToolExecutable:
    logical_name: str
    relative_path: str
    byte_size: int
    sha256_digest: str
    version_identity: str

    def __post_init__(self) -> None:
        if self.logical_name not in {"ffmpeg", "ffprobe", "license"}:
            raise ValidationError("media tool logical name is unsupported")
        normalized = _relative_file(self.relative_path, "media tool path")
        object.__setattr__(self, "relative_path", normalized)
        if not isinstance(self.byte_size, int) or isinstance(self.byte_size, bool) or self.byte_size <= 0:
            raise ValidationError("media tool byte size is invalid")
        _require_sha256(self.sha256_digest, "media tool hash")
        if not isinstance(self.version_identity, str) or not _VERSION.fullmatch(self.version_identity):
            raise ValidationError("media tool version identity is invalid")
        if self.logical_name in {"ffmpeg", "ffprobe"} and PurePosixPath(normalized).suffix.lower() != ".exe":
            raise ValidationError("Windows media executable must use .exe")

    def to_dict(self) -> dict[str, object]:
        return {
            "logical_name": self.logical_name,
            "relative_path": self.relative_path,
            "byte_size": self.byte_size,
            "sha256": self.sha256_digest,
            "version_identity": self.version_identity,
        }

    @classmethod
    def from_dict(cls, value: object) -> "MediaToolExecutable":
        if not isinstance(value, dict) or set(value) != {
            "logical_name", "relative_path", "byte_size", "sha256", "version_identity"
        }:
            raise ValidationError("media executable descriptor shape is invalid")
        return cls(
            logical_name=value["logical_name"],
            relative_path=value["relative_path"],
            byte_size=value["byte_size"],
            sha256_digest=value["sha256"],
            version_identity=value["version_identity"],
        )


@dataclass(frozen=True, slots=True)
class MediaToolProfile:
    schema_version: str
    profile_id: str
    archive_sha256: str
    ffmpeg: MediaToolExecutable
    ffprobe: MediaToolExecutable
    license_file: MediaToolExecutable
    auto_download_allowed: bool = False
    path_search_allowed: bool = False
    remote_protocol_allowed: bool = False
    network_isolation: str = NETWORK_ISOLATION
    blocker: str = PHASE_2A10_NETWORK_BLOCKER

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.media-tool-profile/1.0":
            raise ValidationError("media tool profile version is unsupported")
        if not isinstance(self.profile_id, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,127}", self.profile_id):
            raise ValidationError("media tool profile ID is invalid")
        _require_sha256(self.archive_sha256, "media archive hash")
        if (
            self.ffmpeg.logical_name != "ffmpeg"
            or self.ffprobe.logical_name != "ffprobe"
            or self.license_file.logical_name != "license"
            or self.ffmpeg.version_identity != self.ffprobe.version_identity
        ):
            raise ValidationError("FFmpeg/FFprobe pair identity is inconsistent")
        if self.auto_download_allowed or self.path_search_allowed or self.remote_protocol_allowed:
            raise ValidationError("qualified media tools must remain explicit-path and offline-only")
        if self.network_isolation != NETWORK_ISOLATION or self.blocker != PHASE_2A10_NETWORK_BLOCKER:
            raise ValidationError("media tool profile must preserve the Phase 2-A.10 network blocker")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "archive_sha256": self.archive_sha256,
            "ffmpeg": self.ffmpeg.to_dict(),
            "ffprobe": self.ffprobe.to_dict(),
            "license": self.license_file.to_dict(),
            "auto_download_allowed": self.auto_download_allowed,
            "path_search_allowed": self.path_search_allowed,
            "remote_protocol_allowed": self.remote_protocol_allowed,
            "network_isolation": self.network_isolation,
            "blocker": self.blocker,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: object) -> "MediaToolProfile":
        expected = {
            "schema_version", "profile_id", "archive_sha256", "ffmpeg", "ffprobe", "license",
            "auto_download_allowed", "path_search_allowed", "remote_protocol_allowed",
            "network_isolation", "blocker",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("media tool profile shape is invalid")
        return cls(
            schema_version=value["schema_version"],
            profile_id=value["profile_id"],
            archive_sha256=value["archive_sha256"],
            ffmpeg=MediaToolExecutable.from_dict(value["ffmpeg"]),
            ffprobe=MediaToolExecutable.from_dict(value["ffprobe"]),
            license_file=MediaToolExecutable.from_dict(value["license"]),
            auto_download_allowed=value["auto_download_allowed"],
            path_search_allowed=value["path_search_allowed"],
            remote_protocol_allowed=value["remote_protocol_allowed"],
            network_isolation=value["network_isolation"],
            blocker=value["blocker"],
        )

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "MediaToolProfile":
        canonical_payload = payload[:-1] if payload.endswith(b"\n") and not payload.endswith(b"\n\n") else payload
        if canonical_payload.endswith(b"\r"):
            canonical_payload = canonical_payload[:-1]
        try:
            value = json.loads(canonical_payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("media tool profile JSON is invalid") from exc
        profile = cls.from_dict(value)
        if profile.canonical_bytes() != canonical_payload:
            raise ValidationError("media tool profile must use canonical JSON bytes")
        return profile


@dataclass(frozen=True, slots=True)
class MediaToolExecutionEvidence:
    schema_version: str
    profile_sha256: str
    operation: str
    executable_sha256: str
    executable_version: str
    input_sha256: str | None
    output_sha256: str | None
    output_sample_rate: int | None
    output_channels: int | None
    output_sample_count: int | None
    exit_code: int
    elapsed_milliseconds: int
    stdout: str
    stderr: str
    executable_binding: str = "WINDOWS_RETAINED_NO_WRITE_DELETE_HANDLE"
    network_isolation: str = NETWORK_ISOLATION
    blocker: str = PHASE_2A10_NETWORK_BLOCKER
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.media-tool-evidence/1.0":
            raise ValidationError("media tool evidence version is unsupported")
        _require_sha256(self.profile_sha256, "media profile hash")
        _require_sha256(self.executable_sha256, "media executable hash")
        for value, field in ((self.input_sha256, "media input hash"), (self.output_sha256, "media output hash")):
            if value is not None:
                _require_sha256(value, field)
        if self.operation not in {"version", "transcode_pcm16_wav"}:
            raise ValidationError("media operation is unsupported")
        if self.executable_binding != "WINDOWS_RETAINED_NO_WRITE_DELETE_HANDLE":
            raise ValidationError("media executable launch binding is unsupported")
        if not isinstance(self.exit_code, int) or not isinstance(self.elapsed_milliseconds, int) or self.elapsed_milliseconds < 0:
            raise ValidationError("media process evidence is invalid")
        if self.network_isolation != NETWORK_ISOLATION or self.blocker != PHASE_2A10_NETWORK_BLOCKER:
            raise ValidationError("media evidence must retain the network blocker")
        if self.checkpoint_loading_permitted or self.production_approved:
            raise ValidationError("media evidence cannot grant model or production approval")

    def to_dict(self) -> dict[str, object]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()


class MediaToolFailure(RuntimeError):
    def __init__(self, code: str, message: str, *, result: ProcessResult | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.result = result


def _is_reparse(path: Path, metadata: os.stat_result) -> bool:
    return path.is_symlink() or bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _resolve_componentwise(root: Path, relative: str, descriptor: MediaToolExecutable) -> Path:
    resolved_root = root.resolve(strict=True)
    root_metadata = root.lstat()
    if _is_reparse(root, root_metadata) or not stat.S_ISDIR(root_metadata.st_mode):
        raise MediaToolFailure("MEDIA_TOOL_IDENTITY_MISMATCH", "media installation root is unsafe")
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        try:
            metadata = current.lstat()
        except FileNotFoundError as exc:
            raise MediaToolFailure("MEDIA_TOOL_MISSING", "qualified media tool is missing") from exc
        if _is_reparse(current, metadata):
            raise MediaToolFailure("MEDIA_TOOL_IDENTITY_MISMATCH", "media tool path contains a reparse point")
    candidate = current.resolve(strict=True)
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise MediaToolFailure("MEDIA_TOOL_IDENTITY_MISMATCH", "media tool escaped its installation root") from exc
    metadata = candidate.stat()
    if not stat.S_ISREG(metadata.st_mode) or getattr(metadata, "st_nlink", 1) != 1:
        raise MediaToolFailure("MEDIA_TOOL_IDENTITY_MISMATCH", "media tool must be a single-link regular file")
    payload_hash = sha256()
    with candidate.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            payload_hash.update(block)
    if metadata.st_size != descriptor.byte_size or payload_hash.hexdigest().upper() != descriptor.sha256_digest:
        raise MediaToolFailure("MEDIA_TOOL_IDENTITY_MISMATCH", "media tool size or hash mismatch")
    return candidate


@contextmanager
def _retain_qualified_executable(
    executable: Path,
    descriptor: MediaToolExecutable,
):
    """Pin a verified Windows file object against write/delete until Popen returns.

    CreateProcess accepts a path rather than an existing executable handle.  The
    retained CreateFile3 handle therefore denies writers, delete and rename while
    the path is opened by CreateProcess; its bytes are hashed from that same
    retained object immediately before launch.  If Windows cannot establish this
    guarantee, execution fails closed.
    """

    if os.name != "nt":
        raise MediaToolFailure(
            "MEDIA_LAUNCH_BINDING_UNAVAILABLE",
            "qualified media launch requires the Windows retained-handle binding",
        )
    try:
        handle, _native_identity = open_win32_no_redirect_read_handle(executable)
    except Exception as exc:
        raise MediaToolFailure(
            "MEDIA_LAUNCH_BINDING_UNAVAILABLE",
            "media executable could not be protected for launch",
        ) from exc
    try:
        metadata = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or getattr(metadata, "st_nlink", 1) != 1
            or metadata.st_size != descriptor.byte_size
        ):
            raise MediaToolFailure(
                "MEDIA_TOOL_IDENTITY_MISMATCH",
                "retained media executable object has invalid identity",
            )
        digest = sha256()
        handle.seek(0)
        while block := handle.read(1024 * 1024):
            digest.update(block)
        handle.seek(0)
        if digest.hexdigest().upper() != descriptor.sha256_digest:
            raise MediaToolFailure(
                "MEDIA_TOOL_IDENTITY_MISMATCH",
                "retained media executable hash differs from its profile",
            )
        yield executable
    finally:
        handle.close()


def _resolve_job_file(work_directory: Path, path: Path, *, must_exist: bool) -> Path:
    root = work_directory.resolve(strict=True)
    candidate = path if path.is_absolute() else root / path
    try:
        unresolved = candidate.absolute()
        if must_exist:
            metadata = unresolved.lstat()
            if _is_reparse(unresolved, metadata) or not stat.S_ISREG(metadata.st_mode):
                raise MediaToolFailure("MEDIA_INPUT_INVALID", "media input must be a non-reparse regular file")
            resolved = unresolved.resolve(strict=True)
        else:
            parent = unresolved.parent.resolve(strict=True)
            parent.relative_to(root)
            resolved = parent / unresolved.name
            if resolved.exists():
                raise MediaToolFailure("MEDIA_OUTPUT_EXISTS", "media output already exists")
        resolved.relative_to(root)
        return resolved
    except (FileNotFoundError, ValueError) as exc:
        raise MediaToolFailure("MEDIA_PATH_INVALID", "media path must remain inside its work directory") from exc


def _publish_no_replace(source: Path, destination: Path) -> None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        if not move(str(source), str(destination), 0x00000008):  # MOVEFILE_WRITE_THROUGH, never replace
            raise FileExistsError(ctypes.get_last_error(), "atomic media publish failed", str(destination))
        return
    os.link(source, destination)
    source.unlink()


class QualifiedMediaToolRunner:
    def __init__(self, profile: MediaToolProfile, installation_root: Path) -> None:
        if not isinstance(installation_root, Path) or not installation_root.is_absolute():
            raise ValidationError("media installation root must be absolute and machine-local")
        self.profile = profile
        self.installation_root = installation_root
        self._controller = ManagedSubprocessController()

    def _environment(self, work_directory: Path) -> dict[str, str]:
        environment = _sanitized_environment()
        system_root = environment.get("SYSTEMROOT", environment.get("WINDIR", ""))
        path_parts = [str((self.installation_root / "bin").resolve())]
        if system_root:
            path_parts.append(str(Path(system_root) / "System32"))
        environment.update({
            "PATH": os.pathsep.join(path_parts),
            "TEMP": str(work_directory),
            "TMP": str(work_directory),
            "CUDA_VISIBLE_DEVICES": "-1",
            "VOCAL_REPAIRER_CHECKPOINT_LOADING_PERMITTED": "0",
            "VOCAL_REPAIRER_PRODUCTION_APPROVED": "0",
            "VOCAL_REPAIRER_LOAD_AUTHORITY": "DENIED",
            "VOCAL_REPAIRER_NETWORK_ISOLATION": NETWORK_ISOLATION,
        })
        return environment

    def _run(
        self,
        descriptor: MediaToolExecutable,
        arguments: tuple[str, ...],
        *,
        work_directory: Path,
        timeout_seconds: float,
        cancellation: threading.Event | None,
    ) -> ProcessResult:
        executable = _resolve_componentwise(self.installation_root, descriptor.relative_path, descriptor)
        if any("://" in argument or argument.lower().startswith(("tcp:", "udp:", "http:", "https:")) for argument in arguments):
            raise MediaToolFailure("MEDIA_REMOTE_PROTOCOL_DENIED", "remote media protocols are forbidden")
        with _retain_qualified_executable(executable, descriptor) as retained_path:
            result = self._controller.run(
                (str(retained_path), *arguments),
                work_directory=work_directory,
                environment=self._environment(work_directory),
                timeout_seconds=timeout_seconds,
                cancellation=cancellation,
                redacted_paths=(self.installation_root,),
            )
        if result.controller_failure is not None:
            raise MediaToolFailure(result.controller_failure.value, "media process did not complete", result=result)
        if result.exit_code != 0:
            raise MediaToolFailure("MEDIA_TOOL_FAILED", "media process returned a non-zero exit code", result=result)
        return result

    def verify_pair(
        self,
        *,
        work_directory: Path,
        timeout_seconds: float = 10.0,
        cancellation: threading.Event | None = None,
    ) -> tuple[MediaToolExecutionEvidence, MediaToolExecutionEvidence]:
        work = work_directory.resolve(strict=True)
        evidence: list[MediaToolExecutionEvidence] = []
        for descriptor in (self.profile.ffmpeg, self.profile.ffprobe):
            result = self._run(
                descriptor,
                ("-version",),
                work_directory=work,
                timeout_seconds=timeout_seconds,
                cancellation=cancellation,
            )
            first_line = result.stdout.splitlines()[0] if result.stdout.splitlines() else ""
            expected_prefix = f"{descriptor.logical_name} version {descriptor.version_identity}"
            if not first_line.startswith(expected_prefix):
                raise MediaToolFailure("MEDIA_TOOL_VERSION_MISMATCH", "media tool version output is not qualified")
            evidence.append(MediaToolExecutionEvidence(
                schema_version="vocal-repairer.media-tool-evidence/1.0",
                profile_sha256=self.profile.sha256(),
                operation="version",
                executable_sha256=descriptor.sha256_digest,
                executable_version=descriptor.version_identity,
                input_sha256=None,
                output_sha256=None,
                output_sample_rate=None,
                output_channels=None,
                output_sample_count=None,
                exit_code=result.exit_code or 0,
                elapsed_milliseconds=result.elapsed_milliseconds,
                stdout=result.stdout,
                stderr=result.stderr,
            ))
        return evidence[0], evidence[1]

    def decode_lossless_source(
        self, input_path: Path, *, work_directory: Path,
    ) -> tuple[PCM16Audio, dict]:
        """Decode local WAV/FLAC PCM16/24 without changing rate, channels or length.

        Used by the pair preparation service, not by the existing import contract.
        The caller supplies an immutable local snapshot inside its temporary job.
        """
        work = work_directory.resolve(strict=True)
        source = _resolve_job_file(work, input_path, must_exist=True)
        probe = self._run(
            self.profile.ffprobe,
            ("-v", "error", "-protocol_whitelist", "file,pipe", "-show_streams",
             "-show_format", "-of", "json", str(source)),
            work_directory=work, timeout_seconds=30.0, cancellation=None,
        )
        metadata = json.loads(probe.stdout)
        streams = metadata.get("streams", [])
        if len(streams) != 1 or streams[0].get("codec_type") != "audio":
            raise ValidationError("pair input must contain exactly one audio stream")
        stream = streams[0]
        container = metadata.get("format", {}).get("format_name")
        codec = stream.get("codec_name")
        bits = int(stream.get("bits_per_raw_sample") or stream.get("bits_per_sample") or 0)
        rate = int(stream.get("sample_rate", 0))
        channels = int(stream.get("channels", 0))
        if (container not in {"wav", "flac"} or bits not in {16, 24}
                or codec not in {"pcm_s16le", "pcm_s24le", "flac"}
                or channels not in (1, 2)
                or not MIN_INPUT_SAMPLE_RATE <= rate <= MAX_INPUT_SAMPLE_RATE):
            raise ValidationError("pair input supports mono/stereo WAV or FLAC PCM16/24 only")
        output = work / f"decoded-{uuid4().hex}.wav"
        try:
            self._run(
                self.profile.ffmpeg,
                ("-nostdin", "-hide_banner", "-loglevel", "error",
                 "-protocol_whitelist", "file,pipe", "-i", str(source),
                 "-map", "0:a:0", "-vn", "-sn", "-dn", "-dither_method", "none",
                 "-c:a", "pcm_s16le", "-f", "wav", "-n", str(output)),
                work_directory=work, timeout_seconds=30.0, cancellation=None,
            )
            audio = decode_pcm16_wav(output.read_bytes())
            if audio.sample_rate != rate or audio.channels != channels or not audio.frame_count:
                raise ValidationError("decoded source format differs from the original")
            # Lossless containers expose an exact duration in stream time units.
            from fractions import Fraction

            if "duration_ts" not in stream or "time_base" not in stream:
                raise ValidationError("lossless source does not expose an exact sample count")
            count = int(stream["duration_ts"]) * Fraction(stream["time_base"]) * rate
            if count != audio.frame_count:
                raise ValidationError("decoded source sample count differs from the original")
            return audio, {
                "container": container, "sample_format": f"PCM_{bits}",
                "decoder": "qualified_ffmpeg", "decoder_sha256": self.profile.ffmpeg.sha256_digest,
                "probe_sha256": self.profile.ffprobe.sha256_digest,
                "decoder_version": self.profile.ffmpeg.version_identity,
                "media_profile_sha256": self.profile.sha256(),
                "quantization": "identity" if bits == 16 else "ffmpeg_pcm_s16le",
                "dither": "none",
            }
        finally:
            output.unlink(missing_ok=True)

    def transcode_pcm16_wav(
        self,
        input_path: Path,
        output_path: Path,
        *,
        work_directory: Path,
        sample_rate: int,
        channels: int,
        timeout_seconds: float = 30.0,
        cancellation: threading.Event | None = None,
    ) -> MediaToolExecutionEvidence:
        if sample_rate not in (44_100, 48_000) or channels not in (1, 2):
            raise ValidationError("media transcode target must be canonical mono/stereo PCM")
        work = work_directory.resolve(strict=True)
        source = _resolve_job_file(work, input_path, must_exist=True)
        destination = _resolve_job_file(work, output_path, must_exist=False)
        input_payload = source.read_bytes()
        decode_pcm16_wav(input_payload)
        partial = destination.with_name(f".{destination.stem}.{uuid4().hex}.partial.wav")
        arguments = (
            "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file,pipe",
            "-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-ac", str(channels), "-ar", str(sample_rate), "-c:a", "pcm_s16le", "-f", "wav", "-n", str(partial),
        )
        try:
            result = self._run(
                self.profile.ffmpeg,
                arguments,
                work_directory=work,
                timeout_seconds=timeout_seconds,
                cancellation=cancellation,
            )
            output_payload = partial.read_bytes()
            output_audio = decode_pcm16_wav(output_payload)
            if output_audio.sample_rate != sample_rate or output_audio.channels != channels:
                raise MediaToolFailure("MEDIA_OUTPUT_INVALID", "FFmpeg output format differs from the request")
            _publish_no_replace(partial, destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return MediaToolExecutionEvidence(
            schema_version="vocal-repairer.media-tool-evidence/1.0",
            profile_sha256=self.profile.sha256(),
            operation="transcode_pcm16_wav",
            executable_sha256=self.profile.ffmpeg.sha256_digest,
            executable_version=self.profile.ffmpeg.version_identity,
            input_sha256=sha256_bytes(input_payload),
            output_sha256=sha256_bytes(output_payload),
            output_sample_rate=output_audio.sample_rate,
            output_channels=output_audio.channels,
            output_sample_count=output_audio.frame_count,
            exit_code=result.exit_code or 0,
            elapsed_milliseconds=result.elapsed_milliseconds,
            stdout=result.stdout,
            stderr=result.stderr,
        )
