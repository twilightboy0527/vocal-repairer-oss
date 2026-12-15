"""Strict external-F0 boundary with an unconditional non-loading gate.

The request contains logical bundle identity and job-local artifacts only. It has
no checkpoint path and this module imports no model, CUDA, downloader, or network
runtime.
"""

from __future__ import annotations

import argparse
import json
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Sequence

from ..audio import decode_pcm16_wav
from ..domain import SampleSpan
from ..errors import ValidationError
from ..guide_pipeline.artifacts import OriginalControlArtifactSet
from ..guide_pipeline.control_runtime import ControlArtifactPayloadSet
from .rvc_f0_mapping import (
    PINNED_RVC_COMMIT,
    RvcExternalF0TensorPlan,
    RvcFramePlan,
    StrictRvcExternalF0Mapper,
)
from .contracts import (
    FailureCode,
    GenerationFailure,
    LoadAuthority,
    RunnerStage,
    canonical_json_bytes,
    strict_json_loads,
)


EXTERNAL_F0_REQUEST_SCHEMA = "vocal-repairer.external-f0-request/1.0"
EXTERNAL_F0_ENTRYPOINT_VERSION = "0.1.0-denied"


def _sha256(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


def _job_relative_file(value: str, field: str, suffix: str) -> str:
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValidationError(f"{field} must be a POSIX job-relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or len(path.parts) < 2 or any(part in {"", ".", ".."} for part in path.parts):
        raise ValidationError(f"{field} must remain within the job root")
    if path.suffix.lower() != suffix:
        raise ValidationError(f"{field} must use {suffix}")
    return path.as_posix()


def _uppercase_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789ABCDEF" for character in value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


@dataclass(frozen=True, slots=True)
class ExternalF0ArtifactPaths:
    guide_wav: str
    f0: str
    vuv: str
    rms: str
    output_wav: str

    def __post_init__(self) -> None:
        _job_relative_file(self.guide_wav, "guide WAV", ".wav")
        _job_relative_file(self.f0, "F0 payload", ".f32le")
        _job_relative_file(self.vuv, "VUV payload", ".u8")
        _job_relative_file(self.rms, "RMS payload", ".f32le")
        _job_relative_file(self.output_wav, "output WAV", ".wav")
        if len({self.guide_wav, self.f0, self.vuv, self.rms, self.output_wav}) != 5:
            raise ValidationError("external-F0 artifact paths must be distinct")

    def to_dict(self) -> dict[str, str]:
        return {
            "guide_wav": self.guide_wav,
            "f0": self.f0,
            "vuv": self.vuv,
            "rms": self.rms,
            "output_wav": self.output_wav,
        }


@dataclass(frozen=True, slots=True)
class ExternalF0Request:
    schema_version: str
    request_id: str
    bundle_id: str
    bundle_descriptor_sha256: str
    guide_audio_sha256: str
    control_source_audio_sha256: str
    sample_rate: int
    render_span: SampleSpan
    control_artifacts: OriginalControlArtifactSet
    paths: ExternalF0ArtifactPaths
    rvc_source_commit: str = PINNED_RVC_COMMIT
    internal_pad_seconds: int = 3
    pitch_shift_semitones: int = 0
    requested_device: str = "cuda:0"
    index_rate: float = 0.0
    network_allowed: bool = False
    auto_download_allowed: bool = False
    load_authority: LoadAuthority = LoadAuthority.DENIED

    def __post_init__(self) -> None:
        if self.schema_version != EXTERNAL_F0_REQUEST_SCHEMA:
            raise ValidationError("external-F0 request schema is unsupported")
        for value, field in ((self.request_id, "request ID"), (self.bundle_id, "bundle ID")):
            if not isinstance(value, str) or not value or len(value) > 128:
                raise ValidationError(f"{field} is invalid")
        _uppercase_sha256(self.bundle_descriptor_sha256, "bundle descriptor hash")
        _uppercase_sha256(self.guide_audio_sha256, "guide audio hash")
        _uppercase_sha256(self.control_source_audio_sha256, "control source audio hash")
        if self.sample_rate not in (44_100, 48_000) or not isinstance(self.render_span, SampleSpan):
            raise ValidationError("external-F0 request requires canonical sample time")
        if not isinstance(self.control_artifacts, OriginalControlArtifactSet) or not isinstance(self.paths, ExternalF0ArtifactPaths):
            raise ValidationError("external-F0 request requires typed control artifacts and paths")
        if self.requested_device != "cuda:0":
            raise ValidationError("external-F0 execution requires cuda:0; fallback is forbidden")
        if not isinstance(self.index_rate, (int, float)) or isinstance(self.index_rate, bool) or float(self.index_rate) != 0.0:
            raise ValidationError("base RVC profile requires explicit index_rate=0")
        if self.network_allowed or self.auto_download_allowed:
            raise ValidationError("external-F0 execution must remain offline without downloads")
        if self.load_authority != LoadAuthority.DENIED:
            raise ValidationError("Phase 2-A.8 load authority must remain denied")
        if self.rvc_source_commit != PINNED_RVC_COMMIT:
            raise ValidationError("external-F0 request must bind the pinned RVC source commit")
        if self.internal_pad_seconds not in (1, 3) or isinstance(self.internal_pad_seconds, bool):
            raise ValidationError("external-F0 request must explicitly bind a qualified RVC pad profile")
        if not isinstance(self.pitch_shift_semitones, int) or isinstance(self.pitch_shift_semitones, bool) or not -24 <= self.pitch_shift_semitones <= 24:
            raise ValidationError("external-F0 pitch shift is invalid")
        controls = self.control_artifacts
        if controls.f0.project_sample_rate != self.sample_rate or controls.f0.reference.covered_span != self.render_span:
            raise ValidationError("controls must cover the exact render span at project rate")
        if any(item.reference.source_audio_sha256 != self.control_source_audio_sha256 for item in (controls.f0, controls.vuv, controls.rms)):
            raise ValidationError("controls are not bound to the declared Original source audio")
        reference = controls.f0.reference
        if (
            reference.hop_length_samples != self.sample_rate // 100
            or self.render_span.length % reference.hop_length_samples
            or reference.frame_count != self.render_span.length // reference.hop_length_samples
        ):
            raise ValidationError("external-F0 RVC route requires an exact 10 ms frame grid")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "bundle_id": self.bundle_id,
            "bundle_descriptor_sha256": self.bundle_descriptor_sha256,
            "guide_audio_sha256": self.guide_audio_sha256,
            "control_source_audio_sha256": self.control_source_audio_sha256,
            "sample_rate": self.sample_rate,
            "render_span": self.render_span.to_dict(),
            "control_artifacts": self.control_artifacts.to_dict(),
            "paths": self.paths.to_dict(),
            "rvc_source_commit": self.rvc_source_commit,
            "internal_pad_seconds": self.internal_pad_seconds,
            "pitch_shift_semitones": self.pitch_shift_semitones,
            "requested_device": self.requested_device,
            "index_rate": float(self.index_rate),
            "network_allowed": self.network_allowed,
            "auto_download_allowed": self.auto_download_allowed,
            "load_authority": self.load_authority.value,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @classmethod
    def from_dict(cls, value: object) -> "ExternalF0Request":
        expected = {
            "schema_version", "request_id", "bundle_id", "bundle_descriptor_sha256",
            "guide_audio_sha256", "control_source_audio_sha256", "sample_rate", "render_span", "control_artifacts", "paths",
            "rvc_source_commit", "internal_pad_seconds", "pitch_shift_semitones",
            "requested_device", "index_rate", "network_allowed", "auto_download_allowed", "load_authority",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("external-F0 request manifest shape is invalid")
        path_value = value["paths"]
        if not isinstance(path_value, dict) or set(path_value) != {"guide_wav", "f0", "vuv", "rms", "output_wav"}:
            raise ValidationError("external-F0 request path shape is invalid")
        return cls(
            schema_version=value["schema_version"],
            request_id=value["request_id"],
            bundle_id=value["bundle_id"],
            bundle_descriptor_sha256=value["bundle_descriptor_sha256"],
            guide_audio_sha256=value["guide_audio_sha256"],
            control_source_audio_sha256=value["control_source_audio_sha256"],
            sample_rate=value["sample_rate"],
            render_span=SampleSpan.from_dict(value["render_span"], field="render_span"),
            control_artifacts=OriginalControlArtifactSet.from_dict(value["control_artifacts"]),
            paths=ExternalF0ArtifactPaths(**path_value),
            rvc_source_commit=value["rvc_source_commit"],
            internal_pad_seconds=value["internal_pad_seconds"],
            pitch_shift_semitones=value["pitch_shift_semitones"],
            requested_device=value["requested_device"],
            index_rate=value["index_rate"],
            network_allowed=value["network_allowed"],
            auto_download_allowed=value["auto_download_allowed"],
            load_authority=LoadAuthority(value["load_authority"]),
        )


def parse_external_f0_manifest(payload: bytes) -> ExternalF0Request:
    value = strict_json_loads(payload, field="external-F0 request manifest")
    try:
        request = ExternalF0Request.from_dict(value)
    except (TypeError, ValueError, ValidationError) as exc:
        raise ValidationError("external-F0 request manifest is invalid") from exc
    if request.canonical_bytes() != payload:
        raise ValidationError("external-F0 request manifest must use canonical JSON bytes")
    return request


@dataclass(frozen=True, slots=True)
class VerifiedExternalF0Inputs:
    request: ExternalF0Request
    guide_path: Path
    f0_path: Path
    vuv_path: Path
    rms_path: Path
    tensor_plan: RvcExternalF0TensorPlan


class ExternalF0InputVerifier:
    """Bind observed job bytes to the request; it never resolves model assets."""

    @staticmethod
    def _resolve(job_root: Path, relative: str) -> Path:
        if not job_root.is_absolute():
            raise ValidationError("job root must be absolute")
        root = job_root.resolve(strict=True)
        unresolved = root / PurePosixPath(relative)
        try:
            metadata = unresolved.lstat()
        except FileNotFoundError as exc:
            raise ValidationError("external-F0 artifact is missing") from exc
        reparse = unresolved.is_symlink() or bool(
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
        if reparse or not stat.S_ISREG(metadata.st_mode) or getattr(metadata, "st_nlink", 1) != 1:
            raise ValidationError("external-F0 artifact must be a non-reparse regular file with one link")
        candidate = unresolved.resolve(strict=True)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValidationError("external-F0 artifact escaped the job root") from exc
        if not candidate.is_file():
            raise ValidationError("external-F0 artifact is not a regular file")
        return candidate

    @classmethod
    def verify(cls, request: ExternalF0Request, job_root: Path) -> VerifiedExternalF0Inputs:
        guide = cls._resolve(job_root, request.paths.guide_wav)
        f0 = cls._resolve(job_root, request.paths.f0)
        vuv = cls._resolve(job_root, request.paths.vuv)
        rms = cls._resolve(job_root, request.paths.rms)
        guide_payload = guide.read_bytes()
        if _sha256(guide_payload) != request.guide_audio_sha256:
            raise ValidationError("guide WAV hash does not match the request")
        decoded = decode_pcm16_wav(guide_payload)
        if decoded.channels != 1 or decoded.sample_rate != request.sample_rate or decoded.frame_count != request.render_span.length:
            raise ValidationError("guide WAV format does not match external-F0 sample time")
        decoded_controls = ControlArtifactPayloadSet(
            request.control_artifacts,
            f0.read_bytes(),
            vuv.read_bytes(),
            rms.read_bytes(),
        ).verified_frames()
        frame_plan = RvcFramePlan.create(
            project_sample_rate=request.sample_rate,
            render_span=request.render_span,
            internal_pad_seconds=request.internal_pad_seconds,
        )
        tensor_plan = StrictRvcExternalF0Mapper.map(
            decoded_controls,
            frame_plan,
            pitch_shift_semitones=request.pitch_shift_semitones,
        )
        output = job_root / PurePosixPath(request.paths.output_wav)
        if output.exists():
            raise ValidationError("external-F0 output path must not pre-exist")
        return VerifiedExternalF0Inputs(request, guide, f0, vuv, rms, tensor_plan)


class DeniedExternalF0Entrypoint:
    """Successful input verification still stops before any model boundary."""

    @staticmethod
    def invocation_arguments(request_manifest_path: str) -> tuple[str, ...]:
        normalized = _job_relative_file(request_manifest_path, "request manifest", ".json")
        return ("-m", "vocal_repairer.generation.external_f0", "--request-manifest", normalized)

    @staticmethod
    def preflight(request: ExternalF0Request, job_root: Path) -> None:
        ExternalF0InputVerifier.verify(request, job_root)
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "external-F0 inputs verified; model binding and checkpoint loading remain denied",
            stage=RunnerStage.PREFLIGHT,
            details={"entrypoint_version": EXTERNAL_F0_ENTRYPOINT_VERSION},
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Denied Phase 2-A.8 external-F0 entrypoint")
    parser.add_argument("--request-manifest", required=True)
    args = parser.parse_args(argv)
    try:
        _job_relative_file(args.request_manifest, "request manifest", ".json")
    except ValidationError as exc:
        print(json.dumps({"status": "rejected", "code": "INVALID_REQUEST", "message": str(exc)}))
        return 2
    # Deliberately do not parse a model-capable request or import an RVC runtime.
    print(json.dumps({
        "status": "blocked",
        "code": FailureCode.MODEL_LOADING_BLOCKED.value,
        "checkpoint_loaded": False,
        "cuda_initialized": False,
        "inference_executed": False,
    }, sort_keys=True))
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
