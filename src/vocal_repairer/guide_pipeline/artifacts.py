from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
import json
import re

from ..audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav
from ..domain import SampleSpan
from ..errors import ValidationError
from .contracts import (
    AudioArtifactReference,
    ControlArtifactReference,
    ControlInterpolation,
    ControlRole,
)


_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


def _require_identifier(value: str, field: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValidationError(f"{field} is invalid")


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest().upper()


class MissingFramePolicy(StrEnum):
    FAIL = "fail"
    EXPLICIT_UNVOICED = "explicit_unvoiced"
    LINEAR_INTERPOLATE_BOUNDED = "linear_interpolate_bounded"


class GuideArtifactOrigin(StrEnum):
    ORIGINAL_VOCAL = "original_vocal"
    MANUAL_DONOR = "manual_donor"
    USER_SUPPLIED = "user_supplied"
    SYNTHETIC = "synthetic"
    EXTRACTED_LEAD = "extracted_lead"


class GuideContentRole(StrEnum):
    CORRECTED_GUIDE = "corrected_guide"
    DERIVED_LEAD = "derived_lead"


class StereoDeltaPolicy(StrEnum):
    NOT_APPLICABLE_MONO = "not_applicable_mono"
    MID_DELTA_PRESERVE_SIDE = "mid_delta_preserve_side"


@dataclass(frozen=True, slots=True)
class AudioRouteMatrix:
    input_channels: int
    stage1_output_channels: int
    stage2_output_channels: int
    guide_channels: int
    rvc_input_channels: int
    rvc_output_channels: int
    delta_output_channels: int
    stereo_delta_policy: StereoDeltaPolicy
    stereo_route_implemented: bool

    def __post_init__(self) -> None:
        channels = (
            self.input_channels,
            self.stage1_output_channels,
            self.stage2_output_channels,
            self.guide_channels,
            self.rvc_input_channels,
            self.rvc_output_channels,
            self.delta_output_channels,
        )
        if any(value not in (1, 2) for value in channels):
            raise ValidationError("audio route matrix supports mono/stereo only")
        if self.guide_channels != 1 or self.rvc_input_channels != 1 or self.rvc_output_channels != 1:
            raise ValidationError("Guide and RVC local inference lanes are explicitly mono")
        if not isinstance(self.stereo_route_implemented, bool):
            raise ValidationError("stereo route implementation state must be boolean")
        if self.input_channels == 1:
            if channels != (1, 1, 1, 1, 1, 1, 1):
                raise ValidationError("mono input must remain mono across the Phase 2-A route")
            if self.stereo_delta_policy != StereoDeltaPolicy.NOT_APPLICABLE_MONO or not self.stereo_route_implemented:
                raise ValidationError("mono route must be qualified without a stereo mapping")
        else:
            if (
                self.stage1_output_channels != 2
                or self.stage2_output_channels != 2
                or self.delta_output_channels != 2
                or self.stereo_delta_policy != StereoDeltaPolicy.MID_DELTA_PRESERVE_SIDE
            ):
                raise ValidationError("stereo base must retain stereo separation and delta output")
            if self.stereo_route_implemented:
                raise ValidationError("Phase 2-A.5 must not claim the future mid/side stereo route is implemented")

    @property
    def closure_status(self) -> str:
        return "closed" if self.stereo_route_implemented else "open"

    def to_dict(self) -> dict[str, object]:
        return {
            "input_channels": self.input_channels,
            "stage1_output_channels": self.stage1_output_channels,
            "stage2_output_channels": self.stage2_output_channels,
            "guide_channels": self.guide_channels,
            "rvc_input_channels": self.rvc_input_channels,
            "rvc_output_channels": self.rvc_output_channels,
            "delta_output_channels": self.delta_output_channels,
            "stereo_delta_policy": self.stereo_delta_policy.value,
            "stereo_route_implemented": self.stereo_route_implemented,
            "closure_status": self.closure_status,
        }


@dataclass(frozen=True, slots=True)
class ExtractionRuntimeIdentity:
    runtime_id: str
    runtime_sha256: str
    extractor_id: str
    extractor_version: str
    parameters_sha256: str

    def __post_init__(self) -> None:
        _require_identifier(self.runtime_id, "extraction runtime ID")
        _require_identifier(self.extractor_id, "extractor ID")
        if not isinstance(self.extractor_version, str) or not self.extractor_version:
            raise ValidationError("extractor version is missing")
        _require_sha256(self.runtime_sha256, "extraction runtime hash")
        _require_sha256(self.parameters_sha256, "extraction parameter hash")

    def to_dict(self) -> dict[str, str]:
        return {
            "runtime_id": self.runtime_id,
            "runtime_sha256": self.runtime_sha256,
            "extractor_id": self.extractor_id,
            "extractor_version": self.extractor_version,
            "parameters_sha256": self.parameters_sha256,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ExtractionRuntimeIdentity":
        expected = {"runtime_id", "runtime_sha256", "extractor_id", "extractor_version", "parameters_sha256"}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("extraction runtime identity shape is invalid")
        return cls(**value)


@dataclass(frozen=True, slots=True)
class ControlArtifactEnvelope:
    """Sample-exact production metadata around an immutable frame payload."""

    schema_version: str
    reference: ControlArtifactReference
    project_sample_rate: int
    missing_frame_policy: MissingFramePolicy
    maximum_interpolation_gap_frames: int
    source_artifact_id: str
    extraction_runtime: ExtractionRuntimeIdentity

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.control-artifact/1.0":
            raise ValidationError("control artifact envelope version is unsupported")
        if not isinstance(self.reference, ControlArtifactReference):
            raise ValidationError("control artifact envelope requires a control reference")
        if self.project_sample_rate not in (44_100, 48_000):
            raise ValidationError("control artifact requires a project canonical sample rate")
        if not isinstance(self.missing_frame_policy, MissingFramePolicy):
            raise ValidationError("control artifact missing-frame policy is invalid")
        if (
            not isinstance(self.maximum_interpolation_gap_frames, int)
            or isinstance(self.maximum_interpolation_gap_frames, bool)
            or self.maximum_interpolation_gap_frames < 0
        ):
            raise ValidationError("maximum interpolation gap is invalid")
        if self.missing_frame_policy == MissingFramePolicy.LINEAR_INTERPOLATE_BOUNDED:
            if self.reference.interpolation != ControlInterpolation.LINEAR or self.maximum_interpolation_gap_frames == 0:
                raise ValidationError("bounded interpolation requires linear data and a positive gap")
        elif self.maximum_interpolation_gap_frames != 0:
            raise ValidationError("non-interpolating missing-frame policy must use a zero gap")
        if self.missing_frame_policy == MissingFramePolicy.EXPLICIT_UNVOICED and self.reference.role not in {
            ControlRole.ORIGINAL_F0,
            ControlRole.ORIGINAL_VUV,
        }:
            raise ValidationError("explicit unvoiced frames apply only to F0/VUV")
        _require_identifier(self.source_artifact_id, "control source artifact ID")
        if not isinstance(self.extraction_runtime, ExtractionRuntimeIdentity):
            raise ValidationError("control artifact requires extraction runtime identity")

    @property
    def start_sample(self) -> int:
        return self.reference.covered_span.start_sample

    @property
    def end_sample(self) -> int:
        return self.reference.covered_span.end_sample

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "reference": self.reference.to_dict(),
            "project_sample_rate": self.project_sample_rate,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "missing_frame_policy": self.missing_frame_policy.value,
            "maximum_interpolation_gap_frames": self.maximum_interpolation_gap_frames,
            "source_artifact_id": self.source_artifact_id,
            "extraction_runtime": self.extraction_runtime.to_dict(),
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, value: object) -> "ControlArtifactEnvelope":
        expected = {
            "schema_version", "reference", "project_sample_rate", "start_sample", "end_sample",
            "missing_frame_policy", "maximum_interpolation_gap_frames", "source_artifact_id",
            "extraction_runtime",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("control artifact envelope shape is invalid")
        reference = ControlArtifactReference.from_dict(value["reference"])
        if value["start_sample"] != reference.covered_span.start_sample or value["end_sample"] != reference.covered_span.end_sample:
            raise ValidationError("control envelope sample bounds disagree with its reference")
        return cls(
            schema_version=value["schema_version"],
            reference=reference,
            project_sample_rate=value["project_sample_rate"],
            missing_frame_policy=MissingFramePolicy(value["missing_frame_policy"]),
            maximum_interpolation_gap_frames=value["maximum_interpolation_gap_frames"],
            source_artifact_id=value["source_artifact_id"],
            extraction_runtime=ExtractionRuntimeIdentity.from_dict(value["extraction_runtime"]),
        )


@dataclass(frozen=True, slots=True)
class OriginalControlArtifactSet:
    f0: ControlArtifactEnvelope
    vuv: ControlArtifactEnvelope
    rms: ControlArtifactEnvelope

    def __post_init__(self) -> None:
        expected = (
            (self.f0, ControlRole.ORIGINAL_F0),
            (self.vuv, ControlRole.ORIGINAL_VUV),
            (self.rms, ControlRole.ORIGINAL_RMS_ENVELOPE),
        )
        for envelope, role in expected:
            if not isinstance(envelope, ControlArtifactEnvelope) or envelope.reference.role != role:
                raise ValidationError("control artifact set contains the wrong semantic role")
        grid = {
            (
                item.project_sample_rate,
                item.reference.covered_span,
                item.reference.frame_origin_sample,
                item.reference.frame_count,
                item.reference.hop_length_samples,
                item.source_artifact_id,
                item.reference.source_audio_sha256,
            )
            for item, _role in expected
        }
        if len(grid) != 1:
            raise ValidationError("F0/VUV/RMS artifacts must share one exact source and frame grid")

    def to_dict(self) -> dict[str, object]:
        return {"f0": self.f0.to_dict(), "vuv": self.vuv.to_dict(), "rms": self.rms.to_dict()}

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, value: object) -> "OriginalControlArtifactSet":
        if not isinstance(value, dict) or set(value) != {"f0", "vuv", "rms"}:
            raise ValidationError("control artifact set shape is invalid")
        return cls(
            ControlArtifactEnvelope.from_dict(value["f0"]),
            ControlArtifactEnvelope.from_dict(value["vuv"]),
            ControlArtifactEnvelope.from_dict(value["rms"]),
        )


@dataclass(frozen=True, slots=True)
class GuideArtifactRecord:
    schema_version: str
    guide_artifact_id: str
    audio: AudioArtifactReference
    origin: GuideArtifactOrigin
    content_role: GuideContentRole
    source_artifact_id: str
    source_artifact_sha256: str
    source_span: SampleSpan
    target_span: SampleSpan
    alignment_sha256: str
    f0_provenance_sha256: str | None
    rms_provenance_sha256: str | None
    creation_method: str
    creation_runtime_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.guide-artifact/1.0":
            raise ValidationError("Guide Artifact version is unsupported")
        _require_identifier(self.guide_artifact_id, "Guide Artifact ID")
        if not isinstance(self.audio, AudioArtifactReference):
            raise ValidationError("Guide Artifact requires immutable audio metadata")
        if not isinstance(self.origin, GuideArtifactOrigin) or not isinstance(self.content_role, GuideContentRole):
            raise ValidationError("Guide Artifact origin/content role is invalid")
        _require_identifier(self.source_artifact_id, "Guide source artifact ID")
        _require_sha256(self.source_artifact_sha256, "Guide source artifact hash")
        if not isinstance(self.source_span, SampleSpan) or not isinstance(self.target_span, SampleSpan):
            raise ValidationError("Guide Artifact requires source and target sample spans")
        if self.audio.sample_count != self.target_span.length:
            raise ValidationError("Guide audio duration must exactly match target_span")
        _require_sha256(self.alignment_sha256, "Guide alignment hash")
        for value, field in (
            (self.f0_provenance_sha256, "Guide F0 provenance hash"),
            (self.rms_provenance_sha256, "Guide RMS provenance hash"),
        ):
            if value is not None:
                _require_sha256(value, field)
        if not isinstance(self.creation_method, str) or not _IDENTIFIER.fullmatch(self.creation_method):
            raise ValidationError("Guide creation method is invalid")
        _require_sha256(self.creation_runtime_sha256, "Guide creation runtime hash")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "guide_artifact_id": self.guide_artifact_id,
            "audio": self.audio.to_dict(),
            "origin": self.origin.value,
            "content_role": self.content_role.value,
            "source_artifact_id": self.source_artifact_id,
            "source_artifact_sha256": self.source_artifact_sha256,
            "source_span": self.source_span.to_dict(),
            "target_span": self.target_span.to_dict(),
            "alignment_sha256": self.alignment_sha256,
            "f0_provenance_sha256": self.f0_provenance_sha256,
            "rms_provenance_sha256": self.rms_provenance_sha256,
            "creation_method": self.creation_method,
            "creation_runtime_sha256": self.creation_runtime_sha256,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class VerifiedGuideArtifact:
    record: GuideArtifactRecord
    wav_bytes: bytes
    audio: PCM16Audio

    def __post_init__(self) -> None:
        if encode_pcm16_wav(self.audio) != self.wav_bytes:
            raise ValidationError("verified Guide bytes differ from decoded PCM16 audio")


class GuideArtifactSink:
    """Host-side validator. Persistence remains owned by ProjectStore/ArtifactStore."""

    @staticmethod
    def verify(record: GuideArtifactRecord, wav_bytes: bytes) -> VerifiedGuideArtifact:
        if not isinstance(record, GuideArtifactRecord) or not isinstance(wav_bytes, bytes) or not wav_bytes:
            raise ValidationError("Guide Artifact sink requires a record and non-empty WAV bytes")
        if sha256(wav_bytes).hexdigest().upper() != record.audio.sha256_digest:
            raise ValidationError("Guide Artifact checksum mismatch")
        if len(wav_bytes) != record.audio.byte_size:
            raise ValidationError("Guide Artifact byte size mismatch")
        try:
            decoded = decode_pcm16_wav(wav_bytes)
        except Exception as exc:
            raise ValidationError("Guide Artifact must be PCM16 WAV") from exc
        if (
            decoded.sample_rate != record.audio.sample_rate
            or decoded.channels != record.audio.channels
            or decoded.frame_count != record.audio.sample_count
        ):
            raise ValidationError("Guide Artifact audio metadata mismatch")
        return VerifiedGuideArtifact(record, wav_bytes, decoded)
