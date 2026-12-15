from __future__ import annotations

"""Immutable contracts for Guide-driven reconstruction and lead extraction.

This module deliberately contains no backend imports, process launch code, model
loading, or asset acquisition.  It describes the host/worker hand-off only.
"""

from dataclasses import dataclass, fields
from enum import StrEnum
from hashlib import sha256
import json
import math
from pathlib import PurePosixPath
import re
from typing import Any, Self

from ..domain import CANONICAL_SAMPLE_RATES, RepairSpans, SampleSpan
from ..errors import ValidationError


GUIDE_REQUEST_SCHEMA_VERSION = "vocal-repairer.guide-audio-repair-request/1.0"
BACKEND_CAPABILITIES_SCHEMA_VERSION = "vocal-repairer.backend-capabilities/1.0"
SEPARATION_REQUEST_SCHEMA_VERSION = "vocal-repairer.separation-request/1.0"
LEAD_EXECUTION_SCHEMA_VERSION = "vocal-repairer.lead-extraction-execution/1.0"

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_CHECKSUM_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be an uppercase SHA-256")


def _require_identifier(value: str, field: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValidationError(f"{field} must be a non-path logical identifier")


def _require_positive_int(value: int, field: str, *, allow_zero: bool = False) -> None:
    minimum = 0 if allow_zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValidationError(f"{field} must be a {qualifier} integer")


def _strict_object_json(value: str, field: str) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite number is forbidden: {token}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    try:
        decoded = json.loads(
            value,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{field} must be valid strict JSON") from exc
    if not isinstance(decoded, dict):
        raise ValidationError(f"{field} must encode a JSON object")
    return decoded


def _strict_keys(value: object, expected: set[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValidationError(f"{field} has unknown or missing fields")
    return value


def _relative_wav_path(value: str, field: str) -> None:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValidationError(f"{field} must be a POSIX job-relative WAV path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or str(path) != value
        or ".." in path.parts
        or len(path.parts) != 2
        or path.suffix != ".wav"
    ):
        raise ValidationError(f"{field} must be a POSIX job-relative WAV path")
    if path.parts[0] not in {"staging", "quarantine", "verified"}:
        raise ValidationError(f"{field} must remain inside a job artifact directory")


def _span_from_dict(value: object, field: str) -> SampleSpan:
    data = _strict_keys(value, {"start_sample", "end_sample"}, field)
    return SampleSpan(data["start_sample"], data["end_sample"])


def _spans_from_dict(value: object) -> RepairSpans:
    data = _strict_keys(
        value,
        {"semantic_span", "render_span", "blend_span"},
        "repair spans",
    )
    return RepairSpans(
        semantic_span=_span_from_dict(data["semantic_span"], "semantic_span"),
        render_span=_span_from_dict(data["render_span"], "render_span"),
        blend_span=_span_from_dict(data["blend_span"], "blend_span"),
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, CanonicalContract):
        return value.to_dict()
    if isinstance(value, RepairSpans):
        return value.to_dict()
    if isinstance(value, SampleSpan):
        return value.to_dict()
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValidationError("canonical JSON object keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValidationError(f"{type(value).__name__} is not supported by the canonical contract")


class CanonicalContract:
    """Canonical JSON and content identity shared by all contracts in this module."""

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field in fields(self):
            key = field.name
            value = getattr(self, key)
            if key.endswith("_json"):
                key = key[:-5]
                value = _strict_object_json(value, field.name)
            result[key] = _json_value(value)
        return result

    def canonical_bytes(self) -> bytes:
        try:
            return json.dumps(
                self.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValidationError("contract is not canonical JSON") from exc

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()


class AudioRole(StrEnum):
    ORIGINAL_PERFORMANCE = "original_performance"
    CANDIDATE_BASE_CURRENT_COVER = "candidate_base_current_cover"
    CORRECTED_GUIDE_CONTENT = "corrected_guide_content"
    CORRUPTED_SOURCE_CONTENT = "corrupted_source_content"
    TARGET_TIMBRE_REFERENCE = "target_timbre_reference"
    SEPARATION_INPUT = "separation_input"


class ControlRole(StrEnum):
    ORIGINAL_F0 = "original_f0"
    ORIGINAL_VUV = "original_vuv"
    ORIGINAL_RMS_ENVELOPE = "original_rms_envelope"


class ControlDataFormat(StrEnum):
    F32_LE_HZ_ZERO_UNVOICED = "f32_le_hz_zero_unvoiced"
    U8_BINARY_ZERO_UNVOICED = "u8_binary_zero_unvoiced"
    F32_LE_LINEAR_RMS = "f32_le_linear_rms"


class ControlInterpolation(StrEnum):
    LINEAR = "linear"
    STEP = "step"


@dataclass(frozen=True, slots=True)
class AudioArtifactReference(CanonicalContract):
    artifact_id: str
    sha256_digest: str
    role: AudioRole
    sample_rate: int
    channels: int
    sample_count: int
    byte_size: int

    def __post_init__(self) -> None:
        _require_identifier(self.artifact_id, "audio artifact ID")
        _require_sha256(self.sha256_digest, "audio artifact hash")
        if not isinstance(self.role, AudioRole):
            raise ValidationError("audio artifact role must use AudioRole")
        if self.sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("audio artifact must use a project canonical sample rate")
        if not isinstance(self.channels, int) or isinstance(self.channels, bool) or self.channels not in {1, 2}:
            raise ValidationError("audio artifact channels must be mono or stereo")
        _require_positive_int(self.sample_count, "audio artifact sample count")
        _require_positive_int(self.byte_size, "audio artifact byte size")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(
            value,
            {"artifact_id", "sha256_digest", "role", "sample_rate", "channels", "sample_count", "byte_size"},
            "audio artifact reference",
        )
        return cls(**{**data, "role": AudioRole(data["role"])})


@dataclass(frozen=True, slots=True)
class ControlArtifactReference(CanonicalContract):
    artifact_id: str
    sha256_digest: str
    source_audio_sha256: str
    role: ControlRole
    data_format: ControlDataFormat
    interpolation: ControlInterpolation
    covered_span: SampleSpan
    frame_origin_sample: int
    frame_count: int
    hop_length_samples: int
    window_length_samples: int
    byte_size: int

    def __post_init__(self) -> None:
        _require_identifier(self.artifact_id, "control artifact ID")
        _require_sha256(self.sha256_digest, "control artifact hash")
        _require_sha256(self.source_audio_sha256, "control source audio hash")
        if not isinstance(self.role, ControlRole):
            raise ValidationError("control artifact role must use ControlRole")
        expected_format = {
            ControlRole.ORIGINAL_F0: (
                ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED,
                ControlInterpolation.LINEAR,
                4,
            ),
            ControlRole.ORIGINAL_VUV: (
                ControlDataFormat.U8_BINARY_ZERO_UNVOICED,
                ControlInterpolation.STEP,
                1,
            ),
            ControlRole.ORIGINAL_RMS_ENVELOPE: (
                ControlDataFormat.F32_LE_LINEAR_RMS,
                ControlInterpolation.LINEAR,
                4,
            ),
        }[self.role]
        if (self.data_format, self.interpolation) != expected_format[:2]:
            raise ValidationError("control artifact encoding does not match its semantic role")
        if not isinstance(self.covered_span, SampleSpan):
            raise ValidationError("control artifact requires a sample-domain covered span")
        _require_positive_int(self.frame_origin_sample, "control frame origin", allow_zero=True)
        _require_positive_int(self.frame_count, "control artifact frame count")
        _require_positive_int(self.hop_length_samples, "control artifact hop length")
        _require_positive_int(self.window_length_samples, "control artifact window length")
        _require_positive_int(self.byte_size, "control artifact byte size")
        if self.frame_origin_sample != self.covered_span.start_sample:
            raise ValidationError("control frame origin must equal covered_span start")
        if self.byte_size != self.frame_count * expected_format[2]:
            raise ValidationError("control artifact byte size does not match its frozen encoding")
        if not (
            (self.frame_count - 1) * self.hop_length_samples < self.covered_span.length
            <= self.frame_count * self.hop_length_samples
        ):
            raise ValidationError("control frame grid must minimally cover covered_span")

    def frame_index_for_sample(self, project_sample: int) -> int:
        """Map one project-domain sample to its containing control frame."""

        if not isinstance(project_sample, int) or isinstance(project_sample, bool):
            raise ValidationError("control sample position must be an integer")
        if project_sample < self.covered_span.start_sample or project_sample >= self.covered_span.end_sample:
            raise ValidationError("control sample position is outside covered_span")
        frame_index = (project_sample - self.frame_origin_sample) // self.hop_length_samples
        if frame_index < 0 or frame_index >= self.frame_count:
            raise ValidationError("control sample position does not resolve to a stored frame")
        return frame_index

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(
            value,
            {
                "artifact_id", "sha256_digest", "source_audio_sha256", "role", "data_format",
                "interpolation", "covered_span", "frame_origin_sample", "frame_count",
                "hop_length_samples", "window_length_samples", "byte_size",
            },
            "control artifact reference",
        )
        return cls(
            artifact_id=data["artifact_id"],
            sha256_digest=data["sha256_digest"],
            source_audio_sha256=data["source_audio_sha256"],
            role=ControlRole(data["role"]),
            data_format=ControlDataFormat(data["data_format"]),
            interpolation=ControlInterpolation(data["interpolation"]),
            covered_span=_span_from_dict(data["covered_span"], "control covered_span"),
            frame_origin_sample=data["frame_origin_sample"],
            frame_count=data["frame_count"],
            hop_length_samples=data["hop_length_samples"],
            window_length_samples=data["window_length_samples"],
            byte_size=data["byte_size"],
        )


@dataclass(frozen=True, slots=True)
class SingerModelReference(CanonicalContract):
    model_id: str
    bundle_id: str
    bundle_descriptor_sha256: str
    checkpoint_sha256: str

    def __post_init__(self) -> None:
        _require_identifier(self.model_id, "singer model ID")
        _require_identifier(self.bundle_id, "singer model bundle ID")
        _require_sha256(self.bundle_descriptor_sha256, "model bundle descriptor hash")
        _require_sha256(self.checkpoint_sha256, "singer checkpoint hash")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(
            value,
            {"model_id", "bundle_id", "bundle_descriptor_sha256", "checkpoint_sha256"},
            "singer model reference",
        )
        return cls(**data)


@dataclass(frozen=True, slots=True, order=True)
class ChecksumBinding(CanonicalContract):
    logical_name: str
    sha256_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.logical_name, str) or not _CHECKSUM_NAME.fullmatch(self.logical_name):
            raise ValidationError("checksum logical name is invalid")
        _require_sha256(self.sha256_digest, f"{self.logical_name} checksum")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(value, {"logical_name", "sha256_digest"}, "checksum binding")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class GuideAudioRepairRequest(CanonicalContract):
    """Backend-neutral request: Guide is content; target reference/model is timbre.

    F0/VUV/RMS references are hash-bound reconstruction intent.  Their presence
    does not assert that a selected backend consumed an arbitrary external
    curve; that assertion belongs in qualified capabilities/execution evidence.
    """

    schema_version: str
    job_id: str
    project_id: str
    repair_region_id: str
    control_pair_id: str
    canonical_sample_rate: int
    spans: RepairSpans
    candidate_base_audio: AudioArtifactReference
    original_audio: AudioArtifactReference
    original_audio_span: SampleSpan
    guide_audio: AudioArtifactReference
    guide_audio_span: SampleSpan
    corrupted_source_audio: AudioArtifactReference
    corrupted_source_audio_span: SampleSpan
    original_f0: ControlArtifactReference
    original_vuv: ControlArtifactReference
    original_rms: ControlArtifactReference
    target_singer_reference: AudioArtifactReference | None
    target_singer_model: SingerModelReference | None
    backend: str
    seed: int | None
    generation_config_json: str
    provenance_json: str
    checksums: tuple[ChecksumBinding, ...]

    def __post_init__(self) -> None:
        if self.schema_version != GUIDE_REQUEST_SCHEMA_VERSION:
            raise ValidationError("GuideAudioRepairRequest schema version is unsupported")
        for value, field in (
            (self.job_id, "job ID"),
            (self.project_id, "project ID"),
            (self.repair_region_id, "repair region ID"),
            (self.control_pair_id, "control pair ID"),
            (self.backend, "backend ID"),
        ):
            _require_identifier(value, field)
        if self.canonical_sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("request sample rate must be 44100 or 48000")
        if not isinstance(self.spans, RepairSpans):
            raise ValidationError("request requires immutable semantic/render/blend spans")
        if (self.target_singer_reference is None) == (self.target_singer_model is None):
            raise ValidationError("exactly one target singer reference or singer model is required")
        audio_roles = (
            (self.candidate_base_audio, AudioRole.CANDIDATE_BASE_CURRENT_COVER, "Candidate base audio"),
            (self.original_audio, AudioRole.ORIGINAL_PERFORMANCE, "original audio"),
            (self.guide_audio, AudioRole.CORRECTED_GUIDE_CONTENT, "corrected Guide/content audio"),
            (self.corrupted_source_audio, AudioRole.CORRUPTED_SOURCE_CONTENT, "corrupted source audio"),
        )
        if self.target_singer_reference is not None:
            audio_roles += ((self.target_singer_reference, AudioRole.TARGET_TIMBRE_REFERENCE, "target timbre reference"),)
        for audio, role, field in audio_roles:
            if not isinstance(audio, AudioArtifactReference) or audio.role != role:
                raise ValidationError(f"{field} has an incorrect semantic role")
            if audio.sample_rate != self.canonical_sample_rate or audio.channels != 1:
                raise ValidationError(f"{field} must be canonical mono audio")
        if self.candidate_base_audio.sample_count < self.spans.render_span.end_sample:
            raise ValidationError("Candidate base audio does not cover render_span")
        for audio, source_span, field in (
            (self.original_audio, self.original_audio_span, "original audio"),
            (self.guide_audio, self.guide_audio_span, "Guide Audio"),
            (self.corrupted_source_audio, self.corrupted_source_audio_span, "corrupted source audio"),
        ):
            if not isinstance(source_span, SampleSpan):
                raise ValidationError(f"{field} requires an explicit source span")
            if source_span.length != self.spans.render_span.length or source_span.end_sample > audio.sample_count:
                raise ValidationError(f"{field} source span must map render_span 1:1 inside its artifact")
        controls = (
            (self.original_f0, ControlRole.ORIGINAL_F0, "original F0"),
            (self.original_vuv, ControlRole.ORIGINAL_VUV, "original VUV"),
            (self.original_rms, ControlRole.ORIGINAL_RMS_ENVELOPE, "original RMS/envelope"),
        )
        for control, role, field in controls:
            if not isinstance(control, ControlArtifactReference) or control.role != role:
                raise ValidationError(f"{field} has an incorrect semantic role")
            if control.covered_span != self.spans.render_span:
                raise ValidationError(f"{field} must cover exactly render_span")
            if control.source_audio_sha256 != self.original_audio.sha256_digest:
                raise ValidationError(f"{field} must be derived from the frozen original performance audio")
        grid = {(control.frame_count, control.hop_length_samples) for control, _, _ in controls}
        if len(grid) != 1:
            raise ValidationError("F0, VUV, and RMS/envelope must use one frozen frame grid")
        if self.target_singer_model is not None and not isinstance(self.target_singer_model, SingerModelReference):
            raise ValidationError("target singer model must use SingerModelReference")
        if self.seed is not None and (not isinstance(self.seed, int) or isinstance(self.seed, bool)):
            raise ValidationError("seed must be an integer or null")
        if self.seed is not None and not -(2**63) <= self.seed < 2**63:
            raise ValidationError("seed must fit a signed 64-bit integer")
        _strict_object_json(self.generation_config_json, "generation_config_json")
        _strict_object_json(self.provenance_json, "provenance_json")
        if not isinstance(self.checksums, tuple) or any(not isinstance(item, ChecksumBinding) for item in self.checksums):
            raise ValidationError("checksums must be an immutable tuple of ChecksumBinding values")
        if tuple(sorted(self.checksums)) != self.checksums:
            raise ValidationError("checksum bindings must be sorted by logical name")
        actual = {item.logical_name: item.sha256_digest for item in self.checksums}
        if len(actual) != len(self.checksums) or actual != self.expected_checksums():
            raise ValidationError("checksum bindings do not close every request input exactly once")

    def expected_checksums(self) -> dict[str, str]:
        result = {
            "guide_audio": self.guide_audio.sha256_digest,
            "candidate_base_audio": self.candidate_base_audio.sha256_digest,
            "corrupted_source_audio": self.corrupted_source_audio.sha256_digest,
            "original_audio": self.original_audio.sha256_digest,
            "original_f0": self.original_f0.sha256_digest,
            "original_rms": self.original_rms.sha256_digest,
            "original_vuv": self.original_vuv.sha256_digest,
        }
        if self.target_singer_reference is not None:
            result["target_singer_reference"] = self.target_singer_reference.sha256_digest
        if self.target_singer_model is not None:
            result["target_singer_model"] = self.target_singer_model.checkpoint_sha256
        return result

    @classmethod
    def checksum_bindings(
        cls,
        *,
        candidate_base_audio: AudioArtifactReference,
        original_audio: AudioArtifactReference,
        guide_audio: AudioArtifactReference,
        corrupted_source_audio: AudioArtifactReference,
        original_f0: ControlArtifactReference,
        original_vuv: ControlArtifactReference,
        original_rms: ControlArtifactReference,
        target_singer_reference: AudioArtifactReference | None = None,
        target_singer_model: SingerModelReference | None = None,
    ) -> tuple[ChecksumBinding, ...]:
        bindings = {
            "candidate_base_audio": candidate_base_audio.sha256_digest,
            "guide_audio": guide_audio.sha256_digest,
            "corrupted_source_audio": corrupted_source_audio.sha256_digest,
            "original_audio": original_audio.sha256_digest,
            "original_f0": original_f0.sha256_digest,
            "original_rms": original_rms.sha256_digest,
            "original_vuv": original_vuv.sha256_digest,
        }
        if target_singer_reference is not None:
            bindings["target_singer_reference"] = target_singer_reference.sha256_digest
        if target_singer_model is not None:
            bindings["target_singer_model"] = target_singer_model.checkpoint_sha256
        return tuple(ChecksumBinding(name, digest) for name, digest in sorted(bindings.items()))

    @property
    def generation_config(self) -> dict[str, Any]:
        return _strict_object_json(self.generation_config_json, "generation_config_json")

    @property
    def provenance(self) -> dict[str, Any]:
        return _strict_object_json(self.provenance_json, "provenance_json")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        expected = {
            "schema_version", "job_id", "project_id", "repair_region_id", "control_pair_id",
            "canonical_sample_rate", "spans", "candidate_base_audio", "original_audio", "original_audio_span",
            "guide_audio", "guide_audio_span", "corrupted_source_audio", "corrupted_source_audio_span",
            "original_f0", "original_vuv", "original_rms",
            "target_singer_reference", "target_singer_model", "backend", "seed", "generation_config",
            "provenance", "checksums",
        }
        data = _strict_keys(value, expected, "GuideAudioRepairRequest")
        return cls(
            schema_version=data["schema_version"],
            job_id=data["job_id"],
            project_id=data["project_id"],
            repair_region_id=data["repair_region_id"],
            control_pair_id=data["control_pair_id"],
            canonical_sample_rate=data["canonical_sample_rate"],
            spans=_spans_from_dict(data["spans"]),
            candidate_base_audio=AudioArtifactReference.from_dict(data["candidate_base_audio"]),
            original_audio=AudioArtifactReference.from_dict(data["original_audio"]),
            original_audio_span=_span_from_dict(data["original_audio_span"], "original_audio_span"),
            guide_audio=AudioArtifactReference.from_dict(data["guide_audio"]),
            guide_audio_span=_span_from_dict(data["guide_audio_span"], "guide_audio_span"),
            corrupted_source_audio=AudioArtifactReference.from_dict(data["corrupted_source_audio"]),
            corrupted_source_audio_span=_span_from_dict(
                data["corrupted_source_audio_span"], "corrupted_source_audio_span"
            ),
            original_f0=ControlArtifactReference.from_dict(data["original_f0"]),
            original_vuv=ControlArtifactReference.from_dict(data["original_vuv"]),
            original_rms=ControlArtifactReference.from_dict(data["original_rms"]),
            target_singer_reference=(
                AudioArtifactReference.from_dict(data["target_singer_reference"])
                if data["target_singer_reference"] is not None else None
            ),
            target_singer_model=(
                SingerModelReference.from_dict(data["target_singer_model"])
                if data["target_singer_model"] is not None else None
            ),
            backend=data["backend"],
            seed=data["seed"],
            generation_config_json=json.dumps(data["generation_config"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
            provenance_json=json.dumps(data["provenance"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
            checksums=tuple(ChecksumBinding.from_dict(item) for item in data["checksums"]),
        )


class CapabilitySupport(StrEnum):
    SUPPORTED = "supported"
    CONDITIONAL = "conditional"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class OutputDurationBehavior(StrEnum):
    EXACT_REQUESTED = "exact_requested"
    SOURCE_ALIGNED = "source_aligned"
    VARIABLE = "variable"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class BackendCapabilities(CanonicalContract):
    schema_version: str
    backend_id: str
    profile_version: str
    supports_source_audio: CapabilitySupport
    supports_guide_audio: CapabilitySupport
    supports_target_text: CapabilitySupport
    supports_target_phonemes: CapabilitySupport
    supports_external_f0: CapabilitySupport
    supports_fixed_duration: CapabilitySupport
    supports_edit_mask: CapabilitySupport
    supports_timbre_reference: CapabilitySupport
    supports_singer_checkpoint: CapabilitySupport
    supported_languages: tuple[str, ...] | None
    output_duration_behavior: OutputDurationBehavior
    supports_context: CapabilitySupport
    supports_stereo: CapabilitySupport
    supports_offline: CapabilitySupport
    supports_source_f0_extraction: CapabilitySupport
    supports_f0_conditioned_generation: CapabilitySupport
    runtime_requirements: tuple[str, ...] | None
    evidence: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != BACKEND_CAPABILITIES_SCHEMA_VERSION:
            raise ValidationError("BackendCapabilities schema version is unsupported")
        _require_identifier(self.backend_id, "backend capability ID")
        _require_identifier(self.profile_version, "backend profile version")
        names = (
            "supports_source_audio", "supports_guide_audio", "supports_target_text",
            "supports_target_phonemes", "supports_external_f0", "supports_fixed_duration",
            "supports_edit_mask", "supports_timbre_reference", "supports_singer_checkpoint",
            "supports_context", "supports_stereo", "supports_offline",
            "supports_source_f0_extraction", "supports_f0_conditioned_generation",
        )
        if any(not isinstance(getattr(self, name), CapabilitySupport) for name in names):
            raise ValidationError("backend capability values must use CapabilitySupport")
        if not isinstance(self.output_duration_behavior, OutputDurationBehavior):
            raise ValidationError("output duration behavior must use its typed enum")
        if self.supported_languages is not None:
            if (
                not isinstance(self.supported_languages, tuple)
                or any(not isinstance(item, str) or not item or item.strip() != item for item in self.supported_languages)
                or tuple(sorted(set(self.supported_languages))) != self.supported_languages
            ):
                raise ValidationError("known supported languages must be a sorted unique tuple")
        if self.runtime_requirements is not None:
            if (
                not isinstance(self.runtime_requirements, tuple)
                or any(not isinstance(item, str) or not _CHECKSUM_NAME.fullmatch(item) for item in self.runtime_requirements)
                or tuple(sorted(set(self.runtime_requirements))) != self.runtime_requirements
            ):
                raise ValidationError("known runtime requirements must be a sorted unique tuple")
        if not isinstance(self.evidence, tuple):
            raise ValidationError("capability evidence must be immutable")
        evidence_names: set[str] = set()
        for name, note in self.evidence:
            if (
                not isinstance(name, str) or not _CHECKSUM_NAME.fullmatch(name)
                or name in evidence_names or not isinstance(note, str) or not note.strip()
            ):
                raise ValidationError("capability evidence entries are invalid")
            evidence_names.add(name)
        if tuple(sorted(self.evidence)) != self.evidence:
            raise ValidationError("capability evidence must be sorted by name")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        expected = {field.name for field in fields(cls)}
        data = _strict_keys(value, expected, "BackendCapabilities")
        support_names = {name for name in expected if name.startswith("supports_")}
        converted = {**data}
        for name in support_names:
            converted[name] = CapabilitySupport(data[name])
        converted["output_duration_behavior"] = OutputDurationBehavior(data["output_duration_behavior"])
        for name in ("supported_languages", "runtime_requirements"):
            converted[name] = tuple(data[name]) if data[name] is not None else None
        converted["evidence"] = tuple(tuple(item) for item in data["evidence"])
        return cls(**converted)


def rvc_v2_f0_capability_profile() -> BackendCapabilities:
    """RVC role profile; uncertain duration/language/context claims remain Unknown."""

    return BackendCapabilities(
        schema_version=BACKEND_CAPABILITIES_SCHEMA_VERSION,
        backend_id="rvc_v2_f0",
        profile_version="phase2a-preload-v1",
        supports_source_audio=CapabilitySupport.SUPPORTED,
        supports_guide_audio=CapabilitySupport.SUPPORTED,
        supports_target_text=CapabilitySupport.UNSUPPORTED,
        supports_target_phonemes=CapabilitySupport.UNSUPPORTED,
        # The pinned Phase 2-A CLI does not expose a qualified arbitrary F0-curve
        # input.  original_f0 remains hash-bound request intent, not proof that
        # this backend consumed the curve.
        supports_external_f0=CapabilitySupport.UNKNOWN,
        supports_fixed_duration=CapabilitySupport.UNKNOWN,
        supports_edit_mask=CapabilitySupport.UNSUPPORTED,
        supports_timbre_reference=CapabilitySupport.UNSUPPORTED,
        supports_singer_checkpoint=CapabilitySupport.SUPPORTED,
        supported_languages=None,
        output_duration_behavior=OutputDurationBehavior.UNKNOWN,
        supports_context=CapabilitySupport.UNKNOWN,
        supports_stereo=CapabilitySupport.UNSUPPORTED,
        supports_offline=CapabilitySupport.SUPPORTED,
        supports_source_f0_extraction=CapabilitySupport.CONDITIONAL,
        supports_f0_conditioned_generation=CapabilitySupport.CONDITIONAL,
        runtime_requirements=("approved_model_bundle", "content_encoder", "f0_backend", "isolated_runtime"),
        evidence=(
            ("external_f0", "Arbitrary external F0-curve injection is not qualified for the pinned CLI."),
            ("f0_conditioned_generation", "Conditional on a qualified if_f0 checkpoint; current checkpoint metadata is unresolved."),
            ("role", "Local reconstruction / timbre + F0 constrained backend; not a phoneme editor."),
            ("source_f0_extraction", "RVC F0 architecture extracts/conditions from source under the selected F0 method."),
        ),
    )


def seed_vc_challenger_capability_profile() -> BackendCapabilities:
    """Conservative challenger profile: no unqualified runtime claims are promoted."""

    return BackendCapabilities(
        schema_version=BACKEND_CAPABILITIES_SCHEMA_VERSION,
        backend_id="seed_vc_challenger",
        profile_version="phase2a-contract-only-v1",
        supports_source_audio=CapabilitySupport.SUPPORTED,
        supports_guide_audio=CapabilitySupport.SUPPORTED,
        supports_target_text=CapabilitySupport.UNSUPPORTED,
        supports_target_phonemes=CapabilitySupport.UNSUPPORTED,
        supports_external_f0=CapabilitySupport.UNKNOWN,
        supports_fixed_duration=CapabilitySupport.UNKNOWN,
        supports_edit_mask=CapabilitySupport.UNSUPPORTED,
        supports_timbre_reference=CapabilitySupport.SUPPORTED,
        supports_singer_checkpoint=CapabilitySupport.UNKNOWN,
        supported_languages=None,
        output_duration_behavior=OutputDurationBehavior.UNKNOWN,
        supports_context=CapabilitySupport.UNKNOWN,
        supports_stereo=CapabilitySupport.UNKNOWN,
        supports_offline=CapabilitySupport.UNKNOWN,
        supports_source_f0_extraction=CapabilitySupport.UNKNOWN,
        supports_f0_conditioned_generation=CapabilitySupport.UNKNOWN,
        runtime_requirements=None,
        evidence=(
            ("role", "Zero-shot reconstruction challenger: Guide supplies content; reference supplies timbre only."),
        ),
    )


RVC_V2_F0_CAPABILITIES = rvc_v2_f0_capability_profile()
SEED_VC_CHALLENGER_CAPABILITIES = seed_vc_challenger_capability_profile()


class Stage2RoutingMode(StrEnum):
    CONDITIONAL = "conditional"
    FORCE_BYPASS = "force_bypass"
    FORCE_STAGE2 = "force_stage2"
    FORCE_COMPARISON = "force_comparison"


class Stage2Route(StrEnum):
    BYPASS = "bypass"
    LEAD_EXTRACTION = "lead_extraction"


@dataclass(frozen=True, slots=True)
class Stage2RoutingPolicy(CanonicalContract):
    heavy_backing_present: bool
    mode: Stage2RoutingMode = Stage2RoutingMode.CONDITIONAL
    assessment_source: str = "user"

    def __post_init__(self) -> None:
        if not isinstance(self.heavy_backing_present, bool):
            raise ValidationError("heavy_backing_present must be an explicit user boolean")
        if not isinstance(self.mode, Stage2RoutingMode):
            raise ValidationError("Stage 2 routing mode must use Stage2RoutingMode")
        if self.assessment_source != "user":
            raise ValidationError("Phase 2-A backing assessment source must remain user-controlled")
        if self.heavy_backing_present and self.mode == Stage2RoutingMode.FORCE_BYPASS:
            raise ValidationError("a backing-heavy production route cannot force Stage 2 bypass")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(value, {"heavy_backing_present", "mode", "assessment_source"}, "Stage 2 routing policy")
        return cls(
            heavy_backing_present=data["heavy_backing_present"],
            mode=Stage2RoutingMode(data["mode"]),
            assessment_source=data["assessment_source"],
        )


@dataclass(frozen=True, slots=True)
class Stage2RoutingDecision(CanonicalContract):
    policy: Stage2RoutingPolicy
    selected_routes: tuple[Stage2Route, ...]
    production_route: Stage2Route
    comparison_only_routes: tuple[Stage2Route, ...]
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.policy, Stage2RoutingPolicy):
            raise ValidationError("routing decision requires its immutable policy")
        if not isinstance(self.selected_routes, tuple) or any(not isinstance(item, Stage2Route) for item in self.selected_routes):
            raise ValidationError("routing decision routes must be immutable Stage2Route values")
        expected = _routes_for_policy(self.policy)
        if self.selected_routes != expected:
            raise ValidationError("routing decision does not match the declared user policy")
        expected_production = _production_route_for_policy(self.policy)
        expected_comparison = tuple(route for route in expected if route != expected_production)
        if (
            self.production_route != expected_production
            or self.comparison_only_routes != expected_comparison
        ):
            raise ValidationError("routing decision adoption policy does not match the user policy")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValidationError("routing decision reason is required")

    @property
    def includes_stage2(self) -> bool:
        return Stage2Route.LEAD_EXTRACTION in self.selected_routes

    @property
    def includes_bypass(self) -> bool:
        return Stage2Route.BYPASS in self.selected_routes

    @classmethod
    def from_policy(cls, policy: Stage2RoutingPolicy) -> Self:
        routes = _routes_for_policy(policy)
        if policy.mode == Stage2RoutingMode.FORCE_COMPARISON:
            reason = "forced clean/bypass versus Stage 2 comparison"
        elif routes == (Stage2Route.LEAD_EXTRACTION,):
            reason = "Stage 2 selected by user contamination flag or explicit override"
        else:
            reason = "clean region bypass selected by user flag or explicit override"
        production_route = _production_route_for_policy(policy)
        return cls(
            policy=policy,
            selected_routes=routes,
            production_route=production_route,
            comparison_only_routes=tuple(route for route in routes if route != production_route),
            reason=reason,
        )

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(
            value,
            {"policy", "selected_routes", "production_route", "comparison_only_routes", "reason"},
            "Stage 2 routing decision",
        )
        if not isinstance(data["selected_routes"], list) or not isinstance(data["comparison_only_routes"], list):
            raise ValidationError("routing selections must be arrays")
        return cls(
            policy=Stage2RoutingPolicy.from_dict(data["policy"]),
            selected_routes=tuple(Stage2Route(item) for item in data["selected_routes"]),
            production_route=Stage2Route(data["production_route"]),
            comparison_only_routes=tuple(Stage2Route(item) for item in data["comparison_only_routes"]),
            reason=data["reason"],
        )


def _routes_for_policy(policy: Stage2RoutingPolicy) -> tuple[Stage2Route, ...]:
    if policy.mode == Stage2RoutingMode.FORCE_COMPARISON:
        return (Stage2Route.BYPASS, Stage2Route.LEAD_EXTRACTION)
    if policy.mode == Stage2RoutingMode.FORCE_BYPASS:
        return (Stage2Route.BYPASS,)
    if policy.mode == Stage2RoutingMode.FORCE_STAGE2:
        return (Stage2Route.LEAD_EXTRACTION,)
    return (
        (Stage2Route.LEAD_EXTRACTION,)
        if policy.heavy_backing_present
        else (Stage2Route.BYPASS,)
    )


def _production_route_for_policy(policy: Stage2RoutingPolicy) -> Stage2Route:
    if policy.mode == Stage2RoutingMode.FORCE_STAGE2:
        return Stage2Route.LEAD_EXTRACTION
    if policy.mode == Stage2RoutingMode.FORCE_BYPASS:
        return Stage2Route.BYPASS
    return (
        Stage2Route.LEAD_EXTRACTION
        if policy.heavy_backing_present
        else Stage2Route.BYPASS
    )


def decide_stage2_routing(policy: Stage2RoutingPolicy) -> Stage2RoutingDecision:
    return Stage2RoutingDecision.from_policy(policy)


class SeparationTask(StrEnum):
    GENERAL_VOCAL_INSTRUMENTAL = "general_vocal_instrumental"
    CONDITIONAL_LEAD_EXTRACTION = "conditional_lead_extraction"


class SeparationOutputFormat(StrEnum):
    PCM16_WAV = "pcm16_wav"


@dataclass(frozen=True, slots=True)
class SeparationRequest(CanonicalContract):
    schema_version: str
    request_id: str
    job_id: str
    project_id: str
    input_audio: AudioArtifactReference
    input_parent_execution_sha256: str
    task: SeparationTask
    model_id: str
    model_descriptor_sha256: str
    model_asset_sha256: str
    runtime_profile_id: str
    runtime_profile_sha256: str
    approval_snapshot_sha256: str
    execution_policy_sha256: str
    render_span: SampleSpan
    preserve_stereo: bool
    output_format: SeparationOutputFormat
    provenance_json: str
    routing_decision: Stage2RoutingDecision | None = None
    timeout_seconds: int = 120

    def __post_init__(self) -> None:
        if self.schema_version != SEPARATION_REQUEST_SCHEMA_VERSION:
            raise ValidationError("SeparationRequest schema version is unsupported")
        for value, field in (
            (self.request_id, "separation request ID"),
            (self.job_id, "separation job ID"),
            (self.project_id, "separation project ID"),
            (self.model_id, "separation model ID"),
            (self.runtime_profile_id, "separation runtime profile ID"),
        ):
            _require_identifier(value, field)
        _require_sha256(self.model_descriptor_sha256, "separation model descriptor hash")
        _require_sha256(self.model_asset_sha256, "separation model asset hash")
        _require_sha256(self.runtime_profile_sha256, "separation runtime profile hash")
        _require_sha256(self.approval_snapshot_sha256, "separation approval snapshot hash")
        _require_sha256(self.execution_policy_sha256, "separation execution policy hash")
        _require_sha256(self.input_parent_execution_sha256, "separation input parent execution hash")
        if not isinstance(self.input_audio, AudioArtifactReference) or self.input_audio.role != AudioRole.SEPARATION_INPUT:
            raise ValidationError("separation input must use the separation-input audio role")
        if not isinstance(self.render_span, SampleSpan):
            raise ValidationError("separation input requires render_span")
        if self.input_audio.sample_count != self.render_span.length:
            raise ValidationError("localized separator input duration must equal render_span")
        if not isinstance(self.task, SeparationTask) or not isinstance(self.output_format, SeparationOutputFormat):
            raise ValidationError("separation task and output format must use contract enums")
        if not isinstance(self.preserve_stereo, bool):
            raise ValidationError("preserve_stereo must be boolean")
        if self.preserve_stereo and self.input_audio.channels != 2:
            raise ValidationError("preserve_stereo requires stereo input")
        if self.task == SeparationTask.CONDITIONAL_LEAD_EXTRACTION:
            if not isinstance(self.routing_decision, Stage2RoutingDecision) or not self.routing_decision.includes_stage2:
                raise ValidationError("Stage 2 execution requires a routing decision that includes lead extraction")
        elif self.routing_decision is not None:
            raise ValidationError("Stage 1 request cannot carry a Stage 2 routing decision")
        _strict_object_json(self.provenance_json, "separation provenance")
        _require_positive_int(self.timeout_seconds, "separation timeout")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        expected = {
            "schema_version", "request_id", "job_id", "project_id", "input_audio",
            "input_parent_execution_sha256", "task", "model_id",
            "model_descriptor_sha256", "model_asset_sha256", "runtime_profile_id", "runtime_profile_sha256",
            "approval_snapshot_sha256", "execution_policy_sha256", "render_span",
            "preserve_stereo", "output_format", "provenance", "routing_decision", "timeout_seconds",
        }
        data = _strict_keys(value, expected, "SeparationRequest")
        return cls(
            schema_version=data["schema_version"], request_id=data["request_id"], job_id=data["job_id"],
            project_id=data["project_id"], input_audio=AudioArtifactReference.from_dict(data["input_audio"]),
            input_parent_execution_sha256=data["input_parent_execution_sha256"],
            task=SeparationTask(data["task"]), model_id=data["model_id"],
            model_descriptor_sha256=data["model_descriptor_sha256"], model_asset_sha256=data["model_asset_sha256"],
            runtime_profile_id=data["runtime_profile_id"],
            runtime_profile_sha256=data["runtime_profile_sha256"],
            approval_snapshot_sha256=data["approval_snapshot_sha256"],
            execution_policy_sha256=data["execution_policy_sha256"],
            render_span=_span_from_dict(data["render_span"], "render_span"),
            preserve_stereo=data["preserve_stereo"], output_format=SeparationOutputFormat(data["output_format"]),
            provenance_json=json.dumps(data["provenance"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
            routing_decision=(Stage2RoutingDecision.from_dict(data["routing_decision"]) if data["routing_decision"] is not None else None),
            timeout_seconds=data["timeout_seconds"],
        )


class SeparationOutputRole(StrEnum):
    LEAD = "lead"
    RESIDUAL = "residual"


@dataclass(frozen=True, slots=True)
class SeparationOutputReference(CanonicalContract):
    role: SeparationOutputRole
    relative_path: str
    sha256_digest: str
    byte_size: int
    sample_rate: int
    channels: int
    sample_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.role, SeparationOutputRole):
            raise ValidationError("separation output role must use SeparationOutputRole")
        _relative_wav_path(self.relative_path, "separation output path")
        _require_sha256(self.sha256_digest, "separation output hash")
        _require_positive_int(self.byte_size, "separation output byte size")
        if (
            self.sample_rate not in CANONICAL_SAMPLE_RATES
            or not isinstance(self.channels, int)
            or isinstance(self.channels, bool)
            or self.channels not in {1, 2}
        ):
            raise ValidationError("separation output format is invalid")
        _require_positive_int(self.sample_count, "separation output sample count")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _strict_keys(
            value,
            {"role", "relative_path", "sha256_digest", "byte_size", "sample_rate", "channels", "sample_count"},
            "separation output reference",
        )
        return cls(**{**data, "role": SeparationOutputRole(data["role"])})


class LeadExecutionStatus(StrEnum):
    PREFLIGHT_PASSED = "preflight_passed"
    BLOCKED = "blocked"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SeparationExecutionMode(StrEnum):
    STATIC_PREFLIGHT = "static_preflight"
    FAKE_FIXTURE = "fake_fixture"


class LeadFailureCode(StrEnum):
    BUNDLE_NOT_APPROVED = "BUNDLE_NOT_APPROVED"
    RUNTIME_NOT_READY = "RUNTIME_NOT_READY"
    DEVICE_UNAVAILABLE = "DEVICE_UNAVAILABLE"
    INVALID_REQUEST = "INVALID_REQUEST"
    INVALID_SPAN = "INVALID_SPAN"
    INPUT_ARTIFACT_MISSING = "INPUT_ARTIFACT_MISSING"
    ASSET_MISSING = "ASSET_MISSING"
    SEPARATION_BACKEND_UNAVAILABLE = "SEPARATION_BACKEND_UNAVAILABLE"
    OUTPUT_ARTIFACT_INVALID = "OUTPUT_ARTIFACT_INVALID"
    RUNNER_TIMEOUT = "RUNNER_TIMEOUT"
    RUNNER_CANCELLED = "RUNNER_CANCELLED"
    RUNNER_CRASH = "RUNNER_CRASH"
    VERIFY_FAILED = "VERIFY_FAILED"
    PUBLISH_FAILED = "PUBLISH_FAILED"
    MODEL_LOADING_BLOCKED = "MODEL_LOADING_BLOCKED"
    WORKER_PROTOCOL_ERROR = "WORKER_PROTOCOL_ERROR"


@dataclass(frozen=True, slots=True)
class LeadExtractionExecutionManifest(CanonicalContract):
    schema_version: str
    execution_id: str
    request_id: str
    job_id: str
    project_id: str
    request_sha256: str
    task: SeparationTask
    routing_decision_sha256: str | None
    model_id: str
    model_sha256: str
    runtime_profile_id: str
    runtime_profile_sha256: str
    runtime_version: str
    render_span: SampleSpan
    input_sha256: str
    input_parent_execution_sha256: str
    outputs: tuple[SeparationOutputReference, ...]
    sample_rate: int
    channels: int
    latency_samples: int
    gain_applied_db: float
    provenance_json: str
    execution_mode: SeparationExecutionMode
    status: LeadExecutionStatus
    production_eligible: bool
    failure_code: LeadFailureCode | None
    started_at: str
    finished_at: str
    checkpoint_loaded: bool = False
    network_accessed: bool = False
    auto_downloaded: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != LEAD_EXECUTION_SCHEMA_VERSION:
            raise ValidationError("LeadExtractionExecutionManifest schema version is unsupported")
        for value, field in (
            (self.execution_id, "lead execution ID"), (self.request_id, "lead request ID"),
            (self.job_id, "lead job ID"), (self.project_id, "lead project ID"),
            (self.model_id, "lead model ID"), (self.runtime_profile_id, "lead runtime profile ID"),
        ):
            _require_identifier(value, field)
        for value, field in (
            (self.request_sha256, "separation request hash"), (self.model_sha256, "separation model hash"),
            (self.runtime_profile_sha256, "separation runtime profile hash"), (self.input_sha256, "separation input hash"),
            (self.input_parent_execution_sha256, "separation input parent execution hash"),
        ):
            _require_sha256(value, field)
        if not isinstance(self.task, SeparationTask):
            raise ValidationError("lead execution task must use SeparationTask")
        if self.task == SeparationTask.CONDITIONAL_LEAD_EXTRACTION:
            if self.routing_decision_sha256 is None:
                raise ValidationError("Stage 2 execution must bind its routing decision")
            _require_sha256(self.routing_decision_sha256, "routing decision hash")
        elif self.routing_decision_sha256 is not None:
            raise ValidationError("Stage 1 execution cannot bind a Stage 2 decision")
        if not isinstance(self.runtime_version, str) or not self.runtime_version.strip():
            raise ValidationError("separation runtime version is required")
        if not isinstance(self.render_span, SampleSpan):
            raise ValidationError("lead execution requires render_span")
        if (
            self.sample_rate not in CANONICAL_SAMPLE_RATES
            or not isinstance(self.channels, int)
            or isinstance(self.channels, bool)
            or self.channels not in {1, 2}
        ):
            raise ValidationError("lead execution audio format is invalid")
        _require_positive_int(self.latency_samples, "lead extraction latency", allow_zero=True)
        if not isinstance(self.gain_applied_db, (int, float)) or isinstance(self.gain_applied_db, bool) or not math.isfinite(self.gain_applied_db):
            raise ValidationError("lead extraction gain must be finite")
        if abs(float(self.gain_applied_db)) > 120:
            raise ValidationError("lead extraction gain is outside the manifest safety range")
        _strict_object_json(self.provenance_json, "lead execution provenance")
        if not isinstance(self.execution_mode, SeparationExecutionMode) or not isinstance(self.status, LeadExecutionStatus):
            raise ValidationError("lead execution mode/status must use contract enums")
        if not isinstance(self.production_eligible, bool) or self.production_eligible:
            raise ValidationError("Phase 2-A separation evidence is never production-eligible")
        if not isinstance(self.outputs, tuple) or any(not isinstance(item, SeparationOutputReference) for item in self.outputs):
            raise ValidationError("lead execution outputs must be immutable references")
        if self.status == LeadExecutionStatus.SUCCEEDED:
            if self.execution_mode != SeparationExecutionMode.FAKE_FIXTURE:
                raise ValidationError("schema 1.0 permits successful outputs only from the Fake Fixture runner")
            roles = tuple(item.role for item in self.outputs)
            if roles != (SeparationOutputRole.LEAD, SeparationOutputRole.RESIDUAL) or self.failure_code is not None:
                raise ValidationError("successful separation requires ordered lead/residual outputs and no failure")
            if self.outputs[0].relative_path == self.outputs[1].relative_path:
                raise ValidationError("lead and residual outputs must use distinct paths")
            for output in self.outputs:
                if (
                    not output.relative_path.startswith("verified/")
                    or
                    output.sample_rate != self.sample_rate or output.channels != self.channels
                    or output.sample_count != self.render_span.length
                ):
                    raise ValidationError("successful separation requires verified output with matching metadata")
        elif self.status == LeadExecutionStatus.PREFLIGHT_PASSED:
            if (
                self.execution_mode != SeparationExecutionMode.STATIC_PREFLIGHT
                or self.outputs
                or self.failure_code is not None
            ):
                raise ValidationError("passed static preflight cannot carry outputs or failure")
        elif (
            self.outputs
            or not isinstance(self.failure_code, LeadFailureCode)
            or (
                self.status == LeadExecutionStatus.BLOCKED
                and self.execution_mode != SeparationExecutionMode.STATIC_PREFLIGHT
            )
        ):
            raise ValidationError("blocked/failed/cancelled separation requires one failure code and no outputs")
        if self.execution_mode == SeparationExecutionMode.STATIC_PREFLIGHT and self.outputs:
            raise ValidationError("static preflight can never publish audio outputs")
        if not isinstance(self.started_at, str) or not self.started_at or not isinstance(self.finished_at, str) or not self.finished_at:
            raise ValidationError("lead execution timestamps are required")
        for flag_name in ("checkpoint_loaded", "network_accessed", "auto_downloaded"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValidationError(f"{flag_name} must be boolean")
        if self.checkpoint_loaded:
            raise ValidationError("Phase 2-A contract cannot record a loaded checkpoint")
        if self.network_accessed or self.auto_downloaded:
            raise ValidationError("separation execution must be offline and cannot auto-download assets")

    def validate_request_binding(self, request: SeparationRequest) -> None:
        """Bind execution evidence to the exact request, model asset, and runtime."""

        if not isinstance(request, SeparationRequest):
            raise ValidationError("lead execution binding requires SeparationRequest")
        decision_hash = request.routing_decision.sha256() if request.routing_decision is not None else None
        if (
            self.request_id != request.request_id
            or self.job_id != request.job_id
            or self.project_id != request.project_id
            or self.request_sha256 != request.sha256()
            or self.task != request.task
            or self.routing_decision_sha256 != decision_hash
            or self.model_id != request.model_id
            or self.model_sha256 != request.model_asset_sha256
            or self.runtime_profile_id != request.runtime_profile_id
            or self.runtime_profile_sha256 != request.runtime_profile_sha256
            or self.render_span != request.render_span
            or self.input_sha256 != request.input_audio.sha256_digest
            or self.input_parent_execution_sha256 != request.input_parent_execution_sha256
            or self.sample_rate != request.input_audio.sample_rate
            or self.channels != (request.input_audio.channels if request.preserve_stereo else 1)
        ):
            raise ValidationError("lead execution manifest is not bound to its separation request")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        expected = {field.name[:-5] if field.name.endswith("_json") else field.name for field in fields(cls)}
        data = _strict_keys(value, expected, "LeadExtractionExecutionManifest")
        return cls(
            schema_version=data["schema_version"], execution_id=data["execution_id"], request_id=data["request_id"],
            job_id=data["job_id"], project_id=data["project_id"], request_sha256=data["request_sha256"],
            task=SeparationTask(data["task"]), routing_decision_sha256=data["routing_decision_sha256"],
            model_id=data["model_id"], model_sha256=data["model_sha256"], runtime_profile_id=data["runtime_profile_id"],
            runtime_profile_sha256=data["runtime_profile_sha256"], runtime_version=data["runtime_version"],
            render_span=_span_from_dict(data["render_span"], "render_span"), input_sha256=data["input_sha256"],
            input_parent_execution_sha256=data["input_parent_execution_sha256"],
            outputs=tuple(SeparationOutputReference.from_dict(item) for item in data["outputs"]),
            sample_rate=data["sample_rate"], channels=data["channels"], latency_samples=data["latency_samples"],
            gain_applied_db=data["gain_applied_db"],
            provenance_json=json.dumps(data["provenance"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
            execution_mode=SeparationExecutionMode(data["execution_mode"]),
            status=LeadExecutionStatus(data["status"]), production_eligible=data["production_eligible"],
            failure_code=(LeadFailureCode(data["failure_code"]) if data["failure_code"] is not None else None),
            started_at=data["started_at"], finished_at=data["finished_at"], checkpoint_loaded=data["checkpoint_loaded"],
            network_accessed=data["network_accessed"], auto_downloaded=data["auto_downloaded"],
        )


@dataclass(frozen=True, slots=True)
class SeparationResult(CanonicalContract):
    request_id: str
    job_id: str
    project_id: str
    request_sha256: str
    lead_path: str
    residual_path: str
    manifest: LeadExtractionExecutionManifest
    execution_mode: SeparationExecutionMode
    model_sha256: str
    runtime_version: str
    sample_rate: int
    channels: int
    latency_samples: int
    gain_applied_db: float
    provenance_json: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.request_id, "separation result request ID"), (self.job_id, "separation result job ID"),
            (self.project_id, "separation result project ID"),
        ):
            _require_identifier(value, field)
        _require_sha256(self.request_sha256, "separation result request hash")
        _require_sha256(self.model_sha256, "separation result model hash")
        _relative_wav_path(self.lead_path, "lead_path")
        _relative_wav_path(self.residual_path, "residual_path")
        if self.lead_path == self.residual_path:
            raise ValidationError("lead and residual outputs must use distinct paths")
        if (
            not isinstance(self.manifest, LeadExtractionExecutionManifest)
            or self.manifest.status != LeadExecutionStatus.SUCCEEDED
            or self.manifest.execution_mode != SeparationExecutionMode.FAKE_FIXTURE
            or self.manifest.production_eligible
        ):
            raise ValidationError("SeparationResult requires a successful immutable execution manifest")
        if self.execution_mode != SeparationExecutionMode.FAKE_FIXTURE or self.execution_mode != self.manifest.execution_mode:
            raise ValidationError("schema 1.0 SeparationResult must remain explicit Fake Fixture evidence")
        if (
            self.manifest.request_id != self.request_id or self.manifest.job_id != self.job_id
            or self.manifest.project_id != self.project_id or self.manifest.request_sha256 != self.request_sha256
            or self.manifest.model_sha256 != self.model_sha256 or self.manifest.runtime_version != self.runtime_version
            or self.manifest.sample_rate != self.sample_rate or self.manifest.channels != self.channels
            or self.manifest.latency_samples != self.latency_samples
            or float(self.manifest.gain_applied_db) != float(self.gain_applied_db)
        ):
            raise ValidationError("SeparationResult metadata is not bound to its execution manifest")
        output_by_role = {item.role: item for item in self.manifest.outputs}
        if (
            output_by_role[SeparationOutputRole.LEAD].relative_path != self.lead_path
            or output_by_role[SeparationOutputRole.RESIDUAL].relative_path != self.residual_path
        ):
            raise ValidationError("SeparationResult paths do not match the execution manifest")
        if not isinstance(self.runtime_version, str) or not self.runtime_version.strip():
            raise ValidationError("separation result runtime version is required")
        if (
            self.sample_rate not in CANONICAL_SAMPLE_RATES
            or not isinstance(self.channels, int)
            or isinstance(self.channels, bool)
            or self.channels not in {1, 2}
        ):
            raise ValidationError("separation result audio format is invalid")
        _require_positive_int(self.latency_samples, "separation result latency", allow_zero=True)
        if not isinstance(self.gain_applied_db, (int, float)) or isinstance(self.gain_applied_db, bool) or not math.isfinite(self.gain_applied_db):
            raise ValidationError("separation result gain must be finite")
        if _strict_object_json(self.provenance_json, "separation result provenance") != _strict_object_json(
            self.manifest.provenance_json, "lead execution provenance"
        ):
            raise ValidationError("SeparationResult provenance does not match the execution manifest")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        expected = {
            "request_id", "job_id", "project_id", "request_sha256", "lead_path", "residual_path", "manifest",
            "execution_mode", "model_sha256", "runtime_version", "sample_rate", "channels", "latency_samples",
            "gain_applied_db", "provenance",
        }
        data = _strict_keys(value, expected, "SeparationResult")
        return cls(
            request_id=data["request_id"], job_id=data["job_id"], project_id=data["project_id"],
            request_sha256=data["request_sha256"], lead_path=data["lead_path"], residual_path=data["residual_path"],
            manifest=LeadExtractionExecutionManifest.from_dict(data["manifest"]),
            execution_mode=SeparationExecutionMode(data["execution_mode"]), model_sha256=data["model_sha256"],
            runtime_version=data["runtime_version"], sample_rate=data["sample_rate"], channels=data["channels"],
            latency_samples=data["latency_samples"], gain_applied_db=data["gain_applied_db"],
            provenance_json=json.dumps(data["provenance"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )
