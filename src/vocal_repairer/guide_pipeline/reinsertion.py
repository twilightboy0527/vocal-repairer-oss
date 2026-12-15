from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from hashlib import sha256
import json
import re

from ..artifacts import sha256_bytes
from ..audio import INT16_MAX, INT16_MIN, PCM16Audio, _blend_alpha, _round_half_even, decode_pcm16_wav, encode_pcm16_wav
from ..domain import RepairSpans, SampleSpan
from ..errors import ValidationError
from .audio import apply_delta_reinsertion


_JOB_ID = re.compile(r"^job_[0-9a-f]{32}$")
_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_LOGICAL_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
MAX_DELTA_WAV_BYTES = 512 * 1024 * 1024


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be an uppercase SHA-256")


def _strict_span(value: object, field: str) -> SampleSpan:
    if not isinstance(value, dict) or set(value) != {"start_sample", "end_sample"}:
        raise ValidationError(f"{field} has unknown or missing fields")
    return SampleSpan(value["start_sample"], value["end_sample"])


class DeltaBaseAudioRole(StrEnum):
    CURRENT_COVER_DRY_VOCAL = "current_cover_dry_vocal"
    ORIGINAL_FULL_MIX = "original_full_mix"


class DeltaApplicationMode(StrEnum):
    SINGLE_PASS_NON_OVERLAPPING = "single_pass_non_overlapping"
    COMPOSITE_SINGLE_PASS = "composite_single_pass"


@dataclass(frozen=True, slots=True)
class DeltaReinsertionManifest:
    """Immutable evidence for one host-validated delta reinsertion."""

    schema_version: str
    job_id: str
    project_id: str
    repair_region_id: str
    base_artifact_id: str
    base_audio_role: DeltaBaseAudioRole
    estimated_lead_artifact_id: str
    repaired_lead_artifact_id: str
    semantic_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan
    base_audio_span: SampleSpan
    base_audio_sha256: str
    estimated_lead_parent_audio_sha256: str
    original_estimated_lead_sha256: str
    repaired_lead_sha256: str
    estimated_lead_execution_manifest_sha256: str
    repaired_lead_execution_record_sha256: str
    output_sha256: str
    output_byte_size: int
    sample_rate: int
    channels: int
    output_sample_count: int
    clipped_sample_count: int
    output_peak_absolute: int
    envelope: str = "phase1_linear_sample_exact"
    equation: str = "Y=X+w(t)*(L_repaired-L_hat)"
    alignment_policy: str = "prealigned_render_identity"
    gain_policy: str = "no_implicit_gain_adjustment"
    clipping_policy: str = "saturate_int16_and_record"
    estimated_lead_latency_compensation_samples: int = 0
    repaired_lead_latency_compensation_samples: int = 0
    estimated_lead_gain_adjustment_db: float = 0.0
    source_lineage_status: str = "hash_bound_unresolved"
    candidate_publish_compatible: bool = False
    output_purpose: str = "preview_or_export_derivative"
    outside_blend_preserved: bool = True
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.delta-reinsertion/1.0":
            raise ValidationError("delta reinsertion manifest version is unsupported")
        if not _JOB_ID.fullmatch(self.job_id):
            raise ValidationError("delta reinsertion job_id is invalid")
        for value, field in (
            (self.project_id, "project ID"),
            (self.repair_region_id, "repair region ID"),
            (self.base_artifact_id, "base artifact ID"),
            (self.estimated_lead_artifact_id, "estimated lead artifact ID"),
            (self.repaired_lead_artifact_id, "repaired lead artifact ID"),
        ):
            if not isinstance(value, str) or not _LOGICAL_ID.fullmatch(value):
                raise ValidationError(f"delta {field} is invalid")
        if not isinstance(self.base_audio_role, DeltaBaseAudioRole):
            raise ValidationError("delta base audio role is invalid")
        RepairSpans(self.semantic_span, self.render_span, self.blend_span)
        if not self.base_audio_span.contains(self.render_span):
            raise ValidationError("delta base_audio_span must contain render_span")
        for field, value in (
            ("base audio hash", self.base_audio_sha256),
            ("estimated lead parent hash", self.estimated_lead_parent_audio_sha256),
            ("estimated lead hash", self.original_estimated_lead_sha256),
            ("repaired lead hash", self.repaired_lead_sha256),
            ("estimated lead execution manifest hash", self.estimated_lead_execution_manifest_sha256),
            ("repaired lead execution record hash", self.repaired_lead_execution_record_sha256),
            ("output hash", self.output_sha256),
        ):
            _require_sha256(value, field)
        if (
            self.sample_rate not in (44_100, 48_000)
            or not isinstance(self.channels, int)
            or isinstance(self.channels, bool)
            or self.channels not in (1, 2)
        ):
            raise ValidationError("delta reinsertion output must use a canonical rate and mono/stereo PCM")
        if (
            not isinstance(self.output_byte_size, int)
            or isinstance(self.output_byte_size, bool)
            or self.output_byte_size <= 0
            or not isinstance(self.output_sample_count, int)
            or isinstance(self.output_sample_count, bool)
            or self.output_sample_count != self.base_audio_span.length
            or not isinstance(self.clipped_sample_count, int)
            or isinstance(self.clipped_sample_count, bool)
            or self.clipped_sample_count < 0
            or not isinstance(self.output_peak_absolute, int)
            or isinstance(self.output_peak_absolute, bool)
            or not 0 <= self.output_peak_absolute <= 32_768
            or self.clipped_sample_count > self.output_sample_count * self.channels
        ):
            raise ValidationError("delta reinsertion output size or duration is invalid")
        if self.envelope != "phase1_linear_sample_exact" or self.equation != "Y=X+w(t)*(L_repaired-L_hat)":
            raise ValidationError("delta reinsertion algorithm identity is invalid")
        if (
            self.alignment_policy != "prealigned_render_identity"
            or self.gain_policy != "no_implicit_gain_adjustment"
            or self.clipping_policy != "saturate_int16_and_record"
        ):
            raise ValidationError("delta reinsertion alignment, gain, or clipping policy is invalid")
        if (
            self.estimated_lead_parent_audio_sha256 != self.base_audio_sha256
            or not isinstance(self.estimated_lead_latency_compensation_samples, int)
            or isinstance(self.estimated_lead_latency_compensation_samples, bool)
            or self.estimated_lead_latency_compensation_samples != 0
            or not isinstance(self.repaired_lead_latency_compensation_samples, int)
            or isinstance(self.repaired_lead_latency_compensation_samples, bool)
            or self.repaired_lead_latency_compensation_samples != 0
            or not isinstance(self.estimated_lead_gain_adjustment_db, (int, float))
            or isinstance(self.estimated_lead_gain_adjustment_db, bool)
            or self.estimated_lead_gain_adjustment_db != 0
            or self.source_lineage_status != "hash_bound_unresolved"
        ):
            raise ValidationError("delta inputs must be prealigned and hash-bound to unresolved upstream lineage")
        if (
            not isinstance(self.candidate_publish_compatible, bool)
            or self.candidate_publish_compatible
            or self.output_purpose != "preview_or_export_derivative"
        ):
            raise ValidationError("delta derivative cannot enter the Phase 1 Candidate compositor")
        if not isinstance(self.outside_blend_preserved, bool) or not self.outside_blend_preserved:
            raise ValidationError("delta reinsertion must preserve every sample outside blend_span")
        if (
            not isinstance(self.checkpoint_loading_permitted, bool)
            or not isinstance(self.production_approved, bool)
            or self.checkpoint_loading_permitted
            or self.production_approved
        ):
            raise ValidationError("Phase 2-A delta evidence cannot grant model or production approval")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "project_id": self.project_id,
            "repair_region_id": self.repair_region_id,
            "base_artifact_id": self.base_artifact_id,
            "base_audio_role": self.base_audio_role.value,
            "estimated_lead_artifact_id": self.estimated_lead_artifact_id,
            "repaired_lead_artifact_id": self.repaired_lead_artifact_id,
            "semantic_span": self.semantic_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "blend_span": self.blend_span.to_dict(),
            "base_audio_span": self.base_audio_span.to_dict(),
            "base_audio_sha256": self.base_audio_sha256,
            "estimated_lead_parent_audio_sha256": self.estimated_lead_parent_audio_sha256,
            "original_estimated_lead_sha256": self.original_estimated_lead_sha256,
            "repaired_lead_sha256": self.repaired_lead_sha256,
            "estimated_lead_execution_manifest_sha256": self.estimated_lead_execution_manifest_sha256,
            "repaired_lead_execution_record_sha256": self.repaired_lead_execution_record_sha256,
            "output_sha256": self.output_sha256,
            "output_byte_size": self.output_byte_size,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "output_sample_count": self.output_sample_count,
            "clipped_sample_count": self.clipped_sample_count,
            "output_peak_absolute": self.output_peak_absolute,
            "envelope": self.envelope,
            "equation": self.equation,
            "alignment_policy": self.alignment_policy,
            "gain_policy": self.gain_policy,
            "clipping_policy": self.clipping_policy,
            "estimated_lead_latency_compensation_samples": self.estimated_lead_latency_compensation_samples,
            "repaired_lead_latency_compensation_samples": self.repaired_lead_latency_compensation_samples,
            "estimated_lead_gain_adjustment_db": self.estimated_lead_gain_adjustment_db,
            "source_lineage_status": self.source_lineage_status,
            "candidate_publish_compatible": self.candidate_publish_compatible,
            "output_purpose": self.output_purpose,
            "outside_blend_preserved": self.outside_blend_preserved,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: object) -> "DeltaReinsertionManifest":
        expected = {field.name for field in fields(cls)}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("delta reinsertion manifest has unknown or missing fields")
        data = dict(value)
        data["base_audio_role"] = DeltaBaseAudioRole(data["base_audio_role"])
        for name in ("semantic_span", "render_span", "blend_span", "base_audio_span"):
            data[name] = _strict_span(data[name], name)
        return cls(**data)


@dataclass(frozen=True, slots=True)
class VerifiedDeltaReinsertion:
    wav_bytes: bytes
    audio: PCM16Audio
    manifest: DeltaReinsertionManifest

    def __post_init__(self) -> None:
        if encode_pcm16_wav(self.audio) != self.wav_bytes:
            raise ValidationError("verified delta WAV bytes differ from decoded audio")
        if sha256_bytes(self.wav_bytes) != self.manifest.output_sha256:
            raise ValidationError("verified delta output differs from its manifest")
        peak = max((abs(sample) for sample in self.audio.samples), default=0)
        if (
            len(self.wav_bytes) != self.manifest.output_byte_size
            or self.audio.sample_rate != self.manifest.sample_rate
            or self.audio.channels != self.manifest.channels
            or self.audio.frame_count != self.manifest.output_sample_count
            or peak != self.manifest.output_peak_absolute
        ):
            raise ValidationError("verified delta audio metadata differs from its manifest")


@dataclass(frozen=True, slots=True)
class DeltaApplicationBinding:
    delta_manifest_sha256: str
    output_sha256: str
    blend_span: SampleSpan

    def __post_init__(self) -> None:
        _require_sha256(self.delta_manifest_sha256, "delta manifest hash")
        _require_sha256(self.output_sha256, "delta output hash")
        if not isinstance(self.blend_span, SampleSpan):
            raise ValidationError("delta application requires blend_span")

    def to_dict(self) -> dict[str, object]:
        return {
            "delta_manifest_sha256": self.delta_manifest_sha256,
            "output_sha256": self.output_sha256,
            "blend_span": self.blend_span.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class DeltaApplicationPlan:
    """Immutable guard against destructive sequencing and double application."""

    schema_version: str
    base_audio_sha256: str
    base_audio_span: SampleSpan
    sample_rate: int
    channels: int
    mode: DeltaApplicationMode
    composite_region_id: str | None
    applications: tuple[DeltaApplicationBinding, ...]
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.delta-application-plan/1.0":
            raise ValidationError("delta application plan version is unsupported")
        _require_sha256(self.base_audio_sha256, "delta plan base hash")
        if not isinstance(self.base_audio_span, SampleSpan):
            raise ValidationError("delta application plan requires a base span")
        if self.sample_rate not in (44_100, 48_000) or self.channels not in (1, 2):
            raise ValidationError("delta application plan format is unsupported")
        if not isinstance(self.mode, DeltaApplicationMode):
            raise ValidationError("delta application mode is invalid")
        if not isinstance(self.applications, tuple) or not self.applications:
            raise ValidationError("delta application plan must contain immutable applications")
        if any(not isinstance(item, DeltaApplicationBinding) for item in self.applications):
            raise ValidationError("delta application binding is invalid")
        hashes = [item.delta_manifest_sha256 for item in self.applications]
        outputs = [item.output_sha256 for item in self.applications]
        if len(hashes) != len(set(hashes)) or len(outputs) != len(set(outputs)):
            raise ValidationError("the same delta cannot be applied twice")
        for item in self.applications:
            if not self.base_audio_span.contains(item.blend_span):
                raise ValidationError("delta blend span is outside its frozen base")
        overlaps = any(
            left.blend_span.overlaps(right.blend_span)
            for index, left in enumerate(self.applications)
            for right in self.applications[index + 1 :]
        )
        if overlaps:
            if self.mode != DeltaApplicationMode.COMPOSITE_SINGLE_PASS:
                raise ValidationError("overlapping deltas require an explicit Composite Repair Region")
            if not isinstance(self.composite_region_id, str) or not re.fullmatch(
                r"composite_[0-9a-f]{32}", self.composite_region_id
            ):
                raise ValidationError("composite delta plan requires a Composite Repair Region ID")
        elif self.mode != DeltaApplicationMode.SINGLE_PASS_NON_OVERLAPPING or self.composite_region_id is not None:
            raise ValidationError("non-overlapping deltas must use the non-overlapping single-pass mode")
        if self.checkpoint_loading_permitted or self.production_approved:
            raise ValidationError("delta planning cannot grant model or production approval")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "base_audio_sha256": self.base_audio_sha256,
            "base_audio_span": self.base_audio_span.to_dict(),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "mode": self.mode.value,
            "composite_region_id": self.composite_region_id,
            "applications": [item.to_dict() for item in self.applications],
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
        }

    def sha256(self) -> str:
        return sha256(
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest().upper()


def plan_delta_applications(
    manifests: tuple[DeltaReinsertionManifest, ...],
    *,
    composite_region_id: str | None = None,
) -> DeltaApplicationPlan:
    if not isinstance(manifests, tuple) or not manifests or any(
        not isinstance(item, DeltaReinsertionManifest) for item in manifests
    ):
        raise ValidationError("delta planner requires immutable verified manifests")
    base = manifests[0]
    for item in manifests[1:]:
        if (
            item.base_audio_sha256 != base.base_audio_sha256
            or item.base_audio_span != base.base_audio_span
            or item.sample_rate != base.sample_rate
            or item.channels != base.channels
        ):
            raise ValidationError("all planned deltas must target one frozen base identity")
    bindings = tuple(
        DeltaApplicationBinding(item.sha256(), item.output_sha256, item.blend_span)
        for item in sorted(manifests, key=lambda value: (value.blend_span.start_sample, value.sha256()))
    )
    overlaps = any(
        left.blend_span.overlaps(right.blend_span)
        for index, left in enumerate(bindings)
        for right in bindings[index + 1 :]
    )
    if overlaps and composite_region_id is None:
        raise ValidationError("overlapping deltas must be composed before application")
    return DeltaApplicationPlan(
        schema_version="vocal-repairer.delta-application-plan/1.0",
        base_audio_sha256=base.base_audio_sha256,
        base_audio_span=base.base_audio_span,
        sample_rate=base.sample_rate,
        channels=base.channels,
        mode=(
            DeltaApplicationMode.COMPOSITE_SINGLE_PASS
            if overlaps
            else DeltaApplicationMode.SINGLE_PASS_NON_OVERLAPPING
        ),
        composite_region_id=composite_region_id if overlaps else None,
        applications=bindings,
    )


def render_verified_delta_reinsertion(
    *,
    job_id: str,
    project_id: str,
    repair_region_id: str,
    base_artifact_id: str,
    base_audio_role: DeltaBaseAudioRole,
    estimated_lead_artifact_id: str,
    repaired_lead_artifact_id: str,
    base_audio_wav: bytes,
    original_estimated_lead_wav: bytes,
    repaired_lead_wav: bytes,
    expected_base_audio_sha256: str,
    estimated_lead_parent_audio_sha256: str,
    expected_original_estimated_lead_sha256: str,
    expected_repaired_lead_sha256: str,
    estimated_lead_execution_manifest_sha256: str,
    repaired_lead_execution_record_sha256: str,
    semantic_span: SampleSpan,
    render_span: SampleSpan,
    blend_span: SampleSpan,
    base_audio_span: SampleSpan,
) -> VerifiedDeltaReinsertion:
    """Validate three bound WAVs, apply delta, and return immutable evidence.

    This host-side function performs no separation or model inference. It only
    accepts already-produced, checksum-bound PCM16 artifacts.
    """

    for payload, field in (
        (base_audio_wav, "base audio"),
        (original_estimated_lead_wav, "estimated lead"),
        (repaired_lead_wav, "repaired lead"),
    ):
        if not isinstance(payload, bytes) or not payload or len(payload) > MAX_DELTA_WAV_BYTES:
            raise ValidationError(f"{field} is missing or exceeds the delta artifact limit")
    _require_sha256(estimated_lead_parent_audio_sha256, "estimated lead parent audio")
    _require_sha256(estimated_lead_execution_manifest_sha256, "estimated lead execution manifest")
    _require_sha256(repaired_lead_execution_record_sha256, "repaired lead execution record")
    if not isinstance(base_audio_role, DeltaBaseAudioRole):
        raise ValidationError("delta base audio role must be explicit")
    if estimated_lead_parent_audio_sha256 != expected_base_audio_sha256:
        raise ValidationError("L_hat must be derived from the same frozen X artifact")

    expected = (
        (base_audio_wav, expected_base_audio_sha256, "base audio"),
        (original_estimated_lead_wav, expected_original_estimated_lead_sha256, "estimated lead"),
        (repaired_lead_wav, expected_repaired_lead_sha256, "repaired lead"),
    )
    for payload, digest, field in expected:
        _require_sha256(digest, field)
        if not isinstance(payload, bytes) or not payload or sha256_bytes(payload) != digest:
            raise ValidationError(f"{field} checksum does not match the frozen binding")
    try:
        original = decode_pcm16_wav(base_audio_wav)
        estimated = decode_pcm16_wav(original_estimated_lead_wav)
        repaired = decode_pcm16_wav(repaired_lead_wav)
    except Exception as exc:
        raise ValidationError("delta reinsertion inputs must be readable PCM16 WAV") from exc

    result = apply_delta_reinsertion(
        original,
        estimated,
        repaired,
        semantic_span=semantic_span,
        render_span=render_span,
        blend_span=blend_span,
        original_audio_span=base_audio_span,
    )
    spans = RepairSpans(semantic_span, render_span, blend_span)
    clipped_sample_count = 0
    for project_sample in range(blend_span.start_sample, blend_span.end_sample):
        weight_numerator, weight_denominator = _blend_alpha(project_sample, spans)
        original_frame = project_sample - base_audio_span.start_sample
        lead_frame = project_sample - render_span.start_sample
        for channel in range(original.channels):
            original_index = original_frame * original.channels + channel
            lead_index = lead_frame * original.channels + channel
            delta = repaired.samples[lead_index] - estimated.samples[lead_index]
            raw = original.samples[original_index] + _round_half_even(
                delta * weight_numerator,
                weight_denominator,
            )
            if raw < INT16_MIN or raw > INT16_MAX:
                clipped_sample_count += 1
    for project_sample in range(base_audio_span.start_sample, base_audio_span.end_sample):
        if blend_span.start_sample <= project_sample < blend_span.end_sample:
            continue
        frame = project_sample - base_audio_span.start_sample
        start = frame * original.channels
        end = start + original.channels
        if result.samples[start:end] != original.samples[start:end]:
            raise ValidationError("delta reinsertion changed a sample outside blend_span")

    output_wav = encode_pcm16_wav(result)
    manifest = DeltaReinsertionManifest(
        schema_version="vocal-repairer.delta-reinsertion/1.0",
        job_id=job_id,
        project_id=project_id,
        repair_region_id=repair_region_id,
        base_artifact_id=base_artifact_id,
        base_audio_role=base_audio_role,
        estimated_lead_artifact_id=estimated_lead_artifact_id,
        repaired_lead_artifact_id=repaired_lead_artifact_id,
        semantic_span=semantic_span,
        render_span=render_span,
        blend_span=blend_span,
        base_audio_span=base_audio_span,
        base_audio_sha256=expected_base_audio_sha256,
        estimated_lead_parent_audio_sha256=estimated_lead_parent_audio_sha256,
        original_estimated_lead_sha256=expected_original_estimated_lead_sha256,
        repaired_lead_sha256=expected_repaired_lead_sha256,
        estimated_lead_execution_manifest_sha256=estimated_lead_execution_manifest_sha256,
        repaired_lead_execution_record_sha256=repaired_lead_execution_record_sha256,
        output_sha256=sha256_bytes(output_wav),
        output_byte_size=len(output_wav),
        sample_rate=result.sample_rate,
        channels=result.channels,
        output_sample_count=result.frame_count,
        clipped_sample_count=clipped_sample_count,
        output_peak_absolute=max((abs(sample) for sample in result.samples), default=0),
    )
    return VerifiedDeltaReinsertion(output_wav, result, manifest)
