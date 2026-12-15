"""Model-free, fail-closed quality primitives for local vocal repair.

This module deliberately does not know how candidates are generated.  It only
compares decoded PCM16 signals and records immutable evaluation evidence.  In
particular, hashes are provenance fingerprints; direct sample comparison is the
primary locality check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
import math
from typing import Callable, Iterable, Sequence

from .audio import PCM16Audio, encode_pcm16_wav
from .domain import CANONICAL_SAMPLE_RATES, RepairSpans, SampleSpan, utc_now
from .errors import ValidationError


QUALITY_SCHEMA_VERSION = "vocal-repairer.candidate-quality/1.0"
BENCHMARK_SCHEMA_VERSION = "vocal-repairer.synthetic-benchmark/1.0"
HUMAN_REVIEW_QUESTION = "どちらが元の歌唱を保ったまま、発音を正しく修正できていますか？"
GENERATED_REQUIRED_HARD_GATES = frozenset(
    {
        "technical_validity",
        "phoneme_correction",
        "boundary_integrity",
        "locality",
        "severe_backing_destruction",
        "clipping_invalid_pcm",
        "stale_mismatched_evidence",
    }
)
NO_OP_REQUIRED_HARD_GATES = frozenset({"technical_validity", "zero_delta_integrity"})
CALIBRATION_REQUIRED_RELEASE_GATES = frozenset(
    {"phoneme_correction", "boundary_integrity", "severe_backing_destruction"}
)


def _nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string")


def _sha(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789ABCDEF" for ch in value):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _parsed_timestamp(value: str, field: str) -> datetime:
    _nonempty(value, field)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} must include a timezone")
    return parsed


def _timestamp(value: str, field: str) -> None:
    _parsed_timestamp(value, field)


def pcm_sha256(audio: PCM16Audio) -> str:
    """Fingerprint the explicit PCM WAV representation (not exported-file identity)."""

    return sha256(encode_pcm16_wav(audio)).hexdigest().upper()


def _span_within(span: SampleSpan, sample_count: int, field: str) -> None:
    if span.end_sample > sample_count:
        raise ValidationError(f"{field} exceeds the PCM sample timeline")


def normalize_spans(spans: Iterable[SampleSpan], sample_count: int) -> tuple[SampleSpan, ...]:
    """Sort and union overlapping/adjacent half-open spans deterministically."""

    supplied = tuple(spans)
    if any(not isinstance(item, SampleSpan) for item in supplied):
        raise ValidationError("blend spans must contain SampleSpan values")
    items = sorted(supplied, key=lambda item: (item.start_sample, item.end_sample))
    if not items:
        raise ValidationError("at least one blend span is required")
    for item in items:
        _span_within(item, sample_count, "blend span")
    merged: list[SampleSpan] = []
    for item in items:
        if merged and item.start_sample <= merged[-1].end_sample:
            merged[-1] = SampleSpan(merged[-1].start_sample, max(merged[-1].end_sample, item.end_sample))
        else:
            merged.append(item)
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class PcmComparisonContract:
    """Explicit alignment/format contract; implicit transforms are forbidden."""

    sample_rate: int
    channel_count: int
    sample_count: int
    alignment_offset_samples: int
    channel_matrix: tuple[tuple[int, ...], ...]
    resampling: str = "NONE"
    normalization: str = "NONE"
    dithering: str = "NONE"

    def __post_init__(self) -> None:
        if self.sample_rate not in CANONICAL_SAMPLE_RATES or self.channel_count not in (1, 2) or self.sample_count < 1:
            raise ValidationError("invalid PCM comparison dimensions")
        if self.alignment_offset_samples != 0:
            raise ValidationError("quality comparison requires explicit zero-sample alignment")
        identity = tuple(
            tuple(1 if row == column else 0 for column in range(self.channel_count))
            for row in range(self.channel_count)
        )
        if self.channel_matrix != identity:
            raise ValidationError("quality comparison requires an explicit identity channel matrix")
        if (self.resampling, self.normalization, self.dithering) != ("NONE", "NONE", "NONE"):
            raise ValidationError("hidden resampling, normalization, and dithering are forbidden")

    @classmethod
    def identity(cls, audio: PCM16Audio) -> "PcmComparisonContract":
        matrix = tuple(
            tuple(1 if row == column else 0 for column in range(audio.channels))
            for row in range(audio.channels)
        )
        return cls(audio.sample_rate, audio.channels, audio.frame_count, 0, matrix)


@dataclass(frozen=True, slots=True)
class CcrDiagnostic:
    """Project-specific change containment ratio; never a hard locality gate."""

    ratio: float | None
    outside_change_energy: int
    inside_change_energy: int
    outside_reference_energy: int
    inside_reference_energy: int
    channel_ratios: tuple[float | None, ...]
    blend_coverage_fraction: float
    status: str
    reference_energy_status: str
    scalar_safe_for_gate: bool = False
    diagnostic_only: bool = True

    def __post_init__(self) -> None:
        for value, field in (
            (self.outside_change_energy, "outside_change_energy"),
            (self.inside_change_energy, "inside_change_energy"),
            (self.outside_reference_energy, "outside_reference_energy"),
            (self.inside_reference_energy, "inside_reference_energy"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValidationError(f"{field} must be a non-negative integer")
        if self.ratio is not None and (not isinstance(self.ratio, (int, float)) or isinstance(self.ratio, bool) or not math.isfinite(self.ratio)):
            raise ValidationError("CCR ratio must be finite or null")
        if not 0 <= self.blend_coverage_fraction <= 1:
            raise ValidationError("CCR blend coverage must be between zero and one")
        if self.scalar_safe_for_gate or not self.diagnostic_only:
            raise ValidationError("CCR is diagnostic-only and cannot become a hard gate")

    def to_dict(self) -> dict[str, object]:
        return {
            "ratio": self.ratio,
            "outside_change_energy": self.outside_change_energy,
            "inside_change_energy": self.inside_change_energy,
            "outside_reference_energy": self.outside_reference_energy,
            "inside_reference_energy": self.inside_reference_energy,
            "channel_ratios": list(self.channel_ratios),
            "blend_coverage_fraction": self.blend_coverage_fraction,
            "status": self.status,
            "reference_energy_status": self.reference_energy_status,
            "scalar_safe_for_gate": self.scalar_safe_for_gate,
            "diagnostic_only": self.diagnostic_only,
        }


@dataclass(frozen=True, slots=True)
class LocalityReport:
    semantic_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan
    effective_blend_spans: tuple[SampleSpan, ...]
    actual_edit_span: SampleSpan | None
    contamination_span: SampleSpan | None
    stable_left_anchor: SampleSpan | None
    stable_right_anchor: SampleSpan | None
    channel_count: int
    sample_rate: int
    sample_count: int
    outside_sample_equal: bool
    outside_samples_compared: int
    max_abs_error_outside: int
    rms_error_outside: float
    stft_error_outside: float | None
    input_pcm_sha256: str
    output_pcm_sha256: str
    ccr: CcrDiagnostic
    validation_method: str = "DIRECT_PCM_SAMPLE_EQUALITY"
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.validation_method != "DIRECT_PCM_SAMPLE_EQUALITY":
            raise ValidationError("direct PCM equality must remain the primary locality validator")
        if self.outside_samples_compared < 0 or self.max_abs_error_outside < 0:
            raise ValidationError("locality error evidence cannot be negative")
        if not math.isfinite(self.rms_error_outside) or self.rms_error_outside < 0:
            raise ValidationError("rms_error_outside must be finite and non-negative")
        _sha(self.input_pcm_sha256, "input_pcm_sha256")
        _sha(self.output_pcm_sha256, "output_pcm_sha256")

    def to_dict(self) -> dict[str, object]:
        optional_span = lambda item: None if item is None else item.to_dict()
        return {
            "schema_version": self.schema_version,
            "semantic_span": self.semantic_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "blend_span": self.blend_span.to_dict(),
            "effective_blend_spans": [span.to_dict() for span in self.effective_blend_spans],
            "actual_edit_span": optional_span(self.actual_edit_span),
            "contamination_span": optional_span(self.contamination_span),
            "stable_left_anchor": optional_span(self.stable_left_anchor),
            "stable_right_anchor": optional_span(self.stable_right_anchor),
            "channel_count": self.channel_count,
            "sample_rate": self.sample_rate,
            "sample_count": self.sample_count,
            "outside_sample_equal": self.outside_sample_equal,
            "outside_samples_compared": self.outside_samples_compared,
            "max_abs_error_outside": self.max_abs_error_outside,
            "rms_error_outside": self.rms_error_outside,
            "stft_error_outside": self.stft_error_outside,
            "input_pcm_sha256": self.input_pcm_sha256,
            "output_pcm_sha256": self.output_pcm_sha256,
            "ccr": self.ccr.to_dict(),
            "validation_method": self.validation_method,
        }


def validate_outside_blend(
    source: PCM16Audio,
    candidate: PCM16Audio,
    *,
    spans: RepairSpans,
    blend_spans: Sequence[SampleSpan] | None = None,
    contract: PcmComparisonContract,
    contamination_span: SampleSpan | None = None,
    stable_left_anchor: SampleSpan | None = None,
    stable_right_anchor: SampleSpan | None = None,
) -> LocalityReport:
    """Compare every interleaved PCM sample outside the effective blend union."""

    if source.sample_rate != candidate.sample_rate or source.sample_rate != contract.sample_rate:
        raise ValidationError("sample-rate mismatch rejects locality evidence")
    if source.channels != candidate.channels or source.channels != contract.channel_count:
        raise ValidationError("channel-count mismatch rejects locality evidence")
    if source.frame_count != candidate.frame_count or source.frame_count != contract.sample_count:
        raise ValidationError("duration mismatch rejects locality evidence")
    # Re-run contract invariants even if a forged object bypassed construction.
    PcmComparisonContract(
        contract.sample_rate,
        contract.channel_count,
        contract.sample_count,
        contract.alignment_offset_samples,
        contract.channel_matrix,
        contract.resampling,
        contract.normalization,
        contract.dithering,
    )
    for name, span in (
        ("semantic_span", spans.semantic_span),
        ("render_span", spans.render_span),
        ("blend_span", spans.blend_span),
    ):
        _span_within(span, source.frame_count, name)
    effective = normalize_spans(blend_spans or (spans.blend_span,), source.frame_count)
    if not any(item.contains(spans.semantic_span) for item in effective):
        raise ValidationError("effective blend spans must contain semantic_span")
    if not all(spans.render_span.contains(item) for item in effective):
        raise ValidationError("effective blend spans must be contained by render_span")

    for field, value in (
        ("contamination_span", contamination_span),
        ("stable_left_anchor", stable_left_anchor),
        ("stable_right_anchor", stable_right_anchor),
    ):
        if value is not None:
            _span_within(value, source.frame_count, field)
    if stable_left_anchor is not None and stable_left_anchor.end_sample > effective[0].start_sample:
        raise ValidationError("stable_left_anchor must end before the effective blend union")
    if stable_right_anchor is not None and stable_right_anchor.start_sample < effective[-1].end_sample:
        raise ValidationError("stable_right_anchor must start after the effective blend union")

    channels = source.channels
    outside_error_squares = 0
    inside_error_squares = 0
    outside_reference_energy = 0
    inside_reference_energy = 0
    channel_outside = [0] * channels
    channel_inside = [0] * channels
    outside_count = 0
    max_outside = 0
    first_changed: int | None = None
    last_changed: int | None = None
    span_index = 0
    for frame in range(source.frame_count):
        while span_index < len(effective) and frame >= effective[span_index].end_sample:
            span_index += 1
        inside = span_index < len(effective) and effective[span_index].start_sample <= frame
        changed = False
        for channel in range(channels):
            index = frame * channels + channel
            difference = int(candidate.samples[index]) - int(source.samples[index])
            if difference:
                changed = True
            energy = difference * difference
            reference_energy = int(source.samples[index]) * int(source.samples[index])
            if inside:
                inside_error_squares += energy
                inside_reference_energy += reference_energy
                channel_inside[channel] += energy
            else:
                outside_count += 1
                outside_error_squares += energy
                outside_reference_energy += reference_energy
                channel_outside[channel] += energy
                max_outside = max(max_outside, abs(difference))
        if changed:
            first_changed = frame if first_changed is None else first_changed
            last_changed = frame

    actual = None if first_changed is None else SampleSpan(first_changed, last_changed + 1)  # type: ignore[operator]
    rms = math.sqrt(outside_error_squares / outside_count) if outside_count else 0.0
    ratio = outside_error_squares / inside_error_squares if inside_error_squares else None
    channel_ratios = tuple(
        outside / inside if inside else None
        for outside, inside in zip(channel_outside, channel_inside, strict=True)
    )
    if not outside_count:
        ccr_status = "UNDEFINED_NO_OUTSIDE_SAMPLES"
    elif not inside_error_squares:
        ccr_status = "UNDEFINED_ZERO_INSIDE_CHANGE"
    else:
        ccr_status = "DIAGNOSTIC_ONLY"
    coverage = sum(item.length for item in effective) / source.frame_count
    if inside_reference_energy == 0:
        reference_energy_status = "EXACT_SILENCE_INSIDE"
    else:
        # No arbitrary floor is introduced before dataset calibration.  A
        # non-zero but low-energy region therefore remains explicitly unknown.
        reference_energy_status = "NONZERO_REFERENCE_ENERGY_UNCALIBRATED"
    ccr = CcrDiagnostic(
        ratio,
        outside_error_squares,
        inside_error_squares,
        outside_reference_energy,
        inside_reference_energy,
        channel_ratios,
        coverage,
        ccr_status,
        reference_energy_status,
    )
    return LocalityReport(
        semantic_span=spans.semantic_span,
        render_span=spans.render_span,
        blend_span=spans.blend_span,
        effective_blend_spans=effective,
        actual_edit_span=actual,
        contamination_span=contamination_span,
        stable_left_anchor=stable_left_anchor,
        stable_right_anchor=stable_right_anchor,
        channel_count=channels,
        sample_rate=source.sample_rate,
        sample_count=source.frame_count,
        # No outside samples means no locality evidence, so fail closed rather
        # than treating an empty comparison as a passing equality proof.
        outside_sample_equal=outside_count > 0 and outside_error_squares == 0,
        outside_samples_compared=outside_count,
        max_abs_error_outside=max_outside,
        rms_error_outside=rms,
        stft_error_outside=None,
        input_pcm_sha256=pcm_sha256(source),
        output_pcm_sha256=pcm_sha256(candidate),
        ccr=ccr,
    )


class ThresholdSource(StrEnum):
    RESEARCH = "RESEARCH"
    DATASET_CALIBRATED = "DATASET_CALIBRATED"
    ENGINEERING_DEFAULT = "ENGINEERING_DEFAULT"
    UNKNOWN = "UNKNOWN"


class CalibrationStatus(StrEnum):
    CALIBRATED = "CALIBRATED"
    UNCALIBRATED = "UNCALIBRATED"


class EvaluatorEvidenceStatus(StrEnum):
    """Whether an evaluator observed a measurement or explicitly did not run."""

    MEASURED = "MEASURED"
    NOT_EVALUATED = "NOT_EVALUATED"


class AcceptancePolicyStatus(StrEnum):
    UNCALIBRATED = "UNCALIBRATED"
    ENGINEERING_DEFAULT = "ENGINEERING_DEFAULT"


class MetricCostTier(StrEnum):
    CHEAP = "CHEAP"
    MID = "MID"
    EXPENSIVE = "EXPENSIVE"


class MetricRequirement(StrEnum):
    REQUIRED = "REQUIRED"
    OPTIONAL = "OPTIONAL"


@dataclass(frozen=True, slots=True)
class EvaluatorObservation:
    """One immutable scalar/vector observation in evaluator-native units."""

    name: str
    unit: str
    values: tuple[float | int | bool | None, ...]

    def __post_init__(self) -> None:
        _nonempty(self.name, "evaluator observation name")
        _nonempty(self.unit, "evaluator observation unit")
        if not self.values:
            raise ValidationError("evaluator observation values cannot be empty")
        for value in self.values:
            if value is None or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValidationError("evaluator observation values must be finite numeric, boolean, or null")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "unit": self.unit, "values": list(self.values)}


@dataclass(frozen=True, slots=True)
class EvaluatorEvidence:
    """Replayable evaluator evidence without implying an acceptance decision.

    ``MEASURED`` means that the declared algorithm produced observations.  It
    does not mean PASS, production-ready, or calibrated. ``NOT_EVALUATED`` is
    first-class evidence of absence and can therefore never be converted into
    a negative quality measurement.
    """

    evaluator_id: str
    evaluator_version: str
    status: EvaluatorEvidenceStatus
    candidate_id: str
    execution_id: str
    input_hash: str
    output_hash: str
    metric_version: str
    threshold_version: str | None
    calibration_status: CalibrationStatus
    created_at: str
    observations: tuple[EvaluatorObservation, ...] = ()
    annotations: tuple[tuple[str, str], ...] = ()
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        for value, field in (
            (self.evaluator_id, "evaluator evidence ID"),
            (self.evaluator_version, "evaluator evidence version"),
            (self.candidate_id, "evaluator evidence candidate"),
            (self.execution_id, "evaluator evidence execution"),
            (self.metric_version, "evaluator evidence metric version"),
        ):
            _nonempty(value, field)
        _sha(self.input_hash, "evaluator evidence input_hash")
        _sha(self.output_hash, "evaluator evidence output_hash")
        _timestamp(self.created_at, "evaluator evidence created_at")
        names = [item.name for item in self.observations]
        if len(names) != len(set(names)):
            raise ValidationError("evaluator observation names must be unique")
        annotation_names = [name for name, _value in self.annotations]
        if len(annotation_names) != len(set(annotation_names)):
            raise ValidationError("evaluator annotation names must be unique")
        for name, value in self.annotations:
            _nonempty(name, "evaluator annotation name")
            _nonempty(value, "evaluator annotation value")
        if self.status is EvaluatorEvidenceStatus.NOT_EVALUATED:
            if self.observations:
                raise ValidationError("NOT_EVALUATED evidence cannot contain measurements")
            if self.unavailable_reason is None:
                raise ValidationError("NOT_EVALUATED evidence requires an explicit reason")
            _nonempty(self.unavailable_reason, "evaluator unavailable reason")
        else:
            if not self.observations:
                raise ValidationError("MEASURED evaluator evidence requires observations")
            if self.unavailable_reason is not None:
                raise ValidationError("MEASURED evaluator evidence cannot be unavailable")

    def _body_dict(self) -> dict[str, object]:
        return {
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "status": self.status.value,
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "metric_version": self.metric_version,
            "threshold_version": self.threshold_version,
            "calibration_status": self.calibration_status.value,
            "created_at": self.created_at,
            "observations": [item.to_dict() for item in self.observations],
            "annotations": {name: value for name, value in self.annotations},
            "unavailable_reason": self.unavailable_reason,
        }

    @property
    def evidence_hash(self) -> str:
        payload = json.dumps(
            self._body_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(payload).hexdigest().upper()

    def to_dict(self) -> dict[str, object]:
        return {**self._body_dict(), "evidence_hash": self.evidence_hash}


@dataclass(frozen=True, slots=True)
class ThresholdProvenance:
    threshold_id: str
    threshold_source: ThresholdSource
    calibration_status: CalibrationStatus
    threshold_version: str
    value: float | None = None
    unit: str | None = None
    evidence_artifact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.threshold_id, "threshold_id")
        _nonempty(self.threshold_version, "threshold_version")
        if self.value is not None and (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(self.value)
        ):
            raise ValidationError("threshold value must be finite")
        if self.calibration_status is CalibrationStatus.CALIBRATED and self.threshold_source is not ThresholdSource.DATASET_CALIBRATED:
            raise ValidationError("CALIBRATED thresholds require DATASET_CALIBRATED provenance")
        if self.calibration_status is CalibrationStatus.CALIBRATED:
            if self.value is None or not self.unit or not self.evidence_artifact_ids:
                raise ValidationError("CALIBRATED thresholds require value, unit, and dataset evidence")

    @property
    def production_safe(self) -> bool:
        return (
            self.calibration_status is CalibrationStatus.CALIBRATED
            and self.threshold_source is ThresholdSource.DATASET_CALIBRATED
            and self.value is not None
            and bool(self.unit)
            and bool(self.evidence_artifact_ids)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "threshold_id": self.threshold_id,
            "threshold_source": self.threshold_source.value,
            "calibration_status": self.calibration_status.value,
            "threshold_version": self.threshold_version,
            "value": self.value,
            "unit": self.unit,
            "evidence_artifact_ids": list(self.evidence_artifact_ids),
        }


@dataclass(frozen=True, slots=True)
class MetricValue:
    name: str
    value: float | bool | None
    unit: str
    evaluator: str
    evaluator_version: str
    metric_version: str
    threshold_version: str | None
    input_artifact_id: str
    candidate_id: str
    cost_tier: MetricCostTier = MetricCostTier.CHEAP
    diagnostic_only: bool = False
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        for value, field in (
            (self.name, "metric name"),
            (self.unit, "metric unit"),
            (self.evaluator, "evaluator"),
            (self.evaluator_version, "evaluator_version"),
            (self.metric_version, "metric_version"),
            (self.input_artifact_id, "input_artifact_id"),
            (self.candidate_id, "candidate_id"),
        ):
            _nonempty(value, field)
        if self.value is not None:
            if not isinstance(self.value, (int, float, bool)):
                raise ValidationError("metric value must be numeric, boolean, or null")
            if not isinstance(self.value, bool) and not math.isfinite(self.value):
                raise ValidationError("metric values must be finite")
        if self.value is None and not self.unavailable_reason:
            raise ValidationError("unavailable metric requires a reason")
        if self.value is not None and self.unavailable_reason is not None:
            raise ValidationError("available metric cannot have an unavailable reason")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "evaluator": self.evaluator,
            "evaluator_version": self.evaluator_version,
            "metric_version": self.metric_version,
            "threshold_version": self.threshold_version,
            "input_artifact_id": self.input_artifact_id,
            "candidate_id": self.candidate_id,
            "cost_tier": self.cost_tier.value,
            "diagnostic_only": self.diagnostic_only,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True, slots=True)
class MetricVector:
    candidate_id: str
    metrics: tuple[MetricValue, ...]
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.candidate_id, "candidate_id")
        names: set[str] = set()
        for metric in self.metrics:
            if metric.candidate_id != self.candidate_id:
                raise ValidationError("metric candidate provenance mismatch")
            if metric.name in names:
                raise ValidationError("metric names must be unique")
            names.add(metric.name)

    def get(self, name: str) -> MetricValue | None:
        return next((metric for metric in self.metrics if metric.name == name), None)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "metrics": [item.to_dict() for item in self.metrics],
        }


class GateKind(StrEnum):
    HARD = "HARD"
    SOFT = "SOFT"


class GateStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True, slots=True)
class GateDecision:
    gate_id: str
    kind: GateKind
    status: GateStatus
    reason: str
    evidence_artifact_ids: tuple[str, ...]
    threshold: ThresholdProvenance | None = None
    evaluator_id: str | None = None
    evaluator_version: str | None = None
    evidence_input_hash: str | None = None
    evidence_output_hash: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.gate_id, "gate_id")
        _nonempty(self.reason, "gate reason")
        if self.status is not GateStatus.NOT_EVALUATED:
            if not self.evidence_artifact_ids or not self.evaluator_id or not self.evaluator_version:
                raise ValidationError("evaluated gate requires artifact and evaluator provenance")
            for artifact_id in self.evidence_artifact_ids:
                _nonempty(artifact_id, "gate evidence artifact id")
            if self.evidence_input_hash is None or self.evidence_output_hash is None:
                raise ValidationError("evaluated gate requires input/output evidence hashes")
            _sha(self.evidence_input_hash, "gate evidence_input_hash")
            _sha(self.evidence_output_hash, "gate evidence_output_hash")

    def to_dict(self) -> dict[str, object]:
        return {
            "gate_id": self.gate_id,
            "kind": self.kind.value,
            "status": self.status.value,
            "reason": self.reason,
            "evidence_artifact_ids": list(self.evidence_artifact_ids),
            "threshold": None if self.threshold is None else self.threshold.to_dict(),
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "evidence_input_hash": self.evidence_input_hash,
            "evidence_output_hash": self.evidence_output_hash,
        }


@dataclass(frozen=True, slots=True)
class QualityGateResult:
    candidate_id: str
    gates: tuple[GateDecision, ...]
    evaluator_version: str
    threshold_profile_version: str
    required_hard_gate_ids: tuple[str, ...] = tuple(sorted(GENERATED_REQUIRED_HARD_GATES))
    release_policy_calibration: CalibrationStatus = CalibrationStatus.UNCALIBRATED
    release_policy_artifact_ids: tuple[str, ...] = ()
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.candidate_id, "candidate_id")
        _nonempty(self.evaluator_version, "evaluator_version")
        _nonempty(self.threshold_profile_version, "threshold_profile_version")
        ids = [gate.gate_id for gate in self.gates]
        if len(ids) != len(set(ids)):
            raise ValidationError("gate identifiers must be unique")
        if not self.required_hard_gate_ids or len(set(self.required_hard_gate_ids)) != len(self.required_hard_gate_ids):
            raise ValidationError("required hard gate identifiers must be unique and non-empty")
        for gate_id in self.required_hard_gate_ids:
            _nonempty(gate_id, "required hard gate id")
        if self.release_policy_calibration is CalibrationStatus.CALIBRATED and not self.release_policy_artifact_ids:
            raise ValidationError("CALIBRATED release policy requires dataset evidence")
        for artifact_id in self.release_policy_artifact_ids:
            _nonempty(artifact_id, "release policy artifact id")

    @property
    def hard_pass(self) -> bool:
        hard = {gate.gate_id: gate for gate in self.gates if gate.kind is GateKind.HARD}
        return all(
            gate_id in hard and hard[gate_id].status is GateStatus.PASS
            for gate_id in self.required_hard_gate_ids
        ) and all(gate.status is GateStatus.PASS for gate in hard.values())

    @property
    def production_safe(self) -> bool:
        by_id = {gate.gate_id: gate for gate in self.gates}
        calibrated_gate_ids = CALIBRATION_REQUIRED_RELEASE_GATES.intersection(self.required_hard_gate_ids)
        return (
            self.hard_pass
            and self.threshold_versions_match
            and self.release_policy_calibration is CalibrationStatus.CALIBRATED
            and bool(self.release_policy_artifact_ids)
            and all(
                gate_id in by_id
                and by_id[gate_id].threshold is not None
                and by_id[gate_id].threshold.production_safe
                for gate_id in calibrated_gate_ids
            )
            and all(gate.threshold is None or gate.threshold.production_safe for gate in self.gates)
        )

    @property
    def threshold_versions_match(self) -> bool:
        return all(
            gate.threshold is None
            or gate.threshold.threshold_version == self.threshold_profile_version
            for gate in self.gates
        )

    def assert_threshold_versions(self) -> None:
        mismatched = [
            gate.gate_id
            for gate in self.gates
            if gate.threshold is not None
            and gate.threshold.threshold_version != self.threshold_profile_version
        ]
        if mismatched:
            raise ValidationError("threshold version mismatch: " + ", ".join(sorted(mismatched)))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "gates": [gate.to_dict() for gate in self.gates],
            "evaluator_version": self.evaluator_version,
            "threshold_profile_version": self.threshold_profile_version,
            "required_hard_gate_ids": list(self.required_hard_gate_ids),
            "release_policy_calibration": self.release_policy_calibration.value,
            "release_policy_artifact_ids": list(self.release_policy_artifact_ids),
        }


class CandidateType(StrEnum):
    GENERATED = "GENERATED"
    NO_OP = "NO_OP"


class RankingStatus(StrEnum):
    NOT_RANKED = "NOT_RANKED"
    ELIGIBLE = "ELIGIBLE"
    HARD_REJECTED = "HARD_REJECTED"
    EVIDENCE_INCOMPLETE = "EVIDENCE_INCOMPLETE"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"
    SELECTED = "SELECTED"


@dataclass(frozen=True, slots=True)
class CandidateQualityReport:
    candidate_id: str
    execution_id: str
    candidate_type: CandidateType
    input_hash: str
    output_hash: str
    spans: RepairSpans
    locality_report: LocalityReport
    metric_vector: MetricVector
    gate_results: QualityGateResult
    ranking_status: RankingStatus
    evaluator_version: str
    created_at: str
    schema_version: str = QUALITY_SCHEMA_VERSION
    evaluator_evidence: tuple[EvaluatorEvidence, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.candidate_id, "candidate_id")
        _nonempty(self.execution_id, "execution_id")
        _nonempty(self.evaluator_version, "evaluator_version")
        _timestamp(self.created_at, "created_at")
        _sha(self.input_hash, "input_hash")
        _sha(self.output_hash, "output_hash")
        if self.metric_vector.candidate_id != self.candidate_id or self.gate_results.candidate_id != self.candidate_id:
            raise ValidationError("quality evidence candidate mismatch")
        if (
            self.locality_report.semantic_span != self.spans.semantic_span
            or self.locality_report.render_span != self.spans.render_span
            or self.locality_report.blend_span != self.spans.blend_span
        ):
            raise ValidationError("locality span evidence mismatch")
        if self.input_hash != self.locality_report.input_pcm_sha256 or self.output_hash != self.locality_report.output_pcm_sha256:
            raise ValidationError("quality report PCM hash mismatch")
        if self.candidate_type is CandidateType.NO_OP and self.input_hash != self.output_hash:
            raise ValidationError("NO_OP input and output hashes must match")
        evidence_ids: set[str] = set()
        for evidence in self.evaluator_evidence:
            if not isinstance(evidence, EvaluatorEvidence):
                raise ValidationError("candidate evaluator evidence has an invalid type")
            if evidence.evaluator_id in evidence_ids:
                raise ValidationError("candidate evaluator evidence IDs must be unique")
            evidence_ids.add(evidence.evaluator_id)
            if (
                evidence.candidate_id != self.candidate_id
                or evidence.execution_id != self.execution_id
                or evidence.input_hash != self.input_hash
                or evidence.output_hash != self.output_hash
            ):
                raise ValidationError("candidate evaluator evidence context mismatch")
        self.gate_results.assert_threshold_versions()
        hard_gate_ids = {
            gate.gate_id for gate in self.gate_results.gates if gate.kind is GateKind.HARD
        }
        required = (
            NO_OP_REQUIRED_HARD_GATES
            if self.candidate_type is CandidateType.NO_OP
            else GENERATED_REQUIRED_HARD_GATES
        )
        missing = required - hard_gate_ids
        if missing:
            raise ValidationError("quality report is missing hard gates: " + ", ".join(sorted(missing)))
        if set(self.gate_results.required_hard_gate_ids) != required:
            raise ValidationError("quality report required hard-gate profile mismatch")
        if self.ranking_status in (RankingStatus.ELIGIBLE, RankingStatus.SELECTED):
            locality_valid = (
                self.input_hash == self.output_hash
                if self.candidate_type is CandidateType.NO_OP
                else self.locality_report.outside_sample_equal
            )
            if not self.gate_results.hard_pass or not locality_valid:
                raise ValidationError("eligible candidate must pass hard gates and applicable locality validation")

    @property
    def semantic_span(self) -> SampleSpan:
        return self.spans.semantic_span

    @property
    def render_span(self) -> SampleSpan:
        return self.spans.render_span

    @property
    def blend_span(self) -> SampleSpan:
        return self.spans.blend_span

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "candidate_type": self.candidate_type.value,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "semantic_span": self.semantic_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "blend_span": self.blend_span.to_dict(),
            "locality_report": self.locality_report.to_dict(),
            "metric_vector": self.metric_vector.to_dict(),
            "gate_results": self.gate_results.to_dict(),
            "ranking_status": self.ranking_status.value,
            "evaluator_version": self.evaluator_version,
            "created_at": self.created_at,
            "evaluator_evidence": [item.to_dict() for item in self.evaluator_evidence],
        }


@dataclass(frozen=True, slots=True)
class NoOpCandidateArtifact:
    candidate_id: str
    execution_id: str
    original_artifact_id: str
    input_hash: str
    output_hash: str
    zero_delta_sha256: str
    zero_delta_encoding: str
    zero_delta_byte_count: int
    sample_rate: int
    channel_count: int
    sample_count: int
    created_at: str
    artifact_type: str = "NO_OP"
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.candidate_id, "candidate_id"),
            (self.execution_id, "execution_id"),
            (self.original_artifact_id, "original_artifact_id"),
        ):
            _nonempty(value, field)
        if self.input_hash != self.output_hash:
            raise ValidationError("NO_OP must preserve the original signal hash")
        _sha(self.input_hash, "input_hash")
        _sha(self.zero_delta_sha256, "zero_delta_sha256")
        if self.zero_delta_encoding != "SIGNED_PCM16_LE_INTERLEAVED_NO_HEADER":
            raise ValidationError("unsupported NO_OP zero-delta encoding")
        if self.sample_rate not in CANONICAL_SAMPLE_RATES or self.channel_count not in (1, 2) or self.sample_count < 1:
            raise ValidationError("invalid NO_OP audio dimensions")
        expected_bytes = self.sample_count * self.channel_count * 2
        if self.zero_delta_byte_count != expected_bytes:
            raise ValidationError("NO_OP zero-delta byte count mismatch")
        _timestamp(self.created_at, "created_at")
        if self.artifact_type != "NO_OP" or self.schema_version != QUALITY_SCHEMA_VERSION:
            raise ValidationError("invalid NO_OP artifact discriminator")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": self.artifact_type,
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "original_artifact_id": self.original_artifact_id,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "zero_delta_sha256": self.zero_delta_sha256,
            "zero_delta_encoding": self.zero_delta_encoding,
            "zero_delta_byte_count": self.zero_delta_byte_count,
            "sample_rate": self.sample_rate,
            "channel_count": self.channel_count,
            "sample_count": self.sample_count,
            "created_at": self.created_at,
        }


def build_no_op_evidence(
    original: PCM16Audio,
    *,
    candidate_id: str,
    execution_id: str,
    original_artifact_id: str,
    spans: RepairSpans,
    evaluator_version: str,
    threshold_profile_version: str,
    created_at: str | None = None,
) -> tuple[NoOpCandidateArtifact, CandidateQualityReport]:
    locality = validate_outside_blend(
        original,
        original,
        spans=spans,
        contract=PcmComparisonContract.identity(original),
    )
    identity = locality.input_pcm_sha256
    zero_hasher = sha256()
    remaining = original.frame_count * original.channels * 2
    zero_chunk = bytes(64 * 1024)
    while remaining:
        size = min(remaining, len(zero_chunk))
        zero_hasher.update(zero_chunk[:size])
        remaining -= size
    zero_delta = zero_hasher.hexdigest().upper()
    timestamp = created_at or utc_now()
    artifact = NoOpCandidateArtifact(
        candidate_id,
        execution_id,
        original_artifact_id,
        identity,
        identity,
        zero_delta,
        "SIGNED_PCM16_LE_INTERLEAVED_NO_HEADER",
        original.frame_count * original.channels * 2,
        original.sample_rate,
        original.channels,
        original.frame_count,
        timestamp,
    )
    gates = QualityGateResult(
        candidate_id,
        (
            GateDecision(
                "technical_validity", GateKind.HARD, GateStatus.PASS, "identity PCM is valid",
                (original_artifact_id,), None, evaluator_version, evaluator_version, identity, identity,
            ),
            GateDecision(
                "zero_delta_integrity", GateKind.HARD, GateStatus.PASS, "zero delta preserves every sample",
                (original_artifact_id,), None, evaluator_version, evaluator_version, identity, identity,
            ),
        ),
        evaluator_version,
        threshold_profile_version,
        tuple(sorted(NO_OP_REQUIRED_HARD_GATES)),
    )
    report = CandidateQualityReport(
        candidate_id,
        execution_id,
        CandidateType.NO_OP,
        identity,
        identity,
        spans,
        locality,
        MetricVector(candidate_id, ()),
        gates,
        RankingStatus.ELIGIBLE,
        evaluator_version,
        timestamp,
    )
    return artifact, report


class PipelineStageName(StrEnum):
    TECHNICAL_PREFLIGHT = "TECHNICAL_PREFLIGHT"
    HARD_GATES = "HARD_GATES"
    CHEAP_METRICS = "CHEAP_METRICS"
    MID_METRICS = "MID_METRICS"
    EXPENSIVE_METRICS = "EXPENSIVE_METRICS"
    RANKING = "RANKING"


class PipelineStageStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCOMPLETE = "INCOMPLETE"
    SKIPPED = "SKIPPED"
    DEFERRED = "DEFERRED"


@dataclass(frozen=True, slots=True)
class PipelineStageResult:
    stage: PipelineStageName
    status: PipelineStageStatus
    evaluated_metric_names: tuple[str, ...]
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage.value,
            "status": self.status.value,
            "evaluated_metric_names": list(self.evaluated_metric_names),
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True, slots=True)
class PipelineResult:
    pipeline_version: str
    candidate_report: CandidateQualityReport
    stages: tuple[PipelineStageResult, ...]
    required_evidence_complete: bool
    fallback_to_no_op: bool
    created_at: str
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.pipeline_version, "pipeline_version")
        _timestamp(self.created_at, "created_at")
        expected = tuple(PipelineStageName)
        actual = tuple(stage.stage for stage in self.stages)
        if actual != expected:
            raise ValidationError("pipeline stages must be complete and in canonical order")
        if self.fallback_to_no_op == self.candidate_report.gate_results.hard_pass:
            raise ValidationError("pipeline fallback must be the inverse of hard-gate eligibility")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "PIPELINE_RESULT",
            "schema_version": self.schema_version,
            "pipeline_version": self.pipeline_version,
            "candidate_report": self.candidate_report.to_dict(),
            "stages": [stage.to_dict() for stage in self.stages],
            "required_evidence_complete": self.required_evidence_complete,
            "fallback_to_no_op": self.fallback_to_no_op,
            "created_at": self.created_at,
        }


class CandidateQualityPipeline:
    """Staged assembler for provenance-bound, caller-supplied evidence.

    The pipeline implements only format/locality checks itself.  It never
    invents phoneme, boundary, backing, clipping, or freshness evidence.  A
    missing evaluator assertion becomes a hard NOT_EVALUATED gate.
    """

    def __init__(self, *, pipeline_version: str, evaluator_version: str) -> None:
        _nonempty(pipeline_version, "pipeline_version")
        _nonempty(evaluator_version, "evaluator_version")
        self.pipeline_version = pipeline_version
        self.evaluator_version = evaluator_version

    def evaluate(
        self,
        source: PCM16Audio,
        candidate: PCM16Audio,
        *,
        candidate_id: str,
        execution_id: str,
        source_artifact_id: str,
        candidate_artifact_id: str,
        spans: RepairSpans,
        threshold_profile_version: str,
        supplied_gates: Sequence[GateDecision],
        metrics: Sequence[MetricValue],
        evaluator_evidence: Sequence[EvaluatorEvidence] = (),
        created_at: str | None = None,
    ) -> PipelineResult:
        for value, field in (
            (candidate_id, "candidate_id"),
            (execution_id, "execution_id"),
            (source_artifact_id, "source_artifact_id"),
            (candidate_artifact_id, "candidate_artifact_id"),
            (threshold_profile_version, "threshold_profile_version"),
        ):
            _nonempty(value, field)
        locality = validate_outside_blend(
            source,
            candidate,
            spans=spans,
            contract=PcmComparisonContract.identity(source),
        )
        input_hash = locality.input_pcm_sha256
        output_hash = locality.output_pcm_sha256
        supplied_by_id: dict[str, GateDecision] = {}
        for gate in supplied_gates:
            if gate.gate_id in ("technical_validity", "locality"):
                raise ValidationError("caller cannot override pipeline-owned hard gates")
            if gate.gate_id in supplied_by_id:
                raise ValidationError("supplied gate identifiers must be unique")
            if gate.status is not GateStatus.NOT_EVALUATED and (
                gate.evidence_input_hash != input_hash or gate.evidence_output_hash != output_hash
            ):
                raise ValidationError("supplied gate PCM provenance mismatch")
            supplied_by_id[gate.gate_id] = gate

        internal_provenance = (source_artifact_id, candidate_artifact_id)
        internal = (
            GateDecision(
                "technical_validity", GateKind.HARD, GateStatus.PASS,
                "explicit PCM format/alignment preflight passed", internal_provenance, None,
                "vocal-repairer.quality", self.evaluator_version, input_hash, output_hash,
            ),
            GateDecision(
                "locality", GateKind.HARD,
                GateStatus.PASS if locality.outside_sample_equal else GateStatus.FAIL,
                "direct outside-blend PCM comparison", internal_provenance, None,
                "vocal-repairer.quality", self.evaluator_version, input_hash, output_hash,
            ),
        )
        remaining_required = GENERATED_REQUIRED_HARD_GATES - {"technical_validity", "locality"}
        external: list[GateDecision] = []
        missing_required: list[str] = []
        for gate_id in sorted(remaining_required):
            gate = supplied_by_id.pop(gate_id, None)
            if gate is None:
                missing_required.append(gate_id)
                gate = GateDecision(
                    gate_id, GateKind.HARD, GateStatus.NOT_EVALUATED,
                    "required evaluator evidence was not supplied", (), None,
                )
            elif gate.status is GateStatus.NOT_EVALUATED:
                missing_required.append(gate_id)
            if gate.kind is not GateKind.HARD:
                raise ValidationError("required gate must be HARD")
            external.append(gate)
        external.extend(supplied_by_id.values())

        metric_vector = MetricVector(candidate_id, tuple(metrics))
        for metric in metric_vector.metrics:
            if metric.input_artifact_id != source_artifact_id:
                raise ValidationError("metric input artifact provenance mismatch")
            if metric.threshold_version not in (None, threshold_profile_version):
                raise ValidationError("metric threshold version mismatch")

        gates = QualityGateResult(
            candidate_id,
            internal + tuple(external),
            self.evaluator_version,
            threshold_profile_version,
            tuple(sorted(GENERATED_REQUIRED_HARD_GATES)),
        )
        timestamp = created_at or utc_now()
        hard_decisions = tuple(gate for gate in gates.gates if gate.kind is GateKind.HARD)
        if any(gate.status is GateStatus.FAIL for gate in hard_decisions):
            ranking_status = RankingStatus.HARD_REJECTED
        elif any(gate.status is GateStatus.NOT_EVALUATED for gate in hard_decisions):
            # Evidence absence is intentionally distinct from an observed hard
            # failure.  Both remain ineligible and fall back to NO_OP, but API
            # and review callers must not report unavailable evidence as FAIL.
            ranking_status = RankingStatus.EVIDENCE_INCOMPLETE
        else:
            ranking_status = RankingStatus.ELIGIBLE
        report = CandidateQualityReport(
            candidate_id,
            execution_id,
            CandidateType.GENERATED,
            input_hash,
            output_hash,
            spans,
            locality,
            metric_vector,
            gates,
            ranking_status,
            self.evaluator_version,
            timestamp,
            evaluator_evidence=tuple(evaluator_evidence),
        )

        if any(gate.status is GateStatus.FAIL for gate in hard_decisions):
            hard_gate_stage_status = PipelineStageStatus.FAIL
        elif any(gate.status is GateStatus.NOT_EVALUATED for gate in hard_decisions):
            hard_gate_stage_status = PipelineStageStatus.INCOMPLETE
        else:
            hard_gate_stage_status = PipelineStageStatus.PASS
        stage_results = [
            PipelineStageResult(PipelineStageName.TECHNICAL_PREFLIGHT, PipelineStageStatus.PASS, (), ()),
            PipelineStageResult(
                PipelineStageName.HARD_GATES,
                hard_gate_stage_status,
                (),
                tuple(missing_required) if missing_required else (),
            ),
        ]
        for tier, stage_name in (
            (MetricCostTier.CHEAP, PipelineStageName.CHEAP_METRICS),
            (MetricCostTier.MID, PipelineStageName.MID_METRICS),
            (MetricCostTier.EXPENSIVE, PipelineStageName.EXPENSIVE_METRICS),
        ):
            tier_metrics = tuple(metric for metric in metrics if metric.cost_tier is tier)
            if not tier_metrics:
                status = PipelineStageStatus.SKIPPED
                reasons = ("NO_METRICS_SUPPLIED",)
            elif any(metric.value is None for metric in tier_metrics):
                status = PipelineStageStatus.INCOMPLETE
                reasons = ("METRIC_UNAVAILABLE",)
            else:
                status = PipelineStageStatus.PASS
                reasons = ()
            stage_results.append(
                PipelineStageResult(stage_name, status, tuple(metric.name for metric in tier_metrics), reasons)
            )
        stage_results.append(
            PipelineStageResult(PipelineStageName.RANKING, PipelineStageStatus.DEFERRED, (), ("BATCH_RANKING_REQUIRED",))
        )
        return PipelineResult(
            self.pipeline_version,
            report,
            tuple(stage_results),
            not missing_required,
            not gates.hard_pass,
            timestamp,
        )


class WeightProfileStatus(StrEnum):
    EXPERIMENTAL = "EXPERIMENTAL"
    CALIBRATED = "CALIBRATED"


@dataclass(frozen=True, slots=True)
class MetricWeight:
    metric_name: str
    weight: float
    higher_is_better: bool
    cost_tier: MetricCostTier = MetricCostTier.CHEAP
    requirement: MetricRequirement = MetricRequirement.REQUIRED

    def __post_init__(self) -> None:
        _nonempty(self.metric_name, "metric_name")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)) or not math.isfinite(self.weight) or self.weight < 0:
            raise ValidationError("ranking weight must be finite and non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "metric_name": self.metric_name,
            "weight": self.weight,
            "higher_is_better": self.higher_is_better,
            "cost_tier": self.cost_tier.value,
            "requirement": self.requirement.value,
        }


@dataclass(frozen=True, slots=True)
class WeightProfile:
    ranking_version: str
    weight_profile_version: str
    status: WeightProfileStatus
    weights: tuple[MetricWeight, ...]
    calibration_artifact_ids: tuple[str, ...] = ()
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.ranking_version, "ranking_version")
        _nonempty(self.weight_profile_version, "weight_profile_version")
        names = [item.metric_name for item in self.weights]
        if len(names) != len(set(names)):
            raise ValidationError("ranking metric weights must be unique")
        if self.status is WeightProfileStatus.CALIBRATED and not self.calibration_artifact_ids:
            raise ValidationError("CALIBRATED weight profile requires calibration evidence")
        for artifact_id in self.calibration_artifact_ids:
            _nonempty(artifact_id, "weight calibration artifact id")
        if self.schema_version != QUALITY_SCHEMA_VERSION:
            raise ValidationError("unsupported weight profile schema version")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "WEIGHT_PROFILE",
            "schema_version": self.schema_version,
            "ranking_version": self.ranking_version,
            "weight_profile_version": self.weight_profile_version,
            "status": self.status.value,
            "weights": [item.to_dict() for item in self.weights],
            "calibration_artifact_ids": list(self.calibration_artifact_ids),
        }


class HumanReviewStatus(StrEnum):
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    NOT_REQUIRED = "NOT_REQUIRED"


@dataclass(frozen=True, slots=True)
class HumanReview:
    review_id: str
    candidate_order: tuple[str, ...]
    selected_candidate_id: str | None
    status: HumanReviewStatus
    reviewer_id: str | None
    question: str = HUMAN_REVIEW_QUESTION
    acceptance_policy_status: AcceptancePolicyStatus = AcceptancePolicyStatus.UNCALIBRATED
    schema_version: str = QUALITY_SCHEMA_VERSION
    blind_labels: tuple[tuple[str, str], ...] = ()
    randomization_provenance: tuple[tuple[str, str], ...] = ()
    protocol_version: str = "vocal-repairer.human-review/1.0"
    created_at: str = field(default_factory=utc_now)
    completed_at: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.review_id, "review_id")
        if not self.candidate_order or len(set(self.candidate_order)) != len(self.candidate_order):
            raise ValidationError("human review requires unique candidates")
        for candidate_id in self.candidate_order:
            _nonempty(candidate_id, "human review candidate_id")
        if self.question != HUMAN_REVIEW_QUESTION:
            raise ValidationError("human review must preserve the primary review question")
        if self.schema_version != QUALITY_SCHEMA_VERSION:
            raise ValidationError("unsupported human review schema version")
        _nonempty(self.protocol_version, "human review protocol_version")
        created = _parsed_timestamp(self.created_at, "human review created_at")
        blind_candidate_ids: list[str] = []
        blind_display_labels: list[str] = []
        for candidate_id, display_label in self.blind_labels:
            _nonempty(candidate_id, "blind-label candidate_id")
            _nonempty(display_label, "blind display label")
            blind_candidate_ids.append(candidate_id)
            blind_display_labels.append(display_label)
        if self.blind_labels:
            if set(blind_candidate_ids) != set(self.candidate_order):
                raise ValidationError("blind labels must cover the complete review candidate set")
            if len(blind_candidate_ids) != len(set(blind_candidate_ids)):
                raise ValidationError("blind-label candidate identifiers must be unique")
            if len(blind_display_labels) != len(set(blind_display_labels)):
                raise ValidationError("blind display labels must be unique")
        provenance_keys: list[str] = []
        for key, value in self.randomization_provenance:
            _nonempty(key, "randomization provenance key")
            _nonempty(value, "randomization provenance value")
            provenance_keys.append(key)
        if len(provenance_keys) != len(set(provenance_keys)):
            raise ValidationError("randomization provenance keys must be unique")
        if self.status is HumanReviewStatus.COMPLETED:
            if self.selected_candidate_id not in self.candidate_order or not self.reviewer_id:
                raise ValidationError("completed review requires a listed selection and reviewer")
            if self.completed_at is None:
                # Legacy constructors did not carry a completion timestamp.  A
                # deterministic same-instant default keeps them replayable while
                # every newly serialized completed review has explicit evidence.
                object.__setattr__(self, "completed_at", self.created_at)
            completed = _parsed_timestamp(self.completed_at, "human review completed_at")  # type: ignore[arg-type]
            if completed < created:
                raise ValidationError("human review completed_at cannot precede created_at")
        elif self.selected_candidate_id is not None:
            raise ValidationError("incomplete review cannot select a candidate")
        elif self.completed_at is not None:
            raise ValidationError("incomplete review cannot have completed_at")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "HUMAN_REVIEW",
            "schema_version": self.schema_version,
            "review_id": self.review_id,
            "candidate_order": list(self.candidate_order),
            "selected_candidate_id": self.selected_candidate_id,
            "status": self.status.value,
            "reviewer_id": self.reviewer_id,
            "question": self.question,
            "acceptance_policy_status": self.acceptance_policy_status.value,
            "blind_labels": dict(self.blind_labels),
            "randomization_provenance": dict(self.randomization_provenance),
            "protocol_version": self.protocol_version,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    candidate_id: str
    score: float | None
    hard_gate_eligible: bool
    ranking_eligible: bool
    missing_required_metrics: tuple[str, ...]
    missing_optional_metrics: tuple[str, ...]

    def __post_init__(self) -> None:
        _nonempty(self.candidate_id, "ranked candidate_id")
        if self.score is not None and (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
        ):
            raise ValidationError("ranking score must be finite or null")
        if self.ranking_eligible and not self.hard_gate_eligible:
            raise ValidationError("hard-rejected candidate cannot be ranking eligible")

    @property
    def missing_metrics(self) -> tuple[str, ...]:
        return self.missing_required_metrics + self.missing_optional_metrics

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "score": self.score,
            "hard_gate_eligible": self.hard_gate_eligible,
            "ranking_eligible": self.ranking_eligible,
            "missing_required_metrics": list(self.missing_required_metrics),
            "missing_optional_metrics": list(self.missing_optional_metrics),
        }


@dataclass(frozen=True, slots=True)
class RankingResult:
    ranking_id: str
    candidates: tuple[RankedCandidate, ...]
    ranking_version: str
    weight_profile_version: str
    weight_profile_status: WeightProfileStatus
    selected_candidate_id: str | None
    no_op_candidate_id: str
    human_review_status: HumanReviewStatus
    created_at: str
    provenance_artifact_ids: tuple[str, ...]
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.ranking_id, "ranking_id")
        _timestamp(self.created_at, "created_at")
        if self.schema_version != QUALITY_SCHEMA_VERSION:
            raise ValidationError("unsupported ranking schema version")
        for artifact_id in self.provenance_artifact_ids:
            _nonempty(artifact_id, "ranking provenance artifact id")
        if self.weight_profile_status is WeightProfileStatus.CALIBRATED and not self.provenance_artifact_ids:
            raise ValidationError("calibrated ranking requires weight-profile provenance")
        ids = tuple(item.candidate_id for item in self.candidates)
        if len(ids) != len(set(ids)):
            raise ValidationError("ranking candidate identifiers must be unique")
        if self.no_op_candidate_id not in ids:
            raise ValidationError("NO_OP must remain in every ranking result")
        if self.selected_candidate_id is not None and self.selected_candidate_id not in ids:
            raise ValidationError("selected candidate is absent from ranking")
        no_op = next(item for item in self.candidates if item.candidate_id == self.no_op_candidate_id)
        if not no_op.ranking_eligible:
            raise ValidationError("NO_OP must remain ranking eligible")
        if self.human_review_status is HumanReviewStatus.PENDING and self.selected_candidate_id is not None:
            raise ValidationError("pending human review cannot have a selected candidate")
        if self.human_review_status is HumanReviewStatus.COMPLETED and self.selected_candidate_id is None:
            raise ValidationError("completed human review requires a selected candidate")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "RANKING_RESULT",
            "schema_version": self.schema_version,
            "ranking_id": self.ranking_id,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "ranking_version": self.ranking_version,
            "weight_profile_version": self.weight_profile_version,
            "weight_profile_status": self.weight_profile_status.value,
            "selected_candidate_id": self.selected_candidate_id,
            "no_op_candidate_id": self.no_op_candidate_id,
            "human_review_status": self.human_review_status.value,
            "created_at": self.created_at,
            "provenance_artifact_ids": list(self.provenance_artifact_ids),
        }


def rank_candidates_experimental(
    reports: Sequence[CandidateQualityReport],
    *,
    profile: WeightProfile,
    ranking_id: str,
    provenance_artifact_ids: tuple[str, ...],
    created_at: str | None = None,
) -> RankingResult:
    """Gated weighted ranking skeleton; it never auto-accepts a generated repair."""

    if not reports:
        raise ValidationError("ranking requires candidate reports")
    if len({report.candidate_id for report in reports}) != len(reports):
        raise ValidationError("ranking candidate identifiers must be unique")
    no_ops = [report for report in reports if report.candidate_type is CandidateType.NO_OP]
    if len(no_ops) != 1:
        raise ValidationError("ranking requires exactly one first-class NO_OP")
    ranked: list[RankedCandidate] = []
    for report in reports:
        eligible = report.gate_results.hard_pass and report.gate_results.threshold_versions_match
        if report.candidate_type is CandidateType.GENERATED:
            eligible = eligible and report.locality_report.outside_sample_equal
        missing_required: list[str] = []
        missing_optional: list[str] = []
        score = 0.0
        scored_count = 0
        if eligible:
            for weight in profile.weights:
                metric = report.metric_vector.get(weight.metric_name)
                if metric is None or metric.value is None or isinstance(metric.value, bool):
                    target = missing_required if weight.requirement is MetricRequirement.REQUIRED else missing_optional
                    target.append(weight.metric_name)
                    continue
                if metric.cost_tier is not weight.cost_tier:
                    raise ValidationError("metric cost-tier/profile mismatch")
                score += weight.weight * (metric.value if weight.higher_is_better else -metric.value)
                scored_count += 1
        ranking_eligible = eligible and not missing_required
        if report.candidate_type is CandidateType.NO_OP:
            ranking_eligible = eligible
        ranked.append(
            RankedCandidate(
                report.candidate_id,
                score if ranking_eligible and scored_count else None,
                eligible,
                ranking_eligible,
                tuple(missing_required),
                tuple(missing_optional),
            )
        )
    # Hard rejects are always last. Missing metrics cannot win, while NO_OP is
    # retained as the fail-closed baseline even when it has no soft score.
    ranked.sort(
        key=lambda item: (
            not item.hard_gate_eligible,
            not item.ranking_eligible,
            item.score is None,
            -(item.score or 0.0),
            item.candidate_id,
        )
    )
    return RankingResult(
        ranking_id,
        tuple(ranked),
        profile.ranking_version,
        profile.weight_profile_version,
        profile.status,
        None,
        no_ops[0].candidate_id,
        HumanReviewStatus.PENDING,
        created_at or utc_now(),
        provenance_artifact_ids,
    )


@dataclass(frozen=True, slots=True)
class LifecycleDecision:
    selected_candidate_id: str
    selected_type: CandidateType
    reason_code: str
    human_review_id: str | None
    schema_version: str = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.selected_candidate_id, "selected_candidate_id")
        _nonempty(self.reason_code, "reason_code")
        if self.schema_version != QUALITY_SCHEMA_VERSION:
            raise ValidationError("unsupported lifecycle decision schema version")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "LIFECYCLE_DECISION",
            "schema_version": self.schema_version,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_type": self.selected_type.value,
            "reason_code": self.reason_code,
            "human_review_id": self.human_review_id,
        }


def decide_candidate(
    ranking: RankingResult,
    reports: Sequence[CandidateQualityReport],
    *,
    human_review: HumanReview | None = None,
) -> LifecycleDecision:
    """Fail closed to NO_OP unless a completed human review selects an eligible candidate."""

    by_id = {report.candidate_id: report for report in reports}
    if set(by_id) != {entry.candidate_id for entry in ranking.candidates}:
        raise ValidationError("ranking/report candidate set mismatch")
    if human_review is not None and human_review.status is HumanReviewStatus.COMPLETED:
        if set(human_review.candidate_order) != set(by_id):
            raise ValidationError("human review/ranking candidate set mismatch")
        selected = by_id[human_review.selected_candidate_id]  # type: ignore[index]
        ranked_evidence = next(item for item in ranking.candidates if item.candidate_id == selected.candidate_id)
        if not ranked_evidence.ranking_eligible:
            raise ValidationError("human review cannot select a hard-rejected candidate")
        return LifecycleDecision(selected.candidate_id, selected.candidate_type, "HUMAN_SELECTED", human_review.review_id)
    generated_reports = tuple(
        report for report in reports if report.candidate_type is CandidateType.GENERATED
    )
    all_generated_hard_failed = bool(generated_reports) and all(
        any(
            gate.kind is GateKind.HARD
            and gate.gate_id in report.gate_results.required_hard_gate_ids
            and gate.status is GateStatus.FAIL
            for gate in report.gate_results.gates
        )
        for report in generated_reports
    )
    reasons = (
        "ALL_GENERATED_HARD_FAILED"
        if all_generated_hard_failed
        else "HUMAN_REVIEW_REQUIRED_OR_EVIDENCE_UNAVAILABLE"
    )
    return LifecycleDecision(ranking.no_op_candidate_id, CandidateType.NO_OP, reasons, None)


class CorruptionFamily(StrEnum):
    DZH_LIKE_INSERTION = "DZH_LIKE_INSERTION"
    ZH_LIKE_FRICATION = "ZH_LIKE_FRICATION"
    VOICED_FRICATION = "VOICED_FRICATION"
    BURST_NOISE = "BURST_NOISE"
    F0_PERTURBATION = "F0_PERTURBATION"
    TIMING_PERTURBATION = "TIMING_PERTURBATION"
    FORMANT_PERTURBATION = "FORMANT_PERTURBATION"
    BREATH_CONTAMINATION = "BREATH_CONTAMINATION"
    BACKING_BLEED = "BACKING_BLEED"
    REVERB_ALTERATION = "REVERB_ALTERATION"


class BenchmarkSplit(StrEnum):
    SMOKE = "SMOKE"
    CALIBRATION = "CALIBRATION"
    VALIDATION = "VALIDATION"
    RELEASE = "RELEASE"


@dataclass(frozen=True, slots=True)
class RecipeParameter:
    name: str
    value: str
    unit: str

    def __post_init__(self) -> None:
        _nonempty(self.name, "recipe parameter name")
        if not isinstance(self.value, str):
            raise ValidationError("recipe parameter value must be a string")
        _nonempty(self.unit, "recipe parameter unit")


@dataclass(frozen=True, slots=True)
class CorruptionRecipe:
    recipe_id: str
    recipe_version: str
    family: CorruptionFamily
    generator: str
    generator_version: str
    parameters: tuple[RecipeParameter, ...]

    def __post_init__(self) -> None:
        for value, field in (
            (self.recipe_id, "recipe_id"),
            (self.recipe_version, "recipe_version"),
            (self.generator, "generator"),
            (self.generator_version, "generator_version"),
        ):
            _nonempty(value, field)
        names = [item.name for item in self.parameters]
        if len(names) != len(set(names)):
            raise ValidationError("recipe parameter names must be unique")


@dataclass(frozen=True, slots=True)
class SyntheticBenchmarkCase:
    case_id: str
    clean_input_hash: str
    corrupted_input_hash: str
    corruption_recipe: CorruptionRecipe
    target_phoneme: str
    expected_corruption_span: SampleSpan
    expected_clean_regions: tuple[SampleSpan, ...]
    donor_metadata: tuple[tuple[str, str], ...]
    singer_id: str
    song_id: str
    benchmark_split: BenchmarkSplit
    schema_version: str = BENCHMARK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _sha(self.clean_input_hash, "clean_input_hash")
        _sha(self.corrupted_input_hash, "corrupted_input_hash")
        if self.clean_input_hash == self.corrupted_input_hash:
            raise ValidationError("synthetic corruption case must contain a non-zero delta")
        for value, field in (
            (self.case_id, "case_id"),
            (self.target_phoneme, "target_phoneme"),
            (self.singer_id, "singer_id"),
            (self.song_id, "song_id"),
        ):
            _nonempty(value, field)
        if not self.expected_clean_regions:
            raise ValidationError("benchmark case requires expected clean regions")
        if any(span.overlaps(self.expected_corruption_span) for span in self.expected_clean_regions):
            raise ValidationError("expected clean regions must not overlap the corruption span")
        keys = [key for key, _value in self.donor_metadata]
        if len(keys) != len(set(keys)):
            raise ValidationError("donor metadata keys must be unique")

    def to_dict(self) -> dict[str, object]:
        recipe = {
            "recipe_id": self.corruption_recipe.recipe_id,
            "recipe_version": self.corruption_recipe.recipe_version,
            "family": self.corruption_recipe.family.value,
            "generator": self.corruption_recipe.generator,
            "generator_version": self.corruption_recipe.generator_version,
            "parameters": [
                {"name": item.name, "value": item.value, "unit": item.unit}
                for item in self.corruption_recipe.parameters
            ],
        }
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "clean_input_hash": self.clean_input_hash,
            "corrupted_input_hash": self.corrupted_input_hash,
            "corruption_recipe": recipe,
            "target_phoneme": self.target_phoneme,
            "expected_corruption_span": self.expected_corruption_span.to_dict(),
            "expected_clean_regions": [span.to_dict() for span in self.expected_clean_regions],
            "donor_metadata": dict(self.donor_metadata),
            "singer_id": self.singer_id,
            "song_id": self.song_id,
            "benchmark_split": self.benchmark_split.value,
        }


@dataclass(frozen=True, slots=True)
class SyntheticBenchmarkObservation:
    case_id: str
    hashes_verified: bool
    corruption_localized: bool
    locality_report: LocalityReport
    recipe_id: str
    recipe_version: str
    executor_id: str
    executor_version: str
    generated_output_hash: str
    statistical_claim: str = "NONE_CASE_COUNT_UNCALIBRATED"
    schema_version: str = BENCHMARK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.case_id, "case_id")
        _nonempty(self.recipe_id, "recipe_id")
        _nonempty(self.recipe_version, "recipe_version")
        _nonempty(self.executor_id, "executor_id")
        _nonempty(self.executor_version, "executor_version")
        _sha(self.generated_output_hash, "generated_output_hash")
        if self.schema_version != BENCHMARK_SCHEMA_VERSION:
            raise ValidationError("unsupported synthetic observation schema version")
        if self.statistical_claim != "NONE_CASE_COUNT_UNCALIBRATED":
            raise ValidationError("synthetic observation cannot claim statistical validity")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "SYNTHETIC_BENCHMARK_OBSERVATION",
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "hashes_verified": self.hashes_verified,
            "corruption_localized": self.corruption_localized,
            "locality_report": self.locality_report.to_dict(),
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "executor_id": self.executor_id,
            "executor_version": self.executor_version,
            "generated_output_hash": self.generated_output_hash,
            "statistical_claim": self.statistical_claim,
        }


@dataclass(frozen=True, slots=True)
class CorruptionExecutor:
    family: CorruptionFamily
    executor_id: str
    executor_version: str
    execute: Callable[[PCM16Audio, SampleSpan, CorruptionRecipe], PCM16Audio]

    def __post_init__(self) -> None:
        _nonempty(self.executor_id, "executor_id")
        _nonempty(self.executor_version, "executor_version")
        if not callable(self.execute):
            raise ValidationError("corruption executor must be callable")


class CorruptionExecutorRegistry:
    """Immutable family-to-executor registry for deterministic smoke recipes."""

    def __init__(self, executors: Sequence[CorruptionExecutor]) -> None:
        by_family: dict[CorruptionFamily, CorruptionExecutor] = {}
        for executor in executors:
            if executor.family in by_family:
                raise ValidationError("corruption executor family must be unique")
            by_family[executor.family] = executor
        self._executors = by_family

    def executor_for(self, family: CorruptionFamily) -> CorruptionExecutor:
        try:
            return self._executors[family]
        except KeyError as exc:
            raise ValidationError(f"no qualified deterministic executor for {family.value}") from exc

    def execute(self, clean: PCM16Audio, span: SampleSpan, recipe: CorruptionRecipe) -> tuple[PCM16Audio, CorruptionExecutor]:
        _span_within(span, clean.frame_count, "corruption span")
        executor = self.executor_for(recipe.family)
        if recipe.generator != executor.executor_id or recipe.generator_version != executor.executor_version:
            raise ValidationError("synthetic recipe/executor provenance mismatch")
        first = executor.execute(clean.copy(), span, recipe)
        second = executor.execute(clean.copy(), span, recipe)
        if pcm_sha256(first) != pcm_sha256(second):
            raise ValidationError("synthetic corruption executor is not deterministic")
        if pcm_sha256(first) == pcm_sha256(clean):
            raise ValidationError("synthetic corruption executor produced zero delta")
        if (
            first.sample_rate != clean.sample_rate
            or first.channels != clean.channels
            or first.frame_count != clean.frame_count
        ):
            raise ValidationError("synthetic corruption executor changed PCM dimensions")
        return first, executor


def _recipe_parameter_map(recipe: CorruptionRecipe) -> dict[str, str]:
    return {item.name: item.value for item in recipe.parameters}


def _execute_burst_noise(clean: PCM16Audio, span: SampleSpan, recipe: CorruptionRecipe) -> PCM16Audio:
    """Deterministic PCM smoke corruption, not an acoustically calibrated model."""

    parameters = _recipe_parameter_map(recipe)
    try:
        amplitude = int(parameters["amplitude_pcm16"])
        state = int(parameters["seed"])
    except (KeyError, ValueError) as exc:
        raise ValidationError("burst-noise recipe requires integer amplitude_pcm16 and seed") from exc
    if amplitude < 1 or amplitude > 32_767 or state < 0:
        raise ValidationError("burst-noise recipe parameters are outside PCM bounds")
    output = clean.copy()
    for frame in range(span.start_sample, span.end_sample):
        for channel in range(clean.channels):
            state = (1_103_515_245 * state + 12_345) & 0x7FFF_FFFF
            noise = ((state % (2 * amplitude + 1)) - amplitude)
            index = frame * clean.channels + channel
            output.samples[index] = max(-32_768, min(32_767, int(output.samples[index]) + noise))
    return output


DEFAULT_CORRUPTION_EXECUTORS = CorruptionExecutorRegistry(
    (
        CorruptionExecutor(
            CorruptionFamily.BURST_NOISE,
            "vocal-repairer.synthetic.burst-noise",
            "1",
            _execute_burst_noise,
        ),
    )
)


def inspect_synthetic_case(
    case: SyntheticBenchmarkCase,
    clean: PCM16Audio,
    corrupted: PCM16Audio,
) -> SyntheticBenchmarkObservation:
    """Model-free harness check; it does not generate corruption or claim validity."""

    clean_hash = pcm_sha256(clean)
    corrupted_hash = pcm_sha256(corrupted)
    if clean_hash != case.clean_input_hash or corrupted_hash != case.corrupted_input_hash:
        raise ValidationError("synthetic benchmark input hash mismatch")
    render = SampleSpan(0, clean.frame_count)
    spans = RepairSpans(case.expected_corruption_span, render, case.expected_corruption_span)
    locality = validate_outside_blend(
        clean,
        corrupted,
        spans=spans,
        contract=PcmComparisonContract.identity(clean),
    )
    for span in case.expected_clean_regions:
        _span_within(span, clean.frame_count, "expected_clean_region")
        for frame in range(span.start_sample, span.end_sample):
            offset = frame * clean.channels
            if clean.samples[offset : offset + clean.channels] != corrupted.samples[offset : offset + clean.channels]:
                raise ValidationError("expected clean region contains corruption")
    return SyntheticBenchmarkObservation(
        case.case_id,
        True,
        locality.outside_sample_equal,
        locality,
        case.corruption_recipe.recipe_id,
        case.corruption_recipe.recipe_version,
        "EXTERNAL_PREPARED_FIXTURE",
        "UNVERSIONED",
        corrupted_hash,
    )


def execute_synthetic_case(
    case: SyntheticBenchmarkCase,
    clean: PCM16Audio,
    *,
    registry: CorruptionExecutorRegistry = DEFAULT_CORRUPTION_EXECUTORS,
) -> SyntheticBenchmarkObservation:
    """Execute a registered deterministic recipe and verify its declared case identity."""

    if pcm_sha256(clean) != case.clean_input_hash:
        raise ValidationError("synthetic benchmark clean input hash mismatch")
    corrupted, executor = registry.execute(clean, case.expected_corruption_span, case.corruption_recipe)
    observation = inspect_synthetic_case(case, clean, corrupted)
    return SyntheticBenchmarkObservation(
        observation.case_id,
        observation.hashes_verified,
        observation.corruption_localized,
        observation.locality_report,
        observation.recipe_id,
        observation.recipe_version,
        executor.executor_id,
        executor.executor_version,
        observation.generated_output_hash,
    )
