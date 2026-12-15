"""Deterministic, model-free A/B/NO_OP forensic observations for Phase 2-H.1.

This module is deliberately additive.  It does not generate audio, make a
quality decision, rank Candidates, or alter the existing evaluator/quality
gate.  Every acoustic number is an uncalibrated description of change from
the frozen ``CURRENT_CORRUPTED`` signal.  In particular, none of the numbers
is evidence that a phoneme was corrected.

Only aggregate observations and SHA-256 bindings are serialised.  PCM sample
payloads, frame trajectories, and filesystem paths never enter the record.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
import math
import re
import struct
from statistics import median
from typing import Sequence

from .audio import PCM16Audio
from .domain import SampleSpan
from .errors import ValidationError
from .quality import pcm_sha256
from .self_donor import (
    BRIDGE_STRATEGY,
    SUPPRESSION_STRATEGY,
    SelfDonorSpanPlan,
)


FORENSIC_SCHEMA_VERSION = "vocal-repairer.phase2h1-self-donor-forensics/1.0"
FORENSIC_EVALUATOR_ID = "vocal-repairer.forensics.self-donor-current-reference"
FORENSIC_EVALUATOR_VERSION = "1.0.0"
NO_OP_STRATEGY = "NO_OP"
_STRATEGY_ORDER = (SUPPRESSION_STRATEGY, BRIDGE_STRATEGY, NO_OP_STRATEGY)
_STRATEGIES = frozenset(_STRATEGY_ORDER)
_CANDIDATE_ID = re.compile(r"^candidate_[0-9a-f]{32}$")
_RUN_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_UPPER_HEX = frozenset("0123456789ABCDEF")

_SAMPLE_RATE = 48_000
_FRAME_LENGTH = 960
_HOP_LENGTH = 240
_FFT_SIZE = 1024
_BOUNDARY_HALF_WINDOW = 480
_HIGH_BAND_START_HZ = 4_000
_HARMONICITY_MIN_LAG = 60
_HARMONICITY_MAX_LAG = 600
_LOG_MAGNITUDE_FLOOR = 1.0e-12


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string")


def _require_sha256(value: str, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _UPPER_HEX for character in value)
    ):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _require_finite(value: float | None, field: str) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
    ):
        raise ValidationError(f"{field} must be finite or null")


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest().upper()


def _detached(value: object) -> object:
    return json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


def _timestamp(value: str) -> None:
    _require_nonempty(value, "created_at")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError("created_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError("created_at must include a timezone")


class ForensicMetricStatus(StrEnum):
    """Measurement execution/applicability, separate from calibration."""

    MEASURED = "MEASURED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True, slots=True)
class ForensicCandidateInput:
    """One full-timeline Candidate supplied to the pure comparison.

    ``full_preview`` is intentionally absent from every serialised form.
    Generated Candidates require their generation-receipt hash; NO_OP is bound by
    exact PCM identity and therefore has no publication hash.
    """

    candidate_id: str
    strategy: str
    full_preview: PCM16Audio
    actual_edit_span: SampleSpan | None
    generation_receipt_sha256: str | None

    def __post_init__(self) -> None:
        if not _CANDIDATE_ID.fullmatch(self.candidate_id):
            raise ValidationError("forensic Candidate ID must use candidate_[0-9a-f]{32}")
        if self.strategy not in _STRATEGIES:
            raise ValidationError("unsupported forensic Candidate strategy")
        if not isinstance(self.full_preview, PCM16Audio):
            raise ValidationError("forensic Candidate requires PCM16Audio")
        if self.strategy == NO_OP_STRATEGY:
            if self.actual_edit_span is not None or self.generation_receipt_sha256 is not None:
                raise ValidationError("NO_OP must not declare an edit span or generation receipt hash")
        else:
            if not isinstance(self.actual_edit_span, SampleSpan):
                raise ValidationError("generated Candidate requires an actual edit span")
            if self.generation_receipt_sha256 is None:
                raise ValidationError("generated Candidate requires a generation-receipt SHA-256")
            _require_sha256(self.generation_receipt_sha256, "generation_receipt_sha256")


@dataclass(frozen=True, slots=True)
class F0PreservationBinding:
    """Aggregate-only binding to existing Current-reference F0 evidence.

    This object deliberately cannot carry frame trajectories.  A measured VUV
    comparison may coexist with a non-applicable pitch comparison when there
    are no shared voiced frames.
    """

    candidate_id: str
    evaluator_id: str
    evaluator_version: str
    evidence_sha256: str
    input_pcm_sha256: str
    output_pcm_sha256: str
    evidence_status: str
    calibration_status: str
    measurement_scope: str
    shared_voiced_frame_fraction: float | None
    mean_absolute_error_cents: float | None
    contour_similarity: float | None
    vuv_mismatch_rate: float | None
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if not _CANDIDATE_ID.fullmatch(self.candidate_id):
            raise ValidationError("F0 binding has an invalid Candidate ID")
        _require_nonempty(self.evaluator_id, "F0 evaluator_id")
        _require_nonempty(self.evaluator_version, "F0 evaluator_version")
        _require_sha256(self.evidence_sha256, "F0 evidence_sha256")
        _require_sha256(self.input_pcm_sha256, "F0 input_pcm_sha256")
        _require_sha256(self.output_pcm_sha256, "F0 output_pcm_sha256")
        if self.evidence_status not in ("MEASURED", "NOT_EVALUATED"):
            raise ValidationError("F0 evidence_status is unsupported")
        if self.calibration_status != "UNCALIBRATED":
            raise ValidationError("Phase 2-H.1 F0 evidence must remain UNCALIBRATED")
        if self.measurement_scope != "ACOUSTIC_CONTAMINATION_SPAN_ONLY":
            raise ValidationError("F0 evidence must be scoped to acoustic contamination")
        for value, field in (
            (self.shared_voiced_frame_fraction, "shared_voiced_frame_fraction"),
            (self.mean_absolute_error_cents, "mean_absolute_error_cents"),
            (self.contour_similarity, "contour_similarity"),
            (self.vuv_mismatch_rate, "vuv_mismatch_rate"),
        ):
            _require_finite(value, field)
        for value, field in (
            (self.shared_voiced_frame_fraction, "shared_voiced_frame_fraction"),
            (self.vuv_mismatch_rate, "vuv_mismatch_rate"),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValidationError(f"{field} must be within [0, 1]")
        if self.contour_similarity is not None and not -1.0 <= self.contour_similarity <= 1.0:
            raise ValidationError("contour_similarity must be within [-1, 1]")
        if self.evidence_status == "NOT_EVALUATED":
            if any(
                value is not None
                for value in (
                    self.shared_voiced_frame_fraction,
                    self.mean_absolute_error_cents,
                    self.contour_similarity,
                    self.vuv_mismatch_rate,
                )
            ):
                raise ValidationError("NOT_EVALUATED F0 binding cannot contain measurements")
            _require_nonempty(self.unavailable_reason or "", "F0 unavailable_reason")
        else:
            if self.unavailable_reason is not None:
                raise ValidationError("MEASURED F0 binding cannot have unavailable_reason")
            if self.shared_voiced_frame_fraction is None:
                raise ValidationError("MEASURED F0 binding requires shared voiced coverage")
            if self.shared_voiced_frame_fraction == 0.0:
                if self.mean_absolute_error_cents is not None or self.contour_similarity is not None:
                    raise ValidationError("no shared voiced frames cannot yield pitch/contour measurements")
            elif self.mean_absolute_error_cents is None:
                raise ValidationError("shared voiced frames require a cents observation")


@dataclass(frozen=True, slots=True)
class ForensicMetric:
    metric_id: str
    scope: str
    statistic: str
    status: ForensicMetricStatus
    current_value: float | None
    candidate_value: float | None
    delta: float | None
    unit: str
    measurement_count: int
    interpretation: str
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        for value, field in (
            (self.metric_id, "metric_id"),
            (self.scope, "metric scope"),
            (self.statistic, "metric statistic"),
            (self.unit, "metric unit"),
            (self.interpretation, "metric interpretation"),
        ):
            _require_nonempty(value, field)
        if not isinstance(self.measurement_count, int) or self.measurement_count < 0:
            raise ValidationError("measurement_count must be a non-negative integer")
        for value, field in (
            (self.current_value, "current_value"),
            (self.candidate_value, "candidate_value"),
            (self.delta, "delta"),
        ):
            _require_finite(value, field)
        if self.status is ForensicMetricStatus.MEASURED:
            if any(value is None for value in (self.current_value, self.candidate_value, self.delta)):
                raise ValidationError("MEASURED forensic metric requires all scalar values")
            if self.measurement_count < 1:
                raise ValidationError("MEASURED forensic metric requires observations")
            if self.unavailable_reason is not None:
                raise ValidationError("MEASURED forensic metric cannot be unavailable")
        else:
            if any(value is not None for value in (self.current_value, self.candidate_value, self.delta)):
                raise ValidationError("unavailable forensic metric cannot contain scalar values")
            _require_nonempty(self.unavailable_reason or "", "metric unavailable_reason")

    def to_dict(self) -> dict[str, object]:
        return {
            "metric_id": self.metric_id,
            "scope": self.scope,
            "statistic": self.statistic,
            "status": self.status.value,
            "current_value": self.current_value,
            "candidate_value": self.candidate_value,
            "delta": self.delta,
            "unit": self.unit,
            "measurement_count": self.measurement_count,
            "calibration_status": "UNCALIBRATED",
            "interpretation": self.interpretation,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True, slots=True)
class TechnicalEvidence:
    sample_rate: int
    channel_count: int
    sample_count: int
    changed_sample_count: int
    new_clipping_count: int
    observed_actual_edit_span: SampleSpan | None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": "PASS_EXACT_INVARIANTS",
            "sample_rate": self.sample_rate,
            "channel_count": self.channel_count,
            "sample_count": self.sample_count,
            "duration_seconds": self.sample_count / self.sample_rate,
            "invalid_or_nonfinite_sample_count": 0,
            "changed_sample_count": self.changed_sample_count,
            "new_clipping_count": self.new_clipping_count,
            "observed_actual_edit_span": (
                None if self.observed_actual_edit_span is None else self.observed_actual_edit_span.to_dict()
            ),
        }


@dataclass(frozen=True, slots=True)
class LocalityEvidence:
    outside_blend_samples_compared: int
    outside_actual_edit_samples_compared: int
    actual_edit_within_contamination: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "status": "PASS_EXACT_PCM_EQUALITY",
            "outside_blend_sample_equal": True,
            "outside_blend_samples_compared": self.outside_blend_samples_compared,
            "max_abs_error_outside_blend": 0,
            "rms_error_outside_blend": 0.0,
            "outside_actual_edit_sample_equal": True,
            "outside_actual_edit_samples_compared": self.outside_actual_edit_samples_compared,
            "max_abs_error_outside_actual_edit": 0,
            "rms_error_outside_actual_edit": 0.0,
            "actual_edit_within_contamination": self.actual_edit_within_contamination,
        }


@dataclass(frozen=True, slots=True)
class DifferenceEvidence:
    difference_payload_sha256: str
    changed_sample_count: int
    changed_sample_fraction_in_contamination: float
    affected_analysis_frame_count: int
    peak_abs_difference_pcm: int
    rms_difference_pcm_in_contamination: float
    difference_energy_pcm_squared: int
    reference_energy_pcm_squared: int
    difference_to_reference_energy_db: float | None
    objective_change_detected: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "scope": "FULL_TIMELINE_HASH_AND_ACOUSTIC_CONTAMINATION_AGGREGATES",
            "difference_encoding": "SIGNED_PCM_DELTA_S32LE_FULL_TIMELINE",
            "difference_payload_sha256": self.difference_payload_sha256,
            "changed_sample_count": self.changed_sample_count,
            "changed_sample_fraction_in_contamination": self.changed_sample_fraction_in_contamination,
            "affected_analysis_frame_count": self.affected_analysis_frame_count,
            "analysis_frame_length_samples": _FRAME_LENGTH,
            "analysis_hop_length_samples": _HOP_LENGTH,
            "peak_abs_difference_pcm": self.peak_abs_difference_pcm,
            "rms_difference_pcm_in_contamination": self.rms_difference_pcm_in_contamination,
            "difference_energy_pcm_squared": self.difference_energy_pcm_squared,
            "reference_energy_pcm_squared": self.reference_energy_pcm_squared,
            "difference_to_reference_energy_db": self.difference_to_reference_energy_db,
            "objective_change_detected": self.objective_change_detected,
            "objective_improvement_status": "UNCONFIRMED",
            "calibration_status": "UNCALIBRATED",
        }


@dataclass(frozen=True, slots=True)
class F0ApplicabilityEvidence:
    applicability_status: str
    binding_status: str
    evaluator_id: str | None
    evaluator_version: str | None
    evidence_sha256: str | None
    shared_voiced_frame_fraction: float | None
    mean_absolute_error_cents: float | None
    contour_similarity: float | None
    vuv_mismatch_rate: float | None
    unavailable_reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "applicability_status": self.applicability_status,
            "binding_status": self.binding_status,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "evidence_sha256": self.evidence_sha256,
            "measurement_scope": "ACOUSTIC_CONTAMINATION_SPAN_ONLY",
            "shared_voiced_frame_fraction": self.shared_voiced_frame_fraction,
            "mean_absolute_error_cents": self.mean_absolute_error_cents,
            "contour_similarity": self.contour_similarity,
            "vuv_mismatch_rate": self.vuv_mismatch_rate,
            "calibration_status": "UNCALIBRATED",
            "interpretation": "CURRENT_REFERENCE_PRESERVATION_ONLY_NO_PHONEME_OR_TARGET_CLAIM",
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True, slots=True)
class CandidateForensicEvidence:
    candidate_id: str
    strategy: str
    generation_receipt_sha256: str | None
    preview_pcm_sha256: str
    declared_actual_edit_span: SampleSpan | None
    technical: TechnicalEvidence
    locality: LocalityEvidence
    difference: DifferenceEvidence
    f0: F0ApplicabilityEvidence
    acoustic_metrics: tuple[ForensicMetric, ...]

    def _body_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "strategy": self.strategy,
            "generation_receipt_sha256": self.generation_receipt_sha256,
            "preview_pcm_sha256": self.preview_pcm_sha256,
            "declared_actual_edit_span": (
                None if self.declared_actual_edit_span is None else self.declared_actual_edit_span.to_dict()
            ),
            "technical": self.technical.to_dict(),
            "locality": self.locality.to_dict(),
            "difference": self.difference.to_dict(),
            "f0": self.f0.to_dict(),
            "acoustic_metrics": [metric.to_dict() for metric in self.acoustic_metrics],
            "quality_claim": "NONE_DESCRIPTIVE_UNCALIBRATED",
            "phoneme_claim": "NONE",
        }

    @property
    def evidence_sha256(self) -> str:
        return _canonical_sha256(self._body_dict())

    def to_dict(self) -> dict[str, object]:
        return {**self._body_dict(), "evidence_sha256": self.evidence_sha256}


@dataclass(frozen=True, slots=True)
class SelfDonorForensicComparison:
    run_id: str
    created_at: str
    source_phase2h_record_sha256: str
    current_pcm_sha256: str
    current_sample_count: int
    span_plan: SelfDonorSpanPlan
    candidates: tuple[CandidateForensicEvidence, ...]

    def _body_dict(self) -> dict[str, object]:
        span_plan = self.span_plan.to_dict()
        profile = forensic_analysis_profile()
        return {
            "schema_version": FORENSIC_SCHEMA_VERSION,
            "evaluator_id": FORENSIC_EVALUATOR_ID,
            "evaluator_version": FORENSIC_EVALUATOR_VERSION,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "source_phase2h_record_sha256": self.source_phase2h_record_sha256,
            "current": {
                "pcm_sha256": self.current_pcm_sha256,
                "sample_rate": _SAMPLE_RATE,
                "channel_count": 1,
                "sample_count": self.current_sample_count,
                "role": "CURRENT_CORRUPTED",
            },
            "span_plan": span_plan,
            "span_plan_sha256": _canonical_sha256(span_plan),
            "analysis_profile": profile,
            "comparison_status": "MEASURED_UNCALIBRATED_DESCRIPTIVE_ONLY",
            "calibration_status": "UNCALIBRATED",
            "interpretation": "CHANGE_FROM_CURRENT_ONLY_NOT_CORRECTION_OR_QUALITY",
            "clean_target_status": "NOT_PROVIDED",
            "phoneme_status": "NOT_EVALUATED",
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "ranking": {
                "status": "NOT_RANKED_UNCALIBRATED",
                "selected_candidate_id": None,
                "automatic_adoption": False,
                "fail_closed_pre_review": "NO_OP_REMAINS_AVAILABLE",
            },
        }

    @property
    def record_sha256(self) -> str:
        return _canonical_sha256(self._body_dict())

    def to_dict(self) -> dict[str, object]:
        record = {**self._body_dict(), "record_sha256": self.record_sha256}
        verify_self_donor_forensic_record(record)
        return _detached(record)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class _FrameFeatures:
    magnitudes: tuple[float, ...]
    log_magnitudes: tuple[float, ...]
    rms: float
    harmonicity: float | None
    high_band_fraction: float | None
    transient_proxy: float | None


def _analysis_profile_body() -> dict[str, object]:
    return {
        "profile_id": "vocal-repairer.self-donor-forensics.pcm48k/1.0.0",
        "reference_role": "CURRENT_CORRUPTED",
        "pcm_scale": 32768.0,
        "frame_length_samples": _FRAME_LENGTH,
        "hop_length_samples": _HOP_LENGTH,
        "fft_size": _FFT_SIZE,
        "window": "PERIODIC_HANN",
        "boundary_half_window_samples": _BOUNDARY_HALF_WINDOW,
        "high_band_start_hz": _HIGH_BAND_START_HZ,
        "high_band_end_hz": _SAMPLE_RATE // 2,
        "high_band_semantics": "MEASUREMENT_PARTITION_NOT_ACCEPTANCE_THRESHOLD",
        "harmonicity_proxy_min_lag_samples": _HARMONICITY_MIN_LAG,
        "harmonicity_proxy_max_lag_samples": _HARMONICITY_MAX_LAG,
        "log_magnitude_floor": _LOG_MAGNITUDE_FLOOR,
        "log_floor_semantics": "NUMERICAL_STABILIZATION_NOT_QUALITY_THRESHOLD",
        "scope_policy": "COMMON_PLAN_SPANS_FOR_COMPARISON_ACTUAL_EDIT_FOR_LOCALITY_ONLY",
        "calibration_status": "UNCALIBRATED",
    }


def forensic_analysis_profile() -> dict[str, object]:
    body = _analysis_profile_body()
    return {**body, "profile_sha256": _canonical_sha256(body)}


def _fft(values: Sequence[complex]) -> list[complex]:
    length = len(values)
    if length < 1 or length & (length - 1):
        raise ValidationError("forensic FFT length must be a positive power of two")
    output = list(values)
    j = 0
    for index in range(1, length):
        bit = length >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if index < j:
            output[index], output[j] = output[j], output[index]
    size = 2
    while size <= length:
        root = complex(math.cos(-2.0 * math.pi / size), math.sin(-2.0 * math.pi / size))
        half = size // 2
        for start in range(0, length, size):
            twiddle = 1.0 + 0.0j
            for offset in range(half):
                even = output[start + offset]
                odd = output[start + offset + half] * twiddle
                output[start + offset] = even + odd
                output[start + offset + half] = even - odd
                twiddle *= root
        size *= 2
    return output


def _periodic_hann(length: int) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * index / length) for index in range(length))


_FRAME_WINDOW = _periodic_hann(_FRAME_LENGTH)
_BOUNDARY_WINDOW = _periodic_hann(_BOUNDARY_HALF_WINDOW)


def _magnitudes(values: Sequence[float], window: Sequence[float]) -> tuple[float, ...]:
    if len(values) != len(window) or len(values) > _FFT_SIZE:
        raise ValidationError("forensic spectrum received an invalid frame")
    padded = [complex(value * weight, 0.0) for value, weight in zip(values, window, strict=True)]
    padded.extend([0.0j] * (_FFT_SIZE - len(padded)))
    spectrum = _fft(padded)
    return tuple(abs(spectrum[index]) for index in range(_FFT_SIZE // 2 + 1))


def _harmonicity_proxy(values: Sequence[float]) -> float | None:
    mean = sum(values) / len(values)
    centered = [value - mean for value in values]
    if sum(value * value for value in centered) <= 0.0:
        return None
    best: float | None = None
    maximum_lag = min(_HARMONICITY_MAX_LAG, len(centered) - 1)
    for lag in range(_HARMONICITY_MIN_LAG, maximum_lag + 1):
        left = centered[:-lag]
        right = centered[lag:]
        left_energy = sum(value * value for value in left)
        right_energy = sum(value * value for value in right)
        if left_energy <= 0.0 or right_energy <= 0.0:
            continue
        correlation = sum(a * b for a, b in zip(left, right, strict=True)) / math.sqrt(
            left_energy * right_energy
        )
        best = correlation if best is None else max(best, correlation)
    return None if best is None else max(0.0, min(1.0, best))


def _frame_features(audio: PCM16Audio, start: int) -> _FrameFeatures:
    values = tuple(float(value) / 32768.0 for value in audio.samples[start : start + _FRAME_LENGTH])
    if len(values) != _FRAME_LENGTH:
        raise ValidationError("forensic frame exceeds the PCM timeline")
    magnitudes = _magnitudes(values, _FRAME_WINDOW)
    analysis_bins = magnitudes[1:]
    logs = tuple(20.0 * math.log10(max(value, _LOG_MAGNITUDE_FLOOR)) for value in analysis_bins)
    signal_energy = sum(value * value for value in values)
    rms = math.sqrt(signal_energy / len(values))
    spectral_energy = sum(value * value for value in analysis_bins)
    first_high_bin = math.ceil(_HIGH_BAND_START_HZ * _FFT_SIZE / _SAMPLE_RATE)
    high_energy = sum(magnitudes[index] ** 2 for index in range(first_high_bin, len(magnitudes)))
    high_band = None if spectral_energy <= 0.0 else high_energy / spectral_energy
    difference_energy = sum(
        (right - left) ** 2 for left, right in zip(values, values[1:])
    )
    transient = None if signal_energy <= 0.0 else difference_energy / signal_energy
    return _FrameFeatures(
        tuple(analysis_bins),
        logs,
        rms,
        _harmonicity_proxy(values),
        high_band,
        transient,
    )


def _features_for_span(audio: PCM16Audio, span: SampleSpan) -> tuple[_FrameFeatures, ...]:
    if span.length < _FRAME_LENGTH:
        return ()
    return tuple(
        _frame_features(audio, start)
        for start in range(span.start_sample, span.end_sample - _FRAME_LENGTH + 1, _HOP_LENGTH)
    )


def _normalized_spectral_flux(left: Sequence[float], right: Sequence[float]) -> float | None:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return None
    return math.sqrt(
        sum(
            (right_value / right_norm - left_value / left_norm) ** 2
            for left_value, right_value in zip(left, right, strict=True)
        )
    )


def _flux_series(features: Sequence[_FrameFeatures]) -> tuple[float | None, ...]:
    return tuple(
        _normalized_spectral_flux(left.magnitudes, right.magnitudes)
        for left, right in zip(features, features[1:])
    )


def _unavailable_metric(
    metric_id: str,
    scope: str,
    statistic: str,
    unit: str,
    status: ForensicMetricStatus,
    reason: str,
    interpretation: str,
) -> ForensicMetric:
    return ForensicMetric(
        metric_id,
        scope,
        statistic,
        status,
        None,
        None,
        None,
        unit,
        0,
        interpretation,
        reason,
    )


def _paired_aggregates(
    metric_id: str,
    scope: str,
    unit: str,
    current_values: Sequence[float | None],
    candidate_values: Sequence[float | None],
    *,
    statistics: tuple[str, ...],
    interpretation: str,
    empty_status: ForensicMetricStatus = ForensicMetricStatus.NOT_APPLICABLE,
) -> tuple[ForensicMetric, ...]:
    if len(current_values) != len(candidate_values):
        raise ValidationError("aligned forensic observations differ in length")
    paired = tuple(
        (float(current), float(candidate))
        for current, candidate in zip(current_values, candidate_values, strict=True)
        if current is not None and candidate is not None
    )
    if not paired:
        return tuple(
            _unavailable_metric(
                metric_id,
                scope,
                statistic,
                unit,
                empty_status,
                "no aligned finite observations in the declared scope",
                interpretation,
            )
            for statistic in statistics
        )
    current = tuple(item[0] for item in paired)
    candidate = tuple(item[1] for item in paired)
    results: list[ForensicMetric] = []
    for statistic in statistics:
        if statistic == "median":
            current_value = float(median(current))
            candidate_value = float(median(candidate))
        elif statistic == "maximum":
            current_value = max(current)
            candidate_value = max(candidate)
        else:
            raise ValidationError("unsupported forensic aggregate statistic")
        results.append(
            ForensicMetric(
                metric_id,
                scope,
                statistic,
                ForensicMetricStatus.MEASURED,
                current_value,
                candidate_value,
                candidate_value - current_value,
                unit,
                len(paired),
                interpretation,
            )
        )
    return tuple(results)


def _scope_metrics(
    scope_name: str,
    current_features: Sequence[_FrameFeatures],
    candidate_features: Sequence[_FrameFeatures],
) -> tuple[ForensicMetric, ...]:
    if len(current_features) != len(candidate_features):
        raise ValidationError("Current/Candidate feature frame counts differ")
    if not current_features:
        definitions = (
            ("log_spectral_distance", "dB_rms", ("median", "maximum")),
            ("normalized_autocorrelation_harmonicity_proxy", "correlation", ("median",)),
            ("spectral_flux_l2", "normalized_l2", ("median", "maximum")),
            ("high_band_energy_fraction_4khz_nyquist", "fraction", ("median",)),
            ("rms_linear_normalized", "full_scale_fraction", ("median", "maximum")),
            ("normalized_first_difference_energy_transient_proxy", "ratio", ("median", "maximum")),
        )
        return tuple(
            _unavailable_metric(
                metric_id,
                scope_name,
                statistic,
                unit,
                ForensicMetricStatus.NOT_EVALUATED,
                "scope is shorter than one 20 ms analysis frame",
                "DESCRIPTIVE_CHANGE_ONLY_NOT_QUALITY_OR_PHONEME",
            )
            for metric_id, unit, statistics in definitions
            for statistic in statistics
        )

    spectral_distance = tuple(
        math.sqrt(
            sum((candidate - current) ** 2 for current, candidate in zip(left.log_magnitudes, right.log_magnitudes, strict=True))
            / len(left.log_magnitudes)
        )
        for left, right in zip(current_features, candidate_features, strict=True)
    )
    metrics: list[ForensicMetric] = []
    metrics.extend(
        _paired_aggregates(
            "log_spectral_distance",
            scope_name,
            "dB_rms",
            (0.0,) * len(spectral_distance),
            spectral_distance,
            statistics=("median", "maximum"),
            interpretation="SPECTRAL_CHANGE_MAGNITUDE_NOT_IMPROVEMENT",
        )
    )
    metrics.extend(
        _paired_aggregates(
            "normalized_autocorrelation_harmonicity_proxy",
            scope_name,
            "correlation",
            tuple(item.harmonicity for item in current_features),
            tuple(item.harmonicity for item in candidate_features),
            statistics=("median",),
            interpretation="PERIODICITY_PROXY_NOT_F0_CONFIDENCE_OR_PHONEME",
        )
    )
    current_flux = _flux_series(current_features)
    candidate_flux = _flux_series(candidate_features)
    metrics.extend(
        _paired_aggregates(
            "spectral_flux_l2",
            scope_name,
            "normalized_l2",
            current_flux,
            candidate_flux,
            statistics=("median", "maximum"),
            interpretation="FRAME_TO_FRAME_SPECTRAL_CHANGE_NOT_TRANSIENT_IDENTITY",
            empty_status=ForensicMetricStatus.NOT_EVALUATED,
        )
    )
    metrics.extend(
        _paired_aggregates(
            "high_band_energy_fraction_4khz_nyquist",
            scope_name,
            "fraction",
            tuple(item.high_band_fraction for item in current_features),
            tuple(item.high_band_fraction for item in candidate_features),
            statistics=("median",),
            interpretation="HIGH_BAND_ENERGY_CHANGE_NOT_QUALITY_DIRECTION",
        )
    )
    metrics.extend(
        _paired_aggregates(
            "rms_linear_normalized",
            scope_name,
            "full_scale_fraction",
            tuple(item.rms for item in current_features),
            tuple(item.rms for item in candidate_features),
            statistics=("median", "maximum"),
            interpretation="LEVEL_CHANGE_ONLY_NOT_LOUDNESS_ACCEPTANCE",
        )
    )
    metrics.extend(
        _paired_aggregates(
            "normalized_first_difference_energy_transient_proxy",
            scope_name,
            "ratio",
            tuple(item.transient_proxy for item in current_features),
            tuple(item.transient_proxy for item in candidate_features),
            statistics=("median", "maximum"),
            interpretation="APERIODICITY_TRANSIENT_PROXY_NOT_CONSONANT_OR_PHONEME_EVIDENCE",
        )
    )
    return tuple(metrics)


def _rms_values(audio: PCM16Audio, start: int, end: int) -> float:
    values = audio.samples[start:end]
    if not values:
        raise ValidationError("RMS window is empty")
    return math.sqrt(sum((float(value) / 32768.0) ** 2 for value in values) / len(values))


def _boundary_flux(audio: PCM16Audio, boundary: int) -> float | None:
    left = tuple(
        float(value) / 32768.0
        for value in audio.samples[boundary - _BOUNDARY_HALF_WINDOW : boundary]
    )
    right = tuple(
        float(value) / 32768.0
        for value in audio.samples[boundary : boundary + _BOUNDARY_HALF_WINDOW]
    )
    if len(left) != _BOUNDARY_HALF_WINDOW or len(right) != _BOUNDARY_HALF_WINDOW:
        return None
    return _normalized_spectral_flux(
        _magnitudes(left, _BOUNDARY_WINDOW)[1:],
        _magnitudes(right, _BOUNDARY_WINDOW)[1:],
    )


def _boundary_metrics(
    current: PCM16Audio,
    candidate: PCM16Audio,
    boundaries: Sequence[tuple[str, int]],
) -> tuple[ForensicMetric, ...]:
    metrics: list[ForensicMetric] = []
    for name, boundary in boundaries:
        scope = f"boundary:{name}"
        if boundary <= 0 or boundary >= current.frame_count:
            for metric_id, unit in (
                ("waveform_step", "full_scale_fraction"),
                ("rms_transition", "full_scale_fraction"),
                ("spectral_flux_l2", "normalized_l2"),
            ):
                metrics.append(
                    _unavailable_metric(
                        metric_id,
                        scope,
                        "boundary",
                        unit,
                        ForensicMetricStatus.NOT_EVALUATED,
                        "boundary lacks a valid PCM neighbor",
                        "BOUNDARY_CHANGE_ONLY_NOT_ACCEPTANCE",
                    )
                )
            continue
        current_step = (int(current.samples[boundary]) - int(current.samples[boundary - 1])) / 32768.0
        candidate_step = (
            int(candidate.samples[boundary]) - int(candidate.samples[boundary - 1])
        ) / 32768.0
        metrics.append(
            ForensicMetric(
                "waveform_step",
                scope,
                "boundary",
                ForensicMetricStatus.MEASURED,
                current_step,
                candidate_step,
                candidate_step - current_step,
                "full_scale_fraction",
                1,
                "SAMPLE_STEP_CHANGE_NOT_BOUNDARY_ACCEPTANCE",
            )
        )
        if (
            boundary < _BOUNDARY_HALF_WINDOW
            or boundary + _BOUNDARY_HALF_WINDOW > current.frame_count
        ):
            metrics.append(
                _unavailable_metric(
                    "rms_transition",
                    scope,
                    "boundary",
                    "full_scale_fraction",
                    ForensicMetricStatus.NOT_EVALUATED,
                    "boundary lacks the declared two-sided 10 ms RMS context",
                    "RMS_TRANSITION_CHANGE_NOT_ACCEPTANCE",
                )
            )
            metrics.append(
                _unavailable_metric(
                    "spectral_flux_l2",
                    scope,
                    "boundary",
                    "normalized_l2",
                    ForensicMetricStatus.NOT_EVALUATED,
                    "boundary lacks the declared two-sided 10 ms spectral context",
                    "BOUNDARY_SPECTRAL_CHANGE_NOT_ACCEPTANCE",
                )
            )
            continue
        current_rms_transition = _rms_values(current, boundary, boundary + _BOUNDARY_HALF_WINDOW) - _rms_values(
            current, boundary - _BOUNDARY_HALF_WINDOW, boundary
        )
        candidate_rms_transition = _rms_values(
            candidate, boundary, boundary + _BOUNDARY_HALF_WINDOW
        ) - _rms_values(candidate, boundary - _BOUNDARY_HALF_WINDOW, boundary)
        metrics.append(
            ForensicMetric(
                "rms_transition",
                scope,
                "boundary",
                ForensicMetricStatus.MEASURED,
                current_rms_transition,
                candidate_rms_transition,
                candidate_rms_transition - current_rms_transition,
                "full_scale_fraction",
                1,
                "RMS_TRANSITION_CHANGE_NOT_ACCEPTANCE",
            )
        )
        current_flux = _boundary_flux(current, boundary)
        candidate_flux = _boundary_flux(candidate, boundary)
        if current_flux is None or candidate_flux is None:
            metrics.append(
                _unavailable_metric(
                    "spectral_flux_l2",
                    scope,
                    "boundary",
                    "normalized_l2",
                    ForensicMetricStatus.NOT_APPLICABLE,
                    "one or both boundary half-windows have zero spectral energy",
                    "BOUNDARY_SPECTRAL_CHANGE_NOT_ACCEPTANCE",
                )
            )
        else:
            metrics.append(
                ForensicMetric(
                    "spectral_flux_l2",
                    scope,
                    "boundary",
                    ForensicMetricStatus.MEASURED,
                    current_flux,
                    candidate_flux,
                    candidate_flux - current_flux,
                    "normalized_l2",
                    1,
                    "BOUNDARY_SPECTRAL_CHANGE_NOT_ACCEPTANCE",
                )
            )
    return tuple(metrics)


def _actual_edit(source: PCM16Audio, candidate: PCM16Audio) -> tuple[SampleSpan | None, int]:
    first: int | None = None
    last: int | None = None
    count = 0
    for index, (left, right) in enumerate(zip(source.samples, candidate.samples, strict=True)):
        if left != right:
            first = index if first is None else first
            last = index
            count += 1
    return (None if first is None else SampleSpan(first, last + 1), count)  # type: ignore[operator]


def _new_clipping_count(source: PCM16Audio, candidate: PCM16Audio) -> int:
    limits = {-32_768, 32_767}
    return sum(
        1
        for left, right in zip(source.samples, candidate.samples, strict=True)
        if right in limits and left not in limits
    )


def _technical_and_locality(
    current: PCM16Audio,
    candidate: ForensicCandidateInput,
    plan: SelfDonorSpanPlan,
) -> tuple[TechnicalEvidence, LocalityEvidence]:
    preview = candidate.full_preview
    if (
        preview.sample_rate != current.sample_rate
        or preview.channels != current.channels
        or preview.frame_count != current.frame_count
    ):
        raise ValidationError("Current/Candidate PCM dimensions differ")
    observed, changed_count = _actual_edit(current, preview)
    clipping = _new_clipping_count(current, preview)
    if clipping:
        raise ValidationError("forensic Candidate introduced new clipping")
    if candidate.strategy == NO_OP_STRATEGY:
        if observed is not None or changed_count:
            raise ValidationError("NO_OP is not exact full-timeline PCM identity")
    else:
        if observed is None:
            raise ValidationError("generated forensic Candidate made no PCM change")
        if observed != candidate.actual_edit_span:
            raise ValidationError("declared actual edit span does not match direct PCM comparison")
        if not plan.contamination_span.contains(observed):
            raise ValidationError("actual edit span escaped acoustic contamination")

    for frame, (left, right) in enumerate(zip(current.samples, preview.samples, strict=True)):
        if left == right:
            continue
        if not plan.blend_span.start_sample <= frame < plan.blend_span.end_sample:
            raise ValidationError("Candidate mutated PCM outside blend span")
        if candidate.actual_edit_span is None or not (
            candidate.actual_edit_span.start_sample <= frame < candidate.actual_edit_span.end_sample
        ):
            raise ValidationError("Candidate mutated PCM outside declared actual edit span")
    outside_blend = current.frame_count - plan.blend_span.length
    if outside_blend <= 0:
        raise ValidationError("locality comparison has no samples outside blend span")
    outside_actual = (
        current.frame_count
        if candidate.actual_edit_span is None
        else current.frame_count - candidate.actual_edit_span.length
    )
    if outside_actual <= 0:
        raise ValidationError("locality comparison has no samples outside actual edit")
    technical = TechnicalEvidence(
        current.sample_rate,
        current.channels,
        current.frame_count,
        changed_count,
        clipping,
        observed,
    )
    locality = LocalityEvidence(
        outside_blend,
        outside_actual,
        observed is None or plan.contamination_span.contains(observed),
    )
    return technical, locality


def _difference_evidence(
    current: PCM16Audio,
    candidate: PCM16Audio,
    plan: SelfDonorSpanPlan,
) -> DifferenceEvidence:
    digest = sha256()
    changed_count = 0
    peak = 0
    contamination_differences: list[int] = []
    reference_energy = 0
    for index, (left, right) in enumerate(zip(current.samples, candidate.samples, strict=True)):
        difference = int(right) - int(left)
        digest.update(struct.pack("<i", difference))
        if difference:
            changed_count += 1
            peak = max(peak, abs(difference))
        if plan.contamination_span.start_sample <= index < plan.contamination_span.end_sample:
            contamination_differences.append(difference)
            reference_energy += int(left) * int(left)
    if len(contamination_differences) != plan.contamination_span.length:
        raise ValidationError("difference evidence does not cover acoustic contamination")
    difference_energy = sum(value * value for value in contamination_differences)
    rms = math.sqrt(difference_energy / len(contamination_differences))
    affected_frames = 0
    for offset in range(0, len(contamination_differences) - _FRAME_LENGTH + 1, _HOP_LENGTH):
        if any(contamination_differences[offset : offset + _FRAME_LENGTH]):
            affected_frames += 1
    ratio_db = (
        None
        if difference_energy == 0 or reference_energy == 0
        else 10.0 * math.log10(difference_energy / reference_energy)
    )
    return DifferenceEvidence(
        digest.hexdigest().upper(),
        changed_count,
        changed_count / plan.contamination_span.length,
        affected_frames,
        peak,
        rms,
        difference_energy,
        reference_energy,
        ratio_db,
        changed_count > 0,
    )


def _f0_evidence(
    candidate: ForensicCandidateInput,
    current_hash: str,
    output_hash: str,
    binding: F0PreservationBinding | None,
) -> F0ApplicabilityEvidence:
    if binding is None:
        if candidate.strategy == NO_OP_STRATEGY:
            return F0ApplicabilityEvidence(
                "IDENTITY_BASELINE_NO_F0_EVALUATOR_BINDING",
                "NOT_BOUND",
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                "exact PCM identity is known; pitch applicability was not measured",
            )
        return F0ApplicabilityEvidence(
            "NOT_EVALUATED_NO_CROSS_BINDING",
            "NOT_BOUND",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            "no existing Current-reference F0 evidence was supplied",
        )
    if binding.candidate_id != candidate.candidate_id:
        raise ValidationError("F0 binding Candidate mismatch")
    if binding.input_pcm_sha256 != current_hash or binding.output_pcm_sha256 != output_hash:
        raise ValidationError("F0 evidence is not bound to the exact Current/Candidate PCM")
    if binding.evidence_status == "NOT_EVALUATED":
        applicability = "NOT_EVALUATED_BY_BOUND_EVALUATOR"
    elif binding.shared_voiced_frame_fraction == 0.0:
        applicability = "NOT_APPLICABLE_NO_SHARED_VOICED_FRAMES"
    else:
        applicability = "APPLICABLE_SHARED_VOICED_FRAMES"
    return F0ApplicabilityEvidence(
        applicability,
        "HASH_BOUND_EXISTING_EVIDENCE",
        binding.evaluator_id,
        binding.evaluator_version,
        binding.evidence_sha256,
        binding.shared_voiced_frame_fraction,
        binding.mean_absolute_error_cents,
        binding.contour_similarity,
        binding.vuv_mismatch_rate,
        binding.unavailable_reason,
    )


def _candidate_metrics(
    current: PCM16Audio,
    candidate: PCM16Audio,
    plan: SelfDonorSpanPlan,
    current_features: dict[str, tuple[_FrameFeatures, ...]],
    actual_edit_span: SampleSpan | None,
) -> tuple[ForensicMetric, ...]:
    scopes = (
        ("acoustic_contamination_span", plan.contamination_span),
        ("coarse_phone_span_descriptive_only", plan.coarse_phone_span),
        ("core_span_descriptive_only", plan.core_span),
    )
    metrics: list[ForensicMetric] = []
    for name, span in scopes:
        metrics.extend(
            _scope_metrics(
                name,
                current_features[name],
                _features_for_span(candidate, span),
            )
        )
    boundaries: list[tuple[str, int]] = [
        ("contamination_start", plan.contamination_span.start_sample),
        ("onset_to_core", plan.core_span.start_sample),
        ("core_to_return", plan.core_span.end_sample),
        ("contamination_end", plan.contamination_span.end_sample),
    ]
    if actual_edit_span is not None:
        boundaries.extend(
            (
                ("actual_edit_start", actual_edit_span.start_sample),
                ("actual_edit_end", actual_edit_span.end_sample),
            )
        )
    metrics.extend(_boundary_metrics(current, candidate, boundaries))
    return tuple(sorted(metrics, key=lambda item: (item.scope, item.metric_id, item.statistic)))


def compare_self_donor_candidates(
    *,
    current: PCM16Audio,
    candidates: tuple[ForensicCandidateInput, ...],
    plan: SelfDonorSpanPlan,
    run_id: str,
    created_at: str,
    source_phase2h_record_sha256: str,
    f0_bindings: tuple[F0PreservationBinding, ...] = (),
) -> SelfDonorForensicComparison:
    """Compare A/B/NO_OP without producing a quality or correction claim."""

    if not isinstance(current, PCM16Audio):
        raise ValidationError("forensic comparison requires Current PCM16Audio")
    if current.sample_rate != _SAMPLE_RATE or current.channels != 1:
        raise ValidationError("Phase 2-H.1 forensics require canonical mono PCM16 at 48 kHz")
    if not isinstance(plan, SelfDonorSpanPlan) or plan.sample_rate != current.sample_rate:
        raise ValidationError("forensic span plan is missing or has the wrong sample rate")
    if plan.render_span.end_sample > current.frame_count:
        raise ValidationError("forensic span plan exceeds the Current timeline")
    if not _RUN_ID.fullmatch(run_id):
        raise ValidationError("forensic run_id is invalid")
    _timestamp(created_at)
    _require_sha256(source_phase2h_record_sha256, "source_phase2h_record_sha256")
    if len(candidates) != 3:
        raise ValidationError("forensic comparison requires exactly A, B, and NO_OP")
    by_strategy = {candidate.strategy: candidate for candidate in candidates}
    if len(by_strategy) != 3 or set(by_strategy) != _STRATEGIES:
        raise ValidationError("forensic comparison requires one unique A, B, and NO_OP strategy")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValidationError("forensic Candidate IDs must be unique")
    bindings: dict[str, F0PreservationBinding] = {}
    for binding in f0_bindings:
        if binding.candidate_id in bindings:
            raise ValidationError("duplicate F0 binding for one Candidate")
        if binding.candidate_id not in candidate_ids:
            raise ValidationError("F0 binding references an unknown Candidate")
        bindings[binding.candidate_id] = binding

    current_hash = pcm_sha256(current)
    scope_spans = {
        "acoustic_contamination_span": plan.contamination_span,
        "coarse_phone_span_descriptive_only": plan.coarse_phone_span,
        "core_span_descriptive_only": plan.core_span,
    }
    current_features = {
        name: _features_for_span(current, span) for name, span in scope_spans.items()
    }
    evidence: list[CandidateForensicEvidence] = []
    for strategy in _STRATEGY_ORDER:
        candidate = by_strategy[strategy]
        output_hash = pcm_sha256(candidate.full_preview)
        technical, locality = _technical_and_locality(current, candidate, plan)
        difference = _difference_evidence(current, candidate.full_preview, plan)
        f0 = _f0_evidence(candidate, current_hash, output_hash, bindings.get(candidate.candidate_id))
        metrics = _candidate_metrics(
            current,
            candidate.full_preview,
            plan,
            current_features,
            candidate.actual_edit_span,
        )
        evidence.append(
            CandidateForensicEvidence(
                candidate.candidate_id,
                candidate.strategy,
                candidate.generation_receipt_sha256,
                output_hash,
                candidate.actual_edit_span,
                technical,
                locality,
                difference,
                f0,
                metrics,
            )
        )
    result = SelfDonorForensicComparison(
        run_id,
        created_at,
        source_phase2h_record_sha256,
        current_hash,
        current.frame_count,
        plan,
        tuple(evidence),
    )
    # Construction is not complete until the sanitized aggregate record is
    # independently hash-verified.
    result.to_dict()
    return result


def _require_safe_record_value(value: object, field: str = "record") -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field} contains a non-finite number")
        return
    if isinstance(value, str):
        if re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith(("\\\\", "/", "file:")):
            raise ValidationError(f"{field} contains a filesystem path")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_safe_record_value(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValidationError(f"{field} has an invalid key")
            lowered = key.lower()
            if lowered in {"audio", "samples", "pcm_samples", "trajectory", "trajectories", "path", "paths"}:
                raise ValidationError(f"{field}.{key} is a forbidden payload field")
            if lowered.endswith(("_path", "_paths")):
                raise ValidationError(f"{field}.{key} is a forbidden path field")
            _require_safe_record_value(item, f"{field}.{key}")
        return
    raise ValidationError(f"{field} contains a non-JSON or binary value")


def verify_self_donor_forensic_record(record: object) -> None:
    """Verify canonical hashes and the no-claim/no-payload record contract."""

    if not isinstance(record, dict):
        raise ValidationError("forensic record must be an object")
    _require_safe_record_value(record)
    expected_top = {
        "schema_version",
        "evaluator_id",
        "evaluator_version",
        "run_id",
        "created_at",
        "source_phase2h_record_sha256",
        "current",
        "span_plan",
        "span_plan_sha256",
        "analysis_profile",
        "comparison_status",
        "calibration_status",
        "interpretation",
        "clean_target_status",
        "phoneme_status",
        "candidates",
        "ranking",
        "record_sha256",
    }
    if set(record) != expected_top:
        raise ValidationError("forensic record has unexpected or missing top-level fields")
    if record["schema_version"] != FORENSIC_SCHEMA_VERSION:
        raise ValidationError("forensic record schema version mismatch")
    if record["evaluator_id"] != FORENSIC_EVALUATOR_ID or record["evaluator_version"] != FORENSIC_EVALUATOR_VERSION:
        raise ValidationError("forensic evaluator identity mismatch")
    _require_sha256(record["source_phase2h_record_sha256"], "source Phase 2-H record SHA-256")  # type: ignore[arg-type]
    _require_sha256(record["record_sha256"], "forensic record SHA-256")  # type: ignore[arg-type]
    body = dict(record)
    recorded_hash = body.pop("record_sha256")
    if _canonical_sha256(body) != recorded_hash:
        raise ValidationError("forensic record SHA-256 mismatch")
    profile = record["analysis_profile"]
    if not isinstance(profile, dict):
        raise ValidationError("forensic analysis profile must be an object")
    expected_profile = forensic_analysis_profile()
    if profile != expected_profile:
        raise ValidationError("forensic analysis profile is not the fixed versioned profile")
    span_plan = record["span_plan"]
    if not isinstance(span_plan, dict) or _canonical_sha256(span_plan) != record["span_plan_sha256"]:
        raise ValidationError("forensic span-plan hash mismatch")
    current = record["current"]
    if not isinstance(current, dict) or set(current) != {
        "pcm_sha256", "sample_rate", "channel_count", "sample_count", "role"
    }:
        raise ValidationError("forensic Current identity is malformed")
    _require_sha256(current["pcm_sha256"], "Current PCM SHA-256")  # type: ignore[arg-type]
    if current["sample_rate"] != _SAMPLE_RATE or current["channel_count"] != 1 or current["role"] != "CURRENT_CORRUPTED":
        raise ValidationError("forensic Current identity is not canonical")
    if record["comparison_status"] != "MEASURED_UNCALIBRATED_DESCRIPTIVE_ONLY":
        raise ValidationError("forensic comparison cannot claim qualification")
    if record["calibration_status"] != "UNCALIBRATED" or record["phoneme_status"] != "NOT_EVALUATED":
        raise ValidationError("forensic calibration/phoneme status was overstated")
    if record["clean_target_status"] != "NOT_PROVIDED":
        raise ValidationError("forensic record cannot claim a clean target")
    ranking = record["ranking"]
    if ranking != {
        "status": "NOT_RANKED_UNCALIBRATED",
        "selected_candidate_id": None,
        "automatic_adoption": False,
        "fail_closed_pre_review": "NO_OP_REMAINS_AVAILABLE",
    }:
        raise ValidationError("forensic record cannot rank or adopt a Candidate")
    candidates = record["candidates"]
    if not isinstance(candidates, list) or [item.get("strategy") for item in candidates if isinstance(item, dict)] != list(_STRATEGY_ORDER):
        raise ValidationError("forensic record must contain canonical A/B/NO_OP evidence")
    seen_ids: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValidationError("forensic Candidate evidence must be an object")
        expected_candidate_fields = {
            "candidate_id",
            "strategy",
            "generation_receipt_sha256",
            "preview_pcm_sha256",
            "declared_actual_edit_span",
            "technical",
            "locality",
            "difference",
            "f0",
            "acoustic_metrics",
            "quality_claim",
            "phoneme_claim",
            "evidence_sha256",
        }
        if set(candidate) != expected_candidate_fields:
            raise ValidationError("forensic Candidate evidence has unexpected fields")
        candidate_id = candidate["candidate_id"]
        if not isinstance(candidate_id, str) or not _CANDIDATE_ID.fullmatch(candidate_id) or candidate_id in seen_ids:
            raise ValidationError("forensic Candidate identity is invalid or duplicated")
        seen_ids.add(candidate_id)
        _require_sha256(candidate["preview_pcm_sha256"], "Candidate preview PCM SHA-256")  # type: ignore[arg-type]
        if candidate["strategy"] == NO_OP_STRATEGY:
            if candidate["generation_receipt_sha256"] is not None or candidate["declared_actual_edit_span"] is not None:
                raise ValidationError("forensic NO_OP binding is malformed")
        else:
            _require_sha256(candidate["generation_receipt_sha256"], "Candidate generation-receipt SHA-256")  # type: ignore[arg-type]
        if candidate["quality_claim"] != "NONE_DESCRIPTIVE_UNCALIBRATED" or candidate["phoneme_claim"] != "NONE":
            raise ValidationError("forensic Candidate evidence contains an overclaim")
        if not isinstance(candidate["technical"], dict) or candidate["technical"].get("status") != "PASS_EXACT_INVARIANTS":
            raise ValidationError("forensic technical evidence is not fail-closed")
        if not isinstance(candidate["locality"], dict) or candidate["locality"].get("status") != "PASS_EXACT_PCM_EQUALITY":
            raise ValidationError("forensic locality evidence is not fail-closed")
        difference = candidate["difference"]
        if not isinstance(difference, dict):
            raise ValidationError("forensic difference evidence is malformed")
        _require_sha256(difference.get("difference_payload_sha256"), "difference payload SHA-256")  # type: ignore[arg-type]
        if (
            difference.get("objective_improvement_status") != "UNCONFIRMED"
            or difference.get("calibration_status") != "UNCALIBRATED"
        ):
            raise ValidationError("forensic difference evidence overstated improvement")
        expected_change = candidate["strategy"] != NO_OP_STRATEGY
        if difference.get("objective_change_detected") is not expected_change:
            raise ValidationError("forensic difference evidence conflicts with Candidate type")
        metrics = candidate["acoustic_metrics"]
        if not isinstance(metrics, list):
            raise ValidationError("forensic acoustic metrics must be a list")
        for metric in metrics:
            if not isinstance(metric, dict) or metric.get("calibration_status") != "UNCALIBRATED":
                raise ValidationError("forensic acoustic metric overstated calibration")
        recorded_evidence_hash = candidate["evidence_sha256"]
        _require_sha256(recorded_evidence_hash, "Candidate evidence SHA-256")  # type: ignore[arg-type]
        candidate_body = dict(candidate)
        candidate_body.pop("evidence_sha256")
        if _canonical_sha256(candidate_body) != recorded_evidence_hash:
            raise ValidationError("forensic Candidate evidence SHA-256 mismatch")
