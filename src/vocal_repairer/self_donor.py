"""Model-free, CURRENT_CORRUPTED-only micro-repair qualification primitives.

This module deliberately has no model/runtime/network dependency.  It creates
experimental, audition-only render signals and provenance records.  It never
claims phoneme correctness or treats Original Vocal as a corrected target.
"""

from __future__ import annotations

from array import array
import cmath
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Any, Sequence

from .audio import AdoptedCandidate, PCM16Audio, compose_candidates, encode_pcm16_wav, slice_audio
from .domain import RepairSpans, SampleSpan, utc_now
from .errors import ValidationError
from .guide_pipeline.audio import apply_delta_reinsertion
from .quality import LocalityReport, PcmComparisonContract, pcm_sha256, validate_outside_blend


SELF_DONOR_PUBLICATION_SCHEMA = "vocal-repairer.self-donor-publication/1.1"
SELF_DONOR_ALGORITHM_VERSION = "vocal-repairer.self-donor-model-free/1.1.0"
SUPPRESSION_STRATEGY = "SELF_DONOR_MICRO_REPAIR_SUPPRESSION"
BRIDGE_STRATEGY = "SELF_DONOR_MICRO_REPAIR_BRIDGE"
_STRATEGIES = frozenset({SUPPRESSION_STRATEGY, BRIDGE_STRATEGY})
_HEX = frozenset("0123456789ABCDEF")
_CANDIDATE_ID = re.compile(r"^candidate_[0-9a-f]{32}$")
_SCREENED_ANCHOR_STATUS = "SCREENED_BY_PHASE2G_DESCRIPTIVE_RULES"
_REJECTED_ANCHOR_STATUS = "REJECTED_BY_PHASE2G_DESCRIPTIVE_RULES"
_PAIR_COMPATIBILITY_STATUS = "MEASURED_UNCALIBRATED_NOT_QUALIFIED"
_PAIR_LOCALIZATION_PROVENANCE_STATUS = (
    "RUNNER_ATTESTED_EXACT_ALLOWLIST_NOT_REGISTRY_RESOLVED"
)
_REPLAY_SCHEMA = "vocal-repairer.self-donor-replay-metadata/1.1"


def _sha(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(character not in _HEX for character in value):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest().upper()


def _canonical_json_copy(value: object) -> object:
    """Return a detached JSON-only copy using the canonical evidence policy."""

    return json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


def _span(value: SampleSpan | None) -> dict[str, int] | None:
    return None if value is None else value.to_dict()


def _require_safe_replay_value(value: object, field: str = "replay_metadata") -> None:
    """Reject mutable binary/path payloads and non-canonical JSON values.

    Replay metadata is evidence embedded in a Project document.  It may name
    sample indices and algorithm settings, but it must not become a covert
    container for private audio, filesystem paths, or non-finite values.
    """

    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field} contains a non-finite number")
        return
    if isinstance(value, str):
        if re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith(("\\\\", "/")):
            raise ValidationError(f"{field} contains an absolute filesystem path")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_safe_replay_value(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValidationError(f"{field} keys must be non-empty strings")
            _require_safe_replay_value(item, f"{field}.{key}")
        return
    raise ValidationError(f"{field} contains a non-JSON or binary value")


@dataclass(frozen=True, slots=True)
class SelfDonorSpanPlan:
    """Explicit Phase 2-H operational spans on the Current Corrupted timeline."""

    semantic_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan
    contamination_span: SampleSpan
    coarse_phone_span: SampleSpan
    onset_support: SampleSpan
    core_span: SampleSpan
    return_support: SampleSpan
    stable_left_anchor: SampleSpan
    stable_right_anchor: SampleSpan
    sample_rate: int = 48_000

    def __post_init__(self) -> None:
        spans = self.repair_spans
        if self.sample_rate != 48_000:
            raise ValidationError("Phase 2-H qualification is fixed to the authorized 48 kHz fixture")
        for name, span in (
            ("contamination_span", self.contamination_span),
            ("coarse_phone_span", self.coarse_phone_span),
            ("onset_support", self.onset_support),
            ("core_span", self.core_span),
            ("return_support", self.return_support),
            ("stable_left_anchor", self.stable_left_anchor),
            ("stable_right_anchor", self.stable_right_anchor),
        ):
            if not spans.render_span.contains(span):
                raise ValidationError(f"{name} must be contained by render_span")
        if not spans.semantic_span.contains(self.contamination_span):
            raise ValidationError("the experimental edit must remain inside the formal semantic candidate")
        if not self.contamination_span.contains(self.coarse_phone_span):
            raise ValidationError("coarse_phone_span must remain inside acoustic contamination")
        if not self.coarse_phone_span.contains(self.core_span):
            raise ValidationError("aperiodic core must remain inside the distinct coarse_phone_span")
        if not self.contamination_span.contains(self.onset_support) or not self.contamination_span.contains(self.core_span) or not self.contamination_span.contains(self.return_support):
            raise ValidationError("event supports must remain inside acoustic contamination")
        if not (
            self.onset_support.start_sample == self.contamination_span.start_sample
            and self.onset_support.end_sample == self.core_span.start_sample
            and self.core_span.end_sample == self.return_support.start_sample
            and self.return_support.end_sample == self.contamination_span.end_sample
        ):
            raise ValidationError("onset/core/return supports must partition contamination exactly")
        if self.stable_left_anchor.end_sample > spans.blend_span.start_sample:
            raise ValidationError("left donor anchor must be outside the blend span")
        if self.stable_right_anchor.start_sample < spans.blend_span.end_sample:
            raise ValidationError("right donor anchor must be outside the blend span")

    @property
    def repair_spans(self) -> RepairSpans:
        return RepairSpans(self.semantic_span, self.render_span, self.blend_span)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.repair_spans.to_dict(),
            "contamination_span": self.contamination_span.to_dict(),
            "coarse_phone_span": self.coarse_phone_span.to_dict(),
            "onset_support": self.onset_support.to_dict(),
            "core_span": self.core_span.to_dict(),
            "return_support": self.return_support.to_dict(),
            "stable_left_anchor": self.stable_left_anchor.to_dict(),
            "stable_right_anchor": self.stable_right_anchor.to_dict(),
            "sample_rate": self.sample_rate,
        }

    @classmethod
    def from_dict(cls, value: object) -> "SelfDonorSpanPlan":
        if not isinstance(value, dict):
            raise ValidationError("self-donor span plan must be an object")
        return cls(
            semantic_span=SampleSpan.from_dict(value.get("semantic_span"), field="semantic_span"),
            render_span=SampleSpan.from_dict(value.get("render_span"), field="render_span"),
            blend_span=SampleSpan.from_dict(value.get("blend_span"), field="blend_span"),
            contamination_span=SampleSpan.from_dict(
                value.get("contamination_span"),
                field="contamination_span",
            ),
            coarse_phone_span=SampleSpan.from_dict(
                value.get("coarse_phone_span"),
                field="coarse_phone_span",
            ),
            onset_support=SampleSpan.from_dict(value.get("onset_support"), field="onset_support"),
            core_span=SampleSpan.from_dict(value.get("core_span"), field="core_span"),
            return_support=SampleSpan.from_dict(value.get("return_support"), field="return_support"),
            stable_left_anchor=SampleSpan.from_dict(
                value.get("stable_left_anchor"),
                field="stable_left_anchor",
            ),
            stable_right_anchor=SampleSpan.from_dict(
                value.get("stable_right_anchor"),
                field="stable_right_anchor",
            ),
            sample_rate=value.get("sample_rate"),
        )


@dataclass(frozen=True, slots=True)
class AnchorEvidence:
    span: SampleSpan
    status: str
    periodicity: float
    period_samples: int
    f0_hz: float
    zero_crossing_rate: float
    normalized_difference_energy: float
    rms_pcm: float
    peak_abs_pcm: int
    rejection_reasons: tuple[str, ...]
    confidence: str = "UNCALIBRATED"

    @property
    def audition_only_usable(self) -> bool:
        """Whether the fixed descriptive screen permits experimental use.

        This is intentionally not a model, donor-pair, or production quality
        qualification.  The still-missing continuity/stability observations
        remain explicit in :meth:`to_dict`.
        """

        return self.status == _SCREENED_ANCHOR_STATUS

    @property
    def qualified(self) -> bool:
        """Compatibility property that must never imply qualification."""

        return False

    def to_dict(self) -> dict[str, object]:
        return {
            "span": self.span.to_dict(),
            "status": self.status,
            "confidence": self.confidence,
            "periodicity": self.periodicity,
            "period_samples": self.period_samples,
            "f0_hz": self.f0_hz,
            "zero_crossing_rate": self.zero_crossing_rate,
            "normalized_difference_energy": self.normalized_difference_energy,
            "rms_pcm": self.rms_pcm,
            "peak_abs_pcm": self.peak_abs_pcm,
            "rejection_reasons": list(self.rejection_reasons),
            "audition_only_usable": self.audition_only_usable,
            "qualification_status": "NOT_QUALIFIED",
            "threshold_semantics": "INHERITED_PHASE2G_FIXED_UNFITTED_FEASIBILITY_RULES",
            "f0_confidence_status": "NOT_MEASURED_SEPARATELY_PERIODICITY_IS_NOT_F0_CONFIDENCE",
            "f0_continuity_status": "NOT_MEASURED",
            "spectral_stability_status": "NOT_MEASURED",
            "spectral_envelope_stability_status": "NOT_MEASURED",
            "transient_probability_status": "NOT_MEASURED",
        }


def analyze_anchor(audio: PCM16Audio, span: SampleSpan) -> AnchorEvidence:
    """Measure one proposed periodic donor without making a production PASS claim."""

    if audio.channels != 1 or audio.sample_rate != 48_000:
        raise ValidationError("self-donor analysis requires canonical 48 kHz mono PCM")
    if span.end_sample > audio.frame_count or span.length < 960:
        raise ValidationError("anchor is outside the PCM timeline or too short")
    values = [float(value) for value in audio.samples[span.start_sample : span.end_sample]]
    energy = sum(value * value for value in values)
    peak = max(abs(int(value)) for value in values)
    if energy <= 0.0:
        return AnchorEvidence(
            span,
            _REJECTED_ANCHOR_STATUS,
            0.0,
            0,
            0.0,
            0.0,
            math.inf,
            0.0,
            peak,
            ("ZERO_ENERGY",),
        )
    crossings = sum(
        1
        for left, right in zip(values, values[1:])
        if (left <= 0.0 < right) or (left >= 0.0 > right)
    )
    zcr = crossings / max(1, len(values) - 1)
    diff_energy = sum((right - left) ** 2 for left, right in zip(values, values[1:])) / energy
    mean = sum(values) / len(values)
    centered = [value - mean for value in values]
    best_lag = 0
    best_periodicity = -1.0
    for lag in range(60, min(600, len(centered) // 3) + 1):
        left = centered[:-lag]
        right = centered[lag:]
        left_energy = sum(value * value for value in left)
        right_energy = sum(value * value for value in right)
        if left_energy <= 0.0 or right_energy <= 0.0:
            continue
        correlation = sum(a * b for a, b in zip(left, right)) / math.sqrt(left_energy * right_energy)
        if correlation > best_periodicity:
            best_periodicity = correlation
            best_lag = lag
    best_periodicity = max(0.0, min(1.0, best_periodicity))
    reasons: list[str] = []
    if best_periodicity < 0.8:
        reasons.append("PERIODICITY_BELOW_PHASE2G_FEASIBILITY_RULE")
    if zcr > 0.15:
        reasons.append("ZCR_ABOVE_PHASE2G_FEASIBILITY_RULE")
    if diff_energy > 0.25:
        reasons.append("DIFFERENCE_ENERGY_ABOVE_PHASE2G_FEASIBILITY_RULE")
    if best_lag <= 0:
        reasons.append("NO_PERIOD_LAG")
    return AnchorEvidence(
        span,
        _REJECTED_ANCHOR_STATUS if reasons else _SCREENED_ANCHOR_STATUS,
        best_periodicity,
        best_lag,
        0.0 if best_lag <= 0 else audio.sample_rate / best_lag,
        zcr,
        diff_energy,
        math.sqrt(energy / len(values)),
        peak,
        tuple(reasons),
    )


def _require_anchors(audio: PCM16Audio, plan: SelfDonorSpanPlan) -> tuple[AnchorEvidence, AnchorEvidence]:
    left = analyze_anchor(audio, plan.stable_left_anchor)
    right = analyze_anchor(audio, plan.stable_right_anchor)
    if not left.audition_only_usable or not right.audition_only_usable:
        reasons = left.rejection_reasons + right.rejection_reasons
        raise ValidationError(
            "no two-sided donor passed the audition-only descriptive screen",
            details={"reasons": list(reasons)},
        )
    return left, right


def _donor_pair_compatibility(left: AnchorEvidence, right: AnchorEvidence) -> dict[str, object]:
    if left.f0_hz <= 0.0 or right.f0_hz <= 0.0 or left.rms_pcm <= 0.0 or right.rms_pcm <= 0.0:
        raise ValidationError("donor pair compatibility requires positive F0 and RMS observations")
    cents = abs(1200.0 * math.log2(right.f0_hz / left.f0_hz))
    rms_difference_db = abs(20.0 * math.log10(right.rms_pcm / left.rms_pcm))
    return {
        "status": _PAIR_COMPATIBILITY_STATUS,
        "qualification_status": "NOT_QUALIFIED",
        "acceptance_threshold": "NOT_DEFINED_UNCALIBRATED",
        "absolute_f0_difference_hz": abs(right.f0_hz - left.f0_hz),
        "absolute_f0_difference_cents": cents,
        "absolute_rms_difference_db": rms_difference_db,
        "f0_continuity_status": "NOT_MEASURED",
        "spectral_compatibility_status": "NOT_MEASURED",
        "transient_compatibility_status": "NOT_MEASURED",
        "use_authority": "EXPERIMENTAL_AUDITION_GENERATION_ONLY",
    }


def _fft(values: Sequence[complex], *, inverse: bool = False) -> list[complex]:
    length = len(values)
    if length < 1 or length & (length - 1):
        raise ValidationError("FFT length must be a positive power of two")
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
    direction = 1.0 if inverse else -1.0
    while size <= length:
        root = cmath.exp(direction * 2j * math.pi / size)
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
    if inverse:
        output = [value / length for value in output]
    return output


def _window(length: int) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * index / length) for index in range(length))


def _spectrum(audio: PCM16Audio, start: int, frame_length: int, fft_size: int, window: Sequence[float]) -> tuple[list[complex], float]:
    frame = [float(audio.samples[start + index]) * window[index] for index in range(frame_length)]
    rms = math.sqrt(sum(value * value for value in frame) / max(1.0, sum(value * value for value in window)))
    frame.extend([0.0] * (fft_size - frame_length))
    return _fft([complex(value, 0.0) for value in frame]), rms


def _reference_envelope(
    audio: PCM16Audio,
    span: SampleSpan,
    *,
    frame_length: int,
    hop: int,
    fft_size: int,
    window: Sequence[float],
) -> tuple[float, ...]:
    normalized: list[list[float]] = []
    for start in range(span.start_sample, span.end_sample - frame_length + 1, hop):
        spectrum, rms = _spectrum(audio, start, frame_length, fft_size, window)
        if rms > 0.0:
            normalized.append([abs(spectrum[bin_index]) / rms for bin_index in range(fft_size // 2 + 1)])
    if not normalized:
        raise ValidationError("anchor has no complete donor analysis frame")
    return tuple(median(frame[bin_index] for frame in normalized) for bin_index in range(fft_size // 2 + 1))


def _event_weight(sample: int, plan: SelfDonorSpanPlan) -> float:
    if sample < plan.contamination_span.start_sample or sample >= plan.contamination_span.end_sample:
        return 0.0
    if sample < plan.onset_support.end_sample:
        position = (sample - plan.onset_support.start_sample) / plan.onset_support.length
        return 0.5 - 0.5 * math.cos(math.pi * position)
    if sample < plan.return_support.start_sample:
        return 1.0
    position = (sample - plan.return_support.start_sample) / plan.return_support.length
    return 0.5 + 0.5 * math.cos(math.pi * position)


def _actual_edit(source: PCM16Audio, candidate: PCM16Audio) -> SampleSpan | None:
    changed = [index for index, (left, right) in enumerate(zip(source.samples, candidate.samples)) if left != right]
    return None if not changed else SampleSpan(changed[0], changed[-1] + 1)


def _new_clipping_count(source: PCM16Audio, candidate: PCM16Audio) -> int:
    limits = {-32_768, 32_767}
    return sum(1 for left, right in zip(source.samples, candidate.samples) if right in limits and left not in limits)


@dataclass(frozen=True, slots=True)
class SelfDonorGenerationResult:
    strategy: str
    render_audio: PCM16Audio
    full_preview: PCM16Audio
    actual_edit_span: SampleSpan
    left_anchor: AnchorEvidence
    right_anchor: AnchorEvidence
    spans: SelfDonorSpanPlan
    algorithm_id: str
    parameter_profile: dict[str, object]
    diagnostics: dict[str, object]
    delta_oracle_equal: bool
    new_clipping_count: int

    def __post_init__(self) -> None:
        if self.strategy not in _STRATEGIES:
            raise ValidationError("unknown self-donor strategy")
        if not self.left_anchor.audition_only_usable or not self.right_anchor.audition_only_usable:
            raise ValidationError("self-donor result requires two audition-only screened anchors")
        if not self.spans.contamination_span.contains(self.actual_edit_span):
            raise ValidationError("self-donor edit escaped acoustic contamination")
        if not self.spans.blend_span.contains(self.actual_edit_span):
            raise ValidationError("self-donor edit escaped blend_span")
        if self.render_audio.frame_count != self.spans.render_span.length:
            raise ValidationError("render Candidate length differs from render_span")
        if not self.delta_oracle_equal:
            raise ValidationError("Phase 1 Composer differs from canonical delta reinsertion")
        if self.new_clipping_count:
            raise ValidationError("self-donor generation introduced new clipping")

    @property
    def parameter_sha256(self) -> str:
        return _canonical_sha256(self.parameter_profile)

    def receipt(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "algorithm_id": self.algorithm_id,
            "algorithm_version": SELF_DONOR_ALGORITHM_VERSION,
            "parameter_sha256": self.parameter_sha256,
            "spans": self.spans.to_dict(),
            "actual_edit_span": self.actual_edit_span.to_dict(),
            "left_anchor": self.left_anchor.to_dict(),
            "right_anchor": self.right_anchor.to_dict(),
            "donor_pair_compatibility": _donor_pair_compatibility(
                self.left_anchor,
                self.right_anchor,
            ),
            "render_pcm_sha256": pcm_sha256(self.render_audio),
            "full_preview_pcm_sha256": pcm_sha256(self.full_preview),
            "diagnostics": self.diagnostics,
            "delta_oracle_equal": self.delta_oracle_equal,
            "new_clipping_count": self.new_clipping_count,
            "acceptance_status": "AUDITION_ONLY_UNCALIBRATED",
        }


def _finish_generation(
    source: PCM16Audio,
    plan: SelfDonorSpanPlan,
    *,
    strategy: str,
    repaired_full: PCM16Audio,
    left: AnchorEvidence,
    right: AnchorEvidence,
    algorithm_id: str,
    parameter_profile: dict[str, object],
    diagnostics: dict[str, object],
) -> SelfDonorGenerationResult:
    actual = _actual_edit(source, repaired_full)
    if actual is None:
        raise ValidationError("self-donor generation produced no measurable PCM change")
    if not plan.contamination_span.contains(actual):
        raise ValidationError("self-donor generation changed recovered or unrelated audio")
    render = slice_audio(repaired_full, plan.render_span)
    preview = compose_candidates(
        source,
        (AdoptedCandidate("self_donor_verification", render, plan.repair_spans),),
    )
    base_render = slice_audio(source, plan.render_span)
    oracle = apply_delta_reinsertion(
        source,
        base_render,
        render,
        semantic_span=plan.semantic_span,
        render_span=plan.render_span,
        blend_span=plan.blend_span,
        original_audio_span=SampleSpan(0, source.frame_count),
    )
    oracle_equal = oracle.samples == preview.samples
    locality = validate_self_donor_locality(source, preview, plan=plan)
    if not locality.outside_sample_equal:
        raise ValidationError("self-donor Candidate failed direct outside-blend equality")
    return SelfDonorGenerationResult(
        strategy,
        render,
        preview,
        actual,
        left,
        right,
        plan,
        algorithm_id,
        parameter_profile,
        diagnostics,
        oracle_equal,
        _new_clipping_count(source, preview),
    )


def generate_suppression(source: PCM16Audio, plan: SelfDonorSpanPlan) -> SelfDonorGenerationResult:
    """Attenuate donor-relative spectral excess while retaining Current phase."""

    if source.channels != 1 or source.sample_rate != plan.sample_rate:
        raise ValidationError("self-donor suppression requires exact canonical mono PCM")
    if plan.render_span.end_sample > source.frame_count:
        raise ValidationError("self-donor plan exceeds source timeline")
    left, right = _require_anchors(source, plan)
    frame_length = 960
    fft_size = 1024
    hop = 240
    window = _window(frame_length)
    left_reference = _reference_envelope(
        source, plan.stable_left_anchor, frame_length=frame_length, hop=hop, fft_size=fft_size, window=window
    )
    right_reference = _reference_envelope(
        source, plan.stable_right_anchor, frame_length=frame_length, hop=hop, fft_size=fft_size, window=window
    )
    accum = [0.0] * source.frame_count
    norm = [0.0] * source.frame_count
    first_start = max(0, ((plan.contamination_span.start_sample - frame_length) // hop) * hop)
    last_start = min(source.frame_count - frame_length, plan.contamination_span.end_sample)
    frames_used = 0
    for start in range(first_start, last_start + 1, hop):
        center = start + frame_length // 2
        event_weight = _event_weight(center, plan)
        if event_weight <= 0.0:
            continue
        spectrum, rms = _spectrum(source, start, frame_length, fft_size, window)
        if rms <= 0.0:
            continue
        interpolation = min(1.0, max(0.0, (center - plan.contamination_span.start_sample) / plan.contamination_span.length))
        modified = list(spectrum)
        for bin_index in range(fft_size // 2 + 1):
            magnitude = abs(spectrum[bin_index])
            reference = (1.0 - interpolation) * left_reference[bin_index] + interpolation * right_reference[bin_index]
            cap = reference * rms
            target = magnitude - event_weight * max(0.0, magnitude - cap)
            scale = 1.0 if magnitude <= 1e-12 else target / magnitude
            modified[bin_index] *= scale
            mirror = (-bin_index) % fft_size
            if mirror != bin_index:
                modified[mirror] *= scale
        difference = [changed - original for changed, original in zip(modified, spectrum)]
        time_difference = _fft(difference, inverse=True)
        for offset in range(frame_length):
            sample = start + offset
            weight = window[offset]
            accum[sample] += time_difference[offset].real * weight
            norm[sample] += weight * weight
        frames_used += 1
    output = array("h", source.samples)
    for sample in range(plan.contamination_span.start_sample, plan.contamination_span.end_sample):
        if norm[sample] <= 1e-12:
            continue
        value = float(source.samples[sample]) + (accum[sample] / norm[sample]) * _event_weight(sample, plan)
        rounded = int(round(value))
        if rounded < -32_768 or rounded > 32_767:
            raise ValidationError("suppression reconstruction would introduce clipping")
        output[sample] = rounded
    repaired = PCM16Audio(source.sample_rate, 1, output)
    parameters: dict[str, object] = {
        "frame_length_samples": frame_length,
        "fft_size": fft_size,
        "hop_samples": hop,
        "window": "PERIODIC_HANN",
        "reference_aggregation": "PER_BIN_MEDIAN_RMS_NORMALIZED_MAGNITUDE",
        "magnitude_rule": "ATTENUATE_POSITIVE_EXCESS_ONLY_NEVER_BOOST",
        "phase_rule": "REAL_NONNEGATIVE_PER_BIN_SCALE_NO_EXPLICIT_STFT_PHASE_ROTATION",
        "waveform_phase_preservation_claim": "NONE",
        "event_mask": "PHASE2G_ONSET_CORE_RETURN_HALF_COSINE",
        "event_mask_applications": [
            "FRAME_CENTER_SPECTRAL_MAGNITUDE_ATTENUATION",
            "SAMPLE_DOMAIN_RECONSTRUCTED_DELTA_TAPER",
        ],
        "event_mask_application_count": 2,
        "threshold_fitting": "NOT_EXECUTED",
        "calibration_status": "UNCALIBRATED",
    }
    return _finish_generation(
        source,
        plan,
        strategy=SUPPRESSION_STRATEGY,
        repaired_full=repaired,
        left=left,
        right=right,
        algorithm_id="self-donor.donor-relative-stft-excess-suppression",
        parameter_profile=parameters,
        diagnostics={
            "analysis_frames_used": frames_used,
            "donor_use": "CONTEXT_STATISTICS_ONLY",
            "boost_applied": False,
            "stft_bin_phase_rotation_applied": False,
            "waveform_phase_preservation_claim": "NONE",
        },
    )


def _positive_crossing_cycle(audio: PCM16Audio, span: SampleSpan, period: int, *, from_right: bool) -> tuple[int, tuple[float, ...]]:
    candidates = [
        sample + 1
        for sample in range(span.start_sample, span.end_sample - 1)
        if audio.samples[sample] <= 0 < audio.samples[sample + 1]
        and sample + 1 + period <= span.end_sample
    ]
    if not candidates:
        raise ValidationError("anchor has no complete positive-going donor cycle")
    start = candidates[-1] if from_right else candidates[0]
    return start, tuple(float(value) for value in audio.samples[start : start + period])


def _normalized_cycle(cycle: Sequence[float]) -> tuple[tuple[float, ...], float, float]:
    mean = sum(cycle) / len(cycle)
    centered = [value - mean for value in cycle]
    rms = math.sqrt(sum(value * value for value in centered) / len(centered))
    if rms <= 1e-9:
        raise ValidationError("donor cycle has no usable periodic energy")
    return tuple(value / rms for value in centered), mean, rms


def _cycle_sample(cycle: Sequence[float], phase: float) -> float:
    position = (phase % 1.0) * len(cycle)
    left = int(math.floor(position)) % len(cycle)
    fraction = position - math.floor(position)
    right = (left + 1) % len(cycle)
    return cycle[left] * (1.0 - fraction) + cycle[right] * fraction


def _rms(values: Sequence[int]) -> float:
    if not values:
        raise ValidationError("RMS window cannot be empty")
    return math.sqrt(sum(float(value) ** 2 for value in values) / len(values))


def generate_bridge(source: PCM16Audio, plan: SelfDonorSpanPlan) -> SelfDonorGenerationResult:
    """Build an experimental exact-length bridge from two qualified donor cycles."""

    if source.channels != 1 or source.sample_rate != plan.sample_rate:
        raise ValidationError("self-donor bridge requires exact canonical mono PCM")
    if plan.render_span.end_sample > source.frame_count:
        raise ValidationError("self-donor plan exceeds source timeline")
    left, right = _require_anchors(source, plan)
    left_start, left_cycle_raw = _positive_crossing_cycle(
        source, plan.stable_left_anchor, left.period_samples, from_right=True
    )
    right_start, right_cycle_raw = _positive_crossing_cycle(
        source, plan.stable_right_anchor, right.period_samples, from_right=False
    )
    left_cycle, left_mean, left_rms = _normalized_cycle(left_cycle_raw)
    right_cycle, right_mean, right_rms = _normalized_cycle(right_cycle_raw)
    length = plan.contamination_span.length
    periods = [
        math.exp(
            (1.0 - index / max(1, length - 1)) * math.log(left.period_samples)
            + (index / max(1, length - 1)) * math.log(right.period_samples)
        )
        for index in range(length)
    ]
    phases: list[float] = []
    phase = 0.0
    for period in periods:
        phases.append(phase % 1.0)
        phase += 1.0 / period
    event_start = plan.contamination_span.start_sample
    event_end = plan.contamination_span.end_sample
    source_left_value = float(source.samples[event_start])
    source_left_step = float(source.samples[event_start] - source.samples[event_start - 1])
    left_offset = min(
        range(len(left_cycle)),
        key=lambda offset: abs(_cycle_sample(left_cycle, phases[0] + offset / len(left_cycle)) * left_rms + left_mean - source_left_value)
        + abs(
            (_cycle_sample(left_cycle, phases[1] + offset / len(left_cycle)) - _cycle_sample(left_cycle, phases[0] + offset / len(left_cycle))) * left_rms
            - source_left_step
        ),
    )
    source_right_value = float(source.samples[event_end - 1])
    source_right_step = float(source.samples[event_end] - source.samples[event_end - 1])
    right_offset = min(
        range(len(right_cycle)),
        key=lambda offset: abs(_cycle_sample(right_cycle, phases[-1] + offset / len(right_cycle)) * right_rms + right_mean - source_right_value)
        + abs(
            (_cycle_sample(right_cycle, (phases[-1] + 1.0 / periods[-1]) + offset / len(right_cycle)) - _cycle_sample(right_cycle, phases[-1] + offset / len(right_cycle))) * right_rms
            - source_right_step
        ),
    )
    boundary_window = 480
    left_boundary_rms = max(1.0, _rms(source.samples[event_start - boundary_window : event_start]))
    right_boundary_rms = max(1.0, _rms(source.samples[event_end : event_end + boundary_window]))
    output = array("h", source.samples)
    for index, phase_value in enumerate(phases):
        interpolation = index / max(1, length - 1)
        left_value = _cycle_sample(left_cycle, phase_value + left_offset / len(left_cycle))
        right_value = _cycle_sample(right_cycle, phase_value + right_offset / len(right_cycle))
        normalized = (1.0 - interpolation) * left_value + interpolation * right_value
        target_rms = math.exp((1.0 - interpolation) * math.log(left_boundary_rms) + interpolation * math.log(right_boundary_rms))
        target_mean = (1.0 - interpolation) * left_mean + interpolation * right_mean
        donor_value = target_mean + normalized * target_rms
        sample = event_start + index
        weight = _event_weight(sample, plan)
        mixed = float(source.samples[sample]) * (1.0 - weight) + donor_value * weight
        rounded = int(round(mixed))
        if rounded < -32_768 or rounded > 32_767:
            raise ValidationError("bridge synthesis would introduce clipping")
        output[sample] = rounded
    repaired = PCM16Audio(source.sample_rate, 1, output)
    parameters: dict[str, object] = {
        "cycle_landmark": "POSITIVE_GOING_ZERO_CROSSING",
        "left_cycle_tie_break": "NEAREST_TO_REPAIR_FROM_RIGHT",
        "right_cycle_tie_break": "NEAREST_TO_REPAIR_FROM_LEFT",
        "period_path": "LOG_LINEAR_LEFT_TO_RIGHT",
        "phase_offset": "MIN_BOUNDARY_VALUE_PLUS_FIRST_DERIVATIVE_RESIDUAL",
        "donor_crossfade": "LINEAR_TWO_SIDED_CYCLE_TABLE",
        "rms_envelope": "EXPLICIT_LOG_LINEAR_CURRENT_BOUNDARY_RMS",
        "event_mask": "PHASE2G_ONSET_CORE_RETURN_HALF_COSINE",
        "threshold_fitting": "NOT_EXECUTED",
        "calibration_status": "UNCALIBRATED",
    }
    return _finish_generation(
        source,
        plan,
        strategy=BRIDGE_STRATEGY,
        repaired_full=repaired,
        left=left,
        right=right,
        algorithm_id="self-donor.two-sided-cycle-bridge",
        parameter_profile=parameters,
        diagnostics={
            "donor_use": "WAVEFORM_CYCLE_TABLES_ONLY",
            "left_cycle_start_sample": left_start,
            "right_cycle_start_sample": right_start,
            "left_period_samples": left.period_samples,
            "right_period_samples": right.period_samples,
            "left_f0_hz": left.f0_hz,
            "right_f0_hz": right.f0_hz,
            "left_cycle_rms_pcm": left_rms,
            "right_cycle_rms_pcm": right_rms,
            "left_boundary_rms_pcm": left_boundary_rms,
            "right_boundary_rms_pcm": right_boundary_rms,
            "left_phase_offset_samples": left_offset,
            "right_phase_offset_samples": right_offset,
            "explicit_rms_adaptation": True,
            "phoneme_claim": "NONE_PERIODIC_VOWEL_LIKE_ONLY",
        },
    )


def validate_self_donor_locality(
    source: PCM16Audio,
    candidate: PCM16Audio,
    *,
    plan: SelfDonorSpanPlan,
) -> LocalityReport:
    report = validate_outside_blend(
        source,
        candidate,
        spans=plan.repair_spans,
        contract=PcmComparisonContract.identity(source),
        contamination_span=plan.contamination_span,
        stable_left_anchor=plan.stable_left_anchor,
        stable_right_anchor=plan.stable_right_anchor,
    )
    if report.outside_sample_equal and (
        report.outside_samples_compared <= 0
        or report.max_abs_error_outside != 0
        or report.rms_error_outside != 0.0
    ):
        raise ValidationError("locality summary is internally contradictory")
    if report.actual_edit_span is not None and not plan.blend_span.contains(report.actual_edit_span):
        raise ValidationError("reported actual edit escaped blend_span")
    return report


def ensure_private_artifact_root(repository_root: Path, private_root: Path) -> Path:
    repository = repository_root.resolve()
    private = private_root.resolve()
    try:
        private.relative_to(repository)
    except ValueError:
        private.mkdir(parents=True, exist_ok=True)
        return private
    raise ValidationError("private candidate artifacts must be stored outside the repository")


@dataclass(frozen=True, slots=True)
class SelfDonorCandidatePublication:
    candidate_id: str
    execution_id: str
    repair_id: str
    repair_revision_sha256: str
    strategy: str
    base_current_cover_artifact_id: str
    base_current_cover_artifact_sha256: str
    base_current_cover_pcm_sha256: str
    original_source_file_sha256: str
    current_corrupted_file_sha256: str
    pair_record_sha256: str
    localization_evidence_sha256: str
    spans: SelfDonorSpanPlan
    actual_edit_span: SampleSpan
    candidate_render_wav_sha256: str
    candidate_render_pcm_sha256: str
    full_preview_pcm_sha256: str
    algorithm_id: str
    parameter_sha256: str
    left_donor_span: SampleSpan
    right_donor_span: SampleSpan
    generation_receipt_sha256: str
    replay_metadata: dict[str, object]
    replay_metadata_sha256: str
    created_at: str
    pair_localization_provenance_status: str = _PAIR_LOCALIZATION_PROVENANCE_STATUS
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "DENIED"
    network_isolation: str = "PARTIAL_BLOCKED"
    phase_2a10_blocker: str = "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"
    clean_target_audio: str = "NOT_PROVIDED"
    schema_version: str = SELF_DONOR_PUBLICATION_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not _CANDIDATE_ID.fullmatch(self.candidate_id):
            raise ValidationError("self-donor candidate_id must match candidate_[0-9a-f]{32}")
        for value, field in (
            (self.execution_id, "execution_id"),
            (self.repair_id, "repair_id"),
            (self.strategy, "strategy"),
            (self.base_current_cover_artifact_id, "base artifact ID"),
            (self.algorithm_id, "algorithm ID"),
            (self.created_at, "created_at"),
        ):
            if not isinstance(value, str) or not value:
                raise ValidationError(f"{field} is required")
        if self.schema_version != SELF_DONOR_PUBLICATION_SCHEMA or self.strategy not in _STRATEGIES:
            raise ValidationError("self-donor publication schema or strategy is unsupported")
        for value, field in (
            (self.repair_revision_sha256, "repair revision"),
            (self.base_current_cover_artifact_sha256, "base artifact hash"),
            (self.base_current_cover_pcm_sha256, "base PCM hash"),
            (self.original_source_file_sha256, "Original Source file hash"),
            (self.current_corrupted_file_sha256, "Current Corrupted file hash"),
            (self.pair_record_sha256, "pair record hash"),
            (self.localization_evidence_sha256, "localization evidence hash"),
            (self.candidate_render_wav_sha256, "Candidate render WAV hash"),
            (self.candidate_render_pcm_sha256, "Candidate render PCM hash"),
            (self.full_preview_pcm_sha256, "full preview PCM hash"),
            (self.parameter_sha256, "parameter hash"),
            (self.generation_receipt_sha256, "generation receipt hash"),
            (self.replay_metadata_sha256, "replay metadata hash"),
        ):
            _sha(value, field)
        if self.pair_localization_provenance_status != _PAIR_LOCALIZATION_PROVENANCE_STATUS:
            raise ValidationError(
                "pair/localization provenance must remain runner-attested and unresolved by registry"
            )
        if not isinstance(self.replay_metadata, dict):
            raise ValidationError("self-donor replay metadata must be an object")
        _require_safe_replay_value(self.replay_metadata)
        replay_keys = {
            "schema_version",
            "strategy",
            "algorithm_id",
            "algorithm_version",
            "parameter_profile",
            "parameter_sha256",
            "spans",
            "actual_edit_span",
            "left_anchor",
            "right_anchor",
            "donor_pair_compatibility",
            "receipt_diagnostics",
            "replay_scope",
        }
        if set(self.replay_metadata) != replay_keys:
            raise ValidationError("self-donor replay metadata has unknown or missing fields")
        if _canonical_sha256(self.replay_metadata) != self.replay_metadata_sha256:
            raise ValidationError("self-donor replay metadata hash mismatch")
        replay_parameter_profile = self.replay_metadata.get("parameter_profile")
        replay_left_anchor = self.replay_metadata.get("left_anchor")
        replay_right_anchor = self.replay_metadata.get("right_anchor")
        replay_pair = self.replay_metadata.get("donor_pair_compatibility")
        replay_diagnostics = self.replay_metadata.get("receipt_diagnostics")
        if not all(
            isinstance(value, dict)
            for value in (
                replay_parameter_profile,
                replay_left_anchor,
                replay_right_anchor,
                replay_pair,
                replay_diagnostics,
            )
        ):
            raise ValidationError("self-donor replay metadata subrecords must be objects")
        if self.strategy == SUPPRESSION_STRATEGY and (
            replay_diagnostics.get("donor_use") != "CONTEXT_STATISTICS_ONLY"
            or replay_diagnostics.get("boost_applied") is not False
            or replay_diagnostics.get("stft_bin_phase_rotation_applied") is not False
            or replay_diagnostics.get("waveform_phase_preservation_claim") != "NONE"
        ):
            raise ValidationError("suppression replay diagnostics do not describe the narrowed phase claim")
        if self.strategy == BRIDGE_STRATEGY:
            bridge_replay_fields = {
                "left_cycle_start_sample",
                "right_cycle_start_sample",
                "left_period_samples",
                "right_period_samples",
                "left_phase_offset_samples",
                "right_phase_offset_samples",
                "left_boundary_rms_pcm",
                "right_boundary_rms_pcm",
            }
            if (
                replay_diagnostics.get("donor_use") != "WAVEFORM_CYCLE_TABLES_ONLY"
                or not bridge_replay_fields.issubset(replay_diagnostics)
            ):
                raise ValidationError("bridge replay diagnostics are incomplete")
        if (
            self.replay_metadata.get("schema_version") != _REPLAY_SCHEMA
            or self.replay_metadata.get("strategy") != self.strategy
            or self.replay_metadata.get("algorithm_id") != self.algorithm_id
            or self.replay_metadata.get("algorithm_version") != SELF_DONOR_ALGORITHM_VERSION
            or self.replay_metadata.get("parameter_sha256") != self.parameter_sha256
            or _canonical_sha256(replay_parameter_profile) != self.parameter_sha256
            or self.replay_metadata.get("spans") != self.spans.to_dict()
            or self.replay_metadata.get("actual_edit_span") != self.actual_edit_span.to_dict()
            or replay_left_anchor.get("span") != self.left_donor_span.to_dict()
            or replay_right_anchor.get("span") != self.right_donor_span.to_dict()
            or replay_pair.get("status") != _PAIR_COMPATIBILITY_STATUS
            or self.replay_metadata.get("replay_scope")
            != "CURRENT_CORRUPTED_ONLY_PRIVATE_AUDIO_NOT_EMBEDDED"
        ):
            raise ValidationError("self-donor replay metadata differs from publication bindings")
        if self.left_donor_span != self.spans.stable_left_anchor or self.right_donor_span != self.spans.stable_right_anchor:
            raise ValidationError("publication donor spans differ from the qualified plan")
        if not self.spans.contamination_span.contains(self.actual_edit_span):
            raise ValidationError("publication edit escaped acoustic contamination")
        if self.checkpoint_loading_permitted or self.production_approved or self.load_authority != "DENIED":
            raise ValidationError("self-donor publication cannot open a production/model gate")
        if self.network_isolation != "PARTIAL_BLOCKED" or self.phase_2a10_blocker != "PHASE_2A10_BLOCKER_NETWORK_ISOLATION":
            raise ValidationError("Phase 2-A.10 network blocker must remain explicit")
        if self.clean_target_audio != "NOT_PROVIDED":
            raise ValidationError("self-donor publication cannot claim corrected target audio")

    def body(self) -> dict[str, object]:
        if _canonical_sha256(self.replay_metadata) != self.replay_metadata_sha256:
            raise ValidationError("self-donor replay metadata changed after publication construction")
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "repair_id": self.repair_id,
            "repair_revision_sha256": self.repair_revision_sha256,
            "strategy": self.strategy,
            "base_current_cover_artifact_id": self.base_current_cover_artifact_id,
            "base_current_cover_artifact_sha256": self.base_current_cover_artifact_sha256,
            "base_current_cover_pcm_sha256": self.base_current_cover_pcm_sha256,
            "original_source_file_sha256": self.original_source_file_sha256,
            "current_corrupted_file_sha256": self.current_corrupted_file_sha256,
            "pair_record_sha256": self.pair_record_sha256,
            "localization_evidence_sha256": self.localization_evidence_sha256,
            "spans": self.spans.to_dict(),
            "actual_edit_span": self.actual_edit_span.to_dict(),
            "candidate_render_wav_sha256": self.candidate_render_wav_sha256,
            "candidate_render_pcm_sha256": self.candidate_render_pcm_sha256,
            "full_preview_pcm_sha256": self.full_preview_pcm_sha256,
            "algorithm_id": self.algorithm_id,
            "algorithm_version": SELF_DONOR_ALGORITHM_VERSION,
            "parameter_sha256": self.parameter_sha256,
            "left_donor_span": self.left_donor_span.to_dict(),
            "right_donor_span": self.right_donor_span.to_dict(),
            "generation_receipt_sha256": self.generation_receipt_sha256,
            "replay_metadata": _canonical_json_copy(self.replay_metadata),
            "replay_metadata_sha256": self.replay_metadata_sha256,
            "pair_localization_provenance_status": self.pair_localization_provenance_status,
            "clean_target_audio": self.clean_target_audio,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
            "load_authority": self.load_authority,
            "network_isolation": self.network_isolation,
            "phase_2a10_blocker": self.phase_2a10_blocker,
            "created_at": self.created_at,
        }

    @property
    def publication_sha256(self) -> str:
        return _canonical_sha256(self.body())

    def to_dict(self) -> dict[str, object]:
        return {**self.body(), "publication_sha256": self.publication_sha256}


def _build_replay_metadata(result: SelfDonorGenerationResult) -> dict[str, object]:
    metadata = {
        "schema_version": _REPLAY_SCHEMA,
        "strategy": result.strategy,
        "algorithm_id": result.algorithm_id,
        "algorithm_version": SELF_DONOR_ALGORITHM_VERSION,
        "parameter_profile": result.parameter_profile,
        "parameter_sha256": result.parameter_sha256,
        "spans": result.spans.to_dict(),
        "actual_edit_span": result.actual_edit_span.to_dict(),
        "left_anchor": result.left_anchor.to_dict(),
        "right_anchor": result.right_anchor.to_dict(),
        "donor_pair_compatibility": _donor_pair_compatibility(
            result.left_anchor,
            result.right_anchor,
        ),
        "receipt_diagnostics": result.diagnostics,
        "replay_scope": "CURRENT_CORRUPTED_ONLY_PRIVATE_AUDIO_NOT_EMBEDDED",
    }
    _require_safe_replay_value(metadata)
    copied = _canonical_json_copy(metadata)
    if not isinstance(copied, dict):  # defensive: the literal above is always an object
        raise ValidationError("self-donor replay metadata canonicalization failed")
    return copied


def build_publication(
    result: SelfDonorGenerationResult,
    *,
    candidate_id: str,
    execution_id: str,
    repair_id: str,
    repair_revision_sha256: str,
    base_current_cover_artifact_id: str,
    base_current_cover_artifact_sha256: str,
    base_current_cover_pcm_sha256: str,
    original_source_file_sha256: str,
    current_corrupted_file_sha256: str,
    pair_record_sha256: str,
    localization_evidence_sha256: str,
    created_at: str | None = None,
) -> SelfDonorCandidatePublication:
    render_wav = encode_pcm16_wav(result.render_audio)
    receipt = result.receipt()
    replay_metadata = _build_replay_metadata(result)
    return SelfDonorCandidatePublication(
        candidate_id=candidate_id,
        execution_id=execution_id,
        repair_id=repair_id,
        repair_revision_sha256=repair_revision_sha256,
        strategy=result.strategy,
        base_current_cover_artifact_id=base_current_cover_artifact_id,
        base_current_cover_artifact_sha256=base_current_cover_artifact_sha256,
        base_current_cover_pcm_sha256=base_current_cover_pcm_sha256,
        original_source_file_sha256=original_source_file_sha256,
        current_corrupted_file_sha256=current_corrupted_file_sha256,
        pair_record_sha256=pair_record_sha256,
        localization_evidence_sha256=localization_evidence_sha256,
        spans=result.spans,
        actual_edit_span=result.actual_edit_span,
        candidate_render_wav_sha256=sha256(render_wav).hexdigest().upper(),
        candidate_render_pcm_sha256=pcm_sha256(result.render_audio),
        full_preview_pcm_sha256=pcm_sha256(result.full_preview),
        algorithm_id=result.algorithm_id,
        parameter_sha256=result.parameter_sha256,
        left_donor_span=result.spans.stable_left_anchor,
        right_donor_span=result.spans.stable_right_anchor,
        generation_receipt_sha256=_canonical_sha256(receipt),
        replay_metadata=replay_metadata,
        replay_metadata_sha256=_canonical_sha256(replay_metadata),
        created_at=created_at or utc_now(),
    )


__all__ = [
    "AnchorEvidence",
    "BRIDGE_STRATEGY",
    "SELF_DONOR_ALGORITHM_VERSION",
    "SELF_DONOR_PUBLICATION_SCHEMA",
    "SUPPRESSION_STRATEGY",
    "SelfDonorCandidatePublication",
    "SelfDonorGenerationResult",
    "SelfDonorSpanPlan",
    "analyze_anchor",
    "build_publication",
    "ensure_private_artifact_root",
    "generate_bridge",
    "generate_suppression",
    "validate_self_donor_locality",
]
