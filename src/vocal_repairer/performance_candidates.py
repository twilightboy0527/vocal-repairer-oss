"""Sparse, TARGET-only performance repair Candidates for Phase 2-I.3.

The public generation API accepts only the frozen TARGET_CONVERTED PCM.  A
time mapping may have been measured from reference evidence, but neither an
Original nor a Guide waveform can enter synthesis.  All edits are fixed-length
and every sample outside the declared sparse blend union remains bit exact.

This module is deliberately model-free.  It does not load checkpoints, import
neural runtimes, initialize CUDA, access the network, or grant production
authority.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import math
import random
import re
from typing import Sequence

from .audio import PCM16Audio
from .domain import CANONICAL_SAMPLE_RATES, SampleSpan
from .errors import ValidationError
from .multi_reference import TimeMappingKnot
from .quality import pcm_sha256


PERFORMANCE_CANDIDATE_SCHEMA = "vocal-repairer.performance-repair-candidate/1.0"
PERFORMANCE_BLIND_SCHEMA = "vocal-repairer.performance-blind-audition/1.0"
PERFORMANCE_ALGORITHM_ID = "vocal-repairer.target-only.sparse-hann-granular-remap"
PERFORMANCE_ALGORITHM_VERSION = "1.0.0"
PRIMARY_QUESTION = "原曲の歌い方に近づきつつ、TARGETの声を最も自然に保っているのはどれですか？"
RATING_AXES = (
    "pronunciation",
    "singing_pattern",
    "syllable_length",
    "naturalness",
    "target_voice_preservation",
    "artifact_absence",
)
_KINDS = frozenset({"A1", "A2", "A3", "NO_OP"})
_EXPECTED_MEMBER_COUNTS = {"A1": 1, "A2": 2, "A3": 3, "NO_OP": 0}
_CANDIDATE_ID = re.compile(r"^candidate_[0-9a-f]{32}$")
_HEX = frozenset("0123456789ABCDEF")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in _HEX for ch in value):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _require_timestamp(value: str, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} must include a timezone")


def _canonical_sha256(value: object) -> str:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValidationError("record must be canonical JSON data") from exc
    return sha256(payload).hexdigest().upper()


def _span_list(spans: Sequence[SampleSpan]) -> list[dict[str, int]]:
    return [span.to_dict() for span in spans]


def _mapping_sample(knots: Sequence[TimeMappingKnot], output_sample: float) -> float:
    if output_sample <= knots[0].output_sample:
        return output_sample
    if output_sample >= knots[-1].output_sample:
        return output_sample
    for left, right in zip(knots, knots[1:]):
        if output_sample <= right.output_sample:
            fraction = (output_sample - left.output_sample) / (
                right.output_sample - left.output_sample
            )
            return left.source_sample + fraction * (right.source_sample - left.source_sample)
    return output_sample


def _linear_sample(samples: array, position: float) -> float:
    left = math.floor(position)
    fraction = position - left
    if left < 0:
        return float(samples[0])
    if left >= len(samples) - 1:
        return float(samples[-1])
    return samples[left] * (1.0 - fraction) + samples[left + 1] * fraction


def _clamp_pcm(value: int) -> int:
    return max(-32_768, min(32_767, value))


def _rms(values: Sequence[int | float]) -> float:
    if not values:
        return 0.0
    return math.sqrt(sum(float(value) * float(value) for value in values) / len(values))


def _correlation(left: Sequence[int], right: Sequence[int]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_energy = sum((a - left_mean) ** 2 for a in left)
    right_energy = sum((b - right_mean) ** 2 for b in right)
    denominator = math.sqrt(left_energy * right_energy)
    return None if denominator <= 1e-12 else numerator / denominator


@dataclass(frozen=True, slots=True)
class PerformanceEditMember:
    member_id: str
    semantic_range_id: str
    mismatch_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan
    time_mapping: tuple[TimeMappingKnot, ...]
    mapping_source: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.member_id, "member_id"),
            (self.semantic_range_id, "semantic_range_id"),
            (self.mapping_source, "mapping_source"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"{field} must be a non-empty string")
        if not self.render_span.contains(self.blend_span):
            raise ValidationError("render_span must contain blend_span")
        if not self.blend_span.contains(self.mismatch_span):
            raise ValidationError("blend_span must contain mismatch_span")
        knots = tuple(self.time_mapping)
        if len(knots) < 3:
            raise ValidationError("time mapping requires endpoints and an interior timing knot")
        expected_start = TimeMappingKnot(
            self.mismatch_span.start_sample, self.mismatch_span.start_sample
        )
        expected_end = TimeMappingKnot(
            self.mismatch_span.end_sample, self.mismatch_span.end_sample
        )
        if knots[0] != expected_start or knots[-1] != expected_end:
            raise ValidationError("time mapping endpoints must be identity at mismatch boundaries")
        has_effect = False
        for left, right in zip(knots, knots[1:]):
            if right.output_sample <= left.output_sample or right.source_sample <= left.source_sample:
                raise ValidationError("time mapping axes must be strictly increasing")
        for knot in knots:
            if not self.render_span.start_sample <= knot.source_sample <= self.render_span.end_sample:
                raise ValidationError("time mapping source escaped render_span")
            if not self.mismatch_span.start_sample <= knot.output_sample <= self.mismatch_span.end_sample:
                raise ValidationError("time mapping output escaped mismatch_span")
            has_effect = has_effect or knot.output_sample != knot.source_sample
        if not has_effect:
            raise ValidationError("identity mapping belongs to the explicit NO_OP Candidate")
        object.__setattr__(self, "time_mapping", knots)

    def to_dict(self) -> dict[str, object]:
        return {
            "member_id": self.member_id,
            "semantic_range_id": self.semantic_range_id,
            "mismatch_span": self.mismatch_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "blend_span": self.blend_span.to_dict(),
            "time_mapping": [knot.to_dict() for knot in self.time_mapping],
            "mapping_source": self.mapping_source,
        }


@dataclass(frozen=True, slots=True)
class PerformanceRepairPlan:
    candidate_kind: str
    members: tuple[PerformanceEditMember, ...]
    preserved_gaps: tuple[SampleSpan, ...]
    sample_rate: int

    def __post_init__(self) -> None:
        if self.candidate_kind not in _KINDS:
            raise ValidationError("candidate kind must be A1, A2, A3, or NO_OP")
        if self.sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("performance repair requires a canonical sample rate")
        members = tuple(self.members)
        gaps = tuple(self.preserved_gaps)
        if len(members) != _EXPECTED_MEMBER_COUNTS[self.candidate_kind]:
            raise ValidationError(
                f"{self.candidate_kind} candidate set requires "
                f"{_EXPECTED_MEMBER_COUNTS[self.candidate_kind]} sparse member(s)"
            )
        if len({member.member_id for member in members}) != len(members):
            raise ValidationError("sparse repair member IDs must be unique")
        ordered = tuple(sorted(members, key=lambda item: item.blend_span.start_sample))
        if ordered != members:
            raise ValidationError("sparse repair members must be in timeline order")
        for left, right in zip(members, members[1:]):
            if left.blend_span.overlaps(right.blend_span):
                raise ValidationError("sparse repair blend spans must not overlap")
        for left, right in zip(gaps, gaps[1:]):
            if left.start_sample > right.start_sample or left.overlaps(right):
                raise ValidationError("preserved gaps must be ordered and non-overlapping")
        for gap in gaps:
            if any(member.blend_span.overlaps(gap) for member in members):
                raise ValidationError("sparse repair blend span must preserve the declared gap")
        if self.candidate_kind in {"A2", "A3"} and not gaps:
            raise ValidationError("A2/A3 must explicitly preserve the phrase-2 internal gap")
        if self.candidate_kind in {"A1", "NO_OP"} and gaps:
            raise ValidationError("A1/NO_OP must not claim an unrelated preserved gap")
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "preserved_gaps", gaps)

    @property
    def blend_spans(self) -> tuple[SampleSpan, ...]:
        return tuple(member.blend_span for member in self.members)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_kind": self.candidate_kind,
            "sample_rate": self.sample_rate,
            "members": [member.to_dict() for member in self.members],
            "preserved_gaps": _span_list(self.preserved_gaps),
            "blend_spans": _span_list(self.blend_spans),
        }


@dataclass(frozen=True, slots=True)
class SparseLocalityReport:
    outside_blend_sample_equal: bool
    preserved_gaps_sample_equal: bool
    outside_samples_compared: int
    preserved_gap_samples_compared: int
    max_abs_error_outside: int
    max_abs_error_in_preserved_gaps: int
    source_pcm_sha256: str
    candidate_pcm_sha256: str
    actual_edit_spans: tuple[SampleSpan, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "outside_blend_sample_equal": self.outside_blend_sample_equal,
            "preserved_gaps_sample_equal": self.preserved_gaps_sample_equal,
            "outside_samples_compared": self.outside_samples_compared,
            "preserved_gap_samples_compared": self.preserved_gap_samples_compared,
            "max_abs_error_outside": self.max_abs_error_outside,
            "max_abs_error_in_preserved_gaps": self.max_abs_error_in_preserved_gaps,
            "source_pcm_sha256": self.source_pcm_sha256,
            "candidate_pcm_sha256": self.candidate_pcm_sha256,
            "actual_edit_spans": _span_list(self.actual_edit_spans),
            "validation_method": "DIRECT_PCM_SAMPLE_EQUALITY_SPARSE_UNION",
        }


def validate_sparse_locality(
    source: PCM16Audio,
    candidate: PCM16Audio,
    plan: PerformanceRepairPlan,
    *,
    actual_edit_spans: Sequence[SampleSpan],
) -> SparseLocalityReport:
    if (
        source.sample_rate != candidate.sample_rate
        or source.channels != candidate.channels
        or source.frame_count != candidate.frame_count
        or source.sample_rate != plan.sample_rate
    ):
        raise ValidationError("sparse locality requires identical PCM dimensions")
    actual = tuple(actual_edit_spans)
    if len(actual) != len(plan.members):
        raise ValidationError("actual edit spans must preserve sparse member cardinality")
    for edit, member in zip(actual, plan.members):
        if not member.blend_span.contains(edit):
            raise ValidationError("actual edit escaped its sparse blend span")
    outside_count = 0
    gap_count = 0
    outside_error = 0
    gap_error = 0
    for frame in range(source.frame_count):
        inside_blend = any(span.start_sample <= frame < span.end_sample for span in plan.blend_spans)
        inside_gap = any(span.start_sample <= frame < span.end_sample for span in plan.preserved_gaps)
        for channel in range(source.channels):
            index = frame * source.channels + channel
            error = abs(int(candidate.samples[index]) - int(source.samples[index]))
            if not inside_blend:
                outside_count += 1
                outside_error = max(outside_error, error)
            if inside_gap:
                gap_count += 1
                gap_error = max(gap_error, error)
    report = SparseLocalityReport(
        outside_error == 0,
        gap_error == 0,
        outside_count,
        gap_count,
        outside_error,
        gap_error,
        pcm_sha256(source),
        pcm_sha256(candidate),
        actual,
    )
    if not report.outside_blend_sample_equal or not report.preserved_gaps_sample_equal:
        raise ValidationError("sparse locality failed: outside blend or preserved gap is not exact")
    return report


@dataclass(frozen=True, slots=True)
class PerformanceCandidateQuality:
    technical_success: str
    acoustic_success: str
    human_success: str
    repair_success: str
    target_voice_preservation: str
    f0_status: str
    artifact_checks: tuple[tuple[str, str], ...]
    locality_status: str = "PASS_SAMPLE_EXACT_OUTSIDE_SPARSE_BLEND_AND_GAPS"
    quality_claim: str = "NONE_AUDITION_ONLY_HUMAN_AND_REPAIR_SUCCESS_UNCONFIRMED"

    def __post_init__(self) -> None:
        if self.technical_success != "PASS":
            raise ValidationError("only technically valid private audition Candidates may be emitted")
        if self.acoustic_success not in {"PASS", "UNCONFIRMED"}:
            raise ValidationError("acoustic success must be PASS or UNCONFIRMED")
        if self.human_success != "UNCONFIRMED" or self.repair_success != "UNCONFIRMED":
            raise ValidationError("human and repair success require a later listening decision")
        if self.target_voice_preservation != "UNCONFIRMED_NO_QUALIFIED_EVALUATOR":
            raise ValidationError("target voice preservation cannot be inferred automatically")
        if self.f0_status != "NOT_EVALUATED":
            raise ValidationError("time-remapped F0 requires a mapping-aware evaluator")
        if self.locality_status != "PASS_SAMPLE_EXACT_OUTSIDE_SPARSE_BLEND_AND_GAPS":
            raise ValidationError("sparse sample-exact locality is mandatory")
        if self.quality_claim != "NONE_AUDITION_ONLY_HUMAN_AND_REPAIR_SUCCESS_UNCONFIRMED":
            raise ValidationError("performance Candidate must not claim acoustic or repair success")

    def to_dict(self) -> dict[str, object]:
        return {
            "technical_success": self.technical_success,
            "acoustic_success": self.acoustic_success,
            "human_success": self.human_success,
            "repair_success": self.repair_success,
            "target_voice_preservation": self.target_voice_preservation,
            "f0_status": self.f0_status,
            "artifact_checks": {key: value for key, value in self.artifact_checks},
            "locality_status": self.locality_status,
            "quality_claim": self.quality_claim,
        }


def _member_artifact_metrics(
    source: PCM16Audio,
    candidate: PCM16Audio,
    member: PerformanceEditMember,
) -> dict[str, object]:
    span = member.mismatch_span
    left = list(source.samples[span.start_sample : span.end_sample])
    right = list(candidate.samples[span.start_sample : span.end_sample])
    source_rms = _rms(left)
    candidate_rms = _rms(right)
    rms_ratio = None if source_rms <= 1e-12 else candidate_rms / source_rms
    rms_delta_db = None if not rms_ratio or rms_ratio <= 0 else 20.0 * math.log10(rms_ratio)
    delta = [b - a for a, b in zip(left, right)]
    delta_ratio = None if source_rms <= 1e-12 else _rms(delta) / source_rms
    source_diff = [b - a for a, b in zip(left, left[1:])]
    candidate_diff = [b - a for a, b in zip(right, right[1:])]
    source_diff_rms = _rms(source_diff)
    hf_ratio = None if source_diff_rms <= 1e-12 else _rms(candidate_diff) / source_diff_rms
    correlation = _correlation(left, right)
    new_clipping = sum(
        1
        for a, b in zip(left, right)
        if b in {-32_768, 32_767} and a not in {-32_768, 32_767}
    )
    boundary_radius = max(1, round(source.sample_rate * 0.005))
    boundary_errors: list[int] = []
    for boundary in (member.blend_span.start_sample, member.blend_span.end_sample):
        start = max(1, boundary - boundary_radius)
        end = min(source.frame_count, boundary + boundary_radius)
        for index in range(start, end):
            source_step = int(source.samples[index]) - int(source.samples[index - 1])
            candidate_step = int(candidate.samples[index]) - int(candidate.samples[index - 1])
            boundary_errors.append(abs(candidate_step - source_step))
    max_boundary_derivative_error = max(boundary_errors, default=0)
    numeric_veto_pass = (
        new_clipping == 0
        and (rms_delta_db is None or abs(rms_delta_db) <= 6.0)
        and (delta_ratio is None or delta_ratio <= 1.5)
        and (hf_ratio is None or 0.25 <= hf_ratio <= 4.0)
        and max_boundary_derivative_error <= 16_384
    )
    return {
        "source_rms": source_rms,
        "candidate_rms": candidate_rms,
        "rms_ratio": rms_ratio,
        "rms_delta_db": rms_delta_db,
        "delta_to_source_rms_ratio": delta_ratio,
        "first_difference_rms_ratio": hf_ratio,
        "same_timeline_correlation_diagnostic": correlation,
        "new_clipping_count": new_clipping,
        "max_boundary_derivative_error": max_boundary_derivative_error,
        "numeric_veto_pass": numeric_veto_pass,
        "spacey_reverb_like_status": "REQUIRES_HUMAN_LISTENING",
        "metallic_robotic_status": "REQUIRES_HUMAN_LISTENING",
        "timbre_and_breath_status": "REQUIRES_HUMAN_LISTENING",
        "threshold_status": "ENGINEERING_VETO_ONLY_UNCALIBRATED",
    }


def _synthesize_member(
    target: PCM16Audio,
    member: PerformanceEditMember,
) -> tuple[PCM16Audio, SampleSpan, dict[str, object]]:
    """Apply one fixed-duration granular remap and taper its delta to zero.

    Hann overlap-add plus a bounded waveform-similarity search avoids direct
    reference-waveform replacement and is less pitch-destructive than
    per-sample resampling.  It is still an uncalibrated model-free operation,
    so timbre/spacey judgments remain human-gated.
    """

    affected = member.mismatch_span
    window_length = max(64, round(target.sample_rate * 0.040))
    if window_length % 2:
        window_length += 1
    hop = max(1, round(target.sample_rate * 0.010))
    half = window_length // 2
    window = tuple(
        0.5 - 0.5 * math.cos(2.0 * math.pi * index / (window_length - 1))
        for index in range(window_length)
    )
    accumulator = [0.0] * affected.length
    weights = [0.0] * affected.length
    selected_offsets: list[int] = []
    overlap_correlations: list[float] = []
    search_radius = max(1, round(target.sample_rate * 0.003))
    search_step = max(1, round(target.sample_rate * 0.000_1))
    first_center = affected.start_sample - half
    first_center -= (first_center - member.render_span.start_sample) % hop
    last_center = affected.end_sample + half
    for output_center in range(first_center, last_center + hop, hop):
        nominal_source_center = _mapping_sample(member.time_mapping, float(output_center))
        output_start = output_center - half
        # WSOLA-like coherence search.  Only mapped/non-identity grains are
        # searched; identity support grains remain an exact TARGET trajectory.
        source_center = nominal_source_center
        if abs(nominal_source_center - output_center) >= 0.5:
            comparison_offsets = [
                offset
                for offset in range(window_length)
                if (
                    affected.start_sample <= output_start + offset < affected.end_sample
                    and weights[output_start + offset - affected.start_sample] > 1e-9
                    and offset % 8 == 0
                )
            ]
            if len(comparison_offsets) >= 16:
                best_score: float | None = None
                best_shift = 0
                nominal_integer = round(nominal_source_center)
                for shift in range(-search_radius, search_radius + 1, search_step):
                    source_start_candidate = nominal_integer + shift - half
                    existing: list[int] = []
                    proposed: list[int] = []
                    valid = True
                    for offset in comparison_offsets:
                        project_sample = output_start + offset
                        source_index = source_start_candidate + offset
                        if (
                            source_index < member.render_span.start_sample
                            or source_index >= member.render_span.end_sample
                        ):
                            valid = False
                            break
                        local = project_sample - affected.start_sample
                        existing.append(round(accumulator[local] / weights[local]))
                        proposed.append(int(target.samples[source_index]))
                    if not valid:
                        continue
                    score = _correlation(existing, proposed)
                    if score is not None and (best_score is None or score > best_score):
                        best_score = score
                        best_shift = shift
                if best_score is None or best_score < 0.10:
                    raise ValidationError("waveform-similarity search found no coherent overlap")
                source_center = float(round(nominal_source_center) + best_shift)
                selected_offsets.append(best_shift)
                overlap_correlations.append(best_score)
            else:
                selected_offsets.append(0)
        source_start = source_center - half
        for offset, weight in enumerate(window):
            project_sample = output_start + offset
            if project_sample < affected.start_sample or project_sample >= affected.end_sample:
                continue
            source_position = source_start + offset
            if (
                source_position < member.render_span.start_sample
                or source_position >= member.render_span.end_sample - 1
            ):
                continue
            local = project_sample - affected.start_sample
            accumulator[local] += _linear_sample(target.samples, source_position) * weight
            weights[local] += weight
    candidate = target.copy()
    identity_collar = min(round(target.sample_rate * 0.010), max(0, affected.length // 8))
    transition_samples = min(
        max(1, round(target.sample_rate * 0.010)),
        max(1, affected.length // 8),
    )
    for project_sample in range(affected.start_sample, affected.end_sample):
        local = project_sample - affected.start_sample
        if weights[local] <= 1e-12:
            raise ValidationError("granular timing repair left an uncovered output sample")
        synthesized = accumulator[local] / weights[local]
        edge_distance = min(local, affected.length - 1 - local)
        if edge_distance < identity_collar:
            alpha = 0.0
        elif edge_distance >= identity_collar + transition_samples:
            alpha = 1.0
        else:
            fraction = (edge_distance - identity_collar) / transition_samples
            alpha = 0.5 - 0.5 * math.cos(math.pi * fraction)
        source_value = int(target.samples[project_sample])
        candidate.samples[project_sample] = _clamp_pcm(
            round(source_value + alpha * (synthesized - source_value))
        )
    changed = [
        index
        for index in range(affected.start_sample, affected.end_sample)
        if candidate.samples[index] != target.samples[index]
    ]
    if not changed:
        raise ValidationError("timing mapping produced no edit; use the explicit NO_OP Candidate")
    actual = SampleSpan(changed[0], changed[-1] + 1)
    if not member.blend_span.contains(actual):
        raise ValidationError("granular timing repair escaped its blend span")
    metrics = _member_artifact_metrics(target, candidate, member)
    if not metrics["numeric_veto_pass"]:
        raise ValidationError("candidate failed an unambiguous numeric artifact veto")
    displacement = [knot.source_sample - knot.output_sample for knot in member.time_mapping]
    receipt = {
        "member_id": member.member_id,
        "algorithm_id": PERFORMANCE_ALGORITHM_ID,
        "algorithm_version": PERFORMANCE_ALGORITHM_VERSION,
        "spans": {
            "mismatch_span": member.mismatch_span.to_dict(),
            "render_span": member.render_span.to_dict(),
            "blend_span": member.blend_span.to_dict(),
            "actual_edit_span": actual.to_dict(),
        },
        "time_mapping": [knot.to_dict() for knot in member.time_mapping],
        "mapping_source": member.mapping_source,
        "timing_effect": {
            "max_abs_source_displacement_samples": max(abs(value) for value in displacement),
            "max_abs_source_displacement_ms": (
                max(abs(value) for value in displacement) * 1000.0 / target.sample_rate
            ),
            "duration_change_samples": 0,
            "fixed_output_timeline": True,
        },
        "synthesis": {
            "window": "HANN",
            "window_samples": window_length,
            "hop_samples": hop,
            "wsola_search_radius_samples": search_radius,
            "wsola_search_step_samples": search_step,
            "wsola_selected_offset_min_samples": min(selected_offsets, default=0),
            "wsola_selected_offset_max_samples": max(selected_offsets, default=0),
            "wsola_overlap_correlation_min": min(overlap_correlations, default=None),
            "identity_collar_samples": identity_collar,
            "raised_cosine_transition_samples": transition_samples,
            "sample_interpolation": "LINEAR_TARGET_PCM_ONLY",
            "hidden_resampling": False,
            "hidden_normalization": False,
            "hidden_duration_change": False,
        },
        "artifact_metrics": metrics,
        "target_pcm_samples_consumed": member.render_span.length,
        "reference_pcm_samples_consumed": 0,
    }
    return candidate, actual, receipt


def _security_record() -> dict[str, object]:
    return {
        "checkpoint_load": False,
        "deserialize": False,
        "rvc_inference": False,
        "seed_vc_inference": False,
        "singer_inference": False,
        "cuda_model_init": False,
        "model_download": False,
        "dependency_install": False,
        "applio_modified": False,
        "firewall_modified": False,
        "appcontainer_modified": False,
        "private_audio_committed": False,
        "checkpoint_loading_permitted": False,
        "production_approved": False,
        "load_authority": "DENIED",
        "network_isolation": "PARTIAL_BLOCKED",
        "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
    }


def _default_quality(*, no_op: bool = False) -> PerformanceCandidateQuality:
    checks = (
        ("clipping_invalid_pcm", "PASS"),
        ("locality", "PASS"),
        ("duration_format_integrity", "PASS"),
        ("numeric_rms_spectral_boundary_veto", "PASS"),
        ("spacey_metallic_timbre_breath", "UNCONFIRMED_HUMAN_LISTENING_REQUIRED"),
        ("no_op_zero_delta_integrity", "PASS" if no_op else "NOT_APPLICABLE"),
    )
    return PerformanceCandidateQuality(
        "PASS",
        "UNCONFIRMED",
        "UNCONFIRMED",
        "UNCONFIRMED",
        "UNCONFIRMED_NO_QUALIFIED_EVALUATOR",
        "NOT_EVALUATED",
        checks,
    )


@dataclass(frozen=True, slots=True)
class PerformanceRepairCandidate:
    candidate_id: str
    candidate_kind: str
    full_preview: PCM16Audio
    plan: PerformanceRepairPlan
    actual_edit_spans: tuple[SampleSpan, ...]
    analysis_record_sha256: str
    target_artifact_sha256: str
    source_pcm_sha256: str
    member_receipts: tuple[dict[str, object], ...]
    locality: SparseLocalityReport
    quality: PerformanceCandidateQuality
    created_at: str
    automatic_adoption_permitted: bool = False
    target_waveform_only: bool = True
    direct_reference_pcm_used: bool = False
    original_pcm_samples_consumed: int = 0
    guide_pcm_samples_consumed: int = 0

    def __post_init__(self) -> None:
        if not _CANDIDATE_ID.fullmatch(self.candidate_id):
            raise ValidationError("candidate_id must use the canonical candidate UUID form")
        if self.candidate_kind != self.plan.candidate_kind:
            raise ValidationError("candidate kind must match its sparse plan")
        for digest, field in (
            (self.analysis_record_sha256, "analysis_record_sha256"),
            (self.target_artifact_sha256, "target_artifact_sha256"),
            (self.source_pcm_sha256, "source_pcm_sha256"),
        ):
            _require_sha256(digest, field)
        _require_timestamp(self.created_at, "created_at")
        if (
            self.full_preview.channels != 1
            or self.full_preview.sample_rate != self.plan.sample_rate
            or self.full_preview.frame_count < 1
        ):
            raise ValidationError("performance Candidate must be full-length canonical mono PCM")
        if len(self.actual_edit_spans) != len(self.plan.members):
            raise ValidationError("actual edit spans must preserve sparse member cardinality")
        if len(self.member_receipts) != len(self.plan.members):
            raise ValidationError("one receipt is required per sparse edit member")
        if (
            self.automatic_adoption_permitted
            or not self.target_waveform_only
            or self.direct_reference_pcm_used
            or self.original_pcm_samples_consumed != 0
            or self.guide_pcm_samples_consumed != 0
        ):
            raise ValidationError("Phase 2-I.3 Candidate must remain target-only and audition-only")

    @property
    def preview_pcm_sha256(self) -> str:
        return pcm_sha256(self.full_preview)

    def _record_without_hash(self) -> dict[str, object]:
        return {
            "schema_version": PERFORMANCE_CANDIDATE_SCHEMA,
            "candidate_id": self.candidate_id,
            "candidate_kind": self.candidate_kind,
            "analysis_record_sha256": self.analysis_record_sha256,
            "target_artifact_sha256": self.target_artifact_sha256,
            "source_pcm_sha256": self.source_pcm_sha256,
            "preview_pcm_sha256": self.preview_pcm_sha256,
            "sample_rate": self.full_preview.sample_rate,
            "channels": self.full_preview.channels,
            "sample_count": self.full_preview.frame_count,
            "plan": self.plan.to_dict(),
            "actual_edit_spans": _span_list(self.actual_edit_spans),
            "member_receipts": list(self.member_receipts),
            "locality": self.locality.to_dict(),
            "target_waveform_only": self.target_waveform_only,
            "direct_reference_pcm_used": self.direct_reference_pcm_used,
            "original_pcm_samples_consumed": self.original_pcm_samples_consumed,
            "guide_pcm_samples_consumed": self.guide_pcm_samples_consumed,
            "quality": self.quality.to_dict(),
            "automatic_adoption_permitted": self.automatic_adoption_permitted,
            "security": _security_record(),
            "created_at": self.created_at,
        }

    @property
    def record_sha256(self) -> str:
        return _canonical_sha256(self._record_without_hash())

    def to_dict(self) -> dict[str, object]:
        record = self._record_without_hash()
        record["record_sha256"] = self.record_sha256
        return record


def generate_target_only_performance_candidate(
    target: PCM16Audio,
    plan: PerformanceRepairPlan,
    *,
    candidate_id: str,
    analysis_record_sha256: str,
    target_artifact_sha256: str,
    created_at: str,
) -> PerformanceRepairCandidate:
    """Generate A1/A2/A3 from TARGET PCM and numeric timing maps only."""

    if plan.candidate_kind == "NO_OP":
        raise ValidationError("use build_no_op_performance_candidate for NO_OP")
    if target.channels != 1 or target.sample_rate != plan.sample_rate:
        raise ValidationError("performance repair requires canonical TARGET_CONVERTED mono PCM")
    source_hash = pcm_sha256(target)
    _require_sha256(target_artifact_sha256, "target_artifact_sha256")
    if target_artifact_sha256 != source_hash:
        raise ValidationError("target artifact hash does not match the supplied TARGET PCM")
    output = target.copy()
    actual_edits: list[SampleSpan] = []
    receipts: list[dict[str, object]] = []
    for member in plan.members:
        if member.render_span.end_sample > target.frame_count:
            raise ValidationError("performance edit member exceeds TARGET timeline")
        member_candidate, actual, receipt = _synthesize_member(target, member)
        for index in range(member.blend_span.start_sample, member.blend_span.end_sample):
            output.samples[index] = member_candidate.samples[index]
        actual_edits.append(actual)
        receipts.append(receipt)
    locality = validate_sparse_locality(
        target,
        output,
        plan,
        actual_edit_spans=actual_edits,
    )
    return PerformanceRepairCandidate(
        candidate_id,
        plan.candidate_kind,
        output,
        plan,
        tuple(actual_edits),
        analysis_record_sha256,
        target_artifact_sha256,
        source_hash,
        tuple(receipts),
        locality,
        _default_quality(),
        created_at,
    )


def build_no_op_performance_candidate(
    target: PCM16Audio,
    *,
    candidate_id: str,
    analysis_record_sha256: str,
    target_artifact_sha256: str,
    created_at: str,
) -> PerformanceRepairCandidate:
    source_hash = pcm_sha256(target)
    if target_artifact_sha256 != source_hash:
        raise ValidationError("target artifact hash does not match the supplied TARGET PCM")
    plan = PerformanceRepairPlan("NO_OP", (), (), target.sample_rate)
    locality = SparseLocalityReport(
        True,
        True,
        target.frame_count * target.channels,
        0,
        0,
        0,
        source_hash,
        source_hash,
        (),
    )
    return PerformanceRepairCandidate(
        candidate_id,
        "NO_OP",
        target.copy(),
        plan,
        (),
        analysis_record_sha256,
        target_artifact_sha256,
        source_hash,
        (),
        locality,
        _default_quality(no_op=True),
        created_at,
    )


@dataclass(frozen=True, slots=True)
class PerformanceBlindAuditionPreparation:
    preparation_id: str
    target_pcm_sha256: str
    candidate_order: tuple[str, ...]
    blind_labels: tuple[tuple[str, str], ...]
    candidate_bindings: tuple[tuple[str, str, str, str], ...]
    no_op_candidate_id: str
    primary_question: str
    rating_axes: tuple[str, ...]
    created_at: str
    randomization_seed_sha256: str
    review_status: str = "PENDING"
    selected_candidate_id: str | None = None
    automatic_adoption_permitted: bool = False
    previous_phase2i_blind_evidence_reused: bool = False
    previous_phase2i_blind_status: str = "SUPERSEDED_INVALID_INPUT_SEMANTICS_NOT_REUSED"

    def __post_init__(self) -> None:
        if not isinstance(self.preparation_id, str) or not self.preparation_id:
            raise ValidationError("preparation_id is required")
        _require_sha256(self.target_pcm_sha256, "target_pcm_sha256")
        _require_sha256(self.randomization_seed_sha256, "randomization_seed_sha256")
        _require_timestamp(self.created_at, "created_at")
        if len(self.candidate_order) != 4 or len(set(self.candidate_order)) != 4:
            raise ValidationError("blind candidate set must contain A1/A2/A3/NO_OP once")
        if set(candidate_id for candidate_id, _ in self.blind_labels) != set(self.candidate_order):
            raise ValidationError("blind labels must cover the complete candidate set")
        if set(binding[0] for binding in self.candidate_bindings) != set(self.candidate_order):
            raise ValidationError("blind Candidate bindings must cover the complete candidate set")
        if {binding[1] for binding in self.candidate_bindings} != {"A1", "A2", "A3", "NO_OP"}:
            raise ValidationError("blind Candidate bindings must prove A1/A2/A3/NO_OP membership")
        for _, _, record_hash, preview_hash in self.candidate_bindings:
            _require_sha256(record_hash, "blind candidate record hash")
            _require_sha256(preview_hash, "blind candidate preview hash")
        labels = tuple(label for _, label in self.blind_labels)
        if len(labels) != len(set(labels)) or any(label not in {"A", "B", "C", "D"} for label in labels):
            raise ValidationError("blind labels must be unique opaque labels A-D")
        if self.no_op_candidate_id not in self.candidate_order:
            raise ValidationError("NO_OP Candidate is missing from blind set")
        if self.primary_question != PRIMARY_QUESTION or self.rating_axes != RATING_AXES:
            raise ValidationError("blind review question and independent axes are fixed")
        if (
            self.review_status != "PENDING"
            or self.selected_candidate_id is not None
            or self.automatic_adoption_permitted
            or self.previous_phase2i_blind_evidence_reused
            or self.previous_phase2i_blind_status != "SUPERSEDED_INVALID_INPUT_SEMANTICS_NOT_REUSED"
        ):
            raise ValidationError("new blind review must remain pending, independent, and non-adopting")

    def to_dict(self) -> dict[str, object]:
        record = {
            "schema_version": PERFORMANCE_BLIND_SCHEMA,
            "preparation_id": self.preparation_id,
            "target_pcm_sha256": self.target_pcm_sha256,
            "candidate_order": list(self.candidate_order),
            "blind_labels": [
                {"candidate_id": candidate_id, "label": label}
                for candidate_id, label in self.blind_labels
            ],
            "candidate_bindings": [
                {
                    "candidate_id": candidate_id,
                    "candidate_kind": candidate_kind,
                    "candidate_record_sha256": candidate_record_sha256,
                    "preview_pcm_sha256": preview_pcm_sha256,
                }
                for (
                    candidate_id,
                    candidate_kind,
                    candidate_record_sha256,
                    preview_pcm_sha256,
                ) in self.candidate_bindings
            ],
            "no_op_candidate_id": self.no_op_candidate_id,
            "primary_question": self.primary_question,
            "rating_axes": list(self.rating_axes),
            "review_status": self.review_status,
            "selected_candidate_id": self.selected_candidate_id,
            "automatic_adoption_permitted": self.automatic_adoption_permitted,
            "previous_phase2i_blind_evidence_reused": self.previous_phase2i_blind_evidence_reused,
            "previous_phase2i_blind_status": self.previous_phase2i_blind_status,
            "randomization_seed_sha256": self.randomization_seed_sha256,
            "security": _security_record(),
            "created_at": self.created_at,
        }
        record["record_sha256"] = _canonical_sha256(record)
        return record

    def public_blind_manifest(self) -> dict[str, object]:
        return {
            "schema_version": "vocal-repairer.phase2i3-public-blind-manifest/1.0",
            "preparation_id": self.preparation_id,
            "items": [
                {"label": label, "audio_key": f"item-{label.lower()}"}
                for _, label in self.blind_labels
            ],
            "primary_question": self.primary_question,
            "rating_axes": list(self.rating_axes),
            "review_status": self.review_status,
            "automatic_adoption_permitted": False,
        }


def build_performance_blind_audition(
    candidates: Sequence[PerformanceRepairCandidate],
    *,
    target_pcm_sha256: str,
    seed: str,
    preparation_id: str,
    created_at: str,
) -> PerformanceBlindAuditionPreparation:
    supplied = tuple(candidates)
    by_kind = {candidate.candidate_kind: candidate for candidate in supplied}
    if len(supplied) != 4 or set(by_kind) != {"A1", "A2", "A3", "NO_OP"}:
        raise ValidationError("blind candidate set requires A1, A2, A3, and NO_OP exactly once")
    if any(candidate.source_pcm_sha256 != target_pcm_sha256 for candidate in supplied):
        raise ValidationError("blind candidate set must share the same TARGET PCM identity")
    if not isinstance(seed, str) or not seed:
        raise ValidationError("blind mapping requires a non-empty deterministic seed")
    ordered = [by_kind[kind] for kind in ("A1", "A2", "A3", "NO_OP")]
    generator = random.Random(seed)
    generator.shuffle(ordered)
    labels = tuple(
        (candidate.candidate_id, label)
        for candidate, label in zip(ordered, ("A", "B", "C", "D"))
    )
    bindings = tuple(
        (
            candidate.candidate_id,
            candidate.candidate_kind,
            candidate.record_sha256,
            candidate.preview_pcm_sha256,
        )
        for candidate in ordered
    )
    return PerformanceBlindAuditionPreparation(
        preparation_id,
        target_pcm_sha256,
        tuple(candidate.candidate_id for candidate in ordered),
        labels,
        bindings,
        by_kind["NO_OP"].candidate_id,
        PRIMARY_QUESTION,
        RATING_AXES,
        created_at,
        sha256(seed.encode("utf-8")).hexdigest().upper(),
    )
