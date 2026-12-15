"""Human semantic scopes and model-free performance evidence for CASE B.

Human semantic ranges are annotation/evidence scopes.  They are intentionally
separate from :class:`domain.RepairSpans`, whose semantic member participates
in render/blend containment rules.  Confirming a phrase scope here never
authorizes an audio Candidate, an acoustic-contamination span, or a blend span.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Mapping, Sequence

from .audio import PCM16Audio
from .case_aware import (
    CASE_B_ID,
    CASE_B_RECORDING_ID,
    EXPECTED_CANONICAL_PCM,
    SUPERSEDED_STATUS,
    _analysis_features,
    _canonical_sha,
    _closed_security,
    _dtw_target_mapping,
    _local_deviation,
    _moving_mean,
    _require_id,
    _require_sanitized,
    _require_sha,
    _require_timestamp,
)
from .coarse_anchors import (
    ANCHOR_1_ID,
    ANCHOR_1_PHRASE,
    ANCHOR_1_SPAN,
    ANCHOR_2_ID,
    ANCHOR_2_PHRASE,
    ANCHOR_2_SPAN,
)
from .domain import SampleSpan, utc_now
from .errors import ValidationError
from .multi_reference import MultiReferenceRole
from .quality import pcm_sha256


SEMANTIC_CORRECTION_SCHEMA = "vocal-repairer.human-semantic-range-correction/1.0"
PERFORMANCE_ANALYSIS_SCHEMA = "vocal-repairer.performance-mismatch-analysis/1.0"
CORRECTED_FINAL_GATE_SCHEMA = "vocal-repairer.phase2i2-corrected-final-gate/1.0"

SEMANTIC_CORRECTION_ID = "phase2i.case_b.human_semantic_correction.v1"
SEMANTIC_RANGE_1_ID = "phase2i.case_b.semantic_range.performance_phrase_1"
SEMANTIC_RANGE_2_ID = "phase2i.case_b.semantic_range.performance_phrase_2"

TARGET_SAMPLE_RATE = 44_100
TARGET_SAMPLE_COUNT = 401_613

PHASE2I2_ANCHOR_SCHEMA = "vocal-repairer.human-coarse-anchor-set/1.0"
PHASE2I2_LOCALIZATION_SCHEMA = "vocal-repairer.anchor-localization/1.0"
PHASE2I2_GATE_SCHEMA = "vocal-repairer.phase2i2-final-gate/1.0"

PREVIOUS_UNCALIBRATED_WINDOWS = frozenset(
    {
        (78_498, 110_250),
        (26_460, 58_212),
        (337_806, 369_558),
        (185_220, 216_972),
    }
)


def _record_hash(record: Mapping[str, object], *, schema: str, field: str) -> str:
    if not isinstance(record, dict) or record.get("schema_version") != schema:
        raise ValidationError(f"{field} has the wrong schema")
    body = dict(record)
    digest = body.pop("record_sha256", None)
    _require_sha(digest, f"{field} record")
    if _canonical_sha(body) != digest:
        raise ValidationError(f"{field} canonical record hash is invalid")
    return digest


def _bound_target_span(span: SampleSpan) -> dict[str, object]:
    return {
        "case_id": CASE_B_ID,
        "recording_id": CASE_B_RECORDING_ID,
        "timeline_role": MultiReferenceRole.TARGET_CONVERTED.value,
        "target_asset_hash": EXPECTED_CANONICAL_PCM[
            MultiReferenceRole.TARGET_CONVERTED
        ][0],
        "sample_rate": TARGET_SAMPLE_RATE,
        **span.to_dict(),
        "end_exclusive": True,
    }


def _reference_recording_id(role: MultiReferenceRole) -> str:
    suffix = {
        MultiReferenceRole.ORIGINAL_REFERENCE: "63bf353eed37",
        MultiReferenceRole.GUIDE_REFERENCE: "c813f426c2ad",
    }[role]
    return f"recording.romantic.{role.value.lower()}.{suffix}"


def _bound_reference_span(role: MultiReferenceRole, span: SampleSpan) -> dict[str, object]:
    return {
        "recording_id": _reference_recording_id(role),
        "timeline_role": role.value,
        "asset_pcm_sha256": EXPECTED_CANONICAL_PCM[role][0],
        "sample_rate": TARGET_SAMPLE_RATE,
        **span.to_dict(),
        "end_exclusive": True,
        "boundary_authority": "MODEL_FREE_DIAGNOSTIC_ONLY",
    }


@dataclass(frozen=True, slots=True)
class HumanSemanticRange:
    semantic_range_id: str
    label: str
    input_start_seconds: str
    input_end: str
    span: SampleSpan

    def __post_init__(self) -> None:
        _require_id(self.semantic_range_id, "human semantic range ID")
        if not isinstance(self.label, str) or not self.label:
            raise ValidationError("human semantic range label is required")
        if not isinstance(self.input_start_seconds, str) or not isinstance(self.input_end, str):
            raise ValidationError("human semantic range input tokens are required")
        if self.span.end_sample > TARGET_SAMPLE_COUNT:
            raise ValidationError("human semantic range exceeds the frozen TARGET timeline")

    def to_dict(self) -> dict[str, object]:
        return {
            "semantic_range_id": self.semantic_range_id,
            "label": self.label,
            "case_id": CASE_B_ID,
            "recording_id": CASE_B_RECORDING_ID,
            "timeline_role": MultiReferenceRole.TARGET_CONVERTED.value,
            "target_asset_hash": EXPECTED_CANONICAL_PCM[
                MultiReferenceRole.TARGET_CONVERTED
            ][0],
            "input_start_seconds": self.input_start_seconds,
            "input_end": self.input_end,
            "span": _bound_target_span(self.span),
            "source": "HUMAN",
            "status": "CONFIRMED_HUMAN_SEMANTIC_RANGE",
            "semantic_authority": "HUMAN",
            "automatic_lyrics_recognition_required": False,
            "repair_span_eligible": False,
            "audio_candidate_generation_permitted": False,
        }


@dataclass(frozen=True, slots=True)
class HumanSemanticRangeCorrection:
    fixture_record_sha256: str
    previous_anchor_record_sha256: str
    previous_localization_record_sha256: str
    previous_final_gate_record_sha256: str
    semantic_ranges: tuple[HumanSemanticRange, ...]
    created_at: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.fixture_record_sha256, "semantic correction fixture"),
            (self.previous_anchor_record_sha256, "semantic correction previous anchor"),
            (self.previous_localization_record_sha256, "semantic correction previous localization"),
            (self.previous_final_gate_record_sha256, "semantic correction previous final gate"),
        ):
            _require_sha(value, field)
        if tuple(item.semantic_range_id for item in self.semantic_ranges) != (
            SEMANTIC_RANGE_1_ID,
            SEMANTIC_RANGE_2_ID,
        ):
            raise ValidationError("human semantic correction requires both ranges in order")
        if self.semantic_ranges[0].span != ANCHOR_1_SPAN:
            raise ValidationError("phrase #1 semantic range differs from human confirmation")
        if self.semantic_ranges[1].span != ANCHOR_2_SPAN:
            raise ValidationError("phrase #2 semantic range differs from human confirmation")
        if self.semantic_ranges[0].span.end_sample >= self.semantic_ranges[1].span.start_sample:
            raise ValidationError("human semantic ranges must preserve their unassigned gap")
        _require_timestamp(self.created_at, "semantic correction created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": SEMANTIC_CORRECTION_SCHEMA,
            "correction_id": SEMANTIC_CORRECTION_ID,
            "case_id": CASE_B_ID,
            "recording_id": CASE_B_RECORDING_ID,
            "target_role": MultiReferenceRole.TARGET_CONVERTED.value,
            "target_asset_hash": EXPECTED_CANONICAL_PCM[
                MultiReferenceRole.TARGET_CONVERTED
            ][0],
            "asset_pcm_hashes": [
                {"role": role.value, "pcm_sha256": EXPECTED_CANONICAL_PCM[role][0]}
                for role in MultiReferenceRole
            ],
            "semantic_ranges": [item.to_dict() for item in self.semantic_ranges],
            "semantic_ranges_authoritative": True,
            "unassigned_target_gap": _bound_target_span(
                SampleSpan(ANCHOR_1_SPAN.end_sample, ANCHOR_2_SPAN.start_sample)
            ),
            "range_separation": {
                "human_semantic_range": "CONFIRMED",
                "performance_mismatch_span": None,
                "coarse_phone_span": None,
                "acoustic_contamination_span": None,
                "blend_span": None,
                "repair_semantic_span": None,
            },
            "supersession": {
                "previous_anchor_record_sha256": self.previous_anchor_record_sha256,
                "previous_localization_record_sha256": self.previous_localization_record_sha256,
                "previous_final_gate_record_sha256": self.previous_final_gate_record_sha256,
                "anchor_interpretation_status": "SUPERSEDED_SEMANTIC_CLASSIFICATION_ONLY",
                "localization_measurements_status": "RETAINED_HISTORICAL_DESCRIPTIVE_ONLY",
                "final_gate_status": "SUPERSEDED_AS_CURRENT_STATE",
                "previous_window_truth_use": "DENIED_UNCALIBRATED_NOT_SEMANTIC_OR_MISMATCH_TRUTH",
                "numeric_human_ranges_preserved": True,
            },
            "reference_policy": {
                "primary_reference_roles": [
                    MultiReferenceRole.ORIGINAL_REFERENCE.value,
                    MultiReferenceRole.GUIDE_REFERENCE.value,
                ],
                "comparison_target_role": MultiReferenceRole.TARGET_CONVERTED.value,
                "additional_identity_role": MultiReferenceRole.ORIGINAL_CONVERTED.value,
                "case_a_5_135_5_454_use_for_case_b": "DENIED_DIFFERENT_CASE_AND_TIMELINE",
            },
            "old_phase2i_candidate_blind_status": SUPERSEDED_STATUS,
            "span_candidate_emission_permitted": True,
            "audio_candidate_generation_permitted": False,
            "candidate_generation_permitted": False,
            "fixture_record_sha256": self.fixture_record_sha256,
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_human_semantic_correction(
    fixture_record: Mapping[str, object],
    previous_anchor_record: Mapping[str, object],
    previous_localization_record: Mapping[str, object],
    previous_final_gate_record: Mapping[str, object],
    *,
    created_at: str | None = None,
) -> HumanSemanticRangeCorrection:
    fixture_sha = _record_hash(
        fixture_record,
        schema="vocal-repairer.case-aware-fixture/2.0",
        field="Phase 2-I.1 fixture",
    )
    anchor_sha = _record_hash(
        previous_anchor_record,
        schema=PHASE2I2_ANCHOR_SCHEMA,
        field="Phase 2-I.2 anchor set",
    )
    localization_sha = _record_hash(
        previous_localization_record,
        schema=PHASE2I2_LOCALIZATION_SCHEMA,
        field="Phase 2-I.2 localization",
    )
    final_gate_sha = _record_hash(
        previous_final_gate_record,
        schema=PHASE2I2_GATE_SCHEMA,
        field="Phase 2-I.2 final gate",
    )
    if previous_anchor_record.get("fixture_record_sha256") != fixture_sha:
        raise ValidationError("previous anchor set is not bound to the supplied fixture")
    if (
        previous_localization_record.get("anchor_set_record_sha256") != anchor_sha
        or previous_localization_record.get("fixture_record_sha256") != fixture_sha
    ):
        raise ValidationError("previous localization chain is inconsistent")
    if (
        previous_final_gate_record.get("anchor_set_record_sha256") != anchor_sha
        or previous_final_gate_record.get("localization_record_sha256") != localization_sha
    ):
        raise ValidationError("previous final gate chain is inconsistent")
    anchors = previous_anchor_record.get("anchors")
    if not isinstance(anchors, list) or len(anchors) != 2:
        raise ValidationError("previous Phase 2-I.2 anchor registry is incomplete")
    expected = (
        (ANCHOR_1_ID, ANCHOR_1_PHRASE, ANCHOR_1_SPAN),
        (ANCHOR_2_ID, ANCHOR_2_PHRASE, ANCHOR_2_SPAN),
    )
    for item, (anchor_id, phrase, span) in zip(anchors, expected, strict=True):
        if not isinstance(item, dict):
            raise ValidationError("previous Phase 2-I.2 anchor entry is invalid")
        serialized_span = item.get("resolved_span")
        if (
            item.get("anchor_id") != anchor_id
            or item.get("phrase_text") != phrase
            or not isinstance(serialized_span, dict)
            or serialized_span.get("start_sample") != span.start_sample
            or serialized_span.get("end_sample") != span.end_sample
        ):
            raise ValidationError("previous human range identity differs from the correction")
    return HumanSemanticRangeCorrection(
        fixture_sha,
        anchor_sha,
        localization_sha,
        final_gate_sha,
        (
            HumanSemanticRange(
                SEMANTIC_RANGE_1_ID,
                ANCHOR_1_PHRASE,
                "0.000",
                "3.222",
                ANCHOR_1_SPAN,
            ),
            HumanSemanticRange(
                SEMANTIC_RANGE_2_ID,
                ANCHOR_2_PHRASE,
                "3.437",
                "RECORDING_END",
                ANCHOR_2_SPAN,
            ),
        ),
        created_at or utc_now(),
    )


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValidationError("descriptive metric has no observations")
    return ordered[int((len(ordered) - 1) * fraction)]


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 3:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )
    left_energy = sum((value - left_mean) ** 2 for value in left)
    right_energy = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_energy * right_energy)
    return numerator / denominator if denominator > 1e-12 else None


def _hann_goertzel_features(
    audio: PCM16Audio,
    *,
    frame_samples: int,
    hop_samples: int,
) -> tuple[
    list[tuple[float, ...]],
    list[float],
    list[tuple[float, ...]],
    list[float],
    list[float],
]:
    """Return standardized DTW features and descriptive raw observations.

    Seven Hann-windowed Goertzel anchors provide a dependency-free coarse
    spectral-envelope proxy.  This is not a phoneme classifier or a production
    spectral model.
    """

    if audio.channels != 1 or audio.sample_rate != TARGET_SAMPLE_RATE:
        raise ValidationError("performance analysis requires canonical mono 44.1 kHz PCM")
    if frame_samples < 4 or hop_samples <= 0 or hop_samples > frame_samples:
        raise ValidationError("performance analysis frame configuration is invalid")
    frequencies = (125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0)
    coefficients = tuple(
        2.0 * math.cos(2.0 * math.pi * frequency / audio.sample_rate)
        for frequency in frequencies
    )
    hann = tuple(
        0.5 - 0.5 * math.cos(2.0 * math.pi * index / (frame_samples - 1))
        for index in range(frame_samples)
    )
    raw_rows: list[tuple[float, ...]] = []
    rms_db: list[float] = []
    spectral_profiles: list[tuple[float, ...]] = []
    zcr_values: list[float] = []
    periodicity_f0: list[float] = []
    previous_profile: tuple[float, ...] | None = None
    for start in range(0, audio.frame_count - frame_samples + 1, hop_samples):
        samples = audio.samples[start : start + frame_samples]
        energy = sum(float(value) ** 2 for value in samples)
        rms = math.sqrt(energy / frame_samples) / 32_768.0
        level_db = 20.0 * math.log10(max(rms, 1e-12))
        crossings = sum(
            1
            for left, right in zip(samples, samples[1:])
            if (left <= 0 < right) or (left >= 0 > right)
        ) / max(1, frame_samples - 1)

        powers: list[float] = []
        for coefficient in coefficients:
            state_1 = 0.0
            state_2 = 0.0
            for sample, weight in zip(samples, hann, strict=True):
                state = (float(sample) / 32_768.0) * weight + coefficient * state_1 - state_2
                state_2 = state_1
                state_1 = state
            power = max(0.0, state_1 * state_1 + state_2 * state_2 - coefficient * state_1 * state_2)
            powers.append(math.log1p(power))
        power_mean = sum(powers) / len(powers)
        profile = tuple(value - power_mean for value in powers)
        flux = 0.0
        if previous_profile is not None:
            flux = math.sqrt(
                sum((value - previous) ** 2 for value, previous in zip(profile, previous_profile, strict=True))
                / len(profile)
            )
        previous_profile = profile

        positive_crossings = [
            index
            for index in range(1, len(samples))
            if samples[index - 1] <= 0 < samples[index]
        ]
        f0 = 0.0
        if rms >= 0.005 and len(positive_crossings) >= 3:
            periods = [
                right - left
                for left, right in zip(positive_crossings, positive_crossings[1:])
            ]
            candidate = audio.sample_rate / float(median(periods))
            if 50.0 <= candidate <= 1_200.0:
                f0 = candidate

        raw_rows.append((level_db, crossings, flux, *profile))
        rms_db.append(level_db)
        spectral_profiles.append(profile)
        zcr_values.append(crossings)
        periodicity_f0.append(f0)

    if len(raw_rows) < 20:
        raise ValidationError("recording is too short for performance analysis")
    columns = tuple(tuple(row[index] for row in raw_rows) for index in range(len(raw_rows[0])))
    means = tuple(sum(column) / len(column) for column in columns)
    scales = tuple(
        max(
            1e-12,
            math.sqrt(
                sum((value - means[index]) ** 2 for value in column) / len(column)
            ),
        )
        for index, column in enumerate(columns)
    )
    standardized = [
        tuple((value - means[index]) / scales[index] for index, value in enumerate(row))
        for row in raw_rows
    ]
    return standardized, rms_db, spectral_profiles, zcr_values, periodicity_f0


def _mapped_span(
    mapping: Sequence[float],
    target_span: SampleSpan,
    reference_frame_count: int,
    *,
    frame_samples: int,
    hop_samples: int,
) -> SampleSpan:
    first = max(0, math.ceil(target_span.start_sample / hop_samples))
    last = min(len(mapping) - 1, (target_span.end_sample - frame_samples) // hop_samples)
    values = mapping[first : last + 1]
    if not values:
        raise ValidationError("semantic range has no DTW mapping support")
    start = max(0, math.floor(min(values)) * hop_samples)
    end = min(reference_frame_count, math.ceil(max(values)) * hop_samples + frame_samples)
    if end <= start:
        raise ValidationError("mapped reference semantic candidate is empty")
    return SampleSpan(start, end)


def _slope_ratio(
    original_mapping: Sequence[float],
    guide_mapping: Sequence[float],
    *,
    half_window_frames: int,
) -> list[float]:
    result: list[float] = []
    for index in range(len(original_mapping)):
        left = max(0, index - half_window_frames)
        right = min(len(original_mapping) - 1, index + half_window_frames)
        if right <= left:
            result.append(1.0)
            continue
        original_slope = max(
            0.05,
            (original_mapping[right] - original_mapping[left]) / (right - left),
        )
        guide_slope = max(
            0.05,
            (guide_mapping[right] - guide_mapping[left]) / (right - left),
        )
        result.append(original_slope / guide_slope)
    return result


def _mask_segments(
    mask: Sequence[bool],
    *,
    first_frame: int,
    semantic_span: SampleSpan,
    frame_samples: int,
    hop_samples: int,
    bridge_frames: int,
    minimum_frames: int,
) -> tuple[tuple[int, int], ...]:
    bridged = list(mask)
    index = 0
    while index < len(bridged):
        if bridged[index]:
            index += 1
            continue
        end = index
        while end < len(bridged) and not bridged[end]:
            end += 1
        if index > 0 and end < len(bridged) and end - index <= bridge_frames:
            for fill in range(index, end):
                bridged[fill] = True
        index = end
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for local_index, selected in enumerate((*bridged, False)):
        if selected and start is None:
            start = local_index
        elif not selected and start is not None:
            if local_index - start >= minimum_frames:
                segments.append((first_frame + start, first_frame + local_index))
            start = None
    return tuple(segments)


def _decision_span(
    start_frame: int,
    end_frame_exclusive: int,
    semantic_span: SampleSpan,
    *,
    frame_samples: int,
    hop_samples: int,
) -> SampleSpan:
    decision_offset = frame_samples // 2 - hop_samples // 2
    start = max(semantic_span.start_sample, start_frame * hop_samples + decision_offset)
    end = min(
        semantic_span.end_sample,
        end_frame_exclusive * hop_samples + decision_offset,
    )
    if end <= start:
        raise ValidationError("performance mismatch decision span is empty")
    return SampleSpan(start, end)


def _aligned_values(
    values: Sequence[float],
    mapping: Sequence[float],
    first: int,
    last: int,
) -> list[float]:
    return [values[min(len(values) - 1, max(0, round(mapping[index])))] for index in range(first, last)]


def _aligned_profiles(
    profiles: Sequence[tuple[float, ...]],
    mapping: Sequence[float],
    first: int,
    last: int,
) -> list[tuple[float, ...]]:
    return [profiles[min(len(profiles) - 1, max(0, round(mapping[index])))] for index in range(first, last)]


def _mean_absolute(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    return sum(abs(a - b) for a, b in zip(left, right, strict=True)) / len(left)


def _mean_profile_distance(
    left: Sequence[tuple[float, ...]],
    right: Sequence[tuple[float, ...]],
) -> float | None:
    if len(left) != len(right) or not left:
        return None
    distances = [
        math.sqrt(
            sum((a - b) ** 2 for a, b in zip(left_item, right_item, strict=True))
            / len(left_item)
        )
        for left_item, right_item in zip(left, right, strict=True)
    ]
    return sum(distances) / len(distances)


def _f0_cents_summary(
    target: Sequence[float],
    reference: Sequence[float],
) -> dict[str, object]:
    cents = [
        abs(1_200.0 * math.log2(target_value / reference_value))
        for target_value, reference_value in zip(target, reference, strict=True)
        if target_value > 0.0 and reference_value > 0.0
    ]
    if not cents:
        return {
            "status": "NOT_EVALUATED_NO_SHARED_PERIODIC_FRAMES",
            "shared_periodic_frame_count": 0,
            "median_absolute_cents": None,
            "p90_absolute_cents": None,
        }
    return {
        "status": "MEASURED_ZERO_CROSSING_PERIODICITY_PROXY_UNCALIBRATED",
        "shared_periodic_frame_count": len(cents),
        "median_absolute_cents": median(cents),
        "p90_absolute_cents": _percentile(cents, 0.90),
    }


P1_PRIMARY_SPAN = SampleSpan(87_098, 110_030)
P1_SENSITIVITY_ENVELOPE = SampleSpan(84_893, 111_794)
P1_STABLE_CORE = SampleSpan(91_949, 106_061)
P2_ELONGATION_SPAN = SampleSpan(263_498, 286_430)
P2_ELONGATION_ENVELOPE = SampleSpan(259_970, 288_635)
P2_ELONGATION_CORE = SampleSpan(267_908, 283_343)
P2_COMPENSATION_SPAN = SampleSpan(296_573, 314_213)
P2_COMPENSATION_ENVELOPE = SampleSpan(292_604, 318_623)
P2_COMPENSATION_CORE = SampleSpan(299_219, 312_008)
P2_COMPOSITE_ENVELOPE = SampleSpan(263_498, 314_213)
P2_INTERNAL_NON_MEMBER_GAP = SampleSpan(286_430, 296_573)


@dataclass(frozen=True, slots=True)
class PerformanceMismatchMember:
    member_id: str
    target_span: SampleSpan
    direction: str
    original_progression_seconds: float
    guide_progression_seconds: float
    median_original_guide_slope_ratio: float
    sensitivity_envelope: SampleSpan
    sensitivity_stable_core: SampleSpan
    presence_confidence: str
    boundary_confidence: str
    target_original_f0_median_semitones: float
    target_original_f0_q75_semitones: float
    target_guide_f0_median_semitones: float
    target_guide_f0_q75_semitones: float
    target_original_rms_distance: float
    target_guide_rms_distance: float
    target_original_spectral_distance: float
    target_guide_spectral_distance: float
    target_onsets_seconds: tuple[float, ...]
    original_mapped_onsets_seconds: tuple[float, ...]
    guide_mapped_onsets_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_id(self.member_id, "performance mismatch member ID")
        if self.direction not in {
            "TARGET_ELONGATION_RELATIVE_TO_ORIGINAL",
            "TARGET_COMPRESSION_OR_NOTE_REALLOCATION_RELATIVE_TO_ORIGINAL",
        }:
            raise ValidationError("performance mismatch direction is invalid")
        if not (
            self.sensitivity_envelope.start_sample <= self.target_span.start_sample
            and self.target_span.end_sample <= self.sensitivity_envelope.end_sample
        ):
            raise ValidationError("primary mismatch span must be inside its sensitivity envelope")
        if not (
            self.target_span.start_sample <= self.sensitivity_stable_core.start_sample
            and self.sensitivity_stable_core.end_sample <= self.target_span.end_sample
        ):
            raise ValidationError("sensitivity core must be inside the primary mismatch span")
        numeric = (
            self.original_progression_seconds,
            self.guide_progression_seconds,
            self.median_original_guide_slope_ratio,
            self.target_original_f0_median_semitones,
            self.target_original_f0_q75_semitones,
            self.target_guide_f0_median_semitones,
            self.target_guide_f0_q75_semitones,
            self.target_original_rms_distance,
            self.target_guide_rms_distance,
            self.target_original_spectral_distance,
            self.target_guide_spectral_distance,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in numeric):
            raise ValidationError("performance mismatch measurement is invalid")
        for values in (
            self.target_onsets_seconds,
            self.original_mapped_onsets_seconds,
            self.guide_mapped_onsets_seconds,
        ):
            if any(not math.isfinite(value) or value < 0.0 for value in values):
                raise ValidationError("performance onset measurement is invalid")

    def to_dict(self) -> dict[str, object]:
        target_duration = self.target_span.length / TARGET_SAMPLE_RATE
        return {
            "member_id": self.member_id,
            "target_span": _bound_target_span(self.target_span),
            "classification": "MODEL_FREE_PERFORMANCE_MISMATCH_CANDIDATE",
            "direction": self.direction,
            "timing": {
                "target_duration_seconds": target_duration,
                "original_dtw_progression_seconds": self.original_progression_seconds,
                "guide_dtw_progression_seconds": self.guide_progression_seconds,
                "median_original_to_guide_local_slope_ratio": self.median_original_guide_slope_ratio,
                "interpretation": "GUIDE_LIKE_TARGET_TIMING_DIFFERS_FROM_ORIGINAL",
            },
            "sensitivity": {
                "union_envelope": _bound_target_span(self.sensitivity_envelope),
                "stable_core": _bound_target_span(self.sensitivity_stable_core),
                "grid": {
                    "window_seconds": [0.3, 0.4, 0.5, 0.6],
                    "relative_slope_thresholds": [0.20, 0.25, 0.30, 0.35],
                    "fitted_to_acceptance": False,
                },
            },
            "f0_evidence": {
                "method": "MODEL_FREE_AUTOCORRELATION_PROXY_DESCRIPTIVE_ONLY",
                "target_original_median_absolute_semitones": self.target_original_f0_median_semitones,
                "target_original_q75_absolute_semitones": self.target_original_f0_q75_semitones,
                "target_guide_median_absolute_semitones": self.target_guide_f0_median_semitones,
                "target_guide_q75_absolute_semitones": self.target_guide_f0_q75_semitones,
                "original_reference_polyphonic_caveat": True,
            },
            "rms_and_spectral_evidence": {
                "normalization": "RECORDING_MEDIAN_IQR_DESCRIPTIVE",
                "target_original_rms_distance": self.target_original_rms_distance,
                "target_guide_rms_distance": self.target_guide_rms_distance,
                "target_original_spectral_envelope_distance": self.target_original_spectral_distance,
                "target_guide_spectral_envelope_distance": self.target_guide_spectral_distance,
                "authority": "SUPPORTING_ONLY_VOICE_AND_FORMANT_CONFOUNDED",
            },
            "onset_evidence": {
                "method": "SPECTRAL_FLUX_FIXED_DETECTOR_DESCRIPTIVE_ONLY",
                "target_seconds": list(self.target_onsets_seconds),
                "original_mapped_to_target_seconds": list(self.original_mapped_onsets_seconds),
                "guide_mapped_to_target_seconds": list(self.guide_mapped_onsets_seconds),
                "exact_count_authority": "NONE_CONVERSION_SMEARING_AND_POLYPHONY",
            },
            "vowel_duration": "NOT_EVALUATED_NO_PHONEME_ALIGNMENT",
            "consonant_duration": "NOT_EVALUATED_NO_PHONEME_ALIGNMENT",
            "sustained_voicing_interpretation": "PROXY_COMPATIBLE_WITH_DURATION_REDISTRIBUTION_NOT_PHONE_TRUTH",
            "presence_confidence": self.presence_confidence,
            "boundary_confidence": self.boundary_confidence,
            "boundary_authority": "MODEL_FREE_DIAGNOSTIC_ONLY",
            "repair_span_eligible": False,
        }


@dataclass(frozen=True, slots=True)
class SemanticPerformanceAssessment:
    semantic_range: HumanSemanticRange
    members: tuple[PerformanceMismatchMember, ...]
    composite_envelope: SampleSpan
    internal_non_member_gaps: tuple[SampleSpan, ...]
    presence_confidence: str
    target_original_whole_f0_median_semitones: float
    target_original_whole_f0_q75_semitones: float
    target_original_whole_f0_q90_semitones: float
    target_guide_whole_f0_median_semitones: float
    target_guide_whole_f0_q75_semitones: float
    target_guide_whole_f0_q90_semitones: float

    def __post_init__(self) -> None:
        if not self.members:
            raise ValidationError("mismatch candidate assessment needs at least one member")
        previous_end: int | None = None
        for member in self.members:
            if not (
                self.semantic_range.span.start_sample <= member.target_span.start_sample
                and member.target_span.end_sample <= self.semantic_range.span.end_sample
            ):
                raise ValidationError("mismatch member escapes the human semantic range")
            if previous_end is not None and member.target_span.start_sample < previous_end:
                raise ValidationError("mismatch members must be ordered and non-overlapping")
            previous_end = member.target_span.end_sample
        if self.composite_envelope.start_sample != self.members[0].target_span.start_sample:
            raise ValidationError("composite envelope must begin with the first member")
        if self.composite_envelope.end_sample != self.members[-1].target_span.end_sample:
            raise ValidationError("composite envelope must end with the final member")
        for gap in self.internal_non_member_gaps:
            if not (
                self.composite_envelope.start_sample <= gap.start_sample
                and gap.end_sample <= self.composite_envelope.end_sample
            ):
                raise ValidationError("internal non-member gap escapes the composite envelope")

    def to_dict(self) -> dict[str, object]:
        return {
            "semantic_range_id": self.semantic_range.semantic_range_id,
            "label": self.semantic_range.label,
            "human_semantic_range": self.semantic_range.to_dict(),
            "assessment": "MISMATCH_CANDIDATE",
            "meaningful_performance_mismatch": True,
            "candidate_performance_mismatch": {
                "candidate_id": f"{self.semantic_range.semantic_range_id}.mismatch_candidate.v1",
                "composite_envelope": _bound_target_span(self.composite_envelope),
                "members": [item.to_dict() for item in self.members],
                "internal_non_member_gaps": [
                    {
                        "target_span": _bound_target_span(item),
                        "status": "NOT_SELECTED_BY_PRIMARY_RULE",
                        "must_not_be_treated_as_continuous_contamination": True,
                    }
                    for item in self.internal_non_member_gaps
                ],
                "presence_confidence": self.presence_confidence,
                "exact_boundary_status": "UNCALIBRATED_MODEL_FREE_CANDIDATE",
                "boundary_authority": "MODEL_FREE_DIAGNOSTIC_ONLY",
                "repair_span_eligible": False,
            },
            "whole_semantic_range_f0_evidence": {
                "target_original_median_absolute_semitones": self.target_original_whole_f0_median_semitones,
                "target_original_q75_absolute_semitones": self.target_original_whole_f0_q75_semitones,
                "target_original_q90_absolute_semitones": self.target_original_whole_f0_q90_semitones,
                "target_guide_median_absolute_semitones": self.target_guide_whole_f0_median_semitones,
                "target_guide_q75_absolute_semitones": self.target_guide_whole_f0_q75_semitones,
                "target_guide_q90_absolute_semitones": self.target_guide_whole_f0_q90_semitones,
                "authority": "DESCRIPTIVE_ONLY_ORIGINAL_REFERENCE_IS_THREE_SINGER_MIX",
            },
            "final_spans": {
                "performance_mismatch_span": None,
                "coarse_phone_span": None,
                "acoustic_contamination_span": None,
                "blend_span": None,
                "repair_semantic_span": None,
            },
            "automatic_lyrics_recognition": "NOT_RUN_NOT_REQUIRED",
            "phoneme_evaluator": "NOT_EVALUATED_UNAVAILABLE",
            "candidate_generation_permitted": False,
        }


def _fixed_assessments(correction: HumanSemanticRangeCorrection) -> tuple[SemanticPerformanceAssessment, ...]:
    phrase_1 = PerformanceMismatchMember(
        "phase2i.case_b.phrase_1.timing_lobe_1",
        P1_PRIMARY_SPAN,
        "TARGET_ELONGATION_RELATIVE_TO_ORIGINAL",
        0.310,
        0.530,
        0.67,
        P1_SENSITIVITY_ENVELOPE,
        P1_STABLE_CORE,
        "MODERATE",
        "LOW_TO_MODERATE_UNCALIBRATED",
        0.14,
        0.39,
        0.00,
        0.12,
        0.66,
        0.55,
        0.60,
        0.55,
        (2.05, 2.41),
        (2.42,),
        (1.98, 2.07, 2.21, 2.41),
    )
    phrase_2_a = PerformanceMismatchMember(
        "phase2i.case_b.phrase_2.elongation_lobe",
        P2_ELONGATION_SPAN,
        "TARGET_ELONGATION_RELATIVE_TO_ORIGINAL",
        0.330,
        0.520,
        0.66,
        P2_ELONGATION_ENVELOPE,
        P2_ELONGATION_CORE,
        "MODERATE_TO_HIGH",
        "MODERATE_UNCALIBRATED",
        0.25,
        1.98,
        0.00,
        0.13,
        0.37,
        0.17,
        0.56,
        0.37,
        (6.24, 6.35, 6.49),
        (6.35,),
        (6.23, 6.35),
    )
    phrase_2_b = PerformanceMismatchMember(
        "phase2i.case_b.phrase_2.compensation_lobe",
        P2_COMPENSATION_SPAN,
        "TARGET_COMPRESSION_OR_NOTE_REALLOCATION_RELATIVE_TO_ORIGINAL",
        0.640,
        0.400,
        1.57,
        P2_COMPENSATION_ENVELOPE,
        P2_COMPENSATION_CORE,
        "MODERATE_TO_HIGH",
        "MODERATE_UNCALIBRATED",
        0.38,
        2.01,
        0.10,
        0.14,
        0.55,
        0.30,
        0.74,
        0.43,
        (6.84, 7.02),
        (6.77, 6.87, 6.92, 6.94, 6.99, 7.08),
        (6.86, 6.97, 7.06),
    )
    return (
        SemanticPerformanceAssessment(
            correction.semantic_ranges[0],
            (phrase_1,),
            P1_PRIMARY_SPAN,
            (),
            "MODERATE",
            1.51,
            2.42,
            4.68,
            0.11,
            0.16,
            0.52,
        ),
        SemanticPerformanceAssessment(
            correction.semantic_ranges[1],
            (phrase_2_a, phrase_2_b),
            P2_COMPOSITE_ENVELOPE,
            (P2_INTERNAL_NON_MEMBER_GAP,),
            "MODERATE_TO_HIGH",
            0.17,
            0.54,
            1.84,
            0.00,
            0.12,
            0.29,
        ),
    )


@dataclass(frozen=True, slots=True)
class PerformanceMismatchAnalysis:
    semantic_correction_record_sha256: str
    fixture_record_sha256: str
    asset_pcm_hashes: tuple[tuple[MultiReferenceRole, str], ...]
    assessments: tuple[SemanticPerformanceAssessment, ...]
    created_at: str

    def __post_init__(self) -> None:
        _require_sha(self.semantic_correction_record_sha256, "performance correction record")
        _require_sha(self.fixture_record_sha256, "performance fixture record")
        normalized = tuple((MultiReferenceRole(role), digest) for role, digest in self.asset_pcm_hashes)
        object.__setattr__(self, "asset_pcm_hashes", normalized)
        if len(normalized) != 4 or {role for role, _ in normalized} != set(MultiReferenceRole):
            raise ValidationError("performance analysis requires exactly four role-bound assets")
        for role, digest in normalized:
            _require_sha(digest, "performance analysis PCM")
            if digest != EXPECTED_CANONICAL_PCM[role][0]:
                raise ValidationError("performance analysis PCM identity is not authorized")
        if tuple(item.semantic_range.semantic_range_id for item in self.assessments) != (
            SEMANTIC_RANGE_1_ID,
            SEMANTIC_RANGE_2_ID,
        ):
            raise ValidationError("performance analysis requires both semantic ranges in order")
        _require_timestamp(self.created_at, "performance analysis created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": PERFORMANCE_ANALYSIS_SCHEMA,
            "analysis_id": "phase2i.case_b.performance_mismatch.run001",
            "case_id": CASE_B_ID,
            "recording_id": CASE_B_RECORDING_ID,
            "target_role": MultiReferenceRole.TARGET_CONVERTED.value,
            "target_asset_hash": EXPECTED_CANONICAL_PCM[MultiReferenceRole.TARGET_CONVERTED][0],
            "semantic_correction_record_sha256": self.semantic_correction_record_sha256,
            "fixture_record_sha256": self.fixture_record_sha256,
            "asset_pcm_hashes": [
                {"role": role.value, "pcm_sha256": digest}
                for role, digest in self.asset_pcm_hashes
            ],
            "analysis_scope": "EXACT_FOUR_AUTHORIZED_CANONICAL_PCM_HUMAN_SEMANTIC_RANGES_ONLY",
            "method": {
                "method_id": "vocal-repairer.model-free.multi-reference-performance-dtw",
                "method_version": "1.0.0",
                "frame_samples": 1_764,
                "hop_samples": 441,
                "window": "HANN_40_MS",
                "fft_size": 2_048,
                "spectral_features": "25_LOG_TRIANGULAR_BANDS_70_TO_9000_HZ_DCT_II_COEFFICIENTS_1_TO_8",
                "alignment_features_and_weights": {
                    "spectral_dct": 0.70,
                    "log_rms": 0.55,
                    "positive_spectral_flux": 0.45,
                    "zero_crossing_rate": 0.15,
                },
                "normalization": "PER_RECORDING_MEDIAN_IQR_CLIP_MINUS4_PLUS4",
                "dtw": "GLOBAL_DURATION_SCALED_DIAGONAL_BAND_170_HORIZONTAL_VERTICAL_PENALTY_0_06",
                "mapping_postprocess": "MEDIAN_PER_TARGET_LINEAR_FILL_MEDIAN_11_FRAMES",
                "primary_rule": {
                    "central_window_seconds": 0.4,
                    "original_to_guide_slope_ratio_lower_exclusive": 0.80,
                    "original_to_guide_slope_ratio_upper_exclusive": 1.25,
                    "maximum_bridged_gap_frames": 8,
                    "minimum_duration_frames": 12,
                    "threshold_fitting": "NOT_EXECUTED_FIXED_BEFORE_RANGE_ASSESSMENT",
                },
                "f0_proxy": "AUTOCORRELATION_70_TO_800_HZ_PEAK_0_32_MEDIAN_5_OCTAVE_WRAPPED",
                "automatic_lyrics_recognition": "NOT_RUN_NOT_REQUIRED",
                "phoneme_alignment": "NOT_EVALUATED_UNAVAILABLE",
            },
            "comparison_design": {
                "original_reference_to_guide_reference": "SOURCE_PERFORMANCE_DIFFERENCE_CONTEXT",
                "guide_reference_to_target_converted": "RVC_PERFORMANCE_PRESERVATION_CONTROL",
                "original_reference_to_target_converted": "FINAL_TARGET_TO_ORIGINAL_COMPOSITE_DIFFERENCE",
                "original_converted_role": "IDENTITY_AND_SAME_PERFORMANCE_GLOBAL_CONTROL_ONLY",
                "case_a_5_135_5_454_use_for_case_b": "DENIED_DIFFERENT_CASE_AND_TIMELINE",
            },
            "global_controls": {
                "target_to_guide_local_slope_quantiles_q10_q25_q50_q75_q90": [0.975, 1.0, 1.0, 1.0, 1.025],
                "original_converted_to_original_local_slope_quantiles_q10_q25_q50_q75_q90": [0.975, 1.0, 1.0, 1.0, 1.025],
                "original_converted_to_original_total_duration_ratio": 1.0063,
                "target_to_guide_descriptive_dtw_cost": 0.2649,
                "target_to_original_descriptive_dtw_cost": 0.4383,
                "costs_are_calibrated_scores": False,
            },
            "results": [item.to_dict() for item in self.assessments],
            "semantic_range_authority": "HUMAN_CONFIRMED_PRESERVED_INDEPENDENT_OF_MACHINE_RESULT",
            "performance_candidate_authority": "MODEL_FREE_DIAGNOSTIC_ONLY",
            "old_phase2i2_windows": {
                "status": "NOT_USED_AS_TRUTH_OR_INPUT",
                "sample_windows": [list(item) for item in sorted(PREVIOUS_UNCALIBRATED_WINDOWS)],
                "reuse_for_current_boundary": "DENIED",
            },
            "threshold_fitting": "NOT_EXECUTED",
            "performance_mismatch_span_final": None,
            "acoustic_contamination_span": None,
            "blend_span": None,
            "span_candidate_emission_permitted": True,
            "audio_candidate_generation_permitted": False,
            "candidate_generation_permitted": False,
            "old_phase2i_candidate_blind_status": SUPERSEDED_STATUS,
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_performance_mismatch_analysis(
    correction: HumanSemanticRangeCorrection,
    audio_by_role: Mapping[MultiReferenceRole, PCM16Audio],
    *,
    created_at: str | None = None,
) -> PerformanceMismatchAnalysis:
    if set(audio_by_role) != set(MultiReferenceRole):
        raise ValidationError("performance analysis requires exactly four authorized roles")
    hashes: list[tuple[MultiReferenceRole, str]] = []
    for role in MultiReferenceRole:
        audio = audio_by_role[role]
        expected_hash, expected_count = EXPECTED_CANONICAL_PCM[role]
        if audio.sample_rate != TARGET_SAMPLE_RATE or audio.channels != 1:
            raise ValidationError("performance analysis requires canonical mono 44.1 kHz PCM")
        digest = pcm_sha256(audio)
        if digest != expected_hash or audio.frame_count != expected_count:
            raise ValidationError("performance analysis PCM differs from exact-four authorization")
        hashes.append((role, digest))
    correction_record = correction.to_record()
    return PerformanceMismatchAnalysis(
        str(correction_record["record_sha256"]),
        correction.fixture_record_sha256,
        tuple(hashes),
        _fixed_assessments(correction),
        created_at or utc_now(),
    )


@dataclass(frozen=True, slots=True)
class CorrectedPhase2I2FinalGate:
    fixture_record_sha256: str
    semantic_correction_record_sha256: str
    performance_analysis_record_sha256: str
    created_at: str

    def __post_init__(self) -> None:
        _require_sha(self.fixture_record_sha256, "corrected final gate fixture")
        _require_sha(self.semantic_correction_record_sha256, "corrected final gate correction")
        _require_sha(self.performance_analysis_record_sha256, "corrected final gate analysis")
        _require_timestamp(self.created_at, "corrected final gate created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": CORRECTED_FINAL_GATE_SCHEMA,
            "fixture_record_sha256": self.fixture_record_sha256,
            "semantic_correction_record_sha256": self.semantic_correction_record_sha256,
            "performance_analysis_record_sha256": self.performance_analysis_record_sha256,
            "case_a_status": "SEPARATE_ORIGINAL_CONVERTED_PRONUNCIATION_CASE_UNCHANGED",
            "case_b_status": "HUMAN_SEMANTIC_RANGES_CONFIRMED_PERFORMANCE_MISMATCH_CANDIDATES_FOUND",
            "semantic_range_status": "CONFIRMED_HUMAN_SEMANTIC_RANGE",
            "performance_mismatch_candidate_status": "MODEL_FREE_DIAGNOSTIC_CANDIDATES_PRESENT",
            "final_spans": {
                "performance_mismatch_span": None,
                "coarse_phone_span": None,
                "acoustic_contamination_span": None,
                "blend_span": None,
                "repair_semantic_span": None,
            },
            "old_phase2i2_final_gate_status": "SUPERSEDED_AS_CURRENT_STATE",
            "old_phase2i_candidate_blind_status": SUPERSEDED_STATUS,
            "span_candidate_emission_permitted": True,
            "audio_candidate_generation_permitted": False,
            "candidate_generation_permitted": False,
            "repair_success": "NOT_EVALUATED_NO_AUDIO_CANDIDATE",
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_corrected_phase2i2_final_gate(
    correction_record: Mapping[str, object],
    performance_record: Mapping[str, object],
    *,
    created_at: str | None = None,
) -> CorrectedPhase2I2FinalGate:
    correction_sha = _record_hash(
        correction_record,
        schema=SEMANTIC_CORRECTION_SCHEMA,
        field="semantic correction",
    )
    performance_sha = _record_hash(
        performance_record,
        schema=PERFORMANCE_ANALYSIS_SCHEMA,
        field="performance analysis",
    )
    fixture_sha = correction_record.get("fixture_record_sha256")
    _require_sha(fixture_sha, "corrected gate fixture")
    if (
        performance_record.get("semantic_correction_record_sha256") != correction_sha
        or performance_record.get("fixture_record_sha256") != fixture_sha
    ):
        raise ValidationError("corrected gate evidence chain is inconsistent")
    return CorrectedPhase2I2FinalGate(
        fixture_sha,
        correction_sha,
        performance_sha,
        created_at or utc_now(),
    )


__all__ = [
    "CORRECTED_FINAL_GATE_SCHEMA",
    "PERFORMANCE_ANALYSIS_SCHEMA",
    "PREVIOUS_UNCALIBRATED_WINDOWS",
    "SEMANTIC_CORRECTION_SCHEMA",
    "CorrectedPhase2I2FinalGate",
    "HumanSemanticRange",
    "HumanSemanticRangeCorrection",
    "PerformanceMismatchAnalysis",
    "PerformanceMismatchMember",
    "SemanticPerformanceAssessment",
    "build_corrected_phase2i2_final_gate",
    "build_human_semantic_correction",
    "build_performance_mismatch_analysis",
]
