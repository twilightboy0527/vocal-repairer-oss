"""Phase 2-I.2 human coarse-anchor and model-free localization contracts.

The two user ranges in this module are search bounds on the frozen
TARGET_CONVERTED timeline.  They are deliberately not semantic, render,
acoustic-contamination, or blend spans.  The model-free analysis produces
uncalibrated proposals only and cannot authorize Candidate generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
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
from .domain import SampleSpan, utc_now
from .errors import ValidationError
from .multi_reference import MultiReferenceRole
from .quality import pcm_sha256


ANCHOR_SET_SCHEMA = "vocal-repairer.human-coarse-anchor-set/1.0"
ANCHOR_LOCALIZATION_SCHEMA = "vocal-repairer.anchor-localization/1.0"
PHASE2I2_FINAL_GATE_SCHEMA = "vocal-repairer.phase2i2-final-gate/1.0"

ANCHOR_SET_ID = "phase2i.case_b.human_coarse_anchor_set.v1"
ANCHOR_1_ID = "phase2i.case_b.anchor.performance_mismatch_1"
ANCHOR_2_ID = "phase2i.case_b.anchor.performance_mismatch_2"

ANCHOR_1_START_SECONDS = "0.000"
ANCHOR_1_END_SECONDS = "3.222"
ANCHOR_2_START_SECONDS = "3.437"
ANCHOR_2_END_TOKEN = "RECORDING_END"

ANCHOR_1_SPAN = SampleSpan(0, 142_090)
ANCHOR_2_SPAN = SampleSpan(151_572, 401_613)

ANCHOR_1_PHRASE = "犬みたいに一途ーにーなって"
ANCHOR_2_PHRASE = "猫みたいにいなくなーらーなーいでねー"

TARGET_SAMPLE_RATE = 44_100
TARGET_SAMPLE_COUNT = 401_613


def _seconds_to_sample(value: str) -> int:
    return int(
        (Decimal(value) * TARGET_SAMPLE_RATE).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )


def _bound_span(span: SampleSpan) -> dict[str, object]:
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


def _reference_span(
    role: MultiReferenceRole,
    span: SampleSpan,
) -> dict[str, object]:
    recording_suffix = {
        MultiReferenceRole.ORIGINAL_REFERENCE: "63bf353eed37",
        MultiReferenceRole.GUIDE_REFERENCE: "c813f426c2ad",
    }[role]
    return {
        "recording_id": f"recording.romantic.{role.value.lower()}.{recording_suffix}",
        "timeline_role": role.value,
        "asset_pcm_sha256": EXPECTED_CANONICAL_PCM[role][0],
        "sample_rate": TARGET_SAMPLE_RATE,
        **span.to_dict(),
        "end_exclusive": True,
        "boundary_authority": "NONE",
    }


def _fixture_binding(fixture_record: Mapping[str, object]) -> tuple[str, dict[str, object]]:
    if not isinstance(fixture_record, dict):
        raise ValidationError("Phase 2-I.2 requires a serialized case-aware fixture")
    body = dict(fixture_record)
    record_sha = body.pop("record_sha256", None)
    _require_sha(record_sha, "fixture record")
    if _canonical_sha(body) != record_sha:
        raise ValidationError("fixture record hash does not match its canonical content")
    if fixture_record.get("schema_version") != "vocal-repairer.case-aware-fixture/2.0":
        raise ValidationError("Phase 2-I.2 requires the Phase 2-I.1 v2 fixture")
    recordings = fixture_record.get("recordings")
    cases = fixture_record.get("cases")
    if not isinstance(recordings, list) or not isinstance(cases, list):
        raise ValidationError("fixture recording/case registry is missing")
    expected_roles = set(MultiReferenceRole)
    by_role: dict[MultiReferenceRole, dict[str, object]] = {}
    for item in recordings:
        if not isinstance(item, dict):
            raise ValidationError("fixture recording entry is invalid")
        try:
            role = MultiReferenceRole(item.get("role"))
        except (TypeError, ValueError) as exc:
            raise ValidationError("fixture recording role is invalid") from exc
        if role in by_role:
            raise ValidationError("fixture recording role is duplicated")
        by_role[role] = item
    if set(by_role) != expected_roles:
        raise ValidationError("fixture must bind exactly four authorized roles")
    for role, (digest, count) in EXPECTED_CANONICAL_PCM.items():
        item = by_role[role]
        if (
            item.get("canonical_pcm_sha256") != digest
            or item.get("sample_rate") != TARGET_SAMPLE_RATE
            or item.get("sample_count") != count
        ):
            raise ValidationError("fixture canonical PCM registry differs from frozen authorization")
    case_b = next(
        (item for item in cases if isinstance(item, dict) and item.get("case_id") == CASE_B_ID),
        None,
    )
    if case_b is None:
        raise ValidationError("CASE B is missing from the case-aware fixture")
    if (
        case_b.get("recording_id") != CASE_B_RECORDING_ID
        or case_b.get("target_role") != MultiReferenceRole.TARGET_CONVERTED.value
        or case_b.get("target_asset_hash")
        != EXPECTED_CANONICAL_PCM[MultiReferenceRole.TARGET_CONVERTED][0]
        or case_b.get("semantic_span") is not None
        or case_b.get("candidate_generation_permitted") is not False
    ):
        raise ValidationError("CASE B is not in the required pending, non-generating state")
    return record_sha, case_b


@dataclass(frozen=True, slots=True)
class HumanCoarseAnchor:
    anchor_id: str
    phrase_text: str
    input_start_seconds: str
    input_end: str
    resolved_span: SampleSpan

    def __post_init__(self) -> None:
        _require_id(self.anchor_id, "coarse anchor ID")
        if not isinstance(self.phrase_text, str) or not self.phrase_text:
            raise ValidationError("coarse anchor phrase text is required")
        if not isinstance(self.input_start_seconds, str) or not isinstance(self.input_end, str):
            raise ValidationError("coarse anchor input range must preserve user tokens")
        if self.resolved_span.end_sample > TARGET_SAMPLE_COUNT:
            raise ValidationError("coarse anchor exceeds the frozen TARGET timeline")

    def to_dict(self) -> dict[str, object]:
        return {
            "anchor_id": self.anchor_id,
            "case_id": CASE_B_ID,
            "recording_id": CASE_B_RECORDING_ID,
            "target_role": MultiReferenceRole.TARGET_CONVERTED.value,
            "target_asset_hash": EXPECTED_CANONICAL_PCM[
                MultiReferenceRole.TARGET_CONVERTED
            ][0],
            "phrase_text": self.phrase_text,
            "input_start_seconds": self.input_start_seconds,
            "input_end": self.input_end,
            "resolved_span": _bound_span(self.resolved_span),
            "status": "HUMAN_COARSE_ANCHOR",
            "search_bound_authority": "HUMAN_COARSE_ONLY",
            "semantic_span_authority": "NONE",
            "repair_span_eligible": False,
            "candidate_generation_permitted": False,
        }


@dataclass(frozen=True, slots=True)
class HumanCoarseAnchorSet:
    fixture_record_sha256: str
    anchors: tuple[HumanCoarseAnchor, ...]
    created_at: str

    def __post_init__(self) -> None:
        _require_sha(self.fixture_record_sha256, "coarse-anchor fixture record")
        if tuple(item.anchor_id for item in self.anchors) != (ANCHOR_1_ID, ANCHOR_2_ID):
            raise ValidationError("authoritative coarse anchors are incomplete or out of order")
        if self.anchors[0].resolved_span != ANCHOR_1_SPAN:
            raise ValidationError("anchor #1 must preserve the user-provided 0.000-3.222 range")
        if self.anchors[1].resolved_span != ANCHOR_2_SPAN:
            raise ValidationError("anchor #2 must resolve 3.437-end on the frozen TARGET timeline")
        _require_timestamp(self.created_at, "coarse-anchor created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": ANCHOR_SET_SCHEMA,
            "anchor_set_id": ANCHOR_SET_ID,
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
            "anchors": [item.to_dict() for item in self.anchors],
            "reference_policy": {
                "primary_reference_roles": [
                    MultiReferenceRole.ORIGINAL_REFERENCE.value,
                    MultiReferenceRole.GUIDE_REFERENCE.value,
                ],
                "additional_evidence_roles": [
                    MultiReferenceRole.ORIGINAL_CONVERTED.value
                ],
                "case_a_5_135_5_454_use_for_case_b": "DENIED_DIFFERENT_CASE_AND_TIMELINE",
            },
            "coarse_anchors_are_final_spans": False,
            "old_phase2i_candidate_blind_status": SUPERSEDED_STATUS,
            "phase2i1_unanchored_proposal_reuse": "NOT_USED_AS_INPUT_RECOMPUTED_UNDER_ANCHORS",
            "candidate_generation_permitted": False,
            "fixture_record_sha256": self.fixture_record_sha256,
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_phase2i2_anchor_set(
    fixture_record: Mapping[str, object],
    *,
    created_at: str | None = None,
) -> HumanCoarseAnchorSet:
    fixture_sha, _ = _fixture_binding(fixture_record)
    if _seconds_to_sample(ANCHOR_1_START_SECONDS) != ANCHOR_1_SPAN.start_sample:
        raise ValidationError("anchor #1 start conversion is inconsistent")
    if _seconds_to_sample(ANCHOR_1_END_SECONDS) != ANCHOR_1_SPAN.end_sample:
        raise ValidationError("anchor #1 end conversion is inconsistent")
    if _seconds_to_sample(ANCHOR_2_START_SECONDS) != ANCHOR_2_SPAN.start_sample:
        raise ValidationError("anchor #2 start conversion is inconsistent")
    return HumanCoarseAnchorSet(
        fixture_sha,
        (
            HumanCoarseAnchor(
                ANCHOR_1_ID,
                ANCHOR_1_PHRASE,
                ANCHOR_1_START_SECONDS,
                ANCHOR_1_END_SECONDS,
                ANCHOR_1_SPAN,
            ),
            HumanCoarseAnchor(
                ANCHOR_2_ID,
                ANCHOR_2_PHRASE,
                ANCHOR_2_START_SECONDS,
                ANCHOR_2_END_TOKEN,
                ANCHOR_2_SPAN,
            ),
        ),
        created_at or utc_now(),
    )


def _quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValidationError("model-free localization received no analysis frames")
    return ordered[int((len(ordered) - 1) * fraction)]


def _activity_candidate(
    levels: Sequence[float],
    anchor: SampleSpan,
    *,
    frame_samples: int,
    hop_samples: int,
) -> tuple[SampleSpan, float, bool, bool, tuple[SampleSpan, ...]]:
    first = math.ceil(anchor.start_sample / hop_samples)
    last = min(len(levels) - 1, (anchor.end_sample - frame_samples) // hop_samples)
    if last - first < 10:
        raise ValidationError("coarse anchor is too short for model-free localization")
    local = list(levels[first : last + 1])
    low = _quantile(local, 0.05)
    high = _quantile(local, 0.90)
    if high - low <= 1e-6:
        raise ValidationError("coarse anchor has non-informative level dynamics")
    threshold = low + 0.25 * (high - low)
    smoothed = _moving_mean(levels, 2)
    active = [index for index in range(first, last + 1) if smoothed[index] >= threshold]
    if not active:
        raise ValidationError("coarse anchor contains no model-free activity support")
    start = max(anchor.start_sample, active[0] * hop_samples)
    end = min(anchor.end_sample, active[-1] * hop_samples + frame_samples)
    phrase = SampleSpan(start, end)
    censor_margin = 2 * hop_samples
    left_censored = phrase.start_sample - anchor.start_sample <= censor_margin
    right_censored = (
        anchor.end_sample - phrase.end_sample <= censor_margin
        or anchor.end_sample == TARGET_SAMPLE_COUNT
    )

    gap_threshold = _quantile(local, 0.10)
    gap_min_frames = max(2, round(0.05 * TARGET_SAMPLE_RATE / hop_samples))
    gaps: list[SampleSpan] = []
    gap_start: int | None = None
    for index in range(first, last + 2):
        is_gap = index <= last and smoothed[index] < gap_threshold
        if is_gap and gap_start is None:
            gap_start = index
        if not is_gap and gap_start is not None:
            if index - gap_start >= gap_min_frames:
                gap_span = SampleSpan(
                    max(phrase.start_sample, gap_start * hop_samples),
                    min(phrase.end_sample, (index - 1) * hop_samples + frame_samples),
                )
                if gap_span.length > 0:
                    gaps.append(gap_span)
            gap_start = None
    return phrase, threshold, left_censored, right_censored, tuple(gaps)


def _mapped_reference_candidate(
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
        raise ValidationError("target phrase candidate has no DTW mapping support")
    start = max(0, math.floor(min(values)) * hop_samples)
    end = min(reference_frame_count, math.ceil(max(values)) * hop_samples + frame_samples)
    if end <= start:
        raise ValidationError("DTW reference proposal is empty")
    return SampleSpan(start, end)


@dataclass(frozen=True, slots=True)
class MismatchRegionCandidate:
    rank: int
    span: SampleSpan
    descriptive_score: float
    original_timing_deviation: float
    guide_timing_deviation: float
    target_log_rms: float

    def __post_init__(self) -> None:
        if not isinstance(self.rank, int) or isinstance(self.rank, bool) or self.rank <= 0:
            raise ValidationError("mismatch proposal rank must be positive")
        for value in (
            self.descriptive_score,
            self.original_timing_deviation,
            self.guide_timing_deviation,
            self.target_log_rms,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValidationError("mismatch proposal metric is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "target_span": _bound_span(self.span),
            "descriptive_score": self.descriptive_score,
            "original_timing_deviation": self.original_timing_deviation,
            "guide_timing_deviation": self.guide_timing_deviation,
            "target_log_rms": self.target_log_rms,
            "semantic_assignment": "UNCONFIRMED_PERFORMANCE_MISMATCH_REGION",
            "boundary_authority": "NONE",
            "candidate_generation_permitted": False,
        }


@dataclass(frozen=True, slots=True)
class AnchorLocalizationResult:
    anchor: HumanCoarseAnchor
    phrase_span_candidate: SampleSpan
    activity_threshold_log_rms: float
    left_boundary_censored: bool
    right_boundary_censored: bool
    original_reference_span_candidate: SampleSpan
    guide_reference_span_candidate: SampleSpan
    mismatch_regions: tuple[MismatchRegionCandidate, ...]
    low_energy_gaps: tuple[SampleSpan, ...]

    def __post_init__(self) -> None:
        if (
            self.phrase_span_candidate.start_sample < self.anchor.resolved_span.start_sample
            or self.phrase_span_candidate.end_sample > self.anchor.resolved_span.end_sample
        ):
            raise ValidationError("phrase proposal must remain inside its human coarse anchor")
        if not math.isfinite(self.activity_threshold_log_rms):
            raise ValidationError("activity threshold must be finite")
        if not self.mismatch_regions:
            raise ValidationError("anchor localization requires descriptive mismatch proposals")
        if tuple(item.rank for item in self.mismatch_regions) != tuple(
            range(1, len(self.mismatch_regions) + 1)
        ):
            raise ValidationError("mismatch proposal ranks must be contiguous")
        for item in self.mismatch_regions:
            if (
                item.span.start_sample < self.anchor.resolved_span.start_sample
                or item.span.end_sample > self.anchor.resolved_span.end_sample
            ):
                raise ValidationError("mismatch proposal exceeds its human coarse anchor")

    def to_dict(self) -> dict[str, object]:
        target_duration = self.phrase_span_candidate.length / TARGET_SAMPLE_RATE
        original_duration = self.original_reference_span_candidate.length / TARGET_SAMPLE_RATE
        guide_duration = self.guide_reference_span_candidate.length / TARGET_SAMPLE_RATE
        return {
            "anchor_id": self.anchor.anchor_id,
            "phrase_text": self.anchor.phrase_text,
            "human_coarse_anchor_span": _bound_span(self.anchor.resolved_span),
            "input_stage": "HUMAN_COARSE_ANCHOR",
            "output_stage": "MODEL_FREE_LOCALIZATION_CANDIDATE",
            "confirmation_status": "UNCONFIRMED",
            "confidence_class": "DESCRIPTIVE_UNCALIBRATED",
            "phrase_span_candidate": _bound_span(self.phrase_span_candidate),
            "phrase_boundary_assessment": {
                "activity_threshold_log_rms": self.activity_threshold_log_rms,
                "left_boundary_censored_by_anchor_or_recording": self.left_boundary_censored,
                "right_boundary_censored_by_anchor_or_recording": self.right_boundary_censored,
                "boundary_authority": "NONE",
            },
            "reference_alignment": {
                "original_reference_span_candidate": _reference_span(
                    MultiReferenceRole.ORIGINAL_REFERENCE,
                    self.original_reference_span_candidate,
                ),
                "guide_reference_span_candidate": _reference_span(
                    MultiReferenceRole.GUIDE_REFERENCE,
                    self.guide_reference_span_candidate,
                ),
                "target_duration_seconds": target_duration,
                "original_reference_duration_seconds": original_duration,
                "guide_reference_duration_seconds": guide_duration,
                "original_to_target_duration_ratio": original_duration / target_duration,
                "guide_to_target_duration_ratio": guide_duration / target_duration,
                "authority": "DESCRIPTIVE_DTW_NOT_LYRIC_OR_PHONEME_TRUTH",
            },
            "performance_mismatch_region_candidates": [
                item.to_dict() for item in self.mismatch_regions
            ],
            "target_low_energy_gap_candidates": [
                {
                    "target_span": _bound_span(item),
                    "interpretation": "DESCRIPTIVE_LOW_ENERGY_NOT_SEMANTIC_PAUSE_TRUTH",
                    "boundary_authority": "NONE",
                }
                for item in self.low_energy_gaps
            ],
            "diagnostic_status": {
                "envelope_alignment": "MEASURED_MODEL_FREE_DESCRIPTIVE",
                "local_dtw": "MEASURED_MODEL_FREE_DESCRIPTIVE",
                "duration": "MEASURED_MODEL_FREE_DESCRIPTIVE",
                "onset_offset": "MEASURED_MODEL_FREE_CENSORED_WHERE_FLAGGED",
                "rms": "MEASURED_MODEL_FREE_DESCRIPTIVE",
                "pause": "LOW_ENERGY_GAPS_ONLY_NOT_SEMANTICALLY_CLASSIFIED",
                "vowel_duration": "NOT_EVALUATED_NO_PHONEME_ALIGNMENT",
                "consonant_duration": "NOT_EVALUATED_NO_PHONEME_ALIGNMENT",
                "note_allocation": "NOT_EVALUATED_NO_NOTE_ALIGNMENT",
                "f0_contour": "NOT_EVALUATED_LOCALIZATION_ONLY",
                "spectral_envelope": "NOT_EVALUATED_LOCALIZATION_ONLY",
                "phoneme_evaluator": "NOT_EVALUATED_UNAVAILABLE",
            },
            "final_spans": {
                "semantic_span": None,
                "coarse_phone_span": None,
                "performance_mismatch_span": None,
                "acoustic_contamination_span": None,
                "blend_span": None,
            },
            "boundary_authority": "NONE",
            "candidate_generation_permitted": False,
        }


@dataclass(frozen=True, slots=True)
class AnchorLocalizationEvidence:
    anchor_set_record_sha256: str
    fixture_record_sha256: str
    asset_pcm_hashes: tuple[tuple[MultiReferenceRole, str], ...]
    frame_samples: int
    hop_samples: int
    original_target_dtw_cost: float
    guide_target_dtw_cost: float
    results: tuple[AnchorLocalizationResult, ...]
    created_at: str

    def __post_init__(self) -> None:
        _require_sha(self.anchor_set_record_sha256, "anchor localization anchor set")
        _require_sha(self.fixture_record_sha256, "anchor localization fixture")
        normalized = tuple((MultiReferenceRole(role), digest) for role, digest in self.asset_pcm_hashes)
        object.__setattr__(self, "asset_pcm_hashes", normalized)
        if len(normalized) != 4 or {item[0] for item in normalized} != set(MultiReferenceRole):
            raise ValidationError("anchor localization requires exactly four authorized derivatives")
        for role, digest in normalized:
            _require_sha(digest, "anchor localization PCM")
            if digest != EXPECTED_CANONICAL_PCM[role][0]:
                raise ValidationError("anchor localization PCM identity is not authorized")
        if (
            not isinstance(self.frame_samples, int)
            or isinstance(self.frame_samples, bool)
            or not isinstance(self.hop_samples, int)
            or isinstance(self.hop_samples, bool)
            or self.frame_samples <= 0
            or self.hop_samples <= 0
            or self.hop_samples > self.frame_samples
        ):
            raise ValidationError("anchor localization frame configuration is invalid")
        for value in (self.original_target_dtw_cost, self.guide_target_dtw_cost):
            if not math.isfinite(value) or value < 0:
                raise ValidationError("anchor localization DTW cost is invalid")
        if tuple(item.anchor.anchor_id for item in self.results) != (ANCHOR_1_ID, ANCHOR_2_ID):
            raise ValidationError("anchor localization must contain both user anchors")
        _require_timestamp(self.created_at, "anchor localization created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": ANCHOR_LOCALIZATION_SCHEMA,
            "localization_id": "phase2i.case_b.anchor_localization.run001",
            "case_id": CASE_B_ID,
            "recording_id": CASE_B_RECORDING_ID,
            "target_role": MultiReferenceRole.TARGET_CONVERTED.value,
            "target_asset_hash": EXPECTED_CANONICAL_PCM[
                MultiReferenceRole.TARGET_CONVERTED
            ][0],
            "asset_pcm_hashes": [
                {"role": role.value, "pcm_sha256": digest}
                for role, digest in self.asset_pcm_hashes
            ],
            "anchor_set_record_sha256": self.anchor_set_record_sha256,
            "fixture_record_sha256": self.fixture_record_sha256,
            "method_id": "vocal-repairer.model-free.anchor-bounded-dtw-envelope-localization",
            "method_version": "1.0.0",
            "analysis_scope": "EXACT_TWO_USER_ANCHORS_RECOMPUTED_NO_OLD_PROPOSALS",
            "features": [
                "log1p_rms",
                "zero_crossing_rate",
                "normalized_difference_energy",
                "target_activity_support",
            ],
            "frame_samples": self.frame_samples,
            "hop_samples": self.hop_samples,
            "alignment_summary": {
                "original_target_normalized_dtw_cost": self.original_target_dtw_cost,
                "guide_target_normalized_dtw_cost": self.guide_target_dtw_cost,
            },
            "selection_rule": "ANCHOR_BOUNDED_DESCRIPTIVE_TOP_WINDOWS_NO_ACCEPTANCE_THRESHOLD",
            "results": [item.to_dict() for item in self.results],
            "confirmation_status": "UNCONFIRMED",
            "confidence_class": "DESCRIPTIVE_UNCALIBRATED",
            "phoneme_evaluator": "NOT_EVALUATED_UNAVAILABLE",
            "threshold_fitting": "NOT_EXECUTED",
            "old_phase2i_candidate_blind_status": SUPERSEDED_STATUS,
            "phase2i1_unanchored_proposal_reuse": "NOT_USED_AS_INPUT_RECOMPUTED_UNDER_ANCHORS",
            "candidate_generation_permitted": False,
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def localize_phase2i2_anchors(
    anchor_set: HumanCoarseAnchorSet,
    audio_by_role: Mapping[MultiReferenceRole, PCM16Audio],
    *,
    frame_samples: int = 882,
    hop_samples: int = 441,
    mismatch_window_seconds: float = 0.70,
    mismatch_regions_per_anchor: int = 2,
    created_at: str | None = None,
) -> AnchorLocalizationEvidence:
    if set(audio_by_role) != set(MultiReferenceRole):
        raise ValidationError("Phase 2-I.2 localization requires exactly four role-bound PCM assets")
    if (
        not isinstance(frame_samples, int)
        or isinstance(frame_samples, bool)
        or not isinstance(hop_samples, int)
        or isinstance(hop_samples, bool)
        or frame_samples <= 0
        or hop_samples <= 0
        or hop_samples > frame_samples
    ):
        raise ValidationError("anchor localization frame configuration is invalid")
    if (
        not isinstance(mismatch_window_seconds, (int, float))
        or isinstance(mismatch_window_seconds, bool)
        or not math.isfinite(mismatch_window_seconds)
        or not 0.20 <= mismatch_window_seconds <= 1.50
    ):
        raise ValidationError("mismatch window is outside the descriptive range")
    if (
        not isinstance(mismatch_regions_per_anchor, int)
        or isinstance(mismatch_regions_per_anchor, bool)
        or not 1 <= mismatch_regions_per_anchor <= 4
    ):
        raise ValidationError("mismatch region count is outside the descriptive range")

    features: dict[MultiReferenceRole, list[tuple[float, float, float]]] = {}
    levels: dict[MultiReferenceRole, list[float]] = {}
    pcm_hashes: list[tuple[MultiReferenceRole, str]] = []
    for role in MultiReferenceRole:
        audio = audio_by_role[role]
        if audio.channels != 1 or audio.sample_rate != TARGET_SAMPLE_RATE:
            raise ValidationError("Phase 2-I.2 requires canonical 44.1 kHz mono PCM")
        expected_hash, expected_count = EXPECTED_CANONICAL_PCM[role]
        digest = pcm_sha256(audio)
        if digest != expected_hash or audio.frame_count != expected_count:
            raise ValidationError("Phase 2-I.2 PCM differs from the exact-four frozen authorization")
        feature, level = _analysis_features(
            audio,
            frame_samples=frame_samples,
            hop_samples=hop_samples,
        )
        features[role] = feature
        levels[role] = level
        pcm_hashes.append((role, digest))

    target_features = features[MultiReferenceRole.TARGET_CONVERTED]
    original_mapping, original_cost = _dtw_target_mapping(
        features[MultiReferenceRole.ORIGINAL_REFERENCE], target_features
    )
    guide_mapping, guide_cost = _dtw_target_mapping(
        features[MultiReferenceRole.GUIDE_REFERENCE], target_features
    )
    original_expected = (len(features[MultiReferenceRole.ORIGINAL_REFERENCE]) - 1) / max(
        1, len(target_features) - 1
    )
    guide_expected = (len(features[MultiReferenceRole.GUIDE_REFERENCE]) - 1) / max(
        1, len(target_features) - 1
    )
    deviation_half_window = max(2, round(0.20 * TARGET_SAMPLE_RATE / hop_samples))
    original_deviation = _local_deviation(
        original_mapping, original_expected, deviation_half_window
    )
    guide_deviation = _local_deviation(guide_mapping, guide_expected, deviation_half_window)
    target_levels = levels[MultiReferenceRole.TARGET_CONVERTED]
    low = min(target_levels)
    high = max(target_levels)
    dynamic_range = max(1e-12, high - low)
    raw_scores = [
        max(0.0, original - guide) * (0.25 + 0.75 * ((level - low) / dynamic_range))
        for original, guide, level in zip(
            original_deviation, guide_deviation, target_levels
        )
    ]
    if max(raw_scores, default=0.0) <= 1e-12:
        raise ValidationError("anchor-bounded model-free timing evidence is non-informative")
    smoothed_scores = _moving_mean(
        raw_scores,
        max(1, round(0.15 * TARGET_SAMPLE_RATE / hop_samples)),
    )

    results: list[AnchorLocalizationResult] = []
    target_audio = audio_by_role[MultiReferenceRole.TARGET_CONVERTED]
    region_frames = max(3, round(mismatch_window_seconds * TARGET_SAMPLE_RATE / hop_samples))
    half_region = region_frames // 2
    for anchor in anchor_set.anchors:
        phrase, threshold, left_censored, right_censored, gaps = _activity_candidate(
            target_levels,
            anchor.resolved_span,
            frame_samples=frame_samples,
            hop_samples=hop_samples,
        )
        original_span = _mapped_reference_candidate(
            original_mapping,
            phrase,
            audio_by_role[MultiReferenceRole.ORIGINAL_REFERENCE].frame_count,
            frame_samples=frame_samples,
            hop_samples=hop_samples,
        )
        guide_span = _mapped_reference_candidate(
            guide_mapping,
            phrase,
            audio_by_role[MultiReferenceRole.GUIDE_REFERENCE].frame_count,
            frame_samples=frame_samples,
            hop_samples=hop_samples,
        )
        first_center = math.ceil(phrase.start_sample / hop_samples) + half_region
        last_center = min(
            len(target_features) - half_region - 1,
            (phrase.end_sample - frame_samples) // hop_samples - half_region,
        )
        centers = range(first_center, last_center + 1)
        ranked = sorted(centers, key=lambda index: (-smoothed_scores[index], index))
        selected: list[int] = []
        for center in ranked:
            if all(abs(center - existing) >= region_frames for existing in selected):
                selected.append(center)
                if len(selected) == mismatch_regions_per_anchor:
                    break
        if not selected:
            raise ValidationError("human anchor produced no descriptive mismatch proposal")
        selected.sort(key=lambda index: (-smoothed_scores[index], index))
        mismatch_regions: list[MismatchRegionCandidate] = []
        for rank, center in enumerate(selected, start=1):
            first = center - half_region
            last = center + half_region + 1
            span = SampleSpan(
                max(anchor.resolved_span.start_sample, first * hop_samples),
                min(
                    anchor.resolved_span.end_sample,
                    target_audio.frame_count,
                    (last - 1) * hop_samples + frame_samples,
                ),
            )
            mismatch_regions.append(
                MismatchRegionCandidate(
                    rank,
                    span,
                    sum(smoothed_scores[first:last]) / (last - first),
                    sum(original_deviation[first:last]) / (last - first),
                    sum(guide_deviation[first:last]) / (last - first),
                    sum(target_levels[first:last]) / (last - first),
                )
            )
        results.append(
            AnchorLocalizationResult(
                anchor,
                phrase,
                threshold,
                left_censored,
                right_censored,
                original_span,
                guide_span,
                tuple(mismatch_regions),
                gaps,
            )
        )

    return AnchorLocalizationEvidence(
        str(anchor_set.to_record()["record_sha256"]),
        anchor_set.fixture_record_sha256,
        tuple(pcm_hashes),
        frame_samples,
        hop_samples,
        original_cost,
        guide_cost,
        tuple(results),
        created_at or utc_now(),
    )


@dataclass(frozen=True, slots=True)
class Phase2I2FinalGate:
    fixture_record_sha256: str
    supersession_record_sha256: str
    anchor_set_record_sha256: str
    localization_record_sha256: str
    created_at: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.fixture_record_sha256, "Phase 2-I.2 fixture record"),
            (self.supersession_record_sha256, "Phase 2-I.2 supersession record"),
            (self.anchor_set_record_sha256, "Phase 2-I.2 anchor-set record"),
            (self.localization_record_sha256, "Phase 2-I.2 localization record"),
        ):
            _require_sha(value, field)
        _require_timestamp(self.created_at, "Phase 2-I.2 final gate created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": PHASE2I2_FINAL_GATE_SCHEMA,
            "fixture_record_sha256": self.fixture_record_sha256,
            "supersession_record_sha256": self.supersession_record_sha256,
            "anchor_set_record_sha256": self.anchor_set_record_sha256,
            "localization_record_sha256": self.localization_record_sha256,
            "case_b_status": "HUMAN_COARSE_ANCHORS_BOUND_LOCALIZATION_UNCONFIRMED",
            "localization_status": "MODEL_FREE_LOCALIZATION_CANDIDATES_UNCONFIRMED",
            "semantic_span_status": "UNKNOWN_PENDING_HUMAN_CONFIRMATION",
            "final_spans": {
                "semantic_span": None,
                "coarse_phone_span": None,
                "performance_mismatch_span": None,
                "acoustic_contamination_span": None,
                "blend_span": None,
            },
            "old_phase2i_candidate_blind_status": SUPERSEDED_STATUS,
            "candidate_generation_permitted": False,
            "repair_success": "NOT_EVALUATED_NO_VALID_CANDIDATE",
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_phase2i2_final_gate(
    fixture_record_sha256: str,
    supersession_record_sha256: str,
    anchor_set_record_sha256: str,
    localization_record_sha256: str,
    *,
    created_at: str | None = None,
) -> Phase2I2FinalGate:
    return Phase2I2FinalGate(
        fixture_record_sha256,
        supersession_record_sha256,
        anchor_set_record_sha256,
        localization_record_sha256,
        created_at or utc_now(),
    )


__all__ = [
    "ANCHOR_1_END_SECONDS",
    "ANCHOR_1_ID",
    "ANCHOR_1_PHRASE",
    "ANCHOR_1_SPAN",
    "ANCHOR_2_END_TOKEN",
    "ANCHOR_2_ID",
    "ANCHOR_2_PHRASE",
    "ANCHOR_2_SPAN",
    "ANCHOR_LOCALIZATION_SCHEMA",
    "ANCHOR_SET_SCHEMA",
    "HumanCoarseAnchor",
    "HumanCoarseAnchorSet",
    "PHASE2I2_FINAL_GATE_SCHEMA",
    "build_phase2i2_anchor_set",
    "build_phase2i2_final_gate",
    "localize_phase2i2_anchors",
]
