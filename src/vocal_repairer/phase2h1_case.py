"""Immutable Phase 2-H.1 human-review and first-real-case records.

This module deliberately does not extend the Phase 2-B/C ``HumanReview``
lifecycle.  A Phase 2-H.1 review is a finalized human *observation*, not an
authorization to adopt a Candidate.  The records contain hashes and aggregate
judgements only; no audio payload or filesystem path belongs here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
import math
import re
from typing import Mapping, Sequence

from .domain import quality_payload_sha256
from .errors import ConflictError, ValidationError


HUMAN_REVIEW_SCHEMA_VERSION = "vocal-repairer.phase2h1-human-review/1.0"
FIRST_REAL_CASE_SCHEMA_VERSION = "vocal-repairer.phase2h1-first-real-case/1.0"
HUMAN_REVIEW_QUESTION = "どちらが元の歌唱を保ったまま、発音を正しく修正できていますか？"
HUMAN_REVIEW_QUESTION_VERSION = "vocal-repairer.phase2h1-human-review-question/1.0"
HASH_SEMANTICS = "CANONICAL_PCM16_WAV_SHA256"

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_CANDIDATE_ID = re.compile(r"^candidate_[0-9a-f]{32}$")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")


def _nonempty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string")


def _identifier(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValidationError(f"{field_name} must be a stable lowercase identifier")


def _candidate_id(value: str, field_name: str = "candidate_id") -> None:
    if not isinstance(value, str) or not _CANDIDATE_ID.fullmatch(value):
        raise ValidationError(f"{field_name} is invalid")


def _sha256(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field_name} must be an uppercase SHA-256 digest")


def _timestamp(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{field_name} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field_name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field_name} must include a timezone")


def canonical_record_sha256(record: Mapping[str, object], digest_field: str) -> str:
    """Validate and return a canonical record digest without interpreting it."""

    if digest_field not in {"record_sha256", "evidence_sha256"}:
        raise ValidationError("unsupported evidence digest field")
    value = dict(record)
    claimed = value.pop(digest_field, None)
    if not isinstance(claimed, str):
        raise ValidationError(f"referenced record has no {digest_field}")
    _sha256(claimed, digest_field)
    if quality_payload_sha256(value) != claimed:
        raise ValidationError("referenced evidence canonical hash mismatch")
    return claimed


class CandidateType(StrEnum):
    GENERATED = "GENERATED"
    NO_OP = "NO_OP"


class HumanJudgment(StrEnum):
    POSITIVE = "POSITIVE"
    NEGATIVE_NO_CLEAR_IMPROVEMENT = "NEGATIVE_NO_CLEAR_IMPROVEMENT"


class AxisJudgment(StrEnum):
    POSITIVE = "POSITIVE"
    NEGATIVE_NO_CLEAR_IMPROVEMENT = "NEGATIVE_NO_CLEAR_IMPROVEMENT"
    NOT_EVALUATED = "NOT_EVALUATED"


class ReviewCriterion(StrEnum):
    PRONUNCIATION = "PRONUNCIATION"
    SMOOTHNESS = "SMOOTHNESS"
    ORIGINAL_PERFORMANCE_PRESERVATION = "ORIGINAL_PERFORMANCE_PRESERVATION"


class EvidenceCompleteness(StrEnum):
    EVIDENCE_INCOMPLETE = "EVIDENCE_INCOMPLETE"
    NO_OP_BASELINE_COMPLETE = "NO_OP_BASELINE_COMPLETE"


@dataclass(frozen=True, slots=True)
class InputAssetHash:
    role: str
    sha256: str

    def __post_init__(self) -> None:
        if self.role not in {
            "ORIGINAL_SOURCE_FILE",
            "CURRENT_CORRUPTED_FILE",
            "CURRENT_CORRUPTED_CANONICAL_PCM_WAV",
        }:
            raise ValidationError("unsupported human-review input role")
        _sha256(self.sha256, f"{self.role} SHA-256")

    def to_dict(self) -> dict[str, object]:
        return {"role": self.role, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class CandidateHash:
    candidate_id: str
    candidate_type: CandidateType
    full_preview_pcm_sha256: str
    hash_semantics: str = HASH_SEMANTICS

    def __post_init__(self) -> None:
        _candidate_id(self.candidate_id)
        _sha256(self.full_preview_pcm_sha256, "Candidate full-preview PCM SHA-256")
        if self.hash_semantics != HASH_SEMANTICS:
            raise ValidationError("unsupported Candidate hash semantics")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_type": self.candidate_type.value,
            "full_preview_pcm_sha256": self.full_preview_pcm_sha256,
            "hash_semantics": self.hash_semantics,
        }


@dataclass(frozen=True, slots=True)
class CandidateHumanJudgment:
    candidate_id: str
    overall: HumanJudgment
    pronunciation: AxisJudgment
    smoothness: AxisJudgment
    original_performance_preservation: AxisJudgment
    preserved_existing_output: bool
    phoneme_correction_claim: str
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _candidate_id(self.candidate_id)
        if not isinstance(self.preserved_existing_output, bool):
            raise ValidationError("preserved_existing_output must be boolean")
        if self.phoneme_correction_claim not in {
            "NONE",
            "HUMAN_LISTENING_ONLY_NOT_OBJECTIVE",
        }:
            raise ValidationError("unsupported phoneme-correction claim")
        for note in self.notes:
            _nonempty(note, "human-review note")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "overall": self.overall.value,
            "pronunciation": self.pronunciation.value,
            "smoothness": self.smoothness.value,
            "original_performance_preservation": self.original_performance_preservation.value,
            "preserved_existing_output": self.preserved_existing_output,
            "phoneme_correction_claim": self.phoneme_correction_claim,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class PairwisePreference:
    preferred_candidate_id: str
    other_candidate_id: str
    criterion: ReviewCriterion
    status: str = "PRELIMINARY"

    def __post_init__(self) -> None:
        _candidate_id(self.preferred_candidate_id, "preferred_candidate_id")
        _candidate_id(self.other_candidate_id, "other_candidate_id")
        if self.preferred_candidate_id == self.other_candidate_id:
            raise ValidationError("pairwise preference requires two Candidates")
        if self.status != "PRELIMINARY":
            raise ValidationError("Phase 2-H.1 pairwise preference must remain preliminary")

    def to_dict(self) -> dict[str, object]:
        return {
            "preferred_candidate_id": self.preferred_candidate_id,
            "other_candidate_id": self.other_candidate_id,
            "criterion": self.criterion.value,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class PreliminaryHumanReview:
    review_id: str
    fixture_id: str
    reviewer_pseudonym: str
    candidate_ids: tuple[str, ...]
    randomized_order: tuple[str, ...]
    blind_labels: tuple[tuple[str, str], ...]
    chosen_candidate_id: str
    candidate_judgments: tuple[CandidateHumanJudgment, ...]
    pairwise_preferences: tuple[PairwisePreference, ...]
    input_asset_hashes: tuple[InputAssetHash, ...]
    candidate_hashes: tuple[CandidateHash, ...]
    phase2h_run_record_sha256: str
    review_version: int
    created_at: str
    notes: tuple[str, ...] = ()
    supersedes_review_id: str | None = None
    schema_version: str = HUMAN_REVIEW_SCHEMA_VERSION
    comparison_mode: str = "USER_REPORTED_LOGICAL_CANDIDATE_ASSESSMENT"
    reported_label_space: str = "LOGICAL_CANDIDATE_ROLE"
    blind_binding_status: str = "UNCONFIRMED_NOT_A_VERIFIED_BLIND_COMPLETION"
    question_version: str = HUMAN_REVIEW_QUESTION_VERSION
    question: str = HUMAN_REVIEW_QUESTION
    reviewer_scope: str = "SINGLE_REVIEWER"
    chosen_criterion: ReviewCriterion = ReviewCriterion.SMOOTHNESS
    chosen_candidate_semantics: str = "PRELIMINARY_CRITERION_PREFERENCE_NOT_LIFECYCLE_SELECTION"
    review_status: str = "PRELIMINARY"
    finalized: bool = True
    automatic_adoption_permitted: bool = False
    adoption_authority: str = "NONE"
    append_protocol: str = "NEW_REVIEW_ID_APPEND_ONLY_NEVER_OVERWRITE"

    def __post_init__(self) -> None:
        _identifier(self.review_id, "review_id")
        _identifier(self.fixture_id, "fixture_id")
        _identifier(self.reviewer_pseudonym, "reviewer_pseudonym")
        if self.schema_version != HUMAN_REVIEW_SCHEMA_VERSION:
            raise ValidationError("unsupported preliminary HumanReview schema version")
        if self.comparison_mode != "USER_REPORTED_LOGICAL_CANDIDATE_ASSESSMENT":
            raise ValidationError("Phase 2-H.1 review comparison mode is invalid")
        if self.reported_label_space != "LOGICAL_CANDIDATE_ROLE":
            raise ValidationError("Phase 2-H.1 review must preserve the user's logical Candidate labels")
        if self.blind_binding_status != "UNCONFIRMED_NOT_A_VERIFIED_BLIND_COMPLETION":
            raise ValidationError("Phase 2-H.1 review cannot overstate blind-label binding")
        if self.question_version != HUMAN_REVIEW_QUESTION_VERSION or self.question != HUMAN_REVIEW_QUESTION:
            raise ValidationError("Phase 2-H.1 HumanReview question changed")
        if self.reviewer_scope != "SINGLE_REVIEWER" or self.review_status != "PRELIMINARY":
            raise ValidationError("Phase 2-H.1 HumanReview scope/status is invalid")
        if self.finalized is not True:
            raise ValidationError("preliminary HumanReview must be an immutable finalized observation")
        if self.automatic_adoption_permitted is not False or self.adoption_authority != "NONE":
            raise ValidationError("preliminary HumanReview has no Candidate adoption authority")
        if self.append_protocol != "NEW_REVIEW_ID_APPEND_ONLY_NEVER_OVERWRITE":
            raise ValidationError("unsupported HumanReview append protocol")
        if self.chosen_candidate_semantics != "PRELIMINARY_CRITERION_PREFERENCE_NOT_LIFECYCLE_SELECTION":
            raise ValidationError("chosen Candidate semantics cannot authorize lifecycle selection")
        if isinstance(self.review_version, bool) or not isinstance(self.review_version, int) or self.review_version < 1:
            raise ValidationError("review_version must be a positive integer")
        _timestamp(self.created_at, "HumanReview created_at")
        if self.supersedes_review_id is not None:
            _identifier(self.supersedes_review_id, "supersedes_review_id")
            if self.supersedes_review_id == self.review_id:
                raise ValidationError("HumanReview cannot supersede itself")

        if len(self.candidate_ids) != 3 or len(set(self.candidate_ids)) != 3:
            raise ValidationError("Phase 2-H.1 HumanReview requires exactly three unique Candidates")
        for value in self.candidate_ids:
            _candidate_id(value)
        candidate_set = set(self.candidate_ids)
        if set(self.randomized_order) != candidate_set or len(self.randomized_order) != 3:
            raise ValidationError("randomized_order must cover the exact Candidate set once")

        label_ids = [candidate_id for candidate_id, _label in self.blind_labels]
        labels = [label for _candidate_id_value, label in self.blind_labels]
        if set(label_ids) != candidate_set or len(label_ids) != len(set(label_ids)):
            raise ValidationError("blind labels must cover the exact Candidate set")
        if len(labels) != len(set(labels)) or any(not label.strip() for label in labels):
            raise ValidationError("blind display labels must be unique non-empty strings")

        hash_ids = [item.candidate_id for item in self.candidate_hashes]
        judgment_ids = [item.candidate_id for item in self.candidate_judgments]
        if set(hash_ids) != candidate_set or len(hash_ids) != len(set(hash_ids)):
            raise ValidationError("Candidate hashes must cover the exact review Candidate set")
        if set(judgment_ids) != candidate_set or len(judgment_ids) != len(set(judgment_ids)):
            raise ValidationError("human judgements must cover the exact review Candidate set")
        no_ops = [item for item in self.candidate_hashes if item.candidate_type is CandidateType.NO_OP]
        if len(no_ops) != 1:
            raise ValidationError("Phase 2-H.1 review requires exactly one NO_OP")
        no_op_id = no_ops[0].candidate_id
        by_judgment = {item.candidate_id: item for item in self.candidate_judgments}
        no_op_judgment = by_judgment[no_op_id]
        if (
            no_op_judgment.overall is not HumanJudgment.POSITIVE
            or no_op_judgment.preserved_existing_output is not True
            or no_op_judgment.phoneme_correction_claim != "NONE"
        ):
            raise ValidationError("human-positive NO_OP must only claim preserved acceptable output")
        positive = [item for item in self.candidate_judgments if item.overall is HumanJudgment.POSITIVE]
        negative = [
            item
            for item in self.candidate_judgments
            if item.overall is HumanJudgment.NEGATIVE_NO_CLEAR_IMPROVEMENT
        ]
        if len(positive) != 2 or len(negative) != 1:
            raise ValidationError("this preliminary review requires two positive and one negative judgement")
        if self.chosen_candidate_id not in candidate_set:
            raise ValidationError("chosen Candidate is outside the review Candidate set")
        if by_judgment[self.chosen_candidate_id].overall is not HumanJudgment.POSITIVE:
            raise ValidationError("chosen preliminary preference must be human-positive")
        if next(item for item in self.candidate_hashes if item.candidate_id == self.chosen_candidate_id).candidate_type is CandidateType.NO_OP:
            raise ValidationError("this review's smoothness preference must identify the generated Candidate")
        if not any(
            item.preferred_candidate_id == self.chosen_candidate_id
            and item.other_candidate_id == no_op_id
            and item.criterion is self.chosen_criterion
            for item in self.pairwise_preferences
        ):
            raise ValidationError("chosen preference must include an explicit Candidate-vs-NO_OP comparison")
        for item in self.pairwise_preferences:
            if item.preferred_candidate_id not in candidate_set or item.other_candidate_id not in candidate_set:
                raise ValidationError("pairwise preference references an unknown Candidate")

        input_roles = [item.role for item in self.input_asset_hashes]
        if set(input_roles) != {
            "ORIGINAL_SOURCE_FILE",
            "CURRENT_CORRUPTED_FILE",
            "CURRENT_CORRUPTED_CANONICAL_PCM_WAV",
        } or len(input_roles) != len(set(input_roles)):
            raise ValidationError("HumanReview requires the exact three input hash bindings")
        _sha256(self.phase2h_run_record_sha256, "Phase 2-H run record SHA-256")
        for note in self.notes:
            _nonempty(note, "HumanReview note")

    @property
    def candidate_hash_map(self) -> dict[str, str]:
        return {item.candidate_id: item.full_preview_pcm_sha256 for item in self.candidate_hashes}

    @property
    def input_hash_map(self) -> dict[str, str]:
        return {item.role: item.sha256 for item in self.input_asset_hashes}

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "review_id": self.review_id,
            "fixture_id": self.fixture_id,
            "comparison_mode": self.comparison_mode,
            "reported_label_space": self.reported_label_space,
            "blind_binding_status": self.blind_binding_status,
            "question_version": self.question_version,
            "question": self.question,
            "reviewer_pseudonym": self.reviewer_pseudonym,
            "reviewer_scope": self.reviewer_scope,
            "candidate_ids": list(self.candidate_ids),
            "randomized_order": list(self.randomized_order),
            "blind_labels": [
                {"candidate_id": candidate_id, "display_label": label}
                for candidate_id, label in self.blind_labels
            ],
            "chosen_candidate": {
                "candidate_id": self.chosen_candidate_id,
                "criterion": self.chosen_criterion.value,
                "semantics": self.chosen_candidate_semantics,
                "lifecycle_selection": False,
                "adoption_authority": "NONE",
            },
            "candidate_judgments": [item.to_dict() for item in self.candidate_judgments],
            "pairwise_preferences": [item.to_dict() for item in self.pairwise_preferences],
            "input_asset_hashes": [item.to_dict() for item in self.input_asset_hashes],
            "candidate_hashes": [item.to_dict() for item in self.candidate_hashes],
            "phase2h_run_record_sha256": self.phase2h_run_record_sha256,
            "review_version": self.review_version,
            "review_status": self.review_status,
            "finalized": self.finalized,
            "automatic_adoption_permitted": self.automatic_adoption_permitted,
            "adoption_authority": self.adoption_authority,
            "append_protocol": self.append_protocol,
            "supersedes_review_id": self.supersedes_review_id,
            "created_at": self.created_at,
            "notes": list(self.notes),
        }

    @property
    def record_sha256(self) -> str:
        return quality_payload_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "record_sha256": self.record_sha256}


@dataclass(frozen=True, slots=True)
class PreliminaryHumanReviewLedger:
    """Small immutable append protocol for local/multi-review accumulation."""

    reviews: tuple[PreliminaryHumanReview, ...] = ()

    def __post_init__(self) -> None:
        ids = [item.review_id for item in self.reviews]
        if len(ids) != len(set(ids)):
            raise ConflictError("finalized HumanReview ID is duplicated")
        versions: set[tuple[str, str, int]] = set()
        by_id: dict[str, PreliminaryHumanReview] = {}
        for review in self.reviews:
            key = (review.fixture_id, review.reviewer_pseudonym, review.review_version)
            if key in versions:
                raise ConflictError("reviewer version is duplicated")
            versions.add(key)
            if review.supersedes_review_id is not None:
                prior = by_id.get(review.supersedes_review_id)
                if (
                    prior is None
                    or prior.fixture_id != review.fixture_id
                    or prior.reviewer_pseudonym != review.reviewer_pseudonym
                    or review.review_version != prior.review_version + 1
                ):
                    raise ConflictError("future HumanReview supersession chain is invalid")
            elif any(
                item.fixture_id == review.fixture_id
                and item.reviewer_pseudonym == review.reviewer_pseudonym
                for item in by_id.values()
            ):
                raise ConflictError("repeat reviewer must append an explicit next revision")
            by_id[review.review_id] = review

    def append(self, review: PreliminaryHumanReview) -> "PreliminaryHumanReviewLedger":
        if any(item.review_id == review.review_id for item in self.reviews):
            raise ConflictError("finalized HumanReview cannot be overwritten")
        return PreliminaryHumanReviewLedger((*self.reviews, review))


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    reference_id: str
    record_sha256: str
    digest_field: str = "record_sha256"

    def __post_init__(self) -> None:
        _identifier(self.reference_id, "evidence reference_id")
        _sha256(self.record_sha256, "evidence record SHA-256")
        if self.digest_field not in {"record_sha256", "evidence_sha256"}:
            raise ValidationError("unsupported evidence digest field")

    @classmethod
    def bind(
        cls,
        reference_id: str,
        record: Mapping[str, object],
        *,
        digest_field: str = "record_sha256",
    ) -> "EvidenceReference":
        return cls(reference_id, canonical_record_sha256(record, digest_field), digest_field)

    def verify(self, record: Mapping[str, object]) -> None:
        if canonical_record_sha256(record, self.digest_field) != self.record_sha256:
            raise ValidationError("referenced evidence is stale")

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_id": self.reference_id,
            "record_sha256": self.record_sha256,
            "digest_field": self.digest_field,
        }


@dataclass(frozen=True, slots=True)
class CandidateCaseOutcome:
    candidate_id: str
    candidate_type: CandidateType
    full_preview_pcm_sha256: str
    outcome_states: tuple[str, ...]

    def __post_init__(self) -> None:
        _candidate_id(self.candidate_id)
        _sha256(self.full_preview_pcm_sha256, "case Candidate SHA-256")
        if not self.outcome_states or len(self.outcome_states) != len(set(self.outcome_states)):
            raise ValidationError("Candidate outcome states must be unique and non-empty")
        allowed = {
            "TECHNICALLY_VALID",
            "HUMAN_POSITIVE",
            "HUMAN_NEGATIVE",
            "OBJECTIVELY_UNCALIBRATED",
            "NOT_EVALUATED",
            "NOT_ADOPTED",
            "NO_OP",
        }
        if any(value not in allowed for value in self.outcome_states):
            raise ValidationError("unsupported Candidate outcome state")
        required = {"TECHNICALLY_VALID", "OBJECTIVELY_UNCALIBRATED", "NOT_ADOPTED"}
        if not required.issubset(self.outcome_states):
            raise ValidationError("Candidate outcome omits a required fail-closed state")
        if "HUMAN_POSITIVE" in self.outcome_states and "HUMAN_NEGATIVE" in self.outcome_states:
            raise ValidationError("Candidate cannot be both human-positive and human-negative")
        if self.candidate_type is CandidateType.NO_OP:
            if "NO_OP" not in self.outcome_states or "HUMAN_POSITIVE" not in self.outcome_states:
                raise ValidationError("NO_OP outcome must remain human-positive in this case")
        elif "NO_OP" in self.outcome_states:
            raise ValidationError("generated Candidate cannot carry NO_OP outcome")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_type": self.candidate_type.value,
            "full_preview_pcm_sha256": self.full_preview_pcm_sha256,
            "outcome_states": list(self.outcome_states),
        }


@dataclass(frozen=True, slots=True)
class ExperimentalRankingEntry:
    candidate_id: str
    candidate_type: CandidateType
    full_preview_pcm_sha256: str
    hard_gate_eligible: bool
    ranking_eligible: bool
    evidence_completeness: EvidenceCompleteness
    score: None = None
    score_status: str = "NOT_EVALUATED_UNCALIBRATED"
    human_review_affects_score: bool = False

    def __post_init__(self) -> None:
        _candidate_id(self.candidate_id)
        _sha256(self.full_preview_pcm_sha256, "ranking Candidate SHA-256")
        if not isinstance(self.hard_gate_eligible, bool) or not isinstance(self.ranking_eligible, bool):
            raise ValidationError("ranking eligibility fields must be boolean")
        if self.score is not None or self.score_status != "NOT_EVALUATED_UNCALIBRATED":
            raise ValidationError("Phase 2-H.1 experimental score must remain null and uncalibrated")
        if self.human_review_affects_score is not False:
            raise ValidationError("single HumanReview cannot alter the experimental score")
        if self.ranking_eligible and not self.hard_gate_eligible:
            raise ValidationError("hard-ineligible Candidate cannot be ranking eligible")
        if self.candidate_type is CandidateType.NO_OP:
            if not self.ranking_eligible or self.evidence_completeness is not EvidenceCompleteness.NO_OP_BASELINE_COMPLETE:
                raise ValidationError("NO_OP must remain an eligible complete baseline")
        elif self.ranking_eligible or self.evidence_completeness is not EvidenceCompleteness.EVIDENCE_INCOMPLETE:
            raise ValidationError("generated Phase 2-H.1 Candidates remain evidence-incomplete and ineligible")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_type": self.candidate_type.value,
            "full_preview_pcm_sha256": self.full_preview_pcm_sha256,
            "score": self.score,
            "score_status": self.score_status,
            "hard_gate_eligible": self.hard_gate_eligible,
            "ranking_eligible": self.ranking_eligible,
            "evidence_completeness": self.evidence_completeness.value,
            "human_review_affects_score": self.human_review_affects_score,
        }


@dataclass(frozen=True, slots=True)
class FirstRealCase:
    case_id: str
    fixture_id: str
    recording_id: str
    source_file_sha256: str
    corrupted_file_sha256: str
    candidate_outcomes: tuple[CandidateCaseOutcome, ...]
    experimental_ranking: tuple[ExperimentalRankingEntry, ...]
    source_receipt: EvidenceReference
    phase2h_run: EvidenceReference
    human_review: EvidenceReference
    forensics_report: EvidenceReference
    ranking_result: EvidenceReference
    span_evidence: EvidenceReference
    created_at: str
    schema_version: str = FIRST_REAL_CASE_SCHEMA_VERSION
    technical_success: str = "CONFIRMED"
    acoustic_success: str = "UNCONFIRMED"
    human_success: str = "CONFIRMED"
    human_success_scope: str = "SINGLE_REVIEWER_PRELIMINARY_SMOOTHNESS_PREFERENCE"
    repair_success: str = "UNCONFIRMED"
    calibration_status: str = "UNCALIBRATED"
    clean_target_audio: str = "NOT_PROVIDED"
    ranking_status: str = "UNCALIBRATED_EXPERIMENTAL"
    selected_candidate_id: None = None
    automatic_adoption_permitted: bool = False
    threshold_fitting: str = "NOT_EXECUTED"
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "DENIED"
    network_isolation: str = "PARTIAL_BLOCKED"
    phase_2a10_blocker: str = "PHASE_2A10_BLOCKER_NETWORK_ISOLATION"

    def __post_init__(self) -> None:
        for value, name in (
            (self.case_id, "case_id"),
            (self.fixture_id, "fixture_id"),
            (self.recording_id, "recording_id"),
        ):
            _identifier(value, name)
        _sha256(self.source_file_sha256, "Original Source file SHA-256")
        _sha256(self.corrupted_file_sha256, "Current Corrupted file SHA-256")
        _timestamp(self.created_at, "FirstRealCase created_at")
        if self.schema_version != FIRST_REAL_CASE_SCHEMA_VERSION:
            raise ValidationError("unsupported FirstRealCase schema version")
        constants = {
            "technical_success": (self.technical_success, "CONFIRMED"),
            "acoustic_success": (self.acoustic_success, "UNCONFIRMED"),
            "human_success": (self.human_success, "CONFIRMED"),
            "human_success_scope": (
                self.human_success_scope,
                "SINGLE_REVIEWER_PRELIMINARY_SMOOTHNESS_PREFERENCE",
            ),
            "repair_success": (self.repair_success, "UNCONFIRMED"),
            "calibration_status": (self.calibration_status, "UNCALIBRATED"),
            "clean_target_audio": (self.clean_target_audio, "NOT_PROVIDED"),
            "ranking_status": (self.ranking_status, "UNCALIBRATED_EXPERIMENTAL"),
            "threshold_fitting": (self.threshold_fitting, "NOT_EXECUTED"),
            "load_authority": (self.load_authority, "DENIED"),
            "network_isolation": (self.network_isolation, "PARTIAL_BLOCKED"),
            "phase_2a10_blocker": (
                self.phase_2a10_blocker,
                "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
            ),
        }
        for field_name, (actual, expected) in constants.items():
            if actual != expected:
                raise ValidationError(f"{field_name} cannot be promoted in Phase 2-H.1")
        if (
            self.selected_candidate_id is not None
            or self.automatic_adoption_permitted is not False
            or self.checkpoint_loading_permitted is not False
            or self.production_approved is not False
        ):
            raise ValidationError("FirstRealCase production/adoption gates must remain closed")

        outcome_ids = [item.candidate_id for item in self.candidate_outcomes]
        ranking_ids = [item.candidate_id for item in self.experimental_ranking]
        if len(outcome_ids) != 3 or len(set(outcome_ids)) != 3 or set(outcome_ids) != set(ranking_ids):
            raise ValidationError("FirstRealCase requires the same exact three Candidates everywhere")
        outcome_hashes = {item.candidate_id: item.full_preview_pcm_sha256 for item in self.candidate_outcomes}
        ranking_hashes = {item.candidate_id: item.full_preview_pcm_sha256 for item in self.experimental_ranking}
        if outcome_hashes != ranking_hashes:
            raise ValidationError("FirstRealCase Candidate/ranking hashes are stale or mismatched")
        no_ops = [item for item in self.candidate_outcomes if item.candidate_type is CandidateType.NO_OP]
        if len(no_ops) != 1:
            raise ValidationError("FirstRealCase requires exactly one NO_OP")

    @classmethod
    def from_review(
        cls,
        *,
        case_id: str,
        recording_id: str,
        review: PreliminaryHumanReview,
        source_receipt: EvidenceReference,
        phase2h_run: EvidenceReference,
        forensics_report: EvidenceReference,
        ranking_result: EvidenceReference,
        span_evidence: EvidenceReference,
        created_at: str,
    ) -> "FirstRealCase":
        bindings = {item.candidate_id: item for item in review.candidate_hashes}
        judgments = {item.candidate_id: item for item in review.candidate_judgments}
        outcomes: list[CandidateCaseOutcome] = []
        ranking: list[ExperimentalRankingEntry] = []
        for candidate_id in review.candidate_ids:
            binding = bindings[candidate_id]
            judgment = judgments[candidate_id]
            states = [
                "TECHNICALLY_VALID",
                "HUMAN_POSITIVE"
                if judgment.overall is HumanJudgment.POSITIVE
                else "HUMAN_NEGATIVE",
                "OBJECTIVELY_UNCALIBRATED",
                "NOT_ADOPTED",
            ]
            if binding.candidate_type is CandidateType.NO_OP:
                states.append("NO_OP")
            outcomes.append(
                CandidateCaseOutcome(
                    candidate_id,
                    binding.candidate_type,
                    binding.full_preview_pcm_sha256,
                    tuple(states),
                )
            )
            no_op = binding.candidate_type is CandidateType.NO_OP
            ranking.append(
                ExperimentalRankingEntry(
                    candidate_id,
                    binding.candidate_type,
                    binding.full_preview_pcm_sha256,
                    no_op,
                    no_op,
                    EvidenceCompleteness.NO_OP_BASELINE_COMPLETE
                    if no_op
                    else EvidenceCompleteness.EVIDENCE_INCOMPLETE,
                )
            )
        inputs = review.input_hash_map
        return cls(
            case_id,
            review.fixture_id,
            recording_id,
            inputs["ORIGINAL_SOURCE_FILE"],
            inputs["CURRENT_CORRUPTED_FILE"],
            tuple(outcomes),
            tuple(ranking),
            source_receipt,
            phase2h_run,
            EvidenceReference(review.review_id, review.record_sha256),
            forensics_report,
            ranking_result,
            span_evidence,
            created_at,
        )

    @property
    def candidate_hash_map(self) -> dict[str, str]:
        return {item.candidate_id: item.full_preview_pcm_sha256 for item in self.candidate_outcomes}

    def verify_semantic_bindings(
        self,
        *,
        review: PreliminaryHumanReview,
        source_receipt_record: Mapping[str, object],
        phase2h_run_record: Mapping[str, object],
        forensics_report_record: Mapping[str, object],
        ranking_result_record: Mapping[str, object],
        span_evidence_record: Mapping[str, object],
    ) -> None:
        """Reject stale records even when their outer JSON remains well-formed."""

        if review.review_id != self.human_review.reference_id or review.record_sha256 != self.human_review.record_sha256:
            raise ValidationError("FirstRealCase references a stale HumanReview")
        if review.candidate_hash_map != self.candidate_hash_map:
            raise ValidationError("FirstRealCase/HumanReview Candidate hashes differ")
        inputs = review.input_hash_map
        if (
            inputs["ORIGINAL_SOURCE_FILE"] != self.source_file_sha256
            or inputs["CURRENT_CORRUPTED_FILE"] != self.corrupted_file_sha256
        ):
            raise ValidationError("FirstRealCase/HumanReview source hashes differ")
        for reference, record in (
            (self.source_receipt, source_receipt_record),
            (self.phase2h_run, phase2h_run_record),
            (self.forensics_report, forensics_report_record),
            (self.ranking_result, ranking_result_record),
            (self.span_evidence, span_evidence_record),
        ):
            reference.verify(record)
        self._verify_source_hashes(source_receipt_record)
        for record in (phase2h_run_record, forensics_report_record, ranking_result_record):
            observed = self._candidate_hashes_from_record(record)
            if observed is not None and observed != self.candidate_hash_map:
                raise ValidationError("referenced evidence contains stale Candidate hashes")

    def _verify_source_hashes(self, record: Mapping[str, object]) -> None:
        original: object | None = None
        corrupted: object | None = None
        assets = record.get("authorized_assets")
        if isinstance(assets, Mapping):
            original = assets.get("original_source_file_sha256")
            corrupted = assets.get("current_corrupted_file_sha256")
        listed = record.get("assets")
        if isinstance(listed, Sequence) and not isinstance(listed, (str, bytes, bytearray)):
            for raw in listed:
                if not isinstance(raw, Mapping):
                    continue
                if raw.get("role") == "ORIGINAL_SOURCE":
                    original = raw.get("file_sha256")
                elif raw.get("role") == "CURRENT_CORRUPTED":
                    corrupted = raw.get("file_sha256")
        if original is not None or corrupted is not None:
            if original != self.source_file_sha256 or corrupted != self.corrupted_file_sha256:
                raise ValidationError("source receipt asset hashes are stale")

    @staticmethod
    def _candidate_hashes_from_record(record: Mapping[str, object]) -> dict[str, str] | None:
        raw_candidates = record.get("candidates")
        if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes, bytearray)):
            return None
        result: dict[str, str] = {}
        for raw in raw_candidates:
            if not isinstance(raw, Mapping):
                return None
            candidate_id = raw.get("candidate_id")
            digest = raw.get("full_preview_pcm_sha256")
            if digest is None:
                digest = raw.get("candidate_pcm_sha256")
            if digest is None:
                digest = raw.get("preview_pcm_sha256")
            if not isinstance(candidate_id, str) or not isinstance(digest, str):
                return None
            if candidate_id in result:
                raise ValidationError("referenced evidence duplicates a Candidate")
            result[candidate_id] = digest
        return result or None

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "fixture_id": self.fixture_id,
            "recording_id": self.recording_id,
            "source_file_sha256": self.source_file_sha256,
            "corrupted_file_sha256": self.corrupted_file_sha256,
            "candidate_outcomes": [item.to_dict() for item in self.candidate_outcomes],
            "experimental_ranking": {
                "status": self.ranking_status,
                "weight_profile_status": "EXPERIMENTAL",
                "calibration_status": "UNCALIBRATED",
                "selected_candidate_id": self.selected_candidate_id,
                "human_review_affects_score": False,
                "automatic_adoption_permitted": self.automatic_adoption_permitted,
                "candidates": [item.to_dict() for item in self.experimental_ranking],
            },
            "evidence_references": {
                "source_receipt": self.source_receipt.to_dict(),
                "phase2h_run": self.phase2h_run.to_dict(),
                "human_review": self.human_review.to_dict(),
                "forensics_report": self.forensics_report.to_dict(),
                "ranking_result": self.ranking_result.to_dict(),
                "span_evidence": self.span_evidence.to_dict(),
            },
            "success_status": {
                "technical_success": self.technical_success,
                "acoustic_success": self.acoustic_success,
                "human_success": self.human_success,
                "human_success_scope": self.human_success_scope,
                "repair_success": self.repair_success,
            },
            "calibration_status": self.calibration_status,
            "clean_target_audio": self.clean_target_audio,
            "threshold_fitting": self.threshold_fitting,
            "multi_review": {
                "status": "PREPARED_NOT_AGGREGATED",
                "observation_count": 1,
                "aggregation_policy_status": "UNDEFINED_PENDING",
                "future_review_policy": "APPEND_NEW_IMMUTABLE_REVIEW_AND_SUPERSEDING_CASE_RECORD",
            },
            "security": {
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
                "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
                "production_approved": self.production_approved,
                "load_authority": self.load_authority,
                "network_isolation": self.network_isolation,
                "phase_2a10_blocker": self.phase_2a10_blocker,
            },
            "created_at": self.created_at,
        }

    @property
    def record_sha256(self) -> str:
        return quality_payload_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "record_sha256": self.record_sha256}


__all__ = [
    "AxisJudgment",
    "CandidateCaseOutcome",
    "CandidateHash",
    "CandidateHumanJudgment",
    "CandidateType",
    "EvidenceCompleteness",
    "EvidenceReference",
    "ExperimentalRankingEntry",
    "FirstRealCase",
    "FIRST_REAL_CASE_SCHEMA_VERSION",
    "HUMAN_REVIEW_QUESTION",
    "HUMAN_REVIEW_QUESTION_VERSION",
    "HumanJudgment",
    "InputAssetHash",
    "PairwisePreference",
    "PreliminaryHumanReview",
    "PreliminaryHumanReviewLedger",
    "ReviewCriterion",
    "canonical_record_sha256",
]
