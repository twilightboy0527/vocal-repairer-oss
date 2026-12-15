"""Model-free real-fixture evaluator qualification and benchmark records.

Raw F0/Boundary observations remain authoritative in ``EvaluatorEvidence``.
The records in this module only bind those evidence hashes to a qualified
private fixture, finalized human annotation, dataset split, and code/runtime
identity.  No model or checkpoint is loaded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
import math
import re
from typing import Sequence

from .audio import PCM16Audio
from .calibration import CalibrationSplit
from .domain import RepairSpans, SampleSpan
from .errors import ConflictError, ValidationError
from .evaluators import (
    AcousticBoundaryEvaluator,
    EvaluationContext,
    EvaluatorResult,
    ModelFreeF0Evaluator,
)
from .fixture_admission import (
    AnnotationAgreementRecord,
    CanonicalFixturePcmReceipt,
    FinalizedFixtureAnnotation,
    FixtureAdmissionRecord,
    FixtureAdmissionStatus,
)
from .quality import CalibrationStatus, EvaluatorEvidence, EvaluatorEvidenceStatus, pcm_sha256
from .qualification import PHASE2E_QUALIFICATION_REGISTRY
from .real_fixtures import FixtureQualificationReceipt


BOUNDARY_ANNOTATION_COMPARISON_SCHEMA_VERSION = (
    "vocal-repairer.boundary-annotation-comparison/1.0"
)
REAL_FIXTURE_BENCHMARK_SCHEMA_VERSION = "vocal-repairer.real-fixture-benchmark/1.0"
REAL_FIXTURE_EVALUATION_CONTRACT_VERSION = "vocal-repairer.real-fixture-evaluation/1.0.0"

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_F0_REQUIRED_OBSERVATIONS = frozenset(
    {
        "target_f0",
        "candidate_f0",
        "target_vuv",
        "candidate_vuv",
        "voiced_mask",
        "f0_error",
        "contour_similarity",
        "confidence",
        "invalid_frame_count",
        "vuv_mismatch_rate",
    }
)
_BOUNDARY_REQUIRED_OBSERVATIONS = frozenset(
    {
        "waveform_transition_residual",
        "rms_transition_residual",
        "anchor_rms_error",
        "confidence",
    }
)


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
        raise ValidationError("real benchmark payload is not canonical JSON") from exc
    return sha256(payload).hexdigest().upper()


def _nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string")


def _sha(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _timestamp(value: str, field: str) -> None:
    _nonempty(value, field)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} must include a timezone")


def _evidence_observations(evidence: EvaluatorEvidence, required: frozenset[str]) -> None:
    if evidence.status is not EvaluatorEvidenceStatus.MEASURED:
        raise ValidationError("real benchmark requires MEASURED evaluator evidence")
    if evidence.calibration_status is not CalibrationStatus.UNCALIBRATED:
        raise ValidationError("raw real-fixture evidence must remain UNCALIBRATED")
    observed = {item.name for item in evidence.observations}
    missing = required - observed
    if missing:
        raise ValidationError(
            "real-fixture evidence is missing required observations: "
            + ", ".join(sorted(missing))
        )


def phase2f_real_evaluation_contract() -> dict[str, object]:
    f0 = ModelFreeF0Evaluator().descriptor
    boundary = AcousticBoundaryEvaluator().descriptor
    f0_profile = PHASE2E_QUALIFICATION_REGISTRY.profile_for(f0)
    boundary_profile = PHASE2E_QUALIFICATION_REGISTRY.profile_for(boundary)
    body = {
        "contract_version": REAL_FIXTURE_EVALUATION_CONTRACT_VERSION,
        "qualification_registry_sha256": PHASE2E_QUALIFICATION_REGISTRY.registry_sha256,
        "profiles": {
            f0.evaluator_id: f0_profile.profile_sha256,
            boundary.evaluator_id: boundary_profile.profile_sha256,
        },
        "required_observations": {
            f0.evaluator_id: sorted(_F0_REQUIRED_OBSERVATIONS),
            boundary.evaluator_id: sorted(_BOUNDARY_REQUIRED_OBSERVATIONS),
        },
        "threshold_policy": "MEASURE_ONLY_UNCALIBRATED_NO_ACCEPTANCE_THRESHOLD",
    }
    return {**body, "contract_sha256": _canonical_sha256(body)}


class BoundaryComparisonStatus(StrEnum):
    MEASURED_UNCALIBRATED = "MEASURED_UNCALIBRATED"
    EVIDENCE_INCOMPLETE = "EVIDENCE_INCOMPLETE"


class BlendRelation(StrEnum):
    CONTAINS_ANNOTATED_CONTAMINATION = "CONTAINS_ANNOTATED_CONTAMINATION"
    PARTIAL_OVERLAP = "PARTIAL_OVERLAP"
    DISJOINT = "DISJOINT"


@dataclass(frozen=True, slots=True)
class BoundaryAnnotationComparison:
    comparison_id: str
    fixture_id: str
    candidate_id: str
    annotation_hash: str
    annotation_finalization_sha256: str
    boundary_evidence_hash: str
    input_hash: str
    output_hash: str
    semantic_start_error_samples: int
    semantic_end_error_samples: int
    contamination_start_error_samples: int | None
    contamination_end_error_samples: int | None
    left_anchor_edge_error_samples: int | None
    right_anchor_edge_error_samples: int | None
    blend_start_error_samples: int
    blend_end_error_samples: int
    blend_relation: BlendRelation
    measurement_coverage: float
    status: BoundaryComparisonStatus
    created_at: str
    schema_version: str = BOUNDARY_ANNOTATION_COMPARISON_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.comparison_id, "boundary comparison_id"),
            (self.fixture_id, "boundary fixture_id"),
            (self.candidate_id, "boundary candidate_id"),
        ):
            _nonempty(value, field)
        for value, field in (
            (self.annotation_hash, "boundary annotation hash"),
            (self.annotation_finalization_sha256, "annotation finalization SHA-256"),
            (self.boundary_evidence_hash, "boundary evidence hash"),
            (self.input_hash, "boundary input hash"),
            (self.output_hash, "boundary output hash"),
        ):
            _sha(value, field)
        if self.schema_version != BOUNDARY_ANNOTATION_COMPARISON_SCHEMA_VERSION:
            raise ValidationError("boundary annotation comparison schema is unsupported")
        _timestamp(self.created_at, "boundary comparison created_at")
        values = (
            self.semantic_start_error_samples,
            self.semantic_end_error_samples,
            self.contamination_start_error_samples,
            self.contamination_end_error_samples,
            self.left_anchor_edge_error_samples,
            self.right_anchor_edge_error_samples,
            self.blend_start_error_samples,
            self.blend_end_error_samples,
        )
        if any(
            value is not None
            and (not isinstance(value, int) or isinstance(value, bool) or value < 0)
            for value in values
        ):
            raise ValidationError("boundary annotation errors must be non-negative samples")
        if not isinstance(self.measurement_coverage, (int, float)) or isinstance(self.measurement_coverage, bool):
            raise ValidationError("boundary measurement coverage must be numeric")
        if not math.isfinite(self.measurement_coverage) or not 0.0 <= self.measurement_coverage <= 1.0:
            raise ValidationError("boundary measurement coverage must be between zero and one")
        optional = values[2:6]
        if self.status is BoundaryComparisonStatus.MEASURED_UNCALIBRATED and any(
            value is None for value in optional
        ):
            raise ValidationError("complete boundary comparison lacks candidate annotation spans")
        if self.status is BoundaryComparisonStatus.EVIDENCE_INCOMPLETE and all(
            value is not None for value in optional
        ):
            raise ValidationError("complete boundary comparison cannot be labeled incomplete")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "comparison_id": self.comparison_id,
            "fixture_id": self.fixture_id,
            "candidate_id": self.candidate_id,
            "annotation_hash": self.annotation_hash,
            "annotation_finalization_sha256": self.annotation_finalization_sha256,
            "boundary_evidence_hash": self.boundary_evidence_hash,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "errors_samples": {
                "semantic_start": self.semantic_start_error_samples,
                "semantic_end": self.semantic_end_error_samples,
                "contamination_start": self.contamination_start_error_samples,
                "contamination_end": self.contamination_end_error_samples,
                "left_anchor_edge": self.left_anchor_edge_error_samples,
                "right_anchor_edge": self.right_anchor_edge_error_samples,
                "blend_start": self.blend_start_error_samples,
                "blend_end": self.blend_end_error_samples,
            },
            "blend_relation": self.blend_relation.value,
            "measurement_coverage": self.measurement_coverage,
            "status": self.status.value,
            "calibration_status": "UNCALIBRATED",
            "threshold_version": None,
            "created_at": self.created_at,
        }

    @property
    def comparison_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "comparison_sha256": self.comparison_sha256}


@dataclass(frozen=True, slots=True)
class RealFixtureEvaluationRequest:
    request_id: str
    fixture_receipt: FixtureQualificationReceipt
    canonical_pcm_receipt: CanonicalFixturePcmReceipt
    admission_record: FixtureAdmissionRecord
    annotation: FinalizedFixtureAnnotation
    source: PCM16Audio
    target: PCM16Audio
    candidate: PCM16Audio
    candidate_id: str
    execution_id: str
    source_artifact_id: str
    target_artifact_id: str
    candidate_artifact_id: str
    candidate_spans: RepairSpans
    candidate_coarse_phone_span: SampleSpan | None
    candidate_contamination_span: SampleSpan | None
    candidate_left_anchor: SampleSpan | None
    candidate_right_anchor: SampleSpan | None
    threshold_profile_version: str
    created_at: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.request_id, "real evaluation request_id"),
            (self.candidate_id, "real evaluation candidate_id"),
            (self.execution_id, "real evaluation execution_id"),
            (self.source_artifact_id, "real evaluation source_artifact_id"),
            (self.target_artifact_id, "real evaluation target_artifact_id"),
            (self.candidate_artifact_id, "real evaluation candidate_artifact_id"),
            (self.threshold_profile_version, "real evaluation threshold profile"),
        ):
            _nonempty(value, field)
        _timestamp(self.created_at, "real evaluation created_at")
        if self.admission_record.status is not FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION:
            raise ValidationError("real evaluation requires QUALIFIED_FOR_EVALUATION admission")
        if not self.admission_record.evaluation_permitted:
            raise ValidationError("real evaluation admission is not evaluation-permitted")
        if (
            self.fixture_receipt.receipt_sha256 != self.admission_record.fixture_receipt_sha256
            or self.fixture_receipt.content_identity_sha256 != self.admission_record.fixture_identity_sha256
            or self.canonical_pcm_receipt.identity_sha256
            != self.admission_record.canonical_pcm_identity_sha256
            or self.annotation.annotation.annotation_hash not in self.admission_record.annotation_hashes
            or self.annotation.finalization_sha256
            not in self.admission_record.annotation_finalization_hashes
        ):
            raise ValidationError("real evaluation request differs from finalized fixture admission")
        self.annotation.validate_against(self.fixture_receipt, self.canonical_pcm_receipt)
        if not all(isinstance(item, PCM16Audio) for item in (self.source, self.target, self.candidate)):
            raise ValidationError("real evaluation requires decoded PCM16 audio")
        role_receipts = {item.role: item for item in self.canonical_pcm_receipt.audio}
        if pcm_sha256(self.source) != role_receipts["current_cover"].canonical_pcm_sha256:
            raise ValidationError("real evaluation source PCM differs from Current Cover receipt")
        if pcm_sha256(self.target) != role_receipts["original_vocal"].canonical_pcm_sha256:
            raise ValidationError("real evaluation target PCM differs from Original Vocal receipt")
        if (
            self.source.sample_rate != self.candidate.sample_rate
            or self.source.channels != self.candidate.channels
            or self.source.frame_count != self.candidate.frame_count
            or self.target.sample_rate != self.source.sample_rate
            or self.target.frame_count != self.source.frame_count
        ):
            raise ValidationError("real evaluation PCM timelines are not aligned")
        if self.candidate_spans.render_span.end_sample > self.source.frame_count:
            raise ValidationError("real evaluation render span exceeds the PCM timeline")
        for name, span in (
            ("candidate_coarse_phone_span", self.candidate_coarse_phone_span),
            ("candidate_contamination_span", self.candidate_contamination_span),
        ):
            if span is not None and not self.candidate_spans.render_span.contains(span):
                raise ValidationError(f"{name} must be inside candidate render_span")
        if (
            self.candidate_coarse_phone_span is not None
            and self.candidate_contamination_span is not None
            and not self.candidate_contamination_span.contains(self.candidate_coarse_phone_span)
        ):
            raise ValidationError("candidate contamination span must contain candidate coarse phone span")
        if self.candidate_left_anchor is not None and (
            self.candidate_left_anchor.end_sample > self.candidate_spans.blend_span.start_sample
            or self.candidate_left_anchor.end_sample > self.source.frame_count
        ):
            raise ValidationError("candidate left anchor overlaps blend span or exceeds timeline")
        if self.candidate_right_anchor is not None and (
            self.candidate_right_anchor.start_sample < self.candidate_spans.blend_span.end_sample
            or self.candidate_right_anchor.end_sample > self.source.frame_count
        ):
            raise ValidationError("candidate right anchor overlaps blend span or exceeds timeline")

    @property
    def source_hash(self) -> str:
        return pcm_sha256(self.source)

    @property
    def target_hash(self) -> str:
        return pcm_sha256(self.target)

    @property
    def candidate_hash(self) -> str:
        return pcm_sha256(self.candidate)

    def _body(self) -> dict[str, object]:
        optional_span = lambda value: None if value is None else value.to_dict()
        return {
            "request_id": self.request_id,
            "fixture_receipt_sha256": self.fixture_receipt.receipt_sha256,
            "canonical_pcm_identity_sha256": self.canonical_pcm_receipt.identity_sha256,
            "admission_record_sha256": self.admission_record.record_sha256,
            "annotation_finalization_sha256": self.annotation.finalization_sha256,
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "source_artifact_id": self.source_artifact_id,
            "target_artifact_id": self.target_artifact_id,
            "candidate_artifact_id": self.candidate_artifact_id,
            "source_hash": self.source_hash,
            "target_hash": self.target_hash,
            "candidate_hash": self.candidate_hash,
            "candidate_spans": self.candidate_spans.to_dict(),
            "candidate_coarse_phone_span": optional_span(self.candidate_coarse_phone_span),
            "candidate_contamination_span": optional_span(self.candidate_contamination_span),
            "candidate_left_anchor": optional_span(self.candidate_left_anchor),
            "candidate_right_anchor": optional_span(self.candidate_right_anchor),
            "threshold_profile_version": self.threshold_profile_version,
            "created_at": self.created_at,
            "evaluation_contract_sha256": phase2f_real_evaluation_contract()["contract_sha256"],
        }

    @property
    def request_sha256(self) -> str:
        return _canonical_sha256(self._body())


@dataclass(frozen=True, slots=True)
class RealFixtureEvaluationResult:
    request_sha256: str
    f0_result: EvaluatorResult
    boundary_result: EvaluatorResult
    boundary_comparison: BoundaryAnnotationComparison | None

    def __post_init__(self) -> None:
        _sha(self.request_sha256, "real evaluation request SHA-256")
        f0_evidence = self.f0_result.evidence
        boundary_evidence = self.boundary_result.evidence
        if f0_evidence is not None and f0_evidence.status is EvaluatorEvidenceStatus.MEASURED:
            _evidence_observations(f0_evidence, _F0_REQUIRED_OBSERVATIONS)
        if boundary_evidence is not None and boundary_evidence.status is EvaluatorEvidenceStatus.MEASURED:
            _evidence_observations(boundary_evidence, _BOUNDARY_REQUIRED_OBSERVATIONS)
            if self.boundary_comparison is None:
                raise ValidationError("measured boundary evidence requires human annotation comparison")
            if self.boundary_comparison.boundary_evidence_hash != boundary_evidence.evidence_hash:
                raise ValidationError("boundary comparison references stale evaluator evidence")
        elif self.boundary_comparison is not None:
            raise ValidationError("boundary comparison cannot exist without measured boundary evidence")

    @property
    def measured_evidence(self) -> tuple[EvaluatorEvidence, ...]:
        return tuple(
            result.evidence
            for result in (self.f0_result, self.boundary_result)
            if result.evidence is not None and result.evidence.status is EvaluatorEvidenceStatus.MEASURED
        )


def _compare_boundaries(
    request: RealFixtureEvaluationRequest,
    evidence: EvaluatorEvidence,
) -> BoundaryAnnotationComparison:
    _evidence_observations(evidence, _BOUNDARY_REQUIRED_OBSERVATIONS)
    human = request.annotation.annotation
    candidate = request.candidate_spans
    candidate_contamination = request.candidate_contamination_span
    candidate_left = request.candidate_left_anchor
    candidate_right = request.candidate_right_anchor
    if candidate.blend_span.contains(human.acoustic_contamination_span):
        relation = BlendRelation.CONTAINS_ANNOTATED_CONTAMINATION
    elif candidate.blend_span.overlaps(human.acoustic_contamination_span):
        relation = BlendRelation.PARTIAL_OVERLAP
    else:
        relation = BlendRelation.DISJOINT
    optional_values = (
        None
        if candidate_contamination is None
        else abs(candidate_contamination.start_sample - human.acoustic_contamination_span.start_sample),
        None
        if candidate_contamination is None
        else abs(candidate_contamination.end_sample - human.acoustic_contamination_span.end_sample),
        None
        if candidate_left is None
        else abs(candidate_left.end_sample - human.stable_left_anchor.end_sample),
        None
        if candidate_right is None
        else abs(candidate_right.start_sample - human.stable_right_anchor.start_sample),
    )
    coverage = (4 + sum(value is not None for value in optional_values)) / 8
    return BoundaryAnnotationComparison(
        comparison_id=f"{request.request_id}.boundary-human",
        fixture_id=request.fixture_receipt.fixture_id,
        candidate_id=request.candidate_id,
        annotation_hash=human.annotation_hash,
        annotation_finalization_sha256=request.annotation.finalization_sha256,
        boundary_evidence_hash=evidence.evidence_hash,
        input_hash=evidence.input_hash,
        output_hash=evidence.output_hash,
        semantic_start_error_samples=abs(
            candidate.semantic_span.start_sample - human.semantic_span.start_sample
        ),
        semantic_end_error_samples=abs(
            candidate.semantic_span.end_sample - human.semantic_span.end_sample
        ),
        contamination_start_error_samples=optional_values[0],
        contamination_end_error_samples=optional_values[1],
        left_anchor_edge_error_samples=optional_values[2],
        right_anchor_edge_error_samples=optional_values[3],
        blend_start_error_samples=abs(candidate.blend_span.start_sample - human.blend_span.start_sample),
        blend_end_error_samples=abs(candidate.blend_span.end_sample - human.blend_span.end_sample),
        blend_relation=relation,
        measurement_coverage=coverage,
        status=(
            BoundaryComparisonStatus.MEASURED_UNCALIBRATED
            if all(value is not None for value in optional_values)
            else BoundaryComparisonStatus.EVIDENCE_INCOMPLETE
        ),
        created_at=request.created_at,
    )


def evaluate_real_fixture(request: RealFixtureEvaluationRequest) -> RealFixtureEvaluationResult:
    """Run only existing in-process model-free F0 and Boundary evaluators."""

    context = EvaluationContext(
        candidate_id=request.candidate_id,
        execution_id=request.execution_id,
        source_artifact_id=request.source_artifact_id,
        candidate_artifact_id=request.candidate_artifact_id,
        source=request.source,
        candidate=request.candidate,
        spans=request.candidate_spans,
        threshold_profile_version=request.threshold_profile_version,
        target_artifact_id=request.target_artifact_id,
        target=request.target,
        coarse_phone_span=request.candidate_coarse_phone_span,
        acoustic_contamination_span=request.candidate_contamination_span,
        stable_left_anchor=request.candidate_left_anchor,
        stable_right_anchor=request.candidate_right_anchor,
        created_at=request.created_at,
    )
    f0_result = ModelFreeF0Evaluator().evaluate(context)
    boundary_result = AcousticBoundaryEvaluator().evaluate(context)
    comparison = None
    if (
        boundary_result.evidence is not None
        and boundary_result.evidence.status is EvaluatorEvidenceStatus.MEASURED
    ):
        comparison = _compare_boundaries(request, boundary_result.evidence)
    return RealFixtureEvaluationResult(
        request.request_sha256,
        f0_result,
        boundary_result,
        comparison,
    )


@dataclass(frozen=True, slots=True)
class RealFixtureBenchmarkRecord:
    benchmark_id: str
    benchmark_version: str
    fixture_id: str
    fixture_version: str
    fixture_admission_record_sha256: str
    fixture_receipt_sha256: str
    fixture_identity_sha256: str
    canonical_pcm_identity_sha256: str
    source_hash: str
    candidate_hashes: tuple[tuple[str, str], ...]
    evaluator_versions: tuple[tuple[str, str], ...]
    metric_versions: tuple[str, ...]
    evaluator_evidence_hashes: tuple[str, ...]
    qualification_registry_sha256: str
    qualification_profile_hashes: tuple[str, ...]
    evaluation_contract_sha256: str
    threshold_version: str
    annotation_id: str
    annotation_version: int
    annotation_hash: str
    annotation_finalization_sha256: str
    annotation_agreement_sha256: str | None
    boundary_comparison_sha256: str
    dataset_split: CalibrationSplit
    execution_id: str
    execution_version: str
    code_identity_sha256: str
    created_at: str
    schema_version: str = REAL_FIXTURE_BENCHMARK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.benchmark_id, "real benchmark_id"),
            (self.benchmark_version, "real benchmark_version"),
            (self.fixture_id, "real benchmark fixture_id"),
            (self.fixture_version, "real benchmark fixture_version"),
            (self.threshold_version, "real benchmark threshold_version"),
            (self.annotation_id, "real benchmark annotation_id"),
            (self.execution_id, "real benchmark execution_id"),
            (self.execution_version, "real benchmark execution_version"),
        ):
            _nonempty(value, field)
        if self.schema_version != REAL_FIXTURE_BENCHMARK_SCHEMA_VERSION:
            raise ValidationError("real fixture benchmark schema is unsupported")
        _timestamp(self.created_at, "real benchmark created_at")
        for value, field in (
            (self.fixture_admission_record_sha256, "admission record SHA-256"),
            (self.fixture_receipt_sha256, "fixture receipt SHA-256"),
            (self.fixture_identity_sha256, "fixture identity SHA-256"),
            (self.canonical_pcm_identity_sha256, "canonical PCM identity SHA-256"),
            (self.source_hash, "real benchmark source hash"),
            (self.qualification_registry_sha256, "qualification registry SHA-256"),
            (self.evaluation_contract_sha256, "evaluation contract SHA-256"),
            (self.annotation_hash, "annotation hash"),
            (self.annotation_finalization_sha256, "annotation finalization SHA-256"),
            (self.boundary_comparison_sha256, "boundary comparison SHA-256"),
            (self.code_identity_sha256, "code identity SHA-256"),
        ):
            _sha(value, field)
        if self.annotation_agreement_sha256 is not None:
            _sha(self.annotation_agreement_sha256, "annotation agreement SHA-256")
        if not isinstance(self.annotation_version, int) or isinstance(self.annotation_version, bool) or self.annotation_version < 1:
            raise ValidationError("real benchmark annotation_version must be positive")
        for values, field in (
            (self.candidate_hashes, "candidate hash"),
            (self.evaluator_versions, "evaluator version"),
        ):
            if not values or len({name for name, _value in values}) != len(values):
                raise ValidationError(f"real benchmark {field} entries must be non-empty and uniquely keyed")
        for _candidate, digest in self.candidate_hashes:
            _sha(digest, "candidate PCM SHA-256")
        for evaluator_id, evaluator_version in self.evaluator_versions:
            _nonempty(evaluator_id, "real benchmark evaluator_id")
            _nonempty(evaluator_version, "real benchmark evaluator_version")
        if not self.metric_versions or len(self.metric_versions) != len(set(self.metric_versions)):
            raise ValidationError("real benchmark metric versions must be non-empty and unique")
        if not self.evaluator_evidence_hashes or len(self.evaluator_evidence_hashes) != len(
            set(self.evaluator_evidence_hashes)
        ):
            raise ValidationError("real benchmark evidence hashes must be non-empty and unique")
        if not self.qualification_profile_hashes or len(self.qualification_profile_hashes) != len(
            set(self.qualification_profile_hashes)
        ):
            raise ValidationError("real benchmark profile hashes must be non-empty and unique")
        for digest in (*self.evaluator_evidence_hashes, *self.qualification_profile_hashes):
            _sha(digest, "real benchmark evidence/profile SHA-256")

    @classmethod
    def from_evaluation(
        cls,
        *,
        benchmark_id: str,
        benchmark_version: str,
        request: RealFixtureEvaluationRequest,
        evaluation: RealFixtureEvaluationResult,
        dataset_split: CalibrationSplit,
        execution_version: str,
        code_identity_sha256: str,
        annotation_agreement: AnnotationAgreementRecord | None = None,
    ) -> "RealFixtureBenchmarkRecord":
        if evaluation.request_sha256 != request.request_sha256:
            raise ValidationError("real benchmark evaluation request is stale")
        if evaluation.boundary_comparison is None:
            raise ValidationError("real benchmark requires measured human boundary comparison")
        if evaluation.boundary_comparison.status is not BoundaryComparisonStatus.MEASURED_UNCALIBRATED:
            raise ValidationError("real benchmark requires complete human boundary comparison")
        evidence = evaluation.measured_evidence
        if len(evidence) != 2:
            raise ValidationError("real benchmark requires measured F0 and Boundary evidence")
        by_id = {item.evaluator_id: item for item in evidence}
        f0 = ModelFreeF0Evaluator().descriptor
        boundary = AcousticBoundaryEvaluator().descriptor
        if set(by_id) != {f0.evaluator_id, boundary.evaluator_id}:
            raise ValidationError("real benchmark evaluator evidence set is incomplete")
        _evidence_observations(by_id[f0.evaluator_id], _F0_REQUIRED_OBSERVATIONS)
        _evidence_observations(by_id[boundary.evaluator_id], _BOUNDARY_REQUIRED_OBSERVATIONS)
        for item in evidence:
            if (
                item.candidate_id != request.candidate_id
                or item.execution_id != request.execution_id
                or item.input_hash != request.source_hash
                or item.output_hash != request.candidate_hash
                or item.threshold_version != request.threshold_profile_version
            ):
                raise ValidationError("real benchmark evaluator evidence differs from request")
        if annotation_agreement is not None and (
            annotation_agreement.fixture_id != request.fixture_receipt.fixture_id
            or request.annotation.finalization_sha256
            not in annotation_agreement.annotation_finalization_hashes
        ):
            raise ValidationError("real benchmark annotation agreement differs from primary annotation")
        contract = phase2f_real_evaluation_contract()
        profiles = tuple(
            sorted(
                PHASE2E_QUALIFICATION_REGISTRY.profile_for_identity(
                    item.evaluator_id,
                    item.evaluator_version,
                ).profile_sha256
                for item in evidence
            )
        )
        annotation = request.annotation.annotation
        return cls(
            benchmark_id,
            benchmark_version,
            request.fixture_receipt.fixture_id,
            request.admission_record.fixture_version,
            request.admission_record.record_sha256,
            request.fixture_receipt.receipt_sha256,
            request.admission_record.fixture_identity_sha256 or "",
            request.canonical_pcm_receipt.identity_sha256,
            request.source_hash,
            ((request.candidate_id, request.candidate_hash),),
            tuple(sorted((item.evaluator_id, item.evaluator_version) for item in evidence)),
            tuple(sorted(item.metric_version for item in evidence)),
            tuple(sorted(item.evidence_hash for item in evidence)),
            PHASE2E_QUALIFICATION_REGISTRY.registry_sha256,
            profiles,
            str(contract["contract_sha256"]),
            request.threshold_profile_version,
            annotation.annotation_id,
            annotation.annotation_version,
            annotation.annotation_hash,
            request.annotation.finalization_sha256,
            None if annotation_agreement is None else annotation_agreement.agreement_sha256,
            evaluation.boundary_comparison.comparison_sha256,
            dataset_split,
            request.execution_id,
            execution_version,
            code_identity_sha256,
            request.created_at,
        )

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "benchmark_id": self.benchmark_id,
            "benchmark_version": self.benchmark_version,
            "fixture_id": self.fixture_id,
            "fixture_version": self.fixture_version,
            "fixture_admission_record_sha256": self.fixture_admission_record_sha256,
            "fixture_receipt_sha256": self.fixture_receipt_sha256,
            "fixture_identity_sha256": self.fixture_identity_sha256,
            "canonical_pcm_identity_sha256": self.canonical_pcm_identity_sha256,
            "source_hash": self.source_hash,
            "candidate_hashes": {name: digest for name, digest in self.candidate_hashes},
            "evaluator_versions": {name: version for name, version in self.evaluator_versions},
            "metric_versions": list(self.metric_versions),
            "evaluator_evidence_hashes": list(self.evaluator_evidence_hashes),
            "qualification_registry_sha256": self.qualification_registry_sha256,
            "qualification_profile_hashes": list(self.qualification_profile_hashes),
            "evaluation_contract_sha256": self.evaluation_contract_sha256,
            "threshold_version": self.threshold_version,
            "calibration_status": "UNCALIBRATED",
            "annotation_revision": {
                "annotation_id": self.annotation_id,
                "annotation_version": self.annotation_version,
                "annotation_hash": self.annotation_hash,
                "annotation_finalization_sha256": self.annotation_finalization_sha256,
            },
            "annotation_agreement_sha256": self.annotation_agreement_sha256,
            "boundary_comparison_sha256": self.boundary_comparison_sha256,
            "dataset_split": self.dataset_split.value,
            "execution_id": self.execution_id,
            "execution_version": self.execution_version,
            "code_identity_sha256": self.code_identity_sha256,
            "created_at": self.created_at,
            "finalized": True,
            "statistical_claim": "NONE_MEASURED_UNCALIBRATED",
            "threshold_fitted": False,
        }

    @property
    def record_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "record_sha256": self.record_sha256}


class RealFixtureBenchmarkLedger:
    """Append-only duplicate guard for redacted real benchmark records."""

    def __init__(self) -> None:
        self._records: list[RealFixtureBenchmarkRecord] = []
        self._ids: set[str] = set()
        self._hashes: set[str] = set()
        self._contexts: set[tuple[str, str, str, str]] = set()

    def append(self, record: RealFixtureBenchmarkRecord) -> None:
        context = (
            record.fixture_admission_record_sha256,
            record.execution_id,
            record.annotation_finalization_sha256,
            record.dataset_split.value,
        )
        if (
            record.benchmark_id in self._ids
            or record.record_sha256 in self._hashes
            or context in self._contexts
        ):
            raise ConflictError("real fixture benchmark record is already present")
        self._records.append(record)
        self._ids.add(record.benchmark_id)
        self._hashes.add(record.record_sha256)
        self._contexts.add(context)

    @property
    def records(self) -> tuple[RealFixtureBenchmarkRecord, ...]:
        return tuple(self._records)


__all__ = [
    "BOUNDARY_ANNOTATION_COMPARISON_SCHEMA_VERSION",
    "BoundaryAnnotationComparison",
    "BoundaryComparisonStatus",
    "BlendRelation",
    "REAL_FIXTURE_BENCHMARK_SCHEMA_VERSION",
    "REAL_FIXTURE_EVALUATION_CONTRACT_VERSION",
    "RealFixtureBenchmarkLedger",
    "RealFixtureBenchmarkRecord",
    "RealFixtureEvaluationRequest",
    "RealFixtureEvaluationResult",
    "evaluate_real_fixture",
    "phase2f_real_evaluation_contract",
]
