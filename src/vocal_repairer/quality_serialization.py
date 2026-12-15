"""Strict semantic replay for immutable quality artifacts.

JSON Schema remains the interchange description.  These helpers add the
cross-field validation that JSON Schema cannot express by rebuilding the
frozen domain objects through their normal constructors.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, TypeVar

from .domain import RepairSpans, SampleSpan, utc_now
from .errors import ValidationError
from .quality import (
    BENCHMARK_SCHEMA_VERSION,
    QUALITY_SCHEMA_VERSION,
    AcceptancePolicyStatus,
    BenchmarkSplit,
    CalibrationStatus,
    CandidateQualityReport,
    CandidateType,
    CcrDiagnostic,
    CorruptionFamily,
    CorruptionRecipe,
    EvaluatorEvidence,
    EvaluatorEvidenceStatus,
    EvaluatorObservation,
    GateDecision,
    GateKind,
    GateStatus,
    HumanReview,
    HumanReviewStatus,
    LifecycleDecision,
    LocalityReport,
    MetricCostTier,
    MetricRequirement,
    MetricValue,
    MetricVector,
    MetricWeight,
    NoOpCandidateArtifact,
    PipelineResult,
    PipelineStageName,
    PipelineStageResult,
    PipelineStageStatus,
    QualityGateResult,
    RankedCandidate,
    RankingResult,
    RankingStatus,
    RecipeParameter,
    SyntheticBenchmarkCase,
    SyntheticBenchmarkObservation,
    ThresholdProvenance,
    ThresholdSource,
    WeightProfile,
    WeightProfileStatus,
)


E = TypeVar("E", bound=Enum)


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValidationError(f"{field} must be an object with string keys")
    return value


def _keys(
    value: dict[str, object],
    required: set[str],
    field: str,
    *,
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = required - set(value)
    extra = set(value) - required - optional
    if missing:
        raise ValidationError(f"{field} is missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValidationError(f"{field} has unknown fields: {', '.join(sorted(extra))}")


def _list(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ValidationError(f"{field} must be an array")
    return value


def _string(value: object, field: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        suffix = " a non-empty string" if nonempty else " a string"
        raise ValidationError(f"{field} must be{suffix}")
    return value


def _nullable_string(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _string(value, field)


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{field} must be boolean")
    return value


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field} must be an integer")
    return value


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be numeric")
    return float(value)


def _nullable_number(value: object, field: str) -> float | None:
    if value is None:
        return None
    return _number(value, field)


def _enum(enum_type: type[E], value: object, field: str) -> E:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string enum")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ValidationError(f"{field} has unsupported value {value!r}") from exc


def _constant(value: object, expected: str, field: str) -> str:
    if value != expected:
        raise ValidationError(f"{field} must equal {expected!r}")
    return expected


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    return tuple(_string(item, f"{field} item") for item in _list(value, field))


def _span_from_dict(value: object, field: str) -> SampleSpan:
    item = _object(value, field)
    _keys(item, {"start_sample", "end_sample"}, field)
    return SampleSpan(
        _integer(item["start_sample"], f"{field}.start_sample"),
        _integer(item["end_sample"], f"{field}.end_sample"),
    )


def _nullable_span(value: object, field: str) -> SampleSpan | None:
    return None if value is None else _span_from_dict(value, field)


def _ccr_from_dict(value: object) -> CcrDiagnostic:
    item = _object(value, "ccr")
    required = {
        "ratio",
        "outside_change_energy",
        "inside_change_energy",
        "outside_reference_energy",
        "inside_reference_energy",
        "channel_ratios",
        "blend_coverage_fraction",
        "status",
        "reference_energy_status",
        "scalar_safe_for_gate",
        "diagnostic_only",
    }
    _keys(item, required, "ccr")
    channel_ratios = tuple(
        _nullable_number(entry, "ccr.channel_ratios item")
        for entry in _list(item["channel_ratios"], "ccr.channel_ratios")
    )
    return CcrDiagnostic(
        _nullable_number(item["ratio"], "ccr.ratio"),
        _integer(item["outside_change_energy"], "ccr.outside_change_energy"),
        _integer(item["inside_change_energy"], "ccr.inside_change_energy"),
        _integer(item["outside_reference_energy"], "ccr.outside_reference_energy"),
        _integer(item["inside_reference_energy"], "ccr.inside_reference_energy"),
        channel_ratios,
        _number(item["blend_coverage_fraction"], "ccr.blend_coverage_fraction"),
        _string(item["status"], "ccr.status"),
        _string(item["reference_energy_status"], "ccr.reference_energy_status"),
        _boolean(item["scalar_safe_for_gate"], "ccr.scalar_safe_for_gate"),
        _boolean(item["diagnostic_only"], "ccr.diagnostic_only"),
    )


def locality_report_from_dict(value: object) -> LocalityReport:
    item = _object(value, "locality_report")
    required = {
        "schema_version",
        "semantic_span",
        "render_span",
        "blend_span",
        "effective_blend_spans",
        "actual_edit_span",
        "contamination_span",
        "stable_left_anchor",
        "stable_right_anchor",
        "channel_count",
        "sample_rate",
        "sample_count",
        "outside_sample_equal",
        "outside_samples_compared",
        "max_abs_error_outside",
        "rms_error_outside",
        "stft_error_outside",
        "input_pcm_sha256",
        "output_pcm_sha256",
        "ccr",
        "validation_method",
    }
    _keys(item, required, "locality_report")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "locality_report.schema_version")
    return LocalityReport(
        _span_from_dict(item["semantic_span"], "locality_report.semantic_span"),
        _span_from_dict(item["render_span"], "locality_report.render_span"),
        _span_from_dict(item["blend_span"], "locality_report.blend_span"),
        tuple(
            _span_from_dict(entry, "locality_report.effective_blend_spans item")
            for entry in _list(item["effective_blend_spans"], "locality_report.effective_blend_spans")
        ),
        _nullable_span(item["actual_edit_span"], "locality_report.actual_edit_span"),
        _nullable_span(item["contamination_span"], "locality_report.contamination_span"),
        _nullable_span(item["stable_left_anchor"], "locality_report.stable_left_anchor"),
        _nullable_span(item["stable_right_anchor"], "locality_report.stable_right_anchor"),
        _integer(item["channel_count"], "locality_report.channel_count"),
        _integer(item["sample_rate"], "locality_report.sample_rate"),
        _integer(item["sample_count"], "locality_report.sample_count"),
        _boolean(item["outside_sample_equal"], "locality_report.outside_sample_equal"),
        _integer(item["outside_samples_compared"], "locality_report.outside_samples_compared"),
        _integer(item["max_abs_error_outside"], "locality_report.max_abs_error_outside"),
        _number(item["rms_error_outside"], "locality_report.rms_error_outside"),
        _nullable_number(item["stft_error_outside"], "locality_report.stft_error_outside"),
        _string(item["input_pcm_sha256"], "locality_report.input_pcm_sha256"),
        _string(item["output_pcm_sha256"], "locality_report.output_pcm_sha256"),
        _ccr_from_dict(item["ccr"]),
        _constant(
            item["validation_method"],
            "DIRECT_PCM_SAMPLE_EQUALITY",
            "locality_report.validation_method",
        ),
        QUALITY_SCHEMA_VERSION,
    )


def threshold_provenance_from_dict(value: object) -> ThresholdProvenance:
    item = _object(value, "threshold")
    required = {
        "threshold_id",
        "threshold_source",
        "calibration_status",
        "threshold_version",
        "value",
        "unit",
        "evidence_artifact_ids",
    }
    _keys(item, required, "threshold")
    return ThresholdProvenance(
        _string(item["threshold_id"], "threshold.threshold_id"),
        _enum(ThresholdSource, item["threshold_source"], "threshold.threshold_source"),
        _enum(CalibrationStatus, item["calibration_status"], "threshold.calibration_status"),
        _string(item["threshold_version"], "threshold.threshold_version"),
        _nullable_number(item["value"], "threshold.value"),
        _nullable_string(item["unit"], "threshold.unit"),
        _string_tuple(item["evidence_artifact_ids"], "threshold.evidence_artifact_ids"),
    )


def metric_value_from_dict(value: object) -> MetricValue:
    item = _object(value, "metric")
    required = {
        "name",
        "value",
        "unit",
        "evaluator",
        "evaluator_version",
        "metric_version",
        "threshold_version",
        "input_artifact_id",
        "candidate_id",
        "cost_tier",
        "diagnostic_only",
        "unavailable_reason",
    }
    _keys(item, required, "metric")
    raw_value = item["value"]
    if raw_value is not None and not isinstance(raw_value, bool):
        raw_value = _number(raw_value, "metric.value")
    elif raw_value is not None and not isinstance(raw_value, bool):
        raise ValidationError("metric.value must be numeric, boolean, or null")
    return MetricValue(
        _string(item["name"], "metric.name"),
        raw_value,  # type: ignore[arg-type]
        _string(item["unit"], "metric.unit"),
        _string(item["evaluator"], "metric.evaluator"),
        _string(item["evaluator_version"], "metric.evaluator_version"),
        _string(item["metric_version"], "metric.metric_version"),
        _nullable_string(item["threshold_version"], "metric.threshold_version"),
        _string(item["input_artifact_id"], "metric.input_artifact_id"),
        _string(item["candidate_id"], "metric.candidate_id"),
        _enum(MetricCostTier, item["cost_tier"], "metric.cost_tier"),
        _boolean(item["diagnostic_only"], "metric.diagnostic_only"),
        _nullable_string(item["unavailable_reason"], "metric.unavailable_reason"),
    )


def metric_vector_from_dict(value: object) -> MetricVector:
    item = _object(value, "metric_vector")
    _keys(item, {"schema_version", "candidate_id", "metrics"}, "metric_vector")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "metric_vector.schema_version")
    return MetricVector(
        _string(item["candidate_id"], "metric_vector.candidate_id"),
        tuple(metric_value_from_dict(entry) for entry in _list(item["metrics"], "metric_vector.metrics")),
        QUALITY_SCHEMA_VERSION,
    )


def gate_decision_from_dict(value: object) -> GateDecision:
    item = _object(value, "gate")
    required = {
        "gate_id",
        "kind",
        "status",
        "reason",
        "evidence_artifact_ids",
        "threshold",
        "evaluator_id",
        "evaluator_version",
        "evidence_input_hash",
        "evidence_output_hash",
    }
    _keys(item, required, "gate")
    threshold = None if item["threshold"] is None else threshold_provenance_from_dict(item["threshold"])
    return GateDecision(
        _string(item["gate_id"], "gate.gate_id"),
        _enum(GateKind, item["kind"], "gate.kind"),
        _enum(GateStatus, item["status"], "gate.status"),
        _string(item["reason"], "gate.reason"),
        _string_tuple(item["evidence_artifact_ids"], "gate.evidence_artifact_ids"),
        threshold,
        _nullable_string(item["evaluator_id"], "gate.evaluator_id"),
        _nullable_string(item["evaluator_version"], "gate.evaluator_version"),
        _nullable_string(item["evidence_input_hash"], "gate.evidence_input_hash"),
        _nullable_string(item["evidence_output_hash"], "gate.evidence_output_hash"),
    )


def quality_gate_result_from_dict(value: object) -> QualityGateResult:
    item = _object(value, "gate_results")
    required = {
        "schema_version",
        "candidate_id",
        "gates",
        "evaluator_version",
        "threshold_profile_version",
        "required_hard_gate_ids",
        "release_policy_calibration",
        "release_policy_artifact_ids",
    }
    _keys(item, required, "gate_results")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "gate_results.schema_version")
    return QualityGateResult(
        _string(item["candidate_id"], "gate_results.candidate_id"),
        tuple(gate_decision_from_dict(entry) for entry in _list(item["gates"], "gate_results.gates")),
        _string(item["evaluator_version"], "gate_results.evaluator_version"),
        _string(item["threshold_profile_version"], "gate_results.threshold_profile_version"),
        _string_tuple(item["required_hard_gate_ids"], "gate_results.required_hard_gate_ids"),
        _enum(
            CalibrationStatus,
            item["release_policy_calibration"],
            "gate_results.release_policy_calibration",
        ),
        _string_tuple(item["release_policy_artifact_ids"], "gate_results.release_policy_artifact_ids"),
        QUALITY_SCHEMA_VERSION,
    )


def evaluator_observation_from_dict(value: object) -> EvaluatorObservation:
    item = _object(value, "evaluator_observation")
    _keys(item, {"name", "unit", "values"}, "evaluator_observation")
    raw_values = _list(item["values"], "evaluator_observation.values")
    values: list[float | int | bool | None] = []
    for raw in raw_values:
        if raw is None or isinstance(raw, bool):
            values.append(raw)
        elif isinstance(raw, (int, float)):
            values.append(raw)
        else:
            raise ValidationError("evaluator_observation.values contains an invalid value")
    return EvaluatorObservation(
        _string(item["name"], "evaluator_observation.name"),
        _string(item["unit"], "evaluator_observation.unit"),
        tuple(values),
    )


def evaluator_evidence_from_dict(value: object) -> EvaluatorEvidence:
    item = _object(value, "evaluator_evidence")
    required = {
        "evaluator_id",
        "evaluator_version",
        "status",
        "candidate_id",
        "execution_id",
        "input_hash",
        "output_hash",
        "evidence_hash",
        "metric_version",
        "threshold_version",
        "calibration_status",
        "created_at",
        "observations",
        "annotations",
        "unavailable_reason",
    }
    _keys(item, required, "evaluator_evidence")
    annotations = _object(item["annotations"], "evaluator_evidence.annotations")
    evidence = EvaluatorEvidence(
        _string(item["evaluator_id"], "evaluator_evidence.evaluator_id"),
        _string(item["evaluator_version"], "evaluator_evidence.evaluator_version"),
        _enum(EvaluatorEvidenceStatus, item["status"], "evaluator_evidence.status"),
        _string(item["candidate_id"], "evaluator_evidence.candidate_id"),
        _string(item["execution_id"], "evaluator_evidence.execution_id"),
        _string(item["input_hash"], "evaluator_evidence.input_hash"),
        _string(item["output_hash"], "evaluator_evidence.output_hash"),
        _string(item["metric_version"], "evaluator_evidence.metric_version"),
        _nullable_string(item["threshold_version"], "evaluator_evidence.threshold_version"),
        _enum(CalibrationStatus, item["calibration_status"], "evaluator_evidence.calibration_status"),
        _string(item["created_at"], "evaluator_evidence.created_at"),
        tuple(evaluator_observation_from_dict(entry) for entry in _list(item["observations"], "evaluator_evidence.observations")),
        tuple(
            sorted(
                (
                    _string(name, "evaluator_evidence annotation name"),
                    _string(annotation, f"evaluator_evidence.annotations.{name}"),
                )
                for name, annotation in annotations.items()
            )
        ),
        _nullable_string(item["unavailable_reason"], "evaluator_evidence.unavailable_reason"),
    )
    if _string(item["evidence_hash"], "evaluator_evidence.evidence_hash") != evidence.evidence_hash:
        raise ValidationError("evaluator evidence hash mismatch")
    return evidence


def candidate_quality_report_from_dict(value: object) -> CandidateQualityReport:
    item = _object(value, "candidate_quality_report")
    required = {
        "schema_version",
        "candidate_id",
        "execution_id",
        "candidate_type",
        "input_hash",
        "output_hash",
        "semantic_span",
        "render_span",
        "blend_span",
        "locality_report",
        "metric_vector",
        "gate_results",
        "ranking_status",
        "evaluator_version",
        "created_at",
    }
    _keys(item, required, "candidate_quality_report", optional={"evaluator_evidence"})
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "candidate_quality_report.schema_version")
    spans = RepairSpans(
        _span_from_dict(item["semantic_span"], "candidate_quality_report.semantic_span"),
        _span_from_dict(item["render_span"], "candidate_quality_report.render_span"),
        _span_from_dict(item["blend_span"], "candidate_quality_report.blend_span"),
    )
    report = CandidateQualityReport(
        _string(item["candidate_id"], "candidate_quality_report.candidate_id"),
        _string(item["execution_id"], "candidate_quality_report.execution_id"),
        _enum(CandidateType, item["candidate_type"], "candidate_quality_report.candidate_type"),
        _string(item["input_hash"], "candidate_quality_report.input_hash"),
        _string(item["output_hash"], "candidate_quality_report.output_hash"),
        spans,
        locality_report_from_dict(item["locality_report"]),
        metric_vector_from_dict(item["metric_vector"]),
        quality_gate_result_from_dict(item["gate_results"]),
        _enum(RankingStatus, item["ranking_status"], "candidate_quality_report.ranking_status"),
        _string(item["evaluator_version"], "candidate_quality_report.evaluator_version"),
        _string(item["created_at"], "candidate_quality_report.created_at"),
        QUALITY_SCHEMA_VERSION,
        tuple(
            evaluator_evidence_from_dict(entry)
            for entry in _list(item.get("evaluator_evidence", []), "candidate_quality_report.evaluator_evidence")
        ),
    )
    if report.evaluator_version != report.gate_results.evaluator_version:
        raise ValidationError("candidate report/gate evaluator version mismatch")
    return report


def no_op_candidate_artifact_from_dict(value: object) -> NoOpCandidateArtifact:
    item = _object(value, "no_op")
    required = {
        "artifact_type",
        "schema_version",
        "candidate_id",
        "execution_id",
        "original_artifact_id",
        "input_hash",
        "output_hash",
        "zero_delta_sha256",
        "zero_delta_encoding",
        "zero_delta_byte_count",
        "sample_rate",
        "channel_count",
        "sample_count",
        "created_at",
    }
    _keys(item, required, "no_op")
    _constant(item["artifact_type"], "NO_OP", "no_op.artifact_type")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "no_op.schema_version")
    return NoOpCandidateArtifact(
        _string(item["candidate_id"], "no_op.candidate_id"),
        _string(item["execution_id"], "no_op.execution_id"),
        _string(item["original_artifact_id"], "no_op.original_artifact_id"),
        _string(item["input_hash"], "no_op.input_hash"),
        _string(item["output_hash"], "no_op.output_hash"),
        _string(item["zero_delta_sha256"], "no_op.zero_delta_sha256"),
        _string(item["zero_delta_encoding"], "no_op.zero_delta_encoding"),
        _integer(item["zero_delta_byte_count"], "no_op.zero_delta_byte_count"),
        _integer(item["sample_rate"], "no_op.sample_rate"),
        _integer(item["channel_count"], "no_op.channel_count"),
        _integer(item["sample_count"], "no_op.sample_count"),
        _string(item["created_at"], "no_op.created_at"),
        "NO_OP",
        QUALITY_SCHEMA_VERSION,
    )


def pipeline_stage_result_from_dict(value: object) -> PipelineStageResult:
    item = _object(value, "pipeline_stage")
    _keys(item, {"stage", "status", "evaluated_metric_names", "reason_codes"}, "pipeline_stage")
    return PipelineStageResult(
        _enum(PipelineStageName, item["stage"], "pipeline_stage.stage"),
        _enum(PipelineStageStatus, item["status"], "pipeline_stage.status"),
        _string_tuple(item["evaluated_metric_names"], "pipeline_stage.evaluated_metric_names"),
        _string_tuple(item["reason_codes"], "pipeline_stage.reason_codes"),
    )


def pipeline_result_from_dict(value: object) -> PipelineResult:
    item = _object(value, "pipeline_result")
    required = {
        "artifact_type",
        "schema_version",
        "pipeline_version",
        "candidate_report",
        "stages",
        "required_evidence_complete",
        "fallback_to_no_op",
        "created_at",
    }
    _keys(item, required, "pipeline_result")
    _constant(item["artifact_type"], "PIPELINE_RESULT", "pipeline_result.artifact_type")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "pipeline_result.schema_version")
    return PipelineResult(
        _string(item["pipeline_version"], "pipeline_result.pipeline_version"),
        candidate_quality_report_from_dict(item["candidate_report"]),
        tuple(
            pipeline_stage_result_from_dict(entry)
            for entry in _list(item["stages"], "pipeline_result.stages")
        ),
        _boolean(item["required_evidence_complete"], "pipeline_result.required_evidence_complete"),
        _boolean(item["fallback_to_no_op"], "pipeline_result.fallback_to_no_op"),
        _string(item["created_at"], "pipeline_result.created_at"),
        QUALITY_SCHEMA_VERSION,
    )


def metric_weight_from_dict(value: object) -> MetricWeight:
    item = _object(value, "metric_weight")
    _keys(
        item,
        {"metric_name", "weight", "higher_is_better", "cost_tier", "requirement"},
        "metric_weight",
    )
    return MetricWeight(
        _string(item["metric_name"], "metric_weight.metric_name"),
        _number(item["weight"], "metric_weight.weight"),
        _boolean(item["higher_is_better"], "metric_weight.higher_is_better"),
        _enum(MetricCostTier, item["cost_tier"], "metric_weight.cost_tier"),
        _enum(MetricRequirement, item["requirement"], "metric_weight.requirement"),
    )


def weight_profile_from_dict(value: object) -> WeightProfile:
    item = _object(value, "weight_profile")
    required = {
        "artifact_type",
        "schema_version",
        "ranking_version",
        "weight_profile_version",
        "status",
        "weights",
        "calibration_artifact_ids",
    }
    _keys(item, required, "weight_profile")
    _constant(item["artifact_type"], "WEIGHT_PROFILE", "weight_profile.artifact_type")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "weight_profile.schema_version")
    return WeightProfile(
        _string(item["ranking_version"], "weight_profile.ranking_version"),
        _string(item["weight_profile_version"], "weight_profile.weight_profile_version"),
        _enum(WeightProfileStatus, item["status"], "weight_profile.status"),
        tuple(metric_weight_from_dict(entry) for entry in _list(item["weights"], "weight_profile.weights")),
        _string_tuple(item["calibration_artifact_ids"], "weight_profile.calibration_artifact_ids"),
        QUALITY_SCHEMA_VERSION,
    )


def _string_map(value: object, field: str) -> tuple[tuple[str, str], ...]:
    item = _object(value, field)
    result: list[tuple[str, str]] = []
    for key, raw in item.items():
        result.append((_string(key, f"{field} key"), _string(raw, f"{field}.{key}")))
    return tuple(result)


def human_review_from_dict(value: object) -> HumanReview:
    item = _object(value, "human_review")
    required = {
        "artifact_type",
        "schema_version",
        "review_id",
        "candidate_order",
        "selected_candidate_id",
        "status",
        "reviewer_id",
        "question",
        "acceptance_policy_status",
    }
    optional = {
        "blind_labels",
        "randomization_provenance",
        "protocol_version",
        "created_at",
        "completed_at",
    }
    _keys(item, required, "human_review", optional=optional)
    _constant(item["artifact_type"], "HUMAN_REVIEW", "human_review.artifact_type")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "human_review.schema_version")
    kwargs: dict[str, Any] = {}
    if "blind_labels" in item:
        kwargs["blind_labels"] = _string_map(item["blind_labels"], "human_review.blind_labels")
    if "randomization_provenance" in item:
        kwargs["randomization_provenance"] = _string_map(
            item["randomization_provenance"],
            "human_review.randomization_provenance",
        )
    if "protocol_version" in item:
        kwargs["protocol_version"] = _string(item["protocol_version"], "human_review.protocol_version")
    if "created_at" in item:
        kwargs["created_at"] = _string(item["created_at"], "human_review.created_at")
    if "completed_at" in item:
        kwargs["completed_at"] = _nullable_string(item["completed_at"], "human_review.completed_at")
    return HumanReview(
        _string(item["review_id"], "human_review.review_id"),
        _string_tuple(item["candidate_order"], "human_review.candidate_order"),
        _nullable_string(item["selected_candidate_id"], "human_review.selected_candidate_id"),
        _enum(HumanReviewStatus, item["status"], "human_review.status"),
        _nullable_string(item["reviewer_id"], "human_review.reviewer_id"),
        _string(item["question"], "human_review.question"),
        _enum(
            AcceptancePolicyStatus,
            item["acceptance_policy_status"],
            "human_review.acceptance_policy_status",
        ),
        QUALITY_SCHEMA_VERSION,
        **kwargs,
    )


def ranked_candidate_from_dict(value: object) -> RankedCandidate:
    item = _object(value, "ranked_candidate")
    required = {
        "candidate_id",
        "score",
        "hard_gate_eligible",
        "ranking_eligible",
        "missing_required_metrics",
        "missing_optional_metrics",
    }
    _keys(item, required, "ranked_candidate")
    return RankedCandidate(
        _string(item["candidate_id"], "ranked_candidate.candidate_id"),
        _nullable_number(item["score"], "ranked_candidate.score"),
        _boolean(item["hard_gate_eligible"], "ranked_candidate.hard_gate_eligible"),
        _boolean(item["ranking_eligible"], "ranked_candidate.ranking_eligible"),
        _string_tuple(item["missing_required_metrics"], "ranked_candidate.missing_required_metrics"),
        _string_tuple(item["missing_optional_metrics"], "ranked_candidate.missing_optional_metrics"),
    )


def ranking_result_from_dict(value: object) -> RankingResult:
    item = _object(value, "ranking_result")
    required = {
        "artifact_type",
        "schema_version",
        "ranking_id",
        "candidates",
        "ranking_version",
        "weight_profile_version",
        "weight_profile_status",
        "selected_candidate_id",
        "no_op_candidate_id",
        "human_review_status",
        "created_at",
        "provenance_artifact_ids",
    }
    _keys(item, required, "ranking_result")
    _constant(item["artifact_type"], "RANKING_RESULT", "ranking_result.artifact_type")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "ranking_result.schema_version")
    return RankingResult(
        _string(item["ranking_id"], "ranking_result.ranking_id"),
        tuple(
            ranked_candidate_from_dict(entry)
            for entry in _list(item["candidates"], "ranking_result.candidates")
        ),
        _string(item["ranking_version"], "ranking_result.ranking_version"),
        _string(item["weight_profile_version"], "ranking_result.weight_profile_version"),
        _enum(
            WeightProfileStatus,
            item["weight_profile_status"],
            "ranking_result.weight_profile_status",
        ),
        _nullable_string(item["selected_candidate_id"], "ranking_result.selected_candidate_id"),
        _string(item["no_op_candidate_id"], "ranking_result.no_op_candidate_id"),
        _enum(HumanReviewStatus, item["human_review_status"], "ranking_result.human_review_status"),
        _string(item["created_at"], "ranking_result.created_at"),
        _string_tuple(item["provenance_artifact_ids"], "ranking_result.provenance_artifact_ids"),
        QUALITY_SCHEMA_VERSION,
    )


def lifecycle_decision_from_dict(value: object) -> LifecycleDecision:
    item = _object(value, "lifecycle_decision")
    required = {
        "artifact_type",
        "schema_version",
        "selected_candidate_id",
        "selected_type",
        "reason_code",
        "human_review_id",
    }
    _keys(item, required, "lifecycle_decision")
    _constant(item["artifact_type"], "LIFECYCLE_DECISION", "lifecycle_decision.artifact_type")
    _constant(item["schema_version"], QUALITY_SCHEMA_VERSION, "lifecycle_decision.schema_version")
    return LifecycleDecision(
        _string(item["selected_candidate_id"], "lifecycle_decision.selected_candidate_id"),
        _enum(CandidateType, item["selected_type"], "lifecycle_decision.selected_type"),
        _string(item["reason_code"], "lifecycle_decision.reason_code"),
        _nullable_string(item["human_review_id"], "lifecycle_decision.human_review_id"),
        QUALITY_SCHEMA_VERSION,
    )


def recipe_parameter_from_dict(value: object) -> RecipeParameter:
    item = _object(value, "recipe_parameter")
    _keys(item, {"name", "value", "unit"}, "recipe_parameter")
    return RecipeParameter(
        _string(item["name"], "recipe_parameter.name"),
        _string(item["value"], "recipe_parameter.value", nonempty=False),
        _string(item["unit"], "recipe_parameter.unit"),
    )


def corruption_recipe_from_dict(value: object) -> CorruptionRecipe:
    item = _object(value, "corruption_recipe")
    required = {"recipe_id", "recipe_version", "family", "generator", "generator_version", "parameters"}
    _keys(item, required, "corruption_recipe")
    return CorruptionRecipe(
        _string(item["recipe_id"], "corruption_recipe.recipe_id"),
        _string(item["recipe_version"], "corruption_recipe.recipe_version"),
        _enum(CorruptionFamily, item["family"], "corruption_recipe.family"),
        _string(item["generator"], "corruption_recipe.generator"),
        _string(item["generator_version"], "corruption_recipe.generator_version"),
        tuple(
            recipe_parameter_from_dict(entry)
            for entry in _list(item["parameters"], "corruption_recipe.parameters")
        ),
    )


def synthetic_benchmark_case_from_dict(value: object) -> SyntheticBenchmarkCase:
    item = _object(value, "synthetic_benchmark_case")
    required = {
        "schema_version",
        "case_id",
        "clean_input_hash",
        "corrupted_input_hash",
        "corruption_recipe",
        "target_phoneme",
        "expected_corruption_span",
        "expected_clean_regions",
        "donor_metadata",
        "singer_id",
        "song_id",
        "benchmark_split",
    }
    _keys(item, required, "synthetic_benchmark_case")
    _constant(item["schema_version"], BENCHMARK_SCHEMA_VERSION, "synthetic_benchmark_case.schema_version")
    return SyntheticBenchmarkCase(
        _string(item["case_id"], "synthetic_benchmark_case.case_id"),
        _string(item["clean_input_hash"], "synthetic_benchmark_case.clean_input_hash"),
        _string(item["corrupted_input_hash"], "synthetic_benchmark_case.corrupted_input_hash"),
        corruption_recipe_from_dict(item["corruption_recipe"]),
        _string(item["target_phoneme"], "synthetic_benchmark_case.target_phoneme"),
        _span_from_dict(item["expected_corruption_span"], "synthetic_benchmark_case.expected_corruption_span"),
        tuple(
            _span_from_dict(entry, "synthetic_benchmark_case.expected_clean_regions item")
            for entry in _list(item["expected_clean_regions"], "synthetic_benchmark_case.expected_clean_regions")
        ),
        _string_map(item["donor_metadata"], "synthetic_benchmark_case.donor_metadata"),
        _string(item["singer_id"], "synthetic_benchmark_case.singer_id"),
        _string(item["song_id"], "synthetic_benchmark_case.song_id"),
        _enum(BenchmarkSplit, item["benchmark_split"], "synthetic_benchmark_case.benchmark_split"),
        BENCHMARK_SCHEMA_VERSION,
    )


def synthetic_benchmark_observation_from_dict(value: object) -> SyntheticBenchmarkObservation:
    item = _object(value, "synthetic_benchmark_observation")
    required = {
        "artifact_type",
        "schema_version",
        "case_id",
        "hashes_verified",
        "corruption_localized",
        "locality_report",
        "recipe_id",
        "recipe_version",
        "executor_id",
        "executor_version",
        "generated_output_hash",
        "statistical_claim",
    }
    _keys(item, required, "synthetic_benchmark_observation")
    _constant(
        item["artifact_type"],
        "SYNTHETIC_BENCHMARK_OBSERVATION",
        "synthetic_benchmark_observation.artifact_type",
    )
    _constant(
        item["schema_version"],
        BENCHMARK_SCHEMA_VERSION,
        "synthetic_benchmark_observation.schema_version",
    )
    return SyntheticBenchmarkObservation(
        _string(item["case_id"], "synthetic_benchmark_observation.case_id"),
        _boolean(item["hashes_verified"], "synthetic_benchmark_observation.hashes_verified"),
        _boolean(item["corruption_localized"], "synthetic_benchmark_observation.corruption_localized"),
        locality_report_from_dict(item["locality_report"]),
        _string(item["recipe_id"], "synthetic_benchmark_observation.recipe_id"),
        _string(item["recipe_version"], "synthetic_benchmark_observation.recipe_version"),
        _string(item["executor_id"], "synthetic_benchmark_observation.executor_id"),
        _string(item["executor_version"], "synthetic_benchmark_observation.executor_version"),
        _string(item["generated_output_hash"], "synthetic_benchmark_observation.generated_output_hash"),
        _constant(
            item["statistical_claim"],
            "NONE_CASE_COUNT_UNCALIBRATED",
            "synthetic_benchmark_observation.statistical_claim",
        ),
        BENCHMARK_SCHEMA_VERSION,
    )


def _duplicate_safe_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def strict_quality_json_loads(payload: str | bytes) -> dict[str, object]:
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValidationError("quality artifact JSON must be UTF-8") from exc
    if not isinstance(payload, str):
        raise ValidationError("quality artifact JSON must be text or bytes")
    try:
        value = json.loads(payload, object_pairs_hook=_duplicate_safe_object)
    except (json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError("quality artifact JSON is invalid") from exc
    return _object(value, "quality artifact")


def replay_candidate_quality_report(payload: str | bytes) -> CandidateQualityReport:
    return candidate_quality_report_from_dict(strict_quality_json_loads(payload))


def replay_quality_artifact(payload: str | bytes) -> object:
    value = strict_quality_json_loads(payload)
    artifact_type = value.get("artifact_type")
    parsers = {
        "NO_OP": no_op_candidate_artifact_from_dict,
        "PIPELINE_RESULT": pipeline_result_from_dict,
        "WEIGHT_PROFILE": weight_profile_from_dict,
        "RANKING_RESULT": ranking_result_from_dict,
        "HUMAN_REVIEW": human_review_from_dict,
        "LIFECYCLE_DECISION": lifecycle_decision_from_dict,
        "SYNTHETIC_BENCHMARK_OBSERVATION": synthetic_benchmark_observation_from_dict,
    }
    if artifact_type in parsers:
        return parsers[artifact_type](value)
    if artifact_type is None and "candidate_type" in value:
        return candidate_quality_report_from_dict(value)
    raise ValidationError("unsupported quality artifact discriminator")


__all__ = [
    "candidate_quality_report_from_dict",
    "corruption_recipe_from_dict",
    "evaluator_evidence_from_dict",
    "evaluator_observation_from_dict",
    "gate_decision_from_dict",
    "human_review_from_dict",
    "lifecycle_decision_from_dict",
    "locality_report_from_dict",
    "metric_value_from_dict",
    "metric_vector_from_dict",
    "no_op_candidate_artifact_from_dict",
    "pipeline_result_from_dict",
    "quality_gate_result_from_dict",
    "ranking_result_from_dict",
    "replay_candidate_quality_report",
    "replay_quality_artifact",
    "strict_quality_json_loads",
    "synthetic_benchmark_case_from_dict",
    "synthetic_benchmark_observation_from_dict",
    "threshold_provenance_from_dict",
    "weight_profile_from_dict",
]
