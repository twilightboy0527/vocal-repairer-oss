"""Model-independent quality evaluator contracts and safe Phase 2-D runtimes.

The historical ``DEFAULT_EVALUATOR_REGISTRY`` remains interface-only for Phase
2-C replay. ``PHASE2D_EVALUATOR_REGISTRY`` adds only two local, model-free
measurement runtimes: a qualification F0 comparison and acoustic boundary
diagnostics.  Neither runtime makes a calibrated PASS/FAIL decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
import math
from typing import Protocol, Sequence, runtime_checkable

from .audio import PCM16Audio, downmix_to_mono, slice_audio
from .domain import RepairSpans, SampleSpan, utc_now
from .errors import ValidationError
from .guide_pipeline.control_runtime import DeterministicPcmControlExtractor
from .quality import (
    CalibrationStatus,
    EvaluatorEvidence,
    EvaluatorEvidenceStatus,
    EvaluatorObservation,
    GateDecision,
    GateKind,
    GateStatus,
    MetricCostTier,
    MetricValue,
    ThresholdProvenance,
    ThresholdSource,
    pcm_sha256,
)


def _nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string")


def _sha256(value: str, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789ABCDEF" for character in value)
    ):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


class EvaluatorKind(StrEnum):
    PHONEME = "PHONEME"
    F0 = "F0"
    SINGER_SIMILARITY = "SINGER_SIMILARITY"
    BACKING_PRESERVATION = "BACKING_PRESERVATION"
    BOUNDARY = "BOUNDARY"


class EvaluatorStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    EXPERIMENTAL = "EXPERIMENTAL"
    BLOCKED = "BLOCKED"
    UNCALIBRATED = "UNCALIBRATED"


@dataclass(frozen=True, slots=True)
class EvaluatorDescriptor:
    kind: EvaluatorKind
    evaluator_id: str
    evaluator_version: str
    status: EvaluatorStatus
    cost_tier: MetricCostTier
    unavailable_reason: str | None = None
    capability: str = "DECLARATIVE_EVALUATOR_BOUNDARY"
    input_requirements: tuple[str, ...] = ("unspecified_input_contract",)
    output_schema: str = "vocal-repairer.evaluator-evidence/1.0"
    provenance: tuple[str, ...] = ()
    model_required: bool = False
    model_status: str = "NOT_REQUIRED"
    execution_mode: str = "INTERFACE_ONLY"
    calibration_status: CalibrationStatus = CalibrationStatus.UNCALIBRATED
    required_gate_id: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.evaluator_id, "evaluator_id")
        _nonempty(self.evaluator_version, "evaluator_version")
        _nonempty(self.capability, "capability")
        _nonempty(self.output_schema, "output_schema")
        _nonempty(self.model_status, "model_status")
        _nonempty(self.execution_mode, "execution_mode")
        if not self.input_requirements:
            raise ValidationError("evaluator input requirements cannot be empty")
        for requirement in self.input_requirements:
            _nonempty(requirement, "evaluator input requirement")
        for item in self.provenance:
            _nonempty(item, "evaluator provenance")
        if self.required_gate_id is not None:
            _nonempty(self.required_gate_id, "required_gate_id")
        if not isinstance(self.model_required, bool):
            raise ValidationError("model_required must be boolean")
        if not self.model_required and self.model_status != "NOT_REQUIRED":
            raise ValidationError("model-free evaluator must use model_status=NOT_REQUIRED")
        if self.status in (EvaluatorStatus.UNAVAILABLE, EvaluatorStatus.BLOCKED):
            if self.unavailable_reason is None:
                raise ValidationError("non-executable evaluator requires an explicit reason")
            _nonempty(self.unavailable_reason, "unavailable_reason")
        elif self.unavailable_reason is not None:
            raise ValidationError("available evaluator cannot carry an unavailable reason")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "status": self.status.value,
            "cost_tier": self.cost_tier.value,
            "unavailable_reason": self.unavailable_reason,
            "capability": self.capability,
            "input_requirements": list(self.input_requirements),
            "output_schema": self.output_schema,
            "provenance": list(self.provenance),
            "model_required": self.model_required,
            "model_status": self.model_status,
            "execution_mode": self.execution_mode,
            "calibration_status": self.calibration_status.value,
            "required_gate_id": self.required_gate_id,
        }


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    """PCM and lifecycle identity supplied to one evaluator invocation."""

    candidate_id: str
    execution_id: str
    source_artifact_id: str
    candidate_artifact_id: str
    source: PCM16Audio
    candidate: PCM16Audio
    spans: RepairSpans
    threshold_profile_version: str
    repair_revision_id: str | None = None
    target_artifact_id: str | None = None
    target: PCM16Audio | None = None
    coarse_phone_span: SampleSpan | None = None
    acoustic_contamination_span: SampleSpan | None = None
    stable_left_anchor: SampleSpan | None = None
    stable_right_anchor: SampleSpan | None = None
    target_phoneme: str | None = None
    expected_phone_sequence: tuple[str, ...] = ()
    phone_set: str | None = None
    created_at: str | None = None
    target_sample_span: SampleSpan | None = None

    def __post_init__(self) -> None:
        for value, field in (
            (self.candidate_id, "candidate_id"),
            (self.execution_id, "execution_id"),
            (self.source_artifact_id, "source_artifact_id"),
            (self.candidate_artifact_id, "candidate_artifact_id"),
            (self.threshold_profile_version, "threshold_profile_version"),
        ):
            _nonempty(value, field)
        if self.repair_revision_id is not None:
            _nonempty(self.repair_revision_id, "repair_revision_id")
        if not isinstance(self.source, PCM16Audio) or not isinstance(self.candidate, PCM16Audio):
            raise ValidationError("evaluation context requires decoded PCM16 audio")
        if not isinstance(self.spans, RepairSpans):
            raise ValidationError("evaluation context requires RepairSpans")
        if (self.target is None) != (self.target_artifact_id is None):
            raise ValidationError("target audio and target artifact identity must be supplied together")
        if self.target_artifact_id is not None:
            _nonempty(self.target_artifact_id, "target_artifact_id")
        if self.target is not None and not isinstance(self.target, PCM16Audio):
            raise ValidationError("evaluation target must be decoded PCM16 audio")
        if self.target_sample_span is not None and (
            self.target is None or not isinstance(self.target_sample_span, SampleSpan)
            or self.target_sample_span.length != self.spans.render_span.length
        ):
            raise ValidationError("evaluation target span must match the Project render length")
        for field, span in (
            ("coarse_phone_span", self.coarse_phone_span),
            ("acoustic_contamination_span", self.acoustic_contamination_span),
            ("stable_left_anchor", self.stable_left_anchor),
            ("stable_right_anchor", self.stable_right_anchor),
        ):
            if span is not None and not isinstance(span, SampleSpan):
                raise ValidationError(f"{field} must be a SampleSpan")
        if self.target_phoneme is not None:
            _nonempty(self.target_phoneme, "target_phoneme")
        for phone in self.expected_phone_sequence:
            _nonempty(phone, "expected phone")
        if self.expected_phone_sequence and self.phone_set is None:
            raise ValidationError("expected phones require an explicit phone_set")
        if self.phone_set is not None:
            _nonempty(self.phone_set, "phone_set")
        if self.created_at is not None:
            try:
                parsed = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValidationError("evaluation context created_at is invalid") from exc
            if parsed.tzinfo is None:
                raise ValidationError("evaluation context created_at requires a timezone")

    @property
    def input_hash(self) -> str:
        return pcm_sha256(self.source)

    @property
    def output_hash(self) -> str:
        return pcm_sha256(self.candidate)

    @property
    def target_hash(self) -> str | None:
        return None if self.target is None else pcm_sha256(self.target)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "source_artifact_id": self.source_artifact_id,
            "candidate_artifact_id": self.candidate_artifact_id,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "sample_rate": self.source.sample_rate,
            "channel_count": self.source.channels,
            "source_sample_count": self.source.frame_count,
            "candidate_sample_count": self.candidate.frame_count,
            "spans": self.spans.to_dict(),
            "threshold_profile_version": self.threshold_profile_version,
            "repair_revision_id": self.repair_revision_id,
            "target_artifact_id": self.target_artifact_id,
            "target_hash": self.target_hash,
            "coarse_phone_span": None if self.coarse_phone_span is None else self.coarse_phone_span.to_dict(),
            "acoustic_contamination_span": None if self.acoustic_contamination_span is None else self.acoustic_contamination_span.to_dict(),
            "stable_left_anchor": None if self.stable_left_anchor is None else self.stable_left_anchor.to_dict(),
            "stable_right_anchor": None if self.stable_right_anchor is None else self.stable_right_anchor.to_dict(),
            "target_phoneme": self.target_phoneme,
            "expected_phone_sequence": list(self.expected_phone_sequence),
            "phone_set": self.phone_set,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class EvaluatorResult:
    descriptor: EvaluatorDescriptor
    candidate_id: str
    execution_id: str
    input_hash: str
    output_hash: str
    gates: tuple[GateDecision, ...] = ()
    metrics: tuple[MetricValue, ...] = ()
    evidence: EvaluatorEvidence | None = None

    def __post_init__(self) -> None:
        _nonempty(self.candidate_id, "candidate_id")
        _nonempty(self.execution_id, "execution_id")
        _sha256(self.input_hash, "input_hash")
        _sha256(self.output_hash, "output_hash")
        gate_ids: set[str] = set()
        metric_names: set[str] = set()
        for gate in self.gates:
            if gate.gate_id in gate_ids:
                raise ValidationError("evaluator result gate identifiers must be unique")
            gate_ids.add(gate.gate_id)
            if gate.evaluator_id not in (None, self.descriptor.evaluator_id):
                raise ValidationError("gate evaluator identity differs from its descriptor")
            if gate.evaluator_version not in (None, self.descriptor.evaluator_version):
                raise ValidationError("gate evaluator version differs from its descriptor")
            if gate.status is not GateStatus.NOT_EVALUATED and (
                gate.evidence_input_hash != self.input_hash
                or gate.evidence_output_hash != self.output_hash
            ):
                raise ValidationError("gate PCM evidence differs from evaluator result context")
        for metric in self.metrics:
            if metric.name in metric_names:
                raise ValidationError("evaluator result metric names must be unique")
            metric_names.add(metric.name)
            if metric.candidate_id != self.candidate_id:
                raise ValidationError("metric candidate differs from evaluator result context")
            if (
                metric.evaluator != self.descriptor.evaluator_id
                or metric.evaluator_version != self.descriptor.evaluator_version
            ):
                raise ValidationError("metric evaluator identity differs from its descriptor")
        if self.evidence is not None:
            if (
                self.evidence.evaluator_id != self.descriptor.evaluator_id
                or self.evidence.evaluator_version != self.descriptor.evaluator_version
                or self.evidence.candidate_id != self.candidate_id
                or self.evidence.execution_id != self.execution_id
                or self.evidence.input_hash != self.input_hash
                or self.evidence.output_hash != self.output_hash
            ):
                raise ValidationError("evaluator evidence differs from result context")
            if self.evidence.calibration_status is not self.descriptor.calibration_status:
                raise ValidationError("evaluator evidence calibration differs from descriptor")
        if self.metrics and self.descriptor.status not in (
            EvaluatorStatus.UNAVAILABLE,
            EvaluatorStatus.BLOCKED,
        ) and (
            self.evidence is None or self.evidence.status is not EvaluatorEvidenceStatus.MEASURED
        ):
            raise ValidationError("evaluator measurements require MEASURED evidence")
        if self.descriptor.status in (EvaluatorStatus.UNAVAILABLE, EvaluatorStatus.BLOCKED):
            if any(gate.status is not GateStatus.NOT_EVALUATED for gate in self.gates):
                raise ValidationError("non-executable evaluator cannot return PASS or FAIL evidence")
            if any(metric.value is not None for metric in self.metrics):
                raise ValidationError("UNAVAILABLE evaluator cannot return a measurement")
            if self.evidence is not None and self.evidence.status is not EvaluatorEvidenceStatus.NOT_EVALUATED:
                raise ValidationError("non-executable evaluator cannot return measured evidence")

    def to_dict(self) -> dict[str, object]:
        return {
            "descriptor": self.descriptor.to_dict(),
            "candidate_id": self.candidate_id,
            "execution_id": self.execution_id,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "gates": [gate.to_dict() for gate in self.gates],
            "metrics": [metric.to_dict() for metric in self.metrics],
            "evidence": None if self.evidence is None else self.evidence.to_dict(),
        }


@runtime_checkable
class CandidateEvaluator(Protocol):
    @property
    def descriptor(self) -> EvaluatorDescriptor:
        ...

    def evaluate(self, context: EvaluationContext) -> EvaluatorResult:
        ...


@dataclass(frozen=True, slots=True)
class UnavailableEvaluator:
    descriptor: EvaluatorDescriptor

    def __post_init__(self) -> None:
        if self.descriptor.status not in (EvaluatorStatus.UNAVAILABLE, EvaluatorStatus.BLOCKED):
            raise ValidationError("UnavailableEvaluator requires UNAVAILABLE or BLOCKED status")

    def evaluate(self, context: EvaluationContext) -> EvaluatorResult:
        created_at = context.created_at or utc_now()
        evidence = EvaluatorEvidence(
            self.descriptor.evaluator_id,
            self.descriptor.evaluator_version,
            EvaluatorEvidenceStatus.NOT_EVALUATED,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            "not-evaluated/1",
            context.threshold_profile_version,
            self.descriptor.calibration_status,
            created_at,
            annotations=(("capability", self.descriptor.capability),),
            unavailable_reason=self.descriptor.unavailable_reason,
        )
        gates = ()
        if self.descriptor.required_gate_id is not None:
            gates = (
                GateDecision(
                    self.descriptor.required_gate_id,
                    GateKind.HARD,
                    GateStatus.NOT_EVALUATED,
                    self.descriptor.unavailable_reason or "evaluator unavailable",
                    (),
                    None,
                    self.descriptor.evaluator_id,
                    self.descriptor.evaluator_version,
                ),
            )
        return EvaluatorResult(
            self.descriptor,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            gates=gates,
            evidence=evidence,
        )


class EvaluatorRegistry:
    """Immutable kind-to-evaluator binding with result-contract enforcement."""

    def __init__(self, evaluators: Sequence[CandidateEvaluator]) -> None:
        by_kind: dict[EvaluatorKind, CandidateEvaluator] = {}
        evaluator_ids: set[str] = set()
        for evaluator in evaluators:
            descriptor = evaluator.descriptor
            if not isinstance(descriptor, EvaluatorDescriptor):
                raise ValidationError("evaluator must expose an EvaluatorDescriptor")
            if descriptor.kind in by_kind:
                raise ValidationError("evaluator kind must be unique")
            if descriptor.evaluator_id in evaluator_ids:
                raise ValidationError("evaluator identifier must be unique")
            by_kind[descriptor.kind] = evaluator
            evaluator_ids.add(descriptor.evaluator_id)
        self._evaluators = by_kind

    @property
    def descriptors(self) -> tuple[EvaluatorDescriptor, ...]:
        return tuple(
            self._evaluators[kind].descriptor
            for kind in EvaluatorKind
            if kind in self._evaluators
        )

    def evaluator_for(self, kind: EvaluatorKind) -> CandidateEvaluator:
        try:
            return self._evaluators[kind]
        except KeyError as exc:
            raise ValidationError(f"no evaluator is registered for {kind.value}") from exc

    def evaluate(self, kind: EvaluatorKind, context: EvaluationContext) -> EvaluatorResult:
        evaluator = self.evaluator_for(kind)
        result = evaluator.evaluate(context)
        if not isinstance(result, EvaluatorResult):
            raise ValidationError("evaluator must return EvaluatorResult")
        if result.descriptor != evaluator.descriptor:
            raise ValidationError("evaluator returned evidence for another descriptor")
        if (
            result.candidate_id != context.candidate_id
            or result.execution_id != context.execution_id
            or result.input_hash != context.input_hash
            or result.output_hash != context.output_hash
        ):
            raise ValidationError("evaluator result context mismatch")
        return result

    def evaluate_all(self, context: EvaluationContext) -> tuple[EvaluatorResult, ...]:
        return tuple(self.evaluate(descriptor.kind, context) for descriptor in self.descriptors)

    def to_dict(self) -> dict[str, object]:
        return {"evaluators": [descriptor.to_dict() for descriptor in self.descriptors]}


@dataclass(frozen=True, slots=True)
class ExternalEvaluatorRequest:
    """Hash-bound handoff for a future isolated phoneme/singer/backing runtime."""

    descriptor: EvaluatorDescriptor
    context: EvaluationContext
    schema_version: str = "vocal-repairer.external-evaluator-request/1.0"

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.external-evaluator-request/1.0":
            raise ValidationError("external evaluator request schema is unsupported")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "kind": self.descriptor.kind.value,
            "evaluator_id": self.descriptor.evaluator_id,
            "evaluator_version": self.descriptor.evaluator_version,
            "candidate_id": self.context.candidate_id,
            "execution_id": self.context.execution_id,
            "source_artifact_id": self.context.source_artifact_id,
            "candidate_artifact_id": self.context.candidate_artifact_id,
            "input_hash": self.context.input_hash,
            "output_hash": self.context.output_hash,
            "target_artifact_id": self.context.target_artifact_id,
            "target_hash": self.context.target_hash,
            "spans": self.context.spans.to_dict(),
            "target_phoneme": self.context.target_phoneme,
            "expected_phone_sequence": list(self.context.expected_phone_sequence),
            "phone_set": self.context.phone_set,
            "required_gate_id": self.descriptor.required_gate_id,
            "threshold_profile_version": self.context.threshold_profile_version,
        }

    @property
    def request_sha256(self) -> str:
        payload = json.dumps(
            self._body(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(payload).hexdigest().upper()

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "request_sha256": self.request_sha256}


@dataclass(frozen=True, slots=True)
class ExternalEvaluatorResponse:
    """Precomputed evidence returned by an independently qualified runtime."""

    request_sha256: str
    evidence: EvaluatorEvidence
    gates: tuple[GateDecision, ...] = ()
    metrics: tuple[MetricValue, ...] = ()
    provider_provenance: tuple[str, ...] = ()
    schema_version: str = "vocal-repairer.external-evaluator-response/1.0"

    def __post_init__(self) -> None:
        _sha256(self.request_sha256, "external evaluator request hash")
        if self.schema_version != "vocal-repairer.external-evaluator-response/1.0":
            raise ValidationError("external evaluator response schema is unsupported")
        if not self.provider_provenance:
            raise ValidationError("external evaluator response requires provider provenance")
        for item in self.provider_provenance:
            _nonempty(item, "external evaluator provider provenance")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "evidence": self.evidence.to_dict(),
            "gates": [gate.to_dict() for gate in self.gates],
            "metrics": [metric.to_dict() for metric in self.metrics],
            "provider_provenance": list(self.provider_provenance),
        }


@dataclass(frozen=True, slots=True)
class PrecomputedExternalEvaluator:
    """Consume only an already-produced, hash-bound response; execute nothing."""

    descriptor: EvaluatorDescriptor
    response: ExternalEvaluatorResponse | None = None

    def __post_init__(self) -> None:
        if self.descriptor.execution_mode not in {
            "EXTERNAL_EVIDENCE_ONLY",
            "ISOLATED_RUNTIME_EVIDENCE_ONLY",
        }:
            raise ValidationError("precomputed evaluator requires an external-evidence execution mode")

    def evaluate(self, context: EvaluationContext) -> EvaluatorResult:
        if self.response is None:
            return _not_evaluated_result(
                self.descriptor,
                context,
                "qualified external evaluator response was not supplied",
            )
        request = ExternalEvaluatorRequest(self.descriptor, context)
        if self.response.request_sha256 != request.request_sha256:
            raise ValidationError("external evaluator response request/version binding mismatch")
        result = EvaluatorResult(
            self.descriptor,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            self.response.gates,
            self.response.metrics,
            self.response.evidence,
        )
        return result


@dataclass(frozen=True, slots=True)
class F0Comparison:
    target_f0_hz: tuple[float | None, ...]
    candidate_f0_hz: tuple[float | None, ...]
    target_vuv: tuple[int | None, ...]
    candidate_vuv: tuple[int | None, ...]
    shared_voiced_mask: tuple[int, ...]
    f0_error_cents: tuple[float | None, ...]
    mean_absolute_error_cents: float | None
    contour_similarity: float | None
    vuv_mismatch_rate: float | None
    confidence: float
    invalid_frame_count: int


def compare_f0_contours(
    target_f0_hz: Sequence[float],
    candidate_f0_hz: Sequence[float],
    target_vuv: Sequence[int],
    candidate_vuv: Sequence[int],
) -> F0Comparison:
    """Compare aligned F0/VUV frames without applying an acceptance threshold."""

    frame_count = len(target_f0_hz)
    if frame_count < 1 or not (
        len(candidate_f0_hz) == len(target_vuv) == len(candidate_vuv) == frame_count
    ):
        raise ValidationError("F0 comparison inputs must be non-empty and frame aligned")
    normalized_target: list[float | None] = []
    normalized_candidate: list[float | None] = []
    normalized_target_vuv: list[int | None] = []
    normalized_candidate_vuv: list[int | None] = []
    shared_mask: list[int] = []
    errors: list[float | None] = []
    invalid = 0
    valid_vuv = 0
    vuv_mismatches = 0
    paired_logs: list[tuple[float, float]] = []

    for target_f0, candidate_f0, target_voice, candidate_voice in zip(
        target_f0_hz,
        candidate_f0_hz,
        target_vuv,
        candidate_vuv,
        strict=True,
    ):
        target_valid = (
            isinstance(target_f0, (int, float))
            and not isinstance(target_f0, bool)
            and math.isfinite(target_f0)
            and target_f0 >= 0.0
            and target_voice in (0, 1)
            and ((target_voice == 0 and target_f0 == 0.0) or (target_voice == 1 and target_f0 > 0.0))
        )
        candidate_valid = (
            isinstance(candidate_f0, (int, float))
            and not isinstance(candidate_f0, bool)
            and math.isfinite(candidate_f0)
            and candidate_f0 >= 0.0
            and candidate_voice in (0, 1)
            and ((candidate_voice == 0 and candidate_f0 == 0.0) or (candidate_voice == 1 and candidate_f0 > 0.0))
        )
        if not target_valid or not candidate_valid:
            invalid += 1
            normalized_target.append(float(target_f0) if target_valid else None)
            normalized_candidate.append(float(candidate_f0) if candidate_valid else None)
            normalized_target_vuv.append(int(target_voice) if target_valid else None)
            normalized_candidate_vuv.append(int(candidate_voice) if candidate_valid else None)
            shared_mask.append(0)
            errors.append(None)
            continue
        target_value = float(target_f0)
        candidate_value = float(candidate_f0)
        target_voiced = int(target_voice)
        candidate_voiced = int(candidate_voice)
        normalized_target.append(target_value)
        normalized_candidate.append(candidate_value)
        normalized_target_vuv.append(target_voiced)
        normalized_candidate_vuv.append(candidate_voiced)
        valid_vuv += 1
        if target_voiced != candidate_voiced:
            vuv_mismatches += 1
        shared = int(target_voiced == 1 and candidate_voiced == 1)
        shared_mask.append(shared)
        if shared:
            error = abs(1200.0 * math.log2(candidate_value / target_value))
            errors.append(error)
            paired_logs.append((math.log2(target_value), math.log2(candidate_value)))
        else:
            errors.append(None)

    finite_errors = [value for value in errors if value is not None]
    mean_error = sum(finite_errors) / len(finite_errors) if finite_errors else None
    contour_similarity: float | None = None
    if len(paired_logs) >= 2:
        target_mean = sum(item[0] for item in paired_logs) / len(paired_logs)
        candidate_mean = sum(item[1] for item in paired_logs) / len(paired_logs)
        numerator = sum(
            (target - target_mean) * (candidate - candidate_mean)
            for target, candidate in paired_logs
        )
        target_energy = sum((target - target_mean) ** 2 for target, _candidate in paired_logs)
        candidate_energy = sum((candidate - candidate_mean) ** 2 for _target, candidate in paired_logs)
        denominator = math.sqrt(target_energy * candidate_energy)
        if denominator > 0.0:
            contour_similarity = max(-1.0, min(1.0, numerator / denominator))
    confidence = len(paired_logs) / frame_count
    mismatch_rate = vuv_mismatches / valid_vuv if valid_vuv else None
    return F0Comparison(
        tuple(normalized_target),
        tuple(normalized_candidate),
        tuple(normalized_target_vuv),
        tuple(normalized_candidate_vuv),
        tuple(shared_mask),
        tuple(errors),
        mean_error,
        contour_similarity,
        mismatch_rate,
        confidence,
        invalid,
    )


def _not_evaluated_result(
    descriptor: EvaluatorDescriptor,
    context: EvaluationContext,
    reason: str,
) -> EvaluatorResult:
    evidence = EvaluatorEvidence(
        descriptor.evaluator_id,
        descriptor.evaluator_version,
        EvaluatorEvidenceStatus.NOT_EVALUATED,
        context.candidate_id,
        context.execution_id,
        context.input_hash,
        context.output_hash,
        "not-evaluated/1",
        context.threshold_profile_version,
        descriptor.calibration_status,
        context.created_at or utc_now(),
        annotations=(("capability", descriptor.capability),),
        unavailable_reason=reason,
    )
    gates: tuple[GateDecision, ...] = ()
    if descriptor.required_gate_id is not None:
        gates = (
            GateDecision(
                descriptor.required_gate_id,
                GateKind.HARD,
                GateStatus.NOT_EVALUATED,
                reason,
                (),
                None,
                descriptor.evaluator_id,
                descriptor.evaluator_version,
            ),
        )
    return EvaluatorResult(
        descriptor,
        context.candidate_id,
        context.execution_id,
        context.input_hash,
        context.output_hash,
        gates,
        (),
        evidence,
    )


def _diagnostic_metric(
    descriptor: EvaluatorDescriptor,
    context: EvaluationContext,
    name: str,
    value: float | int | bool | None,
    unit: str,
    *,
    unavailable_reason: str | None = None,
) -> MetricValue:
    return MetricValue(
        name,
        value,
        unit,
        descriptor.evaluator_id,
        descriptor.evaluator_version,
        descriptor.output_schema,
        context.threshold_profile_version,
        context.source_artifact_id,
        context.candidate_id,
        descriptor.cost_tier,
        True,
        unavailable_reason,
    )


@dataclass(frozen=True, slots=True)
class ModelFreeF0Evaluator:
    """Qualification-only PCM F0 comparison; never an acceptance gate."""

    descriptor: EvaluatorDescriptor = EvaluatorDescriptor(
        EvaluatorKind.F0,
        "vocal-repairer.evaluator.f0.zero-crossing-qualification",
        "1.0.0",
        EvaluatorStatus.EXPERIMENTAL,
        MetricCostTier.MID,
        None,
        "F0_CONTOUR_COMPARISON",
        ("target_pcm16", "candidate_pcm16", "render_span", "canonical_sample_rate"),
        "vocal-repairer.evaluator.f0-comparison/1.0",
        (
            "src/vocal_repairer/guide_pipeline/control_runtime.py",
            "vocal_repairer.synthetic_pcm_controls/1.0.0",
        ),
        False,
        "NOT_REQUIRED",
        "IN_PROCESS_MODEL_FREE_QUALIFICATION",
        CalibrationStatus.UNCALIBRATED,
        None,
    )

    def evaluate(self, context: EvaluationContext) -> EvaluatorResult:
        if context.target is None or context.target_artifact_id is None:
            return _not_evaluated_result(
                self.descriptor,
                context,
                "aligned Original Vocal target PCM is unavailable",
            )
        span = context.spans.render_span
        target_span = context.target_sample_span or span
        try:
            if (
                context.target.sample_rate != context.candidate.sample_rate
                or target_span.end_sample > context.target.frame_count
                or span.end_sample > context.candidate.frame_count
            ):
                raise ValidationError("target and Candidate do not share the render-span sample timeline")
            target = downmix_to_mono(slice_audio(context.target, target_span))
            candidate = downmix_to_mono(slice_audio(context.candidate, span))
            extractor = DeterministicPcmControlExtractor()
            target_payload = extractor.extract(
                target,
                render_span=span,
                source_artifact_id=context.target_artifact_id,
            )
            candidate_payload = extractor.extract(
                candidate,
                render_span=span,
                source_artifact_id=context.candidate_artifact_id,
            )
            target_frames = target_payload.verified_frames()
            candidate_frames = candidate_payload.verified_frames()
            comparison = compare_f0_contours(
                target_frames.f0_hz,
                candidate_frames.f0_hz,
                target_frames.vuv,
                candidate_frames.vuv,
            )
        except ValidationError as exc:
            return _not_evaluated_result(self.descriptor, context, str(exc))

        observations = (
            EvaluatorObservation("target_f0", "Hz", comparison.target_f0_hz),
            EvaluatorObservation("candidate_f0", "Hz", comparison.candidate_f0_hz),
            EvaluatorObservation("target_vuv", "binary", comparison.target_vuv),
            EvaluatorObservation("candidate_vuv", "binary", comparison.candidate_vuv),
            EvaluatorObservation("voiced_mask", "binary", comparison.shared_voiced_mask),
            EvaluatorObservation("f0_error", "cents_absolute", comparison.f0_error_cents),
            EvaluatorObservation("contour_similarity", "pearson_log2_f0", (comparison.contour_similarity,)),
            EvaluatorObservation("confidence", "shared_voiced_frame_fraction", (comparison.confidence,)),
            EvaluatorObservation("invalid_frame_count", "frames", (comparison.invalid_frame_count,)),
            EvaluatorObservation("vuv_mismatch_rate", "fraction", (comparison.vuv_mismatch_rate,)),
        )
        runtime = target_payload.artifacts.f0.extraction_runtime
        evidence = EvaluatorEvidence(
            self.descriptor.evaluator_id,
            self.descriptor.evaluator_version,
            EvaluatorEvidenceStatus.MEASURED,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            self.descriptor.output_schema,
            context.threshold_profile_version,
            CalibrationStatus.UNCALIBRATED,
            context.created_at or utc_now(),
            observations,
            (
                ("target_artifact_id", context.target_artifact_id),
                ("target_pcm_sha256", context.target_hash or "0" * 64),
                ("extractor_id", runtime.extractor_id),
                ("extractor_version", runtime.extractor_version),
                ("runtime_sha256", runtime.runtime_sha256),
                ("parameters_sha256", runtime.parameters_sha256),
                ("production_eligible", "false"),
            ),
        )
        metrics = (
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_mean_absolute_error_cents",
                comparison.mean_absolute_error_cents,
                "cents_absolute",
                unavailable_reason=None if comparison.mean_absolute_error_cents is not None else "no shared valid voiced frames",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_contour_similarity",
                comparison.contour_similarity,
                "pearson_log2_f0",
                unavailable_reason=None if comparison.contour_similarity is not None else "contour variance is insufficient",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_vuv_mismatch_rate",
                comparison.vuv_mismatch_rate,
                "fraction",
                unavailable_reason=None if comparison.vuv_mismatch_rate is not None else "no valid VUV frames",
            ),
            _diagnostic_metric(self.descriptor, context, "f0_confidence", comparison.confidence, "shared_voiced_frame_fraction"),
            _diagnostic_metric(self.descriptor, context, "f0_invalid_frame_count", comparison.invalid_frame_count, "frames"),
        )
        return EvaluatorResult(
            self.descriptor,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            (),
            metrics,
            evidence,
        )


@dataclass(frozen=True, slots=True)
class CurrentReferenceF0PreservationEvaluator:
    """Compare a Self-Donor Candidate to its frozen Current Corrupted base.

    This is preservation-only evidence.  It deliberately does not use
    Original Vocal, and it cannot establish phoneme correctness or a clean
    target match.
    """

    descriptor: EvaluatorDescriptor = EvaluatorDescriptor(
        EvaluatorKind.F0,
        "vocal-repairer.evaluator.f0.current-reference-preservation",
        "1.1.0",
        EvaluatorStatus.EXPERIMENTAL,
        MetricCostTier.MID,
        None,
        "CURRENT_CORRUPTED_F0_PRESERVATION",
        (
            "current_corrupted_pcm16",
            "candidate_pcm16",
            "acoustic_contamination_span",
            "canonical_sample_rate",
        ),
        "vocal-repairer.evaluator.f0-preservation/1.1",
        (
            "src/vocal_repairer/guide_pipeline/control_runtime.py",
            "vocal_repairer.synthetic_pcm_controls/1.0.0",
        ),
        False,
        "NOT_REQUIRED",
        "IN_PROCESS_MODEL_FREE_QUALIFICATION",
        CalibrationStatus.UNCALIBRATED,
        None,
    )

    def evaluate(self, context: EvaluationContext) -> EvaluatorResult:
        span = context.acoustic_contamination_span
        try:
            if span is None:
                raise ValidationError("Current-reference F0 preservation requires acoustic contamination span")
            if (
                context.source.sample_rate != context.candidate.sample_rate
                or context.source.channels != context.candidate.channels
                or context.source.frame_count != context.candidate.frame_count
                or span.end_sample > context.source.frame_count
            ):
                raise ValidationError("Current Corrupted and Candidate do not share one exact timeline")
            reference = downmix_to_mono(slice_audio(context.source, span))
            candidate = downmix_to_mono(slice_audio(context.candidate, span))
            extractor = DeterministicPcmControlExtractor()
            reference_payload = extractor.extract(
                reference,
                render_span=span,
                source_artifact_id=context.source_artifact_id,
            )
            candidate_payload = extractor.extract(
                candidate,
                render_span=span,
                source_artifact_id=context.candidate_artifact_id,
            )
            reference_frames = reference_payload.verified_frames()
            candidate_frames = candidate_payload.verified_frames()
            comparison = compare_f0_contours(
                reference_frames.f0_hz,
                candidate_frames.f0_hz,
                reference_frames.vuv,
                candidate_frames.vuv,
            )
        except ValidationError as exc:
            return _not_evaluated_result(self.descriptor, context, str(exc))

        observations = (
            EvaluatorObservation("current_reference_f0", "Hz", comparison.target_f0_hz),
            EvaluatorObservation("candidate_f0", "Hz", comparison.candidate_f0_hz),
            EvaluatorObservation("current_reference_vuv", "binary", comparison.target_vuv),
            EvaluatorObservation("candidate_vuv", "binary", comparison.candidate_vuv),
            EvaluatorObservation("voiced_mask", "binary", comparison.shared_voiced_mask),
            EvaluatorObservation("f0_error", "cents_absolute", comparison.f0_error_cents),
            EvaluatorObservation("contour_similarity", "pearson_log2_f0", (comparison.contour_similarity,)),
            EvaluatorObservation("confidence", "shared_voiced_frame_fraction", (comparison.confidence,)),
            EvaluatorObservation("invalid_frame_count", "frames", (comparison.invalid_frame_count,)),
            EvaluatorObservation("vuv_mismatch_rate", "fraction", (comparison.vuv_mismatch_rate,)),
        )
        runtime = reference_payload.artifacts.f0.extraction_runtime
        evidence = EvaluatorEvidence(
            self.descriptor.evaluator_id,
            self.descriptor.evaluator_version,
            EvaluatorEvidenceStatus.MEASURED,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            self.descriptor.output_schema,
            context.threshold_profile_version,
            CalibrationStatus.UNCALIBRATED,
            context.created_at or utc_now(),
            observations,
            (
                ("reference_role", "CURRENT_CORRUPTED"),
                ("reference_artifact_id", context.source_artifact_id),
                ("reference_pcm_sha256", context.input_hash),
                ("clean_target_audio", "NOT_PROVIDED"),
                ("preservation_only", "true"),
                ("measurement_scope", "ACOUSTIC_CONTAMINATION_SPAN_ONLY"),
                ("event_f0_claim", "NONE_UNLESS_SHARED_VOICED_FRAMES_EXIST_IN_SCOPE"),
                ("extractor_id", runtime.extractor_id),
                ("extractor_version", runtime.extractor_version),
                ("runtime_sha256", runtime.runtime_sha256),
                ("parameters_sha256", runtime.parameters_sha256),
                ("production_eligible", "false"),
            ),
        )
        metrics = (
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_preservation_mean_absolute_error_cents",
                comparison.mean_absolute_error_cents,
                "cents_absolute",
                unavailable_reason=None if comparison.mean_absolute_error_cents is not None else "no shared valid voiced frames",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_preservation_contour_similarity",
                comparison.contour_similarity,
                "pearson_log2_f0",
                unavailable_reason=None if comparison.contour_similarity is not None else "contour variance is insufficient",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_preservation_vuv_mismatch_rate",
                comparison.vuv_mismatch_rate,
                "fraction",
                unavailable_reason=None if comparison.vuv_mismatch_rate is not None else "no valid VUV frames",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_preservation_confidence",
                comparison.confidence,
                "shared_voiced_frame_fraction",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "f0_preservation_invalid_frame_count",
                comparison.invalid_frame_count,
                "frames",
            ),
        )
        return EvaluatorResult(
            self.descriptor,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            (),
            metrics,
            evidence,
        )


def _transition_residual(source: PCM16Audio, candidate: PCM16Audio, boundary: int) -> float | None:
    if boundary <= 0 or boundary >= source.frame_count:
        return None
    residual = 0
    for channel in range(source.channels):
        left = (boundary - 1) * source.channels + channel
        right = boundary * source.channels + channel
        source_step = int(source.samples[right]) - int(source.samples[left])
        candidate_step = int(candidate.samples[right]) - int(candidate.samples[left])
        residual = max(residual, abs(candidate_step - source_step))
    return float(residual)


def _rms(audio: PCM16Audio, span: SampleSpan) -> float:
    values = audio.samples[span.start_sample * audio.channels : span.end_sample * audio.channels]
    return math.sqrt(sum(float(value) ** 2 for value in values) / len(values)) / 32768.0


def _rms_transition_residual(
    source: PCM16Audio,
    candidate: PCM16Audio,
    boundary: int,
    window: int,
) -> float | None:
    if window < 1 or boundary - window < 0 or boundary + window > source.frame_count:
        return None
    left = SampleSpan(boundary - window, boundary)
    right = SampleSpan(boundary, boundary + window)
    source_transition = _rms(source, right) - _rms(source, left)
    candidate_transition = _rms(candidate, right) - _rms(candidate, left)
    return abs(candidate_transition - source_transition)


def _anchor_rms_error(source: PCM16Audio, candidate: PCM16Audio, span: SampleSpan) -> float:
    start = span.start_sample * source.channels
    end = span.end_sample * source.channels
    error = sum(
        (int(candidate.samples[index]) - int(source.samples[index])) ** 2
        for index in range(start, end)
    )
    return math.sqrt(error / (end - start)) / 32768.0


@dataclass(frozen=True, slots=True)
class AcousticBoundaryEvaluator:
    """Measure boundary/anchor residuals; acceptance remains uncalibrated."""

    descriptor: EvaluatorDescriptor = EvaluatorDescriptor(
        EvaluatorKind.BOUNDARY,
        "vocal-repairer.evaluator.boundary.pcm-transition",
        "1.0.0",
        EvaluatorStatus.EXPERIMENTAL,
        MetricCostTier.MID,
        None,
        "ACOUSTIC_BOUNDARY_MEASUREMENT",
        ("source_pcm16", "candidate_pcm16", "repair_spans", "optional_stable_anchors"),
        "vocal-repairer.evaluator.boundary-measurement/1.0",
        ("src/vocal_repairer/evaluators.py", "DIRECT_PCM_TRANSITION_V1"),
        False,
        "NOT_REQUIRED",
        "IN_PROCESS_MODEL_FREE",
        CalibrationStatus.UNCALIBRATED,
        "boundary_integrity",
    )

    def evaluate(self, context: EvaluationContext) -> EvaluatorResult:
        source = context.source
        candidate = context.candidate
        spans = context.spans
        if (
            source.sample_rate != candidate.sample_rate
            or source.channels != candidate.channels
            or source.frame_count != candidate.frame_count
        ):
            return _not_evaluated_result(self.descriptor, context, "source/Candidate PCM dimensions differ")
        for name, span in (
            ("coarse_phone_span", context.coarse_phone_span),
            ("acoustic_contamination_span", context.acoustic_contamination_span),
        ):
            if span is not None and not spans.render_span.contains(span):
                return _not_evaluated_result(self.descriptor, context, f"{name} is outside render_span")
        if (
            context.coarse_phone_span is not None
            and context.acoustic_contamination_span is not None
            and not context.acoustic_contamination_span.contains(context.coarse_phone_span)
        ):
            return _not_evaluated_result(
                self.descriptor,
                context,
                "acoustic_contamination_span does not contain coarse_phone_span",
            )
        if context.stable_left_anchor is not None and (
            context.stable_left_anchor.end_sample > spans.blend_span.start_sample
            or context.stable_left_anchor.end_sample > source.frame_count
        ):
            return _not_evaluated_result(self.descriptor, context, "stable_left_anchor overlaps blend_span")
        if context.stable_right_anchor is not None and (
            context.stable_right_anchor.start_sample < spans.blend_span.end_sample
            or context.stable_right_anchor.end_sample > source.frame_count
        ):
            return _not_evaluated_result(self.descriptor, context, "stable_right_anchor overlaps blend_span or timeline")

        left_boundary = spans.blend_span.start_sample
        right_boundary = spans.blend_span.end_sample
        left_waveform = _transition_residual(source, candidate, left_boundary)
        right_waveform = _transition_residual(source, candidate, right_boundary)
        left_window = min(
            spans.semantic_span.start_sample - spans.blend_span.start_sample,
            spans.blend_span.start_sample - spans.render_span.start_sample,
        )
        right_window = min(
            spans.blend_span.end_sample - spans.semantic_span.end_sample,
            spans.render_span.end_sample - spans.blend_span.end_sample,
        )
        left_rms = _rms_transition_residual(source, candidate, left_boundary, left_window)
        right_rms = _rms_transition_residual(source, candidate, right_boundary, right_window)
        left_anchor_error = (
            None
            if context.stable_left_anchor is None
            else _anchor_rms_error(source, candidate, context.stable_left_anchor)
        )
        right_anchor_error = (
            None
            if context.stable_right_anchor is None
            else _anchor_rms_error(source, candidate, context.stable_right_anchor)
        )
        waveform_values = tuple(value for value in (left_waveform, right_waveform) if value is not None)
        rms_values = tuple(value for value in (left_rms, right_rms) if value is not None)
        if not waveform_values and not rms_values:
            return _not_evaluated_result(self.descriptor, context, "repair spans contain no measurable boundary context")
        anchor_values = tuple(value for value in (left_anchor_error, right_anchor_error) if value is not None)
        expected_measurements = 4 + int(context.stable_left_anchor is not None) + int(context.stable_right_anchor is not None)
        valid_measurements = len(waveform_values) + len(rms_values) + len(anchor_values)
        confidence = valid_measurements / expected_measurements
        waveform_max = max(waveform_values) if waveform_values else None
        rms_max = max(rms_values) if rms_values else None
        anchor_max = max(anchor_values) if anchor_values else None
        evidence = EvaluatorEvidence(
            self.descriptor.evaluator_id,
            self.descriptor.evaluator_version,
            EvaluatorEvidenceStatus.MEASURED,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            self.descriptor.output_schema,
            context.threshold_profile_version,
            CalibrationStatus.UNCALIBRATED,
            context.created_at or utc_now(),
            (
                EvaluatorObservation("waveform_transition_residual", "pcm16_delta", (left_waveform, right_waveform)),
                EvaluatorObservation("rms_transition_residual", "linear_rms", (left_rms, right_rms)),
                EvaluatorObservation("anchor_rms_error", "linear_rms", (left_anchor_error, right_anchor_error)),
                EvaluatorObservation("confidence", "measurement_coverage_fraction", (confidence,)),
            ),
            (
                ("threshold_policy", "NO_NUMERIC_THRESHOLD_UNCALIBRATED"),
                ("boundary_source", "BLEND_SPAN_EDGES"),
                ("anchor_source", "EXPLICIT" if anchor_values else "NOT_SUPPLIED"),
                ("f0_continuity", "NOT_EVALUATED_SEPARATE_F0_EVIDENCE"),
                ("spectral_transition", "NOT_EVALUATED_NO_QUALIFIED_RUNTIME"),
            ),
        )
        threshold = ThresholdProvenance(
            "boundary-integrity-acceptance",
            ThresholdSource.UNKNOWN,
            CalibrationStatus.UNCALIBRATED,
            context.threshold_profile_version,
        )
        gate = GateDecision(
            "boundary_integrity",
            GateKind.HARD,
            GateStatus.NOT_EVALUATED,
            "boundary measurements exist but the acceptance threshold is UNCALIBRATED",
            (),
            threshold,
            self.descriptor.evaluator_id,
            self.descriptor.evaluator_version,
        )
        metrics = (
            _diagnostic_metric(
                self.descriptor,
                context,
                "boundary_waveform_residual_max",
                waveform_max,
                "pcm16_delta",
                unavailable_reason=None if waveform_max is not None else "waveform boundary unavailable",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "boundary_rms_transition_residual_max",
                rms_max,
                "linear_rms",
                unavailable_reason=None if rms_max is not None else "RMS boundary window unavailable",
            ),
            _diagnostic_metric(
                self.descriptor,
                context,
                "boundary_anchor_rms_error_max",
                anchor_max,
                "linear_rms",
                unavailable_reason=None if anchor_max is not None else "stable anchors were not supplied",
            ),
            _diagnostic_metric(self.descriptor, context, "boundary_confidence", confidence, "measurement_coverage_fraction"),
        )
        return EvaluatorResult(
            self.descriptor,
            context.candidate_id,
            context.execution_id,
            context.input_hash,
            context.output_hash,
            (gate,),
            metrics,
            evidence,
        )


def _unavailable(
    kind: EvaluatorKind,
    evaluator_id: str,
    cost_tier: MetricCostTier,
    *,
    capability: str | None = None,
    input_requirements: tuple[str, ...] = ("qualified_external_evidence",),
    output_schema: str = "vocal-repairer.evaluator-evidence/1.0",
    reason: str = "no qualified model-independent evaluator implementation is installed",
    model_required: bool = True,
    model_status: str = "NOT_QUALIFIED",
    execution_mode: str = "ISOLATED_RUNTIME_INTERFACE_ONLY",
    required_gate_id: str | None = None,
    status: EvaluatorStatus = EvaluatorStatus.UNAVAILABLE,
) -> UnavailableEvaluator:
    return UnavailableEvaluator(
        EvaluatorDescriptor(
            kind,
            evaluator_id,
            "unimplemented/1",
            status,
            cost_tier,
            reason,
            capability or f"{kind.value}_EVALUATION",
            input_requirements,
            output_schema,
            ("src/vocal_repairer/evaluators.py", "INTERFACE_ONLY"),
            model_required,
            model_status,
            execution_mode,
            CalibrationStatus.UNCALIBRATED,
            required_gate_id,
        )
    )


DEFAULT_EVALUATOR_REGISTRY = EvaluatorRegistry(
    (
        _unavailable(EvaluatorKind.PHONEME, "vocal-repairer.evaluator.phoneme", MetricCostTier.EXPENSIVE),
        _unavailable(EvaluatorKind.F0, "vocal-repairer.evaluator.f0", MetricCostTier.MID),
        _unavailable(
            EvaluatorKind.SINGER_SIMILARITY,
            "vocal-repairer.evaluator.singer-similarity",
            MetricCostTier.EXPENSIVE,
        ),
        _unavailable(
            EvaluatorKind.BACKING_PRESERVATION,
            "vocal-repairer.evaluator.backing-preservation",
            MetricCostTier.EXPENSIVE,
        ),
        _unavailable(EvaluatorKind.BOUNDARY, "vocal-repairer.evaluator.boundary", MetricCostTier.MID),
    )
)


PHASE2D_EVALUATOR_REGISTRY = EvaluatorRegistry(
    (
        _unavailable(
            EvaluatorKind.PHONEME,
            "vocal-repairer.evaluator.phoneme.ja-singing-boundary",
            MetricCostTier.EXPENSIVE,
            capability="PHONEME_CORRECTION_EVIDENCE",
            input_requirements=(
                "candidate_pcm16",
                "target_phoneme",
                "expected_phone_sequence",
                "phone_set",
                "qualified_provider_provenance",
            ),
            output_schema="vocal-repairer.evaluator.phoneme-evidence/1.0",
            reason="no qualified Japanese singing phoneme evaluator is configured",
            model_required=True,
            model_status="NO_QUALIFIED_MODEL_OR_RUNTIME",
            required_gate_id="phoneme_correction",
        ),
        ModelFreeF0Evaluator(),
        _unavailable(
            EvaluatorKind.SINGER_SIMILARITY,
            "vocal-repairer.evaluator.singer-similarity.boundary",
            MetricCostTier.EXPENSIVE,
            capability="SINGING_IDENTITY_SIMILARITY",
            input_requirements=(
                "target_singer_reference_pcm",
                "candidate_pcm16",
                "same_singer_singing_qualified_provider",
            ),
            output_schema="vocal-repairer.evaluator.singer-similarity-evidence/1.0",
            reason="speech embeddings are not accepted as singing-identity proof and no qualified singer runtime is approved",
            model_required=True,
            model_status="BLOCKED_NO_SINGING_QUALIFICATION",
            status=EvaluatorStatus.BLOCKED,
        ),
        _unavailable(
            EvaluatorKind.BACKING_PRESERVATION,
            "vocal-repairer.evaluator.backing-preservation.boundary",
            MetricCostTier.EXPENSIVE,
            capability="BACKING_DAMAGE_MEASUREMENT",
            input_requirements=(
                "original_backing_evidence",
                "candidate_reinsertion_pcm",
                "alignment_provenance",
            ),
            output_schema="vocal-repairer.evaluator.backing-preservation-evidence/1.0",
            reason="Phase 1 dry-vocal projects contain no qualified backing reference or reinsertion evidence",
            model_required=False,
            model_status="NOT_REQUIRED",
            execution_mode="INTERFACE_ONLY_MISSING_BACKING_INPUT",
            required_gate_id="severe_backing_destruction",
        ),
        AcousticBoundaryEvaluator(),
    )
)


SELF_DONOR_EVALUATOR_REGISTRY = EvaluatorRegistry(
    (
        PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.PHONEME),
        CurrentReferenceF0PreservationEvaluator(),
        PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.SINGER_SIMILARITY),
        PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.BACKING_PRESERVATION),
        PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.BOUNDARY),
    )
)


__all__ = [
    "CandidateEvaluator",
    "AcousticBoundaryEvaluator",
    "CurrentReferenceF0PreservationEvaluator",
    "DEFAULT_EVALUATOR_REGISTRY",
    "F0Comparison",
    "EvaluationContext",
    "EvaluatorDescriptor",
    "EvaluatorKind",
    "EvaluatorRegistry",
    "EvaluatorResult",
    "EvaluatorStatus",
    "ExternalEvaluatorRequest",
    "ExternalEvaluatorResponse",
    "ModelFreeF0Evaluator",
    "PHASE2D_EVALUATOR_REGISTRY",
    "SELF_DONOR_EVALUATOR_REGISTRY",
    "PrecomputedExternalEvaluator",
    "UnavailableEvaluator",
    "compare_f0_contours",
]
