"""Evaluator qualification metadata and external-evidence admission boundary.

Profiles describe what a provider would need to prove; they do not execute,
download, initialize, or approve a model.  Measured values remain exclusively
inside the existing ``EvaluatorEvidence`` envelope.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
import json
import re

from .errors import ValidationError
from .evaluators import (
    EvaluationContext,
    EvaluatorDescriptor,
    EvaluatorKind,
    EvaluatorRegistry,
    EvaluatorResult,
    EvaluatorStatus,
    ExternalEvaluatorRequest,
    ExternalEvaluatorResponse,
    PHASE2D_EVALUATOR_REGISTRY,
)
from .quality import CalibrationStatus, EvaluatorEvidenceStatus


QUALIFICATION_PROFILE_SCHEMA_VERSION = "vocal-repairer.evaluator-qualification-profile/1.0"
QUALIFICATION_MATRIX_SCHEMA_VERSION = "vocal-repairer.evaluator-qualification-matrix/1.0"
_SHA256 = re.compile(r"^[0-9A-F]{64}$")


def _nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} cannot be empty")


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest().upper()


class SingingQualification(StrEnum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNQUALIFIED = "UNQUALIFIED"
    BLOCKED = "BLOCKED"
    QUALIFIED = "QUALIFIED"


@dataclass(frozen=True, slots=True)
class EvaluatorQualificationProfile:
    profile_id: str
    profile_version: str
    evaluator_id: str
    evaluator_version: str
    kind: EvaluatorKind
    capability_status: EvaluatorStatus
    domain: str
    domain_qualification: str
    singing_qualification: SingingQualification
    model_identity: tuple[tuple[str, str], ...]
    runtime_identity: tuple[tuple[str, str], ...]
    reference_requirements: tuple[str, ...]
    required_observations: tuple[str, ...]
    provenance_requirements: tuple[str, ...]
    output_schema: str
    calibration_status: CalibrationStatus
    production_ready: bool
    blocker_codes: tuple[str, ...]
    schema_version: str = QUALIFICATION_PROFILE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.profile_id, "qualification profile_id"),
            (self.profile_version, "qualification profile_version"),
            (self.evaluator_id, "qualification evaluator_id"),
            (self.evaluator_version, "qualification evaluator_version"),
            (self.domain, "qualification domain"),
            (self.domain_qualification, "domain_qualification"),
            (self.output_schema, "qualification output_schema"),
        ):
            _nonempty(value, field)
        if self.schema_version != QUALIFICATION_PROFILE_SCHEMA_VERSION:
            raise ValidationError("evaluator qualification profile schema is unsupported")
        for pairs, field in (
            (self.model_identity, "model_identity"),
            (self.runtime_identity, "runtime_identity"),
        ):
            names: set[str] = set()
            for name, value in pairs:
                _nonempty(name, f"{field} name")
                _nonempty(value, f"{field} value")
                if name in names:
                    raise ValidationError(f"{field} keys must be unique")
                names.add(name)
        for values, field in (
            (self.reference_requirements, "reference_requirements"),
            (self.required_observations, "required_observations"),
            (self.provenance_requirements, "provenance_requirements"),
            (self.blocker_codes, "blocker_codes"),
        ):
            if not values:
                raise ValidationError(f"{field} cannot be empty")
            if len(values) != len(set(values)):
                raise ValidationError(f"{field} must be unique")
            for value in values:
                _nonempty(value, field)
        if self.production_ready:
            raise ValidationError("Phase 2-E cannot declare an evaluator production ready")
        if self.calibration_status is not CalibrationStatus.UNCALIBRATED:
            raise ValidationError("Phase 2-E qualification profiles must remain UNCALIBRATED")
        if self.singing_qualification is SingingQualification.QUALIFIED:
            raise ValidationError("Phase 2-E has no qualified singing model")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "profile_version": self.profile_version,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "kind": self.kind.value,
            "capability_status": self.capability_status.value,
            "domain": self.domain,
            "domain_qualification": self.domain_qualification,
            "singing_qualification": self.singing_qualification.value,
            "model_identity": {name: value for name, value in self.model_identity},
            "runtime_identity": {name: value for name, value in self.runtime_identity},
            "reference_requirements": list(self.reference_requirements),
            "required_observations": list(self.required_observations),
            "provenance_requirements": list(self.provenance_requirements),
            "output_schema": self.output_schema,
            "calibration_status": self.calibration_status.value,
            "production_ready": self.production_ready,
            "blocker_codes": list(self.blocker_codes),
        }

    @property
    def profile_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "profile_sha256": self.profile_sha256}


@dataclass(frozen=True, slots=True)
class EvaluatorQualificationRegistry:
    profiles: tuple[EvaluatorQualificationProfile, ...]

    def __post_init__(self) -> None:
        keys = [(profile.evaluator_id, profile.evaluator_version) for profile in self.profiles]
        if not self.profiles or len(keys) != len(set(keys)):
            raise ValidationError("qualification profiles must have unique evaluator identities")

    def validate_against(self, registry: EvaluatorRegistry) -> None:
        descriptors = {
            (descriptor.evaluator_id, descriptor.evaluator_version): descriptor
            for descriptor in registry.descriptors
        }
        if set(descriptors) != {
            (profile.evaluator_id, profile.evaluator_version) for profile in self.profiles
        }:
            raise ValidationError("qualification profiles differ from evaluator registry")
        for profile in self.profiles:
            descriptor = descriptors[(profile.evaluator_id, profile.evaluator_version)]
            if (
                profile.kind is not descriptor.kind
                or profile.capability_status is not descriptor.status
                or profile.output_schema != descriptor.output_schema
                or profile.calibration_status is not descriptor.calibration_status
            ):
                raise ValidationError("qualification profile differs from evaluator descriptor")

    @property
    def registry_sha256(self) -> str:
        return _canonical_sha256([profile.to_dict() for profile in self.profiles])

    def profile_for(self, descriptor: EvaluatorDescriptor) -> EvaluatorQualificationProfile:
        return self.profile_for_identity(descriptor.evaluator_id, descriptor.evaluator_version)

    def profile_for_identity(
        self,
        evaluator_id: str,
        evaluator_version: str,
    ) -> EvaluatorQualificationProfile:
        for profile in self.profiles:
            if (
                profile.evaluator_id == evaluator_id
                and profile.evaluator_version == evaluator_version
            ):
                return profile
        raise ValidationError("qualification profile is missing for evaluator")


def validate_qualified_external_response(
    profile: EvaluatorQualificationProfile,
    response: ExternalEvaluatorResponse,
) -> None:
    """Admit only evidence explicitly bound to a matching qualification profile."""

    evidence = response.evidence
    if (
        evidence.evaluator_id != profile.evaluator_id
        or evidence.evaluator_version != profile.evaluator_version
        or evidence.metric_version != profile.output_schema
        or evidence.calibration_status is not profile.calibration_status
    ):
        raise ValidationError("external evidence differs from qualification profile")
    if evidence.status is EvaluatorEvidenceStatus.NOT_EVALUATED:
        return
    if profile.capability_status in (EvaluatorStatus.UNAVAILABLE, EvaluatorStatus.BLOCKED):
        raise ValidationError("blocked or unavailable qualification profile cannot admit measurements")
    annotations = dict(evidence.annotations)
    if annotations.get("qualification_profile_sha256") != profile.profile_sha256:
        raise ValidationError("external evidence lacks exact qualification profile binding")
    observed = {item.name for item in evidence.observations}
    missing = set(profile.required_observations) - observed
    if missing:
        raise ValidationError(
            "qualified external evidence is missing observations: " + ", ".join(sorted(missing))
        )
    provenance = set(response.provider_provenance)
    for requirement in profile.provenance_requirements:
        prefix = requirement + "="
        if not any(item.startswith(prefix) and item[len(prefix):].strip() for item in provenance):
            raise ValidationError(f"external evaluator provenance is missing {requirement}")


def admit_qualified_external_response(
    profile: EvaluatorQualificationProfile,
    descriptor: EvaluatorDescriptor,
    context: EvaluationContext,
    response: ExternalEvaluatorResponse,
) -> EvaluatorResult:
    """Build a result only after request, profile, and evidence closure succeeds.

    This is the Phase 2-E admission boundary for future isolated evaluator
    runtimes.  It consumes an already-produced response and never starts a
    process, imports a provider runtime, or loads a model.
    """

    if (
        profile.evaluator_id != descriptor.evaluator_id
        or profile.evaluator_version != descriptor.evaluator_version
        or profile.kind is not descriptor.kind
        or profile.capability_status is not descriptor.status
        or profile.output_schema != descriptor.output_schema
        or profile.calibration_status is not descriptor.calibration_status
    ):
        raise ValidationError("qualification profile differs from evaluator descriptor")
    request = ExternalEvaluatorRequest(descriptor, context)
    if response.request_sha256 != request.request_sha256:
        raise ValidationError("external evaluator response request/version binding mismatch")
    validate_qualified_external_response(profile, response)
    if response.evidence.threshold_version != context.threshold_profile_version:
        raise ValidationError("external evaluator evidence threshold/context mismatch")
    if response.evidence.status is EvaluatorEvidenceStatus.MEASURED:
        requirements = set(profile.reference_requirements)
        if "original_vocal_pcm" in requirements and context.target is None:
            raise ValidationError("qualified F0 evidence requires Original Vocal reference audio")
        if (
            {"expected_phone", "expected_phone_sequence", "phone_set"} & requirements
            and (
                context.target_phoneme is None
                or not context.expected_phone_sequence
                or context.phone_set is None
            )
        ):
            raise ValidationError("qualified phoneme evidence requires explicit phone references")
        unsupported = requirements & {
            "enrollment_reference_hashes",
            "same_singer_singing_reference",
            "original_backing_hash",
            "candidate_reinsertion_hash",
            "alignment_provenance",
        }
        if unsupported:
            raise ValidationError(
                "current evaluation context cannot satisfy qualified external references: "
                + ", ".join(sorted(unsupported))
            )
    return EvaluatorResult(
        descriptor,
        context.candidate_id,
        context.execution_id,
        context.input_hash,
        context.output_hash,
        response.gates,
        response.metrics,
        response.evidence,
    )


def _profile(
    descriptor: EvaluatorDescriptor,
    *,
    domain: str,
    domain_qualification: str,
    singing_qualification: SingingQualification,
    model_identity: tuple[tuple[str, str], ...],
    runtime_identity: tuple[tuple[str, str], ...],
    reference_requirements: tuple[str, ...],
    required_observations: tuple[str, ...],
    provenance_requirements: tuple[str, ...],
    blocker_codes: tuple[str, ...],
) -> EvaluatorQualificationProfile:
    return EvaluatorQualificationProfile(
        f"{descriptor.evaluator_id}.phase2e",
        "1.0.0",
        descriptor.evaluator_id,
        descriptor.evaluator_version,
        descriptor.kind,
        descriptor.status,
        domain,
        domain_qualification,
        singing_qualification,
        model_identity,
        runtime_identity,
        reference_requirements,
        required_observations,
        provenance_requirements,
        descriptor.output_schema,
        descriptor.calibration_status,
        False,
        blocker_codes,
    )


_DESCRIPTORS = {descriptor.kind: descriptor for descriptor in PHASE2D_EVALUATOR_REGISTRY.descriptors}

PHASE2E_QUALIFICATION_REGISTRY = EvaluatorQualificationRegistry(
    (
        _profile(
            _DESCRIPTORS[EvaluatorKind.PHONEME],
            domain="JAPANESE_SINGING_PHONEME",
            domain_qualification="NO_QUALIFIED_IMPLEMENTATION",
            singing_qualification=SingingQualification.UNQUALIFIED,
            model_identity=(),
            runtime_identity=(),
            reference_requirements=("expected_phone", "expected_phone_sequence", "phone_set"),
            required_observations=("expected_phone", "observed_phone_evidence", "confidence"),
            provenance_requirements=("provider_id", "model_identity", "runtime_identity", "license_identity"),
            blocker_codes=("NO_QUALIFIED_JAPANESE_SINGING_PHONEME_MODEL", "NO_REAL_CALIBRATION_FIXTURE"),
        ),
        _profile(
            _DESCRIPTORS[EvaluatorKind.F0],
            domain="MODEL_FREE_PITCH_SIGNAL_QUALIFICATION",
            domain_qualification="ZERO_CROSSING_QUALIFICATION_ONLY",
            singing_qualification=SingingQualification.NOT_APPLICABLE,
            model_identity=(("model_required", "false"),),
            runtime_identity=(("implementation", "vocal_repairer.synthetic_pcm_controls/1.0.0"),),
            reference_requirements=("original_vocal_pcm", "render_span", "canonical_sample_rate"),
            required_observations=(
                "target_f0",
                "candidate_f0",
                "target_vuv",
                "candidate_vuv",
                "voiced_mask",
                "f0_error",
                "contour_similarity",
                "confidence",
            ),
            provenance_requirements=("extractor_id", "extractor_version", "runtime_sha256", "parameters_sha256"),
            blocker_codes=("QUALIFICATION_ONLY_EXTRACTOR", "NO_CALIBRATED_THRESHOLD", "NO_REAL_CALIBRATION_FIXTURE"),
        ),
        _profile(
            _DESCRIPTORS[EvaluatorKind.SINGER_SIMILARITY],
            domain="SINGING_IDENTITY",
            domain_qualification="NO_SAME_SINGER_SINGING_QUALIFICATION",
            singing_qualification=SingingQualification.BLOCKED,
            model_identity=(),
            runtime_identity=(),
            reference_requirements=("enrollment_reference_hashes", "same_singer_singing_reference", "candidate_pcm"),
            required_observations=("singing_identity_similarity", "confidence", "reference_coverage"),
            provenance_requirements=("provider_id", "model_identity", "training_domain", "license_identity"),
            blocker_codes=("SPEECH_EMBEDDING_NOT_SINGING_PROOF", "MODEL_LOADING_DENIED", "NO_CALIBRATION_DATASET"),
        ),
        _profile(
            _DESCRIPTORS[EvaluatorKind.BACKING_PRESERVATION],
            domain="BACKING_DAMAGE_AFTER_REINSERTION",
            domain_qualification="MISSING_BACKING_AND_REINSERTION_EVIDENCE",
            singing_qualification=SingingQualification.NOT_APPLICABLE,
            model_identity=(("model_required", "false_or_future_qualified_runtime"),),
            runtime_identity=(),
            reference_requirements=("original_backing_hash", "candidate_reinsertion_hash", "alignment_provenance"),
            required_observations=("backing_damage", "confidence", "alignment_evidence"),
            provenance_requirements=("provider_id", "measurement_definition", "alignment_version"),
            blocker_codes=("NO_BACKING_REFERENCE_IN_DRY_VOCAL_MVP", "NO_CALIBRATED_DAMAGE_THRESHOLD"),
        ),
        _profile(
            _DESCRIPTORS[EvaluatorKind.BOUNDARY],
            domain="MODEL_FREE_PCM_BOUNDARY_MEASUREMENT",
            domain_qualification="MEASUREMENT_ONLY",
            singing_qualification=SingingQualification.NOT_APPLICABLE,
            model_identity=(("model_required", "false"),),
            runtime_identity=(("implementation", "DIRECT_PCM_TRANSITION_V1"),),
            reference_requirements=("source_pcm", "candidate_pcm", "blend_span", "optional_stable_anchors"),
            required_observations=(
                "waveform_transition_residual",
                "rms_transition_residual",
                "anchor_rms_error",
                "confidence",
            ),
            provenance_requirements=("threshold_policy", "boundary_source", "anchor_source"),
            blocker_codes=("MEASUREMENT_ONLY", "NO_CALIBRATED_THRESHOLD", "NO_REAL_CALIBRATION_FIXTURE"),
        ),
    )
)
PHASE2E_QUALIFICATION_REGISTRY.validate_against(PHASE2D_EVALUATOR_REGISTRY)


def phase2e_qualification_matrix() -> dict[str, object]:
    return {
        "schema_version": QUALIFICATION_MATRIX_SCHEMA_VERSION,
        "matrix_id": "phase2e-evaluator-qualification/1",
        "registry_sha256": PHASE2E_QUALIFICATION_REGISTRY.registry_sha256,
        "profiles": [profile.to_dict() for profile in PHASE2E_QUALIFICATION_REGISTRY.profiles],
        "production_gate": {
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
            "network_isolation": "PARTIAL_BLOCKED",
            "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        },
    }


def phase2f_qualification_matrix() -> dict[str, object]:
    """Phase 2-F snapshot; capability/calibration gates intentionally stay closed."""

    return {
        **phase2e_qualification_matrix(),
        "matrix_id": "phase2f-evaluator-qualification/1",
    }


__all__ = [
    "EvaluatorQualificationProfile",
    "EvaluatorQualificationRegistry",
    "PHASE2E_QUALIFICATION_REGISTRY",
    "QUALIFICATION_MATRIX_SCHEMA_VERSION",
    "QUALIFICATION_PROFILE_SCHEMA_VERSION",
    "SingingQualification",
    "admit_qualified_external_response",
    "phase2e_qualification_matrix",
    "phase2f_qualification_matrix",
    "validate_qualified_external_response",
]
