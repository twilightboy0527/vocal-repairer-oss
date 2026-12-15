"""Model-free, hash-referencing artifacts for Phase 2-E calibration readiness.

This module never copies evaluator measurements into a second truth model.
Calibration records reference the authoritative :class:`EvaluatorEvidence` by
hash and validate that reference before dataset membership is accepted.
Private paths and audio bytes are intentionally absent from every artifact.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
import re
from typing import Iterable, Mapping, Sequence

from .domain import SampleSpan
from .errors import ConflictError, ValidationError
from .quality import CalibrationStatus, EvaluatorEvidence, EvaluatorEvidenceStatus
from .qualification import EvaluatorQualificationRegistry
from .real_fixtures import FixtureQualificationReceipt


ANNOTATION_SCHEMA_VERSION = "vocal-repairer.fixture-annotation/1.0"
CALIBRATION_DATASET_SCHEMA_VERSION = "vocal-repairer.evaluator-calibration-dataset/2.0"
CALIBRATION_RUN_SCHEMA_VERSION = "vocal-repairer.calibration-run-manifest/1.0"

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} cannot be empty")


def _sha(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


def _timestamp(value: str, field: str) -> None:
    _nonempty(value, field)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} is invalid") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} requires a timezone")


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest().upper()


def _hash_pairs(values: Sequence[tuple[str, str]], field: str) -> None:
    if not values:
        raise ValidationError(f"{field} cannot be empty")
    names: set[str] = set()
    for name, digest in values:
        _nonempty(name, f"{field} name")
        _sha(digest, f"{field}.{name}")
        if name in names:
            raise ValidationError(f"{field} names must be unique")
        names.add(name)


class CalibrationSplit(StrEnum):
    CALIBRATION = "CALIBRATION"
    VALIDATION = "VALIDATION"
    HOLDOUT = "HOLDOUT"


class DatasetMembership(StrEnum):
    INCLUDED = "INCLUDED"
    EXCLUDED = "EXCLUDED"


class CalibrationDatasetStatus(StrEnum):
    BLOCKED_MISSING_REAL_FIXTURE = "BLOCKED_MISSING_REAL_FIXTURE"
    PREPARED_UNCALIBRATED = "PREPARED_UNCALIBRATED"


class CalibrationRunStatus(StrEnum):
    BLOCKED_MISSING_REAL_FIXTURE = "BLOCKED_MISSING_REAL_FIXTURE"
    READY_UNCALIBRATED = "READY_UNCALIBRATED"


class CodeTreeState(StrEnum):
    CLEAN_COMMIT = "CLEAN_COMMIT"
    DIRTY_UNCOMMITTED = "DIRTY_UNCOMMITTED"


@dataclass(frozen=True, slots=True)
class VersionedAnnotationLabel:
    scale_id: str
    scale_version: str
    label: str

    def __post_init__(self) -> None:
        _nonempty(self.scale_id, "annotation scale_id")
        _nonempty(self.scale_version, "annotation scale_version")
        _nonempty(self.label, "annotation label")

    def to_dict(self) -> dict[str, str]:
        return {
            "scale_id": self.scale_id,
            "scale_version": self.scale_version,
            "label": self.label,
        }


@dataclass(frozen=True, slots=True)
class HumanFixtureAnnotation:
    """One immutable annotation revision bound to exact private audio hashes."""

    annotation_id: str
    annotation_version: int
    supersedes_annotation_hash: str | None
    fixture_id: str
    fixture_identity_sha256: str
    source_audio_hashes: tuple[tuple[str, str], ...]
    annotator_pseudonym: str
    annotation_protocol_id: str
    annotation_protocol_version: str
    annotated_at: str
    span_schema_version: str
    sample_rate: int
    timeline_frame_count: int
    semantic_span: SampleSpan
    coarse_phone_span: SampleSpan
    acoustic_contamination_span: SampleSpan
    stable_left_anchor: SampleSpan
    stable_right_anchor: SampleSpan
    blend_span: SampleSpan
    donor_reference: str | None
    contamination_severity: VersionedAnnotationLabel
    annotation_confidence: VersionedAnnotationLabel
    quality_labels: tuple[VersionedAnnotationLabel, ...] = ()
    schema_version: str = ANNOTATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.annotation_id, "annotation_id"),
            (self.fixture_id, "fixture_id"),
            (self.annotator_pseudonym, "annotator_pseudonym"),
            (self.annotation_protocol_id, "annotation_protocol_id"),
            (self.annotation_protocol_version, "annotation_protocol_version"),
            (self.span_schema_version, "span_schema_version"),
        ):
            _nonempty(value, field)
        if self.schema_version != ANNOTATION_SCHEMA_VERSION:
            raise ValidationError("fixture annotation schema is unsupported")
        if not isinstance(self.annotation_version, int) or isinstance(self.annotation_version, bool) or self.annotation_version < 1:
            raise ValidationError("annotation_version must be a positive integer")
        if self.annotation_version == 1 and self.supersedes_annotation_hash is not None:
            raise ValidationError("first annotation version cannot supersede another revision")
        if self.annotation_version > 1:
            if self.supersedes_annotation_hash is None:
                raise ValidationError("later annotation version requires predecessor hash")
            _sha(self.supersedes_annotation_hash, "supersedes_annotation_hash")
        _sha(self.fixture_identity_sha256, "fixture_identity_sha256")
        _hash_pairs(self.source_audio_hashes, "source_audio_hashes")
        expected_roles = {"original_vocal", "current_cover", "corrected_guide"}
        if {name for name, _digest in self.source_audio_hashes} != expected_roles:
            raise ValidationError("annotation source hashes must bind all three fixture audio roles")
        _timestamp(self.annotated_at, "annotated_at")
        if self.sample_rate not in (44_100, 48_000):
            raise ValidationError("annotation sample rate is unsupported")
        if not isinstance(self.timeline_frame_count, int) or isinstance(self.timeline_frame_count, bool) or self.timeline_frame_count < 1:
            raise ValidationError("annotation timeline_frame_count must be positive")
        spans = (
            self.semantic_span,
            self.coarse_phone_span,
            self.acoustic_contamination_span,
            self.stable_left_anchor,
            self.stable_right_anchor,
            self.blend_span,
        )
        if any(not isinstance(span, SampleSpan) for span in spans):
            raise ValidationError("annotation spans must use SampleSpan")
        if any(span.end_sample > self.timeline_frame_count for span in spans):
            raise ValidationError("annotation span exceeds source duration")
        if not self.coarse_phone_span.contains(self.semantic_span):
            raise ValidationError("coarse_phone_span must contain semantic_span")
        if not self.acoustic_contamination_span.contains(self.coarse_phone_span):
            raise ValidationError("acoustic_contamination_span must contain coarse_phone_span")
        if not self.blend_span.contains(self.acoustic_contamination_span):
            raise ValidationError("blend_span must contain acoustic_contamination_span")
        if self.stable_left_anchor.end_sample > self.blend_span.start_sample:
            raise ValidationError("stable_left_anchor must end before blend_span")
        if self.stable_right_anchor.start_sample < self.blend_span.end_sample:
            raise ValidationError("stable_right_anchor must start after blend_span")
        if self.donor_reference is not None:
            _nonempty(self.donor_reference, "donor_reference")
        label_keys = [(item.scale_id, item.scale_version, item.label) for item in self.quality_labels]
        if len(label_keys) != len(set(label_keys)):
            raise ValidationError("annotation quality labels must be unique")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "annotation_id": self.annotation_id,
            "annotation_version": self.annotation_version,
            "supersedes_annotation_hash": self.supersedes_annotation_hash,
            "fixture_id": self.fixture_id,
            "fixture_identity_sha256": self.fixture_identity_sha256,
            "source_audio_hashes": {name: digest for name, digest in self.source_audio_hashes},
            "annotator_pseudonym": self.annotator_pseudonym,
            "annotation_protocol_id": self.annotation_protocol_id,
            "annotation_protocol_version": self.annotation_protocol_version,
            "annotated_at": self.annotated_at,
            "span_schema_version": self.span_schema_version,
            "sample_rate": self.sample_rate,
            "timeline_frame_count": self.timeline_frame_count,
            "semantic_span": self.semantic_span.to_dict(),
            "coarse_phone_span": self.coarse_phone_span.to_dict(),
            "acoustic_contamination_span": self.acoustic_contamination_span.to_dict(),
            "stable_left_anchor": self.stable_left_anchor.to_dict(),
            "stable_right_anchor": self.stable_right_anchor.to_dict(),
            "blend_span": self.blend_span.to_dict(),
            "donor_reference": self.donor_reference,
            "contamination_severity": self.contamination_severity.to_dict(),
            "annotation_confidence": self.annotation_confidence.to_dict(),
            "quality_labels": [item.to_dict() for item in self.quality_labels],
        }

    @property
    def annotation_hash(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "annotation_hash": self.annotation_hash}


class AnnotationLedger:
    """In-memory append-only validator for independent annotator/protocol chains."""

    def __init__(self) -> None:
        self._ids: set[str] = set()
        self._chains: dict[tuple[str, str, str, str], list[HumanFixtureAnnotation]] = {}

    def append(self, annotation: HumanFixtureAnnotation) -> None:
        if annotation.annotation_id in self._ids:
            raise ConflictError("annotation ID is already present")
        key = (
            annotation.fixture_id,
            annotation.annotator_pseudonym,
            annotation.annotation_protocol_id,
            annotation.annotation_protocol_version,
        )
        chain = self._chains.setdefault(key, [])
        if not chain:
            if annotation.annotation_version != 1 or annotation.supersedes_annotation_hash is not None:
                raise ConflictError("annotation chain must begin at version 1")
        else:
            previous = chain[-1]
            if annotation.annotation_version != previous.annotation_version + 1:
                raise ConflictError("annotation version is not sequential")
            if annotation.supersedes_annotation_hash != previous.annotation_hash:
                raise ConflictError("annotation predecessor hash mismatch")
            if (
                annotation.fixture_identity_sha256 != previous.fixture_identity_sha256
                or dict(annotation.source_audio_hashes) != dict(previous.source_audio_hashes)
            ):
                raise ConflictError("annotation source identity changed within one version chain")
        chain.append(annotation)
        self._ids.add(annotation.annotation_id)


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """Dataset membership that references, but never duplicates, evaluator evidence."""

    record_id: str
    fixture_id: str
    fixture_identity_sha256: str
    fixture_receipt_sha256: str
    candidate_id: str
    candidate_family_id: str
    singer_group_id: str
    song_group_id: str
    split: CalibrationSplit
    evaluation_record_id: str
    evaluation_record_sha256: str
    evaluator_id: str
    evaluator_version: str
    metric_version: str
    threshold_version: str
    evaluator_evidence_hash: str
    input_hash: str
    output_hash: str
    annotation_hashes: tuple[str, ...]
    membership: DatasetMembership
    exclusion_reasons: tuple[str, ...]
    created_at: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.record_id, "calibration record_id"),
            (self.fixture_id, "calibration fixture_id"),
            (self.candidate_id, "calibration candidate_id"),
            (self.candidate_family_id, "candidate_family_id"),
            (self.singer_group_id, "singer_group_id"),
            (self.song_group_id, "song_group_id"),
            (self.evaluation_record_id, "evaluation_record_id"),
            (self.evaluator_id, "calibration evaluator_id"),
            (self.evaluator_version, "calibration evaluator_version"),
            (self.metric_version, "calibration metric_version"),
            (self.threshold_version, "calibration threshold_version"),
        ):
            _nonempty(value, field)
        for value, field in (
            (self.fixture_identity_sha256, "fixture_identity_sha256"),
            (self.fixture_receipt_sha256, "fixture_receipt_sha256"),
            (self.evaluation_record_sha256, "evaluation_record_sha256"),
            (self.evaluator_evidence_hash, "evaluator_evidence_hash"),
            (self.input_hash, "calibration input_hash"),
            (self.output_hash, "calibration output_hash"),
        ):
            _sha(value, field)
        if not self.annotation_hashes:
            raise ValidationError("calibration record requires annotation evidence")
        if len(self.annotation_hashes) != len(set(self.annotation_hashes)):
            raise ValidationError("calibration annotation hashes must be unique")
        for digest in self.annotation_hashes:
            _sha(digest, "calibration annotation hash")
        for reason in self.exclusion_reasons:
            _nonempty(reason, "calibration exclusion reason")
        if self.membership is DatasetMembership.INCLUDED and self.exclusion_reasons:
            raise ValidationError("included calibration record cannot have exclusion reasons")
        if self.membership is DatasetMembership.EXCLUDED and not self.exclusion_reasons:
            raise ValidationError("excluded calibration record requires a reason")
        _timestamp(self.created_at, "calibration record created_at")

    def validate_evidence(
        self,
        evidence: EvaluatorEvidence,
        *,
        resolved_evaluation_record_sha256: str,
        required_observations: Iterable[str],
    ) -> None:
        _sha(resolved_evaluation_record_sha256, "resolved evaluation record SHA-256")
        if resolved_evaluation_record_sha256 != self.evaluation_record_sha256:
            raise ValidationError("calibration evaluation record hash mismatch")
        if (
            evidence.evidence_hash != self.evaluator_evidence_hash
            or evidence.evaluator_id != self.evaluator_id
            or evidence.evaluator_version != self.evaluator_version
            or evidence.metric_version != self.metric_version
            or evidence.threshold_version != self.threshold_version
            or evidence.candidate_id != self.candidate_id
            or evidence.input_hash != self.input_hash
            or evidence.output_hash != self.output_hash
        ):
            raise ValidationError("calibration record is stale or mismatched to EvaluatorEvidence")
        if self.membership is DatasetMembership.INCLUDED:
            if evidence.status is not EvaluatorEvidenceStatus.MEASURED:
                raise ValidationError("included calibration record requires MEASURED evidence")
            if evidence.calibration_status is not CalibrationStatus.UNCALIBRATED:
                raise ValidationError("raw calibration input evidence must remain UNCALIBRATED")
            observed = {item.name for item in evidence.observations}
            missing = set(required_observations) - observed
            if missing:
                raise ValidationError(
                    "calibration evidence is missing required observations: " + ", ".join(sorted(missing))
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id,
            "fixture_id": self.fixture_id,
            "fixture_identity_sha256": self.fixture_identity_sha256,
            "fixture_receipt_sha256": self.fixture_receipt_sha256,
            "candidate_id": self.candidate_id,
            "candidate_family_id": self.candidate_family_id,
            "singer_group_id": self.singer_group_id,
            "song_group_id": self.song_group_id,
            "split": self.split.value,
            "evaluation_record_id": self.evaluation_record_id,
            "evaluation_record_sha256": self.evaluation_record_sha256,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "metric_version": self.metric_version,
            "threshold_version": self.threshold_version,
            "evaluator_evidence_hash": self.evaluator_evidence_hash,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "annotation_hashes": list(self.annotation_hashes),
            "membership": self.membership.value,
            "exclusion_reasons": list(self.exclusion_reasons),
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class CalibrationDataset:
    dataset_id: str
    dataset_version: str
    status: CalibrationDatasetStatus
    created_at: str
    fixture_receipts: tuple[tuple[str, str], ...]
    records: tuple[CalibrationRecord, ...]
    blockers: tuple[str, ...]
    schema_version: str = CALIBRATION_DATASET_SCHEMA_VERSION
    resolved_fixture_receipts: InitVar[Sequence[FixtureQualificationReceipt] | None] = None
    resolved_evidence: InitVar[Sequence[EvaluatorEvidence] | None] = None
    resolved_annotations: InitVar[Sequence[HumanFixtureAnnotation] | None] = None
    resolved_evaluation_record_hashes: InitVar[Mapping[str, str] | None] = None
    qualification_registry: InitVar[EvaluatorQualificationRegistry | None] = None

    def __post_init__(
        self,
        resolved_fixture_receipts: Sequence[FixtureQualificationReceipt] | None,
        resolved_evidence: Sequence[EvaluatorEvidence] | None,
        resolved_annotations: Sequence[HumanFixtureAnnotation] | None,
        resolved_evaluation_record_hashes: Mapping[str, str] | None,
        qualification_registry: EvaluatorQualificationRegistry | None,
    ) -> None:
        _nonempty(self.dataset_id, "calibration dataset_id")
        _nonempty(self.dataset_version, "calibration dataset_version")
        _timestamp(self.created_at, "calibration dataset created_at")
        if self.schema_version != CALIBRATION_DATASET_SCHEMA_VERSION:
            raise ValidationError("calibration dataset schema is unsupported")
        receipt_ids: set[str] = set()
        for fixture_id, digest in self.fixture_receipts:
            _nonempty(fixture_id, "fixture receipt fixture_id")
            _sha(digest, "fixture receipt SHA-256")
            if fixture_id in receipt_ids:
                raise ValidationError("fixture receipt IDs must be unique")
            receipt_ids.add(fixture_id)
        record_ids = [record.record_id for record in self.records]
        if len(record_ids) != len(set(record_ids)):
            raise ValidationError("calibration record IDs must be unique")
        evidence_hashes = [record.evaluator_evidence_hash for record in self.records if record.membership is DatasetMembership.INCLUDED]
        if len(evidence_hashes) != len(set(evidence_hashes)):
            raise ValidationError("EvaluatorEvidence cannot be included twice")
        if any(record.fixture_id not in receipt_ids for record in self.records):
            raise ValidationError("calibration record lacks a fixture receipt")
        receipt_hashes = dict(self.fixture_receipts)
        if any(
            receipt_hashes[record.fixture_id] != record.fixture_receipt_sha256
            for record in self.records
        ):
            raise ValidationError("calibration record fixture receipt hash mismatch")
        if self.status is CalibrationDatasetStatus.BLOCKED_MISSING_REAL_FIXTURE:
            if self.records or self.fixture_receipts:
                raise ValidationError("blocked missing-fixture dataset cannot claim real records")
            if not self.blockers:
                raise ValidationError("blocked calibration dataset requires blockers")
        else:
            if self.blockers:
                raise ValidationError("prepared calibration dataset cannot retain blockers")
            included = [record for record in self.records if record.membership is DatasetMembership.INCLUDED]
            if not included:
                raise ValidationError("prepared calibration dataset requires included records")
            if receipt_ids != {record.fixture_id for record in self.records}:
                raise ValidationError("prepared calibration fixture receipts must be exactly referenced")
            present = {record.split for record in included}
            if present != set(CalibrationSplit):
                raise ValidationError("prepared calibration dataset requires all three isolated splits")
            self._validate_leakage(included)
            self._validate_reference_closure(
                included,
                resolved_fixture_receipts,
                resolved_evidence,
                resolved_annotations,
                resolved_evaluation_record_hashes,
                qualification_registry,
            )
        for blocker in self.blockers:
            _nonempty(blocker, "calibration blocker")

    def _validate_reference_closure(
        self,
        included: Sequence[CalibrationRecord],
        resolved_fixture_receipts: Sequence[FixtureQualificationReceipt] | None,
        resolved_evidence: Sequence[EvaluatorEvidence] | None,
        resolved_annotations: Sequence[HumanFixtureAnnotation] | None,
        resolved_evaluation_record_hashes: Mapping[str, str] | None,
        qualification_registry: EvaluatorQualificationRegistry | None,
    ) -> None:
        if (
            resolved_fixture_receipts is None
            or resolved_evidence is None
            or resolved_annotations is None
            or resolved_evaluation_record_hashes is None
            or qualification_registry is None
        ):
            raise ValidationError("prepared calibration dataset requires resolved reference closure")
        receipts = {receipt.fixture_id: receipt for receipt in resolved_fixture_receipts}
        evidence_by_hash = {evidence.evidence_hash: evidence for evidence in resolved_evidence}
        annotations = {annotation.annotation_hash: annotation for annotation in resolved_annotations}
        if len(receipts) != len(resolved_fixture_receipts):
            raise ValidationError("resolved fixture receipts must have unique fixture IDs")
        if len(evidence_by_hash) != len(resolved_evidence):
            raise ValidationError("resolved EvaluatorEvidence hashes must be unique")
        if len(annotations) != len(resolved_annotations):
            raise ValidationError("resolved annotation hashes must be unique")
        if set(receipts) != {fixture_id for fixture_id, _digest in self.fixture_receipts}:
            raise ValidationError("resolved fixture receipt set differs from dataset")
        for fixture_id, expected_hash in self.fixture_receipts:
            receipt = receipts[fixture_id]
            if receipt.receipt_sha256 != expected_hash or not receipt.calibration_ready:
                raise ValidationError("fixture receipt is stale or not calibration ready")
        for record in included:
            receipt = receipts[record.fixture_id]
            if receipt.content_identity_sha256 != record.fixture_identity_sha256:
                raise ValidationError("calibration record fixture identity differs from receipt")
            try:
                evidence = evidence_by_hash[record.evaluator_evidence_hash]
            except KeyError as exc:
                raise ValidationError("calibration record has unresolved EvaluatorEvidence") from exc
            try:
                evaluation_record_hash = resolved_evaluation_record_hashes[record.evaluation_record_id]
            except KeyError as exc:
                raise ValidationError("calibration record has unresolved evaluation record") from exc
            profile = qualification_registry.profile_for_identity(
                record.evaluator_id,
                record.evaluator_version,
            )
            if record.metric_version != profile.output_schema:
                raise ValidationError("calibration metric version differs from qualification profile")
            record.validate_evidence(
                evidence,
                resolved_evaluation_record_sha256=evaluation_record_hash,
                required_observations=profile.required_observations,
            )
            receipt_audio_hashes = {item.role: item.sha256_digest for item in receipt.audio}
            for annotation_hash in record.annotation_hashes:
                try:
                    annotation = annotations[annotation_hash]
                except KeyError as exc:
                    raise ValidationError("calibration record has unresolved annotation") from exc
                if (
                    annotation.fixture_id != record.fixture_id
                    or annotation.fixture_identity_sha256 != record.fixture_identity_sha256
                    or dict(annotation.source_audio_hashes) != receipt_audio_hashes
                ):
                    raise ValidationError("calibration annotation differs from fixture receipt")

    @staticmethod
    def _validate_leakage(records: Sequence[CalibrationRecord]) -> None:
        for field in (
            "singer_group_id",
            "song_group_id",
            "candidate_family_id",
            "fixture_identity_sha256",
        ):
            split_by_group: dict[str, CalibrationSplit] = {}
            for record in records:
                group = getattr(record, field)
                previous = split_by_group.setdefault(group, record.split)
                if previous is not record.split:
                    raise ValidationError(f"{field} leakage across calibration splits")

    def records_for_split(self, split: CalibrationSplit) -> tuple[CalibrationRecord, ...]:
        return tuple(
            record
            for record in self.records
            if record.membership is DatasetMembership.INCLUDED and record.split is split
        )

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "status": self.status.value,
            "created_at": self.created_at,
            "fixture_receipts": {fixture_id: digest for fixture_id, digest in self.fixture_receipts},
            "records": [record.to_dict() for record in self.records],
            "split_policy": {
                "strategy": "EXPLICIT_CONNECTED_GROUPS",
                "group_keys": [
                    "singer_group_id",
                    "song_group_id",
                    "candidate_family_id",
                    "fixture_identity_sha256",
                ],
                "splits": [split.value for split in CalibrationSplit],
            },
            "threshold_policy": {
                "threshold_source": "UNKNOWN",
                "calibration_status": "UNCALIBRATED",
                "numeric_thresholds_defined": False,
            },
            "statistical_claim": (
                "NONE_NO_REAL_OBSERVATIONS"
                if self.status is CalibrationDatasetStatus.BLOCKED_MISSING_REAL_FIXTURE
                else "NONE_DATASET_PREPARED_ONLY"
            ),
            "blockers": list(self.blockers),
        }

    @property
    def dataset_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "dataset_sha256": self.dataset_sha256}


@dataclass(frozen=True, slots=True)
class CodeIdentity:
    head_commit: str
    tree_state: CodeTreeState
    source_tree_sha256: str
    implementation_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.head_commit, str) or not _GIT_COMMIT.fullmatch(self.head_commit):
            raise ValidationError("code head_commit must be lowercase 40-character Git SHA-1")
        _sha(self.source_tree_sha256, "source_tree_sha256")
        _nonempty(self.implementation_version, "implementation_version")

    def to_dict(self) -> dict[str, str]:
        return {
            "head_commit": self.head_commit,
            "tree_state": self.tree_state.value,
            "source_tree_sha256": self.source_tree_sha256,
            "implementation_version": self.implementation_version,
        }


@dataclass(frozen=True, slots=True)
class CalibrationRunManifest:
    run_id: str
    run_version: str
    status: CalibrationRunStatus
    dataset: CalibrationDataset
    evaluator_versions: tuple[tuple[str, str], ...]
    metric_versions: tuple[str, ...]
    input_threshold_versions: tuple[str, ...]
    code_identity: CodeIdentity
    generated_at: str
    blockers: tuple[str, ...]
    schema_version: str = CALIBRATION_RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.run_id, "calibration run_id")
        _nonempty(self.run_version, "calibration run_version")
        if self.schema_version != CALIBRATION_RUN_SCHEMA_VERSION:
            raise ValidationError("calibration run schema is unsupported")
        _timestamp(self.generated_at, "calibration run generated_at")
        if not self.evaluator_versions:
            raise ValidationError("calibration run requires evaluator versions")
        seen: set[str] = set()
        for evaluator_id, evaluator_version in self.evaluator_versions:
            _nonempty(evaluator_id, "calibration run evaluator_id")
            _nonempty(evaluator_version, "calibration run evaluator_version")
            if evaluator_id in seen:
                raise ValidationError("calibration run evaluator IDs must be unique")
            seen.add(evaluator_id)
        if not self.metric_versions or any(not isinstance(value, str) or not value.strip() for value in self.metric_versions):
            raise ValidationError("calibration run requires metric versions")
        if len(self.metric_versions) != len(set(self.metric_versions)):
            raise ValidationError("calibration run metric versions must be unique")
        if len(self.input_threshold_versions) != len(set(self.input_threshold_versions)):
            raise ValidationError("calibration input threshold versions must be unique")
        for value in self.input_threshold_versions:
            _nonempty(value, "input threshold version")
        if self.status is CalibrationRunStatus.BLOCKED_MISSING_REAL_FIXTURE:
            if self.dataset.status is not CalibrationDatasetStatus.BLOCKED_MISSING_REAL_FIXTURE:
                raise ValidationError("blocked run requires blocked missing-fixture dataset")
            if not self.blockers:
                raise ValidationError("blocked calibration run requires blockers")
        else:
            if self.dataset.status is not CalibrationDatasetStatus.PREPARED_UNCALIBRATED:
                raise ValidationError("ready run requires prepared uncalibrated dataset")
            if self.blockers:
                raise ValidationError("ready calibration run cannot retain blockers")
            included = [
                record
                for record in self.dataset.records
                if record.membership is DatasetMembership.INCLUDED
            ]
            if set(self.evaluator_versions) != {
                (record.evaluator_id, record.evaluator_version) for record in included
            }:
                raise ValidationError("calibration run evaluator versions differ from dataset")
            if set(self.metric_versions) != {record.metric_version for record in included}:
                raise ValidationError("calibration run metric versions differ from dataset")
            if set(self.input_threshold_versions) != {
                record.threshold_version for record in included
            }:
                raise ValidationError("calibration run threshold versions differ from dataset")
        for blocker in self.blockers:
            _nonempty(blocker, "calibration run blocker")

    def _split_ids(self, split: CalibrationSplit) -> list[str]:
        return [record.record_id for record in self.dataset.records_for_split(split)]

    def _body(self) -> dict[str, object]:
        records = [record for record in self.dataset.records if record.membership is DatasetMembership.INCLUDED]
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "run_version": self.run_version,
            "status": self.status.value,
            "dataset_id": self.dataset.dataset_id,
            "dataset_version": self.dataset.dataset_version,
            "dataset_sha256": self.dataset.dataset_sha256,
            "calibration_record_ids": self._split_ids(CalibrationSplit.CALIBRATION),
            "validation_record_ids": self._split_ids(CalibrationSplit.VALIDATION),
            "holdout_record_ids": self._split_ids(CalibrationSplit.HOLDOUT),
            "threshold_fit_consumable_record_ids": self._split_ids(CalibrationSplit.CALIBRATION),
            "validation_locked": True,
            "holdout_locked": True,
            "evaluator_versions": {key: value for key, value in self.evaluator_versions},
            "metric_versions": list(self.metric_versions),
            "input_threshold_versions": list(self.input_threshold_versions),
            "output_threshold_version": None,
            "threshold_outputs": [],
            "code_identity": self.code_identity.to_dict(),
            "source_hashes": sorted(
                {
                    record.input_hash
                    for record in records
                }
                | {record.output_hash for record in records}
            ),
            "evidence_hashes": sorted({record.evaluator_evidence_hash for record in records}),
            "annotation_hashes": sorted({digest for record in records for digest in record.annotation_hashes}),
            "generated_at": self.generated_at,
            "calibration_status": "UNCALIBRATED",
            "statistical_claim": "NONE_NO_THRESHOLD_FIT_EXECUTED",
            "blockers": list(self.blockers),
        }

    @property
    def manifest_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "manifest_sha256": self.manifest_sha256}


__all__ = [
    "ANNOTATION_SCHEMA_VERSION",
    "AnnotationLedger",
    "CALIBRATION_DATASET_SCHEMA_VERSION",
    "CALIBRATION_RUN_SCHEMA_VERSION",
    "CalibrationDataset",
    "CalibrationDatasetStatus",
    "CalibrationRecord",
    "CalibrationRunManifest",
    "CalibrationRunStatus",
    "CalibrationSplit",
    "CodeIdentity",
    "CodeTreeState",
    "DatasetMembership",
    "HumanFixtureAnnotation",
    "VersionedAnnotationLabel",
]
