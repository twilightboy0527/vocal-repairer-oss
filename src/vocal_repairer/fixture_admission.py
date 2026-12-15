"""Phase 2-F admission contracts for private real-audio fixtures.

The Phase 2-E fixture registry remains the authoritative WAV/metadata verifier.
This module adds an append-only admission state machine above its redacted
receipt.  It never stores private paths, audio bytes, or rights documents and
never grants model/checkpoint authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
import re
from typing import Mapping, Sequence

from .calibration import HumanFixtureAnnotation
from .errors import ConflictError, ValidationError
from .quality import pcm_sha256
from .real_fixtures import (
    FixtureIngestionStatus,
    FixtureQualificationReceipt,
    RealFixtureIngestionResult,
)


CANONICAL_PCM_RECEIPT_SCHEMA_VERSION = "vocal-repairer.fixture-canonical-pcm-receipt/1.0"
SOURCE_PROVENANCE_VERIFICATION_SCHEMA_VERSION = (
    "vocal-repairer.source-provenance-verification-receipt/1.0"
)
RIGHTS_VERIFICATION_SCHEMA_VERSION = "vocal-repairer.rights-verification-receipt/1.0"
FINALIZED_ANNOTATION_SCHEMA_VERSION = "vocal-repairer.finalized-fixture-annotation/1.0"
ANNOTATION_AGREEMENT_SCHEMA_VERSION = "vocal-repairer.annotation-agreement/1.0"
FIXTURE_ADMISSION_SCHEMA_VERSION = "vocal-repairer.fixture-admission-record/1.0"

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_TYPED_DONOR_REFERENCE = re.compile(
    r"^(?:artifact|corrected-guide|take|fixture):[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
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
        raise ValidationError("admission payload is not canonical JSON") from exc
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


def _exact_mapping(value: Mapping[str, object], fields: set[str], field: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValidationError(f"{field} fields are incomplete or unknown")
    return dict(value)


@dataclass(frozen=True, slots=True)
class CanonicalPcmAudioReceipt:
    role: str
    wav_sha256: str
    source_sha256: str
    canonical_pcm_sha256: str
    byte_size: int
    sample_rate: int
    channels: int
    frame_count: int

    def __post_init__(self) -> None:
        if self.role not in {"original_vocal", "current_cover", "corrected_guide"}:
            raise ValidationError("canonical PCM role is unsupported")
        for value, field in (
            (self.wav_sha256, "WAV SHA-256"),
            (self.source_sha256, "source SHA-256"),
            (self.canonical_pcm_sha256, "canonical PCM SHA-256"),
        ):
            _sha(value, field)
        if not isinstance(self.byte_size, int) or isinstance(self.byte_size, bool) or self.byte_size < 1:
            raise ValidationError("canonical PCM byte size must be positive")
        if self.sample_rate not in (44_100, 48_000) or self.channels not in (1, 2):
            raise ValidationError("canonical PCM format is unsupported")
        if not isinstance(self.frame_count, int) or isinstance(self.frame_count, bool) or self.frame_count < 1:
            raise ValidationError("canonical PCM frame count must be positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "wav_sha256": self.wav_sha256,
            "source_sha256": self.source_sha256,
            "canonical_pcm_sha256": self.canonical_pcm_sha256,
            "byte_size": self.byte_size,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frame_count": self.frame_count,
        }


@dataclass(frozen=True, slots=True)
class CanonicalFixturePcmReceipt:
    """Path-free identity of the decoded PCM for all three fixture roles."""

    fixture_id: str
    fixture_receipt_sha256: str
    audio: tuple[CanonicalPcmAudioReceipt, ...]
    schema_version: str = CANONICAL_PCM_RECEIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.fixture_id, "canonical PCM fixture_id")
        _sha(self.fixture_receipt_sha256, "fixture receipt SHA-256")
        if self.schema_version != CANONICAL_PCM_RECEIPT_SCHEMA_VERSION:
            raise ValidationError("canonical PCM receipt schema is unsupported")
        roles = [item.role for item in self.audio]
        if set(roles) != {"original_vocal", "current_cover", "corrected_guide"} or len(roles) != 3:
            raise ValidationError("canonical PCM receipt requires exactly three audio roles")
        if len({item.sample_rate for item in self.audio}) != 1:
            raise ValidationError("fixture canonical PCM sample rates differ")

    @classmethod
    def from_ingestion(cls, result: RealFixtureIngestionResult) -> "CanonicalFixturePcmReceipt":
        if (
            result.status is not FixtureIngestionStatus.READY_PRIVATE
            or result.receipt is None
            or result.identity_sha256 is None
            or not result.calibration_ready
        ):
            raise ValidationError("canonical PCM receipt requires a ready Phase 2-E ingestion result")
        receipt_by_role = {item.role: item for item in result.receipt.audio}
        values: list[CanonicalPcmAudioReceipt] = []
        for item in result.audio:
            try:
                redacted = receipt_by_role[item.role]
            except KeyError as exc:
                raise ValidationError("ingestion audio differs from its redacted receipt") from exc
            if (
                redacted.sha256_digest != item.sha256_digest
                or redacted.source_sha256 != item.source_sha256
                or redacted.byte_size != item.byte_size
                or redacted.sample_rate != item.sample_rate
                or redacted.channels != item.channels
                or redacted.frame_count != item.frame_count
                or item.source_sha256 is None
            ):
                raise ValidationError("ingestion audio identity differs from its redacted receipt")
            values.append(
                CanonicalPcmAudioReceipt(
                    item.role,
                    item.sha256_digest,
                    item.source_sha256,
                    pcm_sha256(item.audio),
                    item.byte_size,
                    item.sample_rate,
                    item.channels,
                    item.frame_count,
                )
            )
        return cls(result.fixture_id, result.receipt.receipt_sha256, tuple(values))

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "fixture_id": self.fixture_id,
            "fixture_receipt_sha256": self.fixture_receipt_sha256,
            "audio": [item.to_dict() for item in sorted(self.audio, key=lambda value: value.role)],
        }

    @property
    def identity_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "identity_sha256": self.identity_sha256}


@dataclass(frozen=True, slots=True)
class SourceProvenanceVerificationReceipt:
    """Redacted result of resolving private source/provenance records."""

    verification_id: str
    fixture_id: str
    fixture_receipt_sha256: str
    source_identity_sha256: str
    provenance_sha256: str
    source_record_sha256: str
    provenance_record_sha256: str
    source_role_hashes: tuple[tuple[str, str], ...]
    verified_by: str
    verification_method: str
    verified_at: str
    schema_version: str = SOURCE_PROVENANCE_VERIFICATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.verification_id, "source verification_id"),
            (self.fixture_id, "source verification fixture_id"),
            (self.verified_by, "source verification verified_by"),
            (self.verification_method, "source verification method"),
        ):
            _nonempty(value, field)
        for value, field in (
            (self.fixture_receipt_sha256, "fixture receipt SHA-256"),
            (self.source_identity_sha256, "source identity SHA-256"),
            (self.provenance_sha256, "provenance SHA-256"),
            (self.source_record_sha256, "source record SHA-256"),
            (self.provenance_record_sha256, "provenance record SHA-256"),
        ):
            _sha(value, field)
        if self.schema_version != SOURCE_PROVENANCE_VERIFICATION_SCHEMA_VERSION:
            raise ValidationError("source/provenance verification schema is unsupported")
        _timestamp(self.verified_at, "source verification verified_at")
        roles = [name for name, _digest in self.source_role_hashes]
        if set(roles) != {"original_vocal", "current_cover", "corrected_guide"} or len(roles) != 3:
            raise ValidationError("source verification requires exactly three source role hashes")
        for _role, digest in self.source_role_hashes:
            _sha(digest, "source role SHA-256")

    @classmethod
    def from_private_records(
        cls,
        receipt: FixtureQualificationReceipt,
        *,
        source_identity: Mapping[str, object],
        provenance: Mapping[str, object],
        observed_source_record_sha256: str,
        observed_provenance_record_sha256: str,
        observed_source_role_hashes: Mapping[str, str],
        verification_id: str,
        verified_by: str,
        verification_method: str,
        verified_at: str,
    ) -> "SourceProvenanceVerificationReceipt":
        if (
            receipt.source_identity_sha256 is None
            or receipt.provenance_sha256 is None
            or not receipt.calibration_ready
        ):
            raise ValidationError("fixture receipt lacks source/provenance closure")
        source = _exact_mapping(
            source_identity,
            {"source_id", "source_kind", "singer_id", "song_id", "recording_id", "source_record_sha256"},
            "source identity",
        )
        provenance_record = _exact_mapping(
            provenance,
            {"record_id", "record_version", "record_sha256", "created_by", "created_at"},
            "provenance",
        )
        if _canonical_sha256(source) != receipt.source_identity_sha256:
            raise ValidationError("resolved source identity differs from fixture receipt")
        if _canonical_sha256(provenance_record) != receipt.provenance_sha256:
            raise ValidationError("resolved provenance differs from fixture receipt")
        for value, field in (
            (source["source_record_sha256"], "source record SHA-256"),
            (provenance_record["record_sha256"], "provenance record SHA-256"),
            (observed_source_record_sha256, "observed source record SHA-256"),
            (observed_provenance_record_sha256, "observed provenance record SHA-256"),
        ):
            if not isinstance(value, str):
                raise ValidationError(f"{field} is invalid")
            _sha(value, field)
        if source["source_record_sha256"] != observed_source_record_sha256:
            raise ValidationError("source record document SHA-256 mismatch")
        if provenance_record["record_sha256"] != observed_provenance_record_sha256:
            raise ValidationError("provenance record document SHA-256 mismatch")
        expected_roles = {item.role: item.source_sha256 for item in receipt.audio}
        if None in expected_roles.values() or dict(observed_source_role_hashes) != expected_roles:
            raise ValidationError("observed source role hashes differ from fixture receipt")
        return cls(
            verification_id,
            receipt.fixture_id,
            receipt.receipt_sha256,
            receipt.source_identity_sha256,
            receipt.provenance_sha256,
            observed_source_record_sha256,
            observed_provenance_record_sha256,
            tuple(sorted((role, digest) for role, digest in observed_source_role_hashes.items())),
            verified_by,
            verification_method,
            verified_at,
        )

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "verification_id": self.verification_id,
            "fixture_id": self.fixture_id,
            "fixture_receipt_sha256": self.fixture_receipt_sha256,
            "source_identity_sha256": self.source_identity_sha256,
            "provenance_sha256": self.provenance_sha256,
            "source_record_sha256": self.source_record_sha256,
            "provenance_record_sha256": self.provenance_record_sha256,
            "source_role_hashes": {role: digest for role, digest in self.source_role_hashes},
            "verified_by": self.verified_by,
            "verification_method": self.verification_method,
            "verified_at": self.verified_at,
        }

    @property
    def verification_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "verification_sha256": self.verification_sha256}


class RightsDecision(StrEnum):
    VERIFIED = "VERIFIED"
    DENIED = "DENIED"


@dataclass(frozen=True, slots=True)
class RightsVerificationReceipt:
    """Human-authorized integrity result for an external private rights record.

    This receipt proves binding to a resolved document hash.  It does not make
    an autonomous legal judgment and intentionally stores only a hash of the
    private evidence reference.
    """

    verification_id: str
    fixture_id: str
    fixture_receipt_sha256: str
    rights_evidence_sha256: str
    rights_document_sha256: str
    rights_reference_sha256: str
    source_identity_sha256: str
    provenance_sha256: str
    scope: str
    decision: RightsDecision
    verified_by: str
    verification_method: str
    verified_at: str
    schema_version: str = RIGHTS_VERIFICATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.verification_id, "rights verification_id"),
            (self.fixture_id, "rights verification fixture_id"),
            (self.scope, "rights verification scope"),
            (self.verified_by, "rights verification verified_by"),
            (self.verification_method, "rights verification method"),
        ):
            _nonempty(value, field)
        for value, field in (
            (self.fixture_receipt_sha256, "fixture receipt SHA-256"),
            (self.rights_evidence_sha256, "rights evidence SHA-256"),
            (self.rights_document_sha256, "rights document SHA-256"),
            (self.rights_reference_sha256, "rights reference SHA-256"),
            (self.source_identity_sha256, "source identity SHA-256"),
            (self.provenance_sha256, "provenance SHA-256"),
        ):
            _sha(value, field)
        if self.schema_version != RIGHTS_VERIFICATION_SCHEMA_VERSION:
            raise ValidationError("rights verification schema is unsupported")
        _timestamp(self.verified_at, "rights verification verified_at")
        if self.decision is RightsDecision.VERIFIED and self.scope != "PRIVATE_TEST_AND_CALIBRATION":
            raise ValidationError("verified rights must cover private test and calibration")

    @classmethod
    def from_private_evidence(
        cls,
        receipt: FixtureQualificationReceipt,
        *,
        rights_evidence: Mapping[str, object],
        observed_document_sha256: str,
        decision: RightsDecision,
        verification_id: str,
        verified_by: str,
        verification_method: str,
        verified_at: str,
    ) -> "RightsVerificationReceipt":
        if (
            receipt.rights_evidence_sha256 is None
            or receipt.source_identity_sha256 is None
            or receipt.provenance_sha256 is None
            or not receipt.calibration_ready
        ):
            raise ValidationError("fixture receipt lacks rights/provenance closure")
        rights = _exact_mapping(
            rights_evidence,
            {"evidence_id", "reference", "document_sha256", "scope", "approved_by", "approved_at", "approval_status"},
            "rights evidence",
        )
        if _canonical_sha256(rights) != receipt.rights_evidence_sha256:
            raise ValidationError("resolved rights evidence differs from fixture receipt")
        reference = rights["reference"]
        declared_document = rights["document_sha256"]
        if not isinstance(reference, str) or not reference.strip():
            raise ValidationError("rights evidence reference is missing")
        if not isinstance(declared_document, str):
            raise ValidationError("rights document SHA-256 is invalid")
        _sha(declared_document, "rights document SHA-256")
        _sha(observed_document_sha256, "observed rights document SHA-256")
        if declared_document != observed_document_sha256:
            raise ValidationError("rights document SHA-256 mismatch")
        if decision is RightsDecision.VERIFIED and rights["approval_status"] != "APPROVED":
            raise ValidationError("rights evidence is not approved")
        scope = rights["scope"]
        if not isinstance(scope, str):
            raise ValidationError("rights scope is invalid")
        return cls(
            verification_id,
            receipt.fixture_id,
            receipt.receipt_sha256,
            receipt.rights_evidence_sha256,
            observed_document_sha256,
            _canonical_sha256({"private_reference": reference}),
            receipt.source_identity_sha256,
            receipt.provenance_sha256,
            scope,
            decision,
            verified_by,
            verification_method,
            verified_at,
        )

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "verification_id": self.verification_id,
            "fixture_id": self.fixture_id,
            "fixture_receipt_sha256": self.fixture_receipt_sha256,
            "rights_evidence_sha256": self.rights_evidence_sha256,
            "rights_document_sha256": self.rights_document_sha256,
            "rights_reference_sha256": self.rights_reference_sha256,
            "source_identity_sha256": self.source_identity_sha256,
            "provenance_sha256": self.provenance_sha256,
            "scope": self.scope,
            "decision": self.decision.value,
            "verified_by": self.verified_by,
            "verification_method": self.verification_method,
            "verified_at": self.verified_at,
            "legal_judgment": "HUMAN_AUTHORIZED_EXTERNAL_RECORD_NOT_AUTOMATIC_LEGAL_DETERMINATION",
        }

    @property
    def verification_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "verification_sha256": self.verification_sha256}


@dataclass(frozen=True, slots=True)
class FinalizedFixtureAnnotation:
    """Explicit immutable finalization envelope around a Phase 2-E annotation."""

    annotation: HumanFixtureAnnotation
    notes: str
    finalized_by: str
    finalization_protocol_id: str
    finalization_protocol_version: str
    finalized_at: str
    timeline_role: str = "current_cover"
    schema_version: str = FINALIZED_ANNOTATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.annotation, HumanFixtureAnnotation):
            raise ValidationError("finalized annotation requires a HumanFixtureAnnotation")
        if not isinstance(self.notes, str):
            raise ValidationError("annotation notes must be a string")
        for value, field in (
            (self.finalized_by, "annotation finalized_by"),
            (self.finalization_protocol_id, "finalization protocol_id"),
            (self.finalization_protocol_version, "finalization protocol_version"),
        ):
            _nonempty(value, field)
        _timestamp(self.finalized_at, "annotation finalized_at")
        if self.timeline_role != "current_cover":
            raise ValidationError("finalized annotation timeline role must be current_cover")
        if self.schema_version != FINALIZED_ANNOTATION_SCHEMA_VERSION:
            raise ValidationError("finalized annotation schema is unsupported")
        donor = self.annotation.donor_reference
        if donor is not None and not _TYPED_DONOR_REFERENCE.fullmatch(donor):
            raise ValidationError("finalized annotation donor reference must be a typed non-path reference")

    @property
    def source_hash(self) -> str:
        return dict(self.annotation.source_audio_hashes)[self.timeline_role]

    def validate_against(
        self,
        receipt: FixtureQualificationReceipt,
        pcm_receipt: CanonicalFixturePcmReceipt,
    ) -> None:
        if (
            self.annotation.fixture_id != receipt.fixture_id
            or self.annotation.fixture_identity_sha256 != receipt.content_identity_sha256
            or pcm_receipt.fixture_id != receipt.fixture_id
            or pcm_receipt.fixture_receipt_sha256 != receipt.receipt_sha256
        ):
            raise ValidationError("finalized annotation differs from fixture admission identity")
        raw_hashes = {item.role: item.sha256_digest for item in receipt.audio}
        if dict(self.annotation.source_audio_hashes) != raw_hashes:
            raise ValidationError("finalized annotation source hashes differ from fixture receipt")
        timeline = next(item for item in pcm_receipt.audio if item.role == self.timeline_role)
        if (
            self.annotation.sample_rate != timeline.sample_rate
            or self.annotation.timeline_frame_count != timeline.frame_count
        ):
            raise ValidationError("finalized annotation timeline differs from canonical PCM receipt")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "annotation": self.annotation.to_dict(),
            "source_hash": self.source_hash,
            "created_at": self.annotation.annotated_at,
            "notes": self.notes,
            "finalized": True,
            "finalized_by": self.finalized_by,
            "finalization_protocol_id": self.finalization_protocol_id,
            "finalization_protocol_version": self.finalization_protocol_version,
            "finalized_at": self.finalized_at,
            "timeline_role": self.timeline_role,
        }

    @property
    def finalization_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "finalization_sha256": self.finalization_sha256}


class AnnotationAgreementStatus(StrEnum):
    INSUFFICIENT_SAMPLE = "INSUFFICIENT_SAMPLE"
    MEASURED_UNCALIBRATED = "MEASURED_UNCALIBRATED"


@dataclass(frozen=True, slots=True)
class AnnotationAgreementRecord:
    agreement_id: str
    fixture_id: str
    fixture_identity_sha256: str
    annotation_finalization_hashes: tuple[str, ...]
    annotator_count: int
    sample_rate: int
    status: AnnotationAgreementStatus
    contamination_start_disagreement_samples: int | None
    contamination_end_disagreement_samples: int | None
    left_anchor_edge_disagreement_samples: int | None
    right_anchor_edge_disagreement_samples: int | None
    blend_start_disagreement_samples: int | None
    blend_end_disagreement_samples: int | None
    created_at: str
    schema_version: str = ANNOTATION_AGREEMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _nonempty(self.agreement_id, "agreement_id")
        _nonempty(self.fixture_id, "agreement fixture_id")
        _sha(self.fixture_identity_sha256, "agreement fixture identity")
        if self.schema_version != ANNOTATION_AGREEMENT_SCHEMA_VERSION:
            raise ValidationError("annotation agreement schema is unsupported")
        if not isinstance(self.annotator_count, int) or isinstance(self.annotator_count, bool) or self.annotator_count < 1:
            raise ValidationError("annotation agreement requires at least one annotator")
        if self.sample_rate not in (44_100, 48_000):
            raise ValidationError("annotation agreement sample rate is unsupported")
        if len(self.annotation_finalization_hashes) != self.annotator_count:
            raise ValidationError("annotation agreement hashes differ from annotator count")
        for digest in self.annotation_finalization_hashes:
            _sha(digest, "annotation finalization SHA-256")
        if len(set(self.annotation_finalization_hashes)) != len(self.annotation_finalization_hashes):
            raise ValidationError("annotation agreement hashes must be unique")
        _timestamp(self.created_at, "annotation agreement created_at")
        values = (
            self.contamination_start_disagreement_samples,
            self.contamination_end_disagreement_samples,
            self.left_anchor_edge_disagreement_samples,
            self.right_anchor_edge_disagreement_samples,
            self.blend_start_disagreement_samples,
            self.blend_end_disagreement_samples,
        )
        if self.status is AnnotationAgreementStatus.INSUFFICIENT_SAMPLE:
            if self.annotator_count != 1 or any(value is not None for value in values):
                raise ValidationError("insufficient annotation agreement cannot claim measurements")
        else:
            if self.annotator_count < 2 or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values
            ):
                raise ValidationError("measured annotation agreement requires non-negative sample spreads")

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "agreement_id": self.agreement_id,
            "fixture_id": self.fixture_id,
            "fixture_identity_sha256": self.fixture_identity_sha256,
            "annotation_finalization_hashes": list(self.annotation_finalization_hashes),
            "annotator_count": self.annotator_count,
            "sample_rate": self.sample_rate,
            "status": self.status.value,
            "disagreement_samples": {
                "contamination_start": self.contamination_start_disagreement_samples,
                "contamination_end": self.contamination_end_disagreement_samples,
                "left_anchor_edge": self.left_anchor_edge_disagreement_samples,
                "right_anchor_edge": self.right_anchor_edge_disagreement_samples,
                "blend_start": self.blend_start_disagreement_samples,
                "blend_end": self.blend_end_disagreement_samples,
            },
            "created_at": self.created_at,
            "calibration_status": "UNCALIBRATED",
            "statistical_claim": (
                "NONE_INSUFFICIENT_SAMPLE"
                if self.status is AnnotationAgreementStatus.INSUFFICIENT_SAMPLE
                else "NONE_DESCRIPTIVE_SPREAD_ONLY"
            ),
        }

    @property
    def agreement_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "agreement_sha256": self.agreement_sha256}


def measure_annotation_agreement(
    agreement_id: str,
    annotations: Sequence[FinalizedFixtureAnnotation],
    *,
    created_at: str,
) -> AnnotationAgreementRecord:
    if not annotations:
        raise ValidationError("annotation agreement requires at least one finalized annotation")
    first = annotations[0].annotation
    annotators = [item.annotation.annotator_pseudonym for item in annotations]
    if len(annotators) != len(set(annotators)):
        raise ValidationError("annotation agreement accepts only one finalized revision per annotator")
    for item in annotations:
        annotation = item.annotation
        if (
            annotation.fixture_id != first.fixture_id
            or annotation.fixture_identity_sha256 != first.fixture_identity_sha256
            or dict(annotation.source_audio_hashes) != dict(first.source_audio_hashes)
            or annotation.sample_rate != first.sample_rate
            or annotation.timeline_frame_count != first.timeline_frame_count
            or annotation.span_schema_version != first.span_schema_version
            or annotation.annotation_protocol_id != first.annotation_protocol_id
            or annotation.annotation_protocol_version != first.annotation_protocol_version
        ):
            raise ValidationError("annotation agreement inputs do not share one fixture/protocol timeline")

    def spread(values: Sequence[int]) -> int:
        return max(values) - min(values)

    hashes = tuple(sorted(item.finalization_sha256 for item in annotations))
    if len(annotations) == 1:
        return AnnotationAgreementRecord(
            agreement_id,
            first.fixture_id,
            first.fixture_identity_sha256,
            hashes,
            1,
            first.sample_rate,
            AnnotationAgreementStatus.INSUFFICIENT_SAMPLE,
            None,
            None,
            None,
            None,
            None,
            None,
            created_at,
        )
    return AnnotationAgreementRecord(
        agreement_id,
        first.fixture_id,
        first.fixture_identity_sha256,
        hashes,
        len(annotations),
        first.sample_rate,
        AnnotationAgreementStatus.MEASURED_UNCALIBRATED,
        spread([item.annotation.acoustic_contamination_span.start_sample for item in annotations]),
        spread([item.annotation.acoustic_contamination_span.end_sample for item in annotations]),
        spread([item.annotation.stable_left_anchor.end_sample for item in annotations]),
        spread([item.annotation.stable_right_anchor.start_sample for item in annotations]),
        spread([item.annotation.blend_span.start_sample for item in annotations]),
        spread([item.annotation.blend_span.end_sample for item in annotations]),
        created_at,
    )


class FixtureAdmissionStatus(StrEnum):
    MISSING_AUDIO = "MISSING_AUDIO"
    RECEIVED = "RECEIVED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    RIGHTS_VERIFIED = "RIGHTS_VERIFIED"
    ANNOTATION_PENDING = "ANNOTATION_PENDING"
    QUALIFIED_FOR_EVALUATION = "QUALIFIED_FOR_EVALUATION"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class FixtureAdmissionRecord:
    record_id: str
    admission_id: str
    fixture_id: str
    fixture_version: str
    status: FixtureAdmissionStatus
    previous_record_sha256: str | None
    manifest_sha256: str | None
    fixture_receipt_sha256: str | None
    fixture_identity_sha256: str | None
    canonical_pcm_identity_sha256: str | None
    source_provenance_verification_sha256: str | None
    rights_verification_sha256: str | None
    annotation_hashes: tuple[str, ...]
    annotation_finalization_hashes: tuple[str, ...]
    created_at: str
    reason_codes: tuple[str, ...]
    schema_version: str = FIXTURE_ADMISSION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, field in (
            (self.record_id, "admission record_id"),
            (self.admission_id, "admission_id"),
            (self.fixture_id, "admission fixture_id"),
            (self.fixture_version, "fixture_version"),
        ):
            _nonempty(value, field)
        if self.schema_version != FIXTURE_ADMISSION_SCHEMA_VERSION:
            raise ValidationError("fixture admission schema is unsupported")
        _timestamp(self.created_at, "admission created_at")
        for value, field in (
            (self.previous_record_sha256, "previous admission record SHA-256"),
            (self.manifest_sha256, "admission manifest SHA-256"),
            (self.fixture_receipt_sha256, "admission fixture receipt SHA-256"),
            (self.fixture_identity_sha256, "admission fixture identity SHA-256"),
            (self.canonical_pcm_identity_sha256, "admission canonical PCM identity SHA-256"),
            (self.source_provenance_verification_sha256, "source/provenance verification SHA-256"),
            (self.rights_verification_sha256, "rights verification SHA-256"),
        ):
            if value is not None:
                _sha(value, field)
        for values, field in (
            (self.annotation_hashes, "annotation hash"),
            (self.annotation_finalization_hashes, "annotation finalization hash"),
        ):
            if len(values) != len(set(values)):
                raise ValidationError(f"{field} values must be unique")
            for value in values:
                _sha(value, field)
        if len(self.annotation_hashes) != len(self.annotation_finalization_hashes):
            raise ValidationError("annotation and finalization hash counts differ")
        if not self.reason_codes or len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValidationError("admission reason codes must be non-empty and unique")
        for reason in self.reason_codes:
            _nonempty(reason, "admission reason code")

        identity_values = (
            self.fixture_receipt_sha256,
            self.fixture_identity_sha256,
            self.canonical_pcm_identity_sha256,
            self.source_provenance_verification_sha256,
        )
        if self.status is FixtureAdmissionStatus.MISSING_AUDIO:
            if any(
                value is not None
                for value in (
                    self.manifest_sha256,
                    *identity_values,
                    self.rights_verification_sha256,
                )
            ) or self.annotation_hashes:
                raise ValidationError("missing-audio admission cannot claim verified evidence")
        elif self.status is FixtureAdmissionStatus.RECEIVED:
            if self.manifest_sha256 is None or any(value is not None for value in identity_values):
                raise ValidationError("received admission may bind only the redacted manifest")
        elif self.status in {
            FixtureAdmissionStatus.IDENTITY_VERIFIED,
            FixtureAdmissionStatus.RIGHTS_VERIFIED,
            FixtureAdmissionStatus.ANNOTATION_PENDING,
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
        }:
            if self.manifest_sha256 is None or any(value is None for value in identity_values):
                raise ValidationError("verified admission lacks identity/source closure")
            rights_required = self.status in {
                FixtureAdmissionStatus.RIGHTS_VERIFIED,
                FixtureAdmissionStatus.ANNOTATION_PENDING,
                FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
            }
            if rights_required != (self.rights_verification_sha256 is not None):
                raise ValidationError("admission rights verification does not match its state")
            qualified = self.status is FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION
            if qualified != bool(self.annotation_hashes):
                raise ValidationError("admission annotations do not match its evaluation state")
        elif self.status is FixtureAdmissionStatus.BLOCKED:
            if self.annotation_hashes:
                raise ValidationError("blocked admission cannot claim finalized annotations")

    @property
    def evaluation_permitted(self) -> bool:
        return self.status is FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION

    def _body(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "admission_id": self.admission_id,
            "fixture_id": self.fixture_id,
            "fixture_version": self.fixture_version,
            "status": self.status.value,
            "previous_record_sha256": self.previous_record_sha256,
            "manifest_sha256": self.manifest_sha256,
            "fixture_receipt_sha256": self.fixture_receipt_sha256,
            "fixture_identity_sha256": self.fixture_identity_sha256,
            "canonical_pcm_identity_sha256": self.canonical_pcm_identity_sha256,
            "source_provenance_verification_sha256": self.source_provenance_verification_sha256,
            "rights_verification_sha256": self.rights_verification_sha256,
            "annotation_hashes": list(self.annotation_hashes),
            "annotation_finalization_hashes": list(self.annotation_finalization_hashes),
            "created_at": self.created_at,
            "reason_codes": list(self.reason_codes),
            "evaluation_permitted": self.evaluation_permitted,
            "model_inference_permitted": False,
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
        }

    @property
    def record_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "record_sha256": self.record_sha256}


class FixtureAdmissionLedger:
    """Append-only in-memory validator for redacted admission records."""

    _TRANSITIONS = {
        FixtureAdmissionStatus.MISSING_AUDIO: {
            FixtureAdmissionStatus.RECEIVED,
            FixtureAdmissionStatus.BLOCKED,
        },
        FixtureAdmissionStatus.RECEIVED: {
            FixtureAdmissionStatus.IDENTITY_VERIFIED,
            FixtureAdmissionStatus.BLOCKED,
        },
        FixtureAdmissionStatus.IDENTITY_VERIFIED: {
            FixtureAdmissionStatus.RIGHTS_VERIFIED,
            FixtureAdmissionStatus.BLOCKED,
        },
        FixtureAdmissionStatus.RIGHTS_VERIFIED: {
            FixtureAdmissionStatus.ANNOTATION_PENDING,
            FixtureAdmissionStatus.BLOCKED,
        },
        FixtureAdmissionStatus.ANNOTATION_PENDING: {
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
            FixtureAdmissionStatus.BLOCKED,
        },
        FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION: set(),
        FixtureAdmissionStatus.BLOCKED: set(),
    }

    def __init__(self) -> None:
        self._records: dict[str, list[FixtureAdmissionRecord]] = {}
        self._record_ids: set[str] = set()
        self._record_hashes: set[str] = set()

    def append(self, record: FixtureAdmissionRecord) -> None:
        if record.record_id in self._record_ids or record.record_sha256 in self._record_hashes:
            raise ConflictError("fixture admission record is already present")
        chain = self._records.setdefault(record.admission_id, [])
        if not chain:
            if record.previous_record_sha256 is not None:
                raise ConflictError("first admission record cannot reference a predecessor")
            if record.status not in {
                FixtureAdmissionStatus.MISSING_AUDIO,
                FixtureAdmissionStatus.RECEIVED,
                FixtureAdmissionStatus.BLOCKED,
            }:
                raise ConflictError("admission chain cannot skip its initial state")
        else:
            previous = chain[-1]
            if record.previous_record_sha256 != previous.record_sha256:
                raise ConflictError("fixture admission predecessor hash mismatch")
            if record.status not in self._TRANSITIONS[previous.status]:
                raise ConflictError("fixture admission state transition is not permitted")
            if record.fixture_id != previous.fixture_id or record.fixture_version != previous.fixture_version:
                raise ConflictError("fixture admission identity changed within one chain")
            for field in (
                "manifest_sha256",
                "fixture_receipt_sha256",
                "fixture_identity_sha256",
                "canonical_pcm_identity_sha256",
                "source_provenance_verification_sha256",
                "rights_verification_sha256",
            ):
                before = getattr(previous, field)
                after = getattr(record, field)
                if before is not None and after != before:
                    raise ConflictError(f"fixture admission {field} changed within one chain")
        chain.append(record)
        self._record_ids.add(record.record_id)
        self._record_hashes.add(record.record_sha256)

    def records(self, admission_id: str) -> tuple[FixtureAdmissionRecord, ...]:
        return tuple(self._records.get(admission_id, ()))

    def latest(self, admission_id: str) -> FixtureAdmissionRecord:
        chain = self._records.get(admission_id)
        if not chain:
            raise ValidationError("fixture admission chain does not exist")
        return chain[-1]


class FixtureAdmissionWorkflow:
    """Trusted-local workflow that emits every admission state explicitly."""

    def __init__(
        self,
        admission_id: str,
        fixture_version: str,
        ingestion: RealFixtureIngestionResult,
        *,
        created_at: str,
    ) -> None:
        _nonempty(admission_id, "admission_id")
        _nonempty(fixture_version, "fixture_version")
        _timestamp(created_at, "admission created_at")
        self.admission_id = admission_id
        self.fixture_version = fixture_version
        self.ingestion = ingestion
        self.ledger = FixtureAdmissionLedger()
        self.pcm_receipt: CanonicalFixturePcmReceipt | None = None
        if ingestion.status is FixtureIngestionStatus.MISSING_AUDIO:
            self._append(
                FixtureAdmissionStatus.MISSING_AUDIO,
                created_at,
                ("MISSING_AUDIO", "RIGHTS_UNCONFIRMED", "ANNOTATION_UNAVAILABLE"),
            )
        else:
            if ingestion.receipt is None or ingestion.identity_sha256 is None:
                raise ValidationError("received fixture lacks its Phase 2-E qualification receipt")
            if not ingestion.private_storage_policy_verified:
                raise ValidationError(
                    "Phase 2-F admission requires configured private-root/repository-root verification"
                )
            self.pcm_receipt = CanonicalFixturePcmReceipt.from_ingestion(ingestion)
            self._append(FixtureAdmissionStatus.RECEIVED, created_at, ("PRIVATE_AUDIO_RECEIVED",))

    @property
    def current(self) -> FixtureAdmissionRecord:
        return self.ledger.latest(self.admission_id)

    def _append(
        self,
        status: FixtureAdmissionStatus,
        created_at: str,
        reason_codes: tuple[str, ...],
        *,
        source_verification: SourceProvenanceVerificationReceipt | None = None,
        rights_verification: RightsVerificationReceipt | None = None,
        annotations: Sequence[FinalizedFixtureAnnotation] = (),
    ) -> FixtureAdmissionRecord:
        previous = self.ledger.records(self.admission_id)
        prior = previous[-1] if previous else None
        receipt = self.ingestion.receipt
        identity_state = status in {
            FixtureAdmissionStatus.IDENTITY_VERIFIED,
            FixtureAdmissionStatus.RIGHTS_VERIFIED,
            FixtureAdmissionStatus.ANNOTATION_PENDING,
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
        }
        rights_state = status in {
            FixtureAdmissionStatus.RIGHTS_VERIFIED,
            FixtureAdmissionStatus.ANNOTATION_PENDING,
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
        }
        record = FixtureAdmissionRecord(
            record_id=f"{self.admission_id}.event-{len(previous) + 1:04d}",
            admission_id=self.admission_id,
            fixture_id=self.ingestion.fixture_id,
            fixture_version=self.fixture_version,
            status=status,
            previous_record_sha256=None if prior is None else prior.record_sha256,
            manifest_sha256=(
                None
                if status is FixtureAdmissionStatus.MISSING_AUDIO
                else (
                    prior.manifest_sha256
                    if prior is not None and prior.manifest_sha256 is not None
                    else receipt.manifest_sha256 if receipt else None
                )
            ),
            fixture_receipt_sha256=(
                receipt.receipt_sha256 if identity_state and receipt is not None else None
            ),
            fixture_identity_sha256=(
                self.ingestion.identity_sha256 if identity_state else None
            ),
            canonical_pcm_identity_sha256=(
                self.pcm_receipt.identity_sha256 if identity_state and self.pcm_receipt is not None else None
            ),
            source_provenance_verification_sha256=(
                source_verification.verification_sha256
                if source_verification is not None
                else prior.source_provenance_verification_sha256 if identity_state and prior is not None else None
            ),
            rights_verification_sha256=(
                rights_verification.verification_sha256
                if rights_verification is not None
                else prior.rights_verification_sha256 if rights_state and prior is not None else None
            ),
            annotation_hashes=tuple(sorted(item.annotation.annotation_hash for item in annotations)),
            annotation_finalization_hashes=tuple(sorted(item.finalization_sha256 for item in annotations)),
            created_at=created_at,
            reason_codes=reason_codes,
        )
        self.ledger.append(record)
        return record

    def receive(
        self,
        ingestion: RealFixtureIngestionResult,
        *,
        created_at: str,
    ) -> FixtureAdmissionRecord:
        """Resume the current missing-audio chain when private audio arrives."""

        if self.current.status is not FixtureAdmissionStatus.MISSING_AUDIO:
            raise ConflictError("fixture receive requires MISSING_AUDIO state")
        if (
            ingestion.fixture_id != self.ingestion.fixture_id
            or ingestion.status is not FixtureIngestionStatus.READY_PRIVATE
            or ingestion.receipt is None
            or ingestion.identity_sha256 is None
            or not ingestion.private_storage_policy_verified
        ):
            raise ValidationError("received fixture lacks matching private-storage qualification")
        self.ingestion = ingestion
        self.pcm_receipt = CanonicalFixturePcmReceipt.from_ingestion(ingestion)
        return self._append(
            FixtureAdmissionStatus.RECEIVED,
            created_at,
            ("PRIVATE_AUDIO_RECEIVED", "MISSING_AUDIO_RESOLVED"),
        )

    def verify_identity(
        self,
        verification: SourceProvenanceVerificationReceipt,
        *,
        created_at: str,
    ) -> FixtureAdmissionRecord:
        if self.current.status is not FixtureAdmissionStatus.RECEIVED:
            raise ConflictError("fixture identity verification requires RECEIVED state")
        receipt = self.ingestion.receipt
        if receipt is None or self.pcm_receipt is None:
            raise ValidationError("fixture identity verification lacks ingestion closure")
        if (
            verification.fixture_id != receipt.fixture_id
            or verification.fixture_receipt_sha256 != receipt.receipt_sha256
            or verification.source_identity_sha256 != receipt.source_identity_sha256
            or verification.provenance_sha256 != receipt.provenance_sha256
        ):
            raise ValidationError("source/provenance verification differs from fixture receipt")
        return self._append(
            FixtureAdmissionStatus.IDENTITY_VERIFIED,
            created_at,
            ("AUDIO_HASH_FORMAT_IDENTITY_VERIFIED", "SOURCE_PROVENANCE_RECORDS_RESOLVED"),
            source_verification=verification,
        )

    def verify_rights(
        self,
        verification: RightsVerificationReceipt,
        *,
        created_at: str,
    ) -> tuple[FixtureAdmissionRecord, ...]:
        if self.current.status is not FixtureAdmissionStatus.IDENTITY_VERIFIED:
            raise ConflictError("rights verification requires IDENTITY_VERIFIED state")
        receipt = self.ingestion.receipt
        if receipt is None or (
            verification.fixture_id != receipt.fixture_id
            or verification.fixture_receipt_sha256 != receipt.receipt_sha256
            or verification.rights_evidence_sha256 != receipt.rights_evidence_sha256
            or verification.source_identity_sha256 != receipt.source_identity_sha256
            or verification.provenance_sha256 != receipt.provenance_sha256
        ):
            raise ValidationError("rights verification differs from fixture receipt")
        if verification.decision is not RightsDecision.VERIFIED:
            blocked = self.block(("RIGHTS_DENIED",), created_at=created_at)
            return (blocked,)
        rights = self._append(
            FixtureAdmissionStatus.RIGHTS_VERIFIED,
            created_at,
            ("EXTERNAL_RIGHTS_DOCUMENT_HASH_VERIFIED", "HUMAN_RIGHTS_APPROVAL_RECORDED"),
            rights_verification=verification,
        )
        pending = self._append(
            FixtureAdmissionStatus.ANNOTATION_PENDING,
            created_at,
            ("RIGHTS_VERIFIED", "FINALIZED_HUMAN_ANNOTATION_REQUIRED"),
        )
        return rights, pending

    def qualify_annotations(
        self,
        annotations: Sequence[FinalizedFixtureAnnotation],
        *,
        created_at: str,
    ) -> FixtureAdmissionRecord:
        if self.current.status is not FixtureAdmissionStatus.ANNOTATION_PENDING:
            raise ConflictError("fixture qualification requires ANNOTATION_PENDING state")
        if not annotations:
            raise ValidationError("fixture qualification requires a finalized human annotation")
        receipt = self.ingestion.receipt
        if receipt is None or self.pcm_receipt is None:
            raise ValidationError("fixture qualification lacks ingestion closure")
        annotators: set[str] = set()
        for item in annotations:
            item.validate_against(receipt, self.pcm_receipt)
            annotator = item.annotation.annotator_pseudonym
            if annotator in annotators:
                raise ValidationError("fixture qualification accepts one finalized revision per annotator")
            annotators.add(annotator)
        return self._append(
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
            created_at,
            ("FINALIZED_HUMAN_ANNOTATION_BOUND", "QUALIFIED_FOR_MODEL_FREE_EVALUATION"),
            annotations=annotations,
        )

    def block(self, reason_codes: tuple[str, ...], *, created_at: str) -> FixtureAdmissionRecord:
        if self.current.status in {
            FixtureAdmissionStatus.BLOCKED,
            FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
        }:
            raise ConflictError("terminal fixture admission cannot be changed")
        previous = self.current
        record = FixtureAdmissionRecord(
            record_id=f"{self.admission_id}.event-{len(self.ledger.records(self.admission_id)) + 1:04d}",
            admission_id=self.admission_id,
            fixture_id=previous.fixture_id,
            fixture_version=previous.fixture_version,
            status=FixtureAdmissionStatus.BLOCKED,
            previous_record_sha256=previous.record_sha256,
            manifest_sha256=previous.manifest_sha256,
            fixture_receipt_sha256=previous.fixture_receipt_sha256,
            fixture_identity_sha256=previous.fixture_identity_sha256,
            canonical_pcm_identity_sha256=previous.canonical_pcm_identity_sha256,
            source_provenance_verification_sha256=previous.source_provenance_verification_sha256,
            rights_verification_sha256=previous.rights_verification_sha256,
            annotation_hashes=(),
            annotation_finalization_hashes=(),
            created_at=created_at,
            reason_codes=reason_codes,
        )
        self.ledger.append(record)
        return record

    def public_status(self) -> dict[str, object]:
        """Return a path/audio/document-free projection suitable for local UI/API."""

        current = self.current
        return {
            "admission_id": self.admission_id,
            "fixture_id": current.fixture_id,
            "fixture_version": current.fixture_version,
            "status": current.status.value,
            "evaluation_permitted": current.evaluation_permitted,
            "model_inference_permitted": False,
            "record_sha256": current.record_sha256,
            "reason_codes": list(current.reason_codes),
        }


__all__ = [
    "ANNOTATION_AGREEMENT_SCHEMA_VERSION",
    "AnnotationAgreementRecord",
    "AnnotationAgreementStatus",
    "CANONICAL_PCM_RECEIPT_SCHEMA_VERSION",
    "CanonicalFixturePcmReceipt",
    "CanonicalPcmAudioReceipt",
    "FINALIZED_ANNOTATION_SCHEMA_VERSION",
    "FIXTURE_ADMISSION_SCHEMA_VERSION",
    "FinalizedFixtureAnnotation",
    "FixtureAdmissionLedger",
    "FixtureAdmissionRecord",
    "FixtureAdmissionStatus",
    "FixtureAdmissionWorkflow",
    "RIGHTS_VERIFICATION_SCHEMA_VERSION",
    "RightsDecision",
    "RightsVerificationReceipt",
    "SOURCE_PROVENANCE_VERIFICATION_SCHEMA_VERSION",
    "SourceProvenanceVerificationReceipt",
    "measure_annotation_agreement",
]
