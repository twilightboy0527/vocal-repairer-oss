"""Fail-closed ingestion for private real-audio regression fixtures.

The registry reads only PCM16 WAV metadata/bytes explicitly named by a user
fixture manifest.  It never generates audio, resolves a network URL, loads a
model, or copies private fixture audio into the repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
from typing import Any

from .audio import PCM16Audio, decode_pcm16_wav
from .domain import SampleSpan
from .errors import ConflictError, ValidationError


REAL_FIXTURE_SCHEMA_VERSION = "vocal-repairer.real-repair-fixture/1.2"
LEGACY_REAL_FIXTURE_SCHEMA_VERSION = "vocal-repairer.real-repair-fixture/1.1"
_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_FIXTURE_ID = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_TOP_LEVEL_FIELDS = {
    "schema_version",
    "fixture_id",
    "display_name",
    "semantic_case",
    "fixture_status",
    "audio_present",
    "repository_storage_permitted",
    "redistribution_permitted",
    "rights_status",
    "original_vocal",
    "current_cover",
    "corrected_guide",
    "target_span",
    "singer",
    "lyrics",
    "phone_sequence",
    "semantic_span",
    "coarse_phone_span",
    "acoustic_contamination_span",
    "anchors",
    "blend_span",
    "donor_metadata",
    "recording_condition",
    "acceptance_dimensions",
    "execution_status",
}
_PHASE2E_TOP_LEVEL_FIELDS = {
    *_TOP_LEVEL_FIELDS,
    "source_identity",
    "rights_evidence",
    "provenance",
}
_AUDIO_FIELDS = {
    "filename",
    "private_path",
    "rights_owner",
    "source",
    "sha256",
    "byte_size",
    "sample_rate",
    "channels",
    "internal_testing_permitted",
    "public_distribution_permitted",
}
_PHASE2E_AUDIO_FIELDS = {
    *_AUDIO_FIELDS,
    "source_sha256",
    "frame_count",
}
_SOURCE_IDENTITY_FIELDS = {
    "source_id",
    "source_kind",
    "singer_id",
    "song_id",
    "recording_id",
    "source_record_sha256",
}
_RIGHTS_EVIDENCE_FIELDS = {
    "evidence_id",
    "reference",
    "document_sha256",
    "scope",
    "approved_by",
    "approved_at",
    "approval_status",
}
_PROVENANCE_FIELDS = {
    "record_id",
    "record_version",
    "record_sha256",
    "created_by",
    "created_at",
}


class FixtureIngestionStatus(StrEnum):
    MISSING_AUDIO = "MISSING_AUDIO"
    READY_PRIVATE = "READY_PRIVATE"


@dataclass(frozen=True, slots=True)
class VerifiedFixtureAudio:
    role: str
    sha256_digest: str
    source_sha256: str | None
    byte_size: int
    sample_rate: int
    channels: int
    frame_count: int
    audio: PCM16Audio

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "sha256": self.sha256_digest,
            "source_sha256": self.source_sha256,
            "byte_size": self.byte_size,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frame_count": self.frame_count,
        }


@dataclass(frozen=True, slots=True)
class FixtureAudioReceipt:
    """Path-free, PCM-free identity for one qualified fixture audio role."""

    role: str
    sha256_digest: str
    source_sha256: str | None
    byte_size: int
    sample_rate: int
    channels: int
    frame_count: int

    @classmethod
    def from_verified(cls, value: VerifiedFixtureAudio) -> "FixtureAudioReceipt":
        return cls(
            value.role,
            value.sha256_digest,
            value.source_sha256,
            value.byte_size,
            value.sample_rate,
            value.channels,
            value.frame_count,
        )

    def __post_init__(self) -> None:
        if self.role not in {"original_vocal", "current_cover", "corrected_guide"}:
            raise ValidationError("fixture audio receipt role is unsupported")
        if not _SHA256.fullmatch(self.sha256_digest):
            raise ValidationError("fixture audio receipt hash must be uppercase SHA-256")
        if self.source_sha256 is not None and not _SHA256.fullmatch(self.source_sha256):
            raise ValidationError("fixture audio source hash must be uppercase SHA-256")
        if not isinstance(self.byte_size, int) or isinstance(self.byte_size, bool) or self.byte_size < 1:
            raise ValidationError("fixture audio receipt byte size must be positive")
        if self.sample_rate not in (44_100, 48_000) or self.channels not in (1, 2):
            raise ValidationError("fixture audio receipt format is unsupported")
        if not isinstance(self.frame_count, int) or isinstance(self.frame_count, bool) or self.frame_count < 1:
            raise ValidationError("fixture audio receipt frame count must be positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "sha256": self.sha256_digest,
            "source_sha256": self.source_sha256,
            "byte_size": self.byte_size,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frame_count": self.frame_count,
        }


@dataclass(frozen=True, slots=True)
class FixtureQualificationReceipt:
    """Redacted, immutable result of one fixture qualification snapshot.

    The receipt deliberately excludes local paths and audio bytes.  Evaluator
    and calibration artifacts can bind to ``receipt_sha256`` without copying a
    private fixture manifest into the repository.
    """

    fixture_id: str
    schema_version: str
    fixture_status: FixtureIngestionStatus
    manifest_sha256: str
    content_identity_sha256: str | None
    source_identity_sha256: str | None
    rights_evidence_sha256: str | None
    provenance_sha256: str | None
    audio: tuple[FixtureAudioReceipt, ...]
    calibration_ready: bool
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not _FIXTURE_ID.fullmatch(self.fixture_id):
            raise ValidationError("fixture qualification receipt ID is invalid")
        if self.schema_version not in (LEGACY_REAL_FIXTURE_SCHEMA_VERSION, REAL_FIXTURE_SCHEMA_VERSION):
            raise ValidationError("fixture qualification receipt schema is unsupported")
        if not _SHA256.fullmatch(self.manifest_sha256):
            raise ValidationError("fixture qualification manifest hash must be uppercase SHA-256")
        for value, field in (
            (self.content_identity_sha256, "content identity"),
            (self.source_identity_sha256, "source identity"),
            (self.rights_evidence_sha256, "rights evidence"),
            (self.provenance_sha256, "provenance"),
        ):
            if value is not None and not _SHA256.fullmatch(value):
                raise ValidationError(f"fixture qualification {field} hash must be uppercase SHA-256")
        roles = [item.role for item in self.audio]
        if len(roles) != len(set(roles)):
            raise ValidationError("fixture qualification audio roles must be unique")
        if not self.reason_codes or len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValidationError("fixture qualification reason codes must be non-empty and unique")
        for reason in self.reason_codes:
            if not isinstance(reason, str) or not reason.strip():
                raise ValidationError("fixture qualification reason code cannot be empty")
        if self.fixture_status is FixtureIngestionStatus.MISSING_AUDIO:
            if self.audio or self.calibration_ready or any(
                value is not None
                for value in (
                    self.content_identity_sha256,
                    self.source_identity_sha256,
                    self.rights_evidence_sha256,
                    self.provenance_sha256,
                )
            ):
                raise ValidationError("missing-audio qualification receipt cannot claim verified assets")
        else:
            if set(roles) != {"original_vocal", "current_cover", "corrected_guide"}:
                raise ValidationError("ready qualification receipt requires all three audio roles")
            if self.content_identity_sha256 is None:
                raise ValidationError("ready qualification receipt requires content identity")
        if self.calibration_ready and (
            self.schema_version != REAL_FIXTURE_SCHEMA_VERSION
            or self.source_identity_sha256 is None
            or self.rights_evidence_sha256 is None
            or self.provenance_sha256 is None
            or any(item.source_sha256 is None for item in self.audio)
        ):
            raise ValidationError("calibration-ready receipt lacks Phase 2-E provenance closure")

    def _body(self) -> dict[str, object]:
        return {
            "fixture_id": self.fixture_id,
            "schema_version": self.schema_version,
            "fixture_status": self.fixture_status.value,
            "manifest_sha256": self.manifest_sha256,
            "content_identity_sha256": self.content_identity_sha256,
            "source_identity_sha256": self.source_identity_sha256,
            "rights_evidence_sha256": self.rights_evidence_sha256,
            "provenance_sha256": self.provenance_sha256,
            "audio": [item.to_dict() for item in self.audio],
            "calibration_ready": self.calibration_ready,
            "reason_codes": list(self.reason_codes),
        }

    @property
    def receipt_sha256(self) -> str:
        return _canonical_sha256(self._body())

    def to_dict(self) -> dict[str, object]:
        return {**self._body(), "receipt_sha256": self.receipt_sha256}


@dataclass(frozen=True, slots=True)
class RealFixtureIngestionResult:
    fixture_id: str
    status: FixtureIngestionStatus
    executable: bool
    identity_sha256: str | None
    audio: tuple[VerifiedFixtureAudio, ...]
    reason_codes: tuple[str, ...]
    calibration_ready: bool = False
    receipt: FixtureQualificationReceipt | None = None
    private_storage_policy_verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "fixture_id": self.fixture_id,
            "status": self.status.value,
            "executable": self.executable,
            "identity_sha256": self.identity_sha256,
            "audio": [item.to_dict() for item in self.audio],
            "reason_codes": list(self.reason_codes),
            "calibration_ready": self.calibration_ready,
            "receipt": None if self.receipt is None else self.receipt.to_dict(),
            "private_storage_policy_verified": self.private_storage_policy_verified,
        }


def _strict_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"real fixture JSON contains duplicate key: {key}")
        result[key] = value
    return result


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest().upper()


def _timestamp(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} is invalid") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} requires a timezone")
    return value


def _redacted_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical qualification view without private filesystem paths."""

    redacted = json.loads(json.dumps(manifest, ensure_ascii=False, allow_nan=False))
    for role in ("original_vocal", "current_cover", "corrected_guide"):
        value = redacted.get(role)
        if isinstance(value, dict) and "private_path" in value:
            value["private_path"] = "<redacted-private-path>" if value["private_path"] else None
    return redacted


def _nonempty_record(value: object, expected: set[str], field: str) -> dict[str, Any]:
    record = _require_exact_fields(value, expected, field)
    for name, item in record.items():
        if not isinstance(item, str) or not item.strip():
            raise ValidationError(f"{field}.{name} is required")
    return record


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError("real fixture manifest is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise ValidationError("real fixture manifest must be an object")
    return value


def _require_exact_fields(value: object, expected: set[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValidationError(f"{field} fields are incomplete or unknown")
    return value


def _span(value: object, field: str) -> tuple[SampleSpan, int]:
    item = _require_exact_fields(value, {"start_sample", "end_sample", "sample_rate"}, field)
    rate = item["sample_rate"]
    if rate not in (44_100, 48_000):
        raise ValidationError(f"{field} sample rate is unsupported")
    return SampleSpan(item["start_sample"], item["end_sample"]), rate


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_private_audio(
    manifest_path: Path,
    value: str,
    *,
    private_root: Path | None = None,
    repository_root: Path | None = None,
) -> Path:
    supplied = Path(value)
    if supplied.is_absolute():
        candidate = supplied
    else:
        root = manifest_path.parent.resolve(strict=True)
        candidate = (root / supplied).resolve(strict=True)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValidationError("relative private fixture path escaped the manifest directory") from exc
    try:
        metadata = candidate.lstat()
    except OSError as exc:
        raise ValidationError("private fixture audio is missing") from exc
    reparse = candidate.is_symlink() or bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )
    if reparse or not stat.S_ISREG(metadata.st_mode):
        raise ValidationError("private fixture audio must be a non-reparse regular file")
    resolved = candidate.resolve(strict=True)
    if private_root is not None and not _is_within(resolved, private_root):
        raise ValidationError("private fixture audio is outside the configured private root")
    if repository_root is not None and _is_within(resolved, repository_root):
        raise ValidationError("private fixture audio cannot be stored inside the repository")
    return resolved


def _verify_audio(
    role: str,
    value: object,
    manifest_path: Path,
    *,
    schema_version: str,
    private_root: Path | None = None,
    repository_root: Path | None = None,
) -> VerifiedFixtureAudio:
    phase2e = schema_version == REAL_FIXTURE_SCHEMA_VERSION
    expected_fields = _PHASE2E_AUDIO_FIELDS if phase2e else _AUDIO_FIELDS
    item = _require_exact_fields(value, expected_fields, f"{role} audio metadata")
    for field in ("filename", "private_path", "rights_owner", "source", "sha256"):
        if not isinstance(item[field], str) or not item[field].strip():
            raise ValidationError(f"{role}.{field} is required")
    if not _SHA256.fullmatch(item["sha256"]):
        raise ValidationError(f"{role}.sha256 must be uppercase SHA-256")
    source_sha256 = item.get("source_sha256")
    if phase2e and (not isinstance(source_sha256, str) or not _SHA256.fullmatch(source_sha256)):
        raise ValidationError(f"{role}.source_sha256 must be uppercase SHA-256")
    if item["internal_testing_permitted"] is not True or item["public_distribution_permitted"] is not False:
        raise ValidationError(f"{role} rights do not permit this private regression use")
    path = _resolve_private_audio(
        manifest_path,
        item["private_path"],
        private_root=private_root,
        repository_root=repository_root,
    )
    if path.name != item["filename"]:
        raise ValidationError(f"{role} filename differs from the private path")
    payload = path.read_bytes()
    observed_hash = sha256(payload).hexdigest().upper()
    if observed_hash != item["sha256"]:
        raise ValidationError(f"{role} SHA-256 mismatch")
    if len(payload) != item["byte_size"]:
        raise ValidationError(f"{role} byte size mismatch")
    try:
        audio = decode_pcm16_wav(payload)
    except Exception as exc:
        raise ValidationError(f"{role} is not supported PCM16 WAV") from exc
    if audio.sample_rate != item["sample_rate"] or audio.channels != item["channels"]:
        raise ValidationError(f"{role} WAV format differs from manifest metadata")
    if phase2e and audio.frame_count != item["frame_count"]:
        raise ValidationError(f"{role} duration/frame_count differs from manifest metadata")
    return VerifiedFixtureAudio(
        role,
        observed_hash,
        source_sha256,
        len(payload),
        audio.sample_rate,
        audio.channels,
        audio.frame_count,
        audio,
    )


def _fixture_identity(manifest: dict[str, Any], audio: tuple[VerifiedFixtureAudio, ...]) -> str:
    body = {
        "schema": "vocal-repairer.real-fixture-content-identity/1.1",
        "audio": {
            item.role: {
                "audio_sha256": item.sha256_digest,
                "source_sha256": item.source_sha256,
                "frame_count": item.frame_count,
                "sample_rate": item.sample_rate,
                "channels": item.channels,
            }
            for item in audio
        },
        "lyrics": manifest["lyrics"],
        "phone_sequence": manifest["phone_sequence"],
        "target_span": manifest["target_span"],
        "semantic_span": manifest["semantic_span"],
        "coarse_phone_span": manifest["coarse_phone_span"],
        "acoustic_contamination_span": manifest["acoustic_contamination_span"],
        "anchors": manifest["anchors"],
        "blend_span": manifest["blend_span"],
        "singer": manifest["singer"],
        "donor_metadata": manifest["donor_metadata"],
        "recording_condition": manifest["recording_condition"],
        "source_identity": manifest.get("source_identity"),
    }
    return _canonical_sha256(body)


class RealFixtureRegistry:
    """Session-local duplicate guard and strict private fixture verifier."""

    def __init__(
        self,
        *,
        private_root: Path | None = None,
        repository_root: Path | None = None,
    ) -> None:
        if (private_root is None) != (repository_root is None):
            raise ValidationError("private and repository roots must be configured together")
        self._private_root: Path | None = None
        self._repository_root: Path | None = None
        if private_root is not None and repository_root is not None:
            if not private_root.is_absolute() or not repository_root.is_absolute():
                raise ValidationError("private and repository roots must be absolute")
            try:
                supplied_private = private_root.lstat()
                supplied_repository = repository_root.lstat()
            except OSError as exc:
                raise ValidationError("private and repository roots must already exist") from exc
            if not stat.S_ISDIR(supplied_private.st_mode) or not stat.S_ISDIR(supplied_repository.st_mode):
                raise ValidationError("private and repository roots must be directories")
            if private_root.is_symlink() or repository_root.is_symlink():
                raise ValidationError("private and repository roots cannot be symlinks")
            resolved_private = private_root.resolve(strict=True)
            resolved_repository = repository_root.resolve(strict=True)
            if _is_within(resolved_private, resolved_repository):
                raise ValidationError("private fixture root must remain outside the repository")
            self._private_root = resolved_private
            self._repository_root = resolved_repository
        self._fixture_ids: set[str] = set()
        self._identities: set[str] = set()

    def ingest(self, manifest_path: Path) -> RealFixtureIngestionResult:
        if not isinstance(manifest_path, Path) or not manifest_path.is_absolute():
            raise ValidationError("real fixture manifest path must be absolute")
        manifest = _load_manifest(manifest_path)
        return self.ingest_manifest(manifest, manifest_path=manifest_path)

    def ingest_manifest(
        self,
        manifest: dict[str, Any],
        *,
        manifest_path: Path,
    ) -> RealFixtureIngestionResult:
        if not isinstance(manifest, dict):
            raise ValidationError("real fixture manifest must be an object")
        if not isinstance(manifest_path, Path) or not manifest_path.is_absolute():
            raise ValidationError("real fixture manifest path must be absolute")
        if self._private_root is not None and self._repository_root is not None:
            resolved_manifest = manifest_path.resolve(strict=False)
            if not _is_within(resolved_manifest, self._private_root):
                raise ValidationError("real fixture manifest is outside the configured private root")
            if _is_within(resolved_manifest, self._repository_root):
                raise ValidationError("real fixture manifest cannot be stored inside the repository")
        schema_version = manifest.get("schema_version")
        if schema_version not in (LEGACY_REAL_FIXTURE_SCHEMA_VERSION, REAL_FIXTURE_SCHEMA_VERSION):
            raise ValidationError("real fixture schema version is unsupported")
        phase2e = schema_version == REAL_FIXTURE_SCHEMA_VERSION
        item = _require_exact_fields(
            manifest,
            _PHASE2E_TOP_LEVEL_FIELDS if phase2e else _TOP_LEVEL_FIELDS,
            "real fixture manifest",
        )
        fixture_id = item["fixture_id"]
        if not isinstance(fixture_id, str) or not _FIXTURE_ID.fullmatch(fixture_id):
            raise ValidationError("real fixture ID is invalid")
        if fixture_id in self._fixture_ids:
            raise ConflictError("duplicate real fixture ID")
        if item["repository_storage_permitted"] is not False or item["redistribution_permitted"] is not False:
            raise ValidationError("real fixture audio must remain private and outside the repository")
        manifest_sha256 = _canonical_sha256(_redacted_manifest(item))

        if item["fixture_status"] == "MISSING_AUDIO":
            if item["audio_present"] is not False or item["execution_status"] != "open_missing_audio":
                raise ValidationError("MISSING_AUDIO fixture state is inconsistent")
            for role in ("original_vocal", "current_cover", "corrected_guide"):
                audio_item = _require_exact_fields(
                    item[role],
                    _PHASE2E_AUDIO_FIELDS if phase2e else _AUDIO_FIELDS,
                    f"{role} audio metadata",
                )
                observed_fields = ["sha256", "byte_size", "sample_rate", "channels"]
                if phase2e:
                    observed_fields.extend(("source_sha256", "frame_count"))
                if any(audio_item[field] is not None for field in observed_fields):
                    raise ValidationError("MISSING_AUDIO fixture cannot claim observed audio metadata")
                if audio_item["internal_testing_permitted"] is not False:
                    raise ValidationError("MISSING_AUDIO fixture cannot claim audio-use permission")
            if phase2e and any(item[field] is not None for field in ("source_identity", "rights_evidence", "provenance")):
                raise ValidationError("MISSING_AUDIO fixture cannot claim completed provenance or rights evidence")
            reason_codes = ("MISSING_AUDIO", "EVIDENCE_INCOMPLETE", "RIGHTS_UNCONFIRMED")
            receipt = FixtureQualificationReceipt(
                fixture_id,
                schema_version,
                FixtureIngestionStatus.MISSING_AUDIO,
                manifest_sha256,
                None,
                None,
                None,
                None,
                (),
                False,
                reason_codes,
            )
            self._fixture_ids.add(fixture_id)
            return RealFixtureIngestionResult(
                fixture_id,
                FixtureIngestionStatus.MISSING_AUDIO,
                False,
                None,
                (),
                reason_codes,
                False,
                receipt,
                False,
            )

        if item["fixture_status"] == "EXECUTED":
            raise ValidationError("fixture execution state cannot be trusted as ingestion input")
        if item["fixture_status"] != "READY_PRIVATE":
            raise ValidationError("real fixture status is unsupported")
        if item["audio_present"] is not True or item["rights_status"] != "confirmed_private_test":
            raise ValidationError("ready fixture requires confirmed private-test rights")
        if item["execution_status"] != "ready_private":
            raise ValidationError("ready fixture execution status is inconsistent")
        for required in ("singer", "lyrics", "phone_sequence", "donor_metadata", "recording_condition", "anchors"):
            if item[required] is None:
                raise ValidationError(f"ready fixture requires {required}")
        if not isinstance(item["singer"], str) or not item["singer"].strip():
            raise ValidationError("ready fixture singer identity is invalid")
        lyrics = _require_exact_fields(item["lyrics"], {"source_text", "target_text", "language"}, "lyrics")
        if (
            lyrics["language"] != "ja"
            or not isinstance(lyrics["source_text"], str)
            or not lyrics["source_text"].strip()
            or not isinstance(lyrics["target_text"], str)
            or not lyrics["target_text"].strip()
        ):
            raise ValidationError("ready fixture lyrics metadata is invalid")
        phones = _require_exact_fields(
            item["phone_sequence"],
            {"phone_set", "source", "target"},
            "phone_sequence",
        )
        if not isinstance(phones["phone_set"], str) or not phones["phone_set"].strip():
            raise ValidationError("ready fixture phone_set is invalid")
        for side in ("source", "target"):
            if (
                not isinstance(phones[side], list)
                or not phones[side]
                or any(not isinstance(phone, str) or not phone.strip() for phone in phones[side])
            ):
                raise ValidationError(f"ready fixture {side} phone sequence is invalid")
        for field in ("donor_metadata", "recording_condition"):
            if not isinstance(item[field], dict) or not item[field]:
                raise ValidationError(f"ready fixture {field} must be a non-empty object")
            try:
                _canonical_sha256(item[field])
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"ready fixture {field} is not canonical JSON") from exc

        source_identity: dict[str, Any] | None = None
        rights_evidence: dict[str, Any] | None = None
        provenance: dict[str, Any] | None = None
        source_identity_sha256: str | None = None
        rights_evidence_sha256: str | None = None
        provenance_sha256: str | None = None
        if phase2e:
            source_identity = _nonempty_record(
                item["source_identity"],
                _SOURCE_IDENTITY_FIELDS,
                "source_identity",
            )
            rights_evidence = _nonempty_record(
                item["rights_evidence"],
                _RIGHTS_EVIDENCE_FIELDS,
                "rights_evidence",
            )
            provenance = _nonempty_record(
                item["provenance"],
                _PROVENANCE_FIELDS,
                "provenance",
            )
            for value, field in (
                (source_identity["source_record_sha256"], "source_identity.source_record_sha256"),
                (rights_evidence["document_sha256"], "rights_evidence.document_sha256"),
                (provenance["record_sha256"], "provenance.record_sha256"),
            ):
                if not _SHA256.fullmatch(value):
                    raise ValidationError(f"{field} must be uppercase SHA-256")
            if source_identity["source_kind"] not in ("USER_RECORDING", "AUTHORIZED_DERIVATIVE"):
                raise ValidationError("source_identity.source_kind is unsupported")
            _timestamp(rights_evidence["approved_at"], "rights_evidence.approved_at")
            _timestamp(provenance["created_at"], "provenance.created_at")
            if rights_evidence["scope"] != "PRIVATE_TEST_AND_CALIBRATION":
                raise ValidationError("rights evidence does not cover private calibration use")
            if rights_evidence["approval_status"] != "APPROVED":
                raise ValidationError("rights evidence is not explicitly approved")
            if source_identity["singer_id"] != item["singer"]:
                raise ValidationError("source identity singer differs from fixture singer")
            source_identity_sha256 = _canonical_sha256(source_identity)
            rights_evidence_sha256 = _canonical_sha256(rights_evidence)
            provenance_sha256 = _canonical_sha256(provenance)

        audio = tuple(
            _verify_audio(
                role,
                item[role],
                manifest_path,
                schema_version=schema_version,
                private_root=self._private_root,
                repository_root=self._repository_root,
            )
            for role in ("original_vocal", "current_cover", "corrected_guide")
        )
        rates = {entry.sample_rate for entry in audio}
        if len(rates) != 1:
            raise ValidationError("real fixture audio sample rates differ")
        canonical_rate = next(iter(rates))
        spans = {
            name: _span(item[name], name)
            for name in (
                "target_span",
                "semantic_span",
                "coarse_phone_span",
                "acoustic_contamination_span",
                "blend_span",
            )
        }
        anchors = _require_exact_fields(item["anchors"], {"left", "right"}, "anchors")
        left_anchor = _span(anchors["left"], "anchors.left")
        right_anchor = _span(anchors["right"], "anchors.right")
        if any(rate != canonical_rate for _span_value, rate in (*spans.values(), left_anchor, right_anchor)):
            raise ValidationError("fixture span sample rates differ from audio")
        target_span = spans["target_span"][0]
        semantic = spans["semantic_span"][0]
        coarse = spans["coarse_phone_span"][0]
        contamination = spans["acoustic_contamination_span"][0]
        blend = spans["blend_span"][0]
        if not coarse.contains(semantic):
            raise ValidationError("coarse_phone_span must contain semantic_span")
        if not contamination.contains(coarse):
            raise ValidationError("acoustic_contamination_span must contain coarse_phone_span")
        if not blend.contains(contamination):
            raise ValidationError("blend_span must contain acoustic_contamination_span")
        if left_anchor[0].end_sample > blend.start_sample or right_anchor[0].start_sample < blend.end_sample:
            raise ValidationError("stable anchors must remain outside blend_span")
        timeline_end = max(
            target_span.end_sample,
            blend.end_sample,
            left_anchor[0].end_sample,
            right_anchor[0].end_sample,
        )
        audio_by_role = {entry.role: entry for entry in audio}
        for role in ("original_vocal", "current_cover"):
            if audio_by_role[role].frame_count < timeline_end:
                raise ValidationError(f"{role} duration does not cover fixture spans")
        guide_frames = audio_by_role["corrected_guide"].frame_count
        if guide_frames != target_span.length and guide_frames < target_span.end_sample:
            raise ValidationError("corrected_guide must be target-local or cover target_span")

        identity = _fixture_identity(item, audio)
        if identity in self._identities:
            raise ConflictError("duplicate real fixture audio/span identity")
        calibration_ready = phase2e
        reason_codes = (
            (
                "HASH_VERIFIED",
                "RIGHTS_EVIDENCE_BOUND",
                "SOURCE_IDENTITY_BOUND",
                "PROVENANCE_BOUND",
                "FORMAT_DURATION_SPAN_VERIFIED",
                "READY_FOR_CALIBRATION",
            )
            if phase2e
            else (
                "HASH_VERIFIED",
                "RIGHTS_CONFIRMED_PRIVATE_TEST",
                "SPAN_BOUNDS_VERIFIED",
                "LEGACY_PROVENANCE_INCOMPLETE",
            )
        )
        receipt = FixtureQualificationReceipt(
            fixture_id,
            schema_version,
            FixtureIngestionStatus.READY_PRIVATE,
            manifest_sha256,
            identity,
            source_identity_sha256,
            rights_evidence_sha256,
            provenance_sha256,
            tuple(FixtureAudioReceipt.from_verified(entry) for entry in audio),
            calibration_ready,
            reason_codes,
        )
        self._fixture_ids.add(fixture_id)
        self._identities.add(identity)
        return RealFixtureIngestionResult(
            fixture_id,
            FixtureIngestionStatus.READY_PRIVATE,
            True,
            identity,
            audio,
            reason_codes,
            calibration_ready,
            receipt,
            self._private_root is not None and self._repository_root is not None,
        )


__all__ = [
    "FixtureAudioReceipt",
    "FixtureQualificationReceipt",
    "FixtureIngestionStatus",
    "LEGACY_REAL_FIXTURE_SCHEMA_VERSION",
    "REAL_FIXTURE_SCHEMA_VERSION",
    "RealFixtureIngestionResult",
    "RealFixtureRegistry",
    "VerifiedFixtureAudio",
]
