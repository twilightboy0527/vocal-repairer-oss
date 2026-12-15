"""Case-aware, model-free fixture contracts for Phase 2-I.1.

This module separates recording identity from problem identity.  A time hint is
valid only on the recording timeline to which it is explicitly bound.  It also
provides a descriptive TARGET_CONVERTED localization measurement; it never
creates repair audio, loads a model, or grants candidate/production authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum
from hashlib import sha256
import json
import math
import re
from statistics import median
from typing import Mapping, Sequence

from .audio import PCM16Audio
from .domain import SampleSpan, utc_now
from .errors import ValidationError
from .multi_reference import (
    AuthorizedAsset,
    DerivedAsset,
    MultiReferenceRole,
    validate_authorized_assets,
    validate_derived_assets,
)
from .quality import pcm_sha256


CASE_A_ID = "phase2i.case_a.original_converted_pronunciation"
CASE_B_ID = "phase2i.case_b.target_performance_mismatch"
FIXTURE_ID = "phase2i.fixture.case_aware_multi_reference_v2"
RECORDING_GROUP_ID = "phase2i.recording_group.romantic_four_asset_v1"

CASE_A_RECORDING_ID = "recording.romantic.original_converted.495bd14e5360"
CASE_B_RECORDING_ID = "recording.romantic.target_converted.a8ca42b843a8"

CASE_A_HINT_START = "5.135"
CASE_A_HINT_END = "5.454"
CASE_A_HINT_SPAN = SampleSpan(226_454, 240_521)

CASE_A_PROBLEM = "PRONUNCIATION_PHONEME_ERROR"
CASE_B_PROBLEMS = (
    "SYLLABLE_DURATION_MISMATCH",
    "VOWEL_ELONGATION_MISMATCH",
    "NOTE_ALLOCATION_MISMATCH",
    "PHRASE_TIMING_MISMATCH",
    "SINGING_PATTERN_MISMATCH",
)

CASE_A_STATUS = "PREPARED_HUMAN_HINT_BOUND_NO_CANDIDATE"
CASE_B_STATUS = "PENDING_TARGET_LOCALIZATION"
SUPERSEDED_STATUS = "SUPERSEDED_INVALID_INPUT_SEMANTICS"
SUPERSEDED_REASON = "CASE_A_HINT_MISBOUND_TO_CASE_B_TARGET"

EXPECTED_SOURCE_SHA256 = {
    MultiReferenceRole.ORIGINAL_REFERENCE: (
        "63BF353EED37A4EBAABD9A8008F1E0726BC45097C54FAADF3EBF55F4C08D9999"
    ),
    MultiReferenceRole.ORIGINAL_CONVERTED: (
        "495BD14E536033CAD60912E3AE8A65A7ED7357A14C8F0D1029631C816D4E8554"
    ),
    MultiReferenceRole.GUIDE_REFERENCE: (
        "C813F426C2ADEAC495D2A01D5A6399D5B3F0D4CC5D30ECF104491AAABFD0E417"
    ),
    MultiReferenceRole.TARGET_CONVERTED: (
        "A8CA42B843A8C6084D1B9F9A234D0E014419FFEDC345EB2AFA5B1F706D65E0D6"
    ),
}
EXPECTED_CANONICAL_PCM = {
    MultiReferenceRole.ORIGINAL_REFERENCE: (
        "D2C9386BADC334AAA09D84F2C53D236E6135BED786837D483005C781FE6ADCAE",
        394_171,
    ),
    MultiReferenceRole.ORIGINAL_CONVERTED: (
        "2D8CA298374BA99358A61ED9830AE1946C642D3E3C83CED5273E817CB332A7B2",
        391_704,
    ),
    MultiReferenceRole.GUIDE_REFERENCE: (
        "D9CA1F335438DDE15DA0EC98866711534C826AB8EF6A7740361550DA753AD732",
        410_108,
    ),
    MultiReferenceRole.TARGET_CONVERTED: (
        "3532CD5C8B4FB6254D6950E0DDE2EBE0F7B89E17521D79AD31E21B57284BE3E6",
        401_613,
    ),
}

OLD_PHASE2I_RECORD_SHA256 = frozenset(
    {
        "94D45AD356DEE4A23CFACFBE11A711C2AFF08E957D45CC6B391EEA0ED56EA931",
        "5E14E1C9E390BEEB28B1E75D34AEE915D3E1C5DCE78C9168356949BB60E1A562",
        "7E60CE99A2EDDC1FAA749C74E1B4C63D0C95D72DAF9CE00FC4FE47A4E9D8BE36",
        "C5CC0344DD690E8AF4F8400B0BD057FB01EFD902A77E951E161B15794F26B835",
    }
)
OLD_PHASE2I_CANDIDATE_IDS = frozenset(
    {
        "candidate_1041f40f8d98ff4820bc3c35b0ec3e18",
        "candidate_8a1c0572a002bf8123cdef4956bad365",
        "candidate_1929a94abbeb4701b97f1ef0cc9adb7c",
    }
)

CASE_FIXTURE_SCHEMA = "vocal-repairer.case-aware-fixture/2.0"
SUPERSESSION_SCHEMA = "vocal-repairer.evidence-supersession/1.0"
LOCALIZATION_SCHEMA = "vocal-repairer.target-localization/1.0"
FINAL_GATE_SCHEMA = "vocal-repairer.phase2i1-final-gate/1.0"

_ID = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_CANDIDATE_ID = re.compile(r"^candidate_[0-9a-f]{32}$")
_HEX = frozenset("0123456789ABCDEF")
_ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_FORBIDDEN_KEYS = frozenset({"audio", "samples", "pcm_samples", "path", "paths"})


class HintUnit(str, Enum):
    SECONDS = "SECONDS"
    SEMANTIC_DESCRIPTION = "SEMANTIC_DESCRIPTION"


class SemanticSpanStatus(str, Enum):
    HUMAN_SEMANTIC_HINT = "HUMAN_SEMANTIC_HINT"
    UNKNOWN_PENDING_TARGET_LOCALIZATION = "UNKNOWN_PENDING_TARGET_LOCALIZATION"


class EvidenceUse(str, Enum):
    REPAIR_SUCCESS = "REPAIR_SUCCESS"
    HUMAN_PREFERENCE = "HUMAN_PREFERENCE"
    REVIEW = "REVIEW"
    RANKING = "RANKING"
    ADOPTION = "ADOPTION"
    BENCHMARK = "BENCHMARK"
    CALIBRATION = "CALIBRATION"
    THRESHOLD_CALIBRATION = "THRESHOLD_CALIBRATION"


ALL_DISALLOWED_SUPERSEDED_USES = tuple(EvidenceUse)


def _require_id(value: str, field: str) -> None:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValidationError(f"{field} must be a stable lowercase identifier")


def _require_sha(value: str, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(item not in _HEX for item in value):
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")


def _require_timestamp(value: str, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{field} is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValidationError(f"{field} must carry a UTC offset")


def _canonical_sha(value: object) -> str:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValidationError("record is not canonical JSON") from exc
    return sha256(encoded).hexdigest().upper()


def _require_sanitized(value: object, field: str = "record") -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field} contains a non-finite number")
        return
    if isinstance(value, str):
        if _ABSOLUTE_PATH.match(value) or value.startswith("file:"):
            raise ValidationError(f"{field} contains an absolute path")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_sanitized(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValidationError(f"{field} has an invalid key")
            lowered = key.lower()
            if lowered in _FORBIDDEN_KEYS or lowered.endswith(("_path", "_paths")):
                raise ValidationError(f"{field} contains forbidden field {key}")
            _require_sanitized(item, f"{field}.{key}")
        return
    raise ValidationError(f"{field} contains non-JSON data")


def _seconds_to_sample(value: str, sample_rate: int) -> int:
    try:
        seconds = Decimal(value)
    except (InvalidOperation, TypeError) as exc:
        raise ValidationError("human hint seconds must be decimal strings") from exc
    if not seconds.is_finite() or seconds < 0:
        raise ValidationError("human hint seconds must be finite and non-negative")
    return int((seconds * sample_rate).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _role(value: MultiReferenceRole | str) -> MultiReferenceRole:
    try:
        return value if isinstance(value, MultiReferenceRole) else MultiReferenceRole(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("unknown recording role") from exc


@dataclass(frozen=True, slots=True)
class RecordingIdentity:
    recording_id: str
    role: MultiReferenceRole
    source_file_sha256: str
    canonical_pcm_sha256: str
    sample_rate: int
    sample_count: int

    def __post_init__(self) -> None:
        _require_id(self.recording_id, "recording_id")
        object.__setattr__(self, "role", _role(self.role))
        _require_sha(self.source_file_sha256, "recording source file")
        _require_sha(self.canonical_pcm_sha256, "recording canonical PCM")
        if (
            not isinstance(self.sample_rate, int)
            or isinstance(self.sample_rate, bool)
            or self.sample_rate != 44_100
            or not isinstance(self.sample_count, int)
            or isinstance(self.sample_count, bool)
            or self.sample_count <= 0
        ):
            raise ValidationError("recording timeline metadata is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "recording_id": self.recording_id,
            "role": self.role.value,
            "source_file_sha256": self.source_file_sha256,
            "canonical_pcm_sha256": self.canonical_pcm_sha256,
            "sample_rate": self.sample_rate,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True, slots=True)
class CaseHumanHint:
    recording_id: str
    timeline_role: MultiReferenceRole
    start: str | None
    end: str | None
    unit: HintUnit
    source: str
    status: str

    def __post_init__(self) -> None:
        _require_id(self.recording_id, "human hint recording_id")
        object.__setattr__(self, "timeline_role", _role(self.timeline_role))
        try:
            unit = self.unit if isinstance(self.unit, HintUnit) else HintUnit(self.unit)
        except (TypeError, ValueError) as exc:
            raise ValidationError("unknown human hint unit") from exc
        object.__setattr__(self, "unit", unit)
        if not isinstance(self.source, str) or not self.source:
            raise ValidationError("human hint source is required")
        if unit is HintUnit.SECONDS:
            if not isinstance(self.start, str) or not isinstance(self.end, str):
                raise ValidationError("seconds hint requires decimal start and end")
            try:
                start = Decimal(self.start)
                end = Decimal(self.end)
            except InvalidOperation as exc:
                raise ValidationError("seconds hint requires finite decimal values") from exc
            if not start.is_finite() or not end.is_finite() or start < 0 or end <= start:
                raise ValidationError("seconds hint end must follow start")
            if self.status != SemanticSpanStatus.HUMAN_SEMANTIC_HINT.value:
                raise ValidationError("seconds hint must remain HUMAN_SEMANTIC_HINT")
        else:
            if self.start is not None or self.end is not None:
                raise ValidationError("semantic-only hint cannot carry a time range")
            if self.status != "SEMANTIC_ONLY_NO_TIME_BOUNDARY":
                raise ValidationError("semantic-only hint status is invalid")

    def sample_span(self, recording: RecordingIdentity) -> SampleSpan | None:
        if recording.recording_id != self.recording_id or recording.role != self.timeline_role:
            raise ValidationError("human hint cannot be converted on another recording timeline")
        if self.unit is HintUnit.SEMANTIC_DESCRIPTION:
            return None
        assert self.start is not None and self.end is not None
        return SampleSpan(
            _seconds_to_sample(self.start, recording.sample_rate),
            _seconds_to_sample(self.end, recording.sample_rate),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "recording_id": self.recording_id,
            "timeline_role": self.timeline_role.value,
            "start": self.start,
            "end": self.end,
            "unit": self.unit.value,
            "source": self.source,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SemanticEvidence:
    evidence_id: str
    kind: str
    source: str
    expected: str | None
    observed: str | None
    description: str
    acoustic_boundary_authority: str = "NONE"

    def __post_init__(self) -> None:
        _require_id(self.evidence_id, "semantic evidence ID")
        for value, field in (
            (self.kind, "semantic evidence kind"),
            (self.source, "semantic evidence source"),
            (self.description, "semantic evidence description"),
        ):
            if not isinstance(value, str) or not value:
                raise ValidationError(f"{field} is required")
        for value, field in ((self.expected, "expected"), (self.observed, "observed")):
            if value is not None and not isinstance(value, str):
                raise ValidationError(f"semantic evidence {field} must be a string or null")
        if self.acoustic_boundary_authority != "NONE":
            raise ValidationError("semantic evidence cannot claim an acoustic boundary")
        _require_sanitized(self.to_dict(), "semantic_evidence")

    def to_dict(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "source": self.source,
            "expected": self.expected,
            "observed": self.observed,
            "description": self.description,
            "acoustic_boundary_authority": self.acoustic_boundary_authority,
        }


@dataclass(frozen=True, slots=True)
class ProblemCase:
    case_id: str
    recording_id: str
    source_roles: tuple[MultiReferenceRole, ...]
    target_role: MultiReferenceRole
    target_asset_hash: str
    problem_types: tuple[str, ...]
    human_hints: tuple[CaseHumanHint, ...]
    semantic_evidence: tuple[SemanticEvidence, ...]
    semantic_span: SampleSpan | None
    semantic_span_status: SemanticSpanStatus
    status: str
    candidate_generation_permitted: bool = False

    def __post_init__(self) -> None:
        _require_id(self.case_id, "case_id")
        _require_id(self.recording_id, "case recording_id")
        object.__setattr__(self, "source_roles", tuple(_role(item) for item in self.source_roles))
        object.__setattr__(self, "target_role", _role(self.target_role))
        _require_sha(self.target_asset_hash, "case target asset")
        if not self.source_roles or len(set(self.source_roles)) != len(self.source_roles):
            raise ValidationError("case source roles must be non-empty and unique")
        if self.target_role in self.source_roles:
            raise ValidationError("case target role cannot also be a source role")
        if (
            not self.problem_types
            or len(set(self.problem_types)) != len(self.problem_types)
            or any(not isinstance(item, str) or not item for item in self.problem_types)
        ):
            raise ValidationError("case problem types must be non-empty and unique")
        if not self.human_hints or not self.semantic_evidence:
            raise ValidationError("case requires human hints and semantic evidence")
        try:
            span_status = (
                self.semantic_span_status
                if isinstance(self.semantic_span_status, SemanticSpanStatus)
                else SemanticSpanStatus(self.semantic_span_status)
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError("unknown semantic span status") from exc
        object.__setattr__(self, "semantic_span_status", span_status)
        if span_status is SemanticSpanStatus.HUMAN_SEMANTIC_HINT and self.semantic_span is None:
            raise ValidationError("HUMAN_SEMANTIC_HINT requires a semantic span")
        if span_status is SemanticSpanStatus.UNKNOWN_PENDING_TARGET_LOCALIZATION and self.semantic_span is not None:
            raise ValidationError("pending target localization must not contain a semantic span")
        if self.candidate_generation_permitted:
            raise ValidationError("Phase 2-I.1 never permits Candidate generation")
        if not isinstance(self.status, str) or not self.status:
            raise ValidationError("case status is required")

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "recording_id": self.recording_id,
            "source_roles": [item.value for item in self.source_roles],
            "target_role": self.target_role.value,
            "target_asset_hash": self.target_asset_hash,
            "problem_types": list(self.problem_types),
            "human_hints": [item.to_dict() for item in self.human_hints],
            "semantic_evidence": [item.to_dict() for item in self.semantic_evidence],
            "semantic_span": None if self.semantic_span is None else self.semantic_span.to_dict(),
            "semantic_span_status": self.semantic_span_status.value,
            "status": self.status,
            "candidate_generation_permitted": self.candidate_generation_permitted,
        }


@dataclass(frozen=True, slots=True)
class CaseAwareFixture:
    fixture_id: str
    recording_group_id: str
    recordings: tuple[RecordingIdentity, ...]
    cases: tuple[ProblemCase, ...]
    created_at: str

    def __post_init__(self) -> None:
        _require_id(self.fixture_id, "fixture_id")
        _require_id(self.recording_group_id, "recording_group_id")
        if len(self.recordings) != 4:
            raise ValidationError("case-aware fixture requires exactly four recordings")
        by_role = {item.role: item for item in self.recordings}
        by_id = {item.recording_id: item for item in self.recordings}
        if len(by_role) != 4 or set(by_role) != set(MultiReferenceRole) or len(by_id) != 4:
            raise ValidationError("recording roles and recording IDs must be exact and unique")
        if len(self.cases) != 2 or {item.case_id for item in self.cases} != {CASE_A_ID, CASE_B_ID}:
            raise ValidationError("fixture must contain authoritative CASE A and CASE B")
        for case in self.cases:
            recording = by_id.get(case.recording_id)
            if recording is None:
                raise ValidationError("case recording_id is not in the recording group")
            if recording.role != case.target_role or recording.canonical_pcm_sha256 != case.target_asset_hash:
                raise ValidationError("case target role/hash is not bound to its recording")
            for hint in case.human_hints:
                if hint.recording_id != case.recording_id or hint.timeline_role != case.target_role:
                    raise ValidationError("human hint recording/timeline does not equal the case target")
                hinted_span = hint.sample_span(recording)
                if hinted_span is not None and hinted_span != case.semantic_span:
                    raise ValidationError("human hint span does not equal the case semantic span")
            if case.semantic_span is not None and case.semantic_span.end_sample > recording.sample_count:
                raise ValidationError("case semantic span exceeds its target recording")
        case_a = self.case(CASE_A_ID)
        if (
            case_a.recording_id != CASE_A_RECORDING_ID
            or case_a.target_role is not MultiReferenceRole.ORIGINAL_CONVERTED
            or case_a.source_roles != (MultiReferenceRole.ORIGINAL_REFERENCE,)
            or case_a.problem_types != (CASE_A_PROBLEM,)
            or case_a.semantic_span != CASE_A_HINT_SPAN
            or case_a.semantic_span_status is not SemanticSpanStatus.HUMAN_SEMANTIC_HINT
            or case_a.status != CASE_A_STATUS
        ):
            raise ValidationError("CASE A does not match the authoritative definition")
        case_b = self.case(CASE_B_ID)
        if (
            case_b.recording_id != CASE_B_RECORDING_ID
            or case_b.target_role is not MultiReferenceRole.TARGET_CONVERTED
            or case_b.source_roles
            != (MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.GUIDE_REFERENCE)
            or case_b.problem_types != CASE_B_PROBLEMS
            or case_b.semantic_span is not None
            or case_b.semantic_span_status is not SemanticSpanStatus.UNKNOWN_PENDING_TARGET_LOCALIZATION
            or case_b.status != CASE_B_STATUS
        ):
            raise ValidationError("CASE B does not match the authoritative definition")
        _require_timestamp(self.created_at, "fixture created_at")

    def case(self, case_id: str) -> ProblemCase:
        for item in self.cases:
            if item.case_id == case_id:
                return item
        raise ValidationError("unknown case_id")

    def recording(self, recording_id: str) -> RecordingIdentity:
        for item in self.recordings:
            if item.recording_id == recording_id:
                return item
        raise ValidationError("unknown recording_id")

    def to_record(self) -> dict[str, object]:
        case_records: list[dict[str, object]] = []
        for case in self.cases:
            value = case.to_dict()
            if case.semantic_span is not None:
                recording = self.recording(case.recording_id)
                value["semantic_span"] = {
                    "case_id": case.case_id,
                    "recording_id": case.recording_id,
                    "timeline_role": case.target_role.value,
                    "target_asset_hash": case.target_asset_hash,
                    "sample_rate": recording.sample_rate,
                    **case.semantic_span.to_dict(),
                    "end_exclusive": True,
                }
            case_records.append(value)
        record: dict[str, object] = {
            "schema_version": CASE_FIXTURE_SCHEMA,
            "fixture_id": self.fixture_id,
            "recording_group_id": self.recording_group_id,
            "recordings": [item.to_dict() for item in self.recordings],
            "cases": case_records,
            "candidate_generation": "BLOCKED_ALL_CASES_PHASE2I1",
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def _recording_id(role: MultiReferenceRole) -> str:
    return {
        MultiReferenceRole.ORIGINAL_REFERENCE: "recording.romantic.original_reference.63bf353eed37",
        MultiReferenceRole.ORIGINAL_CONVERTED: CASE_A_RECORDING_ID,
        MultiReferenceRole.GUIDE_REFERENCE: "recording.romantic.guide_reference.c813f426c2ad",
        MultiReferenceRole.TARGET_CONVERTED: CASE_B_RECORDING_ID,
    }[role]


def build_authoritative_case_fixture(
    assets: Sequence[AuthorizedAsset],
    derived_assets: Sequence[DerivedAsset],
    *,
    created_at: str | None = None,
) -> CaseAwareFixture:
    authorized = validate_authorized_assets(assets)
    if {item.role: item.file_sha256 for item in authorized} != EXPECTED_SOURCE_SHA256:
        raise ValidationError("authoritative Phase 2-I.1 fixture source identities do not match")
    derived = validate_derived_assets(derived_assets, authorized)
    observed_canonical = {
        item.role: (
            item.pcm_sha256,
            item.sample_count,
            item.sample_rate,
            item.channels,
        )
        for item in derived
    }
    expected_canonical = {
        role: (digest, sample_count, 44_100, 1)
        for role, (digest, sample_count) in EXPECTED_CANONICAL_PCM.items()
    }
    if observed_canonical != expected_canonical:
        raise ValidationError("authoritative Phase 2-I.1 canonical PCM identities do not match")
    derived_by_role = {item.role: item for item in derived}
    recordings = tuple(
        RecordingIdentity(
            _recording_id(asset.role),
            asset.role,
            asset.file_sha256,
            derived_by_role[asset.role].pcm_sha256,
            derived_by_role[asset.role].sample_rate,
            derived_by_role[asset.role].sample_count,
        )
        for asset in authorized
    )
    by_role = {item.role: item for item in recordings}
    case_a = ProblemCase(
        CASE_A_ID,
        CASE_A_RECORDING_ID,
        (MultiReferenceRole.ORIGINAL_REFERENCE,),
        MultiReferenceRole.ORIGINAL_CONVERTED,
        by_role[MultiReferenceRole.ORIGINAL_CONVERTED].canonical_pcm_sha256,
        (CASE_A_PROBLEM,),
        (
            CaseHumanHint(
                CASE_A_RECORDING_ID,
                MultiReferenceRole.ORIGINAL_CONVERTED,
                CASE_A_HINT_START,
                CASE_A_HINT_END,
                HintUnit.SECONDS,
                "USER_AUDACITY_AND_SEMANTIC_CORRECTION",
                SemanticSpanStatus.HUMAN_SEMANTIC_HINT.value,
            ),
        ),
        (
            SemanticEvidence(
                "phase2i.case_a.user_pronunciation_report",
                "EXPECTED_VS_OBSERVED_PRONUNCIATION",
                "USER_CORRECTION",
                "いなく",
                "いなか",
                "RVC pronunciation failure reported on ORIGINAL_CONVERTED only",
            ),
        ),
        CASE_A_HINT_SPAN,
        SemanticSpanStatus.HUMAN_SEMANTIC_HINT,
        CASE_A_STATUS,
    )
    case_b = ProblemCase(
        CASE_B_ID,
        CASE_B_RECORDING_ID,
        (MultiReferenceRole.ORIGINAL_REFERENCE, MultiReferenceRole.GUIDE_REFERENCE),
        MultiReferenceRole.TARGET_CONVERTED,
        by_role[MultiReferenceRole.TARGET_CONVERTED].canonical_pcm_sha256,
        CASE_B_PROBLEMS,
        (
            CaseHumanHint(
                CASE_B_RECORDING_ID,
                MultiReferenceRole.TARGET_CONVERTED,
                None,
                None,
                HintUnit.SEMANTIC_DESCRIPTION,
                "USER_PROVIDED_LYRIC_AND_PERFORMANCE_DESCRIPTION",
                "SEMANTIC_ONLY_NO_TIME_BOUNDARY",
            ),
        ),
        (
            SemanticEvidence(
                "phase2i.case_b.user_performance_report",
                "EXPECTED_VS_OBSERVED_SINGING_PATTERN",
                "USER_DESCRIPTION",
                "犬みたいに一途になって、猫みたいにーいなく、ならないーでねー",
                "犬みたいに一途ーにーなって、猫みたいにいなくなーらーなーいでねー",
                "Composite syllable, vowel, note-allocation, phrase-timing and singing-pattern mismatch",
            ),
        ),
        None,
        SemanticSpanStatus.UNKNOWN_PENDING_TARGET_LOCALIZATION,
        CASE_B_STATUS,
    )
    return CaseAwareFixture(
        FIXTURE_ID,
        RECORDING_GROUP_ID,
        recordings,
        (case_a, case_b),
        created_at or utc_now(),
    )


@dataclass(frozen=True, slots=True)
class CandidateBinding:
    candidate_id: str
    case_id: str
    recording_id: str
    target_role: MultiReferenceRole
    target_asset_hash: str
    semantic_span: SampleSpan | None
    evidence_status: str = "ACTIVE"

    def __post_init__(self) -> None:
        if _CANDIDATE_ID.fullmatch(self.candidate_id) is None:
            raise ValidationError("candidate_id is invalid")
        _require_id(self.case_id, "candidate case_id")
        _require_id(self.recording_id, "candidate recording_id")
        object.__setattr__(self, "target_role", _role(self.target_role))
        _require_sha(self.target_asset_hash, "candidate target asset")


def validate_candidate_binding(fixture: CaseAwareFixture, binding: CandidateBinding) -> None:
    if binding.candidate_id in OLD_PHASE2I_CANDIDATE_IDS:
        raise ValidationError("superseded evidence cannot generate, rank, review, or adopt a Candidate")
    if binding.evidence_status != "ACTIVE":
        raise ValidationError("superseded evidence cannot generate, rank, review, or adopt a Candidate")
    case = fixture.case(binding.case_id)
    if binding.recording_id != case.recording_id:
        raise ValidationError("candidate recording_id does not match its case")
    if binding.target_role != case.target_role:
        raise ValidationError("candidate target role does not match its case")
    if binding.target_asset_hash != case.target_asset_hash:
        raise ValidationError("candidate target asset hash does not match its case")
    if case.semantic_span is None:
        raise ValidationError("unknown case semantic span blocks Candidate generation")
    if binding.semantic_span != case.semantic_span:
        raise ValidationError("candidate semantic span does not match its case")
    if not case.candidate_generation_permitted:
        raise ValidationError("Phase 2-I.1 case policy blocks Candidate generation")


@dataclass(frozen=True, slots=True)
class EvidenceSupersession:
    supersession_id: str
    previous_run_id: str
    previous_case_record_sha256: str
    previous_analysis_record_sha256: str
    previous_blind_preparation_sha256: str
    previous_final_gate_sha256: str
    affected_candidate_ids: tuple[str, ...]
    replacement_fixture_record_sha256: str
    created_at: str

    def __post_init__(self) -> None:
        _require_id(self.supersession_id, "supersession_id")
        if not isinstance(self.previous_run_id, str) or not self.previous_run_id:
            raise ValidationError("previous run ID is required")
        for value, field in (
            (self.previous_case_record_sha256, "previous case record"),
            (self.previous_analysis_record_sha256, "previous analysis record"),
            (self.previous_blind_preparation_sha256, "previous blind preparation"),
            (self.previous_final_gate_sha256, "previous final gate"),
            (self.replacement_fixture_record_sha256, "replacement fixture record"),
        ):
            _require_sha(value, field)
        if len(self.affected_candidate_ids) != 3 or len(set(self.affected_candidate_ids)) != 3:
            raise ValidationError("supersession must cover old A, B, and NO_OP comparison identities")
        if any(_CANDIDATE_ID.fullmatch(item) is None for item in self.affected_candidate_ids):
            raise ValidationError("supersession contains an invalid Candidate ID")
        if self.previous_run_id != "phase2i-second-real-case-003":
            raise ValidationError("supersession previous run ID is not the frozen Phase 2-I run")
        previous_hashes = {
            self.previous_case_record_sha256,
            self.previous_analysis_record_sha256,
            self.previous_blind_preparation_sha256,
            self.previous_final_gate_sha256,
        }
        if previous_hashes != OLD_PHASE2I_RECORD_SHA256:
            raise ValidationError("supersession does not cover the exact old Phase 2-I record set")
        if set(self.affected_candidate_ids) != OLD_PHASE2I_CANDIDATE_IDS:
            raise ValidationError("supersession does not cover the exact old Phase 2-I Candidates")
        _require_timestamp(self.created_at, "supersession created_at")

    def assert_use_permitted(self, use: EvidenceUse | str) -> None:
        try:
            EvidenceUse(use)
        except (TypeError, ValueError) as exc:
            raise ValidationError("unknown evidence use") from exc
        raise ValidationError("SUPERSEDED_INVALID_INPUT_SEMANTICS evidence use is denied")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": SUPERSESSION_SCHEMA,
            "supersession_id": self.supersession_id,
            "previous_run_id": self.previous_run_id,
            "status": SUPERSEDED_STATUS,
            "reason": SUPERSEDED_REASON,
            "previous_case_record_sha256": self.previous_case_record_sha256,
            "previous_analysis_record_sha256": self.previous_analysis_record_sha256,
            "previous_blind_preparation_sha256": self.previous_blind_preparation_sha256,
            "previous_final_gate_sha256": self.previous_final_gate_sha256,
            "affected_candidate_ids": list(self.affected_candidate_ids),
            "disallowed_uses": [item.value for item in ALL_DISALLOWED_SUPERSEDED_USES],
            "replacement_fixture_record_sha256": self.replacement_fixture_record_sha256,
            "artifact_deletion_required": False,
            "valid_evidence_chain_member": False,
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_phase2i_supersession(
    replacement_fixture_record_sha256: str,
    *,
    created_at: str | None = None,
) -> EvidenceSupersession:
    return EvidenceSupersession(
        "phase2i.supersession.run003_input_semantics",
        "phase2i-second-real-case-003",
        "94D45AD356DEE4A23CFACFBE11A711C2AFF08E957D45CC6B391EEA0ED56EA931",
        "5E14E1C9E390BEEB28B1E75D34AEE915D3E1C5DCE78C9168356949BB60E1A562",
        "7E60CE99A2EDDC1FAA749C74E1B4C63D0C95D72DAF9CE00FC4FE47A4E9D8BE36",
        "C5CC0344DD690E8AF4F8400B0BD057FB01EFD902A77E951E161B15794F26B835",
        (
            "candidate_1041f40f8d98ff4820bc3c35b0ec3e18",
            "candidate_8a1c0572a002bf8123cdef4956bad365",
            "candidate_1929a94abbeb4701b97f1ef0cc9adb7c",
        ),
        replacement_fixture_record_sha256,
        created_at or utc_now(),
    )


def assert_phase2i_evidence_use_permitted(identifier: str, use: EvidenceUse | str) -> None:
    try:
        EvidenceUse(use)
    except (TypeError, ValueError) as exc:
        raise ValidationError("unknown evidence use") from exc
    if (
        identifier == "phase2i-second-real-case-003"
        or identifier in OLD_PHASE2I_RECORD_SHA256
        or identifier in OLD_PHASE2I_CANDIDATE_IDS
    ):
        raise ValidationError("SUPERSEDED_INVALID_INPUT_SEMANTICS evidence use is denied")


def _analysis_features(
    audio: PCM16Audio,
    *,
    frame_samples: int,
    hop_samples: int,
) -> tuple[list[tuple[float, float, float]], list[float]]:
    if audio.channels != 1 or audio.sample_rate != 44_100:
        raise ValidationError("localization requires canonical 44.1 kHz mono PCM")
    raw: list[tuple[float, float, float]] = []
    log_rms: list[float] = []
    for start in range(0, audio.frame_count - frame_samples + 1, hop_samples):
        values = audio.samples[start : start + frame_samples]
        energy = sum(float(value) ** 2 for value in values)
        rms = math.sqrt(energy / frame_samples)
        crossings = sum(
            1
            for left, right in zip(values, values[1:])
            if (left <= 0 < right) or (left >= 0 > right)
        ) / max(1, frame_samples - 1)
        difference = sum(float(right - left) ** 2 for left, right in zip(values, values[1:]))
        normalized_difference = difference / energy if energy > 0.0 else 0.0
        level = math.log1p(rms)
        raw.append((level, crossings, normalized_difference))
        log_rms.append(level)
    if len(raw) < 20:
        raise ValidationError("recording is too short for descriptive localization")
    columns = tuple(tuple(row[index] for row in raw) for index in range(3))
    means = tuple(sum(column) / len(column) for column in columns)
    scales = tuple(
        max(1e-12, math.sqrt(sum((value - means[index]) ** 2 for value in column) / len(column)))
        for index, column in enumerate(columns)
    )
    normalized = [
        tuple((value - means[index]) / scales[index] for index, value in enumerate(row))
        for row in raw
    ]
    return normalized, log_rms


def _dtw_target_mapping(
    reference: Sequence[tuple[float, float, float]],
    target: Sequence[tuple[float, float, float]],
) -> tuple[list[float], float]:
    rows = len(reference)
    columns = len(target)
    previous = [math.inf] * (columns + 1)
    previous[0] = 0.0
    parents = [bytearray(columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        current = [math.inf] * (columns + 1)
        for column in range(1, columns + 1):
            distance = math.sqrt(
                sum(
                    (left - right) ** 2
                    for left, right in zip(reference[row - 1], target[column - 1])
                )
            )
            choices = (previous[column - 1], previous[column], current[column - 1])
            direction = min(range(3), key=choices.__getitem__)
            current[column] = distance + choices[direction]
            parents[row][column] = direction
        previous = current
    row = rows
    column = columns
    path: list[tuple[int, int]] = []
    while row > 0 and column > 0:
        path.append((row - 1, column - 1))
        direction = parents[row][column]
        if direction == 0:
            row -= 1
            column -= 1
        elif direction == 1:
            row -= 1
        else:
            column -= 1
    path.reverse()
    if not path:
        raise ValidationError("DTW path is empty")
    mapped: list[list[int]] = [[] for _ in range(columns)]
    for reference_index, target_index in path:
        mapped[target_index].append(reference_index)
    mapping: list[float] = []
    last = 0.0
    for values in mapped:
        if values:
            last = float(median(values))
        mapping.append(last)
    return mapping, previous[columns] / len(path)


def _local_deviation(mapping: Sequence[float], expected_slope: float, half_window: int) -> list[float]:
    result: list[float] = []
    for index in range(len(mapping)):
        left = max(0, index - half_window)
        right = min(len(mapping) - 1, index + half_window)
        if right == left:
            result.append(0.0)
            continue
        slope = max(0.05, (mapping[right] - mapping[left]) / (right - left))
        result.append(abs(math.log(slope / max(0.05, expected_slope))))
    return result


def _moving_mean(values: Sequence[float], radius: int) -> list[float]:
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    result: list[float] = []
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        result.append((prefix[end] - prefix[start]) / (end - start))
    return result


@dataclass(frozen=True, slots=True)
class LocalizationRegion:
    rank: int
    target_span: SampleSpan
    descriptive_score: float
    original_timing_deviation: float
    guide_timing_deviation: float
    target_log_rms: float

    def __post_init__(self) -> None:
        if not isinstance(self.rank, int) or isinstance(self.rank, bool) or self.rank <= 0:
            raise ValidationError("localization rank must be positive")
        for value in (
            self.descriptive_score,
            self.original_timing_deviation,
            self.guide_timing_deviation,
            self.target_log_rms,
        ):
            if not math.isfinite(value):
                raise ValidationError("localization metric must be finite")
            if value < 0:
                raise ValidationError("localization metric must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "target_span": self.target_span.to_dict(),
            "descriptive_score": self.descriptive_score,
            "original_timing_deviation": self.original_timing_deviation,
            "guide_timing_deviation": self.guide_timing_deviation,
            "target_log_rms": self.target_log_rms,
            "status": "MODEL_FREE_LOCALIZATION_CANDIDATE_UNCALIBRATED",
            "semantic_assignment": "UNKNOWN_PENDING_HUMAN_CONFIRMATION",
            "boundary_authority": "NONE",
            "candidate_generation_permitted": False,
        }


@dataclass(frozen=True, slots=True)
class TargetLocalizationEvidence:
    localization_id: str
    case_id: str
    recording_id: str
    target_role: MultiReferenceRole
    target_asset_hash: str
    asset_pcm_hashes: tuple[tuple[MultiReferenceRole, str], ...]
    frame_samples: int
    hop_samples: int
    original_target_dtw_cost: float
    guide_target_dtw_cost: float
    regions: tuple[LocalizationRegion, ...]
    fixture_record_sha256: str
    created_at: str

    def __post_init__(self) -> None:
        _require_id(self.localization_id, "localization_id")
        if self.case_id != CASE_B_ID or self.recording_id != CASE_B_RECORDING_ID:
            raise ValidationError("localization evidence must bind CASE B target recording")
        object.__setattr__(self, "target_role", _role(self.target_role))
        if self.target_role is not MultiReferenceRole.TARGET_CONVERTED:
            raise ValidationError("localization target role must be TARGET_CONVERTED")
        _require_sha(self.target_asset_hash, "localization target asset")
        normalized_hashes = tuple((_role(role), digest) for role, digest in self.asset_pcm_hashes)
        object.__setattr__(self, "asset_pcm_hashes", normalized_hashes)
        if len(normalized_hashes) != 4 or {item[0] for item in normalized_hashes} != set(MultiReferenceRole):
            raise ValidationError("localization evidence must bind all four authorized derivatives")
        for _, digest in self.asset_pcm_hashes:
            _require_sha(digest, "localization PCM")
        pcm_by_role = dict(self.asset_pcm_hashes)
        if pcm_by_role[MultiReferenceRole.TARGET_CONVERTED] != self.target_asset_hash:
            raise ValidationError("localization target asset hash must equal TARGET canonical PCM")
        if (
            not isinstance(self.frame_samples, int)
            or isinstance(self.frame_samples, bool)
            or not isinstance(self.hop_samples, int)
            or isinstance(self.hop_samples, bool)
            or self.frame_samples <= 0
            or self.hop_samples <= 0
            or self.hop_samples > self.frame_samples
        ):
            raise ValidationError("localization frame configuration is invalid")
        if (
            not math.isfinite(self.original_target_dtw_cost)
            or not math.isfinite(self.guide_target_dtw_cost)
            or self.original_target_dtw_cost < 0
            or self.guide_target_dtw_cost < 0
        ):
            raise ValidationError("localization DTW cost is invalid")
        if not self.regions or tuple(item.rank for item in self.regions) != tuple(range(1, len(self.regions) + 1)):
            raise ValidationError("localization regions must have contiguous ranks")
        if any(item.target_span.end_sample > 401_613 for item in self.regions):
            raise ValidationError("localization region exceeds the frozen TARGET timeline")
        _require_sha(self.fixture_record_sha256, "localization fixture record")
        _require_timestamp(self.created_at, "localization created_at")

    def to_record(self) -> dict[str, object]:
        region_records: list[dict[str, object]] = []
        for item in self.regions:
            region = item.to_dict()
            region["target_span"] = {
                "case_id": self.case_id,
                "recording_id": self.recording_id,
                "timeline_role": self.target_role.value,
                "target_asset_hash": self.target_asset_hash,
                "sample_rate": 44_100,
                **item.target_span.to_dict(),
                "end_exclusive": True,
            }
            region_records.append(region)
        record: dict[str, object] = {
            "schema_version": LOCALIZATION_SCHEMA,
            "localization_id": self.localization_id,
            "case_id": self.case_id,
            "recording_id": self.recording_id,
            "target_role": self.target_role.value,
            "target_asset_hash": self.target_asset_hash,
            "asset_pcm_hashes": [
                {"role": role.value, "pcm_sha256": digest}
                for role, digest in self.asset_pcm_hashes
            ],
            "method_id": "vocal-repairer.model-free.full-phrase-dtw-deviation",
            "method_version": "1.0.0",
            "features": ["log1p_rms", "zero_crossing_rate", "normalized_difference_energy"],
            "frame_samples": self.frame_samples,
            "hop_samples": self.hop_samples,
            "alignment_summary": {
                "original_target_normalized_dtw_cost": self.original_target_dtw_cost,
                "guide_target_normalized_dtw_cost": self.guide_target_dtw_cost,
            },
            "selection_rule": "TOP_K_DESCRIPTIVE_WINDOWS_NO_ACCEPTANCE_THRESHOLD",
            "regions": region_records,
            "semantic_span": None,
            "semantic_span_status": SemanticSpanStatus.UNKNOWN_PENDING_TARGET_LOCALIZATION.value,
            "phoneme_ground_truth": "NOT_PROVIDED",
            "lyric_alignment_ground_truth": "NOT_PROVIDED",
            "calibration_status": "UNCALIBRATED",
            "threshold_fitting": "NOT_EXECUTED",
            "candidate_generation_permitted": False,
            "fixture_record_sha256": self.fixture_record_sha256,
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def localize_case_b_target(
    fixture: CaseAwareFixture,
    audio_by_role: Mapping[MultiReferenceRole, PCM16Audio],
    *,
    top_k: int = 4,
    frame_samples: int = 882,
    hop_samples: int = 441,
    region_seconds: float = 0.70,
    created_at: str | None = None,
) -> TargetLocalizationEvidence:
    if set(audio_by_role) != set(MultiReferenceRole):
        raise ValidationError("localization requires exactly four role-bound PCM derivatives")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 8:
        raise ValidationError("localization top_k is outside the descriptive range")
    if (
        not isinstance(frame_samples, int)
        or isinstance(frame_samples, bool)
        or not isinstance(hop_samples, int)
        or isinstance(hop_samples, bool)
        or frame_samples <= 0
        or hop_samples <= 0
        or hop_samples > frame_samples
    ):
        raise ValidationError("localization frame configuration is invalid")
    if (
        not isinstance(region_seconds, (int, float))
        or isinstance(region_seconds, bool)
        or not math.isfinite(region_seconds)
        or not 0.2 <= region_seconds <= 2.0
    ):
        raise ValidationError("localization region duration is outside the descriptive range")
    case = fixture.case(CASE_B_ID)
    if case.semantic_span is not None or case.candidate_generation_permitted:
        raise ValidationError("CASE B localization must start from an unknown, non-generating span")
    features: dict[MultiReferenceRole, list[tuple[float, float, float]]] = {}
    levels: dict[MultiReferenceRole, list[float]] = {}
    pcm_hashes: list[tuple[MultiReferenceRole, str]] = []
    for role in MultiReferenceRole:
        audio = audio_by_role[role]
        feature, level = _analysis_features(
            audio,
            frame_samples=frame_samples,
            hop_samples=hop_samples,
        )
        features[role] = feature
        levels[role] = level
        digest = pcm_sha256(audio)
        expected_recording = next(item for item in fixture.recordings if item.role is role)
        if digest != expected_recording.canonical_pcm_sha256:
            raise ValidationError("localization PCM does not match the case-aware recording registry")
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
    deviation_half_window = max(2, round(0.20 * 44_100 / hop_samples))
    original_deviation = _local_deviation(original_mapping, original_expected, deviation_half_window)
    guide_deviation = _local_deviation(guide_mapping, guide_expected, deviation_half_window)
    target_levels = levels[MultiReferenceRole.TARGET_CONVERTED]
    low = min(target_levels)
    high = max(target_levels)
    span = max(1e-12, high - low)
    raw_scores = [
        max(0.0, original - guide) * (0.25 + 0.75 * ((level - low) / span))
        for original, guide, level in zip(original_deviation, guide_deviation, target_levels)
    ]
    if max(raw_scores, default=0.0) <= 1e-12:
        raise ValidationError("model-free localization is non-informative")
    smoothed_scores = _moving_mean(
        raw_scores,
        max(1, round(0.15 * 44_100 / hop_samples)),
    )
    region_frames = max(3, round(region_seconds * 44_100 / hop_samples))
    half_region = region_frames // 2
    centers = sorted(
        range(half_region, len(smoothed_scores) - half_region),
        key=lambda index: (-smoothed_scores[index], index),
    )
    selected: list[int] = []
    minimum_separation = max(region_frames, round(0.50 * 44_100 / hop_samples))
    for center in centers:
        if all(abs(center - existing) >= minimum_separation for existing in selected):
            selected.append(center)
            if len(selected) == top_k:
                break
    if not selected:
        raise ValidationError("no descriptive localization region could be selected")
    selected.sort(key=lambda index: (-smoothed_scores[index], index))
    target_audio = audio_by_role[MultiReferenceRole.TARGET_CONVERTED]
    regions: list[LocalizationRegion] = []
    for rank, center in enumerate(selected, start=1):
        start_frame = max(0, center - half_region)
        end_frame = min(len(target_features), center + half_region + 1)
        start_sample = start_frame * hop_samples
        end_sample = min(
            target_audio.frame_count,
            (end_frame - 1) * hop_samples + frame_samples,
        )
        regions.append(
            LocalizationRegion(
                rank,
                SampleSpan(start_sample, end_sample),
                sum(smoothed_scores[start_frame:end_frame]) / (end_frame - start_frame),
                sum(original_deviation[start_frame:end_frame]) / (end_frame - start_frame),
                sum(guide_deviation[start_frame:end_frame]) / (end_frame - start_frame),
                sum(target_levels[start_frame:end_frame]) / (end_frame - start_frame),
            )
        )
    return TargetLocalizationEvidence(
        "phase2i.case_b.target_localization.run001",
        CASE_B_ID,
        CASE_B_RECORDING_ID,
        MultiReferenceRole.TARGET_CONVERTED,
        case.target_asset_hash,
        tuple(pcm_hashes),
        frame_samples,
        hop_samples,
        original_cost,
        guide_cost,
        tuple(regions),
        fixture.to_record()["record_sha256"],
        created_at or utc_now(),
    )


@dataclass(frozen=True, slots=True)
class Phase2I1FinalGate:
    fixture_record_sha256: str
    supersession_record_sha256: str
    localization_record_sha256: str
    created_at: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.fixture_record_sha256, "final-gate fixture record"),
            (self.supersession_record_sha256, "final-gate supersession record"),
            (self.localization_record_sha256, "final-gate localization record"),
        ):
            _require_sha(value, field)
        _require_timestamp(self.created_at, "final-gate created_at")

    def to_record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "schema_version": FINAL_GATE_SCHEMA,
            "fixture_record_sha256": self.fixture_record_sha256,
            "supersession_record_sha256": self.supersession_record_sha256,
            "localization_record_sha256": self.localization_record_sha256,
            "case_a_status": CASE_A_STATUS,
            "case_b_status": CASE_B_STATUS,
            "target_localization_status": (
                "MODEL_FREE_PROPOSALS_ONLY_PENDING_HUMAN_CONFIRMATION"
            ),
            "old_phase2i_status": SUPERSEDED_STATUS,
            "candidate_generation_permitted": False,
            "repair_success": "NOT_EVALUATED_NO_VALID_CANDIDATE",
            "security": _closed_security(),
            "created_at": self.created_at,
        }
        _require_sanitized(record)
        record["record_sha256"] = _canonical_sha(record)
        return record


def build_phase2i1_final_gate(
    fixture_record_sha256: str,
    supersession_record_sha256: str,
    localization_record_sha256: str,
    *,
    created_at: str | None = None,
) -> Phase2I1FinalGate:
    return Phase2I1FinalGate(
        fixture_record_sha256,
        supersession_record_sha256,
        localization_record_sha256,
        created_at or utc_now(),
    )


def _closed_security() -> dict[str, object]:
    return {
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
        "network_isolation": "PARTIAL_BLOCKED",
        "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        "checkpoint_loading_permitted": False,
        "production_approved": False,
        "load_authority": "DENIED",
    }


__all__ = [
    "ALL_DISALLOWED_SUPERSEDED_USES",
    "CASE_A_HINT_SPAN",
    "CASE_A_ID",
    "CASE_A_RECORDING_ID",
    "CASE_B_ID",
    "CASE_B_PROBLEMS",
    "CASE_B_RECORDING_ID",
    "CASE_FIXTURE_SCHEMA",
    "EXPECTED_SOURCE_SHA256",
    "EXPECTED_CANONICAL_PCM",
    "FINAL_GATE_SCHEMA",
    "CandidateBinding",
    "CaseAwareFixture",
    "CaseHumanHint",
    "EvidenceSupersession",
    "EvidenceUse",
    "HintUnit",
    "LOCALIZATION_SCHEMA",
    "LocalizationRegion",
    "OLD_PHASE2I_CANDIDATE_IDS",
    "OLD_PHASE2I_RECORD_SHA256",
    "Phase2I1FinalGate",
    "ProblemCase",
    "RecordingIdentity",
    "SUPERSEDED_REASON",
    "SUPERSEDED_STATUS",
    "SUPERSESSION_SCHEMA",
    "SemanticEvidence",
    "SemanticSpanStatus",
    "TargetLocalizationEvidence",
    "build_authoritative_case_fixture",
    "build_phase2i_supersession",
    "build_phase2i1_final_gate",
    "assert_phase2i_evidence_use_permitted",
    "localize_case_b_target",
    "validate_candidate_binding",
]
