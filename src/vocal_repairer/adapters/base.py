from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from io import BytesIO
import json
import re
from typing import Protocol, runtime_checkable
import wave

from ..domain import CANONICAL_SAMPLE_RATES, RepairSpans, SampleSpan
from ..errors import AdapterUnavailableError, ValidationError


class CapabilityStatus(StrEnum):
    SUPPORTED = "supported"
    CONDITIONAL = "conditional"
    UNSUPPORTED = "unsupported"
    UNVERIFIED = "unverified"


_SHA256_PATTERN = re.compile(r"^[0-9A-F]{64}$")
MAX_ADAPTER_OUTPUT_BYTES = 512 * 1024 * 1024


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


def _require_json_object(value: str, field: str) -> None:
    try:
        decoded = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{field} must be valid JSON") from exc
    if not isinstance(decoded, dict):
        raise ValidationError(f"{field} must encode a JSON object")


def _require_json_array(value: str, field: str) -> None:
    try:
        decoded = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{field} must be valid JSON") from exc
    if not isinstance(decoded, list):
        raise ValidationError(f"{field} must encode a JSON array")


class CandidateRoute(StrEnum):
    GUIDE_TO_VOICE_CONVERSION = "guide_to_voice_conversion_to_candidate"
    SYNTHESIS_DIRECT = "synthesis_to_candidate"
    SYNTHESIS_THEN_VOICE_CONVERSION = "synthesis_to_voice_conversion_to_candidate"


class GuideSourceKind(StrEnum):
    ORIGINAL_VOCAL = "original_vocal"
    ALTERNATE_TAKE = "alternate_take"
    IMPORTED_GUIDE = "imported_guide"
    SINGING_SYNTHESIS = "singing_synthesis"
    PHONEME_CONSTRAINED_GENERATION = "phoneme_constrained_generation"


class AdapterOutputPurpose(StrEnum):
    DIRECT_CANDIDATE = "direct_candidate"
    GUIDE_FOR_VOICE_CONVERSION = "guide_for_voice_conversion"


@dataclass(frozen=True, slots=True)
class Capability:
    name: str
    status: CapabilityStatus
    condition: str | None = None
    evidence: str | None = None


@dataclass(frozen=True, slots=True)
class TimeMapKnot:
    project_sample: int
    artifact_sample: int

    def __post_init__(self) -> None:
        for field, value in (("project_sample", self.project_sample), ("artifact_sample", self.artifact_sample)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValidationError(f"time map {field} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class TimeMap:
    knots: tuple[TimeMapKnot, ...]
    interpolation: str = "linear_monotonic"
    extrapolation: str = "forbidden"

    def __post_init__(self) -> None:
        if not isinstance(self.knots, tuple):
            raise ValidationError("time map knots must be a tuple")
        if len(self.knots) < 2:
            raise ValidationError("time map must contain at least two knots")
        if any(not isinstance(knot, TimeMapKnot) for knot in self.knots):
            raise ValidationError("time map knots must be immutable TimeMapKnot values")
        for previous, current in zip(self.knots, self.knots[1:]):
            if current.project_sample <= previous.project_sample:
                raise ValidationError("time map project samples must increase strictly")
            if current.artifact_sample <= previous.artifact_sample:
                raise ValidationError("time map artifact samples must increase strictly")
        if self.interpolation != "linear_monotonic" or self.extrapolation != "forbidden":
            raise ValidationError("unsupported time map policy")

    def covers_project_span(self, span: SampleSpan) -> bool:
        return (
            isinstance(span, SampleSpan)
            and self.knots[0].project_sample <= span.start_sample
            and self.knots[-1].project_sample >= span.end_sample
        )


@dataclass(frozen=True, slots=True)
class AdapterDescriptor:
    adapter_id: str
    contract_version: str
    engine_name: str
    request_family: str
    runtime_manifest_sha256: str
    capabilities: tuple[Capability, ...]
    execution_mode: str = "out_of_process"
    user_approval_required: bool = True

    def __post_init__(self) -> None:
        if not self.adapter_id or not self.engine_name or self.contract_version != "1.0":
            raise ValidationError("adapter descriptor identity or contract version is invalid")
        if self.request_family not in {"voice_conversion", "singing_synthesis", "guide_source"}:
            raise ValidationError("adapter request family is invalid")
        _require_sha256(self.runtime_manifest_sha256, "runtime manifest hash")
        if not isinstance(self.capabilities, tuple) or any(
            not isinstance(capability, Capability) for capability in self.capabilities
        ):
            raise ValidationError("adapter capabilities must be an immutable tuple")
        if self.execution_mode != "out_of_process" or not self.user_approval_required:
            raise ValidationError("production adapter descriptor must require approved out-of-process execution")


@dataclass(frozen=True, slots=True)
class AdapterProbe:
    available: bool
    engine_version: str | None
    engine_commit: str | None
    runtime_manifest_sha256: str
    devices: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()
    checkpoint_loaded: bool = False

    def __post_init__(self) -> None:
        _require_sha256(self.runtime_manifest_sha256, "probe runtime manifest hash")
        if not isinstance(self.devices, tuple) or not isinstance(self.diagnostics, tuple):
            raise ValidationError("probe devices and diagnostics must be immutable tuples")
        if self.checkpoint_loaded:
            raise ValidationError("adapter probe must not load a checkpoint")


@dataclass(frozen=True, slots=True)
class RuntimeApprovalRecord:
    runtime_manifest_sha256: str
    approved_by: str
    approved_at: str

    def __post_init__(self) -> None:
        _require_sha256(self.runtime_manifest_sha256, "approved runtime manifest hash")
        if not self.approved_at:
            raise ValidationError("runtime approval timestamp is required")


@dataclass(frozen=True, slots=True)
class FrozenAdapterRequest:
    """Immutable, serialization-ready request for a future process runner."""

    request_id: str
    project_id: str
    repair_revision_id: str
    canonical_sample_rate: int
    project_sample_count: int
    spans: RepairSpans
    input_artifact_hashes: tuple[tuple[str, str], ...]
    input_artifact_sample_counts: tuple[tuple[str, int], ...]
    model_bundle_hashes: tuple[tuple[str, str], ...]
    runtime_manifest_sha256: str
    adapter_id: str
    adapter_descriptor_sha256: str
    request_schema_version: str = "1.0"
    adapter_contract_version: str = "1.0"
    parameters_json: str = "{}"
    resource_policy_json: str = "{}"
    timeout_seconds: int = 120
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.request_id or not self.project_id or not self.adapter_id:
            raise ValidationError("adapter request identity is required")
        _require_sha256(self.repair_revision_id, "repair revision hash")
        _require_sha256(self.adapter_descriptor_sha256, "adapter descriptor hash")
        if self.request_schema_version != "1.0" or self.adapter_contract_version != "1.0":
            raise ValidationError("adapter request schema or contract version is unsupported")
        if self.canonical_sample_rate not in CANONICAL_SAMPLE_RATES:
            raise ValidationError("adapter request must use the project canonical sample rate")
        if (
            not isinstance(self.project_sample_count, int)
            or isinstance(self.project_sample_count, bool)
            or self.project_sample_count <= 0
        ):
            raise ValidationError("adapter request project sample count must be positive")
        if not isinstance(self.spans, RepairSpans):
            raise ValidationError("adapter request spans must be a frozen RepairSpans value")
        if self.spans.render_span.end_sample > self.project_sample_count:
            raise ValidationError("adapter request render_span exceeds the project timeline")
        _require_sha256(self.runtime_manifest_sha256, "runtime manifest hash")
        for field, entries in (
            ("input_artifact_hashes", self.input_artifact_hashes),
            ("model_bundle_hashes", self.model_bundle_hashes),
        ):
            if not isinstance(entries, tuple) or any(
                not isinstance(entry, tuple) or len(entry) != 2 for entry in entries
            ):
                raise ValidationError(f"{field} must be a tuple of (name, SHA-256) tuples")
            names: set[str] = set()
            for name, digest in entries:
                if not name or name in names or not _SHA256_PATTERN.fullmatch(digest):
                    raise ValidationError(f"{field} must contain unique names and uppercase SHA-256 values")
                names.add(name)
        if not isinstance(self.input_artifact_sample_counts, tuple) or any(
            not isinstance(entry, tuple) or len(entry) != 2
            for entry in self.input_artifact_sample_counts
        ):
            raise ValidationError("input artifact sample counts must be immutable name/count tuples")
        count_names: set[str] = set()
        for name, count in self.input_artifact_sample_counts:
            if (
                not name
                or name in count_names
                or not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
            ):
                raise ValidationError("input artifact sample counts must use unique names and non-negative integers")
            count_names.add(name)
        input_names = {name for name, _ in self.input_artifact_hashes}
        if count_names != input_names:
            raise ValidationError("every frozen input artifact requires exactly one sample count")
        count_by_name = dict(self.input_artifact_sample_counts)
        counts_by_digest: dict[str, set[int]] = {}
        for name, digest in self.input_artifact_hashes:
            counts_by_digest.setdefault(digest, set()).add(count_by_name[name])
        if any(len(counts) != 1 for counts in counts_by_digest.values()):
            raise ValidationError("the same input artifact hash cannot have conflicting sample counts")
        _require_json_object(self.parameters_json, "parameters_json")
        _require_json_object(self.resource_policy_json, "resource_policy_json")
        if (
            not isinstance(self.timeout_seconds, int)
            or isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds <= 0
        ):
            raise ValidationError("adapter timeout must be a positive integer")
        if self.seed is not None and (not isinstance(self.seed, int) or isinstance(self.seed, bool)):
            raise ValidationError("adapter seed must be an integer or null")


@dataclass(frozen=True, slots=True)
class VoiceConversionRequest(FrozenAdapterRequest):
    content_source_artifact_hash: str = ""
    target_model_hash: str | None = None
    reference_voice_artifact_hash: str | None = None
    content_time_map: TimeMap | None = None
    route: CandidateRoute = CandidateRoute.GUIDE_TO_VOICE_CONVERSION

    def __post_init__(self) -> None:
        FrozenAdapterRequest.__post_init__(self)
        if not isinstance(self.route, CandidateRoute):
            raise ValidationError("voice conversion route must be a CandidateRoute")
        _require_sha256(self.content_source_artifact_hash, "content source artifact hash")
        input_hashes = {digest for _, digest in self.input_artifact_hashes}
        model_hashes = {digest for _, digest in self.model_bundle_hashes}
        if self.content_source_artifact_hash not in input_hashes:
            raise ValidationError("voice conversion content source is not frozen in input bindings")
        if self.target_model_hash is None and self.reference_voice_artifact_hash is None:
            raise ValidationError("voice conversion requires a target model or reference voice")
        if self.target_model_hash is not None:
            _require_sha256(self.target_model_hash, "target model hash")
            if self.target_model_hash not in model_hashes:
                raise ValidationError("voice conversion target model is not frozen in model bindings")
        if self.reference_voice_artifact_hash is not None:
            _require_sha256(self.reference_voice_artifact_hash, "reference voice artifact hash")
            if self.reference_voice_artifact_hash not in input_hashes:
                raise ValidationError("reference voice is not frozen in input bindings")
        if not isinstance(self.content_time_map, TimeMap):
            raise ValidationError("voice conversion requires an explicit content time map")
        if not self.content_time_map.covers_project_span(self.spans.render_span):
            raise ValidationError("voice conversion input time map must cover render_span")
        if any(
            knot.project_sample > self.project_sample_count for knot in self.content_time_map.knots
        ):
            raise ValidationError("voice conversion input time map exceeds the project timeline")
        count_by_name = dict(self.input_artifact_sample_counts)
        content_sample_count = next(
            count_by_name[name]
            for name, digest in self.input_artifact_hashes
            if digest == self.content_source_artifact_hash
        )
        if any(knot.artifact_sample > content_sample_count for knot in self.content_time_map.knots):
            raise ValidationError("voice conversion input time map exceeds its source artifact")
        if self.route not in {
            CandidateRoute.GUIDE_TO_VOICE_CONVERSION,
            CandidateRoute.SYNTHESIS_THEN_VOICE_CONVERSION,
        }:
            raise ValidationError("voice conversion request has an incompatible route")


@dataclass(frozen=True, slots=True)
class SingingSynthesisRequest(FrozenAdapterRequest):
    language: str = "ja"
    lyrics_json: str = "[]"
    phoneme_timeline_json: str = "[]"
    phone_set: str | None = None
    pitch_plan_json: str = "{}"
    duration_plan_json: str = "{}"
    route: CandidateRoute = CandidateRoute.SYNTHESIS_DIRECT
    output_purpose: AdapterOutputPurpose = AdapterOutputPurpose.DIRECT_CANDIDATE

    def __post_init__(self) -> None:
        FrozenAdapterRequest.__post_init__(self)
        if not isinstance(self.route, CandidateRoute) or not isinstance(
            self.output_purpose, AdapterOutputPurpose
        ):
            raise ValidationError("singing synthesis route and output purpose must use contract enums")
        _require_json_array(self.lyrics_json, "lyrics_json")
        _require_json_array(self.phoneme_timeline_json, "phoneme_timeline_json")
        _require_json_object(self.pitch_plan_json, "pitch_plan_json")
        _require_json_object(self.duration_plan_json, "duration_plan_json")
        expected = (
            AdapterOutputPurpose.DIRECT_CANDIDATE
            if self.route == CandidateRoute.SYNTHESIS_DIRECT
            else AdapterOutputPurpose.GUIDE_FOR_VOICE_CONVERSION
        )
        if self.route not in {
            CandidateRoute.SYNTHESIS_DIRECT,
            CandidateRoute.SYNTHESIS_THEN_VOICE_CONVERSION,
        }:
            raise ValidationError("singing synthesis request has an incompatible route")
        if self.output_purpose != expected:
            raise ValidationError("singing synthesis output purpose does not match its route")


@dataclass(frozen=True, slots=True)
class GuideSourceRequest(FrozenAdapterRequest):
    source_kind: GuideSourceKind = GuideSourceKind.ORIGINAL_VOCAL
    source_artifact_hash: str | None = None
    source_time_map: TimeMap | None = None
    expected_content_json: str = "{}"

    def __post_init__(self) -> None:
        FrozenAdapterRequest.__post_init__(self)
        if not isinstance(self.source_kind, GuideSourceKind):
            raise ValidationError("guide source kind must use GuideSourceKind")
        if self.source_artifact_hash is not None:
            _require_sha256(self.source_artifact_hash, "guide source artifact hash")
            if self.source_artifact_hash not in {digest for _, digest in self.input_artifact_hashes}:
                raise ValidationError("Guide Source audio is not frozen in input bindings")
            if not isinstance(self.source_time_map, TimeMap):
                raise ValidationError("an audio Guide Source requires an explicit input time map")
            if not self.source_time_map.covers_project_span(self.spans.render_span):
                raise ValidationError("Guide Source input time map must cover render_span")
            if any(
                knot.project_sample > self.project_sample_count for knot in self.source_time_map.knots
            ):
                raise ValidationError("Guide Source input time map exceeds the project timeline")
            count_by_name = dict(self.input_artifact_sample_counts)
            source_sample_count = next(
                count_by_name[name]
                for name, digest in self.input_artifact_hashes
                if digest == self.source_artifact_hash
            )
            if any(knot.artifact_sample > source_sample_count for knot in self.source_time_map.knots):
                raise ValidationError("Guide Source input time map exceeds its source artifact")
        elif self.source_time_map is not None:
            raise ValidationError("a Guide Source time map requires an audio source artifact")
        if self.source_kind in {
            GuideSourceKind.ORIGINAL_VOCAL,
            GuideSourceKind.ALTERNATE_TAKE,
            GuideSourceKind.IMPORTED_GUIDE,
        } and self.source_artifact_hash is None:
            raise ValidationError("an audio Guide Source kind requires a frozen source artifact")
        _require_json_object(self.expected_content_json, "expected_content_json")


def adapter_request_manifest_payload(request: FrozenAdapterRequest) -> dict[str, object]:
    """Return the canonical, serialization-safe payload for a frozen request."""

    if not isinstance(request, FrozenAdapterRequest):
        raise ValidationError("request manifest requires a frozen adapter request")
    request_payload = asdict(request)
    for key, value in tuple(request_payload.items()):
        if key.endswith("_json"):
            request_payload[key] = json.loads(value)
    for key in ("input_artifact_hashes", "input_artifact_sample_counts", "model_bundle_hashes"):
        request_payload[key] = sorted(request_payload[key], key=lambda entry: entry[0])
    return {
        "contract_version": "1.0",
        "request_type": type(request).__name__,
        "request": request_payload,
    }


def adapter_request_manifest_sha256(request: FrozenAdapterRequest) -> str:
    """Hash every frozen request field, including its concrete request family."""

    payload = adapter_request_manifest_payload(request)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest().upper()


def adapter_descriptor_sha256(descriptor: AdapterDescriptor) -> str:
    if not isinstance(descriptor, AdapterDescriptor):
        raise ValidationError("descriptor manifest requires AdapterDescriptor")
    payload = asdict(descriptor)
    payload["capabilities"] = sorted(payload["capabilities"], key=lambda item: item["name"])
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest().upper()


@dataclass(frozen=True, slots=True)
class GuideSourceResult:
    request_id: str
    project_id: str
    repair_revision_id: str
    request_manifest_sha256: str
    adapter_id: str
    adapter_descriptor_sha256: str
    runtime_manifest_sha256: str
    guide_artifact_hash: str
    source_kind: GuideSourceKind
    time_map: TimeMap
    effective_content_json: str
    provenance_json: str
    rights_status: str
    user_confirmed: bool

    def __post_init__(self) -> None:
        if not self.request_id or not self.project_id or not self.adapter_id:
            raise ValidationError("guide result request identity is required")
        _require_sha256(self.repair_revision_id, "guide result repair revision hash")
        _require_sha256(self.request_manifest_sha256, "guide result request manifest hash")
        _require_sha256(self.adapter_descriptor_sha256, "guide result adapter descriptor hash")
        _require_sha256(self.runtime_manifest_sha256, "guide result runtime manifest hash")
        _require_sha256(self.guide_artifact_hash, "guide artifact hash")
        if not isinstance(self.source_kind, GuideSourceKind):
            raise ValidationError("guide result source kind must use GuideSourceKind")
        if not isinstance(self.time_map, TimeMap):
            raise ValidationError("guide result requires a time map")
        _require_json_object(self.effective_content_json, "effective_content_json")
        _require_json_object(self.provenance_json, "provenance_json")
        if not self.rights_status:
            raise ValidationError("guide result rights status is required")
        if not isinstance(self.user_confirmed, bool):
            raise ValidationError("guide source confirmation must be boolean")


@dataclass(frozen=True, slots=True)
class AdapterResult:
    request_id: str
    project_id: str
    repair_revision_id: str
    request_manifest_sha256: str
    adapter_id: str
    adapter_descriptor_sha256: str
    runtime_manifest_sha256: str
    output_artifact_hash: str
    output_purpose: AdapterOutputPurpose
    route: CandidateRoute
    time_map: TimeMap
    provenance_json: str
    effective_parameters_json: str
    effective_seed: int | None
    effective_content_json: str = "{}"
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id or not self.project_id or not self.adapter_id:
            raise ValidationError("adapter result request identity is required")
        _require_sha256(self.repair_revision_id, "adapter result repair revision hash")
        _require_sha256(self.request_manifest_sha256, "adapter result request manifest hash")
        _require_sha256(self.adapter_descriptor_sha256, "adapter result descriptor hash")
        _require_sha256(self.runtime_manifest_sha256, "adapter result runtime manifest hash")
        _require_sha256(self.output_artifact_hash, "adapter output artifact hash")
        if not isinstance(self.output_purpose, AdapterOutputPurpose) or not isinstance(
            self.route, CandidateRoute
        ):
            raise ValidationError("adapter result route and output purpose must use contract enums")
        if not isinstance(self.time_map, TimeMap):
            raise ValidationError("adapter result requires a time map")
        _require_json_object(self.provenance_json, "provenance_json")
        _require_json_object(self.effective_parameters_json, "effective_parameters_json")
        _require_json_object(self.effective_content_json, "effective_content_json")
        if self.route in {
            CandidateRoute.GUIDE_TO_VOICE_CONVERSION,
            CandidateRoute.SYNTHESIS_DIRECT,
        } and self.output_purpose != AdapterOutputPurpose.DIRECT_CANDIDATE:
            raise ValidationError("adapter output purpose does not match its completed route")
        if self.effective_seed is not None and (
            not isinstance(self.effective_seed, int) or isinstance(self.effective_seed, bool)
        ):
            raise ValidationError("effective seed must be an integer or null")
        if not isinstance(self.warnings, tuple):
            raise ValidationError("adapter result warnings must be an immutable tuple")


def _validate_result_binding(
    request: FrozenAdapterRequest,
    *,
    request_id: str,
    project_id: str,
    repair_revision_id: str,
    request_manifest_sha256: str,
    adapter_id: str,
    adapter_descriptor_sha256: str,
    runtime_manifest_sha256: str,
) -> None:
    if (
        request_id != request.request_id
        or project_id != request.project_id
        or repair_revision_id != request.repair_revision_id
        or request_manifest_sha256 != adapter_request_manifest_sha256(request)
        or adapter_id != request.adapter_id
        or adapter_descriptor_sha256 != request.adapter_descriptor_sha256
        or runtime_manifest_sha256 != request.runtime_manifest_sha256
    ):
        raise ValidationError("adapter result is not bound to the frozen request")


def _validate_output_wav(
    output_wav: bytes,
    *,
    expected_sha256: str,
    canonical_sample_rate: int,
    time_map: TimeMap,
) -> "VerifiedAudioOutput":
    if not isinstance(output_wav, bytes):
        raise ValidationError("adapter output must be immutable WAV bytes")
    if len(output_wav) > MAX_ADAPTER_OUTPUT_BYTES:
        raise ValidationError("adapter output WAV exceeds the host safety limit")
    if sha256(output_wav).hexdigest().upper() != expected_sha256:
        raise ValidationError("adapter output WAV hash does not match the result")
    try:
        with wave.open(BytesIO(output_wav), "rb") as wav:
            if (
                wav.getcomptype() != "NONE"
                or wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or wav.getframerate() != canonical_sample_rate
            ):
                raise ValidationError("adapter output must be canonical mono PCM16 WAV")
            frame_count = wav.getnframes()
            frames = wav.readframes(frame_count)
            if len(frames) != frame_count * 2:
                raise ValidationError("adapter output WAV is truncated")
    except (EOFError, wave.Error) as exc:
        raise ValidationError("adapter output is not a valid PCM WAV") from exc
    if time_map.knots[0].artifact_sample != 0 or time_map.knots[-1].artifact_sample != frame_count:
        raise ValidationError("adapter output time map must cover the complete WAV artifact")
    if any(knot.artifact_sample > frame_count for knot in time_map.knots):
        raise ValidationError("adapter output time map exceeds the WAV artifact")
    return VerifiedAudioOutput(
        wav_bytes=output_wav,
        sha256=expected_sha256,
        sample_rate=canonical_sample_rate,
        sample_count=frame_count,
    )


@dataclass(frozen=True, slots=True)
class VerifiedAudioOutput:
    """Host-verified normalized bytes accepted by a future atomic sink."""

    wav_bytes: bytes
    sha256: str
    sample_rate: int
    sample_count: int


@dataclass(frozen=True, slots=True)
class VerifiedCandidateOutput:
    audio: VerifiedAudioOutput
    request_manifest_sha256: str
    route: CandidateRoute


@dataclass(frozen=True, slots=True)
class VerifiedGuideOutput:
    audio: VerifiedAudioOutput
    request_manifest_sha256: str
    source_kind: GuideSourceKind
    effective_content_json: str


def validate_candidate_handoff(
    request: FrozenAdapterRequest,
    result: AdapterResult,
    output_wav: bytes,
) -> VerifiedCandidateOutput:
    """Cross-check a process result before a future sink can create a Candidate."""

    if not isinstance(request, (VoiceConversionRequest, SingingSynthesisRequest)):
        raise ValidationError("candidate handoff requires a generation request")
    if isinstance(request, SingingSynthesisRequest) and (
        request.route != CandidateRoute.SYNTHESIS_DIRECT
        or request.output_purpose != AdapterOutputPurpose.DIRECT_CANDIDATE
    ):
        raise ValidationError("Singing Synthesis Guide output must use the Guide handoff")
    _validate_result_binding(
        request,
        request_id=result.request_id,
        project_id=result.project_id,
        repair_revision_id=result.repair_revision_id,
        request_manifest_sha256=result.request_manifest_sha256,
        adapter_id=result.adapter_id,
        adapter_descriptor_sha256=result.adapter_descriptor_sha256,
        runtime_manifest_sha256=result.runtime_manifest_sha256,
    )
    if result.route != request.route:
        raise ValidationError("adapter result route does not match its frozen request")
    expected_purpose = (
        AdapterOutputPurpose.DIRECT_CANDIDATE
        if isinstance(request, VoiceConversionRequest)
        else request.output_purpose
    )
    if result.output_purpose != expected_purpose:
        raise ValidationError("adapter result purpose does not match its frozen request")
    first = result.time_map.knots[0]
    last = result.time_map.knots[-1]
    render = request.spans.render_span
    if first.project_sample != render.start_sample or last.project_sample != render.end_sample:
        raise ValidationError("adapter result time map must cover the frozen render span")
    return VerifiedCandidateOutput(
        audio=_validate_output_wav(
            output_wav,
            expected_sha256=result.output_artifact_hash,
            canonical_sample_rate=request.canonical_sample_rate,
            time_map=result.time_map,
        ),
        request_manifest_sha256=result.request_manifest_sha256,
        route=result.route,
    )


def validate_synthesis_guide_handoff(
    request: SingingSynthesisRequest,
    result: AdapterResult,
    output_wav: bytes,
) -> VerifiedGuideOutput:
    """Verify a Synthesis output that becomes Guide input for Voice Conversion."""

    if (
        request.route != CandidateRoute.SYNTHESIS_THEN_VOICE_CONVERSION
        or request.output_purpose != AdapterOutputPurpose.GUIDE_FOR_VOICE_CONVERSION
        or result.route != request.route
        or result.output_purpose != AdapterOutputPurpose.GUIDE_FOR_VOICE_CONVERSION
    ):
        raise ValidationError("synthesis Guide handoff requires the chained Guide route")
    _validate_result_binding(
        request,
        request_id=result.request_id,
        project_id=result.project_id,
        repair_revision_id=result.repair_revision_id,
        request_manifest_sha256=result.request_manifest_sha256,
        adapter_id=result.adapter_id,
        adapter_descriptor_sha256=result.adapter_descriptor_sha256,
        runtime_manifest_sha256=result.runtime_manifest_sha256,
    )
    first = result.time_map.knots[0]
    last = result.time_map.knots[-1]
    render = request.spans.render_span
    if first.project_sample != render.start_sample or last.project_sample != render.end_sample:
        raise ValidationError("synthesis Guide time map must cover the frozen render span")
    effective_content = json.loads(result.effective_content_json)
    if not any(key in effective_content for key in ("lyrics", "reading", "phoneme_timeline")):
        raise ValidationError("synthesis Guide result must record its effective linguistic content")
    return VerifiedGuideOutput(
        audio=_validate_output_wav(
            output_wav,
            expected_sha256=result.output_artifact_hash,
            canonical_sample_rate=request.canonical_sample_rate,
            time_map=result.time_map,
        ),
        request_manifest_sha256=result.request_manifest_sha256,
        source_kind=GuideSourceKind.SINGING_SYNTHESIS,
        effective_content_json=result.effective_content_json,
    )


def validate_guide_handoff(
    request: GuideSourceRequest,
    result: GuideSourceResult,
    output_wav: bytes,
) -> VerifiedGuideOutput:
    _validate_result_binding(
        request,
        request_id=result.request_id,
        project_id=result.project_id,
        repair_revision_id=result.repair_revision_id,
        request_manifest_sha256=result.request_manifest_sha256,
        adapter_id=result.adapter_id,
        adapter_descriptor_sha256=result.adapter_descriptor_sha256,
        runtime_manifest_sha256=result.runtime_manifest_sha256,
    )
    if result.source_kind != request.source_kind:
        raise ValidationError("guide result source kind does not match its frozen request")
    first = result.time_map.knots[0]
    last = result.time_map.knots[-1]
    render = request.spans.render_span
    if first.project_sample != render.start_sample or last.project_sample != render.end_sample:
        raise ValidationError("guide result time map must cover the frozen target render span")
    return VerifiedGuideOutput(
        audio=_validate_output_wav(
            output_wav,
            expected_sha256=result.guide_artifact_hash,
            canonical_sample_rate=request.canonical_sample_rate,
            time_map=result.time_map,
        ),
        request_manifest_sha256=result.request_manifest_sha256,
        source_kind=result.source_kind,
        effective_content_json=result.effective_content_json,
    )


@runtime_checkable
class AdapterCandidateSink(Protocol):
    """Future boundary that imports a verified runner result into Project/Candidate storage."""

    def accept_adapter_output(
        self,
        request: VoiceConversionRequest | SingingSynthesisRequest,
        result: AdapterResult,
        verified_output: VerifiedCandidateOutput,
    ) -> str: ...


@runtime_checkable
class GuideArtifactSink(Protocol):
    """Future boundary that persists a verified Guide Artifact and its semantic provenance."""

    def accept_guide_source_output(
        self,
        request: GuideSourceRequest,
        result: GuideSourceResult,
        verified_output: VerifiedGuideOutput,
    ) -> str: ...

    def accept_synthesis_guide_output(
        self,
        request: SingingSynthesisRequest,
        result: AdapterResult,
        verified_output: VerifiedGuideOutput,
    ) -> str: ...


class VoiceConversionAdapter(ABC):
    """Nominal family boundary; registration never infers family from annotations."""

    request_family = "voice_conversion"

    @abstractmethod
    def describe(self) -> AdapterDescriptor: ...

    @abstractmethod
    def probe(self) -> AdapterProbe: ...

    @abstractmethod
    def validate(self, request: VoiceConversionRequest) -> tuple[str, ...]: ...

    @abstractmethod
    def execute(self, request: VoiceConversionRequest) -> AdapterResult: ...

    @abstractmethod
    def cancel(self, request_id: str) -> None: ...

    @abstractmethod
    def cleanup(self, request_id: str) -> None: ...


class SingingSynthesisAdapter(ABC):
    request_family = "singing_synthesis"

    @abstractmethod
    def describe(self) -> AdapterDescriptor: ...

    @abstractmethod
    def probe(self) -> AdapterProbe: ...

    @abstractmethod
    def validate(self, request: SingingSynthesisRequest) -> tuple[str, ...]: ...

    @abstractmethod
    def execute(self, request: SingingSynthesisRequest) -> AdapterResult: ...

    @abstractmethod
    def cancel(self, request_id: str) -> None: ...

    @abstractmethod
    def cleanup(self, request_id: str) -> None: ...


class GuideSourceProvider(ABC):
    request_family = "guide_source"

    @abstractmethod
    def describe(self) -> AdapterDescriptor: ...

    @abstractmethod
    def probe(self) -> AdapterProbe: ...

    @abstractmethod
    def validate(self, request: GuideSourceRequest) -> tuple[str, ...]: ...

    @abstractmethod
    def resolve(self, request: GuideSourceRequest) -> GuideSourceResult: ...

    @abstractmethod
    def cancel(self, request_id: str) -> None: ...

    @abstractmethod
    def cleanup(self, request_id: str) -> None: ...


class AdapterRegistry:
    """Explicit registry. Phase 1 ships empty and never auto-discovers runtimes."""

    def __init__(self) -> None:
        self._adapters: dict[
            str,
            tuple[
                VoiceConversionAdapter | SingingSynthesisAdapter | GuideSourceProvider,
                AdapterDescriptor,
            ],
        ] = {}

    def register(
        self,
        adapter: VoiceConversionAdapter | SingingSynthesisAdapter | GuideSourceProvider,
        *,
        approval: RuntimeApprovalRecord,
    ) -> None:
        family_types = {
            "voice_conversion": VoiceConversionAdapter,
            "singing_synthesis": SingingSynthesisAdapter,
            "guide_source": GuideSourceProvider,
        }
        nominal_families = [
            family for family, contract in family_types.items() if isinstance(adapter, contract)
        ]
        if len(nominal_families) != 1:
            raise ValidationError("adapter must implement exactly one nominal request family")
        descriptor = adapter.describe()
        if nominal_families[0] != descriptor.request_family or adapter.request_family != descriptor.request_family:
            raise ValidationError("adapter implementation does not match descriptor request family")
        if descriptor.execution_mode != "out_of_process":
            raise ValidationError("production adapters must execute out of process")
        if approval.approved_by != "user":
            raise ValidationError("production runtime approval must come from the user")
        if approval.runtime_manifest_sha256 != descriptor.runtime_manifest_sha256:
            raise ValidationError("runtime approval does not match the adapter manifest")
        # Avoid invoking a second runtime for a known ID. Keep the post-probe
        # check as well because the callback can re-enter this registry.
        if descriptor.adapter_id in self._adapters:
            raise ValidationError("adapter_id is already registered")
        probe = adapter.probe()
        if probe.runtime_manifest_sha256 != descriptor.runtime_manifest_sha256:
            raise ValidationError("adapter probe runtime does not match the approved descriptor")
        if descriptor.adapter_id in self._adapters:
            raise ValidationError("adapter_id is already registered")
        self._adapters[descriptor.adapter_id] = (adapter, descriptor)

    def list_descriptors(self) -> tuple[AdapterDescriptor, ...]:
        return tuple(self._adapters[key][1] for key in sorted(self._adapters))

    def require(
        self, adapter_id: str
    ) -> VoiceConversionAdapter | SingingSynthesisAdapter | GuideSourceProvider:
        try:
            return self._adapters[adapter_id][0]
        except KeyError as exc:
            raise AdapterUnavailableError("No production adapter is configured in Phase 1") from exc

    def require_for_request(
        self,
        adapter_id: str,
        request: FrozenAdapterRequest,
    ) -> VoiceConversionAdapter | SingingSynthesisAdapter | GuideSourceProvider:
        adapter = self.require(adapter_id)
        expected = (
            "guide_source"
            if isinstance(request, GuideSourceRequest)
            else "voice_conversion"
            if isinstance(request, VoiceConversionRequest)
            else "singing_synthesis"
            if isinstance(request, SingingSynthesisRequest)
            else None
        )
        if expected is None or adapter.request_family != expected:
            raise ValidationError("adapter family does not match the frozen request")
        descriptor = self._adapters[adapter_id][1]
        if (
            request.adapter_id != descriptor.adapter_id
            or request.adapter_descriptor_sha256 != adapter_descriptor_sha256(descriptor)
            or request.runtime_manifest_sha256 != descriptor.runtime_manifest_sha256
            or request.adapter_contract_version != descriptor.contract_version
        ):
            raise ValidationError("frozen request does not match the registered adapter snapshot")
        return adapter
