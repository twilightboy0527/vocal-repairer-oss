from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
from typing import Any, Iterable
from uuid import uuid4

from .errors import ValidationError

PROJECT_SCHEMA_VERSION = "1.0.0"
MARGIN_OVERLAP_POLICY = "explicit_margin_overlap_v1"
QUALITY_STATE_SCHEMA_VERSION = "vocal-repairer.project-quality/1.0"
QUALITY_COLLECTION_RECORD_TYPES = {
    "evaluations": "EVALUATION",
    "rankings": "RANKING",
    "human_reviews": "HUMAN_REVIEW",
    "decisions": "DECISION",
    "benchmark_runs": "BENCHMARK_RUN",
}
CANONICAL_SAMPLE_RATES = frozenset({44_100, 48_000})
TRACK_ROLES = ("original_vocal", "current_cover", "reference_voice")
REPAIR_STRATEGIES = (
    "voice_conversion",
    "singing_synthesis",
    "synthesis_then_voice_conversion",
    "self_donor_micro_repair",
)
GUIDE_SOURCE_KINDS = frozenset(
    {
        "original_vocal",
        "alternate_take",
        "imported_guide",
        "singing_synthesis",
        "phoneme_constrained_generation",
        "current_cover_self_donor",
    }
)
HUTAO_KNOWN_SHA256 = "0B393F28B58EBFF4D6F69C792FD5363E4B4E8A661EDAF1880CC4FF8A010AD907"
_SHA256_PATTERN = re.compile(r"^[0-9A-F]{64}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def empty_quality_state() -> dict[str, Any]:
    """Return the additive Phase 2-C quality state for a Project snapshot."""

    return {
        "schema_version": QUALITY_STATE_SCHEMA_VERSION,
        **{collection: [] for collection in QUALITY_COLLECTION_RECORD_TYPES},
    }


def quality_payload_sha256(payload: object) -> str:
    """Hash one quality payload using the repository's canonical JSON form."""

    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValidationError("quality payload must be canonical JSON data") from exc
    return sha256(encoded).hexdigest().upper()


@dataclass(frozen=True, slots=True, order=True)
class SampleSpan:
    """Integer half-open range on the project canonical sample timeline."""

    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        if isinstance(self.start_sample, bool) or isinstance(self.end_sample, bool):
            raise ValidationError("sample boundary must be an integer")
        if not isinstance(self.start_sample, int) or not isinstance(self.end_sample, int):
            raise ValidationError("sample boundary must be an integer")
        if self.start_sample < 0:
            raise ValidationError("start_sample must be zero or greater")
        if self.end_sample <= self.start_sample:
            raise ValidationError("end_sample must be greater than start_sample")

    @property
    def length(self) -> int:
        return self.end_sample - self.start_sample

    def contains(self, other: "SampleSpan") -> bool:
        return self.start_sample <= other.start_sample and other.end_sample <= self.end_sample

    def overlaps(self, other: "SampleSpan") -> bool:
        return self.start_sample < other.end_sample and other.start_sample < self.end_sample

    def union(self, other: "SampleSpan") -> "SampleSpan":
        return SampleSpan(min(self.start_sample, other.start_sample), max(self.end_sample, other.end_sample))

    def to_dict(self) -> dict[str, int]:
        return {"start_sample": self.start_sample, "end_sample": self.end_sample}

    @classmethod
    def from_dict(cls, value: dict[str, Any], *, field: str = "span") -> "SampleSpan":
        if not isinstance(value, dict):
            raise ValidationError(f"{field} must be an object")
        try:
            return cls(value["start_sample"], value["end_sample"])
        except KeyError as exc:
            raise ValidationError(f"{field} requires start_sample and end_sample") from exc


@dataclass(frozen=True, slots=True)
class RepairSpans:
    semantic_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan

    def __post_init__(self) -> None:
        if not self.render_span.contains(self.blend_span):
            raise ValidationError("blend_span must be contained by render_span")
        if not self.blend_span.contains(self.semantic_span):
            raise ValidationError("semantic_span must be contained by blend_span")

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "semantic_span": self.semantic_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "blend_span": self.blend_span.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RepairSpans":
        if not isinstance(value, dict):
            raise ValidationError("spans must be an object")
        return cls(
            semantic_span=SampleSpan.from_dict(value.get("semantic_span"), field="semantic_span"),
            render_span=SampleSpan.from_dict(value.get("render_span"), field="render_span"),
            blend_span=SampleSpan.from_dict(value.get("blend_span"), field="blend_span"),
        )


def repair_revision_sha256(repair: dict[str, Any]) -> str:
    """Stable identity for every generation-relevant field of a Repair intent."""

    if not isinstance(repair, dict):
        raise ValidationError("repair revision requires a repair object")
    fields = (
        "repair_id",
        "anchor",
        "label",
        "issue_type",
        "target_text",
        "strategy",
        "base_current_cover_artifact_id",
        "base_current_cover_sha256",
        "spans",
    )
    if any(field not in repair for field in fields) or not isinstance(repair.get("guide_source"), dict):
        raise ValidationError("repair revision cannot be computed from an incomplete repair")
    guide_source = repair["guide_source"]
    guide_intent = {
        "source_kind": guide_source.get("source_kind"),
        "track_role": guide_source.get("track_role"),
        "provider_id": guide_source.get("provider_id"),
        "source_artifact_id": guide_source.get("source_artifact_id"),
        "source_artifact_sha256": guide_source.get("source_artifact_sha256"),
        "source_time_map": guide_source.get("source_time_map"),
        "expected_content": guide_source.get("expected_content"),
        "target_duration_samples": guide_source.get("target_duration_samples"),
        "alignment_policy": guide_source.get("alignment_policy"),
    }
    encoded = json.dumps(
        {
            "schema": "repair-revision/1.0",
            **{field: repair[field] for field in fields},
            "guide_source_intent": guide_intent,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest().upper()


def create_project_document(name: str, canonical_sample_rate: int) -> dict[str, Any]:
    cleaned_name = str(name).strip()
    if not cleaned_name:
        raise ValidationError("project name is required")
    if canonical_sample_rate not in CANONICAL_SAMPLE_RATES:
        raise ValidationError("canonical_sample_rate must be 44100 or 48000")
    now = utc_now()
    return {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "project_id": new_id("project"),
        "name": cleaned_name,
        "canonical_sample_rate": canonical_sample_rate,
        "channel_policy": {
            "supported_processing_channels": 1,
            "stereo_import": True,
            "stereo_handling": "equal_weight_mono_downmix",
        },
        "timeline": {"start_sample": 0, "end_sample": 0},
        "guide_alignment_offset_samples": 0,
        "tracks": {role: None for role in TRACK_ROLES},
        "artifacts": {},
        "guide_artifacts": [],
        "repairs": [],
        "composite_repair_regions": [],
        "candidates": [],
        "adoptions": [],
        "quality": empty_quality_state(),
        "clips": [],
        "phoneme_timeline": {
            "schema_version": "1.0",
            "phone_set": None,
            "nodes": [],
            "status": "not_analyzed_phase_1",
        },
        "guide_source_defaults": {
            "voice_conversion": {
                "source_kind": "original_vocal",
                "track_role": "original_vocal",
            }
        },
        "adapter_contract": {
            "version": "1.0",
            "configured_adapters": [],
            "phase_1_execution_enabled": False,
        },
        "model_registry": [
            {
                "model_id": "hutao_known_checkpoint",
                "sha256": HUTAO_KNOWN_SHA256,
                "source_status": "unverified",
                "license_status": "unverified",
                "trust_status": "not_approved",
                "load_permitted": False,
            }
        ],
        "performance_policy": {
            "typical_local_repair_seconds": {"minimum": 5, "maximum": 10},
            "candidate_target_seconds": 30,
            "candidate_target_is_guarantee": False,
        },
        "reproducibility_policy": {
            "same_environment_replay_target": True,
            "bit_perfect_across_environments": False,
        },
        "export_policy": {
            "repair_region_dry_vocal": True,
            "full_length_repaired_vocal": True,
            "automatic_full_mix_remix": False,
        },
        "created_at": now,
        "updated_at": now,
        "document_revision": 0,
    }


def make_repair(
    *,
    spans: RepairSpans,
    label: str = "",
    issue_type: str = "pronunciation",
    target_text: str = "",
    strategy: str = "voice_conversion",
    base_current_cover_artifact_id: str = "test_base",
    base_current_cover_sha256: str = "",
    guide_source_input_artifact_id: str | None = None,
    guide_source_input_sha256: str | None = None,
    guide_alignment_offset_samples: int = 0,
) -> dict[str, Any]:
    if strategy not in REPAIR_STRATEGIES:
        raise ValidationError(f"unsupported repair strategy: {strategy}")
    if issue_type not in {"pronunciation", "pitch", "timing", "timbre", "combined"}:
        raise ValidationError(f"unsupported issue_type: {issue_type}")
    if type(guide_alignment_offset_samples) is not int:
        raise ValidationError("Guide alignment offset must be an integer sample count")
    now = utc_now()
    self_donor = strategy == "self_donor_micro_repair"
    guide_track_role = "current_cover" if self_donor else "original_vocal"
    guide_source_kind = "current_cover_self_donor" if self_donor else "original_vocal"
    return {
        "repair_id": new_id("repair"),
        "anchor": {"kind": "manual_sample_range", "semantic_node_id": None},
        "label": str(label).strip() or "選択区間",
        "issue_type": issue_type,
        "target_text": str(target_text),
        "strategy": strategy,
        "base_current_cover_artifact_id": base_current_cover_artifact_id,
        "base_current_cover_sha256": base_current_cover_sha256,
        "guide_source": {
            "source_kind": guide_source_kind,
            "track_role": guide_track_role,
            "source_artifact_id": guide_source_input_artifact_id,
            "source_artifact_sha256": guide_source_input_sha256,
            "resolved_audio_artifact_id": guide_source_input_artifact_id,
            "guide_artifact_id": None,
            "provider_id": None,
            "confirmed": self_donor,
            "source_time_map": (
                {
                    "knots": [
                        {
                            "project_sample": spans.render_span.start_sample,
                            "artifact_sample": spans.render_span.start_sample + guide_alignment_offset_samples,
                        },
                        {
                            "project_sample": spans.render_span.end_sample,
                            "artifact_sample": spans.render_span.end_sample + guide_alignment_offset_samples,
                        },
                    ],
                    "interpolation": "linear_monotonic",
                    "extrapolation": "forbidden",
                }
                if guide_source_input_artifact_id is not None
                else None
            ),
            "expected_content": {"target_text": str(target_text)},
            "target_duration_samples": spans.render_span.length,
            "alignment_policy": "project_timeline_locked",
        },
        "spans": spans.to_dict(),
        "status": "draft",
        "created_at": now,
        "updated_at": now,
    }


def resolve_frozen_guide_render_span(repair: dict[str, Any], guide_sample_count: int) -> SampleSpan:
    """Resolve a Local Guide slice from the Repair's frozen 1:1 translation.

    The Project's current alignment is deliberately not consulted. Other TimeMap
    shapes are unsupported by Local Vevo2; callers must never use render as a
    fallback Guide span.
    """
    if type(guide_sample_count) is not int or guide_sample_count <= 0:
        raise ValidationError("Frozen Guide sample count must be positive")
    render = RepairSpans.from_dict(repair["spans"]).render_span
    source_map = repair["guide_source"].get("source_time_map")
    if (not isinstance(source_map, dict)
            or source_map.get("interpolation") != "linear_monotonic"
            or source_map.get("extrapolation") != "forbidden"
            or not isinstance(source_map.get("knots"), list)
            or len(source_map["knots"]) != 2):
        raise ValidationError("Local Guide requires a frozen two-knot pure translation")
    first, last = source_map["knots"]
    if (not isinstance(first, dict) or not isinstance(last, dict)
            or type(first.get("project_sample")) is not int
            or type(last.get("project_sample")) is not int
            or type(first.get("artifact_sample")) is not int
            or type(last.get("artifact_sample")) is not int
            or first["project_sample"] < 0
            or first["artifact_sample"] < 0
            or last["project_sample"] <= first["project_sample"]
            or last["artifact_sample"] <= first["artifact_sample"]
            or first["project_sample"] > render.start_sample
            or last["project_sample"] < render.end_sample):
        raise ValidationError("Frozen Guide TimeMap does not cover the Repair render")
    first_offset = first["artifact_sample"] - first["project_sample"]
    last_offset = last["artifact_sample"] - last["project_sample"]
    start = render.start_sample + first_offset
    end = render.end_sample + first_offset
    if (first_offset != last_offset or start < 0 or end > guide_sample_count):
        raise ValidationError("Frozen Guide translation is unsupported or outside the source artifact")
    return SampleSpan(start, end)


def build_composite_regions(repairs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group active, transitively overlapping blend spans without edit-order effects.

    Repairs frozen against an older Current Cover remain in the project catalog for
    provenance, but they must not participate in the active composition graph.
    """

    normalized: list[tuple[SampleSpan, dict[str, Any], RepairSpans]] = []
    for repair in repairs:
        if repair.get("status") == "stale_base":
            continue
        spans = RepairSpans.from_dict(repair.get("spans"))
        normalized.append((spans.blend_span, repair, spans))
    normalized.sort(key=lambda item: (item[0].start_sample, item[0].end_sample, item[1]["repair_id"]))

    groups: list[list[tuple[SampleSpan, dict[str, Any], RepairSpans]]] = []
    for item in normalized:
        if not groups:
            groups.append([item])
            continue
        current_end = max(member[0].end_sample for member in groups[-1])
        if item[0].start_sample < current_end:
            groups[-1].append(item)
        else:
            groups.append([item])

    regions: list[dict[str, Any]] = []
    for group in groups:
        repair_ids = sorted(member[1]["repair_id"] for member in group)
        render = group[0][2].render_span
        blend = group[0][2].blend_span
        for _, _, spans in group[1:]:
            render = render.union(spans.render_span)
            blend = blend.union(spans.blend_span)
        semantic_intervals: list[SampleSpan] = []
        for semantic in sorted((member[2].semantic_span for member in group)):
            if semantic_intervals and semantic.start_sample <= semantic_intervals[-1].end_sample:
                semantic_intervals[-1] = semantic_intervals[-1].union(semantic)
            else:
                semantic_intervals.append(semantic)

        boundaries = sorted(
            {boundary for member in group for boundary in (member[0].start_sample, member[0].end_sample)}
        )
        resolution_segments: list[dict[str, Any]] = []
        for start, end in zip(boundaries, boundaries[1:]):
            active_ids = sorted(
                member[1]["repair_id"]
                for member in group
                if member[0].start_sample < end and start < member[0].end_sample
            )
            if not active_ids:
                continue
            resolution_segments.append(
                {
                    "span": SampleSpan(start, end).to_dict(),
                    "repair_ids": active_ids,
                    "policy": (
                        "single_repair_intent"
                        if len(active_ids) == 1
                        else "overlap_requires_explicit_resolution"
                    ),
                }
            )
        identity = sha256("\n".join(repair_ids).encode("utf-8")).hexdigest()[:16]
        regions.append(
            {
                "region_id": f"composite_{identity}",
                "repair_ids": repair_ids,
                "is_composite": len(repair_ids) > 1,
                "semantic_intervals": [span.to_dict() for span in semantic_intervals],
                "render_span": render.to_dict(),
                "blend_span": blend.to_dict(),
                "composition_policy": "phase_1_single_adoption_only",
                "resolution_segments": resolution_segments,
            }
        )
    return regions


_QUALITY_RECORD_FIELDS = {
    "record_id",
    "record_type",
    "payload",
    "record_sha256",
    "created_at",
    "finalized",
}


def _validate_timestamp(value: object, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} must include a timezone")


def validate_quality_record(collection: str, record: object) -> dict[str, Any]:
    """Validate one immutable quality envelope and return it with a narrow type."""

    expected_type = QUALITY_COLLECTION_RECORD_TYPES.get(collection)
    if expected_type is None:
        raise ValidationError("unknown quality collection")
    if not isinstance(record, dict) or set(record) != _QUALITY_RECORD_FIELDS:
        raise ValidationError("quality record has unknown or missing fields")
    record_id = record.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip() or len(record_id) > 256:
        raise ValidationError("quality record_id must be a non-empty bounded string")
    if record.get("record_type") != expected_type:
        raise ValidationError("quality record_type does not match its collection")
    if record.get("finalized") is not True:
        raise ValidationError("quality record must be finalized")
    _validate_timestamp(record.get("created_at"), "quality record created_at")
    payload = record.get("payload")
    if not isinstance(payload, dict):
        raise ValidationError("quality record payload must be an object")
    digest = record.get("record_sha256")
    if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
        raise ValidationError("quality record_sha256 must be an uppercase SHA-256 digest")
    if quality_payload_sha256(payload) != digest:
        raise ValidationError("quality record payload digest mismatch")
    return record


def _quality_payload_body(payload: dict[str, Any], field: str) -> dict[str, Any]:
    nested = payload.get(field)
    return nested if isinstance(nested, dict) else payload


def quality_evaluation_candidate_id(record: dict[str, Any]) -> str:
    payload = record["payload"]
    candidate_ids: set[str] = set()
    direct = payload.get("candidate_id")
    if isinstance(direct, str) and direct:
        candidate_ids.add(direct)
    for field in ("candidate_report", "candidate_quality_report", "report"):
        nested = payload.get(field)
        if isinstance(nested, dict) and isinstance(nested.get("candidate_id"), str):
            candidate_ids.add(nested["candidate_id"])
    pipeline = payload.get("pipeline_result")
    if isinstance(pipeline, dict):
        report = pipeline.get("candidate_report")
        if isinstance(report, dict) and isinstance(report.get("candidate_id"), str):
            candidate_ids.add(report["candidate_id"])
    if len(candidate_ids) != 1:
        raise ValidationError("quality evaluation must bind exactly one candidate_id")
    return next(iter(candidate_ids))


def quality_decision_selected_candidate_id(record: dict[str, Any]) -> str:
    payload = _quality_payload_body(record["payload"], "decision")
    selected = payload.get("selected_candidate_id")
    if not isinstance(selected, str) or not selected:
        raise ValidationError("quality decision must select a candidate")
    return selected


def _quality_ranked_candidate_ids(record: dict[str, Any]) -> tuple[str, ...]:
    payload = _quality_payload_body(record["payload"], "ranking")
    values = payload.get("candidates")
    if not isinstance(values, list) or not values:
        raise ValidationError("quality ranking must contain candidates")
    candidate_ids: list[str] = []
    for value in values:
        candidate_id = value.get("candidate_id") if isinstance(value, dict) else value
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValidationError("quality ranking candidate reference is invalid")
        candidate_ids.append(candidate_id)
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValidationError("quality ranking candidate references must be unique")
    no_op_candidate_id = payload.get("no_op_candidate_id")
    if no_op_candidate_id is not None and no_op_candidate_id not in candidate_ids:
        raise ValidationError("quality ranking NO_OP is absent from its candidate set")
    return tuple(candidate_ids)


def _quality_review_candidate_ids(record: dict[str, Any]) -> tuple[str, ...]:
    payload = _quality_payload_body(record["payload"], "review")
    values = payload.get("candidate_order")
    if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value for value in values):
        raise ValidationError("quality human review candidate_order is invalid")
    if len(values) != len(set(values)):
        raise ValidationError("quality human review candidate_order must be unique")
    selected = payload.get("selected_candidate_id")
    if selected is not None and selected not in values:
        raise ValidationError("quality human review selection is absent from candidate_order")
    return tuple(values)


def _quality_record_reference(payload: dict[str, Any], field: str) -> str | None:
    value = payload.get(field)
    if value is not None and (not isinstance(value, str) or not value):
        raise ValidationError(f"quality {field} reference is invalid")
    return value


def _validate_quality_candidate_binding(payload: dict[str, Any], candidate: dict[str, Any]) -> None:
    bindings = {
        "repair_id": candidate.get("repair_id"),
        "repair_revision_sha256": candidate.get("repair_revision_sha256"),
        "base_current_cover_artifact_id": candidate.get("base_current_cover_artifact_id"),
        "base_current_cover_sha256": candidate.get("base_current_cover_sha256"),
        "candidate_artifact_id": candidate.get("artifact_id"),
    }
    for field, expected in bindings.items():
        if field not in payload:
            raise ValidationError(f"quality evaluation is missing required {field} binding")
        if payload[field] != expected:
            raise ValidationError(f"quality evaluation {field} differs from its Candidate")


def _validate_phase2c_evaluation_payload(
    record: dict[str, Any],
    candidate: dict[str, Any],
    artifacts: dict[str, dict[str, Any]],
) -> None:
    """Cross-check the replay-critical bindings in one Phase 2-C evaluation."""

    payload = record["payload"]
    required = {
        "schema_version",
        "candidate_id",
        "repair_id",
        "repair_revision_sha256",
        "base_current_cover_artifact_id",
        "base_current_cover_sha256",
        "candidate_artifact_id",
        "candidate_artifact_sha256",
        "producer_snapshot_sha256",
        "composition_version",
        "spans",
        "pipeline_version",
        "evaluator_version",
        "threshold_profile_version",
        "evaluation_id",
        "request_sha256",
        "execution_id",
        "candidate_type",
        "candidate_report",
        "pipeline_result",
        "full_input_pcm_sha256",
        "full_output_pcm_sha256",
        "evaluator_inventory",
        "created_at",
        "finalized",
    }
    if not required.issubset(payload):
        missing = ", ".join(sorted(required - set(payload)))
        raise ValidationError(f"quality evaluation payload is incomplete: {missing}")
    if payload["schema_version"] != "vocal-repairer.quality-workflow/1.0":
        raise ValidationError("quality evaluation workflow schema is unsupported")
    if payload["finalized"] is not True or payload["created_at"] != record["created_at"]:
        raise ValidationError("quality evaluation finalization metadata mismatch")
    _validate_quality_candidate_binding(payload, candidate)

    candidate_artifact = artifacts[candidate["artifact_id"]]
    if payload["candidate_artifact_sha256"] != candidate_artifact["blob_sha256"]:
        raise ValidationError("quality evaluation Candidate artifact hash mismatch")
    base_artifact = artifacts[candidate["base_current_cover_artifact_id"]]
    if payload["base_current_cover_sha256"] != base_artifact["blob_sha256"]:
        raise ValidationError("quality evaluation base artifact hash mismatch")
    if payload["producer_snapshot_sha256"] != quality_payload_sha256(candidate.get("producer", {})):
        raise ValidationError("quality evaluation producer provenance mismatch")

    request_fields = [
        "schema_version",
        "candidate_id",
        "repair_id",
        "repair_revision_sha256",
        "base_current_cover_artifact_id",
        "base_current_cover_sha256",
        "candidate_artifact_id",
        "candidate_artifact_sha256",
        "producer_snapshot_sha256",
        "composition_version",
        "spans",
        "pipeline_version",
        "evaluator_version",
        "threshold_profile_version",
    ]
    evaluator_bindings = payload.get("evaluator_input_bindings")
    if evaluator_bindings is not None:
        expected_binding_fields = {
            "target_artifact_id",
            "target_artifact_sha256",
            "target_pcm_sha256",
            "evaluator_inventory_sha256",
        }
        phase2e_binding_fields = {*expected_binding_fields, "qualification_profile_sha256"}
        phase2h_binding_fields = {
            *phase2e_binding_fields,
            "target_role",
            "clean_target_audio",
        }
        if (
            not isinstance(evaluator_bindings, dict)
            or set(evaluator_bindings)
            not in (expected_binding_fields, phase2e_binding_fields, phase2h_binding_fields)
        ):
            raise ValidationError("quality evaluator input bindings are invalid")
        if set(evaluator_bindings) == phase2h_binding_fields:
            target_role = evaluator_bindings.get("target_role")
            clean_target = evaluator_bindings.get("clean_target_audio")
            if target_role not in {
                "NONE",
                "ORIGINAL_VOCAL_TARGET",
                "CURRENT_CORRUPTED_F0_PRESERVATION_REFERENCE",
            }:
                raise ValidationError("quality evaluator target role is invalid")
            if clean_target not in (None, "NOT_PROVIDED"):
                raise ValidationError("quality evaluator clean-target status is invalid")
            if target_role == "CURRENT_CORRUPTED_F0_PRESERVATION_REFERENCE" and clean_target != "NOT_PROVIDED":
                raise ValidationError("Current Corrupted preservation evidence cannot claim a clean target")
        inventory_hash = evaluator_bindings.get("evaluator_inventory_sha256")
        if not isinstance(inventory_hash, str) or not _SHA256_PATTERN.fullmatch(inventory_hash):
            raise ValidationError("quality evaluator inventory hash is invalid")
        if quality_payload_sha256(payload.get("evaluator_inventory")) != inventory_hash:
            raise ValidationError("quality evaluator inventory binding mismatch")
        qualification_hash = evaluator_bindings.get("qualification_profile_sha256")
        if qualification_hash is not None and (
            not isinstance(qualification_hash, str)
            or not _SHA256_PATTERN.fullmatch(qualification_hash)
        ):
            raise ValidationError("quality evaluator qualification profile hash is invalid")
        target_id = evaluator_bindings.get("target_artifact_id")
        target_hash = evaluator_bindings.get("target_artifact_sha256")
        target_pcm_hash = evaluator_bindings.get("target_pcm_sha256")
        if target_id is None:
            if target_hash is not None or target_pcm_hash is not None:
                raise ValidationError("quality evaluator target binding is incomplete")
        else:
            if (
                not isinstance(target_id, str)
                or target_id not in artifacts
                or not isinstance(target_hash, str)
                or not _SHA256_PATTERN.fullmatch(target_hash)
                or artifacts[target_id].get("blob_sha256") != target_hash
                or not isinstance(target_pcm_hash, str)
                or not _SHA256_PATTERN.fullmatch(target_pcm_hash)
            ):
                raise ValidationError("quality evaluator target artifact binding is stale or invalid")
        request_fields.append("evaluator_input_bindings")
    request_sha256 = payload.get("request_sha256")
    if (
        not isinstance(request_sha256, str)
        or not _SHA256_PATTERN.fullmatch(request_sha256)
        or quality_payload_sha256({field: payload[field] for field in request_fields})
        != request_sha256
    ):
        raise ValidationError("quality evaluation request digest mismatch")

    report = payload["candidate_report"]
    pipeline = payload["pipeline_result"]
    if not isinstance(report, dict) or not isinstance(pipeline, dict):
        raise ValidationError("quality evaluation report payload is invalid")
    if pipeline.get("candidate_report") != report:
        raise ValidationError("quality evaluation pipeline/report snapshot mismatch")
    report_bindings = {
        "candidate_id": payload["candidate_id"],
        "execution_id": payload["execution_id"],
        "evaluator_version": payload["evaluator_version"],
        "created_at": payload["created_at"],
        "input_hash": payload["full_input_pcm_sha256"],
        "output_hash": payload["full_output_pcm_sha256"],
    }
    if any(report.get(field) != expected for field, expected in report_bindings.items()):
        raise ValidationError("quality evaluation CandidateQualityReport binding mismatch")
    spans = payload["spans"]
    if not isinstance(spans, dict) or (
        report.get("semantic_span") != spans.get("semantic_span")
        or report.get("render_span") != spans.get("render_span")
        or report.get("blend_span") != spans.get("blend_span")
    ):
        raise ValidationError("quality evaluation span evidence mismatch")
    is_no_op = candidate.get("producer", {}).get("kind") == "no_op"
    if report.get("candidate_type") != ("NO_OP" if is_no_op else "GENERATED"):
        raise ValidationError("quality evaluation Candidate type mismatch")


def _validate_quality_state(
    quality: object,
    candidate_by_id: dict[str, dict[str, Any]],
    artifacts: dict[str, dict[str, Any]],
) -> tuple[set[str], dict[str, str]]:
    if not isinstance(quality, dict):
        raise ValidationError("quality state must be an object")
    expected_fields = {"schema_version", *QUALITY_COLLECTION_RECORD_TYPES}
    if set(quality) != expected_fields or quality.get("schema_version") != QUALITY_STATE_SCHEMA_VERSION:
        raise ValidationError("quality state schema is invalid")

    records_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for collection in QUALITY_COLLECTION_RECORD_TYPES:
        records = quality.get(collection)
        if not isinstance(records, list):
            raise ValidationError("quality collections must be arrays")
        for value in records:
            record = validate_quality_record(collection, value)
            record_id = record["record_id"]
            if record_id in records_by_id:
                raise ValidationError("quality record IDs must be globally unique")
            records_by_id[record_id] = (collection, record)

    evaluated_candidate_ids: set[str] = set()
    evaluation_by_id: dict[str, str] = {}
    for record in quality["evaluations"]:
        candidate_id = quality_evaluation_candidate_id(record)
        candidate = candidate_by_id.get(candidate_id)
        if candidate is None:
            raise ValidationError("quality evaluation references an unknown Candidate")
        _validate_phase2c_evaluation_payload(record, candidate, artifacts)
        evaluated_candidate_ids.add(candidate_id)
        evaluation_by_id[record["record_id"]] = candidate_id

    ranking_by_id: dict[str, tuple[str, ...]] = {}
    for record in quality["rankings"]:
        candidate_ids = _quality_ranked_candidate_ids(record)
        if any(candidate_id not in candidate_by_id for candidate_id in candidate_ids):
            raise ValidationError("quality ranking references an unknown Candidate")
        if any(candidate_id not in evaluated_candidate_ids for candidate_id in candidate_ids):
            raise ValidationError("quality ranking requires persisted Candidate evaluations")
        bindings = {
            (
                candidate_by_id[candidate_id]["repair_id"],
                candidate_by_id[candidate_id]["repair_revision_sha256"],
                candidate_by_id[candidate_id]["base_current_cover_artifact_id"],
                candidate_by_id[candidate_id]["base_current_cover_sha256"],
            )
            for candidate_id in candidate_ids
        }
        if len(bindings) != 1:
            raise ValidationError("quality ranking candidates must share one frozen Repair/base revision")
        evaluation_ids = record["payload"].get("evaluation_record_ids")
        if (
            not isinstance(evaluation_ids, list)
            or not evaluation_ids
            or len(evaluation_ids) != len(set(evaluation_ids))
            or any(evaluation_id not in evaluation_by_id for evaluation_id in evaluation_ids)
            or {evaluation_by_id[evaluation_id] for evaluation_id in evaluation_ids} != set(candidate_ids)
        ):
            raise ValidationError("quality ranking evaluation record set is invalid")
        evaluation_sha256s = record["payload"].get("evaluation_record_sha256s")
        expected_evaluation_sha256s = [
            records_by_id[evaluation_id][1]["record_sha256"] for evaluation_id in evaluation_ids
        ]
        if evaluation_sha256s != expected_evaluation_sha256s:
            raise ValidationError("quality ranking evaluation digest set is invalid")
        ranking_request = {
            "repair_id": record["payload"].get("repair_id"),
            "repair_revision_sha256": record["payload"].get("repair_revision_sha256"),
            "evaluation_record_ids": evaluation_ids,
            "evaluation_record_sha256s": evaluation_sha256s,
            "weight_profile": record["payload"].get("weight_profile"),
        }
        if record["payload"].get("request_sha256") != quality_payload_sha256(ranking_request):
            raise ValidationError("quality ranking request digest mismatch")
        ranking_by_id[record["record_id"]] = candidate_ids

    review_by_id: dict[str, tuple[tuple[str, ...], str | None, str | None]] = {}
    for record in quality["human_reviews"]:
        candidate_ids = _quality_review_candidate_ids(record)
        if any(candidate_id not in candidate_by_id for candidate_id in candidate_ids):
            raise ValidationError("quality human review references an unknown Candidate")
        if any(candidate_id not in evaluated_candidate_ids for candidate_id in candidate_ids):
            raise ValidationError("quality human review requires persisted Candidate evaluations")
        ranking_record_id = _quality_record_reference(record["payload"], "ranking_record_id")
        if ranking_record_id is not None:
            if ranking_record_id not in ranking_by_id or set(ranking_by_id[ranking_record_id]) != set(candidate_ids):
                raise ValidationError("quality human review/ranking candidate set mismatch")
        review_payload = _quality_payload_body(record["payload"], "review")
        review_by_id[record["record_id"]] = (
            candidate_ids,
            review_payload.get("selected_candidate_id"),
            review_payload.get("status"),
        )

    decision_by_id: dict[str, str] = {}
    for record in quality["decisions"]:
        selected_candidate_id = quality_decision_selected_candidate_id(record)
        candidate = candidate_by_id.get(selected_candidate_id)
        if candidate is None:
            raise ValidationError("quality decision references an unknown Candidate")
        if selected_candidate_id not in evaluated_candidate_ids:
            raise ValidationError("quality decision requires a persisted Candidate evaluation")
        payload = record["payload"]
        ranking_record_id = _quality_record_reference(payload, "ranking_record_id")
        if ranking_record_id is not None and (
            ranking_record_id not in ranking_by_id
            or selected_candidate_id not in ranking_by_id[ranking_record_id]
        ):
            raise ValidationError("quality decision/ranking selection mismatch")
        human_review_record_id = _quality_record_reference(payload, "human_review_record_id")
        if human_review_record_id is not None:
            review_binding = review_by_id.get(human_review_record_id)
            if (
                review_binding is None
                or review_binding[2] != "COMPLETED"
                or review_binding[1] != selected_candidate_id
            ):
                raise ValidationError("quality decision/human review selection mismatch")
        selected_type = _quality_payload_body(payload, "decision").get("selected_type")
        is_no_op = candidate.get("producer", {}).get("kind") == "no_op"
        if selected_type == "NO_OP" and not is_no_op:
            raise ValidationError("quality decision NO_OP type does not match its Candidate")
        if selected_type == "GENERATED" and is_no_op:
            raise ValidationError("quality decision GENERATED type does not match its Candidate")
        decision_by_id[record["record_id"]] = selected_candidate_id

    for record in quality["benchmark_runs"]:
        candidate_id = record["payload"].get("candidate_id")
        if candidate_id is not None and candidate_id not in candidate_by_id:
            raise ValidationError("quality benchmark run references an unknown Candidate")
        evaluation_record_id = _quality_record_reference(record["payload"], "evaluation_record_id")
        if evaluation_record_id is not None and evaluation_record_id not in evaluation_by_id:
            raise ValidationError("quality benchmark run references an unknown evaluation")

    return evaluated_candidate_ids, decision_by_id


def validate_project_document(project: dict[str, Any]) -> None:
    if not isinstance(project, dict):
        raise ValidationError("project must be an object")
    if project.get("schema_version") != PROJECT_SCHEMA_VERSION:
        raise ValidationError("unsupported project schema version")
    if project.get("canonical_sample_rate") not in CANONICAL_SAMPLE_RATES:
        raise ValidationError("invalid canonical sample rate")
    tracks = project.get("tracks")
    if not isinstance(tracks, dict) or set(tracks) != set(TRACK_ROLES):
        raise ValidationError("project must contain exactly the three Phase 1 tracks")
    timeline = project.get("timeline")
    if not isinstance(timeline, dict):
        raise ValidationError("timeline is required")
    start = timeline.get("start_sample")
    end = timeline.get("end_sample")
    if start != 0 or not isinstance(end, int) or isinstance(end, bool) or end < 0:
        raise ValidationError("project timeline must be [0, end_sample)")

    artifacts = project.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValidationError("artifact catalog must be an object")
    artifact_ids = set(artifacts)
    for artifact_id, artifact in artifacts.items():
        if not isinstance(artifact, dict) or artifact.get("artifact_id") != artifact_id:
            raise ValidationError("artifact catalog key must match artifact_id")
        digest = artifact.get("blob_sha256")
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise ValidationError("artifact SHA-256 must be 64 uppercase hexadecimal characters")
        relative = artifact.get("relative_path")
        if not isinstance(relative, str):
            raise ValidationError("artifact path must be project-relative")
        parsed_path = PurePosixPath(relative)
        if (
            parsed_path.is_absolute()
            or ".." in parsed_path.parts
            or not parsed_path.parts
            or parsed_path.parts[0] != "artifacts"
        ):
            raise ValidationError("artifact path must stay below artifacts/")
        audio = artifact.get("audio")
        if not isinstance(audio, dict):
            raise ValidationError("audio artifact metadata is required")
        if audio.get("channels") not in (1, 2):
            raise ValidationError("artifact channel count must be mono or stereo")
        if not isinstance(audio.get("sample_rate"), int) or isinstance(audio.get("sample_rate"), bool) or audio["sample_rate"] <= 0:
            raise ValidationError("artifact sample rate must be positive")
        if not isinstance(audio.get("sample_count"), int) or isinstance(audio.get("sample_count"), bool) or audio["sample_count"] < 0:
            raise ValidationError("artifact sample count must be non-negative")

    for role, track in tracks.items():
        if track is None:
            continue
        if not isinstance(track, dict) or track.get("role") != role:
            raise ValidationError("track role metadata is invalid")
        if track.get("source_artifact_id") not in artifact_ids or track.get("canonical_artifact_id") not in artifact_ids:
            raise ValidationError("track references an unknown artifact")
        canonical = artifacts[track["canonical_artifact_id"]]
        if canonical["audio"]["channels"] != 1 or canonical["audio"]["sample_rate"] != project["canonical_sample_rate"]:
            raise ValidationError("track canonical artifact does not match project audio format")
    current_track = tracks["current_cover"]
    if current_track is not None:
        current_artifact = artifacts[current_track["canonical_artifact_id"]]
        if current_artifact["audio"]["sample_count"] != end:
            raise ValidationError("project timeline length must equal Current Cover canonical length")
    alignment_offset = project.get("guide_alignment_offset_samples", 0)
    if type(alignment_offset) is not int:
        raise ValidationError("Guide alignment offset must be an integer sample count")
    if alignment_offset != 0:
        original_track = tracks["original_vocal"]
        if original_track is None or current_track is None:
            raise ValidationError("Guide alignment requires Original and Current Cover")
        guide_count = artifacts[original_track["canonical_artifact_id"]]["audio"]["sample_count"]
        if max(0, -alignment_offset) >= min(end, guide_count - alignment_offset):
            raise ValidationError("Guide alignment must overlap Current Cover and Original")

    guide_artifacts = project.get("guide_artifacts")
    if not isinstance(guide_artifacts, list):
        raise ValidationError("guide_artifacts must be an array")
    guide_artifact_ids: set[str] = set()
    guide_artifact_by_id: dict[str, dict[str, Any]] = {}
    for guide in guide_artifacts:
        if not isinstance(guide, dict):
            raise ValidationError("guide artifact record must be an object")
        guide_record_id = guide.get("guide_artifact_id")
        if (
            not isinstance(guide_record_id, str)
            or not re.fullmatch(r"guide_[0-9a-f]{32}", guide_record_id)
            or guide_record_id in guide_artifact_ids
        ):
            raise ValidationError("guide artifact record IDs must be present and unique")
        guide_artifact_ids.add(guide_record_id)
        guide_artifact_by_id[guide_record_id] = guide
        target_repair_id = guide.get("target_repair_id")
        if not isinstance(target_repair_id, str) or not target_repair_id:
            raise ValidationError("guide artifact must identify its target Repair")
        target_revision = guide.get("target_repair_revision_sha256")
        if not isinstance(target_revision, str) or not _SHA256_PATTERN.fullmatch(target_revision):
            raise ValidationError("guide artifact must freeze its target Repair revision")
        target_base_id = guide.get("target_base_current_cover_artifact_id")
        if target_base_id not in artifact_ids:
            raise ValidationError("guide artifact must freeze its target base artifact")
        target_base = artifacts[target_base_id]
        if guide.get("target_base_current_cover_sha256") != target_base["blob_sha256"]:
            raise ValidationError("guide artifact target base hash does not match its artifact")
        if (
            target_base["audio"]["channels"] != 1
            or target_base["audio"]["sample_rate"] != project["canonical_sample_rate"]
        ):
            raise ValidationError("guide artifact target base must use canonical mono audio")
        target_render = SampleSpan.from_dict(
            guide.get("target_render_span"), field="guide target_render_span"
        )
        if target_render.end_sample > target_base["audio"]["sample_count"]:
            raise ValidationError("guide artifact target render span exceeds its frozen base timeline")
        audio_artifact_id = guide.get("audio_artifact_id")
        if audio_artifact_id not in artifact_ids:
            raise ValidationError("guide artifact record references unknown audio")
        if guide.get("audio_sha256") != artifacts[audio_artifact_id]["blob_sha256"]:
            raise ValidationError("guide artifact hash does not match audio artifact")
        guide_audio = artifacts[audio_artifact_id]["audio"]
        if (
            guide_audio["channels"] != 1
            or guide_audio["sample_rate"] != project["canonical_sample_rate"]
        ):
            raise ValidationError("guide artifact audio must be mono at the project canonical rate")
        if guide.get("source_kind") not in GUIDE_SOURCE_KINDS:
            raise ValidationError("guide artifact source kind is invalid")
        time_map = guide.get("time_map")
        knots = time_map.get("knots") if isinstance(time_map, dict) else None
        if not isinstance(knots, list) or len(knots) < 2:
            raise ValidationError("guide artifact requires a serialized time map")
        if (
            time_map.get("interpolation") != "linear_monotonic"
            or time_map.get("extrapolation") != "forbidden"
        ):
            raise ValidationError("guide artifact time map policy is invalid")
        previous_project = -1
        previous_artifact = -1
        first_project: int | None = None
        first_artifact: int | None = None
        for knot in knots:
            if not isinstance(knot, dict):
                raise ValidationError("guide time map knot must be an object")
            project_sample = knot.get("project_sample")
            artifact_sample = knot.get("artifact_sample")
            if (
                not isinstance(project_sample, int)
                or isinstance(project_sample, bool)
                or not isinstance(artifact_sample, int)
                or isinstance(artifact_sample, bool)
                or project_sample <= previous_project
                or artifact_sample <= previous_artifact
            ):
                raise ValidationError("guide time map knots must increase strictly")
            if first_project is None:
                first_project = project_sample
                first_artifact = artifact_sample
            if artifact_sample > guide_audio["sample_count"]:
                raise ValidationError("guide time map exceeds its audio artifact")
            previous_project = project_sample
            previous_artifact = artifact_sample
        if first_artifact != 0 or previous_artifact != guide_audio["sample_count"]:
            raise ValidationError("guide time map must cover the complete audio artifact")
        if first_project != target_render.start_sample or previous_project != target_render.end_sample:
            raise ValidationError("guide artifact time map must cover its frozen target render span")
        if not isinstance(guide.get("effective_content"), dict) or not isinstance(
            guide.get("provenance"), dict
        ):
            raise ValidationError("guide artifact content and provenance must be objects")
        if not isinstance(guide.get("rights_status"), str) or not isinstance(
            guide.get("user_confirmed"), bool
        ):
            raise ValidationError("guide artifact rights and confirmation metadata are invalid")

    repairs = project.get("repairs", [])
    if not isinstance(repairs, list):
        raise ValidationError("repairs must be an array")
    seen_repairs: set[str] = set()
    repair_by_id: dict[str, dict[str, Any]] = {}
    for repair in repairs:
        if not isinstance(repair, dict):
            raise ValidationError("repair must be an object")
        repair_id = repair.get("repair_id")
        if not repair_id or repair_id in seen_repairs:
            raise ValidationError("repair IDs must be present and unique")
        seen_repairs.add(repair_id)
        repair_by_id[repair_id] = repair
        spans = RepairSpans.from_dict(repair.get("spans"))
        if repair.get("strategy") not in REPAIR_STRATEGIES:
            raise ValidationError("repair has an unknown strategy")
        base_id = repair.get("base_current_cover_artifact_id")
        if base_id not in artifacts:
            raise ValidationError("repair base artifact is not frozen in the artifact catalog")
        if repair.get("base_current_cover_sha256") != artifacts[base_id]["blob_sha256"]:
            raise ValidationError("repair base hash does not match its frozen artifact")
        base_audio = artifacts[base_id]["audio"]
        if (
            base_audio["channels"] != 1
            or base_audio["sample_rate"] != project["canonical_sample_rate"]
        ):
            raise ValidationError("repair base artifact must use canonical mono audio")
        frozen_timeline_end = base_audio["sample_count"]
        active_current_id = current_track["canonical_artifact_id"] if current_track is not None else None
        base_is_current = base_id == active_current_id
        if repair.get("status") not in {"draft", "stale_base"}:
            raise ValidationError("repair status is invalid")
        if base_is_current and repair.get("status") == "stale_base":
            raise ValidationError("repair marked stale_base still targets the active Current Cover")
        if not base_is_current and repair.get("status") != "stale_base":
            raise ValidationError("repair targeting an older Current Cover must be stale_base")
        guide_source = repair.get("guide_source")
        if not isinstance(guide_source, dict):
            raise ValidationError("repair guide source must be an object")
        source_kind = guide_source.get("source_kind")
        if source_kind not in GUIDE_SOURCE_KINDS:
            raise ValidationError("repair guide source kind is invalid")
        if source_kind == "original_vocal" and guide_source.get("track_role") != "original_vocal":
            raise ValidationError("Original Vocal guide must reference the original_vocal track")
        if source_kind == "current_cover_self_donor":
            if repair.get("strategy") != "self_donor_micro_repair":
                raise ValidationError("Current Cover self-donor guide requires the self-donor strategy")
            if guide_source.get("track_role") != "current_cover":
                raise ValidationError("Current Cover self-donor guide must reference current_cover")
        provider_id = guide_source.get("provider_id")
        if provider_id is not None and not isinstance(provider_id, str):
            raise ValidationError("guide source provider_id must be a string or null")
        if not isinstance(guide_source.get("confirmed"), bool):
            raise ValidationError("guide source confirmation must be boolean")
        source_artifact_id = guide_source.get("source_artifact_id")
        source_artifact_sha256 = guide_source.get("source_artifact_sha256")
        if (source_artifact_id is None) != (source_artifact_sha256 is None):
            raise ValidationError("repair Guide input artifact ID and hash must be frozen together")
        if source_artifact_id is not None:
            if source_artifact_id not in artifact_ids:
                raise ValidationError("repair Guide input references an unknown artifact")
            if artifacts[source_artifact_id]["blob_sha256"] != source_artifact_sha256:
                raise ValidationError("repair Guide input hash does not match its artifact")
            source_audio = artifacts[source_artifact_id]["audio"]
            if (
                source_audio["channels"] != 1
                or source_audio["sample_rate"] != project["canonical_sample_rate"]
            ):
                raise ValidationError("repair Guide input must use canonical mono audio")
        if source_kind == "current_cover_self_donor" and (
            source_artifact_id != base_id
            or source_artifact_sha256 != repair.get("base_current_cover_sha256")
            or guide_source.get("resolved_audio_artifact_id") != base_id
            or not guide_source.get("confirmed")
        ):
            raise ValidationError("self-donor guide must bind the frozen Current Cover base")
        source_time_map = guide_source.get("source_time_map")
        if source_time_map is not None:
            if source_artifact_id is None or not isinstance(source_time_map, dict):
                raise ValidationError("repair Guide input TimeMap requires a source artifact")
            source_knots = source_time_map.get("knots")
            if (
                not isinstance(source_knots, list)
                or len(source_knots) < 2
                or source_time_map.get("interpolation") != "linear_monotonic"
                or source_time_map.get("extrapolation") != "forbidden"
            ):
                raise ValidationError("repair Guide input TimeMap policy is invalid")
            previous_project = -1
            previous_artifact = -1
            source_sample_count = artifacts[source_artifact_id]["audio"]["sample_count"]
            for knot in source_knots:
                project_sample = knot.get("project_sample") if isinstance(knot, dict) else None
                artifact_sample = knot.get("artifact_sample") if isinstance(knot, dict) else None
                if (
                    not isinstance(project_sample, int)
                    or isinstance(project_sample, bool)
                    or not isinstance(artifact_sample, int)
                    or isinstance(artifact_sample, bool)
                    or project_sample <= previous_project
                    or artifact_sample <= previous_artifact
                    or project_sample > frozen_timeline_end
                    or artifact_sample > source_sample_count
                ):
                    raise ValidationError("repair Guide input TimeMap exceeds its timeline or artifact")
                previous_project = project_sample
                previous_artifact = artifact_sample
            if (
                source_knots[0]["project_sample"] > spans.render_span.start_sample
                or source_knots[-1]["project_sample"] < spans.render_span.end_sample
            ):
                raise ValidationError("repair Guide input TimeMap must cover render_span")
        if not isinstance(guide_source.get("expected_content"), dict):
            raise ValidationError("repair Guide expected content must be an object")
        target_duration = guide_source.get("target_duration_samples")
        if (
            not isinstance(target_duration, int)
            or isinstance(target_duration, bool)
            or target_duration != spans.render_span.length
        ):
            raise ValidationError("repair Guide target duration must equal render_span length")
        if guide_source.get("alignment_policy") not in {
            "project_timeline_locked",
            "provider_generated_to_render_span",
        }:
            raise ValidationError("repair Guide alignment policy is invalid")
        resolved_audio_id = guide_source.get("resolved_audio_artifact_id")
        if resolved_audio_id is not None and resolved_audio_id not in artifact_ids:
            raise ValidationError("repair resolved Guide audio references an unknown artifact")
        guide_record_id = guide_source.get("guide_artifact_id")
        if guide_record_id is not None and guide_record_id not in guide_artifact_ids:
            raise ValidationError("repair guide source references an unknown Guide Artifact")
        if guide_record_id is not None:
            guide_record = guide_artifact_by_id[guide_record_id]
            if guide_record.get("target_repair_id") != repair_id:
                raise ValidationError("Guide Artifact targets a different Repair")
            if guide_record.get("source_kind") != source_kind:
                raise ValidationError("Guide Artifact source kind does not match the Repair")
            if guide_record.get("target_repair_revision_sha256") != repair_revision_sha256(repair):
                raise ValidationError("active Guide selection targets a stale Repair revision")
            if resolved_audio_id != guide_record.get("audio_artifact_id"):
                raise ValidationError("Repair Guide Source audio does not match its Guide Artifact")
            if not guide_record.get("user_confirmed") or not guide_source.get("confirmed"):
                raise ValidationError("a selected Guide Artifact must be user-confirmed")
        if spans.render_span.end_sample > frozen_timeline_end:
            raise ValidationError("repair render_span exceeds its frozen base timeline")

    for guide in guide_artifacts:
        target = repair_by_id.get(guide["target_repair_id"])
        if target is None:
            raise ValidationError("guide artifact targets an unknown Repair")
        if guide["target_repair_revision_sha256"] == repair_revision_sha256(target):
            if guide["target_base_current_cover_artifact_id"] != target["base_current_cover_artifact_id"]:
                raise ValidationError("guide artifact target base does not match its current Repair revision")
            if guide["target_base_current_cover_sha256"] != target["base_current_cover_sha256"]:
                raise ValidationError("guide artifact target base hash does not match its current Repair revision")
            if SampleSpan.from_dict(guide["target_render_span"]) != RepairSpans.from_dict(
                target["spans"]
            ).render_span:
                raise ValidationError("guide artifact render span does not match its current Repair revision")

    expected_regions = build_composite_regions(repairs)
    if project.get("composite_repair_regions") != expected_regions:
        raise ValidationError("composite repair regions are not synchronized with repairs")

    candidates = project.get("candidates", [])
    if not isinstance(candidates, list):
        raise ValidationError("candidates must be an array")
    candidate_ids: set[str] = set()
    candidate_by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValidationError("candidate must be an object")
        candidate_id = candidate.get("candidate_id")
        if not candidate_id or candidate_id in candidate_ids:
            raise ValidationError("candidate IDs must be present and unique")
        candidate_ids.add(candidate_id)
        candidate_by_id[candidate_id] = candidate
        artifact_id = candidate.get("artifact_id")
        if artifact_id not in artifact_ids:
            raise ValidationError("candidate references an unknown artifact")
        repair_id = candidate.get("repair_id")
        if repair_id not in repair_by_id:
            raise ValidationError("candidate references an unknown repair")
        repair = repair_by_id[repair_id]
        candidate_revision = candidate.get("repair_revision_sha256")
        if not isinstance(candidate_revision, str) or not _SHA256_PATTERN.fullmatch(candidate_revision):
            raise ValidationError("candidate must freeze a valid Repair revision hash")
        candidate_base_id = candidate.get("base_current_cover_artifact_id")
        if candidate_base_id not in artifact_ids:
            raise ValidationError("candidate base artifact is not frozen in the artifact catalog")
        candidate_base = artifacts[candidate_base_id]
        if candidate.get("base_current_cover_sha256") != candidate_base["blob_sha256"]:
            raise ValidationError("candidate base hash does not match its frozen artifact")
        if (
            candidate_base["audio"]["channels"] != 1
            or candidate_base["audio"]["sample_rate"] != project["canonical_sample_rate"]
        ):
            raise ValidationError("candidate base artifact must use canonical mono audio")
        targets_current_intent = candidate_revision == repair_revision_sha256(repair)
        candidate_span = SampleSpan.from_dict(candidate.get("render_span"), field="candidate render_span")
        if candidate_span.end_sample > candidate_base["audio"]["sample_count"]:
            raise ValidationError("candidate render_span exceeds its frozen base timeline")
        candidate_guide_record_id = candidate.get("guide_artifact_id")
        if candidate_guide_record_id is not None and candidate_guide_record_id not in guide_artifact_ids:
            raise ValidationError("candidate references an unknown Guide Artifact")
        if candidate_guide_record_id is not None:
            candidate_guide = guide_artifact_by_id[candidate_guide_record_id]
            if candidate_guide.get("target_repair_id") != repair_id:
                raise ValidationError("candidate Guide Artifact targets a different Repair")
            if candidate.get("guide_source_artifact_id") != candidate_guide.get("audio_artifact_id"):
                raise ValidationError("candidate Guide Source audio does not match its Guide Artifact")
            if candidate_guide.get("target_repair_revision_sha256") != candidate_revision:
                raise ValidationError("candidate uses a Guide Artifact from another Repair revision")
            if candidate_guide.get("target_base_current_cover_artifact_id") != candidate_base_id:
                raise ValidationError("candidate and Guide Artifact freeze different base artifacts")
            if (
                candidate_guide.get("target_base_current_cover_sha256")
                != candidate.get("base_current_cover_sha256")
            ):
                raise ValidationError("candidate and Guide Artifact freeze different base hashes")
            if SampleSpan.from_dict(candidate_guide.get("target_render_span")) != candidate_span:
                raise ValidationError("candidate and Guide Artifact freeze different render spans")
        candidate_guide_audio_id = candidate.get("guide_source_artifact_id")
        if candidate_guide_audio_id is not None and candidate_guide_audio_id not in artifact_ids:
            raise ValidationError("candidate references unknown resolved Guide audio")
        if targets_current_intent:
            if candidate_base_id != repair.get("base_current_cover_artifact_id"):
                raise ValidationError("candidate base artifact does not match repair")
            if candidate.get("base_current_cover_sha256") != repair.get("base_current_cover_sha256"):
                raise ValidationError("candidate base hash does not match repair")
            if candidate_guide_audio_id != repair["guide_source"].get("resolved_audio_artifact_id"):
                raise ValidationError("candidate resolved Guide audio does not match the Repair revision")
            repair_span = RepairSpans.from_dict(repair["spans"]).render_span
            if candidate_span != repair_span:
                raise ValidationError("candidate render_span must match repair render_span")
        candidate_artifact = artifacts[artifact_id]
        if (
            candidate_artifact["audio"]["channels"] != 1
            or candidate_artifact["audio"]["sample_rate"] != project["canonical_sample_rate"]
            or candidate_artifact["audio"]["sample_count"] != candidate_span.length
        ):
            raise ValidationError("candidate artifact does not match its render span and project format")
        expected_time_map = {
            "knots": [
                {"project_sample": candidate_span.start_sample, "artifact_sample": 0},
                {"project_sample": candidate_span.end_sample, "artifact_sample": candidate_span.length},
            ],
            "interpolation": "linear_monotonic",
            "extrapolation": "forbidden",
        }
        if candidate.get("composition_time_map") != expected_time_map:
            raise ValidationError("Phase 1 candidate composition time map must be explicit identity alignment")

    rejections = project.get("candidate_rejections", [])
    if not isinstance(rejections, list):
        raise ValidationError("candidate_rejections must be an array")
    rejected_candidate_ids: set[str] = set()
    for rejection in rejections:
        if (not isinstance(rejection, dict)
                or set(rejection) != {"candidate_id", "created_at"}):
            raise ValidationError("candidate rejection must contain candidate_id and created_at")
        candidate_id = rejection["candidate_id"]
        if candidate_id not in candidate_by_id:
            raise ValidationError("candidate rejection references an unknown candidate")
        if candidate_id in rejected_candidate_ids:
            raise ValidationError("candidate may be rejected only once")
        if not isinstance(rejection["created_at"], str) or not rejection["created_at"]:
            raise ValidationError("candidate rejection requires created_at")
        rejected_candidate_ids.add(candidate_id)

    evaluated_candidate_ids, quality_decision_by_id = _validate_quality_state(
        project.get("quality"),
        candidate_by_id,
        artifacts,
    )
    quality_repairs = {
        candidate_by_id[candidate_id]["repair_id"]
        for candidate_id in evaluated_candidate_ids
    }

    adoptions = project.get("adoptions", [])
    if not isinstance(adoptions, list):
        raise ValidationError("adoptions must be an array")
    adopted_repairs: set[str] = set()
    for adoption in adoptions:
        if not isinstance(adoption, dict):
            raise ValidationError("adoption must be an object")
        if adoption.get("composition_policy") not in {
            "single_candidate_blend_phase_1", MARGIN_OVERLAP_POLICY,
        }:
            raise ValidationError("unknown adoption composition policy")
        repair_id = adoption.get("repair_id")
        candidate_id = adoption.get("candidate_id")
        if candidate_id not in candidate_by_id:
            raise ValidationError("adoption references an unknown candidate")
        if candidate_id in rejected_candidate_ids:
            raise ValidationError("rejected candidate cannot be adopted")
        if candidate_by_id[candidate_id]["repair_id"] != repair_id:
            raise ValidationError("adoption repair_id does not match its candidate")
        repair = repair_by_id.get(repair_id)
        candidate = candidate_by_id[candidate_id]
        if repair is None or repair.get("status") == "stale_base":
            raise ValidationError("adoption targets an inactive Repair")
        if candidate.get("repair_revision_sha256") != repair_revision_sha256(repair):
            raise ValidationError("adoption targets a stale Candidate")
        if current_track is None or repair.get("base_current_cover_artifact_id") != current_track.get(
            "canonical_artifact_id"
        ):
            raise ValidationError("adoption does not target the active Current Cover")
        if repair_id in adopted_repairs:
            raise ValidationError("a repair may have only one active adoption")
        quality_decision_id = adoption.get("quality_decision_id")
        if repair_id in quality_repairs:
            if (
                not isinstance(quality_decision_id, str)
                or quality_decision_by_id.get(quality_decision_id) != candidate_id
            ):
                raise ValidationError(
                    "quality-evaluated Repair adoption requires its matching finalized decision"
                )
        elif quality_decision_id is not None:
            raise ValidationError("adoption references a quality decision before evaluation")
        adopted_repairs.add(repair_id)
    for region in expected_regions:
        members = [item for item in adoptions if item["repair_id"] in region["repair_ids"]]
        if len(members) > 1:
            # Region membership stays blend-based. Explicit resolution permits only
            # distinct semantic targets; the unchanged simultaneous composer mixes margins.
            if any(item["composition_policy"] != MARGIN_OVERLAP_POLICY for item in members):
                raise ValidationError("Phase 1 requires explicit Composite resolution before multiple adoptions")
            spans = [RepairSpans.from_dict(repair_by_id[item["repair_id"]]["spans"]).semantic_span
                     for item in members]
            if any(left.overlaps(right) for index, left in enumerate(spans) for right in spans[index + 1:]):
                raise ValidationError("explicit margin resolution cannot overlap semantic targets")

    clips = project.get("clips", [])
    if not isinstance(clips, list):
        raise ValidationError("clips must be an array")
    for clip in clips:
        if not isinstance(clip, dict) or clip.get("artifact_id") not in artifact_ids:
            raise ValidationError("clip references an unknown artifact")
        span = SampleSpan.from_dict(clip.get("project_span"), field="clip project_span")
        clip_audio = artifacts[clip["artifact_id"]]["audio"]
        if (
            clip_audio["channels"] != 1
            or clip_audio["sample_rate"] != project["canonical_sample_rate"]
            or clip_audio["sample_count"] != span.length
        ):
            raise ValidationError("clip artifact does not match its frozen project span")
