"""Application-level Phase 2-C Candidate evaluation workflow.

The service composes existing render-span Candidate artifacts against their
frozen Current Cover base, evaluates the resulting full PCM timeline, and
appends immutable evidence to ProjectStore.  It neither generates audio nor
imports a model runtime.
"""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Iterable

from .audio import AdoptedCandidate, PCM16Audio, compose_candidates, sine_fixture
from .artifacts import ArtifactStore
from .domain import (
    RepairSpans,
    SampleSpan,
    new_id,
    quality_payload_sha256,
    repair_revision_sha256,
    resolve_frozen_guide_render_span,
    utc_now,
)
from .errors import ConflictError, NotFoundError, ValidationError
from .evaluators import (
    EvaluationContext,
    PHASE2D_EVALUATOR_REGISTRY,
    SELF_DONOR_EVALUATOR_REGISTRY,
)
from .project_store import ProjectStore
from .quality import (
    BenchmarkSplit,
    CandidateQualityPipeline,
    CandidateType,
    CorruptionFamily,
    CorruptionRecipe,
    GateDecision,
    GateKind,
    GateStatus,
    HumanReview,
    HumanReviewStatus,
    LifecycleDecision,
    PipelineResult,
    PipelineStageName,
    PipelineStageResult,
    PipelineStageStatus,
    RecipeParameter,
    SyntheticBenchmarkCase,
    WeightProfile,
    WeightProfileStatus,
    build_no_op_evidence,
    decide_candidate,
    execute_synthetic_case,
    pcm_sha256,
    rank_candidates_experimental,
    DEFAULT_CORRUPTION_EXECUTORS,
)
from .quality_serialization import (
    candidate_quality_report_from_dict,
    human_review_from_dict,
    ranking_result_from_dict,
)
from .qualification import PHASE2E_QUALIFICATION_REGISTRY
from .self_donor import SelfDonorSpanPlan


QUALITY_WORKFLOW_SCHEMA_VERSION = "vocal-repairer.quality-workflow/1.0"
QUALITY_BENCHMARK_SCHEMA_VERSION = "vocal-repairer.quality-benchmark-run/1.0"
PIPELINE_VERSION = "vocal-repairer.phase2d.pipeline/1"
EVALUATOR_VERSION = "vocal-repairer.phase2d.safe-evaluators/1"
THRESHOLD_PROFILE_VERSION = "phase2d-uncalibrated/1"
RANKING_VERSION = "vocal-repairer.gated-weighted/1"
WEIGHT_PROFILE_VERSION = "phase2c-experimental-empty/1"
COMPOSER_VERSION = "vocal-repairer.compose-candidates/1"
HUMAN_REVIEW_PROTOCOL_VERSION = "vocal-repairer.human-review/1.0"


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest().upper()


def _stable_execution_id(candidate: dict[str, Any]) -> str:
    producer = candidate.get("producer", {})
    for key in ("execution_id", "job_id"):
        value = producer.get(key) if isinstance(producer, dict) else None
        if isinstance(value, str) and value:
            return value
    digest = sha256(candidate["candidate_id"].encode("utf-8")).hexdigest()[:32]
    return f"execution_{digest}"


def _envelope(
    collection: str,
    payload: dict[str, Any],
    *,
    created_at: str,
    record_id: str | None = None,
) -> dict[str, Any]:
    record_types = {
        "evaluations": "EVALUATION",
        "rankings": "RANKING",
        "human_reviews": "HUMAN_REVIEW",
        "decisions": "DECISION",
        "benchmark_runs": "BENCHMARK_RUN",
    }
    prefixes = {
        "evaluations": "evaluation",
        "rankings": "rankingrecord",
        "human_reviews": "reviewrecord",
        "decisions": "decision",
        "benchmark_runs": "benchmarkrecord",
    }
    if collection not in record_types:
        raise ValidationError("unknown quality record collection")
    return {
        "record_id": record_id or new_id(prefixes[collection]),
        "record_type": record_types[collection],
        "payload": payload,
        "record_sha256": quality_payload_sha256(payload),
        "created_at": created_at,
        "finalized": True,
    }


def _find_request_record(
    records: Iterable[dict[str, Any]], request_sha256: str
) -> dict[str, Any] | None:
    return next(
        (
            record
            for record in records
            if record.get("payload", {}).get("request_sha256") == request_sha256
        ),
        None,
    )


def _candidate_report(record: dict[str, Any]):
    payload = record["payload"]
    report = payload.get("candidate_report")
    if not isinstance(report, dict):
        pipeline = payload.get("pipeline_result")
        report = pipeline.get("candidate_report") if isinstance(pipeline, dict) else None
    if not isinstance(report, dict):
        raise ValidationError("persisted evaluation has no CandidateQualityReport")
    return candidate_quality_report_from_dict(report)


def _future_evaluator_inventory(*, self_donor: bool = False) -> list[dict[str, object]]:
    registry = SELF_DONOR_EVALUATOR_REGISTRY if self_donor else PHASE2D_EVALUATOR_REGISTRY
    return [descriptor.to_dict() for descriptor in registry.descriptors]


def _qualification_profile_sha256() -> str:
    return PHASE2E_QUALIFICATION_REGISTRY.registry_sha256


def _pass_gate(
    gate_id: str,
    reason: str,
    *,
    evidence_artifact_ids: tuple[str, ...],
    input_hash: str,
    output_hash: str,
) -> GateDecision:
    return GateDecision(
        gate_id,
        GateKind.HARD,
        GateStatus.PASS,
        reason,
        evidence_artifact_ids,
        None,
        "vocal-repairer.phase2c.host",
        EVALUATOR_VERSION,
        input_hash,
        output_hash,
    )


def _no_op_pipeline(report, created_at: str) -> PipelineResult:
    return PipelineResult(
        PIPELINE_VERSION,
        report,
        (
            PipelineStageResult(PipelineStageName.TECHNICAL_PREFLIGHT, PipelineStageStatus.PASS, (), ()),
            PipelineStageResult(PipelineStageName.HARD_GATES, PipelineStageStatus.PASS, (), ()),
            PipelineStageResult(PipelineStageName.CHEAP_METRICS, PipelineStageStatus.SKIPPED, (), ("NO_METRICS_SUPPLIED",)),
            PipelineStageResult(PipelineStageName.MID_METRICS, PipelineStageStatus.SKIPPED, (), ("NO_METRICS_SUPPLIED",)),
            PipelineStageResult(PipelineStageName.EXPENSIVE_METRICS, PipelineStageStatus.SKIPPED, (), ("NO_METRICS_SUPPLIED",)),
            PipelineStageResult(PipelineStageName.RANKING, PipelineStageStatus.DEFERRED, (), ("BATCH_RANKING_REQUIRED",)),
        ),
        True,
        False,
        created_at,
    )


class CandidateEvaluationWorkflowService:
    """Thin orchestrator over existing Candidate, quality, and ProjectStore APIs."""

    def __init__(self, store: ProjectStore) -> None:
        self.store = store
        self.pipeline = CandidateQualityPipeline(
            pipeline_version=PIPELINE_VERSION,
            evaluator_version=EVALUATOR_VERSION,
        )

    def _current_repair(self, project: dict[str, Any], repair_id: str) -> dict[str, Any]:
        repair = next(
            (item for item in project.get("repairs", []) if item.get("repair_id") == repair_id),
            None,
        )
        if repair is None:
            raise NotFoundError("Repair Region does not exist")
        if repair.get("status") == "stale_base":
            raise ConflictError("Repair Region targets an older Current Cover")
        track = project.get("tracks", {}).get("current_cover")
        if not isinstance(track, dict):
            raise NotFoundError("Current Cover has not been loaded")
        base_id = track["canonical_artifact_id"]
        base = project["artifacts"][base_id]
        if (
            repair.get("base_current_cover_artifact_id") != base_id
            or repair.get("base_current_cover_sha256") != base["blob_sha256"]
        ):
            raise ConflictError("Repair Region base evidence is stale")
        return repair

    def _aligned_guide_target(
        self, project_id: str, project: dict[str, Any], repair: dict[str, Any]
    ) -> tuple[str, PCM16Audio, SampleSpan] | None:
        """Bind translated Quality input to the Repair's immutable Guide, not the current track."""
        source = repair["guide_source"]
        source_map = source.get("source_time_map")
        if source.get("source_kind") != "original_vocal" or source_map is None:
            return None
        artifact_id = source.get("resolved_audio_artifact_id")
        artifact = project["artifacts"].get(artifact_id)
        if (artifact is None or source.get("source_artifact_id") != artifact_id
                or source.get("source_artifact_sha256") != artifact["blob_sha256"]):
            raise ConflictError("Frozen Quality Guide artifact is missing or changed")
        guide_span = resolve_frozen_guide_render_span(repair, artifact["audio"]["sample_count"])
        if guide_span == RepairSpans.from_dict(repair["spans"]).render_span:
            return None
        audio = ArtifactStore(self.store.projects_root / project_id).read_audio(artifact)
        if audio.sample_rate != project["canonical_sample_rate"] or audio.channels != 1:
            raise ConflictError("Frozen Quality Guide is not canonical mono PCM")
        span = resolve_frozen_guide_render_span(repair, audio.frame_count)
        return artifact_id, audio, span

    def _ensure_no_op(self, project_id: str, repair_id: str, project: dict[str, Any]) -> str:
        revision = repair_revision_sha256(self._current_repair(project, repair_id))
        existing = next(
            (
                item
                for item in project.get("candidates", [])
                if item.get("repair_id") == repair_id
                and item.get("repair_revision_sha256") == revision
                and item.get("producer", {}).get("kind") == "no_op"
            ),
            None,
        )
        if existing is not None:
            return existing["candidate_id"]
        return self.store.publish_no_op_candidate(
            project_id,
            repair_id,
            evaluator_version=EVALUATOR_VERSION,
            threshold_profile_version=THRESHOLD_PROFILE_VERSION,
        )

    def _assert_evaluations_current(
        self,
        project_id: str,
        project: dict[str, Any],
        evaluation_records: list[dict[str, Any]],
    ) -> None:
        """Reject review/adoption when target or qualification inputs changed."""

        current_profile_sha256 = _qualification_profile_sha256()
        original_track = project.get("tracks", {}).get("original_vocal")
        current_target_id = None
        current_target_artifact_sha256 = None
        current_target_pcm_sha256 = None
        if isinstance(original_track, dict):
            candidate_id = original_track.get("canonical_artifact_id")
            if isinstance(candidate_id, str):
                current_target_id = candidate_id
                current_target_artifact_sha256 = project["artifacts"][candidate_id]["blob_sha256"]
                current_target_pcm_sha256 = pcm_sha256(self.store.track_audio(project_id, "original_vocal"))

        for record in evaluation_records:
            payload = record.get("payload", {})
            repair = next(
                (
                    item
                    for item in project.get("repairs", [])
                    if item.get("repair_id") == payload.get("repair_id")
                ),
                None,
            )
            self_donor = isinstance(repair, dict) and repair.get("strategy") == "self_donor_micro_repair"
            current_inventory = _future_evaluator_inventory(self_donor=self_donor)
            current_inventory_sha256 = _canonical_sha256(current_inventory)
            bindings = payload.get("evaluator_input_bindings")
            if not isinstance(bindings, dict):
                raise ConflictError("quality evidence predates current evaluator bindings; re-evaluate")
            if (
                bindings.get("evaluator_inventory_sha256") != current_inventory_sha256
                or bindings.get("qualification_profile_sha256") != current_profile_sha256
                or payload.get("evaluator_inventory") != current_inventory
            ):
                raise ConflictError("quality evaluator or qualification profile changed; re-evaluate")
            is_no_op = payload.get("candidate_type") == CandidateType.NO_OP.value
            if is_no_op:
                expected_target = (None, None, None, "NONE")
            elif self_donor:
                base_id = repair.get("base_current_cover_artifact_id")
                base_artifact = project["artifacts"].get(base_id, {})
                expected_target = (
                    base_id,
                    base_artifact.get("blob_sha256"),
                    pcm_sha256(self.store.track_audio(project_id, "current_cover")),
                    "CURRENT_CORRUPTED_F0_PRESERVATION_REFERENCE",
                )
            else:
                aligned = self._aligned_guide_target(project_id, project, repair) if repair else None
                if aligned is not None:
                    frozen_id, frozen_audio, _ = aligned
                    expected_target = (
                        frozen_id,
                        project["artifacts"][frozen_id]["blob_sha256"],
                        pcm_sha256(frozen_audio),
                        "ORIGINAL_VOCAL_TARGET",
                    )
                else:
                    expected_target = (
                        current_target_id,
                        current_target_artifact_sha256,
                        current_target_pcm_sha256,
                        "ORIGINAL_VOCAL_TARGET" if current_target_id is not None else "NONE",
                    )
            observed_target = (
                bindings.get("target_artifact_id"),
                bindings.get("target_artifact_sha256"),
                bindings.get("target_pcm_sha256"),
                bindings.get(
                    "target_role",
                    "ORIGINAL_VOCAL_TARGET"
                    if bindings.get("target_artifact_id") is not None
                    else "NONE",
                ),
            )
            if observed_target != expected_target:
                raise ConflictError("quality target evidence changed; re-evaluate before review")

    def _evaluate_candidate(
        self,
        project_id: str,
        project: dict[str, Any],
        repair: dict[str, Any],
        candidate: dict[str, Any],
        *,
        created_at: str,
    ) -> tuple[dict[str, Any], object]:
        spans = RepairSpans.from_dict(repair["spans"])
        base_id = candidate["base_current_cover_artifact_id"]
        base_artifact = project["artifacts"][base_id]
        candidate_artifact = project["artifacts"][candidate["artifact_id"]]
        if (
            candidate.get("repair_revision_sha256") != repair_revision_sha256(repair)
            or candidate.get("base_current_cover_sha256") != base_artifact["blob_sha256"]
            or SampleSpan.from_dict(candidate["render_span"]) != spans.render_span
        ):
            raise ConflictError("Candidate evidence is stale or mismatched")
        source = self.store.track_audio(project_id, "current_cover")
        clip = self.store.candidate_audio(project_id, candidate["candidate_id"])
        execution_id = _stable_execution_id(candidate)
        is_no_op = candidate.get("producer", {}).get("kind") == "no_op"
        self_donor = repair.get("strategy") == "self_donor_micro_repair"
        evaluator_registry = (
            SELF_DONOR_EVALUATOR_REGISTRY if self_donor else PHASE2D_EVALUATOR_REGISTRY
        )
        target = None
        target_artifact_id = None
        target_binding_id = None
        target_binding_audio = None
        target_role = "NONE"
        target_sample_span = None
        if is_no_op:
            no_op, report = build_no_op_evidence(
                source,
                candidate_id=candidate["candidate_id"],
                execution_id=execution_id,
                original_artifact_id=base_id,
                spans=spans,
                evaluator_version=EVALUATOR_VERSION,
                threshold_profile_version=THRESHOLD_PROFILE_VERSION,
                created_at=created_at,
            )
            pipeline_result = _no_op_pipeline(report, created_at)
            no_op_evidence: dict[str, object] | None = no_op.to_dict()
        else:
            preview = compose_candidates(
                source,
                (AdoptedCandidate(candidate["candidate_id"], clip, spans),),
            )
            input_hash = pcm_sha256(source)
            output_hash = pcm_sha256(preview)
            evidence_ids = (base_id, candidate["artifact_id"])
            supplied_host = (
                _pass_gate(
                    "clipping_invalid_pcm",
                    "decoded PCM16 samples are finite and inside the signed 16-bit domain",
                    evidence_artifact_ids=evidence_ids,
                    input_hash=input_hash,
                    output_hash=output_hash,
                ),
                _pass_gate(
                    "stale_mismatched_evidence",
                    "host verified Candidate, Repair revision, base, artifact, and spans in one snapshot",
                    evidence_artifact_ids=evidence_ids,
                    input_hash=input_hash,
                    output_hash=output_hash,
                ),
            )
            span_plan = None
            if self_donor:
                publication = candidate.get("producer", {}).get("publication")
                if not isinstance(publication, dict):
                    raise ConflictError("Self-Donor Candidate has no typed publication evidence")
                span_plan = SelfDonorSpanPlan.from_dict(publication.get("spans"))
                if span_plan.repair_spans != spans:
                    raise ConflictError("Self-Donor evaluator spans differ from the Repair intent")
                target_binding_id = base_id
                target_binding_audio = source
                target_role = "CURRENT_CORRUPTED_F0_PRESERVATION_REFERENCE"
            else:
                aligned = self._aligned_guide_target(project_id, project, repair)
                if aligned is not None:
                    target_artifact_id, target, target_sample_span = aligned
                    target_binding_id = target_artifact_id
                    target_binding_audio = target
                    target_role = "ORIGINAL_VOCAL_TARGET"
                else:
                    original_track = project.get("tracks", {}).get("original_vocal")
                    if isinstance(original_track, dict):
                        target_artifact_id = original_track.get("canonical_artifact_id")
                        if isinstance(target_artifact_id, str):
                            target = self.store.track_audio(project_id, "original_vocal")
                            target_binding_id = target_artifact_id
                            target_binding_audio = target
                            target_role = "ORIGINAL_VOCAL_TARGET"
                        else:
                            target_artifact_id = None
            evaluator_context = EvaluationContext(
                candidate["candidate_id"],
                execution_id,
                base_id,
                candidate["artifact_id"],
                source,
                preview,
                spans,
                THRESHOLD_PROFILE_VERSION,
                candidate.get("repair_revision_sha256"),
                target_artifact_id,
                target,
                target_sample_span=target_sample_span,
                coarse_phone_span=(None if span_plan is None else span_plan.coarse_phone_span),
                acoustic_contamination_span=(None if span_plan is None else span_plan.contamination_span),
                stable_left_anchor=(None if span_plan is None else span_plan.stable_left_anchor),
                stable_right_anchor=(None if span_plan is None else span_plan.stable_right_anchor),
                target_phoneme=None,
                expected_phone_sequence=(),
                phone_set=None,
                created_at=created_at,
            )
            evaluator_results = evaluator_registry.evaluate_all(evaluator_context)
            supplied_evaluator_gates = tuple(
                gate for result in evaluator_results for gate in result.gates
            )
            evaluator_metrics = tuple(
                metric for result in evaluator_results for metric in result.metrics
            )
            evaluator_evidence = tuple(
                result.evidence for result in evaluator_results if result.evidence is not None
            )
            pipeline_result = self.pipeline.evaluate(
                source,
                preview,
                candidate_id=candidate["candidate_id"],
                execution_id=execution_id,
                source_artifact_id=base_id,
                candidate_artifact_id=candidate["artifact_id"],
                spans=spans,
                threshold_profile_version=THRESHOLD_PROFILE_VERSION,
                supplied_gates=supplied_host + supplied_evaluator_gates,
                metrics=evaluator_metrics,
                evaluator_evidence=evaluator_evidence,
                created_at=created_at,
            )
            report = pipeline_result.candidate_report
            no_op_evidence = None

        producer_snapshot_sha256 = _canonical_sha256(candidate.get("producer", {}))
        inventory = _future_evaluator_inventory(self_donor=self_donor)
        target_artifact_sha256 = None
        if target_binding_id is not None:
            target_artifact_sha256 = project["artifacts"][target_binding_id]["blob_sha256"]
        evaluator_input_bindings = {
            "target_artifact_id": target_binding_id,
            "target_artifact_sha256": target_artifact_sha256,
            "target_pcm_sha256": None if target_binding_audio is None else pcm_sha256(target_binding_audio),
            "evaluator_inventory_sha256": _canonical_sha256(inventory),
            "qualification_profile_sha256": _qualification_profile_sha256(),
        }
        if self_donor:
            evaluator_input_bindings.update(
                {
                    "target_role": target_role,
                    "clean_target_audio": "NOT_PROVIDED",
                }
            )
        request = {
            "schema_version": QUALITY_WORKFLOW_SCHEMA_VERSION,
            "candidate_id": candidate["candidate_id"],
            "repair_id": repair["repair_id"],
            "repair_revision_sha256": candidate["repair_revision_sha256"],
            "base_current_cover_artifact_id": base_id,
            "base_current_cover_sha256": base_artifact["blob_sha256"],
            "candidate_artifact_id": candidate["artifact_id"],
            "candidate_artifact_sha256": candidate_artifact["blob_sha256"],
            "producer_snapshot_sha256": producer_snapshot_sha256,
            "composition_version": COMPOSER_VERSION,
            "spans": spans.to_dict(),
            "pipeline_version": PIPELINE_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "threshold_profile_version": THRESHOLD_PROFILE_VERSION,
            "evaluator_input_bindings": evaluator_input_bindings,
        }
        request_sha256 = _canonical_sha256(request)
        payload = {
            **request,
            "evaluation_id": new_id("evaluationrun"),
            "request_sha256": request_sha256,
            "execution_id": execution_id,
            "candidate_type": report.candidate_type.value,
            "candidate_report": report.to_dict(),
            "pipeline_result": pipeline_result.to_dict(),
            "no_op_evidence": no_op_evidence,
            "full_input_pcm_sha256": report.input_hash,
            "full_output_pcm_sha256": report.output_hash,
            "evaluator_inventory": inventory,
            "evaluator_results": (
                [] if is_no_op else [result.to_dict() for result in evaluator_results]
            ),
            "created_at": created_at,
            "finalized": True,
        }
        return _envelope("evaluations", payload, created_at=created_at), report

    def evaluate_repair(self, project_id: str, repair_id: str) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        repair = self._current_repair(project, repair_id)
        self._aligned_guide_target(project_id, project, repair)
        self._ensure_no_op(project_id, repair_id, project)
        project = self.store.get_project(project_id)
        repair = self._current_repair(project, repair_id)
        revision = repair_revision_sha256(repair)
        candidates = [
            item
            for item in project.get("candidates", [])
            if item.get("repair_id") == repair_id
            and item.get("repair_revision_sha256") == revision
            and item.get("base_current_cover_artifact_id")
            == repair["base_current_cover_artifact_id"]
        ]
        if not candidates:
            raise ConflictError("Repair Region has no evaluable Candidates")
        created_at = utc_now()
        new_records: dict[str, list[dict[str, Any]]] = {
            "evaluations": [],
            "rankings": [],
            "human_reviews": [],
            "decisions": [],
        }
        evaluation_records: list[dict[str, Any]] = []
        reports = []
        for candidate in sorted(candidates, key=lambda item: item["candidate_id"]):
            proposed, proposed_report = self._evaluate_candidate(
                project_id,
                project,
                repair,
                candidate,
                created_at=created_at,
            )
            existing = _find_request_record(
                project["quality"]["evaluations"], proposed["payload"]["request_sha256"]
            )
            record = existing or proposed
            report = _candidate_report(record) if existing else proposed_report
            evaluation_records.append(record)
            reports.append(report)
            if existing is None:
                new_records["evaluations"].append(record)

        profile = WeightProfile(
            RANKING_VERSION,
            WEIGHT_PROFILE_VERSION,
            WeightProfileStatus.EXPERIMENTAL,
            (),
        )
        ranking_request = {
            "repair_id": repair_id,
            "repair_revision_sha256": revision,
            "evaluation_record_ids": [record["record_id"] for record in evaluation_records],
            "evaluation_record_sha256s": [record["record_sha256"] for record in evaluation_records],
            "weight_profile": profile.to_dict(),
        }
        ranking_request_sha256 = _canonical_sha256(ranking_request)
        ranking_record = _find_request_record(
            project["quality"]["rankings"], ranking_request_sha256
        )
        if ranking_record is None:
            ranking = rank_candidates_experimental(
                reports,
                profile=profile,
                ranking_id=new_id("ranking"),
                provenance_artifact_ids=tuple(record["record_id"] for record in evaluation_records),
                created_at=created_at,
            )
            ranking_payload = {
                **ranking_request,
                "request_sha256": ranking_request_sha256,
                "ranking": ranking.to_dict(),
                "created_at": created_at,
                "finalized": True,
            }
            ranking_record = _envelope("rankings", ranking_payload, created_at=created_at)
            new_records["rankings"].append(ranking_record)
        else:
            ranking = ranking_result_from_dict(ranking_record["payload"]["ranking"])

        review_record = next(
            (
                record
                for record in project["quality"]["human_reviews"]
                if record.get("payload", {}).get("ranking_record_id") == ranking_record["record_id"]
                and record.get("payload", {}).get("event") == "STARTED"
            ),
            None,
        )
        if review_record is None:
            seed_sha256 = _canonical_sha256(
                {
                    "ranking_record_id": ranking_record["record_id"],
                    "ranking_record_sha256": ranking_record["record_sha256"],
                }
            )
            order = tuple(
                sorted(
                    (entry.candidate_id for entry in ranking.candidates),
                    key=lambda candidate_id: _canonical_sha256(
                        {"seed": seed_sha256, "candidate_id": candidate_id}
                    ),
                )
            )
            labels = tuple((candidate_id, chr(ord("A") + index)) for index, candidate_id in enumerate(order))
            review = HumanReview(
                new_id("review"),
                order,
                None,
                HumanReviewStatus.PENDING,
                None,
                blind_labels=labels,
                randomization_provenance=(
                    ("algorithm", "SHA256_SORT_V1"),
                    ("seed_source", "RANKING_RECORD_ID_AND_SHA256"),
                    ("seed_sha256", seed_sha256),
                ),
                protocol_version=HUMAN_REVIEW_PROTOCOL_VERSION,
                created_at=created_at,
            )
            review_payload = {
                "event": "STARTED",
                "review_id": review.review_id,
                "repair_id": repair_id,
                "repair_revision_sha256": revision,
                "ranking_record_id": ranking_record["record_id"],
                "ranking_record_sha256": ranking_record["record_sha256"],
                "review": review.to_dict(),
                "candidate_order": list(order),
                "request_sha256": _canonical_sha256(
                    {"ranking_record_id": ranking_record["record_id"], "event": "STARTED"}
                ),
                "created_at": created_at,
                "finalized": True,
            }
            review_record = _envelope("human_reviews", review_payload, created_at=created_at)
            new_records["human_reviews"].append(review_record)

        initial_decision = next(
            (
                record
                for record in project["quality"]["decisions"]
                if record.get("payload", {}).get("ranking_record_id") == ranking_record["record_id"]
                and record.get("payload", {}).get("decision_stage") == "PRE_REVIEW_FAIL_CLOSED"
            ),
            None,
        )
        if initial_decision is None:
            lifecycle = decide_candidate(ranking, reports)
            decision_payload = {
                "decision_stage": "PRE_REVIEW_FAIL_CLOSED",
                "repair_id": repair_id,
                "repair_revision_sha256": revision,
                "ranking_record_id": ranking_record["record_id"],
                "ranking_record_sha256": ranking_record["record_sha256"],
                "decision": lifecycle.to_dict(),
                "selected_candidate_id": lifecycle.selected_candidate_id,
                "request_sha256": _canonical_sha256(
                    {
                        "ranking_record_id": ranking_record["record_id"],
                        "decision_stage": "PRE_REVIEW_FAIL_CLOSED",
                    }
                ),
                "created_at": created_at,
                "finalized": True,
            }
            initial_decision = _envelope("decisions", decision_payload, created_at=created_at)
            new_records["decisions"].append(initial_decision)

        # A repeated evaluation must never roll a completed review back to the
        # earlier fail-closed decision.  The completed-review event and its
        # POST_HUMAN_REVIEW decision are immutable records for this exact
        # ranking, so they remain authoritative on an idempotent retry.
        completed_review_record = next(
            (
                record
                for record in reversed(project["quality"]["human_reviews"])
                if record.get("payload", {}).get("review_id")
                == review_record["payload"].get("review_id")
                and record.get("payload", {}).get("event") == "COMPLETED"
                and record.get("payload", {}).get("ranking_record_id")
                == ranking_record["record_id"]
            ),
            None,
        )
        completed_decision = None
        if completed_review_record is not None:
            completed_decision = next(
                (
                    record
                    for record in reversed(project["quality"]["decisions"])
                    if record.get("payload", {}).get("decision_stage")
                    == "POST_HUMAN_REVIEW"
                    and record.get("payload", {}).get("human_review_record_id")
                    == completed_review_record["record_id"]
                    and record.get("payload", {}).get("ranking_record_id")
                    == ranking_record["record_id"]
                ),
                None,
            )
            if completed_decision is None:
                raise ConflictError("completed HumanReview has no finalized lifecycle decision")

        authoritative_decision = completed_decision or initial_decision
        selected_candidate_id = authoritative_decision["payload"]["selected_candidate_id"]

        current_adoption = next(
            (
                item
                for item in project.get("adoptions", [])
                if item.get("repair_id") == repair_id
            ),
            None,
        )
        changed = any(new_records.values())
        if (
            not changed
            and current_adoption is not None
            and current_adoption.get("candidate_id") == selected_candidate_id
            and current_adoption.get("quality_decision_id")
            == authoritative_decision["record_id"]
        ):
            return self.project_view(project_id)
        batch = {collection: records for collection, records in new_records.items() if records}
        if not batch:
            # finalize_quality_selection deliberately requires a non-empty,
            # validated batch.  Re-supplying this identical immutable record is
            # an idempotent authorization check, not a new evidence append.
            batch = {"decisions": [authoritative_decision]}
        self.store.finalize_quality_selection(
            project_id,
            batch,
            selected_candidate_id=selected_candidate_id,
            quality_decision_record_id=authoritative_decision["record_id"],
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )
        return self.project_view(project_id)

    def complete_review(
        self,
        project_id: str,
        review_id: str,
        *,
        selected_candidate_id: str,
        reviewer_id: str = "local_user",
    ) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        started_record = next(
            (
                record
                for record in project["quality"]["human_reviews"]
                if record.get("payload", {}).get("review_id") == review_id
                and record.get("payload", {}).get("event") == "STARTED"
            ),
            None,
        )
        if started_record is None:
            raise NotFoundError("HumanReview does not exist")
        if any(
            record.get("payload", {}).get("review_id") == review_id
            and record.get("payload", {}).get("event") == "COMPLETED"
            for record in project["quality"]["human_reviews"]
        ):
            raise ConflictError("HumanReview is already completed")
        started = human_review_from_dict(started_record["payload"]["review"])
        if selected_candidate_id not in started.candidate_order:
            raise ValidationError("selected Candidate is outside the persisted blind review")
        ranking_record_id = started_record["payload"]["ranking_record_id"]
        ranking_record = next(
            record
            for record in project["quality"]["rankings"]
            if record["record_id"] == ranking_record_id
        )
        ranking = ranking_result_from_dict(ranking_record["payload"]["ranking"])
        evaluation_records = [
            record
            for record in project["quality"]["evaluations"]
            if record["record_id"] in ranking_record["payload"]["evaluation_record_ids"]
        ]
        self._assert_evaluations_current(project_id, project, evaluation_records)
        report_by_id = {
            _candidate_report(record).candidate_id: _candidate_report(record)
            for record in evaluation_records
        }
        reports = tuple(report_by_id[entry.candidate_id] for entry in ranking.candidates)
        completed_at = utc_now()
        completed = HumanReview(
            started.review_id,
            started.candidate_order,
            selected_candidate_id,
            HumanReviewStatus.COMPLETED,
            reviewer_id,
            started.question,
            started.acceptance_policy_status,
            started.schema_version,
            started.blind_labels,
            started.randomization_provenance,
            started.protocol_version,
            started.created_at,
            completed_at,
        )
        try:
            lifecycle = decide_candidate(ranking, reports, human_review=completed)
        except ValidationError as exc:
            raise ConflictError(str(exc)) from exc
        completion_payload = {
            "event": "COMPLETED",
            "review_id": review_id,
            "repair_id": started_record["payload"]["repair_id"],
            "repair_revision_sha256": started_record["payload"]["repair_revision_sha256"],
            "ranking_record_id": ranking_record_id,
            "ranking_record_sha256": ranking_record["record_sha256"],
            "supersedes_record_id": started_record["record_id"],
            "review": completed.to_dict(),
            "candidate_order": list(completed.candidate_order),
            "selected_candidate_id": selected_candidate_id,
            "created_at": completed_at,
            "finalized": True,
        }
        completion_record = _envelope("human_reviews", completion_payload, created_at=completed_at)
        decision_payload = {
            "decision_stage": "POST_HUMAN_REVIEW",
            "repair_id": started_record["payload"]["repair_id"],
            "repair_revision_sha256": started_record["payload"]["repair_revision_sha256"],
            "ranking_record_id": ranking_record_id,
            "ranking_record_sha256": ranking_record["record_sha256"],
            "human_review_record_id": completion_record["record_id"],
            "human_review_record_sha256": completion_record["record_sha256"],
            "decision": lifecycle.to_dict(),
            "selected_candidate_id": lifecycle.selected_candidate_id,
            "created_at": completed_at,
            "finalized": True,
        }
        decision_record = _envelope("decisions", decision_payload, created_at=completed_at)
        self.store.finalize_quality_selection(
            project_id,
            {
                "human_reviews": [completion_record],
                "decisions": [decision_record],
            },
            selected_candidate_id=lifecycle.selected_candidate_id,
            quality_decision_record_id=decision_record["record_id"],
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )
        return self.project_view(project_id)

    def run_burst_noise_smoke(self, project_id: str) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        rate = project["canonical_sample_rate"]
        clean = sine_fixture(sample_rate=rate, seconds=0.05, frequency_hz=220.0, amplitude=4_000)
        span = SampleSpan(clean.frame_count // 3, clean.frame_count // 2)
        recipe = CorruptionRecipe(
            "phase2c-burst-noise-smoke",
            "1",
            CorruptionFamily.BURST_NOISE,
            "vocal-repairer.synthetic.burst-noise",
            "1",
            (
                RecipeParameter("amplitude_pcm16", "192", "pcm16"),
                RecipeParameter("seed", "20260828", "integer"),
            ),
        )
        corrupted, executor = DEFAULT_CORRUPTION_EXECUTORS.execute(clean, span, recipe)
        case = SyntheticBenchmarkCase(
            new_id("case"),
            pcm_sha256(clean),
            pcm_sha256(corrupted),
            recipe,
            "synthetic-control-only",
            span,
            (SampleSpan(0, span.start_sample), SampleSpan(span.end_sample, clean.frame_count)),
            (("source", "deterministic_sine"),),
            "synthetic",
            "synthetic",
            BenchmarkSplit.SMOKE,
        )
        observation = execute_synthetic_case(case, clean)
        created_at = utc_now()
        candidate_id = new_id("candidate")
        execution_id = new_id("execution")
        input_hash = pcm_sha256(clean)
        output_hash = pcm_sha256(corrupted)
        evidence_ids = ("synthetic_clean_pcm", "synthetic_corrupted_pcm")
        pipeline = self.pipeline.evaluate(
            clean,
            corrupted,
            candidate_id=candidate_id,
            execution_id=execution_id,
            source_artifact_id="synthetic_clean_pcm",
            candidate_artifact_id="synthetic_corrupted_pcm",
            spans=RepairSpans(span, SampleSpan(0, clean.frame_count), span),
            threshold_profile_version=THRESHOLD_PROFILE_VERSION,
            supplied_gates=(
                _pass_gate(
                    "clipping_invalid_pcm",
                    "synthetic PCM16 remained inside the signed 16-bit domain",
                    evidence_artifact_ids=evidence_ids,
                    input_hash=input_hash,
                    output_hash=output_hash,
                ),
                _pass_gate(
                    "stale_mismatched_evidence",
                    "deterministic benchmark case and executor hashes were reverified",
                    evidence_artifact_ids=evidence_ids,
                    input_hash=input_hash,
                    output_hash=output_hash,
                ),
            ),
            metrics=(),
            created_at=created_at,
        )
        benchmark_id = new_id("benchmark")
        recipe_dict = case.to_dict()["corruption_recipe"]
        payload = {
            "schema_version": QUALITY_BENCHMARK_SCHEMA_VERSION,
            "benchmark_id": benchmark_id,
            "benchmark_version": "phase2c-burst-noise-smoke/1",
            "fixture_id": "phase2c.synthetic.sine",
            "case_id": case.case_id,
            "clean_hash": case.clean_input_hash,
            "corrupted_hash": observation.generated_output_hash,
            "candidate_hash": pipeline.candidate_report.output_hash,
            "recipe": recipe_dict,
            "executor": {
                "executor_id": executor.executor_id,
                "executor_version": executor.executor_version,
            },
            "observation": observation.to_dict(),
            "candidate_report": pipeline.candidate_report.to_dict(),
            "metric_vector": pipeline.candidate_report.metric_vector.to_dict(),
            "gate_results": pipeline.candidate_report.gate_results.to_dict(),
            "evaluator_inventory": _future_evaluator_inventory(),
            "statistical_claim": "NONE_CASE_COUNT_UNCALIBRATED",
            "status": "COMPLETED",
            "created_at": created_at,
            "finalized": True,
        }
        record = _envelope("benchmark_runs", payload, created_at=created_at)
        self.store.append_quality_record(project_id, "benchmark_runs", record)
        return self.project_view(project_id)

    def quality_state(self, project: dict[str, Any]) -> dict[str, Any]:
        quality = project.get("quality", {})
        latest_evaluation: dict[str, dict[str, Any]] = {}
        for record in quality.get("evaluations", []):
            try:
                report = _candidate_report(record)
            except ValidationError:
                continue
            latest_evaluation[report.candidate_id] = record
        ranking_record_by_repair: dict[str, dict[str, Any]] = {}
        for record in quality.get("rankings", []):
            repair_id = record.get("payload", {}).get("repair_id")
            if isinstance(repair_id, str):
                ranking_record_by_repair[repair_id] = record
        ranking_by_repair = {
            repair_id: ranking_result_from_dict(record["payload"]["ranking"])
            for repair_id, record in ranking_record_by_repair.items()
        }
        ranking_entries_by_repair = {
            repair_id: {item.candidate_id: item for item in ranking.candidates}
            for repair_id, ranking in ranking_by_repair.items()
        }
        summaries: list[dict[str, Any]] = []
        candidate_by_id = {
            candidate["candidate_id"]: candidate for candidate in project.get("candidates", [])
        }
        for candidate_id, record in latest_evaluation.items():
            report = _candidate_report(record)
            candidate = candidate_by_id.get(candidate_id, {})
            hard_failures = [
                gate.gate_id
                for gate in report.gate_results.gates
                if gate.kind is GateKind.HARD and gate.status is GateStatus.FAIL
            ]
            incomplete = [
                gate.gate_id
                for gate in report.gate_results.gates
                if gate.kind is GateKind.HARD and gate.status is GateStatus.NOT_EVALUATED
            ]
            ranked = ranking_entries_by_repair.get(candidate.get("repair_id"), {}).get(candidate_id)
            summaries.append(
                {
                    "candidate_id": candidate_id,
                    "repair_id": candidate.get("repair_id"),
                    "candidate_type": report.candidate_type.value,
                    "producer_kind": candidate.get("producer", {}).get("kind", "unknown"),
                    "quality_status": report.ranking_status.value,
                    "hard_gate_failures": hard_failures,
                    "evidence_incomplete": incomplete,
                    "locality_status": "PASS" if report.locality_report.outside_sample_equal else "FAIL",
                    "outside_sample_equal": report.locality_report.outside_sample_equal,
                    "max_abs_error_outside": report.locality_report.max_abs_error_outside,
                    "rms_error_outside": report.locality_report.rms_error_outside,
                    "metrics": [
                        {"name": metric.name, "value": metric.value, "unit": metric.unit}
                        for metric in report.metric_vector.metrics
                    ],
                    "evaluator_evidence": [
                        {
                            "evaluator_id": evidence.evaluator_id,
                            "evaluator_version": evidence.evaluator_version,
                            "status": evidence.status.value,
                            "calibration_status": evidence.calibration_status.value,
                            "unavailable_reason": evidence.unavailable_reason,
                            "evidence_hash": evidence.evidence_hash,
                        }
                        for evidence in report.evaluator_evidence
                    ],
                    "selection_eligible": bool(ranked and ranked.ranking_eligible),
                }
            )
        ranking_view_by_repair: dict[str, dict[str, Any]] = {}
        for repair_id, ranking in ranking_by_repair.items():
            ranking_record = ranking_record_by_repair[repair_id]
            ranking_view_by_repair[repair_id] = {
                "ranking_id": ranking.ranking_id,
                "ranking_record_id": ranking_record["record_id"],
                "repair_id": repair_id,
                "weight_profile_status": ranking.weight_profile_status.value,
                "human_review_status": ranking.human_review_status.value,
                "no_op_candidate_id": ranking.no_op_candidate_id,
                "candidates": [
                    {"position": index + 1, **entry.to_dict()}
                    for index, entry in enumerate(ranking.candidates)
                ],
            }

        review_view_by_repair: dict[str, dict[str, Any]] = {}
        for review_record in quality.get("human_reviews", []):
            repair_id = review_record.get("payload", {}).get("repair_id")
            if not isinstance(repair_id, str):
                continue
            review = human_review_from_dict(review_record["payload"]["review"])
            review_view_by_repair[repair_id] = {
                **review.to_dict(),
                "review_record_id": review_record["record_id"],
                "repair_id": repair_id,
            }

        decision_view_by_repair: dict[str, dict[str, Any]] = {}
        for decision_record in quality.get("decisions", []):
            repair_id = decision_record.get("payload", {}).get("repair_id")
            if not isinstance(repair_id, str):
                continue
            decision = decision_record["payload"]["decision"]
            decision_view_by_repair[repair_id] = {
                **decision,
                "decision_record_id": decision_record["record_id"],
                "repair_id": repair_id,
            }

        workflow_repair_ids = sorted(
            set(ranking_view_by_repair)
            | set(review_view_by_repair)
            | set(decision_view_by_repair)
        )
        repair_workflows = [
            {
                "repair_id": repair_id,
                "latest_ranking": ranking_view_by_repair.get(repair_id),
                "latest_review": review_view_by_repair.get(repair_id),
                "latest_decision": decision_view_by_repair.get(repair_id),
            }
            for repair_id in workflow_repair_ids
        ]
        latest_ranking_record = (
            quality.get("rankings", [])[-1] if quality.get("rankings") else None
        )
        latest_review_record = (
            quality.get("human_reviews", [])[-1]
            if quality.get("human_reviews")
            else None
        )
        latest_decision_record = (
            quality.get("decisions", [])[-1] if quality.get("decisions") else None
        )
        latest_ranking_view = (
            ranking_view_by_repair.get(latest_ranking_record["payload"].get("repair_id"))
            if latest_ranking_record
            else None
        )
        latest_review_view = (
            review_view_by_repair.get(latest_review_record["payload"].get("repair_id"))
            if latest_review_record
            else None
        )
        latest_decision_view = (
            decision_view_by_repair.get(latest_decision_record["payload"].get("repair_id"))
            if latest_decision_record
            else None
        )
        benchmark_views = [
            {
                "benchmark_id": record["payload"].get("benchmark_id"),
                "status": record["payload"].get("status"),
                "corruption_family": record["payload"].get("recipe", {}).get("family"),
                "created_at": record["created_at"],
            }
            for record in quality.get("benchmark_runs", [])
        ]
        return {
            "schema_version": QUALITY_WORKFLOW_SCHEMA_VERSION,
            "candidate_summaries": sorted(summaries, key=lambda item: item["candidate_id"]),
            "repair_workflows": repair_workflows,
            "latest_ranking": latest_ranking_view,
            "latest_review": latest_review_view,
            "latest_decision": latest_decision_view,
            "evaluator_inventory": _future_evaluator_inventory(),
            "benchmark_runs": benchmark_views,
            "threshold_profile": {
                "threshold_source": "UNKNOWN",
                "calibration_status": "UNCALIBRATED",
                "threshold_version": THRESHOLD_PROFILE_VERSION,
            },
            "ranking_policy": {
                "ranking_version": RANKING_VERSION,
                "weight_profile_version": WEIGHT_PROFILE_VERSION,
                "status": "EXPERIMENTAL",
            },
        }

    def project_view(self, project_id: str) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        project["quality_state"] = self.quality_state(project)
        return project


__all__ = ["CandidateEvaluationWorkflowService"]
