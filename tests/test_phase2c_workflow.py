from __future__ import annotations

from copy import deepcopy
import tempfile
import unittest
from pathlib import Path

from vocal_repairer.domain import RepairSpans, quality_payload_sha256, validate_project_document
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.evaluators import (
    DEFAULT_EVALUATOR_REGISTRY,
    EvaluationContext,
    EvaluatorKind,
    EvaluatorStatus,
)
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality import GateStatus, HumanReviewStatus, RankingStatus
from vocal_repairer.quality_serialization import (
    candidate_quality_report_from_dict,
    human_review_from_dict,
    pipeline_result_from_dict,
    ranking_result_from_dict,
)
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService

from tests.helpers import wav_fixture


class Phase2CWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary.name))
        self.service = CandidateEvaluationWorkflowService(self.store)
        project = self.store.create_project("Phase 2-C", 48_000)
        self.project_id = project["project_id"]
        self.store.set_track(
            self.project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330),
            "current.wav",
        )
        project = self.store.create_repair(
            self.project_id,
            {
                "label": "いーじー",
                "target_text": "いーいー",
                "spans": {
                    "semantic_span": {"start_sample": 3_000, "end_sample": 4_000},
                    "blend_span": {"start_sample": 2_800, "end_sample": 4_200},
                    "render_span": {"start_sample": 2_500, "end_sample": 4_500},
                },
            },
        )
        self.repair_id = project["repairs"][0]["repair_id"]
        project = self.store.import_candidate(
            self.project_id,
            self.repair_id,
            wav_fixture(
                sample_rate=48_000,
                seconds=2_000 / 48_000,
                frequency_hz=550,
                amplitude=20_000,
            ),
            "manual.wav",
        )
        self.manual_candidate_id = project["candidates"][0]["candidate_id"]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_full_workflow_persists_replayable_fail_closed_evidence(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        quality = project["quality"]
        self.assertEqual(len(quality["evaluations"]), 2)
        self.assertEqual(len(quality["rankings"]), 1)
        self.assertEqual(len(quality["human_reviews"]), 1)
        self.assertEqual(len(quality["decisions"]), 1)
        no_op = next(
            item for item in project["candidates"] if item["producer"]["kind"] == "no_op"
        )
        self.assertEqual(project["adoptions"][0]["candidate_id"], no_op["candidate_id"])
        self.assertEqual(
            project["adoptions"][0]["quality_decision_id"],
            quality["decisions"][0]["record_id"],
        )

        reports = {
            record["payload"]["candidate_id"]: candidate_quality_report_from_dict(
                record["payload"]["candidate_report"]
            )
            for record in quality["evaluations"]
        }
        manual = reports[self.manual_candidate_id]
        self.assertEqual(manual.ranking_status, RankingStatus.EVIDENCE_INCOMPLETE)
        self.assertTrue(manual.locality_report.outside_sample_equal)
        self.assertEqual(manual.locality_report.max_abs_error_outside, 0)
        missing = {
            gate.gate_id
            for gate in manual.gate_results.gates
            if gate.status is GateStatus.NOT_EVALUATED
        }
        self.assertTrue({"phoneme_correction", "boundary_integrity", "severe_backing_destruction"}.issubset(missing))
        self.assertNotEqual(
            quality["evaluations"][0]["payload"]["candidate_artifact_sha256"],
            manual.output_hash,
        )
        ranking = ranking_result_from_dict(quality["rankings"][0]["payload"]["ranking"])
        manual_rank = next(
            entry for entry in ranking.candidates if entry.candidate_id == self.manual_candidate_id
        )
        self.assertFalse(manual_rank.ranking_eligible)
        self.assertEqual(ranking.no_op_candidate_id, no_op["candidate_id"])
        self.assertEqual(ranking.weight_profile_status.value, "EXPERIMENTAL")

        review = human_review_from_dict(quality["human_reviews"][0]["payload"]["review"])
        self.assertEqual(review.status, HumanReviewStatus.PENDING)
        self.assertEqual(set(dict(review.blind_labels)), set(review.candidate_order))
        self.assertEqual(dict(review.randomization_provenance)["algorithm"], "SHA256_SORT_V1")
        validate_project_document({key: value for key, value in project.items() if key not in {"history_state", "quality_state"}})

    def test_workflow_retry_is_idempotent_and_direct_adoption_is_closed(self) -> None:
        first = self.service.evaluate_repair(self.project_id, self.repair_id)
        first_revision = first["document_revision"]
        second = self.service.evaluate_repair(self.project_id, self.repair_id)
        self.assertEqual(second["document_revision"], first_revision)
        self.assertEqual(second["quality"], first["quality"])
        with self.assertRaisesRegex(ConflictError, "finalized HumanReview"):
            self.store.adopt_candidate(self.project_id, self.manual_candidate_id)

    def test_completed_review_is_append_only_and_rejects_ineligible_candidate(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        review_id = project["quality_state"]["latest_review"]["review_id"]
        with self.assertRaisesRegex(ConflictError, "hard-rejected"):
            self.service.complete_review(
                self.project_id,
                review_id,
                selected_candidate_id=self.manual_candidate_id,
            )
        no_op_id = project["quality_state"]["latest_ranking"]["no_op_candidate_id"]
        completed = self.service.complete_review(
            self.project_id,
            review_id,
            selected_candidate_id=no_op_id,
        )
        self.assertEqual(len(completed["quality"]["human_reviews"]), 2)
        self.assertEqual(len(completed["quality"]["decisions"]), 2)
        self.assertEqual(completed["adoptions"][0]["candidate_id"], no_op_id)
        self.assertEqual(completed["quality_state"]["latest_review"]["status"], "COMPLETED")
        with self.assertRaisesRegex(ConflictError, "already completed"):
            self.service.complete_review(
                self.project_id,
                review_id,
                selected_candidate_id=no_op_id,
            )

    def test_repeated_evaluation_preserves_completed_review_decision(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        review_id = project["quality_state"]["latest_review"]["review_id"]
        no_op_id = project["quality_state"]["latest_ranking"]["no_op_candidate_id"]
        completed = self.service.complete_review(
            self.project_id,
            review_id,
            selected_candidate_id=no_op_id,
        )
        completed_revision = completed["document_revision"]
        completed_decision_id = completed["adoptions"][0]["quality_decision_id"]

        repeated = self.service.evaluate_repair(self.project_id, self.repair_id)

        self.assertEqual(repeated["document_revision"], completed_revision)
        self.assertEqual(
            repeated["adoptions"][0]["quality_decision_id"],
            completed_decision_id,
        )
        self.assertEqual(
            repeated["quality_state"]["latest_review"]["status"],
            "COMPLETED",
        )

    def test_quality_projection_keeps_one_current_workflow_per_repair(self) -> None:
        first = self.service.evaluate_repair(self.project_id, self.repair_id)
        first_no_op_id = first["quality_state"]["latest_ranking"]["no_op_candidate_id"]
        project = self.store.create_repair(
            self.project_id,
            {
                "label": "second repair",
                "spans": {
                    "semantic_span": {"start_sample": 6_000, "end_sample": 7_000},
                    "blend_span": {"start_sample": 5_800, "end_sample": 7_200},
                    "render_span": {"start_sample": 5_500, "end_sample": 7_500},
                },
            },
        )
        second_repair_id = project["repairs"][-1]["repair_id"]
        self.store.import_candidate(
            self.project_id,
            second_repair_id,
            wav_fixture(sample_rate=48_000, seconds=2_000 / 48_000, frequency_hz=720),
            "second.wav",
        )
        projected = self.service.evaluate_repair(self.project_id, second_repair_id)

        by_repair = {
            item["repair_id"]: item
            for item in projected["quality_state"]["repair_workflows"]
        }
        self.assertEqual(set(by_repair), {self.repair_id, second_repair_id})
        first_ranking = by_repair[self.repair_id]["latest_ranking"]
        self.assertEqual(first_ranking["no_op_candidate_id"], first_no_op_id)
        first_summary = next(
            item
            for item in projected["quality_state"]["candidate_summaries"]
            if item["candidate_id"] == first_no_op_id
        )
        self.assertTrue(first_summary["selection_eligible"])

    def test_burst_noise_smoke_is_deterministic_and_auditable(self) -> None:
        first = self.service.run_burst_noise_smoke(self.project_id)
        second = self.service.run_burst_noise_smoke(self.project_id)
        records = second["quality"]["benchmark_runs"]
        self.assertEqual(len(records), 2)
        first_payload, second_payload = (record["payload"] for record in records)
        for field in ("clean_hash", "corrupted_hash", "candidate_hash"):
            self.assertEqual(first_payload[field], second_payload[field])
        self.assertEqual(first_payload["recipe"]["family"], "BURST_NOISE")
        self.assertEqual(first_payload["statistical_claim"], "NONE_CASE_COUNT_UNCALIBRATED")
        self.assertTrue(first_payload["observation"]["corruption_localized"])
        self.assertEqual(first["quality_state"]["benchmark_runs"][0]["status"], "COMPLETED")

    def test_payload_digest_and_semantic_replay_reject_tamper(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        record = deepcopy(project["quality"]["evaluations"][0])
        self.assertEqual(record["record_sha256"], quality_payload_sha256(record["payload"]))
        record["payload"]["candidate_artifact_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValidationError, "payload digest mismatch"):
            self.store.append_quality_record(self.project_id, "evaluations", record)

        semantically_tampered = deepcopy(project)
        semantically_tampered.pop("history_state")
        semantically_tampered.pop("quality_state")
        tampered_record = semantically_tampered["quality"]["evaluations"][0]
        tampered_record["payload"]["candidate_artifact_sha256"] = "0" * 64
        tampered_record["record_sha256"] = quality_payload_sha256(tampered_record["payload"])
        with self.assertRaisesRegex(ValidationError, "Candidate artifact hash mismatch"):
            validate_project_document(semantically_tampered)

        report = deepcopy(project["quality"]["evaluations"][0]["payload"]["candidate_report"])
        report["output_hash"] = "0" * 64
        with self.assertRaisesRegex(ValidationError, "PCM hash mismatch"):
            candidate_quality_report_from_dict(report)

    def test_unavailable_evaluators_never_fabricate_measurements(self) -> None:
        project = self.store.get_project(self.project_id)
        source = self.store.track_audio(self.project_id, "current_cover")
        candidate = self.store.candidate_audio(self.project_id, self.manual_candidate_id)
        repair = project["repairs"][0]
        context = EvaluationContext(
            self.manual_candidate_id,
            "execution_contract_test",
            repair["base_current_cover_artifact_id"],
            project["candidates"][0]["artifact_id"],
            source,
            source,
            RepairSpans.from_dict(repair["spans"]),
            "uncalibrated/1",
        )
        for kind in EvaluatorKind:
            result = DEFAULT_EVALUATOR_REGISTRY.evaluate(kind, context)
            self.assertEqual(result.descriptor.status, EvaluatorStatus.UNAVAILABLE)
            self.assertFalse(result.gates)
            self.assertFalse(result.metrics)

    def test_review_cannot_apply_stale_evidence_after_base_replacement(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        review_id = project["quality_state"]["latest_review"]["review_id"]
        no_op_id = project["quality_state"]["latest_ranking"]["no_op_candidate_id"]
        self.store.set_track(
            self.project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=440),
            "replacement.wav",
        )
        with self.assertRaisesRegex(ConflictError, "stale Candidate evidence"):
            self.service.complete_review(
                self.project_id,
                review_id,
                selected_candidate_id=no_op_id,
            )


if __name__ == "__main__":
    unittest.main()
