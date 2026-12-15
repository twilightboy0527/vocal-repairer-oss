from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality import CalibrationStatus, EvaluatorEvidenceStatus, GateStatus, RankingStatus
from vocal_repairer.quality_serialization import candidate_quality_report_from_dict
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService

from tests.helpers import wav_fixture


class Phase2DWorkflowIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary.name))
        self.service = CandidateEvaluationWorkflowService(self.store)
        project = self.store.create_project("Phase 2-D", 48_000)
        self.project_id = project["project_id"]
        self.store.set_track(
            self.project_id,
            "original_vocal",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=220),
            "original.wav",
        )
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
            "candidate.wav",
        )
        self.candidate_id = project["candidates"][0]["candidate_id"]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _generated_report(self):
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        record = next(
            record
            for record in project["quality"]["evaluations"]
            if record["payload"]["candidate_id"] == self.candidate_id
        )
        return project, record, candidate_quality_report_from_dict(record["payload"]["candidate_report"])

    def test_safe_evaluators_are_persisted_with_provenance(self) -> None:
        project, record, report = self._generated_report()
        evidence_by_id = {item.evaluator_id: item for item in report.evaluator_evidence}
        self.assertEqual(len(evidence_by_id), 5)
        f0 = evidence_by_id["vocal-repairer.evaluator.f0.zero-crossing-qualification"]
        boundary = evidence_by_id["vocal-repairer.evaluator.boundary.pcm-transition"]
        self.assertEqual(f0.status, EvaluatorEvidenceStatus.MEASURED)
        self.assertEqual(boundary.status, EvaluatorEvidenceStatus.MEASURED)
        self.assertEqual(f0.calibration_status, CalibrationStatus.UNCALIBRATED)
        self.assertEqual(boundary.calibration_status, CalibrationStatus.UNCALIBRATED)
        self.assertEqual(len(record["payload"]["evaluator_results"]), 5)
        summary = next(
            item for item in project["quality_state"]["candidate_summaries"]
            if item["candidate_id"] == self.candidate_id
        )
        self.assertEqual(len(summary["evaluator_evidence"]), 5)

    def test_unavailable_required_evidence_keeps_candidate_non_adoptable_and_no_op_selected(self) -> None:
        project, _record, report = self._generated_report()
        self.assertEqual(report.ranking_status, RankingStatus.EVIDENCE_INCOMPLETE)
        not_evaluated = {
            gate.gate_id
            for gate in report.gate_results.gates
            if gate.status is GateStatus.NOT_EVALUATED
        }
        self.assertTrue({"phoneme_correction", "boundary_integrity", "severe_backing_destruction"}.issubset(not_evaluated))
        adopted = project["adoptions"][0]["candidate_id"]
        no_op = next(item for item in project["candidates"] if item["producer"]["kind"] == "no_op")
        self.assertEqual(adopted, no_op["candidate_id"])
        self.assertNotEqual(adopted, self.candidate_id)

    def test_boundary_measurement_does_not_become_an_uncalibrated_pass(self) -> None:
        _project, _record, report = self._generated_report()
        gate = next(gate for gate in report.gate_results.gates if gate.gate_id == "boundary_integrity")
        self.assertEqual(gate.status, GateStatus.NOT_EVALUATED)
        self.assertIsNotNone(gate.threshold)
        self.assertEqual(gate.threshold.calibration_status, CalibrationStatus.UNCALIBRATED)
        self.assertFalse(report.gate_results.production_safe)

    def test_missing_original_target_marks_f0_not_evaluated_without_false_failure(self) -> None:
        other = ProjectStore(Path(self.temporary.name) / "without-original")
        service = CandidateEvaluationWorkflowService(other)
        project = other.create_project("without original", 48_000)
        project_id = project["project_id"]
        other.set_track(project_id, "current_cover", wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330), "current.wav")
        project = other.create_repair(
            project_id,
            {
                "label": "test",
                "target_text": "い",
                "spans": {
                    "semantic_span": {"start_sample": 3_000, "end_sample": 4_000},
                    "blend_span": {"start_sample": 2_800, "end_sample": 4_200},
                    "render_span": {"start_sample": 2_500, "end_sample": 4_500},
                },
            },
        )
        repair_id = project["repairs"][0]["repair_id"]
        project = other.import_candidate(
            project_id,
            repair_id,
            wav_fixture(sample_rate=48_000, seconds=2_000 / 48_000, frequency_hz=440),
            "candidate.wav",
        )
        candidate_id = project["candidates"][0]["candidate_id"]
        project = service.evaluate_repair(project_id, repair_id)
        report = candidate_quality_report_from_dict(next(
            record["payload"]["candidate_report"]
            for record in project["quality"]["evaluations"]
            if record["payload"]["candidate_id"] == candidate_id
        ))
        f0 = next(item for item in report.evaluator_evidence if ".f0." in item.evaluator_id)
        self.assertEqual(f0.status, EvaluatorEvidenceStatus.NOT_EVALUATED)
        self.assertIn("Original Vocal", f0.unavailable_reason or "")
        self.assertFalse(any(gate.gate_id == "f0" and gate.status is GateStatus.FAIL for gate in report.gate_results.gates))


if __name__ == "__main__":
    unittest.main()
