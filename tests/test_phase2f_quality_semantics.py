from __future__ import annotations

from array import array
import unittest

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.quality import (
    CandidateQualityPipeline,
    GateDecision,
    GateKind,
    GateStatus,
    PipelineStageName,
    PipelineStageStatus,
    WeightProfile,
    WeightProfileStatus,
    build_no_op_evidence,
    decide_candidate,
    pcm_sha256,
    rank_candidates_experimental,
)


CREATED_AT = "2026-08-29T00:00:00Z"
SPANS = RepairSpans(SampleSpan(4, 6), SampleSpan(2, 9), SampleSpan(3, 7))


def _mono(values: list[int]) -> PCM16Audio:
    return PCM16Audio(48_000, 1, array("h", values))


class Phase2FQualitySemanticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = _mono([100] * 12)
        self.candidate = _mono(
            [100, 100, 100, 100, 200, 100, 100, 100, 100, 100, 100, 100]
        )
        self.pipeline = CandidateQualityPipeline(
            pipeline_version="phase2f-test/1",
            evaluator_version="phase2f-test/1",
        )
        _artifact, self.no_op = build_no_op_evidence(
            self.source,
            candidate_id="candidate-no-op",
            execution_id="execution-no-op",
            original_artifact_id="source",
            spans=SPANS,
            evaluator_version="phase2f-test/1",
            threshold_profile_version="uncalibrated/1",
            created_at=CREATED_AT,
        )

    def _evaluate(self, candidate_id: str, gates: tuple[GateDecision, ...] = ()):
        return self.pipeline.evaluate(
            self.source,
            self.candidate,
            candidate_id=candidate_id,
            execution_id=f"execution-{candidate_id}",
            source_artifact_id="source",
            candidate_artifact_id=candidate_id,
            spans=SPANS,
            threshold_profile_version="uncalibrated/1",
            supplied_gates=gates,
            metrics=(),
            created_at=CREATED_AT,
        )

    def _required_failure(self, gate_id: str = "phoneme_correction") -> GateDecision:
        return GateDecision(
            gate_id,
            GateKind.HARD,
            GateStatus.FAIL,
            "qualified evaluator observed a required failure",
            ("source", "candidate"),
            None,
            "qualified-test-evaluator",
            "1.0.0",
            pcm_sha256(self.source),
            pcm_sha256(self.candidate),
        )

    def _decision_reason(self, *generated_reports) -> str:
        reports = (*generated_reports, self.no_op)
        ranking = rank_candidates_experimental(
            reports,
            profile=WeightProfile(
                "phase2f-ranking/1",
                "phase2f-empty-weights/1",
                WeightProfileStatus.EXPERIMENTAL,
                (),
            ),
            ranking_id="ranking-phase2f",
            provenance_artifact_ids=("phase2f-test",),
            created_at=CREATED_AT,
        )
        return decide_candidate(ranking, reports).reason_code

    def test_not_evaluated_required_gates_make_stage_incomplete_not_failed(self) -> None:
        result = self._evaluate("candidate-incomplete")
        hard_gate_stage = next(
            stage for stage in result.stages if stage.stage is PipelineStageName.HARD_GATES
        )

        self.assertEqual(hard_gate_stage.status, PipelineStageStatus.INCOMPLETE)
        self.assertTrue(result.fallback_to_no_op)
        self.assertFalse(result.required_evidence_complete)
        self.assertEqual(
            self._decision_reason(result.candidate_report),
            "HUMAN_REVIEW_REQUIRED_OR_EVIDENCE_UNAVAILABLE",
        )

    def test_observed_required_failure_remains_failed_and_uses_hard_failed_reason(self) -> None:
        result = self._evaluate(
            "candidate-failed",
            (self._required_failure(),),
        )
        hard_gate_stage = next(
            stage for stage in result.stages if stage.stage is PipelineStageName.HARD_GATES
        )

        self.assertEqual(hard_gate_stage.status, PipelineStageStatus.FAIL)
        self.assertTrue(result.fallback_to_no_op)
        self.assertEqual(
            self._decision_reason(result.candidate_report),
            "ALL_GENERATED_HARD_FAILED",
        )

    def test_mixed_failure_and_missing_evidence_uses_unavailable_reason(self) -> None:
        failed = self._evaluate(
            "candidate-failed",
            (self._required_failure(),),
        )
        incomplete = self._evaluate("candidate-incomplete")

        self.assertEqual(
            self._decision_reason(failed.candidate_report, incomplete.candidate_report),
            "HUMAN_REVIEW_REQUIRED_OR_EVIDENCE_UNAVAILABLE",
        )


if __name__ == "__main__":
    unittest.main()
