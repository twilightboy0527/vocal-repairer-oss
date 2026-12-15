from __future__ import annotations

from array import array
from copy import deepcopy
import json
import unittest

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.evaluators import (
    DEFAULT_EVALUATOR_REGISTRY,
    EvaluatorResult,
    EvaluatorStatus,
)
from vocal_repairer.quality import (
    AcceptancePolicyStatus,
    CandidateQualityPipeline,
    GateDecision,
    GateKind,
    GateStatus,
    HumanReview,
    HumanReviewStatus,
    MetricCostTier,
    MetricValue,
    RankingStatus,
    build_no_op_evidence,
    pcm_sha256,
)
from vocal_repairer.quality_serialization import (
    candidate_quality_report_from_dict,
    human_review_from_dict,
    replay_candidate_quality_report,
    strict_quality_json_loads,
)


def mono(values: list[int]) -> PCM16Audio:
    return PCM16Audio(48_000, 1, array("h", values))


SPANS = RepairSpans(SampleSpan(4, 6), SampleSpan(2, 9), SampleSpan(3, 7))


class Phase2CQualityContractTests(unittest.TestCase):
    def test_missing_evidence_is_not_mislabeled_as_observed_failure(self) -> None:
        source = mono([100] * 12)
        changed = mono([100, 100, 100, 100, 200, 100, 100, 100, 100, 100, 100, 100])
        pipeline = CandidateQualityPipeline(
            pipeline_version="phase2c-test/1", evaluator_version="phase2c-test/1"
        )
        incomplete = pipeline.evaluate(
            source,
            changed,
            candidate_id="candidate-incomplete",
            execution_id="execution-incomplete",
            source_artifact_id="source",
            candidate_artifact_id="candidate",
            spans=SPANS,
            threshold_profile_version="uncalibrated/1",
            supplied_gates=(),
            metrics=(),
            created_at="2026-08-28T00:00:00Z",
        )
        self.assertEqual(
            incomplete.candidate_report.ranking_status,
            RankingStatus.EVIDENCE_INCOMPLETE,
        )
        self.assertFalse(incomplete.required_evidence_complete)
        self.assertTrue(incomplete.fallback_to_no_op)

        input_hash = pcm_sha256(source)
        output_hash = pcm_sha256(changed)
        explicit_failure = GateDecision(
            "phoneme_correction",
            GateKind.HARD,
            GateStatus.FAIL,
            "qualified evaluator observed target failure",
            ("source", "candidate"),
            None,
            "qualified-test-evaluator",
            "1",
            input_hash,
            output_hash,
        )
        failed = pipeline.evaluate(
            source,
            changed,
            candidate_id="candidate-failed",
            execution_id="execution-failed",
            source_artifact_id="source",
            candidate_artifact_id="candidate",
            spans=SPANS,
            threshold_profile_version="uncalibrated/1",
            supplied_gates=(explicit_failure,),
            metrics=(),
            created_at="2026-08-28T00:00:00Z",
        )
        self.assertEqual(failed.candidate_report.ranking_status, RankingStatus.HARD_REJECTED)

    def test_human_review_round_trip_keeps_blind_randomization_and_timestamps(self) -> None:
        review = HumanReview(
            "review-roundtrip",
            ("candidate-a", "candidate-b"),
            "candidate-b",
            HumanReviewStatus.COMPLETED,
            "local-user",
            acceptance_policy_status=AcceptancePolicyStatus.UNCALIBRATED,
            blind_labels=(("candidate-a", "A"), ("candidate-b", "B")),
            randomization_provenance=(("algorithm", "SHA256_SORT_V1"),),
            protocol_version="review-protocol/1",
            created_at="2026-08-28T00:00:00Z",
            completed_at="2026-08-28T00:00:01Z",
        )
        replayed = human_review_from_dict(review.to_dict())
        self.assertEqual(replayed, review)
        self.assertEqual(dict(replayed.blind_labels)["candidate-b"], "B")
        tampered = deepcopy(review.to_dict())
        tampered["blind_labels"]["candidate-a"] = "B"
        with self.assertRaisesRegex(ValidationError, "display labels must be unique"):
            human_review_from_dict(tampered)

    def test_strict_quality_replay_rejects_unknown_fields_and_duplicate_json_keys(self) -> None:
        source = mono([0] * 12)
        _artifact, report = build_no_op_evidence(
            source,
            candidate_id="candidate-no-op",
            execution_id="execution-no-op",
            original_artifact_id="source",
            spans=SPANS,
            evaluator_version="quality/1",
            threshold_profile_version="uncalibrated/1",
            created_at="2026-08-28T00:00:00Z",
        )
        encoded = json.dumps(report.to_dict(), ensure_ascii=False)
        self.assertEqual(replay_candidate_quality_report(encoded), report)
        changed = report.to_dict()
        changed["unknown"] = True
        with self.assertRaisesRegex(ValidationError, "unknown fields"):
            candidate_quality_report_from_dict(changed)
        with self.assertRaisesRegex(ValidationError, "duplicate key"):
            strict_quality_json_loads('{"candidate_id":"a","candidate_id":"b"}')

    def test_unavailable_evaluator_contract_forbids_pass_or_measurement(self) -> None:
        descriptor = DEFAULT_EVALUATOR_REGISTRY.descriptors[0]
        self.assertEqual(descriptor.status, EvaluatorStatus.UNAVAILABLE)
        metric = MetricValue(
            "fabricated",
            0.5,
            "score",
            descriptor.evaluator_id,
            descriptor.evaluator_version,
            "1",
            None,
            "source",
            "candidate",
            MetricCostTier.CHEAP,
        )
        with self.assertRaisesRegex(ValidationError, "cannot return a measurement"):
            EvaluatorResult(
                descriptor,
                "candidate",
                "execution",
                "A" * 64,
                "B" * 64,
                metrics=(metric,),
            )


if __name__ == "__main__":
    unittest.main()
