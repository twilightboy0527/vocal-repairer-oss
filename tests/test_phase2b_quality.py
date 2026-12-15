from __future__ import annotations

from array import array
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.quality import (
    BenchmarkSplit,
    AcceptancePolicyStatus,
    CalibrationStatus,
    CandidateQualityPipeline,
    CandidateQualityReport,
    CandidateType,
    CorruptionFamily,
    DEFAULT_CORRUPTION_EXECUTORS,
    CorruptionRecipe,
    GateDecision,
    GateKind,
    GateStatus,
    HumanReview,
    HumanReviewStatus,
    MetricCostTier,
    MetricRequirement,
    MetricValue,
    MetricVector,
    MetricWeight,
    PcmComparisonContract,
    QualityGateResult,
    RankingStatus,
    RecipeParameter,
    SyntheticBenchmarkCase,
    ThresholdProvenance,
    ThresholdSource,
    WeightProfile,
    WeightProfileStatus,
    build_no_op_evidence,
    decide_candidate,
    execute_synthetic_case,
    inspect_synthetic_case,
    pcm_sha256,
    rank_candidates_experimental,
    validate_outside_blend,
)

from tests.phase2_test_support import make_phase2_environment


SPANS = RepairSpans(SampleSpan(4, 6), SampleSpan(2, 9), SampleSpan(3, 7))


def mono(values: list[int], sample_rate: int = 48_000) -> PCM16Audio:
    return PCM16Audio(sample_rate, 1, array("h", values))


def evaluated_gate(
    gate_id: str,
    kind: GateKind,
    status: GateStatus,
    reason: str,
    *,
    threshold: ThresholdProvenance | None = None,
    input_hash: str = "A" * 64,
    output_hash: str = "B" * 64,
) -> GateDecision:
    return GateDecision(
        gate_id,
        kind,
        status,
        reason,
        ("test-evidence",),
        threshold,
        "test-evaluator",
        "1",
        input_hash,
        output_hash,
    )


def candidate_report(
    source: PCM16Audio,
    candidate: PCM16Audio,
    *,
    candidate_id: str,
    hard_status: GateStatus = GateStatus.PASS,
    metric_value: float | None = None,
) -> CandidateQualityReport:
    locality = validate_outside_blend(
        source,
        candidate,
        spans=SPANS,
        contract=PcmComparisonContract.identity(source),
    )
    metrics = ()
    if metric_value is not None:
        metrics = (
            MetricValue(
                "phoneme_accuracy",
                metric_value,
                "probability",
                "synthetic-test",
                "1",
                "metric-v1",
                None,
                "input-artifact",
                candidate_id,
            ),
        )
    input_hash = pcm_sha256(source)
    output_hash = pcm_sha256(candidate)
    gate = lambda gate_id, kind, status, reason: evaluated_gate(
        gate_id, kind, status, reason, input_hash=input_hash, output_hash=output_hash
    )
    gates = QualityGateResult(
        candidate_id,
        (
            gate(
                "technical_validity",
                GateKind.HARD,
                hard_status,
                "synthetic hard-gate evidence",
            ),
            gate("phoneme_correction", GateKind.HARD, GateStatus.PASS, "synthetic evidence"),
            gate("boundary_integrity", GateKind.HARD, GateStatus.PASS, "synthetic evidence"),
            gate("locality", GateKind.HARD, GateStatus.PASS, "direct PCM evidence"),
            gate("severe_backing_destruction", GateKind.HARD, GateStatus.PASS, "synthetic evidence"),
            gate("clipping_invalid_pcm", GateKind.HARD, GateStatus.PASS, "PCM16 evidence"),
            gate("stale_mismatched_evidence", GateKind.HARD, GateStatus.PASS, "current evidence"),
            gate(
                "spectral_similarity",
                GateKind.SOFT,
                GateStatus.FAIL,
                "soft degradation remains rankable",
            ),
        ),
        "quality-test-v1",
        "threshold-profile-v1",
    )
    return CandidateQualityReport(
        candidate_id,
        "execution-1",
        CandidateType.GENERATED,
        pcm_sha256(source),
        pcm_sha256(candidate),
        SPANS,
        locality,
        MetricVector(candidate_id, metrics),
        gates,
        RankingStatus.ELIGIBLE if hard_status is GateStatus.PASS else RankingStatus.HARD_REJECTED,
        "quality-test-v1",
        "2026-08-27T00:00:00Z",
    )


class LocalityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = mono([100] * 12)

    def compare(self, candidate: PCM16Audio, **kwargs):
        return validate_outside_blend(
            self.source,
            candidate,
            spans=SPANS,
            contract=PcmComparisonContract.identity(self.source),
            **kwargs,
        )

    def test_exact_unchanged_outside_blend_passes(self) -> None:
        values = [100] * 12
        values[4] = 250
        report = self.compare(mono(values))
        self.assertTrue(report.outside_sample_equal)
        self.assertEqual(report.actual_edit_span, SampleSpan(4, 5))
        self.assertEqual(report.max_abs_error_outside, 0)
        self.assertEqual(report.validation_method, "DIRECT_PCM_SAMPLE_EQUALITY")

    def test_one_sample_outside_mutation_is_rejected(self) -> None:
        values = [100] * 12
        values[1] = 101
        report = self.compare(mono(values))
        self.assertFalse(report.outside_sample_equal)
        self.assertEqual(report.max_abs_error_outside, 1)

    def test_format_and_duration_mismatch_reject_evidence(self) -> None:
        with self.assertRaisesRegex(ValidationError, "sample-rate"):
            self.compare(mono([100] * 12, 44_100))
        with self.assertRaisesRegex(ValidationError, "duration"):
            self.compare(mono([100] * 11))
        stereo = PCM16Audio(48_000, 2, array("h", [100, 100] * 12))
        with self.assertRaisesRegex(ValidationError, "channel-count"):
            self.compare(stereo)

    def test_overlapping_multiple_spans_are_unioned(self) -> None:
        values = [100] * 12
        values[7] = 500
        report = self.compare(
            mono(values),
            blend_spans=(SampleSpan(3, 6), SampleSpan(5, 8)),
        )
        self.assertEqual(report.effective_blend_spans, (SampleSpan(3, 8),))
        self.assertTrue(report.outside_sample_equal)

    def test_disjoint_multiple_spans_and_stereo_do_not_cancel(self) -> None:
        source = PCM16Audio(48_000, 2, array("h", [100, -100] * 12))
        values = array("h", source.samples)
        values[2 * 2] += 10
        values[2 * 2 + 1] -= 10
        values[8 * 2] += 20
        values[8 * 2 + 1] -= 20
        report = validate_outside_blend(
            source,
            PCM16Audio(48_000, 2, values),
            spans=SPANS,
            blend_spans=(SampleSpan(2, 6), SampleSpan(8, 9)),
            contract=PcmComparisonContract.identity(source),
        )
        self.assertTrue(report.outside_sample_equal)
        self.assertEqual(len(report.ccr.channel_ratios), 2)

    def test_zero_delta_ccr_is_safely_undefined(self) -> None:
        report = self.compare(self.source.copy())
        self.assertTrue(report.outside_sample_equal)
        self.assertIsNone(report.actual_edit_span)
        self.assertIsNone(report.ccr.ratio)
        self.assertEqual(report.ccr.status, "UNDEFINED_ZERO_INSIDE_CHANGE")
        self.assertEqual(report.ccr.reference_energy_status, "NONZERO_REFERENCE_ENERGY_UNCALIBRATED")
        self.assertFalse(report.ccr.scalar_safe_for_gate)

    def test_full_timeline_blend_has_no_outside_evidence_and_fails_closed(self) -> None:
        full = RepairSpans(SampleSpan(0, 12), SampleSpan(0, 12), SampleSpan(0, 12))
        report = validate_outside_blend(
            self.source,
            self.source.copy(),
            spans=full,
            contract=PcmComparisonContract.identity(self.source),
        )
        self.assertEqual(report.outside_samples_compared, 0)
        self.assertFalse(report.outside_sample_equal)
        self.assertEqual(report.ccr.status, "UNDEFINED_NO_OUTSIDE_SAMPLES")

    def test_hidden_pcm_transform_contract_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "hidden resampling"):
            PcmComparisonContract(48_000, 1, 12, 0, ((1,),), resampling="LINEAR")


class GateAndNoOpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = mono([0] * 12)
        self.no_op, self.no_op_report = build_no_op_evidence(
            self.source,
            candidate_id="candidate-no-op",
            execution_id="execution-no-op",
            original_artifact_id="original-vocal",
            spans=SPANS,
            evaluator_version="quality-test-v1",
            threshold_profile_version="threshold-profile-v1",
            created_at="2026-08-27T00:00:00Z",
        )

    def test_no_op_is_first_class_identity_with_zero_delta(self) -> None:
        self.assertEqual(self.no_op.artifact_type, "NO_OP")
        self.assertEqual(self.no_op.input_hash, self.no_op.output_hash)
        self.assertTrue(self.no_op_report.locality_report.outside_sample_equal)
        self.assertTrue(self.no_op_report.gate_results.hard_pass)

    def test_hard_failure_rejects_but_soft_failure_does_not(self) -> None:
        changed = mono([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        hard_fail = candidate_report(self.source, changed, candidate_id="hard", hard_status=GateStatus.FAIL)
        soft_fail = candidate_report(self.source, changed, candidate_id="soft")
        self.assertFalse(hard_fail.gate_results.hard_pass)
        self.assertTrue(soft_fail.gate_results.hard_pass)

    def test_uncalibrated_threshold_is_not_production_safe(self) -> None:
        threshold = ThresholdProvenance(
            "phoneme-placeholder",
            ThresholdSource.RESEARCH,
            CalibrationStatus.UNCALIBRATED,
            "threshold-profile-v1",
        )
        gates = QualityGateResult(
            "candidate",
            (evaluated_gate("phoneme", GateKind.HARD, GateStatus.PASS, "research only", threshold=threshold),),
            "evaluator-v1",
            "threshold-profile-v1",
            ("phoneme",),
        )
        self.assertTrue(gates.hard_pass)
        self.assertFalse(gates.production_safe)

    def test_calibrated_threshold_requires_value_unit_and_dataset_evidence(self) -> None:
        with self.assertRaisesRegex(ValidationError, "value, unit, and dataset evidence"):
            ThresholdProvenance(
                "invalid-calibrated",
                ThresholdSource.DATASET_CALIBRATED,
                CalibrationStatus.CALIBRATED,
                "threshold-profile-v1",
            )

    def test_gate_production_safety_rejects_threshold_version_mismatch(self) -> None:
        threshold = ThresholdProvenance(
            "calibrated",
            ThresholdSource.DATASET_CALIBRATED,
            CalibrationStatus.CALIBRATED,
            "other-profile",
            0.5,
            "probability",
            ("calibration-dataset",),
        )
        gates = QualityGateResult(
            "candidate",
            (evaluated_gate("phoneme", GateKind.HARD, GateStatus.PASS, "calibrated", threshold=threshold),),
            "evaluator-v1",
            "threshold-profile-v1",
            ("phoneme",),
        )
        self.assertTrue(gates.hard_pass)
        self.assertFalse(gates.threshold_versions_match)
        self.assertFalse(gates.production_safe)

    def test_metric_rejects_non_numeric_non_boolean_value(self) -> None:
        with self.assertRaisesRegex(ValidationError, "numeric, boolean, or null"):
            MetricValue(
                "broken", "not-a-number", "unit", "evaluator", "1", "1", None,
                "input", "candidate",
            )

    def test_no_op_constructor_validates_dimensions(self) -> None:
        with self.assertRaisesRegex(ValidationError, "audio dimensions"):
            replace(self.no_op, channel_count=9)

    def test_uncalibrated_release_policy_stays_not_production_safe_without_thresholds(self) -> None:
        self.assertTrue(self.no_op_report.gate_results.hard_pass)
        self.assertFalse(self.no_op_report.gate_results.production_safe)

    def test_no_op_uses_global_zero_delta_when_blend_covers_full_timeline(self) -> None:
        full = RepairSpans(SampleSpan(0, 12), SampleSpan(0, 12), SampleSpan(0, 12))
        _artifact, report = build_no_op_evidence(
            self.source,
            candidate_id="full-no-op",
            execution_id="execution-full",
            original_artifact_id="original",
            spans=full,
            evaluator_version="quality-test-v1",
            threshold_profile_version="threshold-profile-v1",
            created_at="2026-08-27T00:00:00Z",
        )
        self.assertFalse(report.locality_report.outside_sample_equal)
        self.assertTrue(report.gate_results.hard_pass)
        self.assertEqual(
            {gate.gate_id for gate in report.gate_results.gates},
            {"technical_validity", "zero_delta_integrity"},
        )

    def test_no_op_uses_existing_candidate_adoption_undo_redo_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = make_phase2_environment(Path(directory))
            before = environment.store.track_audio(environment.project_id, "current_cover")
            candidate_id = environment.store.publish_no_op_candidate(
                environment.project_id,
                environment.job.repair_region_id,
                evaluator_version="quality-test-v1",
                threshold_profile_version="threshold-profile-v1",
            )
            repeated = environment.store.publish_no_op_candidate(
                environment.project_id,
                environment.job.repair_region_id,
                evaluator_version="quality-test-v1",
                threshold_profile_version="threshold-profile-v1",
            )
            self.assertEqual(repeated, candidate_id)
            with self.assertRaisesRegex(ConflictError, "another quality profile"):
                environment.store.publish_no_op_candidate(
                    environment.project_id,
                    environment.job.repair_region_id,
                    evaluator_version="different-quality-evaluator",
                    threshold_profile_version="threshold-profile-v1",
                )
            project = environment.store.get_project(environment.project_id)
            candidate = next(item for item in project["candidates"] if item["candidate_id"] == candidate_id)
            self.assertEqual(candidate["producer"]["kind"], "no_op")
            self.assertEqual(candidate["producer"]["no_op_evidence"]["artifact_type"], "NO_OP")
            self.assertEqual(candidate["producer"]["quality_report"]["candidate_id"], candidate_id)

            adopted = environment.store.adopt_candidate(environment.project_id, candidate_id)
            self.assertEqual(adopted["adoptions"][0]["candidate_id"], candidate_id)
            composed = environment.store.composed_audio(environment.project_id)
            self.assertEqual(composed.sample_rate, before.sample_rate)
            self.assertEqual(composed.channels, before.channels)
            self.assertEqual(composed.samples, before.samples)
            self.assertEqual(environment.store.undo(environment.project_id)["adoptions"], [])
            self.assertEqual(len(environment.store.redo(environment.project_id)["adoptions"]), 1)

    def test_threshold_version_mismatch_fails_closed(self) -> None:
        threshold = ThresholdProvenance(
            "boundary-placeholder",
            ThresholdSource.UNKNOWN,
            CalibrationStatus.UNCALIBRATED,
            "other-version",
        )
        gates = QualityGateResult(
            "candidate",
            (evaluated_gate("boundary", GateKind.HARD, GateStatus.PASS, "versioned", threshold=threshold),),
            "evaluator-v1",
            "threshold-profile-v1",
            ("boundary",),
        )
        with self.assertRaisesRegex(ValidationError, "threshold version mismatch"):
            gates.assert_threshold_versions()

    def test_all_generated_candidates_fail_to_no_op(self) -> None:
        changed = mono([0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0])
        failed = candidate_report(self.source, changed, candidate_id="failed", hard_status=GateStatus.FAIL)
        profile = WeightProfile("ranking-v1", "weights-v1", WeightProfileStatus.EXPERIMENTAL, ())
        ranking = rank_candidates_experimental(
            (failed, self.no_op_report),
            profile=profile,
            ranking_id="ranking-1",
            provenance_artifact_ids=("quality-reports",),
            created_at="2026-08-27T00:00:00Z",
        )
        decision = decide_candidate(ranking, (failed, self.no_op_report))
        self.assertEqual(decision.selected_candidate_id, "candidate-no-op")
        self.assertEqual(decision.reason_code, "ALL_GENERATED_HARD_FAILED")


class RankingAndReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = mono([0] * 12)
        _artifact, self.no_op = build_no_op_evidence(
            self.source,
            candidate_id="no-op",
            execution_id="execution-no-op",
            original_artifact_id="original",
            spans=SPANS,
            evaluator_version="quality-test-v1",
            threshold_profile_version="threshold-profile-v1",
            created_at="2026-08-27T00:00:00Z",
        )

    def ranking(self, reports):
        return rank_candidates_experimental(
            reports,
            profile=WeightProfile(
                "gated-weighted-v1",
                "provisional-v1",
                WeightProfileStatus.EXPERIMENTAL,
                (MetricWeight("phoneme_accuracy", 1.0, True),),
            ),
            ranking_id="ranking-1",
            provenance_artifact_ids=("report-set",),
            created_at="2026-08-27T00:00:00Z",
        )

    def test_hard_failed_candidate_never_wins_and_no_op_remains(self) -> None:
        changed = mono([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        failed = candidate_report(
            self.source,
            changed,
            candidate_id="failed-high-score",
            hard_status=GateStatus.FAIL,
            metric_value=1.0,
        )
        ranking = self.ranking((failed, self.no_op))
        self.assertEqual(ranking.no_op_candidate_id, "no-op")
        failed_rank = next(item for item in ranking.candidates if item.candidate_id == "failed-high-score")
        self.assertFalse(failed_rank.hard_gate_eligible)
        self.assertIsNone(ranking.selected_candidate_id)
        self.assertEqual(ranking.weight_profile_status, WeightProfileStatus.EXPERIMENTAL)

    def test_missing_evidence_falls_back_to_no_op(self) -> None:
        changed = mono([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        candidate = candidate_report(self.source, changed, candidate_id="missing-metric")
        ranking = self.ranking((candidate, self.no_op))
        decision = decide_candidate(ranking, (candidate, self.no_op))
        self.assertEqual(decision.selected_type, CandidateType.NO_OP)
        self.assertIn("EVIDENCE_UNAVAILABLE", decision.reason_code)

    def test_completed_human_review_can_select_no_op(self) -> None:
        changed = mono([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        candidate = candidate_report(self.source, changed, candidate_id="generated", metric_value=0.5)
        ranking = self.ranking((candidate, self.no_op))
        review = HumanReview(
            "review-1",
            ("generated", "no-op"),
            "no-op",
            HumanReviewStatus.COMPLETED,
            "reviewer-1",
        )
        decision = decide_candidate(ranking, (candidate, self.no_op), human_review=review)
        self.assertEqual(decision.selected_type, CandidateType.NO_OP)
        self.assertEqual(decision.reason_code, "HUMAN_SELECTED")

    def test_pending_ranking_cannot_claim_a_selection(self) -> None:
        ranking = self.ranking((self.no_op,))
        with self.assertRaisesRegex(ValidationError, "pending human review"):
            replace(ranking, selected_candidate_id="no-op")

    def test_calibrated_weight_profile_requires_evidence(self) -> None:
        with self.assertRaisesRegex(ValidationError, "calibration evidence"):
            WeightProfile("ranking-v1", "weights-v1", WeightProfileStatus.CALIBRATED, ())

    def test_optional_missing_metric_does_not_make_generated_candidate_ineligible(self) -> None:
        changed = mono([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        candidate = candidate_report(self.source, changed, candidate_id="generated", metric_value=0.5)
        profile = WeightProfile(
            "ranking-v1",
            "weights-v1",
            WeightProfileStatus.EXPERIMENTAL,
            (
                MetricWeight("phoneme_accuracy", 1.0, True, MetricCostTier.CHEAP, MetricRequirement.REQUIRED),
                MetricWeight("boundary_score", 1.0, True, MetricCostTier.MID, MetricRequirement.OPTIONAL),
            ),
        )
        ranking = rank_candidates_experimental(
            (candidate, self.no_op),
            profile=profile,
            ranking_id="ranking-optional",
            provenance_artifact_ids=("reports",),
            created_at="2026-08-27T00:00:00Z",
        )
        entry = next(item for item in ranking.candidates if item.candidate_id == "generated")
        self.assertTrue(entry.ranking_eligible)
        self.assertEqual(entry.missing_optional_metrics, ("boundary_score",))
        self.assertEqual(entry.missing_required_metrics, ())

    def test_review_policy_is_uncalibrated_or_engineering_default_only(self) -> None:
        review = HumanReview(
            "review-policy",
            ("no-op",),
            None,
            HumanReviewStatus.PENDING,
            None,
            acceptance_policy_status=AcceptancePolicyStatus.ENGINEERING_DEFAULT,
        )
        self.assertEqual(review.acceptance_policy_status, AcceptancePolicyStatus.ENGINEERING_DEFAULT)
        self.assertIn("元の歌唱", review.question)


class CandidateQualityPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = mono([0] * 12)
        values = [0] * 12
        values[4] = 10
        self.candidate = mono(values)
        self.pipeline = CandidateQualityPipeline(pipeline_version="pipeline-v1", evaluator_version="quality-v1")

    def supplied(self, *, output_hash: str | None = None) -> tuple[GateDecision, ...]:
        input_hash = pcm_sha256(self.source)
        candidate_hash = output_hash or pcm_sha256(self.candidate)
        return tuple(
            evaluated_gate(
                gate_id,
                GateKind.HARD,
                GateStatus.PASS,
                "synthetic provenance-bound assertion",
                input_hash=input_hash,
                output_hash=candidate_hash,
            )
            for gate_id in (
                "phoneme_correction",
                "boundary_integrity",
                "severe_backing_destruction",
                "clipping_invalid_pcm",
                "stale_mismatched_evidence",
            )
        )

    def evaluate(self, gates: tuple[GateDecision, ...]):
        return self.pipeline.evaluate(
            self.source,
            self.candidate,
            candidate_id="generated",
            execution_id="execution",
            source_artifact_id="source-artifact",
            candidate_artifact_id="candidate-artifact",
            spans=SPANS,
            threshold_profile_version="threshold-v1",
            supplied_gates=gates,
            metrics=(),
            created_at="2026-08-27T00:00:00Z",
        )

    def test_missing_required_evaluators_remain_incomplete_and_fall_back_to_no_op(self) -> None:
        result = self.evaluate(())
        self.assertFalse(result.required_evidence_complete)
        self.assertTrue(result.fallback_to_no_op)
        self.assertFalse(result.candidate_report.gate_results.hard_pass)
        self.assertEqual(result.stages[1].status.value, "INCOMPLETE")

    def test_complete_provenance_bound_evidence_passes_staged_pipeline(self) -> None:
        result = self.evaluate(self.supplied())
        self.assertTrue(result.required_evidence_complete)
        self.assertFalse(result.fallback_to_no_op)
        self.assertTrue(result.candidate_report.gate_results.hard_pass)
        self.assertEqual(
            tuple(stage.stage.value for stage in result.stages),
            (
                "TECHNICAL_PREFLIGHT", "HARD_GATES", "CHEAP_METRICS",
                "MID_METRICS", "EXPENSIVE_METRICS", "RANKING",
            ),
        )
        self.assertEqual(result.to_dict()["artifact_type"], "PIPELINE_RESULT")

    def test_caller_assertion_for_different_output_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "PCM provenance mismatch"):
            self.evaluate(self.supplied(output_hash="C" * 64))


class SyntheticBenchmarkHarnessTests(unittest.TestCase):
    def test_model_free_recipe_and_localization_observation(self) -> None:
        clean = mono([0] * 12)
        corrupted_values = [0] * 12
        corrupted_values[4] = 100
        corrupted = mono(corrupted_values)
        recipe = CorruptionRecipe(
            "dzh-insertion-smoke",
            "1",
            CorruptionFamily.DZH_LIKE_INSERTION,
            "deterministic-test-generator",
            "1",
            (RecipeParameter("fixture_amplitude", "100", "pcm16_sample_units"),),
        )
        case = SyntheticBenchmarkCase(
            "case-1",
            pcm_sha256(clean),
            pcm_sha256(corrupted),
            recipe,
            "i:",
            SampleSpan(4, 5),
            (SampleSpan(0, 4), SampleSpan(5, 12)),
            (("donor_kind", "self"),),
            "synthetic-singer",
            "synthetic-song",
            BenchmarkSplit.SMOKE,
        )
        observation = inspect_synthetic_case(case, clean, corrupted)
        self.assertTrue(observation.hashes_verified)
        self.assertTrue(observation.corruption_localized)
        self.assertEqual(observation.statistical_claim, "NONE_CASE_COUNT_UNCALIBRATED")

    def test_expected_clean_region_mutation_rejects_recipe_evidence(self) -> None:
        clean = mono([0] * 12)
        corrupted = mono([1] + [0] * 3 + [2] + [0] * 7)
        recipe = CorruptionRecipe(
            "noise-smoke",
            "1",
            CorruptionFamily.BURST_NOISE,
            "test-generator",
            "1",
            (),
        )
        case = SyntheticBenchmarkCase(
            "case-2",
            pcm_sha256(clean),
            pcm_sha256(corrupted),
            recipe,
            "a",
            SampleSpan(4, 5),
            (SampleSpan(0, 4),),
            (("donor_kind", "none"),),
            "synthetic-singer",
            "synthetic-song",
            BenchmarkSplit.VALIDATION,
        )
        with self.assertRaisesRegex(ValidationError, "expected clean region"):
            inspect_synthetic_case(case, clean, corrupted)

    def test_registered_recipe_executes_deterministically_and_is_observed(self) -> None:
        clean = mono([0] * 12)
        recipe = CorruptionRecipe(
            "burst-smoke",
            "1",
            CorruptionFamily.BURST_NOISE,
            "vocal-repairer.synthetic.burst-noise",
            "1",
            (
                RecipeParameter("amplitude_pcm16", "100", "pcm16_sample_units"),
                RecipeParameter("seed", "7", "integer"),
            ),
        )
        corrupted, _executor = DEFAULT_CORRUPTION_EXECUTORS.execute(clean, SampleSpan(4, 6), recipe)
        case = SyntheticBenchmarkCase(
            "executed-case",
            pcm_sha256(clean),
            pcm_sha256(corrupted),
            recipe,
            "noise",
            SampleSpan(4, 6),
            (SampleSpan(0, 4), SampleSpan(6, 12)),
            (("donor_kind", "none"),),
            "synthetic-singer",
            "synthetic-song",
            BenchmarkSplit.SMOKE,
        )
        first = execute_synthetic_case(case, clean)
        second = execute_synthetic_case(case, clean)
        self.assertEqual(first.generated_output_hash, second.generated_output_hash)
        self.assertTrue(first.corruption_localized)
        self.assertEqual(first.statistical_claim, "NONE_CASE_COUNT_UNCALIBRATED")
        self.assertEqual(first.to_dict()["artifact_type"], "SYNTHETIC_BENCHMARK_OBSERVATION")

    def test_unregistered_acoustic_recipe_fails_without_fabricating_an_executor(self) -> None:
        clean = mono([0] * 12)
        recipe = CorruptionRecipe(
            "f0-unavailable",
            "1",
            CorruptionFamily.F0_PERTURBATION,
            "not-qualified",
            "1",
            (),
        )
        with self.assertRaisesRegex(ValidationError, "no qualified deterministic executor"):
            DEFAULT_CORRUPTION_EXECUTORS.execute(clean, SampleSpan(4, 6), recipe)


class SchemaSerializationTests(unittest.TestCase):
    def test_new_schemas_are_json_and_have_unique_ids(self) -> None:
        root = Path(__file__).resolve().parents[1] / "schemas"
        paths = (
            root / "candidate-quality-report.schema.json",
            root / "quality-ranking.schema.json",
            root / "quality-pipeline-result.schema.json",
            root / "synthetic-repair-benchmark.schema.json",
            root / "synthetic-benchmark-observation.schema.json",
        )
        documents = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        self.assertEqual(len({document["$id"] for document in documents}), len(paths))

        def references(value: object):
            if isinstance(value, dict):
                if isinstance(value.get("$ref"), str):
                    yield value["$ref"]
                for child in value.values():
                    yield from references(child)
            elif isinstance(value, list):
                for child in value:
                    yield from references(child)

        for path, document in zip(paths, documents, strict=True):
            for reference in references(document):
                filename, _, fragment = reference.partition("#")
                target_path = path if not filename else path.parent / filename
                target = json.loads(target_path.read_text(encoding="utf-8"))
                if fragment:
                    for encoded_part in fragment.removeprefix("/").split("/"):
                        part = encoded_part.replace("~1", "/").replace("~0", "~")
                        target = target[part]
                self.assertIsInstance(target, (dict, bool))

    def test_quality_artifacts_serialize_with_declared_discriminators(self) -> None:
        source = mono([0] * 12)
        no_op, report = build_no_op_evidence(
            source,
            candidate_id="no-op",
            execution_id="execution-no-op",
            original_artifact_id="original",
            spans=SPANS,
            evaluator_version="quality-test-v1",
            threshold_profile_version="threshold-profile-v1",
            created_at="2026-08-27T00:00:00Z",
        )
        self.assertEqual(no_op.to_dict()["artifact_type"], "NO_OP")
        self.assertEqual(report.to_dict()["schema_version"], "vocal-repairer.candidate-quality/1.0")
        self.assertIn("semantic_span", report.to_dict())

        changed = mono([0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0])
        generated = candidate_report(source, changed, candidate_id="generated", metric_value=0.5)
        profile = WeightProfile(
            "ranking-v1",
            "weights-v1",
            WeightProfileStatus.EXPERIMENTAL,
            (MetricWeight("phoneme_accuracy", 1.0, True),),
        )
        ranking = rank_candidates_experimental(
            (generated, report),
            profile=profile,
            ranking_id="ranking-serialization",
            provenance_artifact_ids=("quality-report-set",),
            created_at="2026-08-27T00:00:00Z",
        )
        review = HumanReview(
            "review-serialization",
            ("generated", "no-op"),
            None,
            HumanReviewStatus.PENDING,
            None,
        )
        decision = decide_candidate(ranking, (generated, report))
        self.assertEqual(profile.to_dict()["artifact_type"], "WEIGHT_PROFILE")
        self.assertEqual(ranking.to_dict()["artifact_type"], "RANKING_RESULT")
        self.assertEqual(review.to_dict()["artifact_type"], "HUMAN_REVIEW")
        self.assertEqual(decision.to_dict()["artifact_type"], "LIFECYCLE_DECISION")

        input_hash = pcm_sha256(source)
        output_hash = pcm_sha256(changed)
        supplied = tuple(
            evaluated_gate(
                gate_id,
                GateKind.HARD,
                GateStatus.PASS,
                "schema serialization evidence",
                input_hash=input_hash,
                output_hash=output_hash,
            )
            for gate_id in sorted(
                {
                    "phoneme_correction",
                    "boundary_integrity",
                    "severe_backing_destruction",
                    "clipping_invalid_pcm",
                    "stale_mismatched_evidence",
                }
            )
        )
        pipeline = CandidateQualityPipeline(
            pipeline_version="pipeline-v1",
            evaluator_version="quality-v1",
        ).evaluate(
            source,
            changed,
            candidate_id="pipeline-candidate",
            execution_id="pipeline-execution",
            source_artifact_id="source-artifact",
            candidate_artifact_id="candidate-artifact",
            spans=SPANS,
            threshold_profile_version="threshold-profile-v1",
            supplied_gates=supplied,
            metrics=(),
            created_at="2026-08-27T00:00:00Z",
        )
        self.assertEqual(pipeline.to_dict()["artifact_type"], "PIPELINE_RESULT")


if __name__ == "__main__":
    unittest.main()
