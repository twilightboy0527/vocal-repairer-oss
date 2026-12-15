from __future__ import annotations

from array import array
from dataclasses import replace
import math
import unittest

from vocal_repairer.audio import PCM16Audio, sine_fixture
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.evaluators import (
    AcousticBoundaryEvaluator,
    EvaluationContext,
    EvaluatorDescriptor,
    EvaluatorKind,
    EvaluatorStatus,
    ExternalEvaluatorRequest,
    ExternalEvaluatorResponse,
    ModelFreeF0Evaluator,
    PHASE2D_EVALUATOR_REGISTRY,
    PrecomputedExternalEvaluator,
    compare_f0_contours,
)
from vocal_repairer.quality import (
    CalibrationStatus,
    EvaluatorEvidence,
    EvaluatorEvidenceStatus,
    EvaluatorObservation,
    GateStatus,
    MetricCostTier,
)


CREATED_AT = "2026-08-28T00:00:00Z"


def pcm(values: list[int]) -> PCM16Audio:
    return PCM16Audio(48_000, 1, array("h", values))


def boundary_context(candidate_values: list[int] | None = None, **kwargs) -> EvaluationContext:
    source = pcm([0] * 100)
    candidate = pcm(candidate_values if candidate_values is not None else [0] * 100)
    return EvaluationContext(
        "candidate_phase2d",
        "execution_phase2d",
        "artifact_source",
        "artifact_candidate",
        source,
        candidate,
        RepairSpans(SampleSpan(40, 60), SampleSpan(10, 90), SampleSpan(30, 70)),
        "phase2d-uncalibrated/1",
        created_at=CREATED_AT,
        **kwargs,
    )


def external_descriptor(
    kind: EvaluatorKind,
    *,
    status: EvaluatorStatus = EvaluatorStatus.EXPERIMENTAL,
    version: str = "1.0.0",
) -> EvaluatorDescriptor:
    return EvaluatorDescriptor(
        kind,
        f"test.external.{kind.value.lower()}",
        version,
        status,
        MetricCostTier.EXPENSIVE,
        None,
        f"{kind.value}_EXTERNAL_EVIDENCE",
        ("hash_bound_external_evidence",),
        f"test.{kind.value.lower()}-evidence/1.0",
        ("qualified-test-provider", "provider-build-sha256:" + "A" * 64),
        True,
        "QUALIFIED_TEST_FIXTURE_ONLY",
        "EXTERNAL_EVIDENCE_ONLY",
        CalibrationStatus.UNCALIBRATED,
        None,
    )


def measured_external_evaluator(
    descriptor: EvaluatorDescriptor,
    context: EvaluationContext,
    *,
    value: float,
    annotation: tuple[str, str],
) -> PrecomputedExternalEvaluator:
    request = ExternalEvaluatorRequest(descriptor, context)
    evidence = EvaluatorEvidence(
        descriptor.evaluator_id,
        descriptor.evaluator_version,
        EvaluatorEvidenceStatus.MEASURED,
        context.candidate_id,
        context.execution_id,
        context.input_hash,
        context.output_hash,
        descriptor.output_schema,
        context.threshold_profile_version,
        CalibrationStatus.UNCALIBRATED,
        CREATED_AT,
        (EvaluatorObservation("provider_measurement", "diagnostic_score", (value,)),),
        (annotation,),
    )
    return PrecomputedExternalEvaluator(
        descriptor,
        ExternalEvaluatorResponse(
            request.request_sha256,
            evidence,
            provider_provenance=("qualified-test-provider", "response-signature-test-only"),
        ),
    )


class Phase2DF0EvaluatorTests(unittest.TestCase):
    def test_clean_contour(self) -> None:
        target = (220.0, 233.0, 247.0, 262.0)
        result = compare_f0_contours(target, target, (1, 1, 1, 1), (1, 1, 1, 1))
        self.assertEqual(result.mean_absolute_error_cents, 0.0)
        self.assertAlmostEqual(result.contour_similarity or 0.0, 1.0)
        self.assertEqual(result.invalid_frame_count, 0)
        self.assertEqual(result.confidence, 1.0)

    def test_perturbed_contour(self) -> None:
        result = compare_f0_contours(
            (220.0, 233.0, 247.0, 262.0),
            (220.0, 250.0, 230.0, 300.0),
            (1, 1, 1, 1),
            (1, 1, 1, 1),
        )
        self.assertGreater(result.mean_absolute_error_cents or 0.0, 0.0)
        self.assertLess(result.contour_similarity or 1.0, 1.0)

    def test_vuv_mismatch(self) -> None:
        result = compare_f0_contours(
            (220.0, 0.0, 247.0),
            (220.0, 233.0, 0.0),
            (1, 0, 1),
            (1, 1, 0),
        )
        self.assertEqual(result.shared_voiced_mask, (1, 0, 0))
        self.assertAlmostEqual(result.vuv_mismatch_rate or 0.0, 2 / 3)

    def test_invalid_frames_are_counted_not_silently_repaired(self) -> None:
        result = compare_f0_contours(
            (220.0, math.nan, 247.0, 0.0),
            (220.0, 233.0, -1.0, 110.0),
            (1, 1, 1, 0),
            (1, 1, 1, 0),
        )
        self.assertEqual(result.invalid_frame_count, 3)
        self.assertEqual(result.shared_voiced_mask, (1, 0, 0, 0))

    def test_model_free_evaluator_records_extractor_provenance(self) -> None:
        target = sine_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=220)
        candidate = sine_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=220)
        spans = RepairSpans(SampleSpan(1_000, 2_000), SampleSpan(0, 4_800), SampleSpan(800, 2_200))
        context = EvaluationContext(
            "candidate_f0",
            "execution_f0",
            "artifact_source",
            "artifact_candidate",
            candidate,
            candidate,
            spans,
            "phase2d-uncalibrated/1",
            target_artifact_id="artifact_original",
            target=target,
            created_at=CREATED_AT,
        )
        result = ModelFreeF0Evaluator().evaluate(context)
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.MEASURED)
        annotations = dict(result.evidence.annotations)
        self.assertEqual(annotations["extractor_id"], "vocal_repairer.synthetic_pcm_controls")
        self.assertEqual(annotations["production_eligible"], "false")
        self.assertEqual(result.evidence.calibration_status, CalibrationStatus.UNCALIBRATED)
        self.assertFalse(result.gates)

    def test_missing_target_is_not_evaluated(self) -> None:
        context = boundary_context()
        result = ModelFreeF0Evaluator().evaluate(context)
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.NOT_EVALUATED)
        self.assertFalse(result.metrics)


class Phase2DBoundaryEvaluatorTests(unittest.TestCase):
    def test_clean_boundary_is_measured_but_not_passed(self) -> None:
        result = AcousticBoundaryEvaluator().evaluate(boundary_context())
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.MEASURED)
        waveform = next(metric for metric in result.metrics if metric.name == "boundary_waveform_residual_max")
        self.assertEqual(waveform.value, 0.0)
        self.assertEqual(result.gates[0].status, GateStatus.NOT_EVALUATED)
        self.assertEqual(result.gates[0].threshold.calibration_status, CalibrationStatus.UNCALIBRATED)

    def test_discontinuity_produces_measurement_without_inventing_threshold(self) -> None:
        values = [0] * 100
        values[30] = 10_000
        result = AcousticBoundaryEvaluator().evaluate(boundary_context(values))
        waveform = next(metric for metric in result.metrics if metric.name == "boundary_waveform_residual_max")
        self.assertGreater(waveform.value or 0.0, 0.0)
        self.assertEqual(result.gates[0].status, GateStatus.NOT_EVALUATED)

    def test_anchor_instability_is_measured(self) -> None:
        values = [0] * 100
        values[15:25] = [2_000] * 10
        context = boundary_context(values, stable_left_anchor=SampleSpan(15, 25))
        result = AcousticBoundaryEvaluator().evaluate(context)
        anchor = next(metric for metric in result.metrics if metric.name == "boundary_anchor_rms_error_max")
        self.assertGreater(anchor.value or 0.0, 0.0)

    def test_span_mismatch_is_not_evaluated(self) -> None:
        context = boundary_context(coarse_phone_span=SampleSpan(5, 20))
        result = AcousticBoundaryEvaluator().evaluate(context)
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.NOT_EVALUATED)
        self.assertIn("outside render_span", result.evidence.unavailable_reason or "")


class Phase2DExternalBoundaryTests(unittest.TestCase):
    def test_phoneme_target_evidence_available_and_provenance_bound(self) -> None:
        context = replace(
            boundary_context(),
            target_phoneme="i",
            expected_phone_sequence=("i",),
            phone_set="test-ja-phones",
        )
        evaluator = measured_external_evaluator(
            external_descriptor(EvaluatorKind.PHONEME),
            context,
            value=0.91,
            annotation=("candidate_phone_evidence", "i"),
        )
        result = evaluator.evaluate(context)
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.MEASURED)
        self.assertEqual(dict(result.evidence.annotations)["candidate_phone_evidence"], "i")
        self.assertEqual(result.descriptor.status, EvaluatorStatus.EXPERIMENTAL)

    def test_phoneme_target_evidence_unavailable_is_not_evaluated(self) -> None:
        descriptor = external_descriptor(EvaluatorKind.PHONEME)
        result = PrecomputedExternalEvaluator(descriptor).evaluate(boundary_context())
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.NOT_EVALUATED)
        self.assertFalse(result.gates)

    def test_external_evaluator_version_mismatch_fails_closed(self) -> None:
        context = boundary_context()
        first = external_descriptor(EvaluatorKind.PHONEME, version="1")
        evaluator = measured_external_evaluator(first, context, value=1.0, annotation=("phones", "i"))
        mismatched = PrecomputedExternalEvaluator(
            external_descriptor(EvaluatorKind.PHONEME, version="2"),
            evaluator.response,
        )
        with self.assertRaisesRegex(ValidationError, "request/version binding mismatch"):
            mismatched.evaluate(context)

    def test_singer_available_experimental_and_blocked_states_are_distinct(self) -> None:
        context = boundary_context()
        available = measured_external_evaluator(
            external_descriptor(EvaluatorKind.SINGER_SIMILARITY, status=EvaluatorStatus.AVAILABLE),
            context,
            value=0.8,
            annotation=("qualification", "test-singing-only"),
        ).evaluate(context)
        experimental = measured_external_evaluator(
            external_descriptor(EvaluatorKind.SINGER_SIMILARITY),
            context,
            value=0.7,
            annotation=("qualification", "experimental-singing-only"),
        ).evaluate(context)
        blocked_descriptor = PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.SINGER_SIMILARITY).descriptor
        blocked = PHASE2D_EVALUATOR_REGISTRY.evaluate(EvaluatorKind.SINGER_SIMILARITY, context)
        self.assertEqual(available.descriptor.status, EvaluatorStatus.AVAILABLE)
        self.assertEqual(experimental.descriptor.status, EvaluatorStatus.EXPERIMENTAL)
        self.assertEqual(blocked_descriptor.status, EvaluatorStatus.BLOCKED)
        self.assertEqual(blocked.evidence.status, EvaluatorEvidenceStatus.NOT_EVALUATED)

    def test_backing_preserved_and_changed_are_measurements_not_presence_failures(self) -> None:
        context = boundary_context()
        descriptor = external_descriptor(EvaluatorKind.BACKING_PRESERVATION)
        preserved = measured_external_evaluator(
            descriptor, context, value=0.0, annotation=("measurement", "backing_damage_energy")
        ).evaluate(context)
        changed = measured_external_evaluator(
            descriptor, context, value=0.2, annotation=("measurement", "backing_damage_energy")
        ).evaluate(context)
        unavailable = PHASE2D_EVALUATOR_REGISTRY.evaluate(EvaluatorKind.BACKING_PRESERVATION, context)
        self.assertEqual(preserved.evidence.status, EvaluatorEvidenceStatus.MEASURED)
        self.assertEqual(changed.evidence.status, EvaluatorEvidenceStatus.MEASURED)
        self.assertNotEqual(
            preserved.evidence.observations[0].values,
            changed.evidence.observations[0].values,
        )
        self.assertEqual(unavailable.evidence.status, EvaluatorEvidenceStatus.NOT_EVALUATED)
        self.assertEqual(unavailable.gates[0].status, GateStatus.NOT_EVALUATED)


if __name__ == "__main__":
    unittest.main()
