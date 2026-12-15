from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.calibration import CalibrationSplit
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.fixture_admission import (
    FinalizedFixtureAnnotation,
    FixtureAdmissionStatus,
    FixtureAdmissionWorkflow,
    RightsDecision,
    RightsVerificationReceipt,
    SourceProvenanceVerificationReceipt,
)
from vocal_repairer.quality import CalibrationStatus, EvaluatorEvidenceStatus
from vocal_repairer.real_benchmarks import (
    BoundaryComparisonStatus,
    RealFixtureBenchmarkLedger,
    RealFixtureBenchmarkRecord,
    RealFixtureEvaluationRequest,
    evaluate_real_fixture,
    phase2f_real_evaluation_contract,
)
from vocal_repairer.real_fixtures import RealFixtureRegistry

from tests.test_phase2e_calibration import annotation as base_annotation
from tests.test_phase2e_fixture_readiness import phase2e_manifest


NOW = "2026-08-29T02:30:00+09:00"


def qualified_components(root: Path):
    repository_root = Path(__file__).resolve().parents[1]
    manifest, manifest_path = phase2e_manifest(root, fixture_id="easy_phase2f_private")
    ingestion = RealFixtureRegistry(
        private_root=root.resolve(),
        repository_root=repository_root.resolve(),
    ).ingest_manifest(manifest, manifest_path=manifest_path.resolve())
    workflow = FixtureAdmissionWorkflow(
        "admission-easy-phase2f",
        "1.0.0",
        ingestion,
        created_at=NOW,
    )
    receipt = ingestion.receipt
    assert receipt is not None
    source_verification = SourceProvenanceVerificationReceipt.from_private_records(
        receipt,
        source_identity=manifest["source_identity"],
        provenance=manifest["provenance"],
        observed_source_record_sha256=manifest["source_identity"]["source_record_sha256"],
        observed_provenance_record_sha256=manifest["provenance"]["record_sha256"],
        observed_source_role_hashes={item.role: item.source_sha256 for item in receipt.audio},
        verification_id="source-verification-easy",
        verified_by="fixture-curator",
        verification_method="EXTERNAL_RECORD_SHA256_MATCH",
        verified_at=NOW,
    )
    workflow.verify_identity(source_verification, created_at=NOW)
    rights_verification = RightsVerificationReceipt.from_private_evidence(
        receipt,
        rights_evidence=manifest["rights_evidence"],
        observed_document_sha256=manifest["rights_evidence"]["document_sha256"],
        decision=RightsDecision.VERIFIED,
        verification_id="rights-verification-easy",
        verified_by="rights-curator",
        verification_method="EXTERNAL_DOCUMENT_SHA256_MATCH_AND_HUMAN_APPROVAL",
        verified_at=NOW,
    )
    workflow.verify_rights(rights_verification, created_at=NOW)
    human = base_annotation(
        fixture_id=ingestion.fixture_id,
        identity=ingestion.identity_sha256,
        annotation_id="annotation-easy-phase2f",
        source_audio_hashes=tuple((item.role, item.sha256_digest) for item in receipt.audio),
    )
    finalized = FinalizedFixtureAnnotation(
        human,
        "TEST_ONLY synthetic infrastructure annotation; not real benchmark truth",
        "annotation-curator",
        "vocal-repairer.finalization",
        "1.0.0",
        NOW,
    )
    workflow.qualify_annotations((finalized,), created_at=NOW)
    audio = {item.role: item.audio for item in ingestion.audio}
    spans = RepairSpans(
        human.semantic_span,
        SampleSpan(2_000, 4_500),
        human.blend_span,
    )
    request = RealFixtureEvaluationRequest(
        "real-evaluation-request-easy",
        receipt,
        workflow.pcm_receipt,
        workflow.current,
        finalized,
        audio["current_cover"],
        audio["original_vocal"],
        audio["current_cover"],
        "candidate-user-provided-baseline",
        "execution-model-free-phase2f",
        "fixture-current-cover",
        "fixture-original-vocal",
        "fixture-candidate-baseline",
        spans,
        human.coarse_phone_span,
        human.acoustic_contamination_span,
        human.stable_left_anchor,
        human.stable_right_anchor,
        "phase2d-uncalibrated/1",
        NOW,
    )
    return workflow, finalized, request


class Phase2FRealEvaluatorTests(unittest.TestCase):
    def test_qualified_fixture_runs_existing_model_free_f0_and_boundary_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _workflow, _annotation, request = qualified_components(Path(directory))
            result = evaluate_real_fixture(request)
        self.assertEqual(len(result.measured_evidence), 2)
        for evidence in result.measured_evidence:
            self.assertEqual(evidence.status, EvaluatorEvidenceStatus.MEASURED)
            self.assertEqual(evidence.calibration_status, CalibrationStatus.UNCALIBRATED)
        f0 = result.f0_result.evidence
        assert f0 is not None
        observations = {item.name for item in f0.observations}
        self.assertTrue({"invalid_frame_count", "vuv_mismatch_rate", "voiced_mask"} <= observations)
        self.assertIsNotNone(result.boundary_comparison)
        self.assertEqual(
            result.boundary_comparison.status,
            BoundaryComparisonStatus.MEASURED_UNCALIBRATED,
        )
        self.assertEqual(result.boundary_comparison.blend_start_error_samples, 0)
        self.assertEqual(result.boundary_comparison.contamination_start_error_samples, 0)

    def test_unqualified_or_stale_pcm_request_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workflow, _annotation, request = qualified_components(Path(directory))
            stale_admission = replace(
                workflow.current,
                status=FixtureAdmissionStatus.ANNOTATION_PENDING,
                annotation_hashes=(),
                annotation_finalization_hashes=(),
            )
            with self.assertRaisesRegex(ValidationError, "QUALIFIED_FOR_EVALUATION"):
                replace(request, admission_record=stale_admission)
            with self.assertRaisesRegex(ValidationError, "source PCM"):
                replace(request, source=request.target)

    def test_incomplete_human_boundary_comparison_cannot_finalize_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _workflow, _annotation, request = qualified_components(Path(directory))
            incomplete_request = replace(
                request,
                candidate_contamination_span=None,
                candidate_left_anchor=None,
                candidate_right_anchor=None,
            )
            result = evaluate_real_fixture(incomplete_request)
            self.assertEqual(
                result.boundary_comparison.status,
                BoundaryComparisonStatus.EVIDENCE_INCOMPLETE,
            )
            with self.assertRaisesRegex(ValidationError, "complete human boundary comparison"):
                RealFixtureBenchmarkRecord.from_evaluation(
                    benchmark_id="benchmark-incomplete",
                    benchmark_version="1.0.0",
                    request=incomplete_request,
                    evaluation=result,
                    dataset_split=CalibrationSplit.CALIBRATION,
                    execution_version="vocal-repairer.phase2f/1.0.0",
                    code_identity_sha256="A" * 64,
                )

    def test_real_benchmark_references_evidence_without_copying_vectors_or_private_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _workflow, _annotation, request = qualified_components(Path(directory))
            evaluation = evaluate_real_fixture(request)
            record = RealFixtureBenchmarkRecord.from_evaluation(
                benchmark_id="benchmark-easy-phase2f",
                benchmark_version="1.0.0",
                request=request,
                evaluation=evaluation,
                dataset_split=CalibrationSplit.CALIBRATION,
                execution_version="vocal-repairer.phase2f/1.0.0",
                code_identity_sha256="A" * 64,
            )
        payload = json.dumps(record.to_dict(), ensure_ascii=False)
        self.assertNotIn("target_f0", payload)
        self.assertNotIn("candidate_f0", payload)
        self.assertNotIn("private_path", payload)
        self.assertNotIn("rights-easy-001", payload)
        self.assertIn('"calibration_status": "UNCALIBRATED"', payload)
        self.assertIn('"threshold_fitted": false', payload)
        self.assertEqual(len(record.evaluator_evidence_hashes), 2)
        with self.assertRaises(FrozenInstanceError):
            record.benchmark_id = "mutated"  # type: ignore[misc]
        ledger = RealFixtureBenchmarkLedger()
        ledger.append(record)
        with self.assertRaisesRegex(ConflictError, "already present"):
            ledger.append(record)

    def test_phase2f_contract_binds_phase2e_profiles_but_strengthens_f0_closure(self) -> None:
        contract = phase2f_real_evaluation_contract()
        serialized = json.dumps(contract)
        self.assertIn("invalid_frame_count", serialized)
        self.assertIn("vuv_mismatch_rate", serialized)
        self.assertEqual(len(contract["contract_sha256"]), 64)
        self.assertIn("MEASURE_ONLY_UNCALIBRATED", contract["threshold_policy"])


if __name__ == "__main__":
    unittest.main()
