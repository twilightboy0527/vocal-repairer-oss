from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.calibration import (
    HumanFixtureAnnotation,
    VersionedAnnotationLabel,
)
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.fixture_admission import (
    AnnotationAgreementStatus,
    CanonicalFixturePcmReceipt,
    CanonicalPcmAudioReceipt,
    FinalizedFixtureAnnotation,
    FixtureAdmissionStatus,
    FixtureAdmissionWorkflow,
    RightsDecision,
    RightsVerificationReceipt,
    SourceProvenanceVerificationReceipt,
    measure_annotation_agreement,
)
from vocal_repairer.real_fixtures import RealFixtureIngestionResult, RealFixtureRegistry

from tests.test_phase2e_fixture_readiness import phase2e_manifest


CREATED_AT = "2026-08-29T12:00:00+09:00"
FIXTURE_ID = "easy_phase2f_test_only"


class Phase2FFixtureAdmissionTests(unittest.TestCase):
    """Model-free contract tests using only temporary TEST_ONLY PCM fixtures."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.private_root = Path(self.temporary.name).resolve()
        self.repository_root = Path(__file__).resolve().parents[1]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_original_vocal_may_be_reused_as_default_corrected_guide(self) -> None:
        same_wav = f"{1:064X}"
        same_source = f"{2:064X}"
        same_pcm = f"{3:064X}"
        receipt = CanonicalFixturePcmReceipt(
            FIXTURE_ID,
            f"{4:064X}",
            (
                CanonicalPcmAudioReceipt(
                    "original_vocal", same_wav, same_source, same_pcm, 1_024, 48_000, 1, 480
                ),
                CanonicalPcmAudioReceipt(
                    "current_cover", f"{5:064X}", f"{6:064X}", f"{7:064X}", 1_024, 48_000, 1, 480
                ),
                CanonicalPcmAudioReceipt(
                    "corrected_guide", same_wav, same_source, same_pcm, 1_024, 48_000, 1, 480
                ),
            ),
        )

        self.assertEqual(len(receipt.audio), 3)
        self.assertEqual(receipt.audio[0].canonical_pcm_sha256, receipt.audio[2].canonical_pcm_sha256)

    def _missing_ingestion(self) -> RealFixtureIngestionResult:
        profile = json.loads(
            (
                self.repository_root
                / "runtime-profiles"
                / "rvc-v2-f0"
                / "easy-real-fixture-requirement.json"
            ).read_text(encoding="utf-8")
        )
        profile["fixture_id"] = FIXTURE_ID
        registry = RealFixtureRegistry(
            private_root=self.private_root,
            repository_root=self.repository_root,
        )
        return registry.ingest_manifest(
            profile,
            manifest_path=(self.private_root / "missing-fixture.json").resolve(),
        )

    def _ready_ingestion(
        self,
    ) -> tuple[RealFixtureIngestionResult, dict[str, object]]:
        manifest, manifest_path = phase2e_manifest(
            self.private_root,
            fixture_id=FIXTURE_ID,
        )
        registry = RealFixtureRegistry(
            private_root=self.private_root,
            repository_root=self.repository_root,
        )
        result = registry.ingest_manifest(
            manifest,
            manifest_path=manifest_path.resolve(),
        )
        return result, manifest

    def _source_verification(
        self,
        ingestion: RealFixtureIngestionResult,
        manifest: dict[str, object],
        *,
        observed_role_hashes: dict[str, str] | None = None,
    ) -> SourceProvenanceVerificationReceipt:
        self.assertIsNotNone(ingestion.receipt)
        role_hashes = observed_role_hashes or {
            role: manifest[role]["source_sha256"]  # type: ignore[index]
            for role in ("original_vocal", "current_cover", "corrected_guide")
        }
        return SourceProvenanceVerificationReceipt.from_private_records(
            ingestion.receipt,  # type: ignore[arg-type]
            source_identity=manifest["source_identity"],  # type: ignore[arg-type]
            provenance=manifest["provenance"],  # type: ignore[arg-type]
            observed_source_record_sha256=manifest["source_identity"][  # type: ignore[index]
                "source_record_sha256"
            ],
            observed_provenance_record_sha256=manifest["provenance"][  # type: ignore[index]
                "record_sha256"
            ],
            observed_source_role_hashes=role_hashes,
            verification_id="source-verification-test-only",
            verified_by="test-operator",
            verification_method="TEST_ONLY_EXACT_HASH_BINDING",
            verified_at=CREATED_AT,
        )

    def _rights_verification(
        self,
        ingestion: RealFixtureIngestionResult,
        manifest: dict[str, object],
        *,
        observed_document_sha256: str | None = None,
        decision: RightsDecision = RightsDecision.VERIFIED,
    ) -> RightsVerificationReceipt:
        self.assertIsNotNone(ingestion.receipt)
        evidence = manifest["rights_evidence"]
        return RightsVerificationReceipt.from_private_evidence(
            ingestion.receipt,  # type: ignore[arg-type]
            rights_evidence=evidence,  # type: ignore[arg-type]
            observed_document_sha256=(
                observed_document_sha256
                or evidence["document_sha256"]  # type: ignore[index]
            ),
            decision=decision,
            verification_id="rights-verification-test-only",
            verified_by="test-rights-operator",
            verification_method="TEST_ONLY_PRIVATE_DOCUMENT_HASH_BINDING",
            verified_at=CREATED_AT,
        )

    def _annotation(
        self,
        ingestion: RealFixtureIngestionResult,
        *,
        annotator: str = "annotator-alpha",
        offset: int = 0,
        source_hashes: tuple[tuple[str, str], ...] | None = None,
    ) -> HumanFixtureAnnotation:
        self.assertIsNotNone(ingestion.receipt)
        self.assertIsNotNone(ingestion.identity_sha256)
        receipt = ingestion.receipt
        return HumanFixtureAnnotation(
            f"annotation-{annotator}-test-only",
            1,
            None,
            ingestion.fixture_id,
            ingestion.identity_sha256,  # type: ignore[arg-type]
            source_hashes
            or tuple((item.role, item.sha256_digest) for item in receipt.audio),  # type: ignore[union-attr]
            annotator,
            "vocal-repairer.fixture-span-annotation.test-only",
            "1.0.0",
            CREATED_AT,
            "sample-half-open/1",
            48_000,
            9_600,
            SampleSpan(3_200 + offset, 3_500 + offset),
            SampleSpan(3_100 + offset, 3_600 + offset),
            SampleSpan(3_000 + offset, 3_700 + offset),
            SampleSpan(2_500 + offset, 2_780 + offset),
            SampleSpan(4_020 + offset, 4_300 + offset),
            SampleSpan(2_800 + offset, 4_000 + offset),
            "corrected-guide:test-only-easy",
            VersionedAnnotationLabel("contamination-severity", "1.0", "MEDIUM"),
            VersionedAnnotationLabel("annotation-confidence", "1.0", "HIGH"),
            (),
        )

    def _finalized(
        self,
        annotation: HumanFixtureAnnotation,
    ) -> FinalizedFixtureAnnotation:
        return FinalizedFixtureAnnotation(
            annotation,
            "TEST_ONLY human span annotation; not real benchmark evidence.",
            "test-finalizer",
            "vocal-repairer.fixture-annotation-finalization.test-only",
            "1.0.0",
            CREATED_AT,
        )

    def _advance_to_pending(
        self,
    ) -> tuple[
        FixtureAdmissionWorkflow,
        RealFixtureIngestionResult,
        dict[str, object],
    ]:
        ingestion, manifest = self._ready_ingestion()
        workflow = FixtureAdmissionWorkflow(
            "admission-phase2f-test-only",
            "1.0.0-test-only",
            ingestion,
            created_at=CREATED_AT,
        )
        workflow.verify_identity(
            self._source_verification(ingestion, manifest),
            created_at=CREATED_AT,
        )
        workflow.verify_rights(
            self._rights_verification(ingestion, manifest),
            created_at=CREATED_AT,
        )
        self.assertEqual(workflow.current.status, FixtureAdmissionStatus.ANNOTATION_PENDING)
        return workflow, ingestion, manifest

    def test_missing_to_qualified_records_every_state_and_keeps_model_gate_closed(self) -> None:
        workflow = FixtureAdmissionWorkflow(
            "admission-phase2f-test-only",
            "1.0.0-test-only",
            self._missing_ingestion(),
            created_at=CREATED_AT,
        )
        ingestion, manifest = self._ready_ingestion()
        workflow.receive(ingestion, created_at=CREATED_AT)
        workflow.verify_identity(
            self._source_verification(ingestion, manifest),
            created_at=CREATED_AT,
        )
        workflow.verify_rights(
            self._rights_verification(ingestion, manifest),
            created_at=CREATED_AT,
        )
        annotation = self._annotation(ingestion)
        self.assertNotEqual(
            annotation.coarse_phone_span,
            annotation.acoustic_contamination_span,
        )
        final = workflow.qualify_annotations(
            (self._finalized(annotation),),
            created_at=CREATED_AT,
        )

        self.assertEqual(
            [record.status for record in workflow.ledger.records(workflow.admission_id)],
            [
                FixtureAdmissionStatus.MISSING_AUDIO,
                FixtureAdmissionStatus.RECEIVED,
                FixtureAdmissionStatus.IDENTITY_VERIFIED,
                FixtureAdmissionStatus.RIGHTS_VERIFIED,
                FixtureAdmissionStatus.ANNOTATION_PENDING,
                FixtureAdmissionStatus.QUALIFIED_FOR_EVALUATION,
            ],
        )
        records = workflow.ledger.records(workflow.admission_id)
        for previous, current in zip(records, records[1:]):
            self.assertEqual(current.previous_record_sha256, previous.record_sha256)
        payload = final.to_dict()
        self.assertTrue(payload["evaluation_permitted"])
        self.assertFalse(payload["model_inference_permitted"])
        self.assertFalse(payload["checkpoint_loading_permitted"])
        self.assertFalse(payload["production_approved"])
        self.assertEqual(payload["load_authority"], "DENIED")
        self.assertFalse(workflow.public_status()["model_inference_permitted"])

    def test_workflow_methods_cannot_skip_identity_or_rights_states(self) -> None:
        ingestion, manifest = self._ready_ingestion()
        workflow = FixtureAdmissionWorkflow(
            "admission-skip-test-only",
            "1.0.0-test-only",
            ingestion,
            created_at=CREATED_AT,
        )
        with self.assertRaisesRegex(ConflictError, "IDENTITY_VERIFIED"):
            workflow.verify_rights(
                self._rights_verification(ingestion, manifest),
                created_at=CREATED_AT,
            )
        with self.assertRaisesRegex(ConflictError, "ANNOTATION_PENDING"):
            workflow.qualify_annotations(
                (self._finalized(self._annotation(ingestion)),),
                created_at=CREATED_AT,
            )
        workflow.verify_identity(
            self._source_verification(ingestion, manifest),
            created_at=CREATED_AT,
        )
        with self.assertRaisesRegex(ConflictError, "ANNOTATION_PENDING"):
            workflow.qualify_annotations(
                (self._finalized(self._annotation(ingestion)),),
                created_at=CREATED_AT,
            )

    def test_rights_document_hash_mismatch_fails_before_rights_state(self) -> None:
        ingestion, manifest = self._ready_ingestion()
        workflow = FixtureAdmissionWorkflow(
            "admission-rights-mismatch-test-only",
            "1.0.0-test-only",
            ingestion,
            created_at=CREATED_AT,
        )
        workflow.verify_identity(
            self._source_verification(ingestion, manifest),
            created_at=CREATED_AT,
        )
        with self.assertRaisesRegex(ValidationError, "rights document SHA-256 mismatch"):
            self._rights_verification(
                ingestion,
                manifest,
                observed_document_sha256="F" * 64,
            )
        self.assertEqual(workflow.current.status, FixtureAdmissionStatus.IDENTITY_VERIFIED)
        self.assertFalse(workflow.current.evaluation_permitted)

    def test_source_role_hash_mismatch_fails_before_identity_state(self) -> None:
        ingestion, manifest = self._ready_ingestion()
        workflow = FixtureAdmissionWorkflow(
            "admission-source-mismatch-test-only",
            "1.0.0-test-only",
            ingestion,
            created_at=CREATED_AT,
        )
        role_hashes = {
            role: manifest[role]["source_sha256"]  # type: ignore[index]
            for role in ("original_vocal", "current_cover", "corrected_guide")
        }
        role_hashes["current_cover"] = "F" * 64
        with self.assertRaisesRegex(ValidationError, "source role hashes"):
            self._source_verification(
                ingestion,
                manifest,
                observed_role_hashes=role_hashes,
            )
        self.assertEqual(workflow.current.status, FixtureAdmissionStatus.RECEIVED)

    def test_annotation_source_mismatch_does_not_qualify_fixture(self) -> None:
        workflow, ingestion, _manifest = self._advance_to_pending()
        receipt = ingestion.receipt
        self.assertIsNotNone(receipt)
        hashes = tuple(
            (item.role, "F" * 64 if item.role == "current_cover" else item.sha256_digest)
            for item in receipt.audio  # type: ignore[union-attr]
        )
        mismatched = self._finalized(
            self._annotation(ingestion, source_hashes=hashes)
        )
        with self.assertRaisesRegex(ValidationError, "source hashes differ"):
            workflow.qualify_annotations((mismatched,), created_at=CREATED_AT)
        self.assertEqual(workflow.current.status, FixtureAdmissionStatus.ANNOTATION_PENDING)
        self.assertFalse(workflow.current.evaluation_permitted)

    def test_finalized_annotation_is_frozen_and_one_annotator_is_insufficient(self) -> None:
        ingestion, _manifest = self._ready_ingestion()
        finalized = self._finalized(self._annotation(ingestion))
        with self.assertRaises(FrozenInstanceError):
            finalized.notes = "mutated"  # type: ignore[misc]
        agreement = measure_annotation_agreement(
            "agreement-one-test-only",
            (finalized,),
            created_at=CREATED_AT,
        )
        self.assertEqual(agreement.status, AnnotationAgreementStatus.INSUFFICIENT_SAMPLE)
        self.assertEqual(agreement.to_dict()["statistical_claim"], "NONE_INSUFFICIENT_SAMPLE")
        self.assertTrue(
            all(value is None for value in agreement.to_dict()["disagreement_samples"].values())  # type: ignore[union-attr]
        )

    def test_two_annotators_produce_descriptive_uncalibrated_spreads_only(self) -> None:
        ingestion, _manifest = self._ready_ingestion()
        first = self._finalized(self._annotation(ingestion, annotator="annotator-alpha"))
        second = self._finalized(
            self._annotation(
                ingestion,
                annotator="annotator-beta",
                offset=10,
            )
        )
        agreement = measure_annotation_agreement(
            "agreement-two-test-only",
            (first, second),
            created_at=CREATED_AT,
        )
        payload = agreement.to_dict()
        self.assertEqual(agreement.status, AnnotationAgreementStatus.MEASURED_UNCALIBRATED)
        self.assertEqual(agreement.annotator_count, 2)
        self.assertEqual(
            set(payload["disagreement_samples"].values()),  # type: ignore[union-attr]
            {10},
        )
        self.assertEqual(payload["calibration_status"], "UNCALIBRATED")
        self.assertEqual(payload["statistical_claim"], "NONE_DESCRIPTIVE_SPREAD_ONLY")

    def test_audio_outside_private_root_is_rejected(self) -> None:
        private = self.private_root / "private"
        outside = self.private_root / "outside"
        private.mkdir()
        outside.mkdir()
        manifest, _manifest_path = phase2e_manifest(outside, fixture_id=FIXTURE_ID)
        for role in ("original_vocal", "current_cover", "corrected_guide"):
            metadata = manifest[role]  # type: ignore[assignment]
            metadata["private_path"] = str((outside / metadata["filename"]).resolve())  # type: ignore[index]
        registry = RealFixtureRegistry(
            private_root=private.resolve(),
            repository_root=self.repository_root,
        )
        with self.assertRaisesRegex(ValidationError, "outside the configured private root"):
            registry.ingest_manifest(
                manifest,
                manifest_path=(private / "fixture.json").resolve(),
            )

    def test_repository_manifest_path_is_rejected(self) -> None:
        registry = RealFixtureRegistry(
            private_root=self.repository_root.parent.resolve(),
            repository_root=self.repository_root,
        )
        repository_manifest = (
            self.repository_root
            / "runtime-profiles"
            / "rvc-v2-f0"
            / "easy-real-fixture-requirement.json"
        ).resolve()
        with self.assertRaisesRegex(ValidationError, "cannot be stored inside the repository"):
            registry.ingest(repository_manifest)


if __name__ == "__main__":
    unittest.main()
