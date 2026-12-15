from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

from vocal_repairer.calibration import (
    AnnotationLedger,
    CalibrationDataset,
    CalibrationDatasetStatus,
    CalibrationRecord,
    CalibrationRunManifest,
    CalibrationRunStatus,
    CalibrationSplit,
    CodeIdentity,
    CodeTreeState,
    DatasetMembership,
    HumanFixtureAnnotation,
    VersionedAnnotationLabel,
)
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.quality import (
    CalibrationStatus,
    EvaluatorEvidence,
    EvaluatorEvidenceStatus,
    EvaluatorObservation,
)
from vocal_repairer.qualification import PHASE2E_QUALIFICATION_REGISTRY, phase2e_qualification_matrix
from vocal_repairer.real_fixtures import (
    REAL_FIXTURE_SCHEMA_VERSION,
    FixtureAudioReceipt,
    FixtureIngestionStatus,
    FixtureQualificationReceipt,
)


def digest(value: int) -> str:
    return f"{value:064X}"


def annotation(
    *,
    version: int = 1,
    supersedes: str | None = None,
    identity: str | None = None,
    fixture_id: str = "fixture-easy",
    annotation_id: str | None = None,
    source_audio_hashes: tuple[tuple[str, str], ...] | None = None,
) -> HumanFixtureAnnotation:
    return HumanFixtureAnnotation(
        annotation_id or f"annotation-{version}",
        version,
        supersedes,
        fixture_id,
        identity or digest(1),
        source_audio_hashes or (
            ("original_vocal", digest(2)),
            ("current_cover", digest(3)),
            ("corrected_guide", digest(4)),
        ),
        "annotator-alpha",
        "vocal-repairer.fixture-span-annotation",
        "1.0.0",
        f"2026-08-28T16:0{version}:00+09:00",
        "sample-half-open/1",
        48_000,
        9_600,
        SampleSpan(3_200, 3_500),
        SampleSpan(3_100, 3_600),
        SampleSpan(3_000, 3_700),
        SampleSpan(2_500, 2_800),
        SampleSpan(4_000, 4_300),
        SampleSpan(2_800, 4_000),
        "corrected-guide:fixture-easy",
        VersionedAnnotationLabel("contamination-severity", "1.0", "MEDIUM"),
        VersionedAnnotationLabel("annotation-confidence", "1.0", "HIGH"),
        (VersionedAnnotationLabel("boundary-naturalness", "1.0", "REVIEW_REQUIRED"),),
    )


def f0_evidence(*, candidate: str = "candidate-1", measured: bool = True) -> EvaluatorEvidence:
    observations = (
        EvaluatorObservation("target_f0", "Hz", (220.0, 221.0)),
        EvaluatorObservation("candidate_f0", "Hz", (220.0, 222.0)),
        EvaluatorObservation("target_vuv", "binary", (1, 1)),
        EvaluatorObservation("candidate_vuv", "binary", (1, 1)),
        EvaluatorObservation("voiced_mask", "binary", (1, 1)),
        EvaluatorObservation("f0_error", "cents_absolute", (0.0, 7.8)),
        EvaluatorObservation("contour_similarity", "pearson_log2_f0", (1.0,)),
        EvaluatorObservation("confidence", "shared_voiced_frame_fraction", (1.0,)),
    ) if measured else ()
    return EvaluatorEvidence(
        "vocal-repairer.evaluator.f0.zero-crossing-qualification",
        "1.0.0",
        EvaluatorEvidenceStatus.MEASURED if measured else EvaluatorEvidenceStatus.NOT_EVALUATED,
        candidate,
        "execution-1",
        digest(10),
        digest(11),
        "vocal-repairer.evaluator.f0-comparison/1.0",
        "phase2d-uncalibrated/1",
        CalibrationStatus.UNCALIBRATED,
        "2026-08-28T16:10:00+09:00",
        observations,
        () if measured else (("capability", "F0_CONTOUR_COMPARISON"),),
        None if measured else "target unavailable",
    )


def calibration_record(evidence: EvaluatorEvidence, *, split: CalibrationSplit = CalibrationSplit.CALIBRATION) -> CalibrationRecord:
    return CalibrationRecord(
        "record-1",
        "fixture-easy",
        digest(1),
        digest(5),
        evidence.candidate_id,
        "candidate-family-rvc-v2-profile-1",
        "singer-group-a",
        "song-group-a",
        split,
        "evaluation-record-1",
        digest(6),
        evidence.evaluator_id,
        evidence.evaluator_version,
        evidence.metric_version,
        evidence.threshold_version or "phase2d-uncalibrated/1",
        evidence.evidence_hash,
        evidence.input_hash,
        evidence.output_hash,
        (annotation().annotation_hash,),
        DatasetMembership.INCLUDED,
        (),
        "2026-08-28T16:11:00+09:00",
    )


def calibration_components() -> tuple[
    tuple[CalibrationRecord, ...],
    tuple[FixtureQualificationReceipt, ...],
    tuple[EvaluatorEvidence, ...],
    tuple[HumanFixtureAnnotation, ...],
    dict[str, str],
]:
    records: list[CalibrationRecord] = []
    receipts: list[FixtureQualificationReceipt] = []
    evidence_values: list[EvaluatorEvidence] = []
    annotations: list[HumanFixtureAnnotation] = []
    evaluation_hashes: dict[str, str] = {}
    for index, split in enumerate(CalibrationSplit, start=1):
        fixture_id = f"fixture-{index}"
        identity = digest(100 + index)
        source_audio_hashes = (
            ("original_vocal", digest(200 + index * 10)),
            ("current_cover", digest(201 + index * 10)),
            ("corrected_guide", digest(202 + index * 10)),
        )
        receipt = FixtureQualificationReceipt(
            fixture_id,
            REAL_FIXTURE_SCHEMA_VERSION,
            FixtureIngestionStatus.READY_PRIVATE,
            digest(300 + index),
            identity,
            digest(310 + index),
            digest(320 + index),
            digest(330 + index),
            tuple(
                FixtureAudioReceipt(role, audio_hash, digest(400 + index * 10 + offset), 19_244, 48_000, 1, 9_600)
                for offset, (role, audio_hash) in enumerate(source_audio_hashes)
            ),
            True,
            ("TEST_ONLY_SYNTHETIC_RECEIPT", "READY_FOR_CALIBRATION"),
        )
        human_annotation = annotation(
            fixture_id=fixture_id,
            identity=identity,
            annotation_id=f"annotation-{index}",
            source_audio_hashes=source_audio_hashes,
        )
        evidence = f0_evidence(candidate=f"candidate-{index}")
        evaluation_id = f"evaluation-{index}"
        evaluation_hash = digest(120 + index)
        base = CalibrationRecord(
            record_id=f"record-{index}",
            fixture_id=fixture_id,
            fixture_identity_sha256=identity,
            fixture_receipt_sha256=receipt.receipt_sha256,
            candidate_id=evidence.candidate_id,
            candidate_family_id=f"candidate-family-{index}",
            singer_group_id=f"singer-{index}",
            song_group_id=f"song-{index}",
            split=split,
            evaluation_record_id=evaluation_id,
            evaluation_record_sha256=evaluation_hash,
            evaluator_id=evidence.evaluator_id,
            evaluator_version=evidence.evaluator_version,
            metric_version=evidence.metric_version,
            threshold_version=evidence.threshold_version or "phase2d-uncalibrated/1",
            evaluator_evidence_hash=evidence.evidence_hash,
            input_hash=evidence.input_hash,
            output_hash=evidence.output_hash,
            annotation_hashes=(human_annotation.annotation_hash,),
            membership=DatasetMembership.INCLUDED,
            exclusion_reasons=(),
            created_at="2026-08-28T16:11:00+09:00",
        )
        records.append(
            base
        )
        receipts.append(receipt)
        evidence_values.append(evidence)
        annotations.append(human_annotation)
        evaluation_hashes[evaluation_id] = evaluation_hash
    return tuple(records), tuple(receipts), tuple(evidence_values), tuple(annotations), evaluation_hashes


def split_records() -> tuple[CalibrationRecord, CalibrationRecord, CalibrationRecord]:
    return calibration_components()[0]  # type: ignore[return-value]


def prepared_dataset(records: tuple[CalibrationRecord, ...] | None = None) -> CalibrationDataset:
    default_records, receipts, evidence, annotations, evaluation_hashes = calibration_components()
    values = records or default_records
    return CalibrationDataset(
        "phase2e-real-calibration",
        "1.0.0",
        CalibrationDatasetStatus.PREPARED_UNCALIBRATED,
        "2026-08-28T16:20:00+09:00",
        tuple((receipt.fixture_id, receipt.receipt_sha256) for receipt in receipts),
        values,
        (),
        resolved_fixture_receipts=receipts,
        resolved_evidence=evidence,
        resolved_annotations=annotations,
        resolved_evaluation_record_hashes=evaluation_hashes,
        qualification_registry=PHASE2E_QUALIFICATION_REGISTRY,
    )


class Phase2EAnnotationTests(unittest.TestCase):
    def test_annotation_versions_are_immutable_and_hash_chained(self) -> None:
        first = annotation()
        second = annotation(version=2, supersedes=first.annotation_hash)
        ledger = AnnotationLedger()
        ledger.append(first)
        ledger.append(second)
        self.assertNotEqual(first.annotation_hash, second.annotation_hash)
        self.assertEqual(second.to_dict()["supersedes_annotation_hash"], first.annotation_hash)

    def test_annotation_predecessor_and_source_change_fail_closed(self) -> None:
        first = annotation()
        ledger = AnnotationLedger()
        ledger.append(first)
        with self.assertRaisesRegex(ConflictError, "predecessor"):
            ledger.append(annotation(version=2, supersedes=digest(999)))
        changed = annotation(version=2, supersedes=first.annotation_hash, identity=digest(998))
        with self.assertRaisesRegex(ConflictError, "source identity changed"):
            ledger.append(changed)

    def test_annotation_span_and_timestamp_validation(self) -> None:
        with self.assertRaisesRegex(ValidationError, "coarse_phone_span"):
            replace(annotation(), coarse_phone_span=SampleSpan(3_300, 3_600))
        with self.assertRaisesRegex(ValidationError, "timezone"):
            replace(annotation(), annotated_at="2026-08-28T16:00:00")


class Phase2ECalibrationRecordTests(unittest.TestCase):
    def test_record_references_authoritative_f0_evidence_without_copying_vectors(self) -> None:
        evidence = f0_evidence()
        record = calibration_record(evidence)
        required = (
            "target_f0", "candidate_f0", "target_vuv", "candidate_vuv",
            "voiced_mask", "f0_error", "contour_similarity", "confidence",
        )
        record.validate_evidence(
            evidence,
            resolved_evaluation_record_sha256=record.evaluation_record_sha256,
            required_observations=required,
        )
        payload = json.dumps(record.to_dict())
        self.assertNotIn("target_f0", payload)
        self.assertNotIn("candidate_f0", payload)

    def test_not_evaluated_evidence_cannot_enter_calibration(self) -> None:
        evidence = f0_evidence(measured=False)
        record = calibration_record(evidence)
        with self.assertRaisesRegex(ValidationError, "requires MEASURED"):
            record.validate_evidence(
                evidence,
                resolved_evaluation_record_sha256=record.evaluation_record_sha256,
                required_observations=("target_f0",),
            )

    def test_stale_evaluation_or_evaluator_version_is_rejected(self) -> None:
        evidence = f0_evidence()
        record = calibration_record(evidence)
        with self.assertRaisesRegex(ValidationError, "evaluation record hash mismatch"):
            record.validate_evidence(
                evidence,
                resolved_evaluation_record_sha256=digest(999),
                required_observations=("target_f0",),
            )
        stale = replace(record, evaluator_version="stale/1")
        with self.assertRaisesRegex(ValidationError, "stale or mismatched"):
            stale.validate_evidence(
                evidence,
                resolved_evaluation_record_sha256=stale.evaluation_record_sha256,
                required_observations=("target_f0",),
            )

    def test_missing_required_observation_is_rejected(self) -> None:
        evidence = f0_evidence()
        record = calibration_record(evidence)
        with self.assertRaisesRegex(ValidationError, "missing required observations"):
            record.validate_evidence(
                evidence,
                resolved_evaluation_record_sha256=record.evaluation_record_sha256,
                required_observations=("target_f0", "not_present"),
            )


class Phase2ELeakageAndManifestTests(unittest.TestCase):
    def test_phase2e_schemas_are_strict_and_reference_only_local_contracts(self) -> None:
        root = Path(__file__).resolve().parents[1]
        names = (
            "fixture-annotation.schema.json",
            "fixture-qualification-receipt.schema.json",
            "evaluator-calibration-dataset-v2.schema.json",
            "calibration-run-manifest.schema.json",
            "evaluator-qualification-profile.schema.json",
            "evaluator-qualification-matrix.schema.json",
        )
        documents = {
            name: json.loads((root / "schemas" / name).read_text(encoding="utf-8"))
            for name in names
        }
        self.assertEqual(len({document["$id"] for document in documents.values()}), len(names))

        def references(value: object):
            if isinstance(value, dict):
                reference = value.get("$ref")
                if isinstance(reference, str):
                    yield reference
                for child in value.values():
                    yield from references(child)
            elif isinstance(value, list):
                for child in value:
                    yield from references(child)

        for name, document in documents.items():
            self.assertFalse(document["additionalProperties"], name)
            self.assertEqual(set(document["required"]), set(document["properties"]), name)
            for reference in references(document):
                target = reference.partition("#")[0]
                if target:
                    self.assertFalse(target.startswith(("http://", "https://")), reference)
                    self.assertTrue((root / "schemas" / target).is_file(), reference)

    def _assert_leakage(self, field: str) -> None:
        records = list(split_records())
        records[1] = replace(records[1], **{field: getattr(records[0], field)})
        with self.assertRaisesRegex(ValidationError, f"{field} leakage"):
            prepared_dataset(tuple(records))

    def test_singer_leakage_is_rejected(self) -> None:
        self._assert_leakage("singer_group_id")

    def test_song_leakage_is_rejected(self) -> None:
        self._assert_leakage("song_group_id")

    def test_candidate_family_leakage_is_rejected(self) -> None:
        self._assert_leakage("candidate_family_id")

    def test_fixture_identity_leakage_is_rejected(self) -> None:
        self._assert_leakage("fixture_identity_sha256")

    def test_prepared_dataset_requires_resolved_reference_closure(self) -> None:
        records = split_records()
        with self.assertRaisesRegex(ValidationError, "resolved reference closure"):
            CalibrationDataset(
                "phase2e-unresolved",
                "1.0.0",
                CalibrationDatasetStatus.PREPARED_UNCALIBRATED,
                "2026-08-28T16:20:00+09:00",
                tuple((record.fixture_id, record.fixture_receipt_sha256) for record in records),
                records,
                (),
            )

    def test_receipt_and_threshold_reference_mismatches_fail_closed(self) -> None:
        records = list(split_records())
        records[0] = replace(records[0], fixture_receipt_sha256=digest(999))
        with self.assertRaisesRegex(ValidationError, "fixture receipt hash mismatch"):
            prepared_dataset(tuple(records))
        records = list(split_records())
        records[0] = replace(records[0], threshold_version="stale-threshold/1")
        with self.assertRaisesRegex(ValidationError, "stale or mismatched"):
            prepared_dataset(tuple(records))

    def test_run_manifest_exposes_only_calibration_split_for_threshold_fit(self) -> None:
        dataset = prepared_dataset()
        run = CalibrationRunManifest(
            "phase2e-run-1",
            "1.0.0",
            CalibrationRunStatus.READY_UNCALIBRATED,
            dataset,
            (("vocal-repairer.evaluator.f0.zero-crossing-qualification", "1.0.0"),),
            ("vocal-repairer.evaluator.f0-comparison/1.0",),
            ("phase2d-uncalibrated/1",),
            CodeIdentity(
                "ca9aab769a329787f963688824d56dc76728c973",
                CodeTreeState.DIRTY_UNCOMMITTED,
                digest(200),
                "vocal-repairer.phase2e.calibration/1",
            ),
            "2026-08-28T16:30:00+09:00",
            (),
        )
        payload = run.to_dict()
        self.assertEqual(payload["threshold_fit_consumable_record_ids"], payload["calibration_record_ids"])
        self.assertTrue(payload["validation_locked"])
        self.assertTrue(payload["holdout_locked"])
        self.assertIsNone(payload["output_threshold_version"])
        self.assertEqual(payload["threshold_outputs"], [])
        self.assertEqual(payload["calibration_status"], "UNCALIBRATED")

    def test_run_manifest_versions_must_equal_prepared_dataset(self) -> None:
        dataset = prepared_dataset()
        with self.assertRaisesRegex(ValidationError, "evaluator versions differ"):
            CalibrationRunManifest(
                "phase2e-run-stale",
                "1.0.0",
                CalibrationRunStatus.READY_UNCALIBRATED,
                dataset,
                (("stale-evaluator", "1.0.0"),),
                ("vocal-repairer.evaluator.f0-comparison/1.0",),
                ("phase2d-uncalibrated/1",),
                CodeIdentity(
                    "ca9aab769a329787f963688824d56dc76728c973",
                    CodeTreeState.DIRTY_UNCOMMITTED,
                    digest(202),
                    "vocal-repairer.phase2e.calibration/1",
                ),
                "2026-08-28T16:30:00+09:00",
                (),
            )

    def test_blocked_dataset_and_run_claim_no_observations_or_threshold(self) -> None:
        dataset = CalibrationDataset(
            "phase2e-blocked",
            "1.0.0",
            CalibrationDatasetStatus.BLOCKED_MISSING_REAL_FIXTURE,
            "2026-08-28T16:31:00+09:00",
            (),
            (),
            ("REAL_EASY_FIXTURE_MISSING_AUDIO",),
        )
        run = CalibrationRunManifest(
            "phase2e-blocked-run",
            "1.0.0",
            CalibrationRunStatus.BLOCKED_MISSING_REAL_FIXTURE,
            dataset,
            (("vocal-repairer.evaluator.f0.zero-crossing-qualification", "1.0.0"),),
            ("vocal-repairer.evaluator.f0-comparison/1.0",),
            (),
            CodeIdentity(
                "ca9aab769a329787f963688824d56dc76728c973",
                CodeTreeState.DIRTY_UNCOMMITTED,
                digest(201),
                "vocal-repairer.phase2e.calibration/1",
            ),
            "2026-08-28T16:32:00+09:00",
            ("REAL_EASY_FIXTURE_MISSING_AUDIO",),
        )
        self.assertEqual(dataset.to_dict()["records"], [])
        self.assertEqual(run.to_dict()["threshold_outputs"], [])
        self.assertEqual(run.to_dict()["statistical_claim"], "NONE_NO_THRESHOLD_FIT_EXECUTED")

    def test_machine_qualification_matrix_matches_code_and_keeps_gate_denied(self) -> None:
        root = Path(__file__).resolve().parents[1]
        stored = json.loads(
            (root / "runtime-profiles" / "quality-evaluators" / "phase2e-qualification-matrix.json").read_text(encoding="utf-8")
        )
        self.assertEqual(stored, phase2e_qualification_matrix())
        self.assertEqual([profile["capability_status"] for profile in stored["profiles"]], [
            "UNAVAILABLE", "EXPERIMENTAL", "BLOCKED", "UNAVAILABLE", "EXPERIMENTAL"
        ])
        self.assertTrue(all(profile["production_ready"] is False for profile in stored["profiles"]))
        self.assertFalse(stored["production_gate"]["checkpoint_loading_permitted"])
        self.assertFalse(stored["production_gate"]["production_approved"])
        self.assertEqual(stored["production_gate"]["load_authority"], "DENIED")

    def test_machine_blocked_dataset_and_run_are_replayable_and_source_bound(self) -> None:
        root = Path(__file__).resolve().parents[1]
        profile_root = root / "runtime-profiles" / "quality-evaluators"
        stored_dataset = json.loads(
            (profile_root / "phase2e-calibration-dataset.json").read_text(encoding="utf-8")
        )
        blockers = tuple(stored_dataset["blockers"])
        dataset = CalibrationDataset(
            stored_dataset["dataset_id"],
            stored_dataset["dataset_version"],
            CalibrationDatasetStatus(stored_dataset["status"]),
            stored_dataset["created_at"],
            (),
            (),
            blockers,
        )
        self.assertEqual(stored_dataset, dataset.to_dict())

        stored_run = json.loads(
            (profile_root / "phase2e-calibration-run.json").read_text(encoding="utf-8")
        )
        # This is immutable evidence from a historical dirty tree, not a run of
        # today's checkout. Never rewrite its source identity to make it current.
        self.assertEqual(stored_run["code_identity"], {
            "head_commit": "ca9aab769a329787f963688824d56dc76728c973",
            "tree_state": "DIRTY_UNCOMMITTED",
            "source_tree_sha256": "B34F0C2E3AD7D14DE2A1675DABADF44EB30D5C2767E070039E63A6DA81994787",
            "implementation_version": "vocal-repairer.phase2e.calibration/1.0.0",
        })
        run = CalibrationRunManifest(
            stored_run["run_id"],
            stored_run["run_version"],
            CalibrationRunStatus(stored_run["status"]),
            dataset,
            tuple(stored_run["evaluator_versions"].items()),
            tuple(stored_run["metric_versions"]),
            tuple(stored_run["input_threshold_versions"]),
            CodeIdentity(
                stored_run["code_identity"]["head_commit"],
                CodeTreeState(stored_run["code_identity"]["tree_state"]),
                stored_run["code_identity"]["source_tree_sha256"],
                stored_run["code_identity"]["implementation_version"],
            ),
            stored_run["generated_at"],
            tuple(stored_run["blockers"]),
        )
        self.assertEqual(stored_run, run.to_dict())
        self.assertEqual(run.status, CalibrationRunStatus.BLOCKED_MISSING_REAL_FIXTURE)
        self.assertEqual(stored_run["threshold_outputs"], [])
        changed_code = replace(run.code_identity, source_tree_sha256=digest(999))
        self.assertNotEqual(replace(run, code_identity=changed_code).manifest_sha256,
                            stored_run["manifest_sha256"])


if __name__ == "__main__":
    unittest.main()
