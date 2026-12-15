from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.evaluators import PHASE2D_EVALUATOR_REGISTRY
from vocal_repairer.real_fixtures import FixtureIngestionStatus, RealFixtureRegistry

from tests.helpers import wav_fixture


def audio_metadata(path: Path, payload: bytes, *, sample_rate: int, channels: int = 1) -> dict[str, object]:
    path.write_bytes(payload)
    return {
        "filename": path.name,
        "private_path": path.name,
        "rights_owner": "test fixture owner",
        "source": "user-controlled test fixture",
        "sha256": sha256(payload).hexdigest().upper(),
        "byte_size": len(payload),
        "sample_rate": sample_rate,
        "channels": channels,
        "internal_testing_permitted": True,
        "public_distribution_permitted": False,
    }


def ready_manifest(root: Path, *, fixture_id: str = "easy_private_test") -> tuple[dict[str, object], Path]:
    original = wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=220)
    current = wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330)
    guide = wav_fixture(sample_rate=48_000, seconds=1_000 / 48_000, frequency_hz=220)
    manifest_path = root / "fixture.json"
    manifest: dict[str, object] = {
        "schema_version": "vocal-repairer.real-repair-fixture/1.1",
        "fixture_id": fixture_id,
        "display_name": "private easy pronunciation fixture",
        "semantic_case": "いーじー to いーいー",
        "fixture_status": "READY_PRIVATE",
        "audio_present": True,
        "repository_storage_permitted": False,
        "redistribution_permitted": False,
        "rights_status": "confirmed_private_test",
        "original_vocal": audio_metadata(root / "original.wav", original, sample_rate=48_000),
        "current_cover": audio_metadata(root / "current.wav", current, sample_rate=48_000),
        "corrected_guide": audio_metadata(root / "guide.wav", guide, sample_rate=48_000),
        "target_span": {"start_sample": 3_000, "end_sample": 4_000, "sample_rate": 48_000},
        "singer": "private-test-singer",
        "lyrics": {"source_text": "いーじー", "target_text": "いーいー", "language": "ja"},
        "phone_sequence": {"phone_set": "fixture-defined", "source": ["i", "j", "i"], "target": ["i", "i"]},
        "semantic_span": {"start_sample": 3_200, "end_sample": 3_500, "sample_rate": 48_000},
        "coarse_phone_span": {"start_sample": 3_100, "end_sample": 3_600, "sample_rate": 48_000},
        "acoustic_contamination_span": {"start_sample": 3_000, "end_sample": 3_700, "sample_rate": 48_000},
        "anchors": {
            "left": {"start_sample": 2_500, "end_sample": 2_800, "sample_rate": 48_000},
            "right": {"start_sample": 4_000, "end_sample": 4_300, "sample_rate": 48_000},
        },
        "blend_span": {"start_sample": 2_800, "end_sample": 4_000, "sample_rate": 48_000},
        "donor_metadata": {"kind": "corrected_guide", "alignment": "fixture_author_supplied"},
        "recording_condition": {"signal": "isolated_dry_vocal", "environment": "private_test"},
        "acceptance_dimensions": ["pronunciation", "pitch", "timing", "identity", "boundary_naturalness"],
        "execution_status": "ready_private",
    }
    return manifest, manifest_path


class Phase2DRealFixtureTests(unittest.TestCase):
    def test_valid_private_fixture_is_hash_rights_format_and_span_verified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = ready_manifest(Path(directory))
            result = RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)
        self.assertEqual(result.status, FixtureIngestionStatus.READY_PRIVATE)
        self.assertTrue(result.executable)
        self.assertEqual(len(result.audio), 3)
        self.assertEqual(len(result.identity_sha256 or ""), 64)

    def test_hash_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = ready_manifest(Path(directory))
            manifest["current_cover"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValidationError, "SHA-256 mismatch"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_rights_missing_fails_before_audio_qualification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = ready_manifest(Path(directory))
            manifest["rights_status"] = "unknown"
            with self.assertRaisesRegex(ValidationError, "confirmed private-test rights"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_span_out_of_bounds_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = ready_manifest(Path(directory))
            manifest["blend_span"] = {"start_sample": 2_800, "end_sample": 12_000, "sample_rate": 48_000}
            manifest["anchors"]["right"] = {"start_sample": 12_000, "end_sample": 12_100, "sample_rate": 48_000}
            with self.assertRaisesRegex(ValidationError, "duration does not cover fixture spans"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_duplicate_audio_span_identity_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, path = ready_manifest(root)
            registry = RealFixtureRegistry()
            registry.ingest_manifest(manifest, manifest_path=path)
            duplicate = deepcopy(manifest)
            duplicate["fixture_id"] = "easy_private_duplicate"
            with self.assertRaisesRegex(ConflictError, "duplicate real fixture audio/span identity"):
                registry.ingest_manifest(duplicate, manifest_path=path)

    def test_missing_audio_fixture_remains_non_executable(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = (root / "runtime-profiles" / "rvc-v2-f0" / "easy-real-fixture-requirement.json").resolve()
        result = RealFixtureRegistry().ingest(path)
        self.assertEqual(result.status, FixtureIngestionStatus.MISSING_AUDIO)
        self.assertFalse(result.executable)
        self.assertIn("EVIDENCE_INCOMPLETE", result.reason_codes)


class Phase2DCapabilityAndCalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]

    def test_capability_matrix_matches_runtime_registry_and_keeps_gate_denied(self) -> None:
        matrix = json.loads(
            (self.root / "runtime-profiles" / "quality-evaluators" / "phase2d-capability-matrix.json").read_text(encoding="utf-8")
        )
        observed = [descriptor.to_dict() for descriptor in PHASE2D_EVALUATOR_REGISTRY.descriptors]
        self.assertEqual([entry["descriptor"] for entry in matrix["evaluators"]], observed)
        self.assertTrue(all(entry["production_ready"] is False for entry in matrix["evaluators"]))
        self.assertEqual(matrix["production_gate"]["network_isolation"], "PARTIAL_BLOCKED")
        self.assertFalse(matrix["production_gate"]["checkpoint_loading_permitted"])
        self.assertFalse(matrix["production_gate"]["production_approved"])
        self.assertEqual(matrix["production_gate"]["load_authority"], "DENIED")

    def test_calibration_manifest_contains_no_invented_threshold_or_observation(self) -> None:
        manifest = json.loads(
            (self.root / "runtime-profiles" / "quality-evaluators" / "phase2d-calibration-dataset.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["status"], "BLOCKED_MISSING_REAL_FIXTURE")
        self.assertEqual(manifest["records"], [])
        self.assertEqual(manifest["fixture_ids"], [])
        self.assertFalse(manifest["threshold_policy"]["numeric_thresholds_defined"])
        self.assertEqual(manifest["threshold_policy"]["calibration_status"], "UNCALIBRATED")

    def test_new_schemas_are_strict_and_all_local_references_exist(self) -> None:
        names = (
            "evaluator-evidence.schema.json",
            "evaluator-capability-matrix.schema.json",
            "evaluator-calibration-dataset.schema.json",
            "external-evaluator-request.schema.json",
            "external-evaluator-response.schema.json",
        )
        documents = [json.loads((self.root / "schemas" / name).read_text(encoding="utf-8")) for name in names]
        self.assertEqual(len({document["$id"] for document in documents}), len(documents))
        self.assertTrue(all(document.get("additionalProperties") is False for document in documents))

        def references(value: object):
            if isinstance(value, dict):
                if isinstance(value.get("$ref"), str):
                    yield value["$ref"]
                for child in value.values():
                    yield from references(child)
            elif isinstance(value, list):
                for child in value:
                    yield from references(child)

        for document in documents:
            for reference in references(document):
                filename = reference.partition("#")[0]
                if filename:
                    self.assertTrue((self.root / "schemas" / filename).is_file(), filename)

    def test_ui_names_not_evaluated_uncalibrated_and_blocked_separately(self) -> None:
        js = (self.root / "src" / "vocal_repairer" / "static" / "app.js").read_text(encoding="utf-8")
        html = (self.root / "src" / "vocal_repairer" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="evaluatorEvidenceLabel"', html)
        self.assertIn("NOT_EVALUATED", js)
        self.assertIn("UNCALIBRATED", js)
        self.assertIn('=== "BLOCKED"', js)


if __name__ == "__main__":
    unittest.main()
