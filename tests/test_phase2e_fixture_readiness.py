from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from vocal_repairer.audio import decode_pcm16_wav
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.real_fixtures import FixtureIngestionStatus, RealFixtureRegistry

from tests.test_phase2d_fixtures import ready_manifest


def phase2e_manifest(root: Path, *, fixture_id: str = "easy_phase2e_private") -> tuple[dict[str, object], Path]:
    manifest, path = ready_manifest(root, fixture_id=fixture_id)
    manifest["schema_version"] = "vocal-repairer.real-repair-fixture/1.2"
    manifest["source_identity"] = {
        "source_id": "source-easy-001",
        "source_kind": "USER_RECORDING",
        "singer_id": manifest["singer"],
        "song_id": "song-easy-001",
        "recording_id": "recording-easy-001",
        "source_record_sha256": "1" * 64,
    }
    manifest["rights_evidence"] = {
        "evidence_id": "rights-easy-001",
        "reference": "private-rights-ledger:rights-easy-001",
        "document_sha256": "2" * 64,
        "scope": "PRIVATE_TEST_AND_CALIBRATION",
        "approved_by": "local-user",
        "approved_at": "2026-08-28T16:00:00+09:00",
        "approval_status": "APPROVED",
    }
    manifest["provenance"] = {
        "record_id": "provenance-easy-001",
        "record_version": "1.0.0",
        "record_sha256": "3" * 64,
        "created_by": "local-user",
        "created_at": "2026-08-28T16:01:00+09:00",
    }
    for role in ("original_vocal", "current_cover", "corrected_guide"):
        metadata = manifest[role]
        payload = (root / metadata["filename"]).read_bytes()
        metadata["source_sha256"] = sha256(payload).hexdigest().upper()
        metadata["frame_count"] = decode_pcm16_wav(payload).frame_count
    return manifest, path


class Phase2EFixtureReadinessTests(unittest.TestCase):
    def test_rights_cleared_fixture_produces_redacted_calibration_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = phase2e_manifest(Path(directory))
            result = RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)
        self.assertEqual(result.status, FixtureIngestionStatus.READY_PRIVATE)
        self.assertTrue(result.executable)
        self.assertTrue(result.calibration_ready)
        self.assertIsNotNone(result.receipt)
        self.assertTrue(all(not hasattr(item, "audio") for item in result.receipt.audio))
        receipt = result.receipt.to_dict()
        self.assertEqual(len(receipt["receipt_sha256"]), 64)
        self.assertEqual(len(receipt["rights_evidence_sha256"]), 64)
        serialized = json.dumps(receipt, ensure_ascii=False)
        self.assertNotIn("private_path", serialized)
        self.assertNotIn(str(path.parent), serialized)
        self.assertIn("RIGHTS_EVIDENCE_BOUND", result.reason_codes)

    def test_confirmed_status_without_rights_evidence_fails_before_audio_use(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = phase2e_manifest(Path(directory))
            manifest["rights_evidence"] = None
            with self.assertRaisesRegex(ValidationError, "rights_evidence fields"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_invalid_rights_evidence_hash_and_scope_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = phase2e_manifest(Path(directory))
            manifest["rights_evidence"]["document_sha256"] = "unknown"
            with self.assertRaisesRegex(ValidationError, "document_sha256"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)
            manifest, path = phase2e_manifest(Path(directory), fixture_id="easy_scope")
            manifest["rights_evidence"]["scope"] = "PRIVATE_TEST_ONLY"
            with self.assertRaisesRegex(ValidationError, "does not cover private calibration"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_audio_replacement_or_mutation_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, path = phase2e_manifest(root)
            current = root / manifest["current_cover"]["filename"]
            payload = bytearray(current.read_bytes())
            payload[-1] ^= 0x01
            current.write_bytes(payload)
            with self.assertRaisesRegex(ValidationError, "SHA-256 mismatch"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_truncated_audio_is_rejected_even_if_outer_hash_is_updated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, path = phase2e_manifest(root)
            current = root / manifest["current_cover"]["filename"]
            payload = current.read_bytes()[:-1]
            current.write_bytes(payload)
            metadata = manifest["current_cover"]
            metadata["sha256"] = sha256(payload).hexdigest().upper()
            metadata["byte_size"] = len(payload)
            with self.assertRaisesRegex(ValidationError, "not supported PCM16 WAV"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_declared_duration_and_source_identity_mismatch_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = phase2e_manifest(Path(directory))
            manifest["original_vocal"]["frame_count"] += 1
            with self.assertRaisesRegex(ValidationError, "duration/frame_count"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)
            manifest, path = phase2e_manifest(Path(directory), fixture_id="easy_singer")
            manifest["source_identity"]["singer_id"] = "other-singer"
            with self.assertRaisesRegex(ValidationError, "source identity singer"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_declared_executed_state_is_never_trusted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, path = phase2e_manifest(Path(directory))
            manifest["fixture_status"] = "EXECUTED"
            manifest["execution_status"] = "executed"
            with self.assertRaisesRegex(ValidationError, "cannot be trusted"):
                RealFixtureRegistry().ingest_manifest(manifest, manifest_path=path)

    def test_duplicate_content_identity_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, path = phase2e_manifest(root)
            registry = RealFixtureRegistry()
            registry.ingest_manifest(manifest, manifest_path=path)
            duplicate = deepcopy(manifest)
            duplicate["fixture_id"] = "easy_phase2e_duplicate"
            with self.assertRaisesRegex(ConflictError, "duplicate real fixture audio/span identity"):
                registry.ingest_manifest(duplicate, manifest_path=path)

    def test_missing_easy_fixture_remains_explicitly_non_calibratable(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = (root / "runtime-profiles" / "rvc-v2-f0" / "easy-real-fixture-requirement.json").resolve()
        result = RealFixtureRegistry().ingest(path)
        self.assertEqual(result.status, FixtureIngestionStatus.MISSING_AUDIO)
        self.assertFalse(result.executable)
        self.assertFalse(result.calibration_ready)
        self.assertIn("RIGHTS_UNCONFIRMED", result.reason_codes)
        self.assertIsNotNone(result.receipt)


if __name__ == "__main__":
    unittest.main()
