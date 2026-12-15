from __future__ import annotations

import json
from pathlib import Path
import unittest

from vocal_repairer.fixture_admission import (
    FixtureAdmissionRecord,
    FixtureAdmissionStatus,
)
from vocal_repairer.qualification import phase2f_qualification_matrix
from vocal_repairer.real_benchmarks import phase2f_real_evaluation_contract


class Phase2FMachineStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.profile_root = cls.root / "runtime-profiles" / "quality-evaluators"

    def _load(self, name: str) -> dict[str, object]:
        return json.loads((self.profile_root / name).read_text(encoding="utf-8"))

    def test_capability_matrix_is_replayable_and_every_production_gate_is_closed(self) -> None:
        stored = self._load("phase2f-qualification-matrix.json")

        self.assertEqual(stored, phase2f_qualification_matrix())
        by_kind = {profile["kind"]: profile for profile in stored["profiles"]}
        self.assertEqual(by_kind["F0"]["capability_status"], "EXPERIMENTAL")
        self.assertEqual(by_kind["F0"]["calibration_status"], "UNCALIBRATED")
        self.assertEqual(by_kind["BOUNDARY"]["capability_status"], "EXPERIMENTAL")
        self.assertEqual(by_kind["BOUNDARY"]["calibration_status"], "UNCALIBRATED")
        self.assertEqual(by_kind["PHONEME"]["capability_status"], "UNAVAILABLE")
        self.assertEqual(by_kind["SINGER_SIMILARITY"]["capability_status"], "BLOCKED")
        self.assertEqual(by_kind["BACKING_PRESERVATION"]["capability_status"], "UNAVAILABLE")
        self.assertTrue(all(profile["production_ready"] is False for profile in stored["profiles"]))
        self.assertEqual(
            stored["production_gate"],
            {
                "checkpoint_loading_permitted": False,
                "production_approved": False,
                "load_authority": "DENIED",
                "network_isolation": "PARTIAL_BLOCKED",
                "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
            },
        )

    def test_real_evaluation_contract_is_model_free_uncalibrated_and_replayable(self) -> None:
        stored = self._load("phase2f-real-evaluation-contract.json")

        self.assertEqual(stored, phase2f_real_evaluation_contract())
        f0 = stored["required_observations"][
            "vocal-repairer.evaluator.f0.zero-crossing-qualification"
        ]
        self.assertIn("invalid_frame_count", f0)
        self.assertIn("vuv_mismatch_rate", f0)
        self.assertEqual(
            stored["threshold_policy"],
            "MEASURE_ONLY_UNCALIBRATED_NO_ACCEPTANCE_THRESHOLD",
        )
        self.assertNotIn("threshold_value", stored)

    def test_authoritative_fixture_state_is_missing_audio_and_claims_no_evidence(self) -> None:
        stored = self._load("phase2f-real-fixture-admission.json")
        record = FixtureAdmissionRecord(
            record_id=stored["record_id"],
            admission_id=stored["admission_id"],
            fixture_id=stored["fixture_id"],
            fixture_version=stored["fixture_version"],
            status=FixtureAdmissionStatus(stored["status"]),
            previous_record_sha256=stored["previous_record_sha256"],
            manifest_sha256=stored["manifest_sha256"],
            fixture_receipt_sha256=stored["fixture_receipt_sha256"],
            fixture_identity_sha256=stored["fixture_identity_sha256"],
            canonical_pcm_identity_sha256=stored["canonical_pcm_identity_sha256"],
            source_provenance_verification_sha256=stored[
                "source_provenance_verification_sha256"
            ],
            rights_verification_sha256=stored["rights_verification_sha256"],
            annotation_hashes=tuple(stored["annotation_hashes"]),
            annotation_finalization_hashes=tuple(
                stored["annotation_finalization_hashes"]
            ),
            created_at=stored["created_at"],
            reason_codes=tuple(stored["reason_codes"]),
            schema_version=stored["schema_version"],
        )

        self.assertEqual(record.to_dict(), stored)
        self.assertEqual(record.status, FixtureAdmissionStatus.MISSING_AUDIO)
        self.assertFalse(record.evaluation_permitted)
        self.assertIsNone(record.fixture_identity_sha256)
        self.assertEqual(record.annotation_hashes, ())
        self.assertFalse(stored["model_inference_permitted"])
        self.assertFalse(stored["checkpoint_loading_permitted"])
        self.assertFalse(stored["production_approved"])
        self.assertEqual(stored["load_authority"], "DENIED")


if __name__ == "__main__":
    unittest.main()
