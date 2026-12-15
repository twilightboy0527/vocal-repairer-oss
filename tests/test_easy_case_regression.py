from __future__ import annotations

import json
import unittest
from pathlib import Path

from vocal_repairer.domain import HUTAO_KNOWN_SHA256


class EasyCaseRegressionContractTests(unittest.TestCase):
    def test_representative_case_is_registered_without_claiming_real_audio(self) -> None:
        manifest_path = Path(__file__).parent / "fixtures" / "easy_case" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["perceived_failure"], "いーじー")
        self.assertEqual(manifest["target_pronunciation"], "いーいー")
        self.assertEqual(manifest["rights_status"], "user_authorized_for_project_regression_2026-08-22")
        self.assertEqual(manifest["actual_audio_status"], "path_not_supplied")
        self.assertIn("blend_outside_samples_are_unchanged", manifest["phase_1_assertions"])
        self.assertEqual(len(HUTAO_KNOWN_SHA256), 64)


if __name__ == "__main__":
    unittest.main()

