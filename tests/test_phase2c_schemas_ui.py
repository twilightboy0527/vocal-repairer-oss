from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from vocal_repairer.domain import create_project_document


class Phase2CSchemaAndUiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]

    def test_phase2c_schemas_and_external_references_are_closed_locally(self) -> None:
        names = (
            "project-quality-state.schema.json",
            "candidate-evaluator.schema.json",
            "quality-benchmark-run.schema.json",
            "real-repair-fixture.schema.json",
        )
        schemas = {
            name: json.loads((self.root / "schemas" / name).read_text(encoding="utf-8"))
            for name in names
        }
        self.assertEqual(len({schema["$id"] for schema in schemas.values()}), len(schemas))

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

        for name, schema in schemas.items():
            for reference in references(schema):
                filename = reference.partition("#")[0]
                if filename:
                    self.assertTrue((self.root / "schemas" / filename).is_file(), (name, reference))

        project_schema = json.loads(
            (self.root / "schemas" / "project.schema.json").read_text(encoding="utf-8")
        )
        project = create_project_document("schema", 48_000)
        required = set(project_schema["required"])
        self.assertTrue(required <= set(project))
        self.assertTrue(set(project) <= set(project_schema["properties"]))
        # Alignment is a declared, optional field: legacy documents omit it.
        self.assertEqual(set(project) - required, {"guide_alignment_offset_samples"})
        self.assertEqual(project["guide_alignment_offset_samples"], 0)
        self.assertEqual(project_schema["properties"]["guide_alignment_offset_samples"]["type"], "integer")
        self.assertEqual(project["quality"]["schema_version"], "vocal-repairer.project-quality/1.0")

    def test_easy_real_fixture_remains_honest_missing_audio(self) -> None:
        fixture = json.loads(
            (
                self.root
                / "runtime-profiles"
                / "rvc-v2-f0"
                / "easy-real-fixture-requirement.json"
            ).read_text(encoding="utf-8")
        )
        schema = json.loads(
            (self.root / "schemas" / "real-repair-fixture.schema.json").read_text(encoding="utf-8")
        )
        self.assertTrue(set(schema["required"]).issubset(fixture))
        self.assertEqual(fixture["fixture_status"], "MISSING_AUDIO")
        self.assertFalse(fixture["audio_present"])
        self.assertEqual(fixture["rights_status"], "unknown")
        for role in ("original_vocal", "current_cover", "corrected_guide"):
            self.assertIsNone(fixture[role]["sha256"])
            self.assertIsNone(fixture[role]["sample_rate"])
            self.assertFalse(fixture[role]["internal_testing_permitted"])
        for field in (
            "phone_sequence",
            "semantic_span",
            "coarse_phone_span",
            "acoustic_contamination_span",
            "anchors",
            "blend_span",
            "donor_metadata",
            "recording_condition",
        ):
            self.assertIsNone(fixture[field])

    def test_ui_contains_quality_review_no_op_and_benchmark_boundaries(self) -> None:
        html = (self.root / "src" / "vocal_repairer" / "static" / "index.html").read_text(encoding="utf-8")
        js_path = self.root / "src" / "vocal_repairer" / "static" / "app.js"
        js = js_path.read_text(encoding="utf-8")
        css = (self.root / "src" / "vocal_repairer" / "static" / "app.css").read_text(encoding="utf-8")
        for element_id in (
            "qualityWorkflowButton",
            "qualityStateBadge",
            "humanReviewPanel",
            "blindReviewList",
            "completeReviewButton",
            "benchmarkButton",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("quality/workflows/", js)
        self.assertIn("quality/reviews/", js)
        self.assertIn("quality/benchmarks/burst-noise", js)
        self.assertIn("EVIDENCE_INCOMPLETE", js)
        self.assertIn("元の歌唱を保持", js)
        self.assertNotIn("sha256", html.lower())
        rendered_text = re.findall(r"\.(?:textContent|innerText|innerHTML)\s*=\s*([^;]+);", js, re.DOTALL)
        self.assertTrue(rendered_text)
        for expression in rendered_text:
            self.assertNotIn("sha256", expression.lower())
        self.assertIn(".human-review-panel", css)
        self.assertIn(".quality-badge.is-incomplete", css)
        self.assertTrue(js.startswith("(() =>"))
        self.assertTrue(js.rstrip().endswith("})();"))


if __name__ == "__main__":
    unittest.main()
