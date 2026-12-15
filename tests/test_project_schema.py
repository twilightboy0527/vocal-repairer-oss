from __future__ import annotations

import json
import unittest
from pathlib import Path

from vocal_repairer.domain import create_project_document


class ProjectSchemaContractTests(unittest.TestCase):
    def test_schema_top_level_and_local_references_match_new_project(self) -> None:
        root = Path(__file__).parents[1]
        schema = json.loads((root / "schemas" / "project.schema.json").read_text(encoding="utf-8"))
        project = create_project_document("schema contract", 48_000)
        self.assertEqual(set(schema["required"]), set(project) - {"guide_alignment_offset_samples"})
        self.assertEqual(set(schema["properties"]), set(project) | {"candidate_rejections"})
        self.assertEqual(project["guide_alignment_offset_samples"], 0)
        self.assertEqual(schema["properties"]["guide_alignment_offset_samples"], {"type": "integer"})

        definitions = schema["$defs"]

        def visit(value: object) -> None:
            if isinstance(value, dict):
                reference = value.get("$ref")
                if isinstance(reference, str) and reference.startswith("#/$defs/"):
                    self.assertIn(reference.removeprefix("#/$defs/"), definitions)
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(schema)


if __name__ == "__main__":
    unittest.main()
