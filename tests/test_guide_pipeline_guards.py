from __future__ import annotations

import ast
from dataclasses import fields
import json
import re
import unittest
from pathlib import Path

from vocal_repairer.domain import TRACK_ROLES
from vocal_repairer.generation import FailureCode, GenerationFailure
from vocal_repairer.guide_pipeline import (
    AUDIO_SEPARATOR_BASELINE_VERSION,
    CapabilitySupport,
    DeltaBaseAudioRole,
    RVC_V2_F0_CAPABILITIES,
    SEED_VC_CHALLENGER_CAPABILITIES,
    StrictLeadSeparationBackend,
)
from vocal_repairer.guide_pipeline.reinsertion import DeltaReinsertionManifest


class GuidePipelineGuardTests(unittest.TestCase):
    @property
    def root(self) -> Path:
        return Path(__file__).parents[1]

    def test_guide_pipeline_has_no_loader_network_process_or_engine_import(self) -> None:
        forbidden_roots = {
            "applio",
            "audio_separator",
            "faiss",
            "huggingface_hub",
            "httpx",
            "onnxruntime",
            "requests",
            "socket",
            "subprocess",
            "torch",
            "urllib",
        }
        sources = self.root / "src" / "vocal_repairer" / "guide_pipeline"
        for path in sources.glob("*.py"):
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".", 1)[0].lower() for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".", 1)[0].lower())
            self.assertTrue(forbidden_roots.isdisjoint(imported), path)
            lowered = re.sub(r"\s+", "", source.lower())
            for call in (
                "torch.load(",
                "onnxruntime.inferencesession(",
                "safetensors.load(",
                "urlopen(",
                "requests.get(",
            ):
                self.assertNotIn(call, lowered, path)

    def test_stage2_baseline_is_declarative_0442_and_execute_fails_closed(self) -> None:
        self.assertEqual(AUDIO_SEPARATOR_BASELINE_VERSION, "0.44.2")
        sources = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (self.root / "src" / "vocal_repairer" / "guide_pipeline").glob("*.py")
        )
        self.assertNotIn("0.44.5", sources)
        with self.assertRaises(GenerationFailure) as blocked:
            StrictLeadSeparationBackend().execute(None)  # type: ignore[arg-type]
        self.assertEqual(blocked.exception.code, FailureCode.MODEL_LOADING_BLOCKED)

    def test_capability_profiles_and_delta_contract_cannot_grant_approval(self) -> None:
        self.assertEqual(RVC_V2_F0_CAPABILITIES.supports_external_f0, CapabilitySupport.UNKNOWN)
        self.assertEqual(SEED_VC_CHALLENGER_CAPABILITIES.supports_offline, CapabilitySupport.UNKNOWN)
        required = set(
            json.loads((self.root / "schemas" / "delta-reinsertion.schema.json").read_text(encoding="utf-8"))[
                "required"
            ]
        )
        self.assertEqual(required, {field.name for field in fields(DeltaReinsertionManifest)})
        self.assertIn("base_audio_role", required)
        self.assertEqual(
            {item.value for item in DeltaBaseAudioRole},
            {"current_cover_dry_vocal", "original_full_mix"},
        )

    def test_phase1_has_no_full_mix_track_and_delta_must_remain_a_derivative(self) -> None:
        self.assertEqual(TRACK_ROLES, ("original_vocal", "current_cover", "reference_voice"))
        schema = json.loads(
            (self.root / "schemas" / "delta-reinsertion.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(schema["properties"]["candidate_publish_compatible"], {"const": False})
        self.assertEqual(
            schema["properties"]["output_purpose"],
            {"const": "preview_or_export_derivative"},
        )

    def test_generation_failure_schema_includes_separation_unavailable(self) -> None:
        schema = json.loads(
            (self.root / "schemas" / "execution-manifest.schema.json").read_text(encoding="utf-8")
        )
        self.assertIn(
            FailureCode.SEPARATION_BACKEND_UNAVAILABLE.value,
            schema["properties"]["failure_code"]["enum"],
        )


if __name__ == "__main__":
    unittest.main()
