from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
import re
import unittest

from vocal_repairer.guide_pipeline.contracts import (
    BackendCapabilities,
    LeadExtractionExecutionManifest,
    RVC_V2_F0_CAPABILITIES,
    SEED_VC_CHALLENGER_CAPABILITIES,
    SeparationResult,
)
from vocal_repairer.guide_pipeline.backends import GuideLeadPipelinePlan
from vocal_repairer.guide_pipeline.reinsertion import DeltaReinsertionManifest

from tests.guide_pipeline_test_support import make_guide_request, make_separation_request


ROOT = Path(__file__).parents[1]
SCHEMAS = ROOT / "schemas"
CORPUS_PATH = ROOT / "tests" / "fixtures" / "guide_repair" / "gold-repair-corpus.json"
SCHEMA_NAMES = (
    "guide-audio-repair-request.schema.json",
    "backend-capabilities.schema.json",
    "separation-backend.schema.json",
    "lead-extraction-execution-manifest.schema.json",
    "delta-reinsertion.schema.json",
    "gold-repair-corpus.schema.json",
    "guide-lead-pipeline-plan.schema.json",
)


def load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain one JSON object")
    return value


def serialized_dataclass_keys(cls: type[object]) -> set[str]:
    return {
        field.name[:-5] if field.name.endswith("_json") else field.name
        for field in fields(cls)
    }


def iter_refs(value: object):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "$ref":
                yield item
            else:
                yield from iter_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_refs(item)


class GuidePipelineSchemaTests(unittest.TestCase):
    def test_all_new_schemas_are_strict_json_with_local_reference_targets(self) -> None:
        ids: set[str] = set()
        for name in SCHEMA_NAMES:
            schema = load_json(SCHEMAS / name)
            self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
            self.assertNotIn(schema["$id"], ids)
            ids.add(schema["$id"])
            for reference in iter_refs(schema):
                self.assertIsInstance(reference, str)
                if reference.startswith("#/$defs/"):
                    self.assertIn(reference.removeprefix("#/$defs/"), schema["$defs"])
                elif ".schema.json" in reference:
                    relative, _, fragment = reference.partition("#")
                    target = load_json(SCHEMAS / relative)
                    self.assertTrue((SCHEMAS / relative).is_file(), reference)
                    if fragment.startswith("/$defs/"):
                        self.assertIn(fragment.removeprefix("/$defs/"), target["$defs"])
                    elif fragment:
                        self.fail(f"unsupported external schema fragment: {reference}")
                else:
                    self.fail(f"unsupported or unresolved schema reference: {reference}")

    def test_contract_schema_keys_match_python_serialization(self) -> None:
        guide_schema = load_json(SCHEMAS / "guide-audio-repair-request.schema.json")
        guide = make_guide_request().to_dict()
        self.assertEqual(set(guide_schema["required"]), set(guide))
        self.assertEqual(set(guide_schema["properties"]), set(guide))
        self.assertEqual(
            set(guide_schema["$defs"]["audioArtifact"]["required"]),
            set(guide["candidate_base_audio"]),
        )
        self.assertEqual(
            set(guide_schema["$defs"]["controlArtifact"]["required"]),
            set(guide["original_f0"]),
        )
        self.assertEqual(
            set(guide_schema["$defs"]["checksumBinding"]["required"]),
            set(guide["checksums"][0]),
        )

        capabilities_schema = load_json(SCHEMAS / "backend-capabilities.schema.json")
        for capabilities in (RVC_V2_F0_CAPABILITIES, SEED_VC_CHALLENGER_CAPABILITIES):
            payload = capabilities.to_dict()
            self.assertEqual(set(capabilities_schema["required"]), set(payload))
            self.assertEqual(set(capabilities_schema["properties"]), set(payload))
            self.assertEqual(BackendCapabilities.from_dict(payload), capabilities)

        separation_schema = load_json(SCHEMAS / "separation-backend.schema.json")
        request_schema = separation_schema["$defs"]["request"]
        request = make_separation_request().to_dict()
        self.assertEqual(set(request_schema["required"]), set(request))
        self.assertEqual(set(request_schema["properties"]), set(request))
        routing_schema = separation_schema["$defs"]["routingDecision"]
        self.assertEqual(
            set(routing_schema["required"]),
            set(request["routing_decision"]),
        )
        result_schema = separation_schema["$defs"]["result"]
        self.assertEqual(set(result_schema["required"]), serialized_dataclass_keys(SeparationResult))
        self.assertEqual(set(result_schema["properties"]), serialized_dataclass_keys(SeparationResult))

        lead_schema = load_json(SCHEMAS / "lead-extraction-execution-manifest.schema.json")
        self.assertEqual(set(lead_schema["required"]), serialized_dataclass_keys(LeadExtractionExecutionManifest))
        self.assertEqual(set(lead_schema["properties"]), serialized_dataclass_keys(LeadExtractionExecutionManifest))

        delta_schema = load_json(SCHEMAS / "delta-reinsertion.schema.json")
        self.assertEqual(set(delta_schema["required"]), serialized_dataclass_keys(DeltaReinsertionManifest))
        self.assertEqual(set(delta_schema["properties"]), serialized_dataclass_keys(DeltaReinsertionManifest))

        plan_schema = load_json(SCHEMAS / "guide-lead-pipeline-plan.schema.json")
        self.assertEqual(set(plan_schema["required"]), serialized_dataclass_keys(GuideLeadPipelinePlan))
        self.assertEqual(set(plan_schema["properties"]), serialized_dataclass_keys(GuideLeadPipelinePlan))

    def test_non_loading_and_non_production_gate_is_schema_enforced(self) -> None:
        execution = load_json(SCHEMAS / "execution-manifest.schema.json")
        approval = execution["$defs"]["bundleApproval"]["properties"]
        self.assertEqual(approval["load_authority"]["const"], "denied")
        self.assertFalse(approval["production_approved"]["const"])

        lead = load_json(SCHEMAS / "lead-extraction-execution-manifest.schema.json")
        self.assertFalse(lead["properties"]["checkpoint_loaded"]["const"])
        self.assertFalse(lead["properties"]["network_accessed"]["const"])
        self.assertFalse(lead["properties"]["auto_downloaded"]["const"])
        self.assertFalse(lead["properties"]["production_eligible"]["const"])

        delta = load_json(SCHEMAS / "delta-reinsertion.schema.json")
        self.assertFalse(delta["properties"]["checkpoint_loading_permitted"]["const"])
        self.assertFalse(delta["properties"]["production_approved"]["const"])
        self.assertFalse(delta["properties"]["candidate_publish_compatible"]["const"])
        self.assertEqual(delta["properties"]["source_lineage_status"]["const"], "hash_bound_unresolved")

        corpus = load_json(SCHEMAS / "gold-repair-corpus.schema.json")
        self.assertFalse(corpus["properties"]["checkpoint_loading_permitted"]["const"])
        self.assertFalse(corpus["properties"]["production_approved"]["const"])

        plan = load_json(SCHEMAS / "guide-lead-pipeline-plan.schema.json")
        self.assertFalse(plan["properties"]["checkpoint_loading_permitted"]["const"])
        self.assertFalse(plan["properties"]["production_approved"]["const"])

    def test_gold_corpus_has_five_exact_representative_cases_and_all_metrics(self) -> None:
        schema = load_json(SCHEMAS / "gold-repair-corpus.schema.json")
        corpus = load_json(CORPUS_PATH)
        self.assertEqual(set(schema["required"]), set(corpus))
        self.assertEqual(set(schema["properties"]), set(corpus))
        self.assertEqual(corpus["schema_version"], schema["properties"]["schema_version"]["const"])
        self.assertEqual(
            corpus["representative_repair"],
            {
                "correct": "いーいー",
                "corrupted": "いーじー",
                "current": "いーじー",
                "target": "いーいー",
                "operation": "いーじー → いーいー",
            },
        )
        self.assertFalse(corpus["checkpoint_loading_permitted"])
        self.assertFalse(corpus["production_approved"])

        expected_categories = {
            "clean_lead",
            "lead_mild_backing",
            "lead_heavy_backing",
            "lead_same_singer_backing",
            "lead_different_singer_backing",
        }
        fixtures = corpus["fixtures"]
        self.assertEqual(len(fixtures), 5)
        self.assertEqual({fixture["category"] for fixture in fixtures}, expected_categories)
        fixture_required = set(schema["$defs"]["fixture"]["required"])
        fixture_properties = set(schema["$defs"]["fixture"]["properties"])

        metric_ids = [metric["metric_id"] for metric in corpus["metrics"]]
        self.assertEqual(len(metric_ids), 9)
        self.assertEqual(len(set(metric_ids)), 9)
        self.assertIn("human_ab", metric_ids)
        self.assertIn("bgv_leakage_after_vc", metric_ids)
        for fixture in fixtures:
            self.assertEqual(set(fixture), fixture_required)
            self.assertEqual(set(fixture), fixture_properties)
            self.assertEqual(fixture["lead_content"], "いーいー")
            self.assertEqual(fixture["current_content"], "いーじー")
            self.assertEqual(fixture["target_content"], "いーいー")
            self.assertEqual(fixture["control_pair"]["positive_guide"], "いーいー")
            self.assertEqual(fixture["control_pair"]["negative_guide"], "いーじー")
            self.assertEqual(set(fixture["evaluation_metric_ids"]), set(metric_ids))
            for asset in fixture["audio_assets"].values():
                self.assertIsNone(asset["artifact_sha256"])
            closure = fixture["closure"]
            self.assertEqual(closure["closure_status"], "planned_placeholder")
            self.assertEqual(closure["canonical_sample_rate"], 48_000)
            self.assertEqual(
                set(closure["spans"]),
                {"semantic_span", "render_span", "blend_span"},
            )
            self.assertEqual(closure["time_map"]["status"], "planned_unresolved")
            self.assertIsNone(closure["time_map"]["interpolation"])
            self.assertIsNone(closure["time_map"]["knots"])
            self.assertEqual(
                set(closure["artifacts"]),
                {
                    "mixture", "ground_truth_lead", "ground_truth_backing", "stage1_output",
                    "estimated_lead", "repaired_lead", "f0", "vuv", "rms",
                },
            )
            for slot in closure["artifacts"].values():
                self.assertEqual(slot["status"], "planned_not_materialized")
                self.assertIsNone(slot["artifact_id"])
                self.assertIsNone(slot["artifact_sha256"])
                self.assertEqual(slot["hash_status"], "unavailable")
                self.assertEqual(slot["provenance_status"], "planned_unresolved")
                self.assertIsNone(slot["sample_rate"])
                self.assertIsNone(slot["channels"])
                self.assertIsNone(slot["sample_count"])

        same_singer = next(item for item in fixtures if item["category"] == "lead_same_singer_backing")
        self.assertTrue(same_singer["experimental"])
        clean = next(item for item in fixtures if item["category"] == "clean_lead")
        self.assertEqual(clean["stage2_default_route"], "bypass")
        self.assertTrue(clean["forced_comparison_required"])
        self.assertEqual(corpus["decision_policy"]["sdr_role"], "diagnostic_only_not_a_winner_rule")
        self.assertNotIn("いーーーじーーー", CORPUS_PATH.read_text(encoding="utf-8"))
        self.assertIsNone(re.search(r'"artifact_sha256"\s*:\s*"[0-9A-F]{64}"', CORPUS_PATH.read_text(encoding="utf-8")))

    def test_wav_path_schemas_reject_traversal_and_nested_or_extra_separators(self) -> None:
        separation = load_json(SCHEMAS / "separation-backend.schema.json")
        lead = load_json(SCHEMAS / "lead-extraction-execution-manifest.schema.json")
        patterns = (
            separation["$defs"]["wavPath"]["pattern"],
            lead["$defs"]["output"]["properties"]["relative_path"]["pattern"],
        )
        invalid = (
            "verified/../lead.wav",
            "verified/nested/lead.wav",
            "verified//lead.wav",
            "verified\\lead.wav",
            "/verified/lead.wav",
            "verified/lead.mp3",
        )
        for pattern in patterns:
            self.assertIsNotNone(re.fullmatch(pattern, "verified/lead.wav"))
            for path in invalid:
                self.assertIsNone(re.fullmatch(pattern, path), path)

    def test_hash_patterns_are_uppercase_sha256(self) -> None:
        for name in SCHEMA_NAMES:
            raw = (SCHEMAS / name).read_text(encoding="utf-8")
            for pattern in re.findall(r'"pattern"\s*:\s*"([^"]+)"', raw):
                if "0-9A-F" in pattern:
                    self.assertIn("{64}", pattern)


if __name__ == "__main__":
    unittest.main()
