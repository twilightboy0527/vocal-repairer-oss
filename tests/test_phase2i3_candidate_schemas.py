from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from tests.test_phase2f_schemas import _LocalSchemaValidator


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_ROOT = ROOT / "schemas"
CANDIDATE_SCHEMA = "phase2i3-performance-candidate.schema.json"
BLIND_SCHEMA = "phase2i3-performance-blind-audition.schema.json"
SUPPORT_SCHEMA = "phase2i1-case-aware-fixture.schema.json"


def canonical_sha256(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest().upper()


def local_validator_compatible(schema: object) -> object:
    """Teach the dependency-free project validator draft-2020 tuple arrays."""

    if isinstance(schema, list):
        return [local_validator_compatible(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {
        key: local_validator_compatible(value)
        for key, value in schema.items()
        if key != "prefixItems"
    }
    prefix_items = schema.get("prefixItems")
    if isinstance(prefix_items, list):
        result["items"] = {
            "anyOf": [local_validator_compatible(item) for item in prefix_items]
        }
    return result


def security() -> dict[str, object]:
    return {
        "checkpoint_load": False,
        "deserialize": False,
        "rvc_inference": False,
        "seed_vc_inference": False,
        "singer_inference": False,
        "cuda_model_init": False,
        "model_download": False,
        "dependency_install": False,
        "applio_modified": False,
        "firewall_modified": False,
        "appcontainer_modified": False,
        "private_audio_committed": False,
        "network_isolation": "PARTIAL_BLOCKED",
        "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        "checkpoint_loading_permitted": False,
        "production_approved": False,
        "load_authority": "DENIED",
    }


def span(start: int, end: int) -> dict[str, int]:
    return {"start_sample": start, "end_sample": end}


def member(member_id: str) -> dict[str, object]:
    values = {
        "phase2i.case_b.phrase_1.timing_lobe_1": (
            "phase2i.case_b.semantic_range.performance_phrase_1",
            span(87_098, 110_030),
            span(82_688, 114_440),
            span(86_216, 110_912),
            1_200,
        ),
        "phase2i.case_b.phrase_2.elongation_lobe": (
            "phase2i.case_b.semantic_range.performance_phrase_2",
            span(263_498, 286_430),
            span(259_088, 289_958),
            span(262_616, 286_430),
            1_000,
        ),
        "phase2i.case_b.phrase_2.compensation_lobe": (
            "phase2i.case_b.semantic_range.performance_phrase_2",
            span(296_573, 314_213),
            span(293_045, 318_623),
            span(296_573, 315_095),
            -800,
        ),
    }
    semantic_id, mismatch, render, blend, midpoint_offset = values[member_id]
    start = mismatch["start_sample"]
    end = mismatch["end_sample"]
    midpoint = (start + end) // 2
    return {
        "member_id": member_id,
        "semantic_range_id": semantic_id,
        "mismatch_span": mismatch,
        "render_span": render,
        "blend_span": blend,
        "time_mapping": [
            {"output_sample": start, "source_sample": start},
            {"output_sample": midpoint, "source_sample": midpoint + midpoint_offset},
            {"output_sample": end, "source_sample": end},
        ],
        "mapping_source": "PHASE2I3_MODEL_FREE_PERFORMANCE_EVIDENCE_DESCRIPTIVE_UNCALIBRATED",
    }


def receipt(member_id: str, actual_edit_span: dict[str, int]) -> dict[str, object]:
    edit_member = member(member_id)
    return {
        "member_id": member_id,
        "algorithm_id": "vocal-repairer.target-only.sparse-hann-granular-remap",
        "algorithm_version": "1.0.0",
        "spans": {
            "mismatch_span": edit_member["mismatch_span"],
            "render_span": edit_member["render_span"],
            "blend_span": edit_member["blend_span"],
            "actual_edit_span": actual_edit_span,
        },
        "time_mapping": edit_member["time_mapping"],
        "mapping_source": "PHASE2I3_MODEL_FREE_PERFORMANCE_EVIDENCE_DESCRIPTIVE_UNCALIBRATED",
        "timing_effect": {
            "max_abs_source_displacement_samples": 1_200,
            "max_abs_source_displacement_ms": 27.21,
            "duration_change_samples": 0,
            "fixed_output_timeline": True,
        },
        "synthesis": {
            "window": "HANN",
            "window_samples": 1_764,
            "hop_samples": 441,
            "wsola_search_radius_samples": 132,
            "wsola_search_step_samples": 4,
            "wsola_selected_offset_min_samples": -132,
            "wsola_selected_offset_max_samples": 132,
            "wsola_overlap_correlation_min": 0.87,
            "identity_collar_samples": 441,
            "raised_cosine_transition_samples": 441,
            "sample_interpolation": "LINEAR_TARGET_PCM_ONLY",
            "hidden_resampling": False,
            "hidden_normalization": False,
            "hidden_duration_change": False,
        },
        "artifact_metrics": {
            "source_rms": 2_990.0,
            "candidate_rms": 2_950.0,
            "rms_ratio": 0.99,
            "rms_delta_db": -0.1,
            "delta_to_source_rms_ratio": 0.37,
            "first_difference_rms_ratio": 0.98,
            "same_timeline_correlation_diagnostic": 0.93,
            "new_clipping_count": 0,
            "max_boundary_derivative_error": 0,
            "numeric_veto_pass": True,
            "spacey_reverb_like_status": "REQUIRES_HUMAN_LISTENING",
            "metallic_robotic_status": "REQUIRES_HUMAN_LISTENING",
            "timbre_and_breath_status": "REQUIRES_HUMAN_LISTENING",
            "threshold_status": "ENGINEERING_VETO_ONLY_UNCALIBRATED",
        },
        "target_pcm_samples_consumed": edit_member["render_span"]["end_sample"] - edit_member["render_span"]["start_sample"],
        "reference_pcm_samples_consumed": 0,
    }


def quality() -> dict[str, object]:
    return {
        "technical_success": "PASS",
        "acoustic_success": "UNCONFIRMED",
        "human_success": "UNCONFIRMED",
        "repair_success": "UNCONFIRMED",
        "target_voice_preservation": "UNCONFIRMED_NO_QUALIFIED_EVALUATOR",
        "f0_status": "NOT_EVALUATED",
        "locality_status": "PASS_SAMPLE_EXACT_OUTSIDE_SPARSE_BLEND_AND_GAPS",
        "artifact_checks": {
            "clipping_invalid_pcm": "PASS",
            "locality": "PASS",
            "duration_format_integrity": "PASS",
            "numeric_rms_spectral_boundary_veto": "PASS",
            "spacey_metallic_timbre_breath": "UNCONFIRMED_HUMAN_LISTENING_REQUIRED",
            "no_op_zero_delta_integrity": "NOT_APPLICABLE",
        },
        "quality_claim": "NONE_AUDITION_ONLY_HUMAN_AND_REPAIR_SUCCESS_UNCONFIRMED",
    }


P1 = "phase2i.case_b.phrase_1.timing_lobe_1"
P2A = "phase2i.case_b.phrase_2.elongation_lobe"
P2B = "phase2i.case_b.phrase_2.compensation_lobe"
GAP = span(286_430, 296_573)


def candidate(kind: str, candidate_id: str) -> dict[str, object]:
    if kind == "A1":
        ids = (P1,)
        gaps: list[dict[str, int]] = []
        actual = [span(87_099, 110_029)]
    elif kind == "A2":
        ids = (P2A, P2B)
        gaps = [GAP]
        actual = [span(263_499, 286_429), span(296_574, 314_212)]
    elif kind == "A3":
        ids = (P1, P2A, P2B)
        gaps = [GAP]
        actual = [
            span(87_099, 110_029),
            span(263_499, 286_429),
            span(296_574, 314_212),
        ]
    elif kind == "NO_OP":
        ids = ()
        gaps = []
        actual = []
    else:
        raise AssertionError(kind)
    members = [member(member_id) for member_id in ids]
    body: dict[str, object] = {
        "schema_version": "vocal-repairer.performance-repair-candidate/1.0",
        "candidate_id": candidate_id,
        "candidate_kind": kind,
        "analysis_record_sha256": "A" * 64,
        "target_artifact_sha256": "B" * 64,
        "source_pcm_sha256": "C" * 64,
        "preview_pcm_sha256": "C" * 64 if kind == "NO_OP" else "D" * 64,
        "sample_rate": 44_100,
        "channels": 1,
        "sample_count": 401_613,
        "plan": {
            "candidate_kind": kind,
            "sample_rate": 44_100,
            "members": members,
            "preserved_gaps": gaps,
            "blend_spans": [item["blend_span"] for item in members],
        },
        "actual_edit_spans": actual,
        "member_receipts": [
            receipt(member_id, edit_span)
            for member_id, edit_span in zip(ids, actual, strict=True)
        ],
        "locality": {
            "outside_blend_sample_equal": True,
            "preserved_gaps_sample_equal": True,
            "outside_samples_compared": 401_613 - sum(
                item["blend_span"]["end_sample"] - item["blend_span"]["start_sample"]
                for item in members
            ),
            "preserved_gap_samples_compared": sum(
                item["end_sample"] - item["start_sample"] for item in gaps
            ),
            "max_abs_error_outside": 0,
            "max_abs_error_in_preserved_gaps": 0,
            "source_pcm_sha256": "C" * 64,
            "candidate_pcm_sha256": "C" * 64 if kind == "NO_OP" else "D" * 64,
            "actual_edit_spans": actual,
            "validation_method": "DIRECT_PCM_SAMPLE_EQUALITY_SPARSE_UNION",
        },
        "target_waveform_only": True,
        "direct_reference_pcm_used": False,
        "original_pcm_samples_consumed": 0,
        "guide_pcm_samples_consumed": 0,
        "quality": quality(),
        "automatic_adoption_permitted": False,
        "security": security(),
        "created_at": "2026-09-01T06:00:00Z",
    }
    body["record_sha256"] = canonical_sha256(body)
    return body


def blind(candidates: list[dict[str, object]]) -> dict[str, object]:
    bindings = [
        {
            "candidate_id": item["candidate_id"],
            "candidate_kind": item["candidate_kind"],
            "candidate_record_sha256": item["record_sha256"],
            "preview_pcm_sha256": item["preview_pcm_sha256"],
        }
        for item in candidates
    ]
    body: dict[str, object] = {
        "schema_version": "vocal-repairer.performance-blind-audition/1.0",
        "preparation_id": "phase2i3-blind-run001",
        "candidate_order": [item["candidate_id"] for item in reversed(candidates)],
        "candidate_bindings": bindings,
        "blind_labels": [
            {"candidate_id": item["candidate_id"], "label": label}
            for item, label in zip(reversed(candidates), ("A", "B", "C", "D"), strict=True)
        ],
        "no_op_candidate_id": candidates[-1]["candidate_id"],
        "target_pcm_sha256": "C" * 64,
        "randomization_seed_sha256": "E" * 64,
        "primary_question": "原曲の歌い方に近づきつつ、TARGETの声を最も自然に保っているのはどれですか？",
        "rating_axes": [
            "pronunciation", "singing_pattern", "syllable_length", "naturalness",
            "target_voice_preservation", "artifact_absence",
        ],
        "review_status": "PENDING",
        "selected_candidate_id": None,
        "automatic_adoption_permitted": False,
        "previous_phase2i_blind_evidence_reused": False,
        "previous_phase2i_blind_status": "SUPERSEDED_INVALID_INPUT_SEMANTICS_NOT_REUSED",
        "security": security(),
        "created_at": "2026-09-01T06:10:00Z",
    }
    body["record_sha256"] = canonical_sha256(body)
    return body


class Phase2I3CandidateSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = {
            name: json.loads((SCHEMA_ROOT / name).read_text(encoding="utf-8"))
            for name in (CANDIDATE_SCHEMA, BLIND_SCHEMA, SUPPORT_SCHEMA)
        }
        cls.schemas = {
            name: local_validator_compatible(document)
            for name, document in raw.items()
        }
        cls.validator = _LocalSchemaValidator(cls.schemas)
        cls.candidates = [
            candidate("A1", "candidate_11111111111111111111111111111111"),
            candidate("A2", "candidate_22222222222222222222222222222222"),
            candidate("A3", "candidate_33333333333333333333333333333333"),
            candidate("NO_OP", "candidate_00000000000000000000000000000000"),
        ]
        cls.blind = blind(cls.candidates)

    def test_all_four_candidate_kinds_validate(self) -> None:
        for record in self.candidates:
            with self.subTest(kind=record["candidate_kind"]):
                self.validator.validate(record, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)
                body = dict(record)
                expected = body.pop("record_sha256")
                self.assertEqual(canonical_sha256(body), expected)

    def test_runtime_serialization_validates_not_only_handwritten_schema_fixtures(self) -> None:
        from tests.test_phase2i3_performance_candidates import (
            A1_ID,
            A2_ID,
            A3_ID,
            NO_OP_ID,
            TARGET_PCM_SHA256,
            _generate,
        )
        from vocal_repairer.performance_candidates import (
            build_no_op_performance_candidate,
            build_performance_blind_audition,
        )
        from tests.test_phase2i3_performance_candidates import (
            ANALYSIS_RECORD_SHA256,
            TARGET,
        )

        runtime_candidates = (
            _generate("A1", A1_ID),
            _generate("A2", A2_ID),
            _generate("A3", A3_ID),
            build_no_op_performance_candidate(
                TARGET,
                candidate_id=NO_OP_ID,
                analysis_record_sha256=ANALYSIS_RECORD_SHA256,
                target_artifact_sha256=TARGET_PCM_SHA256,
                created_at="2026-09-01T06:00:00Z",
            ),
        )
        for item in runtime_candidates:
            self.validator.validate(
                item.to_dict(), self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA
            )
        blind_record = build_performance_blind_audition(
            runtime_candidates,
            target_pcm_sha256=TARGET_PCM_SHA256,
            seed="phase2i3-schema-runtime-seed",
            preparation_id="phase2i3-blind-schema-runtime",
            created_at="2026-09-01T06:10:00Z",
        ).to_dict()
        self.validator.validate(blind_record, self.schemas[BLIND_SCHEMA], BLIND_SCHEMA)

    def test_sparse_phrase2_gap_is_exact_and_never_an_edit_or_blend(self) -> None:
        for record in self.candidates[1:3]:
            self.assertEqual(record["plan"]["preserved_gaps"], [GAP])
            for edited in (*record["plan"]["blend_spans"], *record["actual_edit_spans"]):
                self.assertTrue(
                    edited["end_sample"] <= GAP["start_sample"]
                    or edited["start_sample"] >= GAP["end_sample"]
                )
        merged = deepcopy(self.candidates[1])
        merged["actual_edit_spans"] = [span(263_499, 314_212), span(296_574, 314_212)]
        with self.assertRaises(AssertionError):
            self.validator.validate(merged, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)

    def test_no_op_requires_zero_members_receipts_and_edits(self) -> None:
        no_op = self.candidates[-1]
        self.assertEqual(no_op["source_pcm_sha256"], no_op["preview_pcm_sha256"])
        self.assertEqual(no_op["plan"]["members"], [])
        self.assertEqual(no_op["plan"]["blend_spans"], [])
        self.assertEqual(no_op["actual_edit_spans"], [])
        self.assertEqual(no_op["member_receipts"], [])
        tampered = deepcopy(no_op)
        tampered["actual_edit_spans"] = [span(87_099, 110_029)]
        with self.assertRaises(AssertionError):
            self.validator.validate(tampered, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)

    def test_candidate_schema_rejects_donor_authority_and_paths(self) -> None:
        donor = deepcopy(self.candidates[0])
        donor["direct_reference_pcm_used"] = True
        with self.assertRaises(AssertionError):
            self.validator.validate(donor, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)
        path = deepcopy(self.candidates[0])
        path["local_audio_path"] = "C:/private/candidate.wav"
        with self.assertRaises(AssertionError):
            self.validator.validate(path, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)

    def test_candidate_schema_requires_closed_security_and_unconfirmed_human_success(self) -> None:
        for field, value in (
            ("checkpoint_loading_permitted", True),
            ("production_approved", True),
            ("load_authority", "APPROVED"),
        ):
            changed = deepcopy(self.candidates[2])
            changed["security"][field] = value
            with self.subTest(field=field):
                with self.assertRaises(AssertionError):
                    self.validator.validate(changed, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)
        overclaim = deepcopy(self.candidates[2])
        overclaim["quality"]["human_success"] = "PASS"
        with self.assertRaises(AssertionError):
            self.validator.validate(overclaim, self.schemas[CANDIDATE_SCHEMA], CANDIDATE_SCHEMA)

    def test_new_blind_preparation_validates_and_is_hash_bound(self) -> None:
        self.validator.validate(self.blind, self.schemas[BLIND_SCHEMA], BLIND_SCHEMA)
        body = dict(self.blind)
        expected = body.pop("record_sha256")
        self.assertEqual(canonical_sha256(body), expected)
        self.assertEqual(
            {item["candidate_kind"] for item in self.blind["candidate_bindings"]},
            {"A1", "A2", "A3", "NO_OP"},
        )
        self.assertEqual(len({item["label"] for item in self.blind["blind_labels"]}), 4)

    def test_blind_preparation_rejects_axis_loss_old_reuse_and_auto_adoption(self) -> None:
        mutations = []
        missing_axis = deepcopy(self.blind)
        missing_axis["rating_axes"] = missing_axis["rating_axes"][:-1]
        mutations.append(missing_axis)
        old_reuse = deepcopy(self.blind)
        old_reuse["previous_phase2i_blind_evidence_reused"] = True
        mutations.append(old_reuse)
        auto_adopt = deepcopy(self.blind)
        auto_adopt["automatic_adoption_permitted"] = True
        mutations.append(auto_adopt)
        selected = deepcopy(self.blind)
        selected["selected_candidate_id"] = self.candidates[0]["candidate_id"]
        mutations.append(selected)
        for changed in mutations:
            with self.subTest(changed=changed):
                with self.assertRaises(AssertionError):
                    self.validator.validate(changed, self.schemas[BLIND_SCHEMA], BLIND_SCHEMA)

    def test_sanitized_records_are_path_and_audio_payload_free(self) -> None:
        forbidden_keys = {"audio", "samples", "pcm_samples", "path", "paths"}

        def visit(value: object) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    self.assertNotIn(key.lower(), forbidden_keys)
                    self.assertFalse(key.lower().endswith(("_path", "_paths")))
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)
            elif isinstance(value, str):
                self.assertFalse(value.startswith(("C:\\", "C:/", "/", "file:")))

        for record in (*self.candidates, self.blind):
            visit(record)


if __name__ == "__main__":
    unittest.main()
