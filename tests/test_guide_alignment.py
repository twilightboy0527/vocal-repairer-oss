"""ALIGN-1: frozen Guide translation, Project history, and temporary execution guards."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from vocal_repairer.adapters.vevo2_fm import generate_vevo2_fm_candidate
from vocal_repairer.artifacts import ArtifactStore
from vocal_repairer.domain import (SampleSpan, repair_revision_sha256,
                                   resolve_frozen_guide_render_span, validate_project_document)
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService
from vocal_repairer.server import create_server
from tests import test_server
from tests.helpers import wav_fixture


SPAN = {"semantic_span": {"start_sample": 1000, "end_sample": 1300},
        "blend_span": {"start_sample": 900, "end_sample": 1400},
        "render_span": {"start_sample": 800, "end_sample": 1500}}


def alignment_request(project: dict, offset: int) -> dict:
    result = {"expected_document_revision": project["document_revision"],
              "expected_head_revision_id": project["history_state"]["head_revision_id"],
              "guide_alignment_offset_samples": offset}
    for role in ("original_vocal", "current_cover"):
        artifact_id = project["tracks"][role]["canonical_artifact_id"]
        result[f"expected_{role}_artifact_id"] = artifact_id
        result[f"expected_{role}_blob_sha256"] = project["artifacts"][artifact_id]["blob_sha256"]
    return result


def repair_request(project: dict, *, spans: dict = SPAN, profile: bool = False) -> dict:
    cover_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
    request = {"spans": spans, "require_timebase_compatible": True,
               "expected_document_revision": project["document_revision"],
               "expected_head_revision_id": project["history_state"]["head_revision_id"],
               "expected_current_cover_artifact_id": cover_id,
               "expected_current_cover_blob_sha256": project["artifacts"][cover_id]["blob_sha256"]}
    if profile:
        request.update(generation_profile="vevo2_local",
                       span_controls={"render_context_ms": 0, "blend_margin_ms": 0})
    return request


class GuideAlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ProjectStore(Path(self.temporary.name))
        self.project = self.store.create_project("alignment", 44_100)
        self.project_id = self.project["project_id"]
        self.guide_wav = wav_fixture(sample_rate=44_100, seconds=.1)
        self.cover_wav = wav_fixture(sample_rate=44_100, seconds=.1, frequency_hz=330)
        self.project = self.store.set_track(self.project_id, "original_vocal", self.guide_wav, "guide.wav")
        self.project = self.store.set_track(self.project_id, "current_cover", self.cover_wav, "cover.wav")

    def align(self, offset: int) -> dict:
        self.project = self.store.set_guide_alignment(
            self.project_id, alignment_request(self.project, offset))
        return self.project

    def test_frozen_guide_resolver_accepts_only_bounded_pure_translation(self) -> None:
        repair = {"spans": dict(SPAN), "guide_source": {"source_time_map": {
            "knots": [{"project_sample": 800, "artifact_sample": 800},
                      {"project_sample": 1500, "artifact_sample": 1500}],
            "interpolation": "linear_monotonic", "extrapolation": "forbidden",
        }}}
        for offset in (0, 2400, -200):
            repair["guide_source"]["source_time_map"]["knots"] = [
                {"project_sample": 800, "artifact_sample": 800 + offset},
                {"project_sample": 1500, "artifact_sample": 1500 + offset},
            ]
            self.assertEqual(resolve_frozen_guide_render_span(repair, 4410),
                             SampleSpan(800 + offset, 1500 + offset))
        repair["guide_source"]["source_time_map"]["knots"] = [
            {"project_sample": 700, "artifact_sample": 900},
            {"project_sample": 1600, "artifact_sample": 1800},
        ]
        self.assertEqual(resolve_frozen_guide_render_span(repair, 4410), SampleSpan(1000, 1700))
        repair["spans"] = {
            "semantic_span": SampleSpan(25000, 25100).to_dict(),
            "blend_span": SampleSpan(24500, 25600).to_dict(),
            "render_span": SampleSpan(24000, 361920).to_dict(),
        }
        for offset in (4800, -4800):
            repair["guide_source"]["source_time_map"]["knots"] = [
                {"project_sample": 24000, "artifact_sample": 24000 + offset},
                {"project_sample": 361920, "artifact_sample": 361920 + offset},
            ]
            self.assertEqual(resolve_frozen_guide_render_span(repair, 400000),
                             SampleSpan(24000 + offset, 361920 + offset))
        repair["spans"] = dict(SPAN)
        source_map = repair["guide_source"]["source_time_map"]
        for knots in (
            [{"project_sample": 800, "artifact_sample": 800},
             {"project_sample": 1500, "artifact_sample": 1501}],
            [{"project_sample": 800, "artifact_sample": 800},
             {"project_sample": 1100, "artifact_sample": 1100},
             {"project_sample": 1500, "artifact_sample": 1500}],
            [{"project_sample": 800, "artifact_sample": 1500},
             {"project_sample": 1500, "artifact_sample": 800}],
            [{"project_sample": 800, "artifact_sample": -1},
             {"project_sample": 1500, "artifact_sample": 699}],
            [{"project_sample": 800, "artifact_sample": 4000},
             {"project_sample": 1500, "artifact_sample": 4700}],
            [{"project_sample": -1, "artifact_sample": 199},
             {"project_sample": 1500, "artifact_sample": 1700}],
        ):
            source_map["knots"] = knots
            with self.subTest(knots=knots), self.assertRaises(ValidationError):
                resolve_frozen_guide_render_span(repair, 4410)

    def test_signed_overlap_edges_and_strict_integer_validation(self) -> None:
        self.assertEqual(self.project["guide_alignment_offset_samples"], 0)
        for offset in (4409, -4409, 0):
            self.align(offset)
            self.assertEqual(self.project["guide_alignment_offset_samples"], offset)
        before = self.store.get_project(self.project_id)
        for invalid in (4410, -4410, 99999, -99999):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                self.store.set_guide_alignment(self.project_id, alignment_request(before, invalid))
        for invalid in (True, 1.5, "2400", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                self.store.set_guide_alignment(self.project_id, alignment_request(before, invalid))
            changed = deepcopy(before)
            changed["guide_alignment_offset_samples"] = invalid
            with self.assertRaises(ValidationError):
                validate_project_document(changed)
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_noop_history_undo_redo_and_export_pcm(self) -> None:
        original_bytes = self.store.track_wav_bytes(self.project_id, "original_vocal")
        cover_bytes = self.store.track_wav_bytes(self.project_id, "current_cover")
        artifacts = ArtifactStore(self.store.projects_root / self.project_id)
        source_bytes = {role: artifacts.read_bytes(self.project["artifacts"][
            self.project["tracks"][role]["source_artifact_id"]])
            for role in ("original_vocal", "current_cover")}
        export_bytes = self.store.export_full_wav(self.project_id)
        before = self.project
        changed = self.align(2400)
        self.assertEqual(changed["document_revision"], before["document_revision"] + 1)
        history = self.store._read_json(self.store._history_path(self.project_id))
        self.assertEqual(history["entries"][changed["history_state"]["head_revision_id"]]["action"],
                         "guide_alignment_changed")
        self.assertEqual(self.store.set_guide_alignment(self.project_id, alignment_request(changed, 2400)), changed)
        self.assertEqual(self.store._read_json(self.store._history_path(self.project_id)), history)
        self.assertEqual(self.store.undo(self.project_id)["guide_alignment_offset_samples"], 0)
        self.assertEqual(self.store.redo(self.project_id)["guide_alignment_offset_samples"], 2400)
        self.assertEqual(self.store.track_wav_bytes(self.project_id, "original_vocal"), original_bytes)
        self.assertEqual(self.store.track_wav_bytes(self.project_id, "current_cover"), cover_bytes)
        self.assertEqual(self.store.export_full_wav(self.project_id), export_bytes)
        for role, expected in source_bytes.items():
            source_id = self.project["tracks"][role]["source_artifact_id"]
            self.assertEqual(artifacts.read_bytes(self.project["artifacts"][source_id]), expected)

    def test_48khz_one_sample_overlap_edges(self) -> None:
        project = self.store.create_project("48k edges", 48_000)
        project_id = project["project_id"]
        audio = wav_fixture(sample_rate=48_000, seconds=10)
        project = self.store.set_track(project_id, "original_vocal", audio, "guide.wav")
        project = self.store.set_track(project_id, "current_cover", audio, "cover.wav")
        for offset in (0, 1, -1, 479_999, -479_999):
            project = self.store.set_guide_alignment(project_id, alignment_request(project, offset))
            self.assertEqual(project["guide_alignment_offset_samples"], offset)
        for offset in (480_000, -480_000):
            with self.assertRaises(ValidationError):
                self.store.set_guide_alignment(project_id, alignment_request(project, offset))

    def test_stale_revision_head_and_track_bindings_fail_without_mutation(self) -> None:
        before = self.project
        binding = alignment_request(before, 2400)
        for field, invalid in (("expected_document_revision", before["document_revision"] + 1),
                               ("expected_head_revision_id", "revision_bad"),
                               ("expected_original_vocal_artifact_id", "artifact_bad"),
                               ("expected_original_vocal_blob_sha256", "0" * 64),
                               ("expected_current_cover_artifact_id", "artifact_bad"),
                               ("expected_current_cover_blob_sha256", "0" * 64)):
            with self.subTest(field=field), self.assertRaises(ConflictError):
                self.store.set_guide_alignment(self.project_id, {**binding, field: invalid})
            self.assertEqual(self.store.get_project(self.project_id), before)
        for field in binding:
            with self.subTest(missing=field), self.assertRaises(ValidationError):
                self.store.set_guide_alignment(self.project_id,
                                               {key: value for key, value in binding.items() if key != field})
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_any_current_repair_blocks_alignment(self) -> None:
        self.project = self.store.create_repair(self.project_id, repair_request(self.project))
        before = self.project
        for offset in (0, 2400):
            with self.assertRaises(ConflictError):
                self.store.set_guide_alignment(self.project_id, alignment_request(before, offset))
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_session_freezes_signed_translation_but_generic_does_not(self) -> None:
        for offset in (2400, -200):
            with self.subTest(offset=offset):
                self.project = self.store.create_project(f"translation {offset}", 44_100)
                self.project_id = self.project["project_id"]
                self.project = self.store.set_track(self.project_id, "original_vocal", self.guide_wav, "guide.wav")
                self.project = self.store.set_track(self.project_id, "current_cover", self.cover_wav, "cover.wav")
                project = self.align(offset)
                self.project = self.store.create_repair(self.project_id, repair_request(project))
                repair = self.project["repairs"][-1]
                self.assertEqual(repair["guide_source"]["source_time_map"]["knots"], [
                    {"project_sample": 800, "artifact_sample": 800 + offset},
                    {"project_sample": 1500, "artifact_sample": 1500 + offset},
                ])
                frozen = repair_revision_sha256(repair)
                self.assertEqual(repair_revision_sha256(self.store.get_project(self.project_id)["repairs"][-1]), frozen)
                # A new Project snapshot must not mutate the frozen Repair intent.
                self.project = self.store.set_track(self.project_id, "reference_voice", self.guide_wav, "ref.wav")
                self.assertEqual(self.project["guide_alignment_offset_samples"], offset)
                self.assertEqual(repair_revision_sha256(self.project["repairs"][-1]), frozen)
                self.project = self.store.set_track(self.project_id, "current_cover", self.cover_wav, "cover.wav")
                self.assertEqual(self.project["guide_alignment_offset_samples"], 0)
                self.assertEqual(self.project["repairs"][-1]["guide_source"]["source_time_map"],
                                 repair["guide_source"]["source_time_map"])
        self.project = self.store.create_repair(self.project_id, {"spans": SPAN})
        self.assertEqual(self.project["repairs"][-1]["guide_source"]["source_time_map"]["knots"][0],
                         {"project_sample": 800, "artifact_sample": 800})

    def test_session_time_map_exact_examples_at_zero_and_both_signs(self) -> None:
        span = {name: {"start_sample": 10_000, "end_sample": 20_000}
                for name in ("semantic_span", "blend_span", "render_span")}
        audio = wav_fixture(sample_rate=44_100, seconds=.6)
        for offset in (0, 2400, -2400):
            with self.subTest(offset=offset):
                project = self.store.create_project(f"example {offset}", 44_100)
                project_id = project["project_id"]
                project = self.store.set_track(project_id, "original_vocal", audio, "guide.wav")
                project = self.store.set_track(project_id, "current_cover", audio, "cover.wav")
                if offset:
                    project = self.store.set_guide_alignment(project_id, alignment_request(project, offset))
                created = self.store.create_repair(project_id, repair_request(project, spans=span))
                repair = created["repairs"][0]
                self.assertEqual(repair["spans"], span)
                self.assertEqual(repair["guide_source"]["source_time_map"]["knots"], [
                    {"project_sample": 10_000, "artifact_sample": 10_000 + offset},
                    {"project_sample": 20_000, "artifact_sample": 20_000 + offset},
                ])

    def test_mapped_render_bounds_and_profile_expansion_are_checked_before_mutation(self) -> None:
        longer = wav_fixture(sample_rate=44_100, seconds=.2)
        self.project = self.store.set_track(self.project_id, "original_vocal", longer, "long-guide.wav")
        self.project = self.store.set_track(self.project_id, "current_cover", longer, "long-cover.wav")
        self.align(-801)
        before = self.project
        with self.assertRaises(ValidationError):
            self.store.create_repair(self.project_id, repair_request(before))
        self.assertEqual(self.store.get_project(self.project_id), before)
        self.align(2400)
        project = self.project
        local_span = {name: {"start_sample": 800, "end_sample": 1500}
                      for name in ("semantic_span", "blend_span", "render_span")}
        self.align(5000)
        before_expansion = self.project
        with self.assertRaises(ValidationError):
            self.store.create_repair(self.project_id,
                                     repair_request(before_expansion, spans=local_span, profile=True))
        self.assertEqual(self.store.get_project(self.project_id), before_expansion)
        self.align(2400)
        project = self.project
        expanded = self.store.create_repair(
            self.project_id, repair_request(project, spans=local_span, profile=True))["repairs"][-1]
        render = expanded["spans"]["render_span"]
        self.assertEqual(render, {"start_sample": 800, "end_sample": 4328})
        self.assertEqual(expanded["spans"]["semantic_span"], local_span["semantic_span"])
        self.assertEqual(expanded["spans"]["blend_span"], local_span["blend_span"])
        self.assertEqual(expanded["guide_source"]["source_time_map"]["knots"], [
            {"project_sample": render["start_sample"], "artifact_sample": render["start_sample"] + 2400},
            {"project_sample": render["end_sample"], "artifact_sample": render["end_sample"] + 2400},
        ])

    def test_right_guide_boundary_rejects_repair_after_valid_alignment(self) -> None:
        self.align(3000)
        before = self.project
        with self.assertRaises(ValidationError):
            self.store.create_repair(self.project_id, repair_request(before))
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_undo_invalidates_stale_alignment_request(self) -> None:
        self.align(2400)
        stale = alignment_request(self.project, 100)
        self.store.undo(self.project_id)
        before = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.store.set_guide_alignment(self.project_id, stale)
        self.assertEqual(self.store.get_project(self.project_id), before)

    def test_track_replacement_reset_and_legacy_read_without_rewrite(self) -> None:
        self.align(2400)
        self.project = self.store.set_track(self.project_id, "original_vocal", self.guide_wav, "guide2.wav")
        self.assertEqual(self.project["guide_alignment_offset_samples"], 0)
        self.align(-200)
        self.project = self.store.set_track(self.project_id, "current_cover", self.cover_wav, "cover2.wav")
        self.assertEqual(self.project["guide_alignment_offset_samples"], 0)
        snapshot_path = self.store._snapshot_path(self.project_id, self.project["history_state"]["head_revision_id"])
        manifest_path = self.store._manifest_path(self.project_id)
        for path in (snapshot_path, manifest_path):
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw.pop("guide_alignment_offset_samples")
            path.write_text(json.dumps(raw), encoding="utf-8")
        snapshot_before, manifest_before = snapshot_path.read_bytes(), manifest_path.read_bytes()
        legacy = self.store.get_project(self.project_id)
        self.assertEqual(legacy["guide_alignment_offset_samples"], 0)
        self.assertEqual(snapshot_path.read_bytes(), snapshot_before)
        self.assertEqual(manifest_path.read_bytes(), manifest_before)
        updated = self.store.set_track(self.project_id, "reference_voice", self.guide_wav, "reference.wav")
        self.assertEqual(updated["guide_alignment_offset_samples"], 0)
        new_snapshot = self.store._read_json(
            self.store._snapshot_path(self.project_id, updated["history_state"]["head_revision_id"]))
        self.assertIn("guide_alignment_offset_samples", new_snapshot)

    def test_original_replacement_after_repair_keeps_frozen_guide_map(self) -> None:
        self.align(2400)
        self.project = self.store.create_repair(self.project_id, repair_request(self.project))
        frozen = deepcopy(self.project["repairs"][-1]["guide_source"]["source_time_map"])
        old_repair_id = self.project["repairs"][-1]["repair_id"]
        self.project = self.store.set_track(
            self.project_id, "original_vocal",
            wav_fixture(sample_rate=44_100, seconds=.1, frequency_hz=660), "new-guide.wav")
        self.assertEqual(self.project["guide_alignment_offset_samples"], 0)
        kept = next(item for item in self.project["repairs"] if item["repair_id"] == old_repair_id)
        self.assertEqual(kept["guide_source"]["source_time_map"], frozen)
        validate_project_document(self.project)

    def test_alignment_and_session_repair_from_same_snapshot_cannot_both_succeed(self) -> None:
        before = self.project
        barrier = threading.Barrier(2)

        def change_alignment():
            barrier.wait()
            return self.store.set_guide_alignment(self.project_id, alignment_request(before, 2400))

        def add_repair():
            barrier.wait()
            return self.store.create_repair(self.project_id, repair_request(before))

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(change_alignment), pool.submit(add_repair)]
            outcomes = []
            for future in futures:
                try:
                    outcomes.append(future.result(timeout=10))
                except ConflictError:
                    outcomes.append(None)
        self.assertEqual(sum(item is not None for item in outcomes), 1)

    def test_nontranslation_generation_and_quality_fail_before_attempt_or_mutation(self) -> None:
        self.align(2400)
        self.project = self.store.create_repair(self.project_id, repair_request(self.project))
        def distort(project: dict) -> None:
            project["repairs"][-1]["guide_source"]["source_time_map"]["knots"] = [
                {"project_sample": 800, "artifact_sample": 3200},
                {"project_sample": 1100, "artifact_sample": 3500},
                {"project_sample": 1500, "artifact_sample": 3901},
            ]
        self.project = self.store._mutate(
            self.project_id, "test_unsupported_map", distort,
            expected_head_revision_id=self.project["history_state"]["head_revision_id"],
            expected_document_revision=self.project["document_revision"],
        )
        repair = self.project["repairs"][-1]
        before = self.project
        server = create_server(self.store, port=0, vevo2_runtime_root=Path(self.temporary.name) / "unused")
        try:
            with patch("vocal_repairer.adapters.vevo2_fm.generate_vevo2_fm_candidate") as worker_entry:
                with self.assertRaisesRegex(ValidationError, "pure translation"):
                    server.generate_vevo2_local_candidate(self.project_id, repair["repair_id"], {
                        "document_revision": before["document_revision"],
                        "head_revision_id": before["history_state"]["head_revision_id"],
                        "experimental_authorized": True, "guide_alignment_confirmed": True,
                        "shifted_src": False,
                    })
                worker_entry.assert_not_called()
        finally:
            server.server_close()
        with self.assertRaisesRegex(ValidationError, "pure translation"):
            generate_vevo2_fm_candidate(
                self.store, self.project_id, repair["repair_id"],
                runtime_root=Path(self.temporary.name) / "unused", jobs_root=Path(self.temporary.name) / "jobs",
                guide_audio=b"", target_audio=b"", experimental_authorized=True,
                guide_alignment_confirmed=True, input_scope="repair_render",
                expected_repair_revision_sha256=repair_revision_sha256(repair),
            )
        with self.assertRaisesRegex(ValidationError, "pure translation"):
            CandidateEvaluationWorkflowService(self.store).evaluate_repair(self.project_id, repair["repair_id"])
        self.assertEqual(self.store.get_project(self.project_id), before)
        self.assertFalse((Path(self.temporary.name) / "jobs").exists())

    def test_quality_does_not_treat_identity_multiknot_map_as_supported(self) -> None:
        self.project = self.store.create_repair(self.project_id, repair_request(self.project))
        def distort(project: dict) -> None:
            project["repairs"][-1]["guide_source"]["source_time_map"]["knots"] = [
                {"project_sample": 800, "artifact_sample": 800},
                {"project_sample": 1100, "artifact_sample": 1100},
                {"project_sample": 1500, "artifact_sample": 1500},
            ]
        self.project = self.store._mutate(
            self.project_id, "test_unsupported_identity_map", distort,
            expected_head_revision_id=self.project["history_state"]["head_revision_id"],
            expected_document_revision=self.project["document_revision"],
        )
        before = self.project
        with self.assertRaisesRegex(ValidationError, "pure translation"):
            CandidateEvaluationWorkflowService(self.store).evaluate_repair(
                self.project_id, self.project["repairs"][-1]["repair_id"])
        self.assertEqual(self.store.get_project(self.project_id), before)


class GuideAlignmentHttpTests(unittest.TestCase):
    setUp = test_server.LocalServerTests.setUp
    tearDown = test_server.LocalServerTests.tearDown
    _request = test_server.LocalServerTests._request
    _json_request = test_server.LocalServerTests._json_request

    def test_explicit_alignment_endpoint(self) -> None:
        store = self.server.project_store
        project = store.create_project("http alignment", 44_100)
        project_id = project["project_id"]
        project = store.set_track(project_id, "original_vocal", wav_fixture(sample_rate=44_100), "guide.wav")
        project = store.set_track(project_id, "current_cover", wav_fixture(sample_rate=44_100), "cover.wav")
        path = f"/api/projects/{project_id}/alignment"
        status, changed = self._json_request("POST", path, alignment_request(project, 2400), token=True)
        self.assertEqual(status, 200)
        self.assertEqual(changed["guide_alignment_offset_samples"], 2400)
        status, _ = self._json_request("POST", path, alignment_request(project, 2400), token=True)
        self.assertEqual(status, 409)
        current = store.get_project(project_id)
        self.assertEqual(current["document_revision"], changed["document_revision"])
        self.assertEqual(current["history_state"], changed["history_state"])
        self.assertEqual(current["guide_alignment_offset_samples"], changed["guide_alignment_offset_samples"])


if __name__ == "__main__":
    unittest.main()
