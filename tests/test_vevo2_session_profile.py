"""Local Vevo2 Session render expansion; no model inference or real audio fixtures."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vocal_repairer.adapters.vevo2_fm import _validate_local_frame_compatibility
from vocal_repairer.audio import encode_pcm16_wav
from vocal_repairer.domain import repair_revision_sha256
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService
from tests.helpers import constant_audio


class Vevo2SessionProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = ProjectStore(Path(self.temporary.name))

    def project(self, rate: int = 48_000, total: int = 50_000) -> tuple[str, dict]:
        project = self.store.create_project("Local profile", rate)
        project_id = project["project_id"]
        for role, value in (("original_vocal", 120), ("current_cover", 240)):
            project = self.store.set_track(project_id, role,
                                           encode_pcm16_wav(constant_audio(rate, total, value)),
                                           f"{role}.wav")
        return project_id, project

    @staticmethod
    def normal_spans(semantic: tuple[int, int], rate: int, total: int,
                     render_ms: int = 120, blend_ms: int = 35) -> dict:
        start, end = semantic
        render_pad = (render_ms * rate + 500) // 1000
        blend_pad = (blend_ms * rate + 500) // 1000
        return {"semantic_span": {"start_sample": start, "end_sample": end},
                "blend_span": {"start_sample": max(0, start - blend_pad),
                               "end_sample": min(total, end + blend_pad)},
                "render_span": {"start_sample": max(0, start - render_pad),
                                "end_sample": min(total, end + render_pad)}}

    @staticmethod
    def snapshot(project: dict) -> dict:
        artifact_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
        return {"expected_document_revision": project["document_revision"],
                "expected_head_revision_id": project["history_state"]["head_revision_id"],
                "expected_current_cover_artifact_id": artifact_id,
                "expected_current_cover_blob_sha256": project["artifacts"][artifact_id]["blob_sha256"]}

    def create(self, project_id: str, project: dict, spans: dict, *,
               render_ms: int = 120, blend_ms: int = 35, profile: bool = True) -> dict:
        payload = {"spans": spans, "require_timebase_compatible": True,
                   **self.snapshot(project)}
        if profile:
            payload.update(generation_profile="vevo2_local",
                           span_controls={"render_context_ms": render_ms,
                                          "blend_margin_ms": blend_ms})
        return self.store.create_repair(project_id, payload)

    def test_48k_interior_preserves_semantic_blend_and_expands_right(self) -> None:
        project_id, project = self.project()
        normal = self.normal_spans((10_000, 11_000), 48_000, 50_000)
        created = self.create(project_id, project, normal)
        repair = created["repairs"][0]
        self.assertEqual(repair["spans"]["semantic_span"], normal["semantic_span"])
        self.assertEqual(repair["spans"]["blend_span"], normal["blend_span"])
        self.assertEqual(repair["spans"]["render_span"],
                         {"start_sample": 4_240, "end_sample": 19_600})
        self.assertEqual(repair["guide_source"]["target_duration_samples"], 15_360)
        unexpanded = deepcopy(repair)
        unexpanded["spans"]["render_span"] = normal["render_span"]
        self.assertNotEqual(repair_revision_sha256(repair), repair_revision_sha256(unexpanded))
        _validate_local_frame_compatibility(15_360, 48_000)
        self.assertEqual(created["candidates"], [])

    def test_48k_track_start_and_end(self) -> None:
        for semantic, expected in (
            ((1_000, 2_000), (0, 11_520)),
            ((18_000, 19_000), (8_480, 20_000)),
        ):
            with self.subTest(semantic=semantic):
                total = 20_000
                project_id, project = self.project(total=total)
                normal = self.normal_spans(semantic, 48_000, total)
                created = self.create(project_id, project, normal)
                render = created["repairs"][0]["spans"]["render_span"]
                self.assertEqual((render["start_sample"], render["end_sample"]), expected)
                self.assertEqual(created["repairs"][0]["spans"]["blend_span"], normal["blend_span"])

    def test_44100_and_one_sample_either_side_of_grid(self) -> None:
        project_id, project = self.project(rate=44_100)
        normal = self.normal_spans((10_000, 11_000), 44_100, 50_000)
        render = self.create(project_id, project, normal)["repairs"][0]["spans"]["render_span"]
        self.assertEqual(render, {"start_sample": 4_708, "end_sample": 18_820})
        _validate_local_frame_compatibility(14_112, 44_100)
        for size, expected in ((3_839, 3_840), (3_840, 3_840), (3_841, 7_680)):
            with self.subTest(size=size):
                project_id, project = self.project()
                normal = self.normal_spans((1_000, 1_000 + size), 48_000, 50_000, 0, 0)
                final = self.create(project_id, project, normal, render_ms=0, blend_ms=0)
                render = final["repairs"][0]["spans"]["render_span"]
                self.assertEqual(render["start_sample"], 1_000)
                self.assertEqual(render["end_sample"] - render["start_sample"], expected)
                if size == 3_840:
                    self.assertEqual(render, normal["render_span"])

    def test_default_generic_and_manual_session_keep_exact_spans(self) -> None:
        project_id, project = self.project()
        normal = self.normal_spans((10_000, 11_000), 48_000, 50_000)
        manual_session = self.create(project_id, project, normal, profile=False)
        self.assertEqual(manual_session["repairs"][0]["spans"], normal)
        generic = self.store.create_repair(project_id, {"spans": normal})
        self.assertEqual(generic["repairs"][1]["spans"], normal)
        self.assertEqual(len(generic["adoptions"]), 0)

    def test_short_track_and_bad_profile_or_geometry_fail_without_mutation(self) -> None:
        project_id, project = self.project(total=3_000)
        normal = self.normal_spans((100, 200), 48_000, 3_000, 0, 0)
        before = self.store.get_project(project_id)
        with self.assertRaisesRegex(ValidationError, "互換window"):
            self.create(project_id, project, normal, render_ms=0, blend_ms=0)
        self.assertEqual(self.store.get_project(project_id), before)
        for change in (
            {"generation_profile": "unknown"},
            {"generation_profile": "vevo2_local", "require_timebase_compatible": False},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValidationError):
                    self.store.create_repair(project_id, {"spans": normal, **change})
                self.assertEqual(self.store.get_project(project_id), before)
        tampered = {**normal, "render_span": {"start_sample": 0, "end_sample": 201}}
        with self.assertRaisesRegex(ValidationError, "Session margins"):
            self.create(project_id, project, tampered, render_ms=0, blend_ms=0)
        self.assertEqual(self.store.get_project(project_id), before)
        self.assertEqual(len(self.store.create_repair(project_id, {"spans": normal})["repairs"]), 1)

    def test_30_seconds_and_stale_same_length_cover(self) -> None:
        rate, total = 48_000, 1_450_000
        project_id, project = self.project(rate=rate, total=total)
        max_span = self.normal_spans((0, 30 * rate), rate, total, 0, 0)
        created = self.create(project_id, project, max_span, render_ms=0, blend_ms=0)
        self.assertEqual(created["repairs"][0]["spans"]["render_span"], max_span["render_span"])
        too_long = self.normal_spans((0, 30 * rate + 1), rate, total, 0, 0)
        before = self.store.get_project(project_id)
        with self.assertRaisesRegex(ValidationError, "30秒"):
            self.create(project_id, before, too_long, render_ms=0, blend_ms=0)
        self.assertEqual(self.store.get_project(project_id), before)
        self.assertEqual(len(self.store.create_repair(project_id, {"spans": too_long})["repairs"]), 2)

        project_id, project = self.project()
        stale_snapshot = project
        self.store.set_track(project_id, "current_cover",
                             encode_pcm16_wav(constant_audio(rate, 50_000, 333)), "changed.wav")
        before = self.store.get_project(project_id)
        normal = self.normal_spans((10_000, 11_000), rate, 50_000)
        with self.assertRaises(ConflictError):
            self.create(project_id, stale_snapshot, normal)
        self.assertEqual(self.store.get_project(project_id), before)

    def test_manual_candidate_quality_and_composite_stay_on_expanded_repair(self) -> None:
        project_id, project = self.project()
        first = self.normal_spans((1_000, 1_100), 48_000, 50_000, 0, 0)
        created = self.create(project_id, project, first, render_ms=0, blend_ms=0)
        repair = created["repairs"][0]
        render = repair["spans"]["render_span"]
        self.assertEqual(render, {"start_sample": 1_000, "end_sample": 4_840})
        with self.assertRaisesRegex(ValidationError, "candidate must match"):
            self.store.import_candidate(project_id, repair["repair_id"],
                                        encode_pcm16_wav(constant_audio(48_000, 100, 500)), "old.wav")
        self.store.import_candidate(project_id, repair["repair_id"],
                                    encode_pcm16_wav(constant_audio(48_000, 3_840, 500)), "new.wav")
        second = self.normal_spans((4_000, 4_100), 48_000, 50_000, 0, 0)
        created = self.create(project_id, self.store.get_project(project_id), second,
                              render_ms=0, blend_ms=0)
        self.assertEqual(len(created["composite_repair_regions"]), 2)
        self.assertEqual(created["adoptions"], [])
        evaluated = CandidateEvaluationWorkflowService(self.store).evaluate_repair(
            project_id, repair["repair_id"])
        self.assertEqual(len(evaluated["repairs"]), 2)
        self.assertEqual(evaluated["repairs"][0]["spans"]["blend_span"], first["blend_span"])


if __name__ == "__main__":
    unittest.main()
