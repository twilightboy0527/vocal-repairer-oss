"""Current draft Repair cancellation without artifact or history deletion."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from vocal_repairer.audio import encode_pcm16_wav
from vocal_repairer.domain import repair_revision_sha256, validate_project_document
from vocal_repairer.errors import ConflictError, NotFoundError, ValidationError
from vocal_repairer.project_store import ProjectStore
from tests.helpers import wav_fixture


def spans(start: int, end: int, *, full: int | None = None) -> dict:
    local = {"start_sample": start, "end_sample": end}
    return {"semantic_span": local, "blend_span": local,
            "render_span": {"start_sample": 0, "end_sample": full} if full else local}


def cancel_request(project: dict, repair: dict, **changes: object) -> dict:
    return {"expected_document_revision": project["document_revision"],
            "expected_head_revision_id": project["history_state"]["head_revision_id"],
            "expected_repair_revision_sha256": repair_revision_sha256(repair), **changes}


class DraftRepairCancelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root)
        project = self.store.create_project("Cancel test", 44_100)
        self.project_id = project["project_id"]
        self.store.set_track(self.project_id, "original_vocal",
                             wav_fixture(sample_rate=44_100, seconds=0.1), "original.wav")
        self.project = self.store.set_track(self.project_id, "current_cover",
                                            wav_fixture(sample_rate=44_100, seconds=0.1), "cover.wav")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def add_repair(self, start: int = 100, end: int = 200, *, full: int | None = None) -> dict:
        self.project = self.store.create_repair(self.project_id, {"spans": spans(start, end, full=full)})
        return self.project["repairs"][-1]

    def cancel(self, repair: dict, project: dict | None = None) -> dict:
        before = project or self.store.get_project(self.project_id)
        return self.store.cancel_draft_repair(self.project_id, repair["repair_id"], cancel_request(before, repair))

    def assert_unchanged(self, before: dict) -> None:
        self.assertEqual(self.store.get_project(self.project_id), before)
        validate_project_document(before)

    def test_cancel_creates_snapshot_preserves_history_and_undo_restores_repair(self) -> None:
        repair = self.add_repair()
        before = self.store.get_project(self.project_id)
        base_wav = self.store.export_full_wav(self.project_id)
        old_head = before["history_state"]["head_revision_id"]
        cancelled = self.cancel(repair, before)
        self.assertEqual(cancelled["repairs"], [])
        self.assertEqual(cancelled["composite_repair_regions"], [])
        self.assertEqual(cancelled["document_revision"], before["document_revision"] + 1)
        self.assertNotEqual(cancelled["history_state"]["head_revision_id"], old_head)
        self.assertEqual(self.store.export_full_wav(self.project_id), base_wav)
        history_dir = self.root / "projects" / self.project_id / "history"
        old_snapshot = json.loads((history_dir / "snapshots" / f"{old_head}.json").read_text(encoding="utf-8"))
        self.assertEqual(old_snapshot["repairs"][0]["repair_id"], repair["repair_id"])
        history = json.loads((history_dir / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(history["entries"][cancelled["history_state"]["head_revision_id"]]["action"],
                         "repair_cancelled")
        undone = self.store.undo(self.project_id)
        self.assertEqual(undone["repairs"], before["repairs"])
        self.assertEqual(undone["history_state"]["head_revision_id"], old_head)
        self.assertEqual(self.store.redo(self.project_id)["repairs"], [])

    def test_candidate_and_adoption_references_reject_without_mutation(self) -> None:
        repair = self.add_repair()
        self.project = self.store.import_candidate(
            self.project_id, repair["repair_id"],
            wav_fixture(sample_rate=44_100, seconds=100 / 44_100, frequency_hz=600), "candidate.wav")
        before = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.cancel(repair, before)
        self.assert_unchanged(before)
        self.store.adopt_candidate(self.project_id, before["candidates"][0]["candidate_id"])
        adopted = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.cancel(repair, adopted)
        self.assert_unchanged(adopted)

    def test_historical_candidate_after_undo_does_not_block_current_cancel(self) -> None:
        repair = self.add_repair()
        self.store.import_candidate(
            self.project_id, repair["repair_id"],
            wav_fixture(sample_rate=44_100, seconds=100 / 44_100), "historical.wav")
        restored = self.store.undo(self.project_id)
        self.assertEqual(restored["candidates"], [])
        cancelled = self.cancel(repair, restored)
        self.assertEqual(cancelled["repairs"], [])
        self.assertEqual(cancelled["candidates"], [])
        history = self.store._read_json(self.store._history_path(self.project_id))
        self.assertTrue(history["abandoned_revision_ids"])

    def test_defensive_adoption_check_with_no_candidate(self) -> None:
        repair = self.add_repair()
        current = self.store.get_project(self.project_id)
        corrupted = deepcopy(current)
        corrupted["adoptions"].append({"repair_id": repair["repair_id"], "candidate_id": "missing"})
        history = self.store._read_json(self.store._history_path(self.project_id))
        with patch.object(self.store, "_read_head", return_value=(corrupted, history)):
            with self.assertRaises(ConflictError):
                self.cancel(repair, current)
        self.assert_unchanged(current)

    def test_stale_base_and_unknown_repair_rejected(self) -> None:
        repair = self.add_repair()
        self.project = self.store.set_track(
            self.project_id, "current_cover",
            wav_fixture(sample_rate=44_100, seconds=0.1, frequency_hz=660), "new-cover.wav")
        self.assertEqual(self.project["repairs"][0]["status"], "stale_base")
        before = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.cancel(repair, before)
        with self.assertRaises(NotFoundError):
            self.store.cancel_draft_repair(self.project_id, "repair_" + "0" * 32,
                                           cancel_request(before, repair))
        self.assert_unchanged(before)

    def test_revision_head_and_repair_revision_mismatch_reject(self) -> None:
        repair = self.add_repair()
        before = self.store.get_project(self.project_id)
        request = cancel_request(before, repair)
        for change in ({"expected_document_revision": before["document_revision"] - 1},
                       {"expected_head_revision_id": "revision_stale"},
                       {"expected_repair_revision_sha256": "0" * 64}):
            with self.subTest(change=change), self.assertRaises(ConflictError):
                self.store.cancel_draft_repair(self.project_id, repair["repair_id"], {**request, **change})
            self.assert_unchanged(before)
        for change in ({"expected_document_revision": True},
                       {"expected_head_revision_id": None},
                       {"expected_repair_revision_sha256": "bad"}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                self.store.cancel_draft_repair(self.project_id, repair["repair_id"], {**request, **change})
            self.assert_unchanged(before)

    def test_current_cover_binding_mismatch_rejects_before_persist(self) -> None:
        repair = self.add_repair()
        current = self.store.get_project(self.project_id)
        history = self.store._read_json(self.store._history_path(self.project_id))
        for field in ("base_current_cover_artifact_id", "base_current_cover_sha256"):
            corrupted = deepcopy(current)
            corrupted["repairs"][0][field] = "different"
            with self.subTest(field=field), patch.object(self.store, "_read_head", return_value=(corrupted, history)):
                with self.assertRaises(ConflictError):
                    self.cancel(repair, current)
        self.assert_unchanged(current)

    def test_guide_artifact_reference_rejects_without_cascade(self) -> None:
        repair = self.add_repair()
        guide_id = "guide_" + uuid4().hex
        project = self.store.get_project(self.project_id)
        guide_artifact_id = project["tracks"]["original_vocal"]["canonical_artifact_id"]
        guide_audio = project["artifacts"][guide_artifact_id]

        def attach(value: dict) -> None:
            target = value["repairs"][0]
            value["guide_artifacts"].append({
                "guide_artifact_id": guide_id,
                "target_repair_id": target["repair_id"],
                "target_repair_revision_sha256": repair_revision_sha256(target),
                "target_base_current_cover_artifact_id": target["base_current_cover_artifact_id"],
                "target_base_current_cover_sha256": target["base_current_cover_sha256"],
                "target_render_span": target["spans"]["render_span"],
                "audio_artifact_id": guide_artifact_id,
                "audio_sha256": guide_audio["blob_sha256"],
                "source_kind": "imported_guide",
                "time_map": {"knots": [
                    {"project_sample": 100, "artifact_sample": 0},
                    {"project_sample": 200, "artifact_sample": guide_audio["audio"]["sample_count"]}],
                    "interpolation": "linear_monotonic", "extrapolation": "forbidden"},
                "effective_content": {}, "provenance": {"kind": "user_import"},
                "rights_status": "user_confirmed", "user_confirmed": True,
                "created_at": value["updated_at"],
            })

        before = self.store._mutate(self.project_id, "guide_artifact_attached", attach,
                                    expected_head_revision_id=project["history_state"]["head_revision_id"],
                                    expected_document_revision=project["document_revision"])
        with self.assertRaises(ConflictError):
            self.cancel(repair, before)
        self.assert_unchanged(before)
        self.assertEqual(before["guide_artifacts"][0]["target_repair_id"], repair["repair_id"])

    def test_cancel_bridge_recalculates_composites_without_changing_adopted_full_export(self) -> None:
        a = self.add_repair(100, 200)
        bridge = self.add_repair(180, 320)
        c = self.add_repair(300, 400)
        self.assertEqual(len(self.project["composite_repair_regions"]), 1)
        self.project = self.store.import_candidate(self.project_id, a["repair_id"],
                                                   wav_fixture(sample_rate=44_100, seconds=100 / 44_100,
                                                               frequency_hz=660), "a.wav")
        self.project = self.store.adopt_candidate(self.project_id, self.project["candidates"][0]["candidate_id"])
        before_pcm = self.store.export_full_wav(self.project_id)
        _, before_region = self.store.export_repair_region_wav(self.project_id, a["repair_id"])
        self.assertEqual(before_region.to_dict(), {"start_sample": 100, "end_sample": 400})
        cancelled = self.cancel(bridge)
        self.assertEqual(len(cancelled["composite_repair_regions"]), 2)
        self.assertEqual([region["repair_ids"] for region in cancelled["composite_repair_regions"]],
                         [[a["repair_id"]], [c["repair_id"]]])
        self.assertEqual(self.store.export_full_wav(self.project_id), before_pcm)
        self.assertEqual(cancelled["adoptions"][0]["repair_id"], a["repair_id"])
        _, after_region = self.store.export_repair_region_wav(self.project_id, a["repair_id"])
        self.assertEqual(after_region.to_dict(), {"start_sample": 100, "end_sample": 200})

    def test_candidate_import_race_never_commits_both(self) -> None:
        repair = self.add_repair()
        before = self.store.get_project(self.project_id)
        gate = threading.Barrier(2)
        candidate_wav = wav_fixture(sample_rate=44_100, seconds=100 / 44_100, frequency_hz=660)

        def run_cancel() -> object:
            gate.wait(timeout=5)
            try:
                return self.cancel(repair, before)
            except (ConflictError, NotFoundError):
                return None

        def run_import() -> object:
            gate.wait(timeout=5)
            try:
                return self.store.import_candidate(self.project_id, repair["repair_id"],
                                                   candidate_wav, "race.wav")
            except (ConflictError, NotFoundError):
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            cancelled = executor.submit(run_cancel)
            imported = executor.submit(run_import)
            outcomes = (cancelled.result(timeout=10), imported.result(timeout=10))
        self.assertEqual(sum(item is not None for item in outcomes), 1)
        current = self.store.get_project(self.project_id)
        validate_project_document(current)
        if current["candidates"]:
            self.assertEqual(current["repairs"][0]["repair_id"], repair["repair_id"])
        else:
            self.assertEqual(current["repairs"], [])

    def test_bound_overlay_preview_is_retained_but_promotion_rejects(self) -> None:
        repair = self.add_repair(100, 200, full=4_410)
        before = self.store.get_project(self.project_id)
        cover = self.store.track_audio(self.project_id, "current_cover")
        preview_id = "v2_" + uuid4().hex
        from vocal_repairer.domain import SampleSpan
        with self.store.overlay_preview_base(self.project_id, before["document_revision"],
                                             before["history_state"]["head_revision_id"], cover,
                                             repair_id=repair["repair_id"],
                                             affected_span=SampleSpan(100, 200)) as base:
            path = self.store.save_overlay_preview(preview_id, encode_pcm16_wav(cover), cover, base)
        self.cancel(repair, before)
        after = self.store.get_project(self.project_id)
        with self.assertRaises(ConflictError):
            self.store.promote_overlay_preview(self.project_id, preview_id)
        self.assert_unchanged(after)
        self.assertTrue(path.exists())
        self.assertTrue(path.with_suffix(".json").exists())
        self.store.undo(self.project_id)
        self.assertEqual(self.store.get_project(self.project_id)["repairs"][0]["repair_id"], repair["repair_id"])
