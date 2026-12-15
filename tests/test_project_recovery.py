from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vocal_repairer.errors import ValidationError
from vocal_repairer.project_store import ProjectStore


class ProjectRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = ProjectStore(self.root)

    def rename(self, project: dict) -> dict:
        return self.store._mutate(
            project["project_id"], "rename", lambda doc: doc.update(name="renamed"),
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )

    @staticmethod
    def fail_replace(filename: str):
        replace = os.replace

        def interrupted(source: Path, destination: Path) -> None:
            if destination.name == filename:
                raise OSError("simulated failure during publication")
            replace(source, destination)

        return patch("vocal_repairer.project_store.os.replace", side_effect=interrupted)

    def test_interrupted_index_update_leaves_orphan_uncommitted_and_redo_available(self) -> None:
        initial = self.store.create_project("original", 48_000)
        project_id = initial["project_id"]
        edited = self.rename(initial)
        before = self.store.undo(project_id)
        index = self.store._history_path(project_id)
        committed = index.read_bytes()
        with self.fail_replace("index.json"), self.assertRaises(OSError):
            self.rename(before)
        self.assertEqual(index.read_bytes(), committed)
        self.assertFalse(list(index.parent.glob("*.tmp")))
        self.assertEqual(len(list((index.parent / "snapshots").glob("*.json"))), 3)
        reopened = ProjectStore(self.root)
        self.assertEqual(reopened.get_project(project_id), before)
        self.assertEqual(reopened.redo(project_id), edited)

    def test_manifest_failure_does_not_report_failed_edits_or_prevent_reopen(self) -> None:
        with self.fail_replace("project.json"):
            initial = self.store.create_project("original", 44_100)
            project_id = initial["project_id"]
            edited = self.rename(initial)
            self.assertEqual(self.store.undo(project_id)["name"], "original")
            self.assertEqual(self.store.redo(project_id), edited)
            self.assertEqual(ProjectStore(self.root).get_project(project_id), edited)
            manifest = self.store._manifest_path(project_id)
            self.assertFalse(manifest.exists())
        self.assertEqual(ProjectStore(self.root).get_project(project_id), edited)
        self.assertEqual(json.loads(manifest.read_bytes())["name"], "renamed")

    def test_invalid_utf8_cache_is_repaired_but_invalid_index_is_never_replaced(self) -> None:
        project = self.store.create_project("original", 48_000)
        project_id = project["project_id"]
        manifest = self.store._manifest_path(project_id)
        manifest.write_bytes(b"\xff")
        self.assertEqual(self.store.get_project(project_id), project)
        repaired = manifest.read_bytes()
        self.assertEqual(json.loads(repaired)["name"], "original")
        index = self.store._history_path(project_id)
        index.write_bytes(b"\xff")
        with self.assertRaises(ValidationError):
            self.store.get_project(project_id)
        self.assertEqual(index.read_bytes(), b"\xff")
        self.assertEqual(manifest.read_bytes(), repaired)

    def test_excessively_nested_cache_cannot_block_edit_or_reopen(self) -> None:
        initial = self.store.create_project("original", 48_000)
        project_id = initial["project_id"]
        manifest = self.store._manifest_path(project_id)
        nested = b'{"nested":' + b"[" * 10000 + b"]" * 10000 + b"}"
        manifest.write_bytes(nested)
        edited = self.rename(initial)
        self.assertEqual(json.loads(manifest.read_bytes())["name"], "renamed")
        manifest.write_bytes(nested)
        self.assertEqual(ProjectStore(self.root).get_project(project_id), edited)
        self.assertEqual(json.loads(manifest.read_bytes())["name"], "renamed")

    def test_snapshot_writes_do_not_require_hard_links(self) -> None:
        with patch("os.link", side_effect=OSError("hard links unavailable")):
            initial = self.store.create_project("original", 48_000)
            edited = self.rename(initial)
            self.assertEqual(ProjectStore(self.root).get_project(initial["project_id"]), edited)

    def test_failed_snapshot_flush_never_publishes_the_new_revision(self) -> None:
        initial = self.store.create_project("original", 48_000)
        with patch("os.fsync", side_effect=OSError("simulated flush failure")), self.assertRaises(OSError):
            self.rename(initial)
        self.assertEqual(ProjectStore(self.root).get_project(initial["project_id"]), initial)

    def test_undo_rejects_invalid_history_before_publishing_cursor(self) -> None:
        initial = self.store.create_project("original", 44_100)
        self.rename(initial)
        project_id = initial["project_id"]
        index = self.store._history_path(project_id)
        history = json.loads(index.read_bytes())
        history["active_revision_ids"][0] = "../../project"
        index.write_text(json.dumps(history), encoding="utf-8")
        before = index.read_bytes()
        with self.assertRaises(ValidationError):
            self.store.undo(project_id)
        self.assertEqual(index.read_bytes(), before)

    def test_undo_rejects_snapshots_from_another_project_or_revision(self) -> None:
        initial = self.store.create_project("original", 48_000)
        current = self.rename(initial)
        other = self.store.create_project("other", 48_000)
        project_id = initial["project_id"]
        snapshot = self.store._snapshot_path(project_id, initial["history_state"]["head_revision_id"])
        index = self.store._history_path(project_id)
        before = index.read_bytes()
        for wrong in (other, current):
            with self.subTest(project=wrong["name"]):
                source = self.store._snapshot_path(wrong["project_id"], wrong["history_state"]["head_revision_id"])
                snapshot.write_bytes(source.read_bytes())
                with self.assertRaises(ValidationError):
                    self.store.undo(project_id)
                self.assertEqual(index.read_bytes(), before)
                self.assertEqual(self.store.get_project(project_id), current)

    def test_existing_orphan_snapshot_cannot_be_overwritten(self) -> None:
        initial = self.store.create_project("original", 48_000)
        project_id = initial["project_id"]
        revision = "revision_" + "1" * 32
        snapshot = self.store._snapshot_path(project_id, revision)
        snapshot.write_bytes(b"preserve me")
        with patch("vocal_repairer.project_store.new_id", return_value=revision):
            with self.assertRaises(ValidationError):
                self.rename(initial)
        self.assertEqual(snapshot.read_bytes(), b"preserve me")
        self.assertEqual(self.store.get_project(project_id), initial)
