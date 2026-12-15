from __future__ import annotations

from copy import deepcopy
import json
import tempfile
import threading
import unittest
from pathlib import Path

from vocal_repairer.domain import new_id, quality_payload_sha256, utc_now
from vocal_repairer.errors import ConflictError
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService

from tests.helpers import wav_fixture


def benchmark_record(label: str) -> dict:
    created_at = utc_now()
    payload = {
        "benchmark_id": new_id("benchmark"),
        "label": label,
        "status": "MODEL_FREE_TEST_RECORD",
        "created_at": created_at,
    }
    return {
        "record_id": new_id("benchmarkrecord"),
        "record_type": "BENCHMARK_RUN",
        "payload": payload,
        "record_sha256": quality_payload_sha256(payload),
        "created_at": created_at,
        "finalized": True,
    }


class Phase2CPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _workflow_project(self) -> tuple[str, str]:
        project = self.store.create_project("quality persistence", 48_000)
        project_id = project["project_id"]
        self.store.set_track(
            project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2),
            "current.wav",
        )
        project = self.store.create_repair(
            project_id,
            {
                "spans": {
                    "semantic_span": {"start_sample": 3_000, "end_sample": 4_000},
                    "blend_span": {"start_sample": 2_800, "end_sample": 4_200},
                    "render_span": {"start_sample": 2_500, "end_sample": 4_500},
                }
            },
        )
        repair_id = project["repairs"][0]["repair_id"]
        self.store.import_candidate(
            project_id,
            repair_id,
            wav_fixture(sample_rate=48_000, seconds=2_000 / 48_000, frequency_hz=660),
            "candidate.wav",
        )
        return project_id, repair_id

    def test_finalized_records_reopen_and_undo_redo_exactly(self) -> None:
        project_id, repair_id = self._workflow_project()
        completed = CandidateEvaluationWorkflowService(self.store).evaluate_repair(project_id, repair_id)
        frozen_quality = deepcopy(completed["quality"])
        reopened = ProjectStore(self.root).get_project(project_id)
        self.assertEqual(reopened["quality"], frozen_quality)
        undone = self.store.undo(project_id)
        self.assertEqual(undone["quality"]["evaluations"], [])
        self.assertEqual(undone["adoptions"], [])
        redone = self.store.redo(project_id)
        self.assertEqual(redone["quality"], frozen_quality)
        self.assertEqual(redone["adoptions"], completed["adoptions"])

    def test_identical_append_is_idempotent_and_same_id_conflict_is_rejected(self) -> None:
        project = self.store.create_project("idempotence", 48_000)
        project_id = project["project_id"]
        record = benchmark_record("first")
        first = self.store.append_quality_record(project_id, "benchmark_runs", record)
        second = self.store.append_quality_record(project_id, "benchmark_runs", deepcopy(record))
        self.assertEqual(second["document_revision"], first["document_revision"])
        self.assertEqual(second["quality"]["benchmark_runs"], [record])
        conflicting = deepcopy(record)
        conflicting["payload"]["label"] = "different"
        conflicting["record_sha256"] = quality_payload_sha256(conflicting["payload"])
        with self.assertRaisesRegex(ConflictError, "another payload"):
            self.store.append_quality_record(project_id, "benchmark_runs", conflicting)

    def test_mutating_a_finalized_record_through_a_new_snapshot_is_forbidden(self) -> None:
        project = self.store.create_project("immutable", 48_000)
        project_id = project["project_id"]
        project = self.store.append_quality_record(
            project_id, "benchmark_runs", benchmark_record("immutable")
        )

        def mutate(document: dict) -> None:
            document["quality"]["benchmark_runs"][0]["payload"]["label"] = "overwritten"
            document["quality"]["benchmark_runs"][0]["record_sha256"] = quality_payload_sha256(
                document["quality"]["benchmark_runs"][0]["payload"]
            )

        with self.assertRaisesRegex(ConflictError, "append-only"):
            self.store._mutate(  # type: ignore[attr-defined] -- intentional invariant probe
                project_id,
                "test_illegal_quality_overwrite",
                mutate,
                expected_head_revision_id=project["history_state"]["head_revision_id"],
                expected_document_revision=project["document_revision"],
            )

    def test_two_store_instances_cannot_finalize_from_the_same_head(self) -> None:
        project = self.store.create_project("quality CAS", 48_000)
        project_id = project["project_id"]
        other = ProjectStore(self.root)
        barrier = threading.Barrier(2)
        results: list[str] = []

        def write(store: ProjectStore, label: str) -> None:
            barrier.wait(timeout=3)
            try:
                store.append_quality_records(
                    project_id,
                    {"benchmark_runs": [benchmark_record(label)]},
                    expected_head_revision_id=project["history_state"]["head_revision_id"],
                    expected_document_revision=project["document_revision"],
                )
                results.append("ok")
            except ConflictError:
                results.append("conflict")

        threads = [
            threading.Thread(target=write, args=(self.store, "one")),
            threading.Thread(target=write, args=(other, "two")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertCountEqual(results, ["ok", "conflict"])
        self.assertEqual(len(self.store.get_project(project_id)["quality"]["benchmark_runs"]), 1)

    def test_pre_phase2c_snapshot_is_read_with_empty_additive_quality_state(self) -> None:
        project = self.store.create_project("legacy", 44_100)
        project_id = project["project_id"]
        history_path = self.root / "projects" / project_id / "history" / "index.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        revision_id = history["active_revision_ids"][history["cursor"]]
        snapshot_path = self.root / "projects" / project_id / "history" / "snapshots" / f"{revision_id}.json"
        legacy = json.loads(snapshot_path.read_text(encoding="utf-8"))
        legacy.pop("quality")
        snapshot_path.write_text(json.dumps(legacy), encoding="utf-8")
        (self.root / "projects" / project_id / "project.json").write_text(
            json.dumps(legacy), encoding="utf-8"
        )
        normalized = ProjectStore(self.root).get_project(project_id)
        self.assertEqual(normalized["quality"]["schema_version"], "vocal-repairer.project-quality/1.0")
        self.assertEqual(normalized["quality"]["evaluations"], [])


if __name__ == "__main__":
    unittest.main()
