from __future__ import annotations

from copy import deepcopy
import json
import tempfile
import threading
import unittest
from pathlib import Path

from vocal_repairer.audio import decode_pcm16_wav
from vocal_repairer.domain import (
    HUTAO_KNOWN_SHA256,
    SampleSpan,
    build_composite_regions,
    repair_revision_sha256,
    validate_project_document,
)
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.project_store import ProjectStore

from tests.helpers import wav_fixture


class _UndoRedoABAProjectStore(ProjectStore):
    """Inject an undo/read/redo cycle when code re-reads through composed_audio."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.inject_on_next_composition = False
        self.injection_count = 0

    def composed_audio(self, project_id: str):
        if not self.inject_on_next_composition:
            return super().composed_audio(project_id)
        self.inject_on_next_composition = False
        self.injection_count += 1
        self.undo(project_id)
        try:
            return super().composed_audio(project_id)
        finally:
            self.redo(project_id)


class ProjectStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _loaded_project(self, store: ProjectStore | None = None) -> dict:
        active_store = store or self.store
        project = active_store.create_project("テスト project", 48_000)
        project_id = project["project_id"]
        active_store.set_track(
            project_id,
            "original_vocal",
            wav_fixture(sample_rate=44_100, seconds=0.2, channels=2),
            "原音 vocal.wav",
        )
        return active_store.set_track(
            project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330),
            "current.wav",
        )

    def _adopted_project(self, store: ProjectStore) -> tuple[dict, str, str]:
        project = self._loaded_project(store)
        project_id = project["project_id"]
        project = store.create_repair(
            project_id,
            {
                "spans": {
                    "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
                    "blend_span": {"start_sample": 900, "end_sample": 1_600},
                    "render_span": {"start_sample": 800, "end_sample": 1_800},
                }
            },
        )
        repair_id = project["repairs"][0]["repair_id"]
        project = store.import_candidate(
            project_id,
            repair_id,
            wav_fixture(
                sample_rate=48_000,
                seconds=1_000 / 48_000,
                frequency_hz=660,
                amplitude=20_000,
            ),
            "adopted-candidate.wav",
        )
        candidate_id = project["candidates"][0]["candidate_id"]
        project = store.adopt_candidate(project_id, candidate_id)
        return project, repair_id, candidate_id

    def test_project_json_and_stereo_provenance(self) -> None:
        project = self._loaded_project()
        original = project["tracks"]["original_vocal"]
        artifact = project["artifacts"][original["canonical_artifact_id"]]
        self.assertEqual(artifact["audio"]["channels"], 1)
        self.assertEqual(artifact["audio"]["sample_rate"], 48_000)
        self.assertEqual(artifact["derivation"]["channel_conversion"], "equal_weight_mono_downmix")
        self.assertEqual(project["timeline"]["end_sample"], 9_600)
        registry = project["model_registry"][0]
        self.assertEqual(registry["sha256"], HUTAO_KNOWN_SHA256)
        self.assertFalse(registry["load_permitted"])
        manifest = self.root / "projects" / project["project_id"] / "project.json"
        stored = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertNotIn("history_state", stored)
        for item in stored["artifacts"].values():
            self.assertFalse(Path(item["relative_path"]).is_absolute())

    def test_manual_candidate_adoption_undo_redo_and_export(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        project = self.store.create_repair(
            project_id,
            {
                "label": "いーじー",
                "target_text": "いーいー",
                "issue_type": "pronunciation",
                "strategy": "voice_conversion",
                "spans": {
                    "semantic_span": {"start_sample": 3_000, "end_sample": 4_000},
                    "blend_span": {"start_sample": 2_800, "end_sample": 4_200},
                    "render_span": {"start_sample": 2_500, "end_sample": 4_500},
                },
            },
        )
        repair_id = project["repairs"][0]["repair_id"]
        candidate_payload = wav_fixture(
            sample_rate=48_000,
            seconds=2_000 / 48_000,
            frequency_hz=550,
            amplitude=20_000,
        )
        project = self.store.import_candidate(project_id, repair_id, candidate_payload, "candidate.wav")
        candidate_id = project["candidates"][0]["candidate_id"]
        base = self.store.track_audio(project_id, "current_cover")
        project = self.store.adopt_candidate(project_id, candidate_id)
        adopted_bytes = self.store.export_full_wav(project_id)
        adopted = decode_pcm16_wav(adopted_bytes)
        self.assertEqual(adopted.frame_count, base.frame_count)
        self.assertEqual(adopted.samples[:2_800], base.samples[:2_800])
        self.assertEqual(adopted.samples[4_200:], base.samples[4_200:])
        self.assertNotEqual(adopted.samples[3_500], base.samples[3_500])

        undone = self.store.undo(project_id)
        self.assertEqual(undone["adoptions"], [])
        self.assertEqual(decode_pcm16_wav(self.store.export_full_wav(project_id)).samples, base.samples)
        redone = self.store.redo(project_id)
        self.assertEqual(len(redone["adoptions"]), 1)
        self.assertEqual(self.store.export_full_wav(project_id), adopted_bytes)

        region_payload, region_span = self.store.export_repair_region_wav(project_id, repair_id)
        self.assertEqual(region_span, SampleSpan(2_800, 4_200))
        self.assertEqual(decode_pcm16_wav(region_payload).frame_count, 1_400)

        stale_candidate = deepcopy(redone)
        stale_candidate["repairs"][0]["target_text"] = "別の修復意図"
        with self.assertRaises(ValidationError):
            validate_project_document(stale_candidate)

    def test_create_clip_uses_one_snapshot_across_undo_redo_aba(self) -> None:
        store = _UndoRedoABAProjectStore(self.root)
        project, _, _ = self._adopted_project(store)
        project_id = project["project_id"]
        span = SampleSpan(900, 1_600)
        snapshot_a_audio = store.composed_audio(project_id)
        base_audio = store.track_audio(project_id, "current_cover")
        expected_samples = snapshot_a_audio.samples[span.start_sample : span.end_sample]
        self.assertNotEqual(
            expected_samples,
            base_audio.samples[span.start_sample : span.end_sample],
        )
        snapshot_a_adoptions = sorted(item["adoption_id"] for item in project["adoptions"])

        store.inject_on_next_composition = True
        created = store.create_clip(project_id, span.to_dict())

        self.assertEqual(store.injection_count, 0)
        clip = created["clips"][-1]
        artifact = created["artifacts"][clip["artifact_id"]]
        artifact_path = self.root / "projects" / project_id / artifact["relative_path"]
        saved_audio = decode_pcm16_wav(artifact_path.read_bytes())
        self.assertEqual(saved_audio.samples, expected_samples)
        self.assertEqual(clip["base_document_revision"], project["document_revision"])
        self.assertEqual(artifact["derivation"]["adoption_ids"], snapshot_a_adoptions)

    def test_repair_region_export_uses_one_snapshot_across_undo_redo_aba(self) -> None:
        store = _UndoRedoABAProjectStore(self.root)
        project, repair_id, _ = self._adopted_project(store)
        project_id = project["project_id"]
        span = SampleSpan(900, 1_600)
        snapshot_a_audio = store.composed_audio(project_id)
        base_audio = store.track_audio(project_id, "current_cover")
        expected_samples = snapshot_a_audio.samples[span.start_sample : span.end_sample]
        self.assertNotEqual(
            expected_samples,
            base_audio.samples[span.start_sample : span.end_sample],
        )

        store.inject_on_next_composition = True
        payload, returned_span = store.export_repair_region_wav(project_id, repair_id)

        self.assertEqual(store.injection_count, 0)
        self.assertEqual(returned_span, span)
        self.assertEqual(decode_pcm16_wav(payload).samples, expected_samples)

    def test_new_operation_after_undo_drops_redo_chain_but_keeps_blobs(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        before_blob_count = len(list((self.root / "projects" / project_id / "artifacts").rglob("*.wav")))
        self.store.undo(project_id)
        self.store.set_track(project_id, "reference_voice", wav_fixture(seconds=0.1), "reference.wav")
        with self.assertRaises(ConflictError):
            self.store.redo(project_id)
        after_blob_count = len(list((self.root / "projects" / project_id / "artifacts").rglob("*.wav")))
        self.assertGreaterEqual(after_blob_count, before_blob_count)

    def test_history_head_is_authoritative_when_manifest_cache_is_stale(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        project_directory = self.root / "projects" / project_id
        history = json.loads((project_directory / "history" / "index.json").read_text(encoding="utf-8"))
        initial_id = history["active_revision_ids"][0]
        initial = (project_directory / "history" / "snapshots" / f"{initial_id}.json").read_text(encoding="utf-8")
        (project_directory / "project.json").write_text(initial, encoding="utf-8")
        recovered = self.store.get_project(project_id)
        self.assertIsNotNone(recovered["tracks"]["current_cover"])
        repaired_cache = json.loads((project_directory / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(repaired_cache["document_revision"], recovered["document_revision"])

    def test_current_cover_replacement_invalidates_old_adoption(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        project = self.store.create_repair(
            project_id,
            {
                "spans": {
                    "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
                    "blend_span": {"start_sample": 900, "end_sample": 1_600},
                    "render_span": {"start_sample": 800, "end_sample": 1_800},
                }
            },
        )
        repair_id = project["repairs"][0]["repair_id"]
        project = self.store.import_candidate(
            project_id,
            repair_id,
            wav_fixture(sample_rate=48_000, seconds=1_000 / 48_000, frequency_hz=660),
            "candidate.wav",
        )
        candidate_id = project["candidates"][0]["candidate_id"]
        self.store.adopt_candidate(project_id, candidate_id)
        replaced = self.store.set_track(
            project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=880),
            "replacement.wav",
        )
        self.assertEqual(replaced["repairs"][0]["status"], "stale_base")
        self.assertEqual(replaced["adoptions"], [])
        with self.assertRaises(ConflictError):
            self.store.adopt_candidate(project_id, candidate_id)

    def test_reimporting_identical_current_cover_stales_artifact_id_bound_repair(self) -> None:
        project = self.store.create_project("same audio, new revision", 48_000)
        project_id = project["project_id"]
        payload = wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330)
        project = self.store.set_track(project_id, "current_cover", payload, "current.wav")
        project = self.store.create_repair(
            project_id,
            {
                "spans": {
                    "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
                    "blend_span": {"start_sample": 900, "end_sample": 1_600},
                    "render_span": {"start_sample": 800, "end_sample": 1_800},
                }
            },
        )
        old_base_id = project["repairs"][0]["base_current_cover_artifact_id"]

        replaced = self.store.set_track(project_id, "current_cover", payload, "current-again.wav")

        new_base_id = replaced["tracks"]["current_cover"]["canonical_artifact_id"]
        self.assertNotEqual(old_base_id, new_base_id)
        self.assertEqual(
            replaced["artifacts"][old_base_id]["blob_sha256"],
            replaced["artifacts"][new_base_id]["blob_sha256"],
        )
        self.assertEqual(replaced["repairs"][0]["status"], "stale_base")
        self.assertEqual(replaced["composite_repair_regions"], [])

    def test_repair_intent_revision_keeps_old_candidate_and_guide_as_stale_catalog_records(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        project = self.store.create_repair(
            project_id,
            {
                "target_text": "いーじー",
                "spans": {
                    "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
                    "blend_span": {"start_sample": 900, "end_sample": 1_600},
                    "render_span": {"start_sample": 800, "end_sample": 1_800},
                },
            },
        )
        repair_id = project["repairs"][0]["repair_id"]
        original_track = project["tracks"]["original_vocal"]
        guide_audio = project["artifacts"][original_track["canonical_artifact_id"]]
        guide_record_id = "guide_" + "b" * 32

        def select_guide_intent(value: dict) -> None:
            repair = value["repairs"][0]
            repair["guide_source"] = {
                "source_kind": "imported_guide",
                "track_role": None,
                "source_artifact_id": guide_audio["artifact_id"],
                "source_artifact_sha256": guide_audio["blob_sha256"],
                "source_time_map": {
                    "knots": [
                        {"project_sample": 800, "artifact_sample": 0},
                        {
                            "project_sample": 1_800,
                            "artifact_sample": guide_audio["audio"]["sample_count"],
                        },
                    ],
                    "interpolation": "linear_monotonic",
                    "extrapolation": "forbidden",
                },
                "expected_content": {"target_text": "いーじー"},
                "target_duration_samples": 1_000,
                "alignment_policy": "project_timeline_locked",
                "resolved_audio_artifact_id": None,
                "guide_artifact_id": None,
                "provider_id": "user_import",
                "confirmed": False,
            }

        project = self.store._mutate(
            project_id,
            "guide_intent_selected",
            select_guide_intent,
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )
        old_repair_revision = repair_revision_sha256(project["repairs"][0])

        def attach_guide(value: dict) -> None:
            repair = value["repairs"][0]
            repair["guide_source"]["resolved_audio_artifact_id"] = guide_audio["artifact_id"]
            repair["guide_source"]["guide_artifact_id"] = guide_record_id
            repair["guide_source"]["confirmed"] = True
            value["guide_artifacts"].append(
                {
                    "guide_artifact_id": guide_record_id,
                    "target_repair_id": repair_id,
                    "target_repair_revision_sha256": old_repair_revision,
                    "target_base_current_cover_artifact_id": repair[
                        "base_current_cover_artifact_id"
                    ],
                    "target_base_current_cover_sha256": repair["base_current_cover_sha256"],
                    "target_render_span": repair["spans"]["render_span"],
                    "audio_artifact_id": guide_audio["artifact_id"],
                    "audio_sha256": guide_audio["blob_sha256"],
                    "source_kind": "imported_guide",
                    "time_map": {
                        "knots": [
                            {"project_sample": 800, "artifact_sample": 0},
                            {
                                "project_sample": 1_800,
                                "artifact_sample": guide_audio["audio"]["sample_count"],
                            },
                        ],
                        "interpolation": "linear_monotonic",
                        "extrapolation": "forbidden",
                    },
                    "effective_content": {"lyrics": "いーじー", "phone_set": None},
                    "provenance": {"kind": "user_import", "engine": None},
                    "rights_status": "user_confirmed",
                    "user_confirmed": True,
                    "created_at": value["updated_at"],
                }
            )

        project = self.store._mutate(
            project_id,
            "guide_artifact_attached",
            attach_guide,
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )
        project = self.store.import_candidate(
            project_id,
            repair_id,
            wav_fixture(sample_rate=48_000, seconds=1_000 / 48_000, frequency_hz=660),
            "old-candidate.wav",
        )
        candidate_id = project["candidates"][0]["candidate_id"]
        catalog_before = deepcopy(project["artifacts"])
        candidates_before = deepcopy(project["candidates"])
        guides_before = deepcopy(project["guide_artifacts"])

        def revise_repair_intent(value: dict) -> None:
            repair = value["repairs"][0]
            repair["target_text"] = "いーいー"
            repair["guide_source"]["expected_content"] = {"target_text": "いーいー"}

        revised = self.store._mutate(
            project_id,
            "repair_intent_revised",
            revise_repair_intent,
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )

        self.assertNotEqual(repair_revision_sha256(revised["repairs"][0]), old_repair_revision)
        self.assertEqual(revised["artifacts"], catalog_before)
        self.assertEqual(revised["candidates"], candidates_before)
        self.assertEqual(revised["guide_artifacts"], guides_before)
        revised_guide_source = revised["repairs"][0]["guide_source"]
        self.assertIsNone(revised_guide_source["resolved_audio_artifact_id"])
        self.assertIsNone(revised_guide_source["guide_artifact_id"])
        self.assertFalse(revised_guide_source["confirmed"])
        validate_project_document(revised)

        stale_link_retained = deepcopy(revised)
        stale_link_source = stale_link_retained["repairs"][0]["guide_source"]
        stale_link_source["resolved_audio_artifact_id"] = guide_audio["artifact_id"]
        stale_link_source["guide_artifact_id"] = guide_record_id
        stale_link_source["confirmed"] = True
        with self.assertRaises(ValidationError):
            validate_project_document(stale_link_retained)

        stale_candidate_tampering: list[tuple[str, dict]] = []

        changed_revision = deepcopy(revised)
        changed_revision["candidates"][0]["repair_revision_sha256"] = repair_revision_sha256(
            changed_revision["repairs"][0]
        )
        stale_candidate_tampering.append(("repair revision", changed_revision))

        changed_base_identity = deepcopy(revised)
        changed_base_identity["candidates"][0]["base_current_cover_artifact_id"] = guide_audio[
            "artifact_id"
        ]
        changed_base_identity["candidates"][0]["base_current_cover_sha256"] = guide_audio[
            "blob_sha256"
        ]
        stale_candidate_tampering.append(("base artifact ID", changed_base_identity))

        changed_base_hash = deepcopy(revised)
        changed_base_hash["candidates"][0]["base_current_cover_sha256"] = "D" * 64
        stale_candidate_tampering.append(("base artifact hash", changed_base_hash))

        changed_render_span = deepcopy(revised)
        changed_render_span["candidates"][0]["render_span"] = {
            "start_sample": 850,
            "end_sample": 1_850,
        }
        changed_render_span["candidates"][0]["composition_time_map"] = {
            "knots": [
                {"project_sample": 850, "artifact_sample": 0},
                {"project_sample": 1_850, "artifact_sample": 1_000},
            ],
            "interpolation": "linear_monotonic",
            "extrapolation": "forbidden",
        }
        stale_candidate_tampering.append(("render span", changed_render_span))

        for field, tampered in stale_candidate_tampering:
            with self.subTest(stale_candidate_cross_binding=field):
                with self.assertRaises(ValidationError):
                    validate_project_document(tampered)

        with self.assertRaises(ConflictError):
            self.store.adopt_candidate(project_id, candidate_id)

        with self.assertRaises(ConflictError):
            self.store.import_candidate(
                project_id,
                repair_id,
                wav_fixture(sample_rate=48_000, seconds=1_000 / 48_000, frequency_hz=770),
                "candidate-from-stale-guide.wav",
            )

    def test_shorter_current_cover_keeps_out_of_bounds_repair_as_inactive_stale_history(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        project = self.store.create_repair(
            project_id,
            {
                "spans": {
                    "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
                    "blend_span": {"start_sample": 900, "end_sample": 1_600},
                    "render_span": {"start_sample": 800, "end_sample": 1_800},
                }
            },
        )
        repair_id = project["repairs"][0]["repair_id"]

        replaced = self.store.set_track(
            project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.02, frequency_hz=880),
            "shorter-replacement.wav",
        )

        self.assertEqual(replaced["timeline"]["end_sample"], 960)
        self.assertEqual(replaced["repairs"][0]["status"], "stale_base")
        self.assertFalse(
            any(repair_id in region["repair_ids"] for region in replaced["composite_repair_regions"])
        )

    def test_composite_region_blocks_ambiguous_second_adoption(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        spans = [
            {
                "semantic_span": {"start_sample": 1_000, "end_sample": 1_400},
                "blend_span": {"start_sample": 900, "end_sample": 1_600},
                "render_span": {"start_sample": 800, "end_sample": 1_800},
            },
            {
                "semantic_span": {"start_sample": 1_500, "end_sample": 1_900},
                "blend_span": {"start_sample": 1_400, "end_sample": 2_100},
                "render_span": {"start_sample": 1_300, "end_sample": 2_300},
            },
        ]
        for index, repair_spans in enumerate(spans):
            project = self.store.create_repair(project_id, {"label": f"overlap {index}", "spans": repair_spans})
        self.assertEqual(len(project["composite_repair_regions"]), 1)
        candidate_ids: list[str] = []
        for index, repair in enumerate(project["repairs"]):
            before = {item["candidate_id"] for item in project["candidates"]}
            project = self.store.import_candidate(
                project_id,
                repair["repair_id"],
                wav_fixture(sample_rate=48_000, seconds=1_000 / 48_000, frequency_hz=500 + index * 50),
                f"candidate-{index}.wav",
            )
            candidate_ids.append(next(item["candidate_id"] for item in project["candidates"] if item["candidate_id"] not in before))
        self.store.adopt_candidate(project_id, candidate_ids[0])
        with self.assertRaises(ConflictError):
            self.store.adopt_candidate(project_id, candidate_ids[1])

    def test_two_store_instances_cannot_silently_lose_an_update(self) -> None:
        project = self.store.create_project("shared", 48_000)
        project_id = project["project_id"]
        other = ProjectStore(self.root)
        barrier = threading.Barrier(2)
        outcomes: list[str] = []

        def update(store: ProjectStore, name: str) -> None:
            barrier.wait(timeout=2)
            try:
                store._mutate(
                    project_id,
                    f"rename:{name}",
                    lambda value: value.__setitem__("name", name),
                    expected_head_revision_id=project["history_state"]["head_revision_id"],
                    expected_document_revision=0,
                )
                outcomes.append("committed")
            except ConflictError:
                outcomes.append("conflict")

        threads = [
            threading.Thread(target=update, args=(self.store, "A")),
            threading.Thread(target=update, args=(other, "B")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=4)
        self.assertEqual(sorted(outcomes), ["committed", "conflict"])
        recovered = self.store.get_project(project_id)
        self.assertEqual(recovered["document_revision"], 1)
        self.assertEqual(recovered["history_state"]["length"], 2)

    def test_history_head_token_prevents_undo_branch_aba(self) -> None:
        project = self.store.create_project("aba", 48_000)
        project_id = project["project_id"]
        branch_a = self.store._mutate(
            project_id,
            "branch_a",
            lambda value: value.__setitem__("name", "branch A"),
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=0,
        )
        stale_head = branch_a["history_state"]["head_revision_id"]
        root = self.store.undo(project_id)
        branch_b = self.store._mutate(
            project_id,
            "branch_b",
            lambda value: value.__setitem__("name", "branch B"),
            expected_head_revision_id=root["history_state"]["head_revision_id"],
            expected_document_revision=0,
        )
        self.assertEqual(branch_b["document_revision"], branch_a["document_revision"])
        with self.assertRaises(ConflictError):
            self.store._mutate(
                project_id,
                "stale_branch_a",
                lambda value: value.__setitem__("name", "wrong branch"),
                expected_head_revision_id=stale_head,
                expected_document_revision=branch_a["document_revision"],
            )

    def test_future_guide_artifact_record_round_trips_without_an_engine(self) -> None:
        project = self._loaded_project()
        project_id = project["project_id"]
        project = self.store.create_repair(
            project_id,
            {
                "spans": {
                    "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
                    "blend_span": {"start_sample": 900, "end_sample": 1_600},
                    "render_span": {"start_sample": 800, "end_sample": 1_800},
                }
            },
        )
        original_track = project["tracks"]["original_vocal"]
        audio_artifact = project["artifacts"][original_track["canonical_artifact_id"]]
        guide_record_id = "guide_" + "a" * 32

        def select_guide_intent(value: dict) -> None:
            value["repairs"][0]["guide_source"] = {
                "source_kind": "imported_guide",
                "track_role": None,
                "source_artifact_id": audio_artifact["artifact_id"],
                "source_artifact_sha256": audio_artifact["blob_sha256"],
                "source_time_map": {
                    "knots": [
                        {"project_sample": 800, "artifact_sample": 0},
                        {
                            "project_sample": 1_800,
                            "artifact_sample": audio_artifact["audio"]["sample_count"],
                        },
                    ],
                    "interpolation": "linear_monotonic",
                    "extrapolation": "forbidden",
                },
                "expected_content": {"target_text": ""},
                "target_duration_samples": 1_000,
                "alignment_policy": "project_timeline_locked",
                "resolved_audio_artifact_id": None,
                "guide_artifact_id": None,
                "provider_id": "user_import",
                "confirmed": False,
            }

        project = self.store._mutate(
            project_id,
            "guide_intent_selected",
            select_guide_intent,
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )
        request_repair_revision = repair_revision_sha256(project["repairs"][0])

        def attach_guide(value: dict) -> None:
            repair = value["repairs"][0]
            repair["guide_source"]["resolved_audio_artifact_id"] = audio_artifact["artifact_id"]
            repair["guide_source"]["guide_artifact_id"] = guide_record_id
            repair["guide_source"]["confirmed"] = True
            self.assertEqual(repair_revision_sha256(repair), request_repair_revision)
            value["guide_artifacts"].append(
                {
                    "guide_artifact_id": guide_record_id,
                    "target_repair_id": repair["repair_id"],
                    "target_repair_revision_sha256": request_repair_revision,
                    "target_base_current_cover_artifact_id": repair[
                        "base_current_cover_artifact_id"
                    ],
                    "target_base_current_cover_sha256": repair["base_current_cover_sha256"],
                    "target_render_span": repair["spans"]["render_span"],
                    "audio_artifact_id": audio_artifact["artifact_id"],
                    "audio_sha256": audio_artifact["blob_sha256"],
                    "source_kind": "imported_guide",
                    "time_map": {
                        "knots": [
                            {
                                "project_sample": repair["spans"]["render_span"]["start_sample"],
                                "artifact_sample": 0,
                            },
                            {
                                "project_sample": repair["spans"]["render_span"]["end_sample"],
                                "artifact_sample": audio_artifact["audio"]["sample_count"],
                            },
                        ],
                        "interpolation": "linear_monotonic",
                        "extrapolation": "forbidden",
                    },
                    "effective_content": {"lyrics": "いーいー", "phone_set": None},
                    "provenance": {"kind": "user_import", "engine": None},
                    "rights_status": "user_confirmed",
                    "user_confirmed": True,
                    "created_at": value["updated_at"],
                }
            )

        updated = self.store._mutate(
            project_id,
            "guide_artifact_attached",
            attach_guide,
            expected_head_revision_id=project["history_state"]["head_revision_id"],
            expected_document_revision=project["document_revision"],
        )
        self.assertEqual(updated["guide_artifacts"][0]["guide_artifact_id"], guide_record_id)
        self.assertEqual(updated["repairs"][0]["guide_source"]["source_kind"], "imported_guide")

        changed_guide = deepcopy(updated["repairs"][0])
        current_track = updated["tracks"]["current_cover"]
        other_artifact = updated["artifacts"][current_track["canonical_artifact_id"]]
        changed_guide["guide_source"]["source_artifact_id"] = other_artifact["artifact_id"]
        changed_guide["guide_source"]["source_artifact_sha256"] = other_artifact["blob_sha256"]
        self.assertNotEqual(
            repair_revision_sha256(changed_guide),
            request_repair_revision,
        )

        changed_region = deepcopy(updated["repairs"][0])
        changed_region["guide_source"]["source_time_map"]["knots"][0]["artifact_sample"] = 1
        self.assertNotEqual(repair_revision_sha256(changed_region), request_repair_revision)

        stale = deepcopy(updated)
        stale["repairs"][0]["target_text"] = "変更後"
        stale["repairs"][0]["spans"] = {
            "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
            "blend_span": {"start_sample": 900, "end_sample": 1_600},
            "render_span": {"start_sample": 850, "end_sample": 1_750},
        }
        stale["repairs"][0]["guide_source"]["target_duration_samples"] = 900
        stale["repairs"][0]["guide_source"]["resolved_audio_artifact_id"] = None
        stale["repairs"][0]["guide_source"]["guide_artifact_id"] = None
        stale["repairs"][0]["guide_source"]["confirmed"] = False
        stale["composite_repair_regions"] = build_composite_regions(stale["repairs"])
        self.assertNotEqual(
            stale["guide_artifacts"][0]["target_repair_revision_sha256"],
            repair_revision_sha256(stale["repairs"][0]),
        )
        validate_project_document(stale)

        out_of_bounds = deepcopy(updated)
        out_of_bounds["guide_artifacts"][0]["time_map"]["knots"][-1]["artifact_sample"] += 1
        with self.assertRaises(ValidationError):
            validate_project_document(out_of_bounds)

        wrong_coverage = deepcopy(updated)
        wrong_coverage["guide_artifacts"][0]["time_map"]["knots"][0]["project_sample"] += 1
        with self.assertRaises(ValidationError):
            validate_project_document(wrong_coverage)


if __name__ == "__main__":
    unittest.main()
