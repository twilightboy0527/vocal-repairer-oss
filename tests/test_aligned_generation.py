"""ALIGN-2 Local Vevo2 integration with sentinel PCM and a fake worker only."""
from __future__ import annotations

from array import array
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vocal_repairer.adapters.vevo2_fm import _ASSETS
from vocal_repairer.audio import decode_pcm16_wav, encode_pcm16_wav, slice_audio
from vocal_repairer.domain import SampleSpan, validate_project_document
from vocal_repairer.errors import AdapterUnavailableError, ConflictError, ValidationError
from vocal_repairer.generation.process_control import ProcessResult
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService
from vocal_repairer.server import create_server
from tests.helpers import constant_audio


RENDER = SampleSpan(2000, 5840)


class AlignedLocalGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.enterContext(patch.dict("os.environ", LOCALAPPDATA=str(self.root / "local-app-data")))
        self.runtime = self.root / "isolated-vevo2"
        for name in _ASSETS:
            path = self.runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"test-only asset: {name}".encode())
        self.store = ProjectStore(self.root / "projects")
        self.server = create_server(self.store, port=0, vevo2_runtime_root=self.runtime)
        self.addCleanup(self.server.server_close)
        self.guide = constant_audio(48_000, 8_000, 0)
        self.guide.samples = array("h", (index - 4000 for index in range(8_000)))
        self.cover = constant_audio(48_000, 8_000, 0)
        self.cover.samples = array("h", ((index % 701) - 350 for index in range(8_000)))
        self.output = encode_pcm16_wav(constant_audio(48_000, RENDER.length, 1250))

    def make_repair(self, offset: int) -> tuple[str, str]:
        project = self.store.create_project(f"aligned {offset}", 48_000)
        project_id = project["project_id"]
        project = self.store.set_track(project_id, "original_vocal", encode_pcm16_wav(self.guide), "guide.wav")
        project = self.store.set_track(project_id, "current_cover", encode_pcm16_wav(self.cover), "cover.wav")
        if offset:
            request = {"expected_document_revision": project["document_revision"],
                       "expected_head_revision_id": project["history_state"]["head_revision_id"],
                       "guide_alignment_offset_samples": offset}
            for role in ("original_vocal", "current_cover"):
                artifact_id = project["tracks"][role]["canonical_artifact_id"]
                request[f"expected_{role}_artifact_id"] = artifact_id
                request[f"expected_{role}_blob_sha256"] = project["artifacts"][artifact_id]["blob_sha256"]
            project = self.store.set_guide_alignment(project_id, request)
        cover_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
        project = self.store.create_repair(project_id, {
            "spans": {"semantic_span": {"start_sample": 2800, "end_sample": 3000},
                      "blend_span": {"start_sample": 2600, "end_sample": 3200},
                      "render_span": RENDER.to_dict()},
            "require_timebase_compatible": True,
            "expected_document_revision": project["document_revision"],
            "expected_head_revision_id": project["history_state"]["head_revision_id"],
            "expected_current_cover_artifact_id": cover_id,
            "expected_current_cover_blob_sha256": project["artifacts"][cover_id]["blob_sha256"],
        })
        return project_id, project["repairs"][-1]["repair_id"]

    def body(self, project_id: str) -> dict:
        project = self.store.get_project(project_id)
        return {"document_revision": project["document_revision"],
                "head_revision_id": project["history_state"]["head_revision_id"],
                "experimental_authorized": True, "guide_alignment_confirmed": True,
                "shifted_src": False}

    def generate(self, project_id: str, repair_id: str, offset: int, *, during=None,
                 output: bytes | None = None) -> tuple[str, list[tuple[bytes, bytes, int]]]:
        inputs: list[tuple[bytes, bytes, int]] = []

        def worker(command, **kwargs):
            guide_wav = Path(command[command.index("--guide") + 1]).read_bytes()
            cover_wav = Path(command[command.index("--target") + 1]).read_bytes()
            guide_local = decode_pcm16_wav(guide_wav)
            cover_local = decode_pcm16_wav(cover_wav)
            self.assertEqual(guide_local.samples,
                             self.guide.samples[RENDER.start_sample + offset:RENDER.end_sample + offset])
            self.assertEqual(cover_local.samples, self.cover.samples[RENDER.start_sample:RENDER.end_sample])
            self.assertEqual(guide_local.frame_count, RENDER.length)
            self.assertEqual(cover_local.frame_count, RENDER.length)
            inputs.append((guide_wav, cover_wav, int(command[command.index("--seed") + 1])))
            Path(command[command.index("--output") + 1]).write_bytes(output or self.output)
            if during is not None:
                during()
            return ProcessResult(0, "start", "end", 10, "", "", None, False)

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=worker):
            candidate_id = self.server.generate_vevo2_local_candidate(project_id, repair_id,
                                                                       self.body(project_id))
        return candidate_id, inputs

    def test_identity_positive_and_negative_frozen_slices_publish_once_at_project_render(self) -> None:
        for offset in (0, 1000, -1000):
            with self.subTest(offset=offset):
                project_id, repair_id = self.make_repair(offset)
                before_export = self.store.export_full_wav(project_id)
                candidate_id, inputs = self.generate(project_id, repair_id, offset)
                self.assertEqual(len(inputs), 1)
                self.assertEqual(inputs[0][0], encode_pcm16_wav(slice_audio(
                    self.guide, SampleSpan(2000 + offset, 5840 + offset))))
                self.assertEqual(inputs[0][1], encode_pcm16_wav(slice_audio(self.cover, RENDER)))
                project = self.store.get_project(project_id)
                candidate = project["candidates"][0]
                self.assertEqual(candidate["candidate_id"], candidate_id)
                self.assertEqual(candidate["composition_time_map"]["knots"][0],
                                 {"project_sample": 2000, "artifact_sample": 0})
                self.assertEqual(candidate["render_span"], RENDER.to_dict())
                self.assertEqual(candidate["producer"]["input_bindings"]["local_wav_sha256"]["guide"],
                                 sha256(inputs[0][0]).hexdigest().upper())
                self.assertEqual(self.store.candidate_audio(project_id, candidate_id).samples,
                                 decode_pcm16_wav(self.output).samples)
                self.assertEqual(project["adoptions"], [])
                self.assertEqual(self.store.export_full_wav(project_id), before_export)
                validate_project_document(project)

                revision = project["document_revision"]
                head = project["history_state"]["head_revision_id"]
                a_wav, a_window = self.store.contextual_candidate_wav(
                    project_id, candidate_id, "a", expected_document_revision=revision,
                    expected_head_revision_id=head)
                b_wav, b_window = self.store.contextual_candidate_wav(
                    project_id, candidate_id, "b", expected_document_revision=revision,
                    expected_head_revision_id=head)
                self.assertEqual(a_window, RENDER)
                self.assertEqual(b_window, RENDER)
                self.assertEqual(decode_pcm16_wav(a_wav).frame_count, 8_000)
                self.assertEqual(decode_pcm16_wav(b_wav).frame_count, 8_000)
                self.store.adopt_candidate(project_id, candidate_id)
                export = decode_pcm16_wav(self.store.export_full_wav(project_id))
                self.assertEqual(export.samples[:2600], self.cover.samples[:2600])
                self.assertEqual(export.samples[3200:], self.cover.samples[3200:])

    def test_retry_uses_same_frozen_guide_span_with_distinct_seed(self) -> None:
        project_id, repair_id = self.make_repair(1000)
        first_id, first = self.generate(project_id, repair_id, 1000)
        second_id, second = self.generate(project_id, repair_id, 1000)
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(first[0][0], second[0][0])
        self.assertNotEqual(first[0][2], second[0][2])
        project = self.store.get_project(project_id)
        self.assertEqual(len(project["candidates"]), 2)
        self.assertEqual(project["adoptions"], [])

    def test_44100_translation_uses_integer_samples_without_resampling(self) -> None:
        rate = 44_100
        guide = constant_audio(rate, 12_000, 0)
        guide.samples = array("h", (index - 6000 for index in range(12_000)))
        cover = constant_audio(rate, 12_000, 300)
        project = self.store.create_project("aligned 44.1k", rate)
        project_id = project["project_id"]
        project = self.store.set_track(project_id, "original_vocal", encode_pcm16_wav(guide), "guide.wav")
        project = self.store.set_track(project_id, "current_cover", encode_pcm16_wav(cover), "cover.wav")
        request = {"expected_document_revision": project["document_revision"],
                   "expected_head_revision_id": project["history_state"]["head_revision_id"],
                   "guide_alignment_offset_samples": 3528}
        for role in ("original_vocal", "current_cover"):
            artifact_id = project["tracks"][role]["canonical_artifact_id"]
            request[f"expected_{role}_artifact_id"] = artifact_id
            request[f"expected_{role}_blob_sha256"] = project["artifacts"][artifact_id]["blob_sha256"]
        project = self.store.set_guide_alignment(project_id, request)
        cover_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
        render = SampleSpan(4000, 7528)
        project = self.store.create_repair(project_id, {
            "spans": {"semantic_span": SampleSpan(5000, 5200).to_dict(),
                      "blend_span": SampleSpan(4800, 5400).to_dict(),
                      "render_span": render.to_dict()},
            "require_timebase_compatible": True,
            "expected_document_revision": project["document_revision"],
            "expected_head_revision_id": project["history_state"]["head_revision_id"],
            "expected_current_cover_artifact_id": cover_id,
            "expected_current_cover_blob_sha256": project["artifacts"][cover_id]["blob_sha256"],
        })
        repair_id = project["repairs"][-1]["repair_id"]
        calls = []

        def worker(command, **kwargs):
            guide_local = decode_pcm16_wav(Path(command[command.index("--guide") + 1]).read_bytes())
            cover_local = decode_pcm16_wav(Path(command[command.index("--target") + 1]).read_bytes())
            self.assertEqual((guide_local.sample_rate, guide_local.frame_count), (rate, 3528))
            self.assertEqual(guide_local.samples, guide.samples[7528:11056])
            self.assertEqual(cover_local.samples, cover.samples[4000:7528])
            calls.append(command)
            Path(command[command.index("--output") + 1]).write_bytes(
                encode_pcm16_wav(constant_audio(rate, 3528, 700)))
            return ProcessResult(0, "start", "end", 10, "", "", None, False)

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=worker):
            candidate_id = self.server.generate_vevo2_local_candidate(project_id, repair_id,
                                                                       self.body(project_id))
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.candidate_audio(project_id, candidate_id).frame_count, 3528)
        self.assertEqual(self.store.get_project(project_id)["adoptions"], [])

    def test_original_replacement_keeps_frozen_guide_artifact(self) -> None:
        project_id, repair_id = self.make_repair(1000)
        before = self.store.get_project(project_id)
        frozen_id = before["repairs"][0]["guide_source"]["resolved_audio_artifact_id"]
        self.store.set_track(project_id, "original_vocal",
                             encode_pcm16_wav(constant_audio(48_000, 8_000, 999)), "new-guide.wav")
        candidate_id, inputs = self.generate(project_id, repair_id, 1000)
        project = self.store.get_project(project_id)
        self.assertEqual(project["guide_alignment_offset_samples"], 0)
        self.assertNotEqual(project["tracks"]["original_vocal"]["canonical_artifact_id"], frozen_id)
        self.assertEqual(project["candidates"][0]["guide_source_artifact_id"], frozen_id)
        self.assertEqual(inputs[0][0], encode_pcm16_wav(slice_audio(self.guide, SampleSpan(3000, 6840))))
        self.assertEqual(project["candidates"][0]["candidate_id"], candidate_id)

    def test_worker_time_repair_change_rejects_publication(self) -> None:
        project_id, repair_id = self.make_repair(1000)
        # Use another valid pure translation, so the revision binding (not malformed data) rejects.
        def change_validly():
            current = self.store.get_project(project_id)
            def transform(project):
                for knot in project["repairs"][0]["guide_source"]["source_time_map"]["knots"]:
                    knot["artifact_sample"] += 1
            self.store._mutate(project_id, "test_changed_map", transform,
                               expected_document_revision=current["document_revision"],
                               expected_head_revision_id=current["history_state"]["head_revision_id"])
        with self.assertRaises(ConflictError):
            self.generate(project_id, repair_id, 1000, during=change_validly)
        self.assertFalse(self.store.get_project(project_id)["candidates"])

    def test_cover_replacement_and_wrong_output_length_fail_closed(self) -> None:
        project_id, repair_id = self.make_repair(-1000)
        with self.assertRaises(ValidationError):
            self.generate(project_id, repair_id, -1000,
                          output=encode_pcm16_wav(constant_audio(48_000, RENDER.length - 1, 1250)))
        self.assertFalse(self.store.get_project(project_id)["candidates"])
        def replace_cover():
            self.store.set_track(project_id, "current_cover",
                                 encode_pcm16_wav(constant_audio(48_000, 8_000, 777)), "new-cover.wav")
        with self.assertRaises(ConflictError):
            self.generate(project_id, repair_id, -1000, during=replace_cover)
        project = self.store.get_project(project_id)
        self.assertFalse(project["candidates"])
        self.assertEqual(project["repairs"][0]["status"], "stale_base")

    def test_worker_failure_is_one_attempt_and_explicit_retry_can_recover(self) -> None:
        project_id, repair_id = self.make_repair(1000)
        before = self.store.get_project(project_id)
        failure = ProcessResult(1, "start", "end", 10, "", "test failure", None, False)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run",
                   return_value=failure) as worker:
            with self.assertRaises(AdapterUnavailableError):
                self.server.generate_vevo2_local_candidate(project_id, repair_id,
                                                            self.body(project_id))
            worker.assert_called_once()
        self.assertEqual(self.store.get_project(project_id), before)
        candidate_id, inputs = self.generate(project_id, repair_id, 1000)
        self.assertEqual(len(inputs), 1)
        self.assertEqual(self.store.get_project(project_id)["candidates"][0]["candidate_id"], candidate_id)

    def test_quality_uses_frozen_mapped_guide_for_both_signs(self) -> None:
        for offset in (1000, -1000):
            with self.subTest(offset=offset):
                project_id, repair_id = self.make_repair(offset)
                candidate_id, _ = self.generate(project_id, repair_id, offset)
                service = CandidateEvaluationWorkflowService(self.store)
                with patch("vocal_repairer.evaluators.slice_audio", wraps=slice_audio) as slicer:
                    service.evaluate_repair(project_id, repair_id)
                target_reads = [call.args[1] for call in slicer.call_args_list
                                if call.args[0].samples == self.guide.samples]
                self.assertIn(SampleSpan(2000 + offset, 5840 + offset), target_reads)
                project = self.store.get_project(project_id)
                evaluation = next(record for record in project["quality"]["evaluations"]
                                  if record["payload"]["candidate_id"] == candidate_id)
                frozen_id = project["repairs"][0]["guide_source"]["resolved_audio_artifact_id"]
                self.assertEqual(evaluation["payload"]["evaluator_input_bindings"]["target_artifact_id"],
                                 frozen_id)
                service._assert_evaluations_current(project_id, project,
                                                    project["quality"]["evaluations"])

    def test_quality_uses_frozen_guide_after_original_replacement(self) -> None:
        project_id, repair_id = self.make_repair(1000)
        candidate_id, _ = self.generate(project_id, repair_id, 1000)
        frozen_id = self.store.get_project(project_id)["repairs"][0]["guide_source"]["resolved_audio_artifact_id"]
        self.store.set_track(project_id, "original_vocal",
                             encode_pcm16_wav(constant_audio(48_000, 8_000, 999)), "new-guide.wav")
        service = CandidateEvaluationWorkflowService(self.store)
        with patch("vocal_repairer.evaluators.slice_audio", wraps=slice_audio) as slicer:
            service.evaluate_repair(project_id, repair_id)
        target_reads = [call.args[1] for call in slicer.call_args_list
                        if call.args[0].samples == self.guide.samples]
        self.assertIn(SampleSpan(3000, 6840), target_reads)
        project = self.store.get_project(project_id)
        evidence = next(record for record in project["quality"]["evaluations"]
                        if record["payload"]["candidate_id"] == candidate_id)
        self.assertEqual(evidence["payload"]["evaluator_input_bindings"]["target_artifact_id"], frozen_id)
        service._assert_evaluations_current(project_id, project, project["quality"]["evaluations"])


if __name__ == "__main__":
    unittest.main()
