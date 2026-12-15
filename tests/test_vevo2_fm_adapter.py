from __future__ import annotations

from array import array
from copy import deepcopy
from dataclasses import replace
import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from vocal_repairer.adapters import (
    AdapterRegistry, TimeMap, TimeMapKnot, VoiceConversionRequest,
    adapter_descriptor_sha256,
)
from vocal_repairer.adapters.vevo2_fm import (
    Vevo2FMOnlyAdapter, _ASSETS, _hash_bytes, _validate_local_frame_compatibility,
    _vevo2_environment, generate_vevo2_fm_candidate,
)
from vocal_repairer.adapters.vevo2_fm_worker import call_fm
from vocal_repairer.artifacts import ArtifactStore
from vocal_repairer.domain import RepairSpans, SampleSpan, repair_revision_sha256, validate_project_document, utc_now
from vocal_repairer.audio import AdoptedCandidate, compose_candidates, decode_pcm16_wav, encode_pcm16_wav, slice_audio
from vocal_repairer.errors import AdapterUnavailableError, ConflictError, NotFoundError, ValidationError, UnsupportedAudioError
from vocal_repairer.generation.process_control import ProcessResult, _sanitized_environment
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.server import create_server
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService
from vocal_repairer.quality import PcmComparisonContract, validate_outside_blend
from tests.helpers import constant_audio, wav_fixture


class Vevo2FMOnlyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        # Match the adapter’s canonical path even when Windows TEMP uses an 8.3 alias.
        self.root = Path(self.temporary.name).resolve(strict=True)
        self.enterContext(patch.dict("os.environ", LOCALAPPDATA=str(self.root / "local-app-data")))
        self.runtime = self.root / "isolated-vevo2"
        for name in _ASSETS:
            path = self.runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"test-only asset: {name}".encode())
        self.store = ProjectStore(self.root / "projects")
        project = self.store.create_project("FM-only focused fixture", 48000)
        self.project_id = project["project_id"]
        self.store.set_track(self.project_id, "original_vocal", wav_fixture(seconds=.08), "guide.wav")
        self.store.set_track(
            self.project_id, "current_cover", wav_fixture(seconds=.08, frequency_hz=330), "target.wav",
        )
        span = {"start_sample": 0, "end_sample": 3840}
        project = self.store.create_repair(self.project_id, {
            "spans": {name: span for name in ("semantic_span", "render_span", "blend_span")},
        })
        self.repair = project["repairs"][0]
        self.repair_id = self.repair["repair_id"]
        self.guide = self.store.track_wav_bytes(self.project_id, "original_vocal")
        self.target = self.store.track_wav_bytes(self.project_id, "current_cover")
        self.generated = wav_fixture(seconds=.08, frequency_hz=660)
        self.calls = []

    def adapter(self, authorized=True):
        return Vevo2FMOnlyAdapter(
            self.runtime, self.root / "jobs", guide_audio=self.guide, target_audio=self.target,
            experimental_authorized=authorized,
        )

    def request(self, adapter):
        return VoiceConversionRequest(
            request_id="one_fm_attempt", project_id=self.project_id,
            repair_revision_id=repair_revision_sha256(self.repair),
            canonical_sample_rate=48000, project_sample_count=3840,
            spans=RepairSpans.from_dict(self.repair["spans"]),
            input_artifact_hashes=(("guide", _hash_bytes(self.guide)), ("target", _hash_bytes(self.target))),
            input_artifact_sample_counts=(("guide", 3840), ("target", 3840)),
            model_bundle_hashes=tuple(adapter.asset_hashes.items()),
            runtime_manifest_sha256=adapter.runtime_hash, adapter_id=adapter.describe().adapter_id,
            adapter_descriptor_sha256=adapter_descriptor_sha256(adapter.describe()),
            parameters_json='{"shifted_src": false}', seed=20260905,
            content_source_artifact_hash=_hash_bytes(self.guide),
            reference_voice_artifact_hash=_hash_bytes(self.target),
            content_time_map=TimeMap((TimeMapKnot(0, 0), TimeMapKnot(3840, 3840))),
        )

    def fake_process(self, command, **kwargs):
        self.calls.append((command, kwargs))
        self.assertEqual(Path(command[0]), self.runtime / ".venv/Scripts/python.exe")
        self.assertEqual(command[1:3], ("-I", "-B"))
        self.assertEqual(Path(command[command.index("--runtime-root") + 1]), self.runtime)
        self.assertEqual(Path(command[command.index("--guide") + 1]).read_bytes(), self.guide)
        self.assertEqual(Path(command[command.index("--target") + 1]).read_bytes(), self.target)
        self.assertEqual(kwargs["environment"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(kwargs["environment"]["LOCALAPPDATA"], os.environ["LOCALAPPDATA"])
        self.assertFalse(kwargs["work_directory"].is_relative_to(self.runtime))
        Path(command[command.index("--output") + 1]).write_bytes(self.generated)
        return ProcessResult(0, "2026-09-07T00:00:00Z", "2026-09-07T00:00:01Z", 1000, "", "", None, False)

    def generate(self, **overrides):
        options = dict(
            runtime_root=self.runtime, jobs_root=self.root / "jobs", guide_audio=self.guide,
            target_audio=self.target, experimental_authorized=True, guide_alignment_confirmed=True,
        )
        options.update(overrides)
        return generate_vevo2_fm_candidate(self.store, self.project_id, self.repair_id, **options)

    def test_full_project_non_grid_length_does_not_inherit_local_preflight(self):
        self.guide = encode_pcm16_wav(constant_audio(48_000, 3_000, 123))
        self.target = encode_pcm16_wav(constant_audio(48_000, 3_000, 456))
        self.generated = encode_pcm16_wav(constant_audio(48_000, 3_000, 789))
        adapter = self.adapter()
        full = SampleSpan(0, 3_000)
        request = replace(self.request(adapter), project_sample_count=3_000,
                          spans=RepairSpans(full, full, full),
                          input_artifact_sample_counts=(("guide", 3_000), ("target", 3_000)),
                          content_time_map=TimeMap((TimeMapKnot(0, 0), TimeMapKnot(3_000, 3_000))))
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run",
                   side_effect=self.fake_process):
            result = adapter.execute(request)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result.output_artifact_hash, _hash_bytes(self.generated))


    def test_worker_environment_adds_only_localappdata(self):
        selected = str(self.root / "local-app-data")
        parent = {
            "LOCALAPPDATA": selected, "HOME": "unrelated-home",
            "USERPROFILE": "unrelated-profile", "APPDATA": "unrelated-appdata",
            "HOMEDRIVE": "unrelated-drive", "HOMEPATH": "unrelated-path",
            "PATH": "existing-allowlisted-path", "TEMP": str(self.root), "TMP": str(self.root),
            "HF_TOKEN": "not-forwarded", "AWS_SECRET_ACCESS_KEY": "not-forwarded",
            "PYTHONPATH": "not-forwarded", "HTTPS_PROXY": "not-forwarded",
            "HF_HUB_OFFLINE": "0",
        }
        with patch.dict(os.environ, parent, clear=True):
            baseline = _sanitized_environment()
            actual = _vevo2_environment()
            self.assertEqual(actual, {**baseline, "LOCALAPPDATA": selected})
            self.assertEqual(_sanitized_environment(), baseline)
            self.assertNotIn("LOCALAPPDATA", baseline)
            self.assertEqual(actual["HF_HUB_OFFLINE"], "1")
            self.assertEqual(actual["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(actual["PIP_NO_INDEX"], "1")
            self.assertEqual(actual["PYTHONNOUSERSITE"], "1")

    def test_missing_or_relative_localappdata_fails_closed(self):
        for value in (None, "", "relative-cache"):
            with self.subTest(value=value), patch.dict(os.environ, {}, clear=True):
                if value is not None:
                    os.environ["LOCALAPPDATA"] = value
                with self.assertRaisesRegex(AdapterUnavailableError, "LOCALAPPDATA"):
                    _vevo2_environment()

    def test_one_candidate_uses_existing_store_audition_evaluation_and_preserves_no_op(self):
        no_op = self.store.publish_no_op_candidate(self.project_id, self.repair_id)
        no_op_bytes = self.store.candidate_wav_bytes(self.project_id, no_op)
        before = deepcopy(self.store.get_project(self.project_id))
        before_runtime = {name: (self.runtime / name).read_bytes() for name in _ASSETS}
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            candidate_id = self.generate()
        after = self.store.get_project(self.project_id)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(after["candidates"]), len(before["candidates"]) + 1)
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, candidate_id), self.generated)
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, no_op), no_op_bytes)
        self.assertEqual(next(c for c in after["candidates"] if c["candidate_id"] == no_op), before["candidates"][0])
        self.assertEqual(after["tracks"], before["tracks"])
        self.assertEqual(after["adoptions"], before["adoptions"])
        self.assertEqual(after["model_registry"], before["model_registry"])
        self.assertEqual(after["adapter_contract"], before["adapter_contract"])
        producer = next(c for c in after["candidates"] if c["candidate_id"] == candidate_id)["producer"]
        self.assertIs(producer["parameters"]["shifted_src"], False)
        self.assertIs(producer["production_approved"], False)
        self.assertIs(producer["checkpoint_loading_permitted"], True)
        self.assertIs(producer["ar_loaded"], False)
        self.assertEqual({name: (self.runtime / name).read_bytes() for name in _ASSETS}, before_runtime)
        self.assertEqual(AdapterRegistry().list_descriptors(), ())
        validate_project_document(after)
        # Reuse only the read-only evaluation builder here: evaluate_repair also
        # performs the existing NO_OP fallback, which this generation entry must
        # never trigger automatically.
        candidate = next(c for c in after["candidates"] if c["candidate_id"] == candidate_id)
        record, report = CandidateEvaluationWorkflowService(self.store)._evaluate_candidate(
            self.project_id, after, self.repair, candidate, created_at=utc_now(),
        )
        self.assertEqual(record["payload"]["candidate_id"], candidate_id)
        self.assertIsNotNone(report)
        self.assertEqual(self.store.get_project(self.project_id), after)

    def test_official_entry_receives_guide_target_and_literal_false_once(self):
        official = SimpleNamespace(vevo2_fm=Mock())
        pipeline = SimpleNamespace(ar_model=None)
        output = self.root / "raw.wav"
        call_fm(official, pipeline, Path("guide.wav"), Path("target.wav"), output)
        self.assertIs(official.inference_pipeline, pipeline)
        official.vevo2_fm.assert_called_once_with(
            content_wav_path="guide.wav", reference_wav_path="target.wav",
            output_path=str(output), shifted_src=False,
        )
        with self.assertRaises(RuntimeError):
            call_fm(official, SimpleNamespace(ar_model=object()), Path("g"), Path("t"), output)
        with self.assertRaises(RuntimeError):
            call_fm(official, SimpleNamespace(ar_model=None, style_tokenizer=object()), Path("g"), Path("t"), output)
        self.assertEqual(official.vevo2_fm.call_count, 1)

    def test_unapproved_wrong_input_and_parameter_changes_fail_before_launch(self):
        adapter = self.adapter()
        request = self.request(adapter)
        for parameters in ('{}', '{"shifted_src": true}', '{"shifted_src": 0}',
                           '{"shifted_src": false, "ar": true}'):
            with self.subTest(parameters=parameters), self.assertRaises(ValidationError):
                adapter.validate(replace(request, parameters_json=parameters))
        with self.assertRaises(AdapterUnavailableError):
            self.adapter(authorized=False).execute(request)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as launch:
            for options in ({"guide_audio": self.target}, {"target_audio": self.guide},
                            {"experimental_authorized": False}, {"guide_alignment_confirmed": False}):
                with self.subTest(options=options.keys()), self.assertRaises(ValidationError):
                    self.generate(**options)
            launch.assert_not_called()

    def test_duration_mismatch_retains_wav_without_publishing_or_retry(self):
        self.generated = wav_fixture(seconds=.06)
        before = deepcopy(self.store.get_project(self.project_id))
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            with self.assertRaisesRegex(ValidationError, "no trimming, padding, stretching"):
                self.generate()
        self.assertEqual(self.store.get_project(self.project_id), before)
        self.assertEqual(len(self.calls), 1)
        outputs = list((self.root / "jobs").glob("*/candidate.wav"))
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].read_bytes(), self.generated)

    def test_explicit_alignment_publishes_fixed_length_and_retains_natural_and_no_op(self):
        self.generated = wav_fixture(seconds=.09, frequency_hz=660)
        no_op = self.store.publish_no_op_candidate(self.project_id, self.repair_id)
        before = deepcopy(self.store.get_project(self.project_id))
        no_op_bytes = self.store.candidate_wav_bytes(self.project_id, no_op)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            candidate_id = self.generate(alignment_offset_samples=480, target_preservation_confirmed=True)
        after = self.store.get_project(self.project_id)
        candidate = next(c for c in after["candidates"] if c["candidate_id"] == candidate_id)
        audio = decode_pcm16_wav(self.store.candidate_wav_bytes(self.project_id, candidate_id))
        self.assertEqual(audio.frame_count, 3840)
        self.assertEqual(audio.samples[:480], decode_pcm16_wav(self.target).samples[:480])
        self.assertEqual(audio.samples[480:], decode_pcm16_wav(self.generated).samples[:3360])
        natural = Path(candidate["producer"]["natural_output_path"])
        self.assertEqual(natural.read_bytes(), self.generated)
        alignment = candidate["producer"]["alignment"]
        self.assertEqual(alignment["alignment_offset_samples"], 480)
        self.assertEqual(alignment["natural_output_length"], 4320)
        self.assertEqual(alignment["aligned_output_length"], 3840)
        self.assertEqual(alignment["excluded_natural_trailing_samples"], 960)
        self.assertTrue(alignment["crop"])
        self.assertFalse(alignment["padding"])
        self.assertFalse(alignment["locality_validated"])
        self.assertFalse(candidate["producer"]["standalone_full_resynthesis"])
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, no_op), no_op_bytes)
        for key in ("tracks", "adoptions", "model_registry", "adapter_contract"):
            self.assertEqual(after[key], before[key])
        self.assertEqual(len(self.calls), 1)
        validate_project_document(after)

    def test_signed_offsets_copy_exact_samples_without_a_global_default(self):
        adapter = self.adapter()
        base = self.request(adapter)
        for offset in (-240, 0, 240, 480):
            request = replace(base, request_id=f"offset_{offset}", parameters_json=json.dumps({
                "shifted_src": False, "alignment_offset_samples": offset,
                "target_preservation_confirmed": True,
            }))
            with self.subTest(offset=offset), patch(
                "vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process,
            ):
                result = adapter.execute(request)
                audio = decode_pcm16_wav(adapter.output_path(request.request_id).read_bytes())
                expected = decode_pcm16_wav(self.target)
                natural = decode_pcm16_wav(self.generated)
                a, b = max(0, offset), min(3840, offset + 3840)
                expected.samples[a:b] = natural.samples[a-offset:b-offset]
                self.assertEqual(audio.samples, expected.samples)
                self.assertEqual(json.loads(result.effective_parameters_json)["alignment_offset_samples"], offset)
                self.assertEqual(adapter.output_path(request.request_id).with_name("natural-output.wav").read_bytes(), self.generated)

    def test_unconfirmed_nonzero_gap_blocks_publication_but_retains_natural(self):
        before = deepcopy(self.store.get_project(self.project_id))
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            with self.assertRaisesRegex(ValidationError, "preservation confirmation"):
                self.generate(alignment_offset_samples=480)
        self.assertEqual(self.store.get_project(self.project_id), before)
        natural = list((self.root / "jobs").glob("*/natural-output.wav"))
        self.assertEqual(len(natural), 1)
        self.assertEqual(natural[0].read_bytes(), self.generated)
        self.assertFalse(natural[0].with_name("candidate.wav").exists())
        self.assertEqual(len(self.calls), 1)

    def test_alignment_preserves_composer_locality_without_claiming_it_from_placement(self):
        adapter = self.adapter()
        spans = RepairSpans(SampleSpan(1000, 2600), SampleSpan(0, 3840), SampleSpan(600, 3200))
        request = replace(self.request(adapter), spans=spans, parameters_json=json.dumps({
            "shifted_src": False, "alignment_offset_samples": 480,
            "target_preservation_confirmed": False,
        }))
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            adapter.execute(request)
        candidate = decode_pcm16_wav(adapter.output_path(request.request_id).read_bytes())
        target = decode_pcm16_wav(self.target)
        final = compose_candidates(target, [AdoptedCandidate("aligned", candidate, spans)])
        report = validate_outside_blend(target, final, spans=spans, contract=PcmComparisonContract.identity(target))
        self.assertTrue(report.outside_sample_equal)
        self.assertGreater(report.outside_samples_compared, 0)
        self.assertEqual(report.max_abs_error_outside, 0)
        self.assertEqual(final.frame_count, target.frame_count)
        self.assertNotEqual(final.samples[1000:2600], target.samples[1000:2600])

    def test_invalid_alignment_parameters_fail_before_launch(self):
        adapter = self.adapter()
        request = self.request(adapter)
        for value in (True, 100.0, "100", 3840, -3840, None):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                adapter.validate(replace(request, parameters_json=json.dumps({
                    "shifted_src": False, "alignment_offset_samples": value,
                    "target_preservation_confirmed": True,
                })))
        with self.assertRaises(ValidationError):
            self.generate(target_preservation_confirmed=True)

    def test_short_natural_output_without_target_confirmation_stays_blocked(self):
        self.generated = wav_fixture(seconds=.06)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            with self.assertRaisesRegex(ValidationError, "preservation confirmation"):
                self.generate(alignment_offset_samples=0)
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])

    def test_shifted_natural_output_with_no_overlap_is_rejected(self):
        self.generated = wav_fixture(seconds=.005)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            with self.assertRaisesRegex(ValidationError, "does not overlap"):
                self.generate(alignment_offset_samples=-480, target_preservation_confirmed=True)
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])

    def test_failed_process_never_publishes_or_retries(self):
        failure = ProcessResult(1, "start", "end", 10, "", "test failure", None, False)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", return_value=failure) as launch:
            with self.assertRaises(AdapterUnavailableError):
                self.generate()
        launch.assert_called_once()
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])

    def test_noncanonical_or_silent_output_is_rejected(self):
        for output in (
            wav_fixture(seconds=.08, amplitude=0),
            wav_fixture(sample_rate=24000, seconds=.16),
            wav_fixture(seconds=.08, channels=2),
            encode_pcm16_wav(constant_audio(48000, 3840, 32767)),
            b"not a WAV",
        ):
            self.generated = output
            with self.subTest(output_length=len(output)):
                with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
                    with self.assertRaises((ValidationError, UnsupportedAudioError)):
                        self.generate()
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])

    def test_duplicate_request_and_modified_assets_are_blocked(self):
        adapter = self.adapter()
        request = self.request(adapter)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            adapter.execute(request)
            with self.assertRaises(FileExistsError):
                adapter.execute(request)
        self.assertEqual(len(self.calls), 1)
        (self.runtime / _ASSETS[-1]).write_bytes(b"changed fixture asset")
        with self.assertRaisesRegex(ValidationError, "assets changed"):
            adapter.execute(replace(request, request_id="another_attempt"))

    def test_project_change_during_generation_prevents_stale_publication(self):
        def changed_project(command, **kwargs):
            result = self.fake_process(command, **kwargs)
            self.store.set_track(self.project_id, "current_cover", wav_fixture(seconds=.08), "changed.wav")
            return result
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=changed_project):
            with self.assertRaises(ConflictError):
                self.generate()
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])


class LocalFrameCompatibilityTests(unittest.TestCase):
    def test_exact_integer_grid_for_both_canonical_rates(self):
        for rate, samples, expected in (
            (48_000, 3_840, (1_920, 4)), (48_000, 7_680, (3_840, 8)),
            (48_000, 337_920, (168_960, 352)),
            (44_100, 3_528, (1_920, 4)), (44_100, 7_056, (3_840, 8)),
            (44_100, 310_464, (168_960, 352)),
        ):
            with self.subTest(rate=rate, samples=samples):
                self.assertEqual(_validate_local_frame_compatibility(samples, rate), expected)

    def test_measured_7_seconds_and_one_sample_boundaries_fail(self):
        for rate, samples in (
            (48_000, 336_000),  # 168,000 model samples / 480 = 350 mel frames.
            (48_000, 3_839), (48_000, 3_841),
            (48_000, 337_919), (48_000, 337_921),
            (44_100, 3_527), (44_100, 3_529),
        ):
            with self.subTest(rate=rate, samples=samples):
                with self.assertRaisesRegex(ValidationError, "推論は開始していません"):
                    _validate_local_frame_compatibility(samples, rate)

    def test_invalid_integer_inputs_fail_closed(self):
        for samples, rate in ((0, 48_000), (-1, 48_000), (True, 48_000),
                              (3_840, 0), (3_840, 48_000.0)):
            with self.subTest(samples=samples, rate=rate):
                with self.assertRaises(ValidationError):
                    _validate_local_frame_compatibility(samples, rate)


class LocalVevo2FMTests(unittest.TestCase):
    """Synthetic full tracks with a nonzero render; no model is loaded."""

    def setUp(self):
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
        project = self.store.create_project("Local FM", 48_000)
        self.project_id = project["project_id"]
        self.guide_full = constant_audio(48_000, 6_000, 0)
        self.guide_full.samples = array("h", ((i % 901) - 450 for i in range(6_000)))
        self.target_full = constant_audio(48_000, 6_000, 0)
        self.target_full.samples = array("h", ((i % 707) - 353 for i in range(6_000)))
        self.store.set_track(self.project_id, "original_vocal", encode_pcm16_wav(self.guide_full), "guide.wav")
        self.store.set_track(self.project_id, "current_cover", encode_pcm16_wav(self.target_full), "target.wav")
        self.spans = {
            "semantic_span": {"start_sample": 1_800, "end_sample": 2_300},
            "blend_span": {"start_sample": 1_500, "end_sample": 2_600},
            "render_span": {"start_sample": 1_000, "end_sample": 4_840},
        }
        project = self.store.create_repair(self.project_id, {"spans": self.spans})
        self.repair_id = project["repairs"][0]["repair_id"]
        self.generated = encode_pcm16_wav(constant_audio(48_000, 3_840, 1_250))
        self.calls = []

    def body(self):
        project = self.store.get_project(self.project_id)
        return {"document_revision": project["document_revision"],
                "head_revision_id": project["history_state"]["head_revision_id"],
                "experimental_authorized": True, "guide_alignment_confirmed": True,
                "shifted_src": False}

    def fake_process(self, command, **kwargs):
        self.calls.append(command)
        guide = decode_pcm16_wav(Path(command[command.index("--guide") + 1]).read_bytes())
        target = decode_pcm16_wav(Path(command[command.index("--target") + 1]).read_bytes())
        self.assertEqual(guide.samples, self.guide_full.samples[1_000:4_840])
        self.assertEqual(target.samples, self.target_full.samples[1_000:4_840])
        self.assertEqual((guide.sample_rate, guide.channels, guide.frame_count), (48_000, 1, 3_840))
        self.assertEqual((target.sample_rate, target.channels, target.frame_count), (48_000, 1, 3_840))
        Path(command[command.index("--output") + 1]).write_bytes(self.generated)
        return ProcessResult(0, "start", "end", 10, "", "", None, False)

    def generate(self, *, during=None):
        def run(command, **kwargs):
            result = self.fake_process(command, **kwargs)
            if during is not None:
                during()
            return result
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=run):
            return self.server.generate_vevo2_local_candidate(self.project_id, self.repair_id, self.body())

    def test_unequal_full_lengths_slice_exact_local_inputs_and_do_not_adopt(self):
        from tests.test_full_track_session import session_snapshot
        self.spans = {name: {"start_sample": 1_000, "end_sample": 4_840}
                      for name in ("semantic_span", "blend_span", "render_span")}
        for guide_count in (6_000, 10_000):
            with self.subTest(guide_count=guide_count):
                project = self.store.create_project("unequal full lengths", 48_000)
                self.project_id = project["project_id"]
                self.guide_full = constant_audio(48_000, guide_count, 123)
                self.target_full = constant_audio(48_000, 8_000, 456)
                guide_wav = encode_pcm16_wav(self.guide_full)
                target_wav = encode_pcm16_wav(self.target_full)
                self.store.set_track(self.project_id, "original_vocal", guide_wav, "guide.wav")
                project = self.store.set_track(self.project_id, "current_cover", target_wav, "cover.wav")
                self.assertTrue(self.store.full_track_timebase_readiness(self.project_id)["timebase_compatible"])
                project = self.store.create_repair(self.project_id, {
                    "spans": self.spans, "require_timebase_compatible": True,
                    **session_snapshot(project), "generation_profile": "vevo2_local",
                    "span_controls": {"render_context_ms": 0, "blend_margin_ms": 0}})
                repair = project["repairs"][-1]
                self.repair_id = repair["repair_id"]
                self.assertEqual(repair["spans"], self.spans)
                self.calls.clear()
                candidate_id = self.generate()  # Patched worker, never loads Vevo2.
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(encode_pcm16_wav(self.store.candidate_audio(self.project_id, candidate_id)),
                                 self.generated)
                self.assertEqual(self.store.get_project(self.project_id)["adoptions"], [])
                self.assertEqual(self.store.export_full_wav(self.project_id), target_wav)
                self.assertEqual(self.store.track_wav_bytes(self.project_id, "original_vocal"), guide_wav)
                self.assertEqual(self.store.track_wav_bytes(self.project_id, "current_cover"), target_wav)

    def test_session_profile_track_end_generates_once_with_expanded_time_map_and_context(self):
        before_export = self.store.export_full_wav(self.project_id)
        project = self.store.get_project(self.project_id)
        cover_id = project["tracks"]["current_cover"]["canonical_artifact_id"]
        profile = self.store.create_repair(self.project_id, {
            "spans": {
                "semantic_span": {"start_sample": 5_600, "end_sample": 5_700},
                "blend_span": {"start_sample": 5_600, "end_sample": 5_700},
                "render_span": {"start_sample": 5_600, "end_sample": 5_700},
            },
            "require_timebase_compatible": True,
            "expected_document_revision": project["document_revision"],
            "expected_head_revision_id": project["history_state"]["head_revision_id"],
            "expected_current_cover_artifact_id": cover_id,
            "expected_current_cover_blob_sha256": project["artifacts"][cover_id]["blob_sha256"],
            "generation_profile": "vevo2_local",
            "span_controls": {"render_context_ms": 0, "blend_margin_ms": 0},
        })
        repair = profile["repairs"][-1]
        self.assertEqual(repair["spans"]["render_span"],
                         {"start_sample": 2_160, "end_sample": 6_000})
        self.assertEqual(len(profile["composite_repair_regions"]), 2)
        calls = []

        def worker_run(command, **kwargs):
            calls.append(command)
            guide = decode_pcm16_wav(Path(command[command.index("--guide") + 1]).read_bytes())
            target = decode_pcm16_wav(Path(command[command.index("--target") + 1]).read_bytes())
            self.assertEqual(guide.samples, self.guide_full.samples[2_160:6_000])
            self.assertEqual(target.samples, self.target_full.samples[2_160:6_000])
            Path(command[command.index("--output") + 1]).write_bytes(self.generated)
            return ProcessResult(0, "start", "end", 10, "", "", None, False)

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run",
                   side_effect=worker_run):
            candidate_id = self.server.generate_vevo2_local_candidate(
                self.project_id, repair["repair_id"], self.body())
        self.assertEqual(len(calls), 1)
        current = self.store.get_project(self.project_id)
        candidate = next(item for item in current["candidates"] if item["candidate_id"] == candidate_id)
        self.assertEqual(candidate["composition_time_map"]["knots"], [
            {"project_sample": 2_160, "artifact_sample": 0},
            {"project_sample": 6_000, "artifact_sample": 3_840},
        ])
        self.assertEqual(self.store.candidate_audio(self.project_id, candidate_id).samples,
                         decode_pcm16_wav(self.generated).samples)
        self.assertEqual(current["adoptions"], [])
        self.assertEqual(self.store.export_full_wav(self.project_id), before_export)
        revision = current["document_revision"]
        head = current["history_state"]["head_revision_id"]
        a_wav, a_window = self.store.contextual_candidate_wav(
            self.project_id, candidate_id, "a", expected_document_revision=revision,
            expected_head_revision_id=head)
        b_wav, b_window = self.store.contextual_candidate_wav(
            self.project_id, candidate_id, "b", expected_document_revision=revision,
            expected_head_revision_id=head)
        self.assertEqual((a_window.start_sample, a_window.end_sample), (2_160, 6_000))
        self.assertEqual(b_window, a_window)
        self.assertEqual(decode_pcm16_wav(a_wav).samples, self.target_full.samples)
        self.assertEqual(decode_pcm16_wav(b_wav).frame_count, self.target_full.frame_count)

    def test_incompatible_local_endpoint_rejects_before_worker_and_project_mutation(self):
        bad = deepcopy(self.spans)
        bad["render_span"]["end_sample"] = 4_000  # 3,000 @48k, not the 3,840-sample grid.
        project = self.store.create_repair(self.project_id, {"spans": bad})
        bad_id = project["repairs"][-1]["repair_id"]
        before = deepcopy(project)
        body = self.body()
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", "/api/session")
        session = json.loads(connection.getresponse().read())
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as worker:
            connection.request("POST", f"/api/projects/{self.project_id}/candidates/{bad_id}/vevo2-fm-local",
                               body=json.dumps(body).encode("utf-8"),
                               headers={"X-VR-Token": session["token"], "Content-Type": "application/json"})
            response = connection.getresponse()
            error = json.loads(response.read())
            worker.assert_not_called()
        self.assertEqual(response.status, 400)
        self.assertIn("Vevo2 frame gridと互換ではありません", error["error"]["message"])
        self.assertIn("推論は開始していません", error["error"]["message"])
        self.assertEqual(self.store.get_project(self.project_id), before)
        self.assertEqual(before["candidates"], [])
        self.assertEqual(before["adoptions"], [])
        self.assertFalse((self.store.data_root / "vevo2-jobs").exists())

    def test_measured_48k_durations_reject_7_seconds_then_publish_7_04_seconds(self):
        rate, total = 48_000, 340_000
        project = self.store.create_project("measured frame grid", rate)
        project_id = project["project_id"]
        self.store.set_track(project_id, "original_vocal",
                             encode_pcm16_wav(constant_audio(rate, total, 123)), "measured-guide.wav")
        self.store.set_track(project_id, "current_cover",
                             encode_pcm16_wav(constant_audio(rate, total, 456)), "measured-target.wav")
        spans = {"semantic_span": {"start_sample": 2_000, "end_sample": 300_000},
                 "blend_span": {"start_sample": 1_500, "end_sample": 330_000},
                 "render_span": {"start_sample": 1_000, "end_sample": 337_000}}
        project = self.store.create_repair(project_id, {"spans": spans})
        bad_id = project["repairs"][-1]["repair_id"]
        before = deepcopy(project)

        def body():
            current = self.store.get_project(project_id)
            return {"document_revision": current["document_revision"],
                    "head_revision_id": current["history_state"]["head_revision_id"],
                    "experimental_authorized": True, "guide_alignment_confirmed": True,
                    "shifted_src": False}

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as worker:
            with self.assertRaisesRegex(ValidationError, "mel_frames=350"):
                self.server.generate_vevo2_local_candidate(project_id, bad_id, body())
            worker.assert_not_called()
        self.assertEqual(self.store.get_project(project_id), before)
        self.assertFalse((self.store.data_root / "vevo2-jobs").exists())

        spans["render_span"]["end_sample"] = 338_920  # 337,920 samples = 352 mel frames.
        project = self.store.create_repair(project_id, {"spans": spans})
        good_id = project["repairs"][-1]["repair_id"]
        calls = []

        def worker_run(command, **kwargs):
            calls.append(command)
            guide = decode_pcm16_wav(Path(command[command.index("--guide") + 1]).read_bytes())
            target = decode_pcm16_wav(Path(command[command.index("--target") + 1]).read_bytes())
            self.assertEqual((guide.frame_count, target.frame_count), (337_920, 337_920))
            Path(command[command.index("--output") + 1]).write_bytes(
                encode_pcm16_wav(constant_audio(rate, 337_920, 789)))
            return ProcessResult(0, "start", "end", 10, "", "", None, False)

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run",
                   side_effect=worker_run):
            candidate_id = self.server.generate_vevo2_local_candidate(project_id, good_id, body())
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.candidate_audio(project_id, candidate_id).frame_count, 337_920)
        after = self.store.get_project(project_id)
        self.assertEqual(len(after["candidates"]), 1)
        self.assertEqual(after["adoptions"], [])

    def test_44100_local_preflight_rejects_one_sample_offset_then_publishes_compatible(self):
        rate, total = 44_100, 8_000
        project = self.store.create_project("44.1k local grid", rate)
        project_id = project["project_id"]
        self.store.set_track(project_id, "original_vocal",
                             encode_pcm16_wav(constant_audio(rate, total, 123)), "guide-44100.wav")
        self.store.set_track(project_id, "current_cover",
                             encode_pcm16_wav(constant_audio(rate, total, 456)), "target-44100.wav")
        spans = {"semantic_span": {"start_sample": 1_800, "end_sample": 2_300},
                 "blend_span": {"start_sample": 1_500, "end_sample": 2_600},
                 "render_span": {"start_sample": 1_000, "end_sample": 4_529}}
        project = self.store.create_repair(project_id, {"spans": spans})
        bad_id = project["repairs"][-1]["repair_id"]
        before = deepcopy(project)

        def body():
            current = self.store.get_project(project_id)
            return {"document_revision": current["document_revision"],
                    "head_revision_id": current["history_state"]["head_revision_id"],
                    "experimental_authorized": True, "guide_alignment_confirmed": True,
                    "shifted_src": False}

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as worker:
            with self.assertRaisesRegex(ValidationError, "推論は開始していません"):
                self.server.generate_vevo2_local_candidate(project_id, bad_id, body())
            worker.assert_not_called()
        self.assertEqual(self.store.get_project(project_id), before)
        self.assertFalse((self.store.data_root / "vevo2-jobs").exists())

        spans["render_span"]["end_sample"] = 4_528  # 3,528 @44.1k = 1,920 @24k.
        project = self.store.create_repair(project_id, {"spans": spans})
        good_id = project["repairs"][-1]["repair_id"]
        calls = []

        def worker_run(command, **kwargs):
            calls.append(command)
            for role in ("--guide", "--target"):
                audio = decode_pcm16_wav(Path(command[command.index(role) + 1]).read_bytes())
                self.assertEqual((audio.sample_rate, audio.channels, audio.frame_count), (rate, 1, 3_528))
            Path(command[command.index("--output") + 1]).write_bytes(
                encode_pcm16_wav(constant_audio(rate, 3_528, 789)))
            return ProcessResult(0, "start", "end", 10, "", "", None, False)

        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run",
                   side_effect=worker_run):
            candidate_id = self.server.generate_vevo2_local_candidate(project_id, good_id, body())
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.candidate_audio(project_id, candidate_id).frame_count, 3_528)
        after = self.store.get_project(project_id)
        self.assertEqual(len(after["candidates"]), 1)
        self.assertEqual(after["adoptions"], [])

    def test_nonzero_slice_exact_candidate_and_explicit_adoption(self):
        before_export = self.store.export_full_wav(self.project_id)
        candidate_id = self.generate()
        project = self.store.get_project(self.project_id)
        candidate = next(c for c in project["candidates"] if c["candidate_id"] == candidate_id)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(candidate["render_span"], self.spans["render_span"])
        self.assertEqual(candidate["composition_time_map"]["knots"], [
            {"project_sample": 1_000, "artifact_sample": 0},
            {"project_sample": 4_840, "artifact_sample": 3_840},
        ])
        self.assertEqual(self.store.candidate_audio(self.project_id, candidate_id).samples,
                         decode_pcm16_wav(self.generated).samples)
        self.assertEqual(ArtifactStore(self.store.projects_root / self.project_id).read_bytes(
            project["artifacts"][candidate["artifact_id"]]), self.generated)
        self.assertEqual(project["adoptions"], [])
        self.assertEqual(self.store.export_full_wav(self.project_id), before_export)
        producer = candidate["producer"]
        self.assertEqual(producer["input_scope"], "repair_render")
        self.assertFalse(producer["standalone_full_resynthesis"])
        self.assertEqual(producer["input_bindings"]["local_sample_count"], 3_840)
        self.assertEqual(producer["input_bindings"]["spans"], self.spans)
        render = SampleSpan(1_000, 4_840)
        self.assertEqual(producer["input_bindings"]["local_wav_sha256"], {
            "guide": _hash_bytes(encode_pcm16_wav(slice_audio(self.guide_full, render))),
            "target": _hash_bytes(encode_pcm16_wav(slice_audio(self.target_full, render))),
        })
        job = self.store.data_root / "vevo2-jobs" / producer["job_id"]
        request = json.loads((job / "request.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(request["parameters_json"])["input_scope"], "repair_render")
        self.assertEqual((job / "candidate.wav").read_bytes(), self.generated)
        spans = RepairSpans.from_dict(self.spans)
        composed = compose_candidates(self.target_full, [
            AdoptedCandidate(candidate_id, decode_pcm16_wav(self.generated), spans)])
        self.assertEqual(composed.samples[:1_500], self.target_full.samples[:1_500])
        self.assertEqual(composed.samples[1_900], 1_250)
        self.assertEqual(composed.samples[2_600:], self.target_full.samples[2_600:])
        self.store.adopt_candidate(self.project_id, candidate_id)
        self.assertEqual(decode_pcm16_wav(self.store.export_full_wav(self.project_id)).samples,
                         composed.samples)

    def test_cancel_during_generation_rejects_publication(self):
        def cancel():
            project = self.store.get_project(self.project_id)
            self.store.cancel_draft_repair(self.project_id, self.repair_id, {
                "expected_document_revision": project["document_revision"],
                "expected_head_revision_id": project["history_state"]["head_revision_id"],
            })
        with self.assertRaises(NotFoundError):
            self.generate(during=cancel)
        project = self.store.get_project(self.project_id)
        self.assertFalse(project["repairs"])
        self.assertFalse(project["candidates"])
        validate_project_document(project)
        self.assertEqual(len(self.calls), 1)

    def test_same_length_cover_replacement_rejects_publication(self):
        def replace_cover():
            changed = constant_audio(48_000, 6_000, 777)
            self.store.set_track(self.project_id, "current_cover", encode_pcm16_wav(changed), "changed.wav")
        with self.assertRaises(ConflictError):
            self.generate(during=replace_cover)
        project = self.store.get_project(self.project_id)
        self.assertEqual(project["repairs"][0]["status"], "stale_base")
        self.assertFalse(project["candidates"])

    def test_repair_revision_change_rejects_publication(self):
        def change_repair():
            current = self.store.get_project(self.project_id)
            self.store._mutate(self.project_id, "test_repair_intent_changed", lambda project:
                project["repairs"][0].update(label="new intent"),
                expected_document_revision=current["document_revision"],
                expected_head_revision_id=current["history_state"]["head_revision_id"])
        with self.assertRaises(ConflictError):
            self.generate(during=change_repair)
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])

    def test_repair_change_before_worker_rejects_stale_start_snapshot(self):
        original_generate = generate_vevo2_fm_candidate
        def change_before_wrapper(*args, **kwargs):
            current = self.store.get_project(self.project_id)
            self.store._mutate(self.project_id, "test_repair_intent_changed", lambda project:
                project["repairs"][0].update(label="changed before worker"),
                expected_document_revision=current["document_revision"],
                expected_head_revision_id=current["history_state"]["head_revision_id"])
            return original_generate(*args, **kwargs)
        with patch("vocal_repairer.adapters.vevo2_fm.generate_vevo2_fm_candidate",
                   side_effect=change_before_wrapper), patch(
                       "vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as worker:
            with self.assertRaisesRegex(ValidationError, "changed before"):
                self.server.generate_vevo2_local_candidate(self.project_id, self.repair_id, self.body())
            worker.assert_not_called()
        self.assertFalse(self.store.get_project(self.project_id)["candidates"])

    def test_unrelated_repair_creation_does_not_invalidate_frozen_inputs(self):
        def add_repair():
            self.store.create_repair(self.project_id, {"spans": {
                "semantic_span": {"start_sample": 4_400, "end_sample": 4_500},
                "blend_span": {"start_sample": 4_300, "end_sample": 4_600},
                "render_span": {"start_sample": 4_200, "end_sample": 4_700},
            }})
        candidate_id = self.generate(during=add_repair)
        project = self.store.get_project(self.project_id)
        self.assertEqual(len(project["repairs"]), 2)
        self.assertEqual(len(project["candidates"]), 1)
        self.assertEqual(project["candidates"][0]["candidate_id"], candidate_id)

    def test_original_replacement_uses_frozen_guide(self):
        frozen_guide_id = self.store.get_project(self.project_id)["repairs"][0]["guide_source"]["resolved_audio_artifact_id"]
        def replace_original():
            self.store.set_track(self.project_id, "original_vocal",
                                 encode_pcm16_wav(constant_audio(48_000, 6_000, 999)), "new-guide.wav")
        candidate_id = self.generate(during=replace_original)
        project = self.store.get_project(self.project_id)
        self.assertNotEqual(project["tracks"]["original_vocal"]["canonical_artifact_id"], frozen_guide_id)
        self.assertEqual(project["candidates"][0]["guide_source_artifact_id"], frozen_guide_id)
        self.assertEqual(project["candidates"][0]["candidate_id"], candidate_id)

    def test_failed_output_keeps_repair_and_job_without_candidate(self):
        self.generated = encode_pcm16_wav(constant_audio(48_000, 3_839, 1_250))
        before = self.store.get_project(self.project_id)
        with self.assertRaises(ValidationError):
            self.generate()
        after = self.store.get_project(self.project_id)
        self.assertEqual(after, before)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(list((self.store.data_root / "vevo2-jobs").glob("*/candidate.wav"))), 1)

    def test_retry_allocates_distinct_recorded_seeds_and_preserves_duplicate_pcm(self):
        first_id = self.generate()
        first = self.store.get_project(self.project_id)
        first_record = deepcopy(first["candidates"][0])
        self.assertEqual(first_record["producer"]["seed"], 20260905)
        self.assertEqual(self.calls[0][self.calls[0].index("--seed") + 1], "20260905")
        with patch("vocal_repairer.server.secrets.randbelow",
                   side_effect=[20260905, 345, 345, 678]):
            second_id = self.generate()
            third_id = self.generate()
        latest = self.store.get_project(self.project_id)
        self.assertEqual(len(latest["candidates"]), 3)
        self.assertEqual({item["repair_id"] for item in latest["candidates"]}, {self.repair_id})
        self.assertEqual(len({item["candidate_id"] for item in latest["candidates"]}), 3)
        self.assertEqual({first_id, second_id, third_id},
                         {item["candidate_id"] for item in latest["candidates"]})
        self.assertEqual(latest["candidates"][0], first_record)
        self.assertEqual([item["producer"]["seed"] for item in latest["candidates"]],
                         [20260905, 345, 678])
        self.assertEqual([command[command.index("--seed") + 1] for command in self.calls],
                         ["20260905", "345", "678"])
        self.assertEqual(len({item["producer"]["job_id"] for item in latest["candidates"]}), 3)
        artifacts = [latest["artifacts"][item["artifact_id"]] for item in latest["candidates"]]
        self.assertEqual(len({item["artifact_id"] for item in artifacts}), 3)
        self.assertEqual(len({item["blob_sha256"] for item in artifacts}), 1)
        self.assertEqual(len({item["relative_path"] for item in artifacts}), 1)
        for candidate_id in (first_id, second_id, third_id):
            self.assertEqual(self.store.candidate_wav_bytes(self.project_id, candidate_id), self.generated)
        self.assertEqual(latest["adoptions"], [])
        validate_project_document(latest)

    def test_reject_retry_context_and_adopt_only_new_candidate(self):
        first_id = self.generate()
        first_project = self.store.get_project(self.project_id)
        first_record = deepcopy(first_project["candidates"][0])
        first_audio = self.store.candidate_wav_bytes(self.project_id, first_id)
        rejected = self.store.reject_candidate(self.project_id, first_id, {
            "document_revision": first_project["document_revision"],
            "head_revision_id": first_project["history_state"]["head_revision_id"],
        })
        self.generated = encode_pcm16_wav(constant_audio(48_000, 3_840, 1_500))
        with patch("vocal_repairer.server.secrets.randbelow", return_value=98765):
            second_id = self.generate()
        current = self.store.get_project(self.project_id)
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(current["candidates"][0], first_record)
        self.assertEqual(current["candidate_rejections"], rejected["candidate_rejections"])
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, first_id), first_audio)
        self.assertEqual(current["adoptions"], [])
        revision = current["document_revision"]
        head = current["history_state"]["head_revision_id"]
        with self.assertRaises(ConflictError):
            self.store.contextual_candidate_wav(
                self.project_id, first_id, "b", expected_document_revision=revision,
                expected_head_revision_id=head)
        a_wav, _ = self.store.contextual_candidate_wav(
            self.project_id, second_id, "a", expected_document_revision=revision,
            expected_head_revision_id=head)
        b_wav, _ = self.store.contextual_candidate_wav(
            self.project_id, second_id, "b", expected_document_revision=revision,
            expected_head_revision_id=head)
        self.assertEqual(self.store.get_project(self.project_id), current)
        self.assertEqual(a_wav, self.store.export_full_wav(self.project_id))
        expected = compose_candidates(self.target_full, [AdoptedCandidate(
            second_id, self.store.candidate_audio(self.project_id, second_id),
            RepairSpans.from_dict(self.spans))])
        self.assertEqual(decode_pcm16_wav(b_wav).samples, expected.samples)
        adopted = self.store.adopt_candidate(self.project_id, second_id)
        self.assertEqual([item["candidate_id"] for item in adopted["adoptions"]], [second_id])
        self.assertEqual(adopted["candidate_rejections"], rejected["candidate_rejections"])
        self.assertEqual(decode_pcm16_wav(self.store.export_full_wav(self.project_id)).samples,
                         expected.samples)

    def test_failed_retry_keeps_candidate_rejection_history_and_export(self):
        first_id = self.generate()
        project = self.store.get_project(self.project_id)
        self.store.reject_candidate(self.project_id, first_id, {
            "document_revision": project["document_revision"],
            "head_revision_id": project["history_state"]["head_revision_id"],
        })
        before = self.store.get_project(self.project_id)
        export = self.store.export_full_wav(self.project_id)
        self.generated = encode_pcm16_wav(constant_audio(48_000, 3_839, 1_250))
        with patch("vocal_repairer.server.secrets.randbelow", return_value=112233):
            with self.assertRaises(ValidationError):
                self.generate()
        self.assertEqual(self.store.get_project(self.project_id), before)
        self.assertEqual(self.store.export_full_wav(self.project_id), export)

    def test_retry_after_adoption_preserves_adoption_until_explicit_replacement(self):
        first_id = self.generate()
        adopted = self.store.adopt_candidate(self.project_id, first_id)
        first_record = deepcopy(adopted["candidates"][0])
        with patch("vocal_repairer.server.secrets.randbelow", return_value=13579):
            second_id = self.generate()
        current = self.store.get_project(self.project_id)
        self.assertEqual(current["candidates"][0], first_record)
        self.assertEqual(len(current["candidates"]), 2)
        self.assertEqual(current["adoptions"], adopted["adoptions"])
        self.assertEqual(current["candidates"][1]["producer"]["seed"], 13579)
        with self.assertRaises(ConflictError):
            self.store.contextual_candidate_wav(
                self.project_id, second_id, "b",
                expected_document_revision=current["document_revision"],
                expected_head_revision_id=current["history_state"]["head_revision_id"])
        replaced = self.store.adopt_candidate(self.project_id, second_id)
        self.assertEqual([item["candidate_id"] for item in replaced["adoptions"]], [second_id])
        self.assertEqual(replaced["candidates"][0], first_record)

    def test_start_snapshot_and_authorization_fail_before_worker(self):
        stale = self.body()
        stale["head_revision_id"] = "stale"
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as launch:
            with self.assertRaises(ConflictError):
                self.server.generate_vevo2_local_candidate(self.project_id, self.repair_id, stale)
            unapproved = self.body()
            unapproved["experimental_authorized"] = False
            with self.assertRaises(ValidationError):
                self.server.generate_vevo2_local_candidate(self.project_id, self.repair_id, unapproved)
            with self.assertRaises(ValidationError):
                self.server.generate_vevo2_local_candidate(self.project_id, self.repair_id,
                                                            {**self.body(), "alignment_offset_samples": 0})
            launch.assert_not_called()

    def test_ui_entry_is_explicit_and_labels_raw_candidate_clip(self):
        app = Path("src/vocal_repairer/static/app.js").read_text(encoding="utf-8")
        row = app[app.index("  function renderRepairs() {"):app.index("  function activeRepairNumbers() {")]
        handler = app[app.index("  async function generateLocalVevo2Candidate("):
                      app.index("  function openNewProjectDialog() {")]
        self.assertIn("Generate Candidate", row)
        self.assertIn("generateLocalVevo2Candidate(repair.repair_id)", row)
        self.assertIn("window.confirm(", handler)
        self.assertIn("head_revision_id: project.history_state.head_revision_id", handler)
        self.assertIn("vevo2-fm-local", handler)
        self.assertIn("retried: true", handler)
        self.assertIn("Candidate clip", handler)
        self.assertNotIn("adopt", handler.split("const result = await request", 1)[1].split("showToast", 1)[0])

    def test_local_http_endpoint_registers_one_unadopted_candidate(self):
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", "/api/session")
        response = connection.getresponse()
        session = json.loads(response.read())
        payload = json.dumps(self.body()).encode("utf-8")
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run",
                   side_effect=self.fake_process):
            connection.request("POST", f"/api/projects/{self.project_id}/candidates/{self.repair_id}/vevo2-fm-local",
                               body=payload, headers={"X-VR-Token": session["token"],
                                                      "Content-Type": "application/json"})
            response = connection.getresponse()
            body = json.loads(response.read())
        self.assertEqual(response.status, 201)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(body["project"]["adoptions"], [])
        self.assertEqual(body["project"]["candidates"][0]["candidate_id"], body["candidate_id"])

    def test_render_duration_policy_is_local_and_full_mode_is_unchanged(self):
        adapter = Vevo2FMOnlyAdapter(self.runtime, self.root / "policy-jobs",
                                     guide_audio=encode_pcm16_wav(constant_audio(48_000, 3_840, 123)),
                                     target_audio=encode_pcm16_wav(constant_audio(48_000, 3_840, 456)),
                                    experimental_authorized=True)
        project = self.store.get_project(self.project_id)
        repair = project["repairs"][0]
        guide_id = repair["guide_source"]["resolved_audio_artifact_id"]
        base_id = repair["base_current_cover_artifact_id"]
        parameters = {"shifted_src": False, "input_scope": "repair_render", "frozen_inputs": {
            "repair_id": self.repair_id, "guide_artifact_id": guide_id,
            "guide_blob_sha256": project["artifacts"][guide_id]["blob_sha256"],
            "target_artifact_id": base_id,
            "target_blob_sha256": project["artifacts"][base_id]["blob_sha256"],
            "guide_pcm_sha256": _hash_bytes(adapter.guide_audio),
            "target_pcm_sha256": _hash_bytes(adapter.target_audio),
        }}
        render = RepairSpans.from_dict(self.spans).render_span
        full_count = 31 * 48_000
        request = VoiceConversionRequest(
            request_id="local_policy", project_id=self.project_id,
            repair_revision_id=repair_revision_sha256(repair),
            canonical_sample_rate=48_000, project_sample_count=full_count,
            spans=RepairSpans.from_dict(self.spans),
            input_artifact_hashes=(("guide", _hash_bytes(adapter.guide_audio)),
                                   ("target", _hash_bytes(adapter.target_audio))),
            input_artifact_sample_counts=(("guide", 3_840), ("target", 3_840)),
            model_bundle_hashes=tuple(adapter.asset_hashes.items()),
            runtime_manifest_sha256=adapter.runtime_hash, adapter_id=adapter.describe().adapter_id,
            adapter_descriptor_sha256=adapter_descriptor_sha256(adapter.describe()),
            parameters_json=json.dumps(parameters), seed=20260905,
            content_source_artifact_hash=_hash_bytes(adapter.guide_audio),
            reference_voice_artifact_hash=_hash_bytes(adapter.target_audio),
            content_time_map=TimeMap((TimeMapKnot(render.start_sample, 0),
                                      TimeMapKnot(render.end_sample, render.length))),
        )
        adapter.validate(request)
        with self.assertRaises(ValidationError):
            adapter.validate(replace(request, parameters_json='{"shifted_src": false}'))
        long_render = RepairSpans(SampleSpan(1_000, 2_000),
                                  SampleSpan(1_000, full_count + 2),
                                  SampleSpan(1_000, 2_000))
        with self.assertRaises(ValidationError):
            adapter.validate(replace(request, spans=long_render, project_sample_count=full_count + 2,
                                     content_time_map=TimeMap((TimeMapKnot(1_000, 0),
                                                               TimeMapKnot(full_count + 2, full_count - 998))),
                                     input_artifact_sample_counts=(("guide", full_count - 998),
                                                                   ("target", full_count - 998))))

    def test_long_project_accepts_short_local_render_but_rejects_long_render(self):
        count = 31 * 48_000
        project = self.store.create_project("31 second local policy", 48_000)
        project_id = project["project_id"]
        self.store.set_track(project_id, "original_vocal",
                             encode_pcm16_wav(constant_audio(48_000, count, 123)), "long-guide.wav")
        self.store.set_track(project_id, "current_cover",
                             encode_pcm16_wav(constant_audio(48_000, count, 456)), "long-target.wav")
        short = {"semantic_span": {"start_sample": 1_800, "end_sample": 2_300},
                 "blend_span": {"start_sample": 1_500, "end_sample": 2_600},
                 "render_span": {"start_sample": 1_000, "end_sample": 4_840}}
        project = self.store.create_repair(project_id, {"spans": short})
        short_repair_id = project["repairs"][0]["repair_id"]

        def short_process(command, **kwargs):
            self.calls.append(command)
            for role, sample in (("--guide", 123), ("--target", 456)):
                audio = decode_pcm16_wav(Path(command[command.index(role) + 1]).read_bytes())
                self.assertEqual(audio.frame_count, 3_840)
                self.assertEqual(audio.samples[0], sample)
            Path(command[command.index("--output") + 1]).write_bytes(self.generated)
            return ProcessResult(0, "start", "end", 10, "", "", None, False)

        body = {"document_revision": project["document_revision"],
                "head_revision_id": project["history_state"]["head_revision_id"],
                "experimental_authorized": True, "guide_alignment_confirmed": True,
                "shifted_src": False}
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=short_process):
            candidate_id = self.server.generate_vevo2_local_candidate(project_id, short_repair_id, body)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.store.candidate_audio(project_id, candidate_id).frame_count, 3_840)
        project = self.store.create_repair(project_id, {"spans": {
            "semantic_span": {"start_sample": 1_000, "end_sample": 2_000},
            "blend_span": {"start_sample": 1_000, "end_sample": 2_000},
            "render_span": {"start_sample": 1_000, "end_sample": count},
        }})
        long_repair_id = project["repairs"][-1]["repair_id"]
        body.update(document_revision=project["document_revision"],
                    head_revision_id=project["history_state"]["head_revision_id"])
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as launch:
            with self.assertRaises(ValidationError):
                self.server.generate_vevo2_local_candidate(project_id, long_repair_id, body)
            launch.assert_not_called()
        self.assertEqual(len(self.store.get_project(project_id)["candidates"]), 1)


if __name__ == "__main__":
    unittest.main()
