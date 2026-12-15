from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from vocal_repairer.audio import encode_pcm16_wav, sine_fixture
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.generation.authorization import (
    ApprovedCheckpointPolicy,
    SingleUseAuthorizationBroker,
)
from vocal_repairer.generation.bundle_preload import (
    BundleAssetPolicy,
    CompatibilityStatus,
    ModelBundlePreloadVerifier,
    NetworkControlStrategy,
    NetworkIsolation,
    PreloadPermission,
    RightsStatus,
    WindowsWorkerNetworkPolicy,
)
from vocal_repairer.generation.contracts import FailureCode, GenerationFailure
from vocal_repairer.generation.external_f0 import (
    EXTERNAL_F0_REQUEST_SCHEMA,
    ExternalF0ArtifactPaths,
    ExternalF0InputVerifier,
    ExternalF0Request,
)
from vocal_repairer.generation.rvc_f0_mapping import (
    MAXIMUM_LOCAL_WINDOW_FRAMES,
    RvcFramePlan,
    StrictRvcExternalF0Mapper,
)
from vocal_repairer.generation.qualification import (
    ApprovalStatus,
    AssetIdentityVerifier,
    ClosureState,
    EvidenceStatus,
    FileArtifactRequirement,
    ObservedFileIdentity,
)
from vocal_repairer.guide_pipeline.control_runtime import ControlFrameSeries, DeterministicPcmControlExtractor


def digest(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


def frames(count: int, *, unvoiced_index: int | None = None) -> ControlFrameSeries:
    f0 = [220.0] * count
    vuv = [1] * count
    if unvoiced_index is not None:
        f0[unvoiced_index] = 0.0
        vuv[unvoiced_index] = 0
    return ControlFrameSeries(tuple(f0), tuple(vuv), tuple([0.25] * count))


class RvcF0MappingTests(unittest.TestCase):
    def plan(self, count: int, sample_rate: int = 48_000, pad: int = 3) -> RvcFramePlan:
        hop = sample_rate // 100
        return RvcFramePlan.create(
            project_sample_rate=sample_rate,
            render_span=SampleSpan(17, 17 + count * hop),
            internal_pad_seconds=pad,
        )

    def test_44100_and_48000_map_to_same_16k_frame_count(self) -> None:
        first = self.plan(501, 44_100)
        second = self.plan(501, 48_000)
        self.assertEqual(first.source_audio_samples_16k, 501 * 160)
        self.assertEqual(first.audio_p_len, second.audio_p_len)
        self.assertEqual(first.effective_p_len, second.effective_p_len)

    def test_non_frame_aligned_odd_length_is_rejected_without_truncation(self) -> None:
        with self.assertRaisesRegex(ValidationError, "10 ms"):
            RvcFramePlan.create(
                project_sample_rate=48_000,
                render_span=SampleSpan(0, 481),
                internal_pad_seconds=3,
            )

    def test_one_frame_edge_is_explicit_with_context(self) -> None:
        plan = self.plan(1, pad=1)
        mapped = StrictRvcExternalF0Mapper.map(frames(1), plan)
        self.assertEqual(mapped.coarse_shape, (1, plan.effective_p_len))
        self.assertEqual(set(mapped.vuv), {1})

    def test_short_and_long_local_windows(self) -> None:
        for count in (2, 500, 1_000, MAXIMUM_LOCAL_WINDOW_FRAMES):
            plan = self.plan(count, pad=1)
            self.assertEqual(plan.source_frame_count, count)
            self.assertGreater(plan.effective_p_len, 0)
        with self.assertRaisesRegex(ValidationError, "3000"):
            self.plan(MAXIMUM_LOCAL_WINDOW_FRAMES + 1, pad=1)

    def test_content_feature_clamp_accounts_for_every_dropped_tail_frame(self) -> None:
        plan = self.plan(500)
        self.assertEqual(plan.effective_p_len, min(plan.audio_p_len, plan.doubled_content_frame_count))
        self.assertEqual(plan.explicit_tail_frames_dropped, plan.audio_p_len - plan.effective_p_len)
        self.assertGreater(plan.explicit_tail_frames_dropped, 0)

    def test_external_f0_requires_exact_source_frame_count(self) -> None:
        plan = self.plan(10)
        with self.assertRaisesRegex(ValidationError, "frame count"):
            StrictRvcExternalF0Mapper.map(frames(9), plan)

    def test_vuv_is_preserved_without_hidden_interpolation(self) -> None:
        plan = self.plan(10, pad=1)
        mapped = StrictRvcExternalF0Mapper.map(frames(10, unvoiced_index=4), plan)
        central = plan.internal_pad_frames_each_side + 4
        self.assertEqual(mapped.vuv[central], 0)
        self.assertEqual(mapped.continuous_f0[central], 0.0)
        self.assertEqual(mapped.coarse_pitch[central], 1)
        self.assertFalse(mapped.hidden_reestimation)

    def test_pitch_shift_applies_once_after_vuv_mask(self) -> None:
        plan = self.plan(10, pad=0)
        mapped = StrictRvcExternalF0Mapper.map(frames(10, unvoiced_index=2), plan, pitch_shift_semitones=12)
        self.assertAlmostEqual(mapped.continuous_f0[0], 440.0, places=5)
        self.assertEqual(mapped.continuous_f0[2], 0.0)

    def test_out_of_range_shift_and_fractional_shift_are_rejected(self) -> None:
        plan = self.plan(10, pad=0)
        high = ControlFrameSeries(tuple([600.0] * 10), tuple([1] * 10), tuple([0.25] * 10))
        with self.assertRaisesRegex(ValidationError, "range"):
            StrictRvcExternalF0Mapper.map(high, plan, pitch_shift_semitones=12)
        with self.assertRaisesRegex(ValidationError, "integer"):
            StrictRvcExternalF0Mapper.map(frames(10), plan, pitch_shift_semitones=0.5)  # type: ignore[arg-type]

    def test_output_duration_is_not_claimed_without_checkpoint_config(self) -> None:
        self.assertEqual(self.plan(100).output_duration_status, "unknown_checkpoint_config_dependent")

    def test_mapping_module_has_no_model_tensor_or_cuda_import(self) -> None:
        source = Path("src/vocal_repairer/generation/rvc_f0_mapping.py").read_text(encoding="utf-8")
        for forbidden in ("import torch", "torch.load", "import numpy", "cuda", "parselmouth"):
            self.assertNotIn(forbidden, source)


class ExternalF0SourceSeparationTests(unittest.TestCase):
    def test_corrected_guide_and_original_control_source_are_independently_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "input").mkdir()
            (root / "staging").mkdir()
            original = sine_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=220)
            guide = sine_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330)
            span = SampleSpan(5_000, 5_000 + original.frame_count)
            controls = DeterministicPcmControlExtractor(maximum_f0_hz=1100).extract(
                original, render_span=span, source_artifact_id="original_controls"
            )
            paths = ExternalF0ArtifactPaths(
                "input/content.wav", "input/original-f0.f32le", "input/original-vuv.u8",
                "input/original-rms.f32le", "staging/candidate.wav",
            )
            guide_bytes = encode_pcm16_wav(guide)
            (root / paths.guide_wav).write_bytes(guide_bytes)
            (root / paths.f0).write_bytes(controls.f0_payload)
            (root / paths.vuv).write_bytes(controls.vuv_payload)
            (root / paths.rms).write_bytes(controls.rms_payload)
            request = ExternalF0Request(
                schema_version=EXTERNAL_F0_REQUEST_SCHEMA,
                request_id="request_distinct_sources",
                bundle_id="synthetic.bundle",
                bundle_descriptor_sha256="A" * 64,
                guide_audio_sha256=digest(guide_bytes),
                control_source_audio_sha256=controls.artifacts.f0.reference.source_audio_sha256,
                sample_rate=48_000,
                render_span=span,
                control_artifacts=controls.artifacts,
                paths=paths,
            )
            self.assertNotEqual(request.guide_audio_sha256, request.control_source_audio_sha256)
            verified = ExternalF0InputVerifier.verify(request, root)
            self.assertEqual(verified.tensor_plan.frame_plan.source_frame_count, 20)

    def test_wrong_original_control_source_hash_is_rejected(self) -> None:
        original = sine_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=220)
        span = SampleSpan(0, original.frame_count)
        controls = DeterministicPcmControlExtractor().extract(
            original, render_span=span, source_artifact_id="original_controls"
        )
        with self.assertRaisesRegex(ValidationError, "Original"):
            ExternalF0Request(
                EXTERNAL_F0_REQUEST_SCHEMA, "request_wrong_source", "synthetic.bundle",
                "A" * 64, controls.artifacts.f0.reference.source_audio_sha256, "B" * 64,
                48_000, span, controls.artifacts,
                ExternalF0ArtifactPaths(
                    "input/content.wav", "input/original-f0.f32le", "input/original-vuv.u8",
                    "input/original-rms.f32le", "staging/candidate.wav",
                ),
            )

    def test_non_aligned_control_grid_cannot_enter_rvc_route(self) -> None:
        audio = sine_fixture(sample_rate=48_000, seconds=0.201, frequency_hz=220)
        span = SampleSpan(0, audio.frame_count)
        controls = DeterministicPcmControlExtractor().extract(
            audio, render_span=span, source_artifact_id="odd_controls"
        )
        source_hash = controls.artifacts.f0.reference.source_audio_sha256
        with self.assertRaisesRegex(ValidationError, "10 ms"):
            ExternalF0Request(
                EXTERNAL_F0_REQUEST_SCHEMA, "request_odd", "synthetic.bundle", "A" * 64,
                source_hash, source_hash, 48_000, span, controls.artifacts,
                ExternalF0ArtifactPaths(
                    "input/content.wav", "input/original-f0.f32le", "input/original-vuv.u8",
                    "input/original-rms.f32le", "staging/candidate.wav",
                ),
            )


class AuthorizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.payload = b"FAKE STATIC BYTES - NOT A MODEL"
        (self.root / "fake.pth").write_bytes(self.payload)
        self.policy = ApprovedCheckpointPolicy(
            "synthetic.bundle",
            self.root,
            "fake.pth",
            digest(self.payload),
            "A" * 64,
            "B" * 64,
            "C" * 64,
            "D" * 64,
        )
        self.broker = SingleUseAuthorizationBroker(b"qualification-only-secret-key-32b")
        self.job_id = "job_" + "1" * 32

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def issue(self, now: int = 1_000):
        return self.broker.issue(
            self.policy,
            job_id=self.job_id,
            approval_confirmed=True,
            now_unix_ms=now,
        )

    def test_denied_approval_cannot_issue_token(self) -> None:
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.issue(self.policy, job_id=self.job_id, approval_confirmed=False)
        self.assertEqual(raised.exception.code, FailureCode.BUNDLE_NOT_APPROVED)

    def test_token_binds_policy_job_snapshot_and_expiry(self) -> None:
        token = self.issue()
        self.assertEqual(token.job_id, self.job_id)
        self.assertEqual(len(token.policy_binding_sha256), 64)
        self.assertEqual(len(token.asset_snapshot_sha256), 64)
        self.assertEqual(token.expires_at_unix_ms, 31_000)

    def test_verified_handle_contains_exact_bytes_and_token_is_single_use(self) -> None:
        token = self.issue()
        with self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_001) as lease:
            self.assertEqual(lease.handle.read(), self.payload)
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_002)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_content_mutation_after_issue_fails_closed_and_burns_token(self) -> None:
        token = self.issue()
        (self.root / "fake.pth").write_bytes(b"MUTATED")
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_001)
        self.assertEqual(raised.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)
        with self.assertRaises(GenerationFailure) as reused:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_002)
        self.assertEqual(reused.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_same_bytes_path_substitution_changes_file_identity(self) -> None:
        token = self.issue()
        original = self.root / "fake.pth"
        original.rename(self.root / "old.pth")
        original.write_bytes(self.payload)
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_001)
        self.assertEqual(raised.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)

    def test_hash_mismatch_fails_before_token_issue(self) -> None:
        bad = replace(self.policy, checkpoint_sha256="F" * 64)
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.issue(bad, job_id=self.job_id, approval_confirmed=True)
        self.assertEqual(raised.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)

    def test_hardlink_substitution_is_rejected_where_detectable(self) -> None:
        link = self.root / "linked.pth"
        try:
            os.link(self.root / "fake.pth", link)
        except OSError as exc:
            self.skipTest(f"hardlinks unavailable: {exc}")
        linked_policy = replace(self.policy, relative_checkpoint_path="linked.pth")
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.issue(linked_policy, job_id=self.job_id, approval_confirmed=True)
        self.assertEqual(raised.exception.code, FailureCode.VERIFY_FAILED)

    def test_absolute_traversal_backslash_and_ads_paths_are_rejected(self) -> None:
        for value in ("C:/fake.pth", "../fake.pth", "dir\\fake.pth", "fake.pth:ads", "CON.pth", "dir./fake.pth"):
            with self.assertRaises(GenerationFailure):
                replace(self.policy, relative_checkpoint_path=value)

    def test_expired_token_is_burned(self) -> None:
        token = self.issue()
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=31_001)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_EXPIRED)
        with self.assertRaises(GenerationFailure) as reused:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=31_002)
        self.assertEqual(reused.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_clock_rollback_invalidates_and_burns_token(self) -> None:
        token = self.issue(now=1_000)
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=999)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_EXPIRED)

    def test_two_concurrent_consumers_have_exactly_one_success(self) -> None:
        token = self.issue()

        def consume() -> str:
            try:
                with self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_001):
                    return "success"
            except GenerationFailure as exc:
                return exc.code.value

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _value: consume(), range(2)))
        self.assertEqual(results.count("success"), 1)
        self.assertEqual(results.count(FailureCode.AUTHORIZATION_REUSED.value), 1)

    def test_hardlink_added_after_issue_invalidates_token(self) -> None:
        token = self.issue()
        try:
            os.link(self.root / "fake.pth", self.root / "late-link.pth")
        except OSError as exc:
            self.skipTest(f"hardlinks unavailable: {exc}")
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(token, self.policy, now_unix_ms=1_001)
        self.assertEqual(raised.exception.code, FailureCode.VERIFY_FAILED)

    def test_forged_mac_and_different_policy_are_rejected(self) -> None:
        token = self.issue()
        with self.assertRaises(GenerationFailure) as forged:
            self.broker.consume_for_verified_handle(replace(token, mac_sha256="0" * 64), self.policy)
        self.assertEqual(forged.exception.code, FailureCode.AUTHORIZATION_INVALID)
        different = replace(self.policy, runtime_sha256="E" * 64)
        with self.assertRaises(GenerationFailure) as mismatch:
            self.broker.consume_for_verified_handle(token, different)
        self.assertEqual(mismatch.exception.code, FailureCode.AUTHORIZATION_INVALID)

    def test_authorization_module_contains_no_loader_or_model_framework(self) -> None:
        source = Path("src/vocal_repairer/generation/authorization.py").read_text(encoding="utf-8")
        for forbidden in ("torch.load", "import torch", "safetensors", "onnxruntime", "cuda"):
            self.assertNotIn(forbidden, source.lower())


class NetworkPolicyTests(unittest.TestCase):
    def test_audit_hook_only_remains_partial(self) -> None:
        policy = WindowsWorkerNetworkPolicy(
            NetworkControlStrategy.AUDIT_HOOK_ONLY,
            True, False, True, False, False, True, False,
        )
        self.assertEqual(policy.isolation, NetworkIsolation.PARTIAL)

    def test_combination_requires_observed_deny_ipc_and_rollback(self) -> None:
        partial = WindowsWorkerNetworkPolicy(
            NetworkControlStrategy.COMBINATION,
            True, False, True, True, True, True, False,
        )
        self.assertEqual(partial.isolation, NetworkIsolation.PARTIAL)
        qualified = replace(partial, rollback_verified=True)
        self.assertEqual(qualified.isolation, NetworkIsolation.FULL)

    def test_permanent_global_firewall_rule_is_forbidden(self) -> None:
        with self.assertRaises(GenerationFailure):
            WindowsWorkerNetworkPolicy(
                NetworkControlStrategy.COMBINATION,
                True, True, True, True, True, True, True,
            )


class Phase2A9EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gate = json.loads(
            Path("runtime-profiles/rvc-v2-f0/phase2a9-preload-gate.json").read_text(encoding="utf-8")
        )

    def test_exact_runtime_and_dependency_identity_remain_fail_closed(self) -> None:
        runtime = self.gate["runtime"]
        dependency = self.gate["dependency"]
        self.assertEqual(runtime["source_commit"], "81eed5e8f68b6bed1789f682fe78cdd324495afc")
        self.assertEqual(runtime["python"], "3.12.10")
        self.assertEqual(runtime["torch"], "2.7.1+cu128")
        self.assertEqual(runtime["requested_device"], "cuda:0")
        self.assertEqual(runtime["fallback_policy"], "fail_closed")
        self.assertEqual(dependency["exact_wheel_lock_sha256"], "3054FA2FDA6616CD80E1D9D83B40950749AF086A6641CDDA1130BC22704E9F1A")
        self.assertEqual(runtime["closure"], dependency["closure"])

    def test_unknown_required_checkpoint_metadata_is_not_promoted(self) -> None:
        metadata = self.gate["checkpoint"]["metadata"]
        for field in ("if_f0", "sample_rate", "exact_architecture", "exact_class"):
            self.assertEqual(metadata[field]["status"], "unknown")
            self.assertTrue(metadata[field]["required_for_safe_execution"])
        self.assertEqual(self.gate["checkpoint"]["load_path"], "open_no_approved_regular_file")

    def test_content_encoder_identity_is_exact_but_closure_is_open(self) -> None:
        encoder = self.gate["content_encoder"]
        self.assertTrue(encoder["required"])
        self.assertEqual(encoder["closure"], "open")
        self.assertEqual(encoder["revision"], "e6d0c1a17da07c33557852f9dfa2bd44cc75737d")
        expected = {
            "hubert_base/config.json": (1492, "0346950779DFB7F9316FA74ED846E2B8A22A08EEDFDC5387B73F327CB1A4A7CF"),
            "hubert_base/preprocessor_config.json": (225, "7C1976A680FB7ACC757CD36FB08EEF878FA36C70B4C9D2D595DF9C608BBBBF0E"),
            "hubert_base/pytorch_model.bin": (189206711, "CC8C20F4B90A520757260197A3FF2505705A7ADBD20AD9EEAA4E1A9B38442EF5"),
        }
        self.assertEqual(
            {item["filename"]: (item["size"], item["sha256"]) for item in encoder["assets"]},
            expected,
        )
        self.assertEqual(encoder["expected_contract"]["rvc_v2_feature_dimension"], 768)
        self.assertTrue(encoder["blockers"])

    def test_external_f0_contract_does_not_claim_runtime_consumption(self) -> None:
        f0_path = self.gate["f0_path"]
        self.assertEqual(f0_path["pitch_shape"], "[1,p_len]")
        self.assertEqual(f0_path["pitch_dtype"], "torch.int64")
        self.assertEqual(f0_path["pitchf_dtype"], "torch.float32")
        self.assertFalse(f0_path["hidden_reestimation_after_injection"])
        self.assertEqual(f0_path["raw_cli_external_input"], "unsupported")
        self.assertEqual(f0_path["runtime_local_consumer"], "open_not_implemented")
        self.assertEqual(f0_path["closure"], "open")

    def test_pm_identity_and_model_free_probe_are_separate_from_production(self) -> None:
        pm = self.gate["pm"]
        self.assertEqual(pm["version"], "0.4.7")
        self.assertEqual(pm["wheel_sha256"], "7CFD6941A4E8DD1D8398260F1269A831B84E9F230B03C569993E144A20704F99")
        self.assertEqual(pm["native_module_sha256"], "9A78F932269DFF3B03467EECC46C36C2864BE287A0D2F3D14DB754EF805C9A0A")
        self.assertEqual(pm["parameters"]["time_step_seconds"], 0.01)
        self.assertEqual(pm["model_free_probe"]["status"], "pass")
        self.assertFalse(pm["model_free_probe"]["torch_imported"])
        self.assertFalse(pm["model_free_probe"]["model_loaded"])
        self.assertEqual(pm["production_path_closure"], "open")

    def test_ffmpeg_pair_has_exact_same_build_identity_and_model_free_smoke(self) -> None:
        media = self.gate["ffmpeg"]
        self.assertEqual(media["closure"], "closed_qualified_support_pair")
        self.assertEqual(media["archive"]["sha256"], "089E4169E93B2B3F3ACBFCED3C0704D24276A225641BDDA04D796D28B07A2A38")
        self.assertEqual(media["ffmpeg_executable"]["version"], media["ffprobe_executable"]["version"])
        self.assertEqual(media["ffmpeg_executable"]["sha256"], "6099366F31293CDC6C283EA44FFB32F07E3139CD0CAF6D0DB652A7D064D089CB")
        self.assertEqual(media["ffprobe_executable"]["sha256"], "4C2F730969C9551AEC21C5CA07EB73F63BB0920204C9CD6C9A6E7BE6BE0458D2")
        self.assertEqual(media["placement"], "side_by_side_runtime_local_no_system_path_change")
        self.assertTrue(media["smoke"]["model_free"])
        self.assertEqual(media["smoke"]["status"], "pass")

    def test_authorization_and_network_are_not_overclaimed(self) -> None:
        self.assertEqual(self.gate["authorization"]["closure"], "open")
        self.assertTrue(self.gate["authorization"]["blockers"])
        self.assertEqual(self.gate["network"]["closure"], "partial")
        self.assertTrue(self.gate["network"]["phase2a10_os_enforcement_required"])
        self.assertFalse(self.gate["network"]["permanent_global_firewall_rule_allowed"])

    def test_optional_assets_do_not_hide_required_open_fields(self) -> None:
        optional = self.gate["optional"]
        self.assertEqual(optional["retrieval_index"], "not_required_for_index_rate_zero")
        self.assertEqual(optional["lead_extraction"], "open_optional")
        self.assertTrue(self.gate["required_blockers"])
        self.assertEqual(self.gate["closure"]["bundle_closure"], "open")

    def test_final_gate_is_denied_and_no_prohibited_action_is_claimed(self) -> None:
        approval = self.gate["approval"]
        self.assertIs(approval["checkpoint_loading_permitted"], False)
        self.assertIs(approval["production_approved"], False)
        self.assertEqual(approval["load_authority"], "DENIED")
        self.assertIs(approval["only_user_authorization_remains"], False)
        self.assertTrue(all(value is False for value in self.gate["prohibited_actions_observed"].values()))

    def test_p_len_parity_and_one_frame_without_context_are_explicit(self) -> None:
        odd = RvcFramePlan.create(
            project_sample_rate=48_000,
            render_span=SampleSpan(0, 3 * 480),
            internal_pad_seconds=1,
        )
        even = RvcFramePlan.create(
            project_sample_rate=48_000,
            render_span=SampleSpan(0, 4 * 480),
            internal_pad_seconds=1,
        )
        self.assertEqual(odd.explicit_tail_frames_dropped, 1)
        self.assertEqual(even.explicit_tail_frames_dropped, 2)
        with self.assertRaisesRegex(ValidationError, "too short"):
            RvcFramePlan.create(
                project_sample_rate=48_000,
                render_span=SampleSpan(0, 480),
                internal_pad_seconds=0,
            )

    def test_unknown_required_field_rejects_while_optional_open_does_not_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = b"STATIC QUALIFICATION ASSET"
            (root / "required.bin").write_bytes(payload)
            required = FileArtifactRequirement(
                "required_asset", "required.bin", "https://example.invalid/required.bin",
                "qualification publisher", "required test asset", "MIT", True,
                len(payload), digest(payload), EvidenceStatus.CONFIRMED, ApprovalStatus.APPROVED,
            )
            optional = FileArtifactRequirement(
                "optional_asset", "optional.bin", "https://example.invalid/optional.bin",
                "qualification publisher", "optional test asset", "Unknown", False,
                None, None, EvidenceStatus.UNKNOWN, ApprovalStatus.DENIED,
            )
            verified = AssetIdentityVerifier.verify(
                required,
                ObservedFileIdentity.inspect(required.logical_name, root, required.filename),
            )
            required_closed = BundleAssetPolicy(
                required, RightsStatus.SUFFICIENT_PERSONAL_LOCAL, CompatibilityStatus.CONFIRMED,
            )
            optional_open = BundleAssetPolicy(
                optional, RightsStatus.UNKNOWN, CompatibilityStatus.UNKNOWN, optional_enhancement=True,
            )
            closed = ModelBundlePreloadVerifier.evaluate(
                (required_closed, optional_open),
                {required.logical_name: verified},
                checkpoint_metadata_complete=True,
                external_f0_consumption_supported=True,
                control_artifact_contract_closed=True,
            )
            self.assertEqual(closed.closure_state, ClosureState.CLOSED)
            self.assertEqual(closed.checkpoint_loading_permitted, PreloadPermission.PENDING_USER_APPROVAL)

            required_unknown = replace(required_closed, compatibility_status=CompatibilityStatus.UNKNOWN)
            opened = ModelBundlePreloadVerifier.evaluate(
                (required_unknown, optional_open),
                {required.logical_name: verified},
                checkpoint_metadata_complete=True,
                external_f0_consumption_supported=True,
                control_artifact_contract_closed=True,
            )
            self.assertEqual(opened.closure_state, ClosureState.OPEN)
            self.assertEqual(opened.checkpoint_loading_permitted, PreloadPermission.FALSE)
            self.assertIn("required_asset_compatibility_open:required_asset", opened.blockers)


if __name__ == "__main__":
    unittest.main()
