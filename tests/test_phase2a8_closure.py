from __future__ import annotations

import contextlib
import io
import json
import math
import struct
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from vocal_repairer.audio import encode_pcm16_wav, sine_fixture
from vocal_repairer.domain import SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.generation.bundle_preload import (
    ApprovedAssetResolver,
    BundleAssetPolicy,
    CompatibilityStatus,
    MetricEvidenceKind,
    ModelBundlePreloadVerifier,
    NetworkEnforcementEvidence,
    NetworkIsolation,
    ResourceMetricEvidence,
    RightsStatus,
)
from vocal_repairer.generation.contracts import FailureCode, GenerationFailure, LoadAuthority
from vocal_repairer.generation.external_f0 import (
    EXTERNAL_F0_REQUEST_SCHEMA,
    DeniedExternalF0Entrypoint,
    ExternalF0ArtifactPaths,
    ExternalF0InputVerifier,
    ExternalF0Request,
    main as external_f0_main,
    parse_external_f0_manifest,
)
from vocal_repairer.generation.qualification import (
    ApprovalStatus,
    EvidenceStatus,
    FileArtifactRequirement,
)
from vocal_repairer.guide_pipeline.artifacts import OriginalControlArtifactSet
from vocal_repairer.guide_pipeline.control_runtime import (
    ControlArtifactPayloadSet,
    DeterministicPcmControlExtractor,
)


def digest(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


class ControlRuntimeTests(unittest.TestCase):
    def extract(self, sample_rate: int = 48_000, seconds: float = 0.203):
        audio = sine_fixture(sample_rate=sample_rate, seconds=seconds, frequency_hz=440.0)
        span = SampleSpan(12_345, 12_345 + audio.frame_count)
        payloads = DeterministicPcmControlExtractor().extract(
            audio,
            render_span=span,
            source_artifact_id="synthetic_440",
        )
        return audio, span, payloads

    def test_deterministic_at_both_project_rates(self) -> None:
        for sample_rate in (44_100, 48_000):
            audio, span, first = self.extract(sample_rate)
            second = DeterministicPcmControlExtractor().extract(
                audio, render_span=span, source_artifact_id="synthetic_440"
            )
            self.assertEqual(first.f0_payload, second.f0_payload)
            self.assertEqual(first.vuv_payload, second.vuv_payload)
            self.assertEqual(first.rms_payload, second.rms_payload)
            self.assertEqual(first.artifacts.sha256(), second.artifacts.sha256())

    def test_non_aligned_final_frame_uses_minimal_grid(self) -> None:
        _audio, span, payloads = self.extract(seconds=0.203)
        reference = payloads.artifacts.f0.reference
        self.assertEqual(reference.frame_count, math.ceil(span.length / reference.hop_length_samples))

    def test_silence_is_explicit_unvoiced_data_not_missing(self) -> None:
        audio = sine_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=440, amplitude=0)
        payloads = DeterministicPcmControlExtractor().extract(
            audio, render_span=SampleSpan(0, audio.frame_count), source_artifact_id="silence"
        )
        frames = payloads.verified_frames()
        self.assertEqual(set(frames.f0_hz), {0.0})
        self.assertEqual(set(frames.vuv), {0})
        self.assertEqual(set(frames.rms_linear), {0.0})
        self.assertEqual(payloads.artifacts.f0.missing_frame_policy.value, "fail")

    def test_payload_hash_mismatch_fails_closed(self) -> None:
        _audio, _span, payloads = self.extract()
        with self.assertRaisesRegex(ValidationError, "identity"):
            replace(payloads, f0_payload=payloads.f0_payload[:-1] + b"X").verified_frames()

    def test_nan_f0_fails_even_with_matching_hash(self) -> None:
        _audio, _span, payloads = self.extract()
        malformed = struct.pack("<f", float("nan")) + payloads.f0_payload[4:]
        reference = replace(
            payloads.artifacts.f0.reference,
            sha256_digest=digest(malformed),
        )
        envelope = replace(payloads.artifacts.f0, reference=reference)
        artifacts = OriginalControlArtifactSet(envelope, payloads.artifacts.vuv, payloads.artifacts.rms)
        with self.assertRaisesRegex(ValidationError, "NaN"):
            ControlArtifactPayloadSet(artifacts, malformed, payloads.vuv_payload, payloads.rms_payload).verified_frames()

    def test_non_binary_vuv_fails_even_with_matching_hash(self) -> None:
        _audio, _span, payloads = self.extract()
        malformed = b"\x02" + payloads.vuv_payload[1:]
        reference = replace(payloads.artifacts.vuv.reference, sha256_digest=digest(malformed))
        envelope = replace(payloads.artifacts.vuv, reference=reference)
        artifacts = OriginalControlArtifactSet(payloads.artifacts.f0, envelope, payloads.artifacts.rms)
        with self.assertRaisesRegex(ValidationError, "VUV"):
            ControlArtifactPayloadSet(artifacts, payloads.f0_payload, malformed, payloads.rms_payload).verified_frames()

    def test_sample_mapping_rejects_outside_half_open_span(self) -> None:
        _audio, span, payloads = self.extract()
        payloads.values_at_sample(span.start_sample)
        payloads.values_at_sample(span.end_sample - 1)
        for value in (span.start_sample - 1, span.end_sample):
            with self.assertRaisesRegex(ValidationError, "outside"):
                payloads.values_at_sample(value)

    def test_extractor_rejects_stereo_and_length_mismatch(self) -> None:
        stereo = sine_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=220, channels=2)
        with self.assertRaisesRegex(ValidationError, "mono"):
            DeterministicPcmControlExtractor().extract(
                stereo, render_span=SampleSpan(0, stereo.frame_count), source_artifact_id="stereo"
            )
        mono = sine_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=220)
        with self.assertRaisesRegex(ValidationError, "length"):
            DeterministicPcmControlExtractor().extract(
                mono, render_span=SampleSpan(0, mono.frame_count + 1), source_artifact_id="wrong"
            )


class ExternalF0ContractTests(unittest.TestCase):
    def build(self, root: Path):
        audio = sine_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=220)
        span = SampleSpan(1000, 1000 + audio.frame_count)
        controls = DeterministicPcmControlExtractor().extract(
            audio, render_span=span, source_artifact_id="guide_crop"
        )
        paths = ExternalF0ArtifactPaths(
            "input/content.wav", "input/original-f0.f32le", "input/original-vuv.u8",
            "input/original-rms.f32le", "staging/candidate.wav",
        )
        (root / "input").mkdir()
        (root / "staging").mkdir()
        guide = encode_pcm16_wav(audio)
        (root / paths.guide_wav).write_bytes(guide)
        (root / paths.f0).write_bytes(controls.f0_payload)
        (root / paths.vuv).write_bytes(controls.vuv_payload)
        (root / paths.rms).write_bytes(controls.rms_payload)
        request = ExternalF0Request(
            schema_version=EXTERNAL_F0_REQUEST_SCHEMA,
            request_id="request_phase2a8",
            bundle_id="tsukuyomi-rvc-v1-normal1",
            bundle_descriptor_sha256="A" * 64,
            guide_audio_sha256=digest(guide),
            control_source_audio_sha256=controls.artifacts.f0.reference.source_audio_sha256,
            sample_rate=48_000,
            render_span=span,
            control_artifacts=controls.artifacts,
            paths=paths,
        )
        return request

    def test_exact_entrypoint_arguments_contain_no_model_path(self) -> None:
        args = DeniedExternalF0Entrypoint.invocation_arguments("input/external-f0-request.json")
        self.assertEqual(args, ("-m", "vocal_repairer.generation.external_f0", "--request-manifest", "input/external-f0-request.json"))
        self.assertNotIn("checkpoint", " ".join(args).lower())

    def test_path_traversal_absolute_backslash_and_ads_rejected(self) -> None:
        bad = ("../x.json", "/tmp/x.json", "input\\x.json", "input/x:ads.json")
        for value in bad:
            with self.assertRaises(ValidationError):
                DeniedExternalF0Entrypoint.invocation_arguments(value)

    def test_real_input_validation_then_model_load_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self.build(root)
            verified = ExternalF0InputVerifier.verify(request, root)
            self.assertEqual(verified.guide_path.name, "content.wav")
            self.assertEqual(verified.tensor_plan.continuous_shape[0], 1)
            with self.assertRaises(GenerationFailure) as raised:
                DeniedExternalF0Entrypoint.preflight(request, root)
            self.assertEqual(raised.exception.code, FailureCode.MODEL_LOADING_BLOCKED)

    def test_guide_hash_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self.build(root)
            (root / request.paths.guide_wav).write_bytes(b"not wav")
            with self.assertRaisesRegex(ValidationError, "hash"):
                ExternalF0InputVerifier.verify(request, root)

    def test_control_payload_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self.build(root)
            (root / request.paths.vuv).write_bytes(b"\x00")
            with self.assertRaisesRegex(ValidationError, "identity"):
                ExternalF0InputVerifier.verify(request, root)

    def test_existing_output_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self.build(root)
            (root / request.paths.output_wav).write_bytes(b"x")
            with self.assertRaisesRegex(ValidationError, "pre-exist"):
                ExternalF0InputVerifier.verify(request, root)

    def test_request_rejects_fallback_network_and_approval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = self.build(Path(directory).resolve())
            for changes in (
                {"requested_device": "cpu"}, {"network_allowed": True},
                {"auto_download_allowed": True}, {"load_authority": LoadAuthority.APPROVED},
                {"index_rate": 0.5},
            ):
                with self.assertRaises(ValidationError):
                    replace(request, **changes)

    def test_cli_contract_blocks_without_reading_manifest(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = external_f0_main(["--request-manifest", "input/request.json"])
        self.assertEqual(result, 3)
        self.assertIn('"checkpoint_loaded": false', output.getvalue())
        self.assertIn("MODEL_LOADING_BLOCKED", output.getvalue())

    def test_canonical_manifest_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = self.build(Path(directory).resolve())
            parsed = parse_external_f0_manifest(request.canonical_bytes())
            self.assertEqual(parsed.to_dict(), request.to_dict())

    def test_noncanonical_duplicate_and_unknown_manifest_fields_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = self.build(Path(directory).resolve())
            with self.assertRaises(ValidationError):
                parse_external_f0_manifest(request.canonical_bytes() + b"\n")
            value = request.to_dict()
            value["unexpected"] = True
            with self.assertRaises(ValidationError):
                parse_external_f0_manifest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
            with self.assertRaises(GenerationFailure):
                parse_external_f0_manifest(b'{"schema_version":"x","schema_version":"y"}')

    def test_validation_module_has_no_model_or_network_imports(self) -> None:
        source = Path("src/vocal_repairer/generation/external_f0.py").read_text(encoding="utf-8")
        for forbidden in ("torch.load", "import torch", "import socket", "import requests", "urllib.request"):
            self.assertNotIn(forbidden, source)


class EvidenceTypingTests(unittest.TestCase):
    def test_observed_estimated_unknown_are_disjoint(self) -> None:
        ResourceMetricEvidence("gpu_free_vram", MetricEvidenceKind.OBSERVED, 10.0, "bytes", "no-load nvidia-smi", "A" * 64, None)
        ResourceMetricEvidence("model_peak_vram", MetricEvidenceKind.ESTIMATED, 8.0, "bytes", None, None, "architecture estimate")
        ResourceMetricEvidence("model_latency", MetricEvidenceKind.UNKNOWN, None, "milliseconds", None, None, None)

    def test_no_load_cannot_be_observed_model_peak(self) -> None:
        with self.assertRaises(GenerationFailure):
            ResourceMetricEvidence("model_peak_vram", MetricEvidenceKind.OBSERVED, 8.0, "bytes", "no-load probe", "A" * 64, None)

    def test_unknown_cannot_smuggle_a_value(self) -> None:
        with self.assertRaises(GenerationFailure):
            ResourceMetricEvidence("model_latency", MetricEvidenceKind.UNKNOWN, 1.0, "milliseconds", None, None, None)

    def test_nonfinite_metric_is_rejected(self) -> None:
        for kind, method, evidence, assumptions in (
            (MetricEvidenceKind.OBSERVED, "probe", "A" * 64, None),
            (MetricEvidenceKind.ESTIMATED, None, None, "estimate"),
        ):
            with self.assertRaises(GenerationFailure):
                ResourceMetricEvidence("model_latency", kind, float("nan"), "milliseconds", method, evidence, assumptions)

    def test_full_network_claim_requires_all_evidence(self) -> None:
        with self.assertRaises(GenerationFailure):
            NetworkEnforcementEvidence(NetworkIsolation.FULL, True, False, True)
        NetworkEnforcementEvidence(NetworkIsolation.PARTIAL, False, False, False)

    def test_resolver_observes_files_and_optional_absence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = b"required asset"
            (root / "required.bin").write_bytes(payload)
            required = FileArtifactRequirement(
                "required", "required.bin", "https://example.invalid/required.bin", "publisher", "test", "MIT",
                True, len(payload), digest(payload), EvidenceStatus.CONFIRMED, ApprovalStatus.DENIED,
            )
            optional = FileArtifactRequirement(
                "optional", "optional.bin", "https://example.invalid/optional.bin", "publisher", "test", "Unknown",
                False, None, None, EvidenceStatus.UNKNOWN, ApprovalStatus.DENIED,
            )
            policies = (
                BundleAssetPolicy(required, RightsStatus.SUFFICIENT_PERSONAL_LOCAL, CompatibilityStatus.CONFIRMED),
                BundleAssetPolicy(optional, RightsStatus.UNKNOWN, CompatibilityStatus.UNKNOWN, optional_enhancement=True),
            )
            resolver = ApprovedAssetResolver("bundle.phase2a8", root, policies)
            observed = resolver.observe_all()
            self.assertEqual(set(observed.as_mapping()), {"required"})

    def test_partial_network_forces_observed_gate_open(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = b"asset"
            (root / "asset.bin").write_bytes(payload)
            requirement = FileArtifactRequirement(
                "asset", "asset.bin", "https://example.invalid/asset.bin", "publisher", "test", "MIT",
                True, len(payload), digest(payload), EvidenceStatus.CONFIRMED, ApprovalStatus.PENDING_USER_APPROVAL,
            )
            policies = (BundleAssetPolicy(requirement, RightsStatus.SUFFICIENT_PERSONAL_LOCAL, CompatibilityStatus.CONFIRMED),)
            resolver = ApprovedAssetResolver("bundle.phase2a8", root, policies)
            decision = ModelBundlePreloadVerifier.evaluate_observed(
                policies, resolver, NetworkEnforcementEvidence(NetworkIsolation.PARTIAL, False, False, False),
                checkpoint_metadata_complete=True,
                external_f0_consumption_supported=True,
                control_artifact_contract_closed=True,
            )
            self.assertEqual(decision.checkpoint_loading_permitted.value, "false")
            self.assertIn("os_network_isolation_open", decision.blockers)


class StaticQualificationDescriptorTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path("runtime-profiles/rvc-v2-f0")
        self.assets = json.loads((root / "phase2a8-asset-qualification.json").read_text(encoding="utf-8"))
        self.closure = json.loads((root / "phase2a8-closure.json").read_text(encoding="utf-8"))
        self.fixture = json.loads((root / "easy-real-fixture-requirement.json").read_text(encoding="utf-8"))
        self.fixture_schema = json.loads(Path("schemas/real-repair-fixture.schema.json").read_text(encoding="utf-8"))

    def test_content_encoder_exact_set_remains_open_and_unloaded(self) -> None:
        encoder = self.assets["content_encoder"]
        self.assertTrue(encoder["required"])
        self.assertEqual(encoder["closure"], "open")
        self.assertEqual(len(encoder["files"]), 3)
        for item in encoder["files"]:
            self.assertEqual(len(item["sha256"]), 64)
            int(item["sha256"], 16)
        self.assertFalse(self.assets["downloaded"])
        self.assertFalse(self.assets["loaded"])

    def test_ffmpeg_mismatch_and_unacquired_candidate_are_explicit(self) -> None:
        media = self.assets["media_tools"]
        self.assertFalse(media["existing_pair_matches"])
        self.assertEqual(media["closure"], "open")
        self.assertFalse(media["candidate_archive"]["acquired"])
        self.assertEqual(len(media["candidate_archive"]["sha256"]), 64)

    def test_lead_assets_are_optional_and_cannot_close_base(self) -> None:
        lead = self.assets["lead_extraction"]
        self.assertFalse(lead["required"])
        self.assertEqual(lead["closure"], "open_optional")
        self.assertTrue(any(item["sha256"] is None for item in lead["assets"]))

    def test_real_fixture_contract_does_not_invent_audio(self) -> None:
        required = set(self.fixture_schema["required"])
        self.assertTrue(required.issubset(self.fixture))
        self.assertFalse(self.fixture["audio_present"])
        self.assertEqual(self.fixture["execution_status"], "open_missing_audio")
        for role in ("original_vocal", "current_cover", "corrected_guide"):
            self.assertIsNone(self.fixture[role]["sha256"])
            self.assertIsNone(self.fixture[role]["sample_rate"])
            self.assertFalse(self.fixture[role]["public_distribution_permitted"])

    def test_machine_gate_is_denied_and_not_approval_only(self) -> None:
        self.assertFalse(self.closure["checkpoint_loading_permitted"])
        self.assertFalse(self.closure["production_approved"])
        self.assertEqual(self.closure["load_authority"], "DENIED")
        self.assertFalse(self.closure["only_user_authorization_remains"])


if __name__ == "__main__":
    unittest.main()
