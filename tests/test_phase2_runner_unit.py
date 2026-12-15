from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import tempfile
import unittest
from pathlib import Path

from vocal_repairer.adapters import (
    AdapterOutputPurpose,
    AdapterResult,
    TimeMap,
    TimeMapKnot,
    validate_candidate_handoff,
)
from vocal_repairer.audio import decode_pcm16_wav, encode_pcm16_wav, slice_audio
from vocal_repairer.generation import (
    AssetExecutionManifest,
    ArtifactRecord,
    BundleApprovalScope,
    DevicePolicy,
    ExecutionEnvelope,
    ExecutionManifest,
    FailureCode,
    GenerationFailure,
    GenerationFailureRecord,
    JobStatus,
    LoadAuthority,
    RunnerStage,
    StagingManifest,
)

from tests.phase2_test_support import make_phase2_environment


class Phase2RunnerUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_job_validation_and_render_crop_are_sample_exact(self) -> None:
        environment = make_phase2_environment(self.root)
        job = environment.job
        self.assertEqual(job.guide_crop_span.start_sample, 800)
        self.assertEqual(job.guide_crop_span.end_sample, 1_800)
        self.assertEqual(job.guide_crop_span.length, job.request.spans.render_span.length)
        with self.assertRaises(GenerationFailure) as raised:
            replace(job, guide_wav=b"not a frozen Guide")
        self.assertEqual(raised.exception.code, FailureCode.INVALID_REQUEST)

    def test_staging_launch_and_execution_manifests_round_trip(self) -> None:
        environment = make_phase2_environment(self.root)
        job = environment.job
        source = decode_pcm16_wav(job.guide_wav)
        staged_payload = encode_pcm16_wav(slice_audio(source, job.guide_crop_span))
        staged = StagingManifest(
            schema_version="staging-manifest/1.0",
            project_sample_rate=job.request.canonical_sample_rate,
            project_render_span=job.request.spans.render_span,
            source_artifact_id=job.guide_source_artifact_id,
            source_sha256=job.guide_sha256,
            source_sample_count=source.frame_count,
            source_time_map_sha256="E" * 64,
            mapped_source_span=job.guide_crop_span,
            staged_artifact=ArtifactRecord(
                "content_audio",
                "input/content.wav",
                sha256(staged_payload).hexdigest().upper(),
                len(staged_payload),
                48_000,
                1,
                1_000,
            ),
        )
        assets = AssetExecutionManifest(
            "asset-execution-manifest/1.0",
            job.model_bundle.bundle_id,
            job.model_bundle.descriptor_sha256,
            job.model_bundle.runtime_profile_sha256,
            job.bundle_approval.sha256(),
            "declaration_only_no_asset_access",
            job.model_bundle.asset_hashes,
        )
        manifest = ExecutionManifest.from_job(
            job,
            staging_manifest=staged,
            asset_execution_manifest=assets,
        ).transition(JobStatus.PREPARED)
        self.assertEqual(ExecutionManifest.from_json_bytes(manifest.canonical_bytes()), manifest)
        schema = json.loads(
            (Path(__file__).parents[1] / "schemas/execution-manifest.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(set(schema["required"]), set(manifest.to_dict()))
        envelope = ExecutionEnvelope(
            "phase2-execution/1.0",
            job.job_id,
            job.generation_spec_sha256,
            job.request_manifest_sha256,
            staged.sha256(),
            assets.sha256(),
            manifest.sha256(),
            "fake.v1",
            "1.0.0",
        )
        self.assertEqual(ExecutionEnvelope.from_json_bytes(envelope.canonical_bytes()), envelope)

    def test_bundle_identity_is_separate_and_phase2a4_approval_is_fixed_denied(self) -> None:
        environment = make_phase2_environment(self.root)
        bundle_dict = environment.job.model_bundle.to_dict()
        self.assertNotIn("load_authority", bundle_dict)
        self.assertNotIn("production_approved", bundle_dict)
        changed_identity = replace(
            environment.job,
            job_id="job_" + "f" * 32,
            created_at="2099-01-01T00:00:00Z",
        )
        self.assertEqual(environment.job.candidate_basis_sha256, changed_identity.candidate_basis_sha256)
        rejected_approval = replace(
            environment.job.bundle_approval,
            load_authority=LoadAuthority.APPROVED,
            production_approved=True,
        )
        with self.assertRaises(GenerationFailure) as raised:
            replace(environment.job, bundle_approval=rejected_approval)
        self.assertEqual(raised.exception.code, FailureCode.BUNDLE_NOT_APPROVED)

    def test_device_policy_forbids_network_discovery_and_every_fallback(self) -> None:
        self.assertEqual(DevicePolicy("cuda:0").fallback_devices, ())
        for values in (
            {"requested_device": "cuda:0", "allow_fallback": True},
            {"requested_device": "cuda:0", "fallback_devices": ("cuda:1",)},
            {"requested_device": "cpu"},
            {"requested_device": "cuda:0", "network_access": "allow"},
            {"requested_device": "cuda:0", "auto_download": True},
        ):
            with self.subTest(values=values), self.assertRaises(GenerationFailure):
                DevicePolicy(**values)

    def test_typed_failure_contract_contains_every_required_failure(self) -> None:
        required = {
            "BUNDLE_NOT_APPROVED",
            "RUNTIME_NOT_READY",
            "DEVICE_UNAVAILABLE",
            "INVALID_REQUEST",
            "INVALID_SPAN",
            "INPUT_ARTIFACT_MISSING",
            "ASSET_MISSING",
            "OUTPUT_ARTIFACT_INVALID",
            "RUNNER_TIMEOUT",
            "RUNNER_CRASH",
            "VERIFY_FAILED",
            "PUBLISH_FAILED",
            "MODEL_LOADING_BLOCKED",
        }
        self.assertTrue(required.issubset({item.value for item in FailureCode}))
        failure = GenerationFailureRecord(
            FailureCode.DEVICE_UNAVAILABLE,
            RunnerStage.PREFLIGHT,
            "requested CUDA device unavailable",
            details=(("requested_device", "cuda:0"),),
        )
        self.assertEqual(GenerationFailureRecord.from_dict(failure.to_dict()), failure)

    def test_candidate_sink_rejects_output_without_host_verified_record(self) -> None:
        environment = make_phase2_environment(self.root)
        job = environment.job
        source = decode_pcm16_wav(job.guide_wav)
        payload = encode_pcm16_wav(slice_audio(source, job.guide_crop_span))
        render = job.request.spans.render_span
        result = AdapterResult(
            request_id=job.request.request_id,
            project_id=job.request.project_id,
            repair_revision_id=job.request.repair_revision_id,
            request_manifest_sha256=job.request_manifest_sha256,
            adapter_id=job.request.adapter_id,
            adapter_descriptor_sha256=job.request.adapter_descriptor_sha256,
            runtime_manifest_sha256=job.request.runtime_manifest_sha256,
            output_artifact_hash=sha256(payload).hexdigest().upper(),
            output_purpose=AdapterOutputPurpose.DIRECT_CANDIDATE,
            route=job.request.route,
            time_map=TimeMap((TimeMapKnot(render.start_sample, 0), TimeMapKnot(render.end_sample, render.length))),
            provenance_json="{}",
            effective_parameters_json=job.request.parameters_json,
            effective_seed=job.request.seed,
        )
        verified = validate_candidate_handoff(job.request, result, payload)
        with self.assertRaises(GenerationFailure) as raised:
            environment.sink.accept_adapter_output(job.request, result, verified)
        self.assertEqual(raised.exception.code, FailureCode.PUBLISH_FAILED)


if __name__ == "__main__":
    unittest.main()
