from __future__ import annotations

from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import AdapterUnavailableError, ValidationError
from vocal_repairer.generation import JobStatus
from vocal_repairer.guide_pipeline.adapters import (
    AdapterMappingContext,
    GuideControlKind,
    RvcV2F0GuideAdapter,
    SeedVcGuideAdapter,
)
from vocal_repairer.guide_pipeline.contracts import (
    AudioArtifactReference,
    AudioRole,
    ControlArtifactReference,
    ControlDataFormat,
    ControlInterpolation,
    ControlRole,
    GuideAudioRepairRequest,
    SingerModelReference,
)

from tests.guide_pipeline_test_support import (
    MODEL_DESCRIPTOR_HASH,
    MODEL_HASH,
    RUNTIME_HASH,
    make_guide_request,
)
from tests.phase2_test_support import make_phase2_environment
from tests.helpers import source_tree_worker_imports


class GuidePipelineAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(source_tree_worker_imports())

    def test_rvc_maps_corrected_guide_and_base_to_existing_adapter_v1(self) -> None:
        request = make_guide_request()
        adapter = RvcV2F0GuideAdapter()
        context = mapping_context(project_sample_count=48_000)
        plan = adapter.prepare(request, GuideControlKind.CORRECTED_GUIDE_POSITIVE)
        mapped = adapter.to_voice_conversion_request(request, context)
        self.assertEqual(plan.content_expectation, "corrected_guide_content_preserved")
        self.assertFalse(plan.external_f0_consumed_by_backend)
        self.assertIn(("current_cover", request.candidate_base_audio.sha256_digest), mapped.input_artifact_hashes)
        self.assertEqual(mapped.content_source_artifact_hash, request.guide_audio.sha256_digest)
        self.assertEqual(mapped.content_time_map.knots[0].artifact_sample, request.guide_audio_span.start_sample)
        self.assertEqual(mapped.content_time_map.knots[-1].artifact_sample, request.guide_audio_span.end_sample)
        parameters = json.loads(mapped.parameters_json)
        self.assertFalse(parameters["external_f0_consumed"])
        self.assertEqual(parameters["f0_consumption_status"], "unverified")
        self.assertNotIn("generation_config", parameters)
        self.assertNotIn("target_text", json.dumps(parameters, ensure_ascii=False))
        self.assertEqual(parameters["rvc_runtime_parameters"], {})
        with self.assertRaises(ValidationError):
            adapter.to_voice_conversion_request(
                request,
                replace(context, model_bundle_descriptor_sha256="0" * 64),
            )
        with self.assertRaises(ValidationError):
            adapter.to_voice_conversion_request(
                request,
                replace(context, model_bundle_hashes=(("auxiliary.asset", MODEL_HASH),)),
            )

    def test_negative_control_uses_corrupted_source_and_does_not_expect_phoneme_edit(self) -> None:
        request = make_guide_request()
        adapter = RvcV2F0GuideAdapter()
        context = mapping_context(
            project_sample_count=48_000,
            control_kind=GuideControlKind.CORRUPTED_SOURCE_NEGATIVE,
        )
        plan = adapter.prepare(request, context.control_kind)
        self.assertEqual(plan.content_expectation, "phoneme_change_not_expected")
        self.assertEqual(plan.content_audio_sha256, request.corrupted_source_audio.sha256_digest)
        self.assertFalse(plan.candidate_publish_compatible)
        self.assertFalse(plan.adoption_eligible)
        with self.assertRaises(AdapterUnavailableError):
            adapter.to_voice_conversion_request(request, context)
        positive = adapter.prepare(request, GuideControlKind.CORRECTED_GUIDE_POSITIVE)
        self.assertEqual(positive.control_pair_id, plan.control_pair_id)
        self.assertNotEqual(positive.content_audio_sha256, plan.content_audio_sha256)
        self.assertTrue(positive.candidate_publish_compatible)

    def test_seed_vc_accepts_same_contract_but_remains_contract_only(self) -> None:
        request = make_guide_request(
            backend="seed_vc_challenger",
            use_reference=True,
        )
        adapter = SeedVcGuideAdapter()
        plan = adapter.prepare(request, GuideControlKind.CORRECTED_GUIDE_POSITIVE)
        self.assertEqual(plan.target_timbre_kind, "timbre_reference")
        self.assertFalse(plan.production_approved)
        with self.assertRaises(AdapterUnavailableError):
            adapter.to_voice_conversion_request(request, mapping_context(project_sample_count=48_000))

    def test_original_vocal_guide_mapping_runs_through_fake_generation_and_candidate_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = make_phase2_environment(Path(temporary))
            project = environment.store.get_project(environment.project_id)
            repair = next(item for item in project["repairs"] if item["repair_id"] == environment.repair_id)
            spans = RepairSpans.from_dict(repair["spans"])
            guide_id = repair["guide_source"]["resolved_audio_artifact_id"]
            guide_record = project["artifacts"][guide_id]
            base_id = repair["base_current_cover_artifact_id"]
            base_record = project["artifacts"][base_id]
            guide_request = project_bound_guide_request(
                environment.job.job_id,
                environment.project_id,
                environment.repair_id,
                spans,
                guide_id,
                guide_record,
                base_id,
                base_record,
                environment.job.request.target_model_hash,
                environment.job.model_bundle.bundle_id,
                environment.job.model_bundle.descriptor_sha256,
            )
            mapped = RvcV2F0GuideAdapter().to_voice_conversion_request(
                guide_request,
                AdapterMappingContext(
                    request_id=environment.job.request.request_id,
                    repair_revision_id=environment.job.request.repair_revision_id,
                    project_sample_count=environment.job.request.project_sample_count,
                    runtime_manifest_sha256=environment.job.request.runtime_manifest_sha256,
                    adapter_id=environment.job.request.adapter_id,
                    adapter_descriptor_sha256=environment.job.request.adapter_descriptor_sha256,
                    model_bundle_id=environment.job.model_bundle.bundle_id,
                    model_bundle_descriptor_sha256=environment.job.model_bundle.descriptor_sha256,
                    model_bundle_hashes=environment.job.request.model_bundle_hashes,
                    timeout_seconds=environment.job.request.timeout_seconds,
                ),
            )
            outcome = environment.service.run(replace(environment.job, request=mapped))
            self.assertEqual(outcome.status, JobStatus.PUBLISHED)
            candidate = environment.store.get_project(environment.project_id)["candidates"][0]
            self.assertEqual(candidate["guide_source_artifact_id"], guide_id)
            self.assertFalse(candidate["producer"]["checkpoint_loading_permitted"])


def mapping_context(
    *,
    project_sample_count: int,
    control_kind: GuideControlKind = GuideControlKind.CORRECTED_GUIDE_POSITIVE,
) -> AdapterMappingContext:
    return AdapterMappingContext(
        request_id="request_guide_contract",
        repair_revision_id="9" * 64,
        project_sample_count=project_sample_count,
        runtime_manifest_sha256=RUNTIME_HASH,
        adapter_id="rvc.guide.contract",
        adapter_descriptor_sha256="8" * 64,
        model_bundle_id="tsukuyomi_rvc_v1",
        model_bundle_descriptor_sha256=MODEL_DESCRIPTOR_HASH,
        model_bundle_hashes=(("generator.checkpoint", MODEL_HASH),),
        control_kind=control_kind,
    )


def project_bound_guide_request(
    job_id: str,
    project_id: str,
    repair_id: str,
    spans: RepairSpans,
    guide_id: str,
    guide_record: dict,
    base_id: str,
    base_record: dict,
    target_model_hash: str,
    target_bundle_id: str = "tsukuyomi_rvc_v1_normal_1",
    target_bundle_descriptor_sha256: str = "D" * 64,
) -> GuideAudioRepairRequest:
    guide = AudioArtifactReference(
        guide_id,
        guide_record["blob_sha256"],
        AudioRole.CORRECTED_GUIDE_CONTENT,
        guide_record["audio"]["sample_rate"],
        guide_record["audio"]["channels"],
        guide_record["audio"]["sample_count"],
        pcm16_wav_byte_size(guide_record),
    )
    base = AudioArtifactReference(
        base_id,
        base_record["blob_sha256"],
        AudioRole.CANDIDATE_BASE_CURRENT_COVER,
        base_record["audio"]["sample_rate"],
        base_record["audio"]["channels"],
        base_record["audio"]["sample_count"],
        pcm16_wav_byte_size(base_record),
    )
    original = replace(base, role=AudioRole.ORIGINAL_PERFORMANCE)
    corrupted_source = replace(base, role=AudioRole.CORRUPTED_SOURCE_CONTENT)
    frame_count = (spans.render_span.length + 479) // 480
    controls = tuple(
        ControlArtifactReference(
            artifact_id=f"control_{role.value}",
            sha256_digest=digest * 64,
            source_audio_sha256=original.sha256_digest,
            role=role,
            data_format={
                ControlRole.ORIGINAL_F0: ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED,
                ControlRole.ORIGINAL_VUV: ControlDataFormat.U8_BINARY_ZERO_UNVOICED,
                ControlRole.ORIGINAL_RMS_ENVELOPE: ControlDataFormat.F32_LE_LINEAR_RMS,
            }[role],
            interpolation=(
                ControlInterpolation.STEP
                if role == ControlRole.ORIGINAL_VUV
                else ControlInterpolation.LINEAR
            ),
            covered_span=spans.render_span,
            frame_origin_sample=spans.render_span.start_sample,
            frame_count=frame_count,
            hop_length_samples=480,
            window_length_samples=1_024,
            byte_size=frame_count * (1 if role == ControlRole.ORIGINAL_VUV else 4),
        )
        for role, digest in (
            (ControlRole.ORIGINAL_F0, "D"),
            (ControlRole.ORIGINAL_VUV, "E"),
            (ControlRole.ORIGINAL_RMS_ENVELOPE, "F"),
        )
    )
    model = SingerModelReference(
        "tsukuyomi_normal_1",
        target_bundle_id,
        target_bundle_descriptor_sha256,
        target_model_hash,
    )
    checksums = GuideAudioRepairRequest.checksum_bindings(
        candidate_base_audio=base,
        original_audio=original,
        guide_audio=guide,
        corrupted_source_audio=corrupted_source,
        original_f0=controls[0],
        original_vuv=controls[1],
        original_rms=controls[2],
        target_singer_model=model,
    )
    return GuideAudioRepairRequest(
        schema_version="vocal-repairer.guide-audio-repair-request/1.0",
        job_id=job_id,
        project_id=project_id,
        repair_region_id=repair_id,
        control_pair_id="control_pair_project_fixture",
        canonical_sample_rate=guide.sample_rate,
        spans=spans,
        candidate_base_audio=base,
        original_audio=original,
        original_audio_span=spans.render_span,
        guide_audio=guide,
        guide_audio_span=spans.render_span,
        corrupted_source_audio=corrupted_source,
        corrupted_source_audio_span=spans.render_span,
        original_f0=controls[0],
        original_vuv=controls[1],
        original_rms=controls[2],
        target_singer_reference=None,
        target_singer_model=model,
        backend="rvc_v2_f0",
        seed=7,
        generation_config_json='{"target_text":"いーいー"}',
        provenance_json='{"fixture":"synthetic_contract_only"}',
        checksums=checksums,
    )


def pcm16_wav_byte_size(artifact: dict) -> int:
    """Return the deterministic Phase 1 encoder size for a PCM16 WAV artifact."""

    audio = artifact["audio"]
    return 44 + audio["sample_count"] * audio["channels"] * audio["sample_width_bytes"]


if __name__ == "__main__":
    unittest.main()
