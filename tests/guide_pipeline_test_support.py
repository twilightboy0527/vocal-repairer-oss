from __future__ import annotations

from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.generation import BundleApprovalScope, LoadAuthority
from vocal_repairer.guide_pipeline.backends import (
    AUDIO_SEPARATOR_BASELINE_PACKAGE,
    AUDIO_SEPARATOR_BASELINE_VERSION,
    STRICT_LEAD_BACKEND_ID,
    SeparationRuntimeEvidence,
)
from vocal_repairer.guide_pipeline.contracts import (
    AudioArtifactReference,
    AudioRole,
    ControlArtifactReference,
    ControlDataFormat,
    ControlInterpolation,
    ControlRole,
    GuideAudioRepairRequest,
    SeparationOutputFormat,
    SeparationRequest,
    SeparationTask,
    SingerModelReference,
    Stage2RoutingPolicy,
    decide_stage2_routing,
)


BASE_HASH = "A" * 64
ORIGINAL_HASH = "B" * 64
GUIDE_HASH = "C" * 64
F0_HASH = "D" * 64
VUV_HASH = "E" * 64
RMS_HASH = "F" * 64
MODEL_HASH = "1" * 64
MODEL_DESCRIPTOR_HASH = "2" * 64
RUNTIME_HASH = "3" * 64
APPROVAL_HASH = "4" * 64
POLICY_HASH = "5" * 64
REFERENCE_HASH = "6" * 64
SEPARATION_INPUT_HASH = "7" * 64
STAGE1_EXECUTION_HASH = "8" * 64

SPANS = RepairSpans(
    semantic_span=SampleSpan(12_000, 15_000),
    render_span=SampleSpan(1_000, 26_000),
    blend_span=SampleSpan(11_500, 15_500),
)
ORIGINAL_SOURCE_SPAN = SampleSpan(1_000, 26_000)
GUIDE_SOURCE_SPAN = SampleSpan(5_000, 30_000)


def audio_reference(
    *,
    artifact_id: str,
    digest: str,
    role: AudioRole,
    sample_count: int = 48_000,
    channels: int = 1,
) -> AudioArtifactReference:
    return AudioArtifactReference(
        artifact_id=artifact_id,
        sha256_digest=digest,
        role=role,
        sample_rate=48_000,
        channels=channels,
        sample_count=sample_count,
        byte_size=44 + sample_count * channels * 2,
    )


def control_reference(role: ControlRole, digest: str) -> ControlArtifactReference:
    data_format, interpolation, item_size = {
        ControlRole.ORIGINAL_F0: (
            ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED,
            ControlInterpolation.LINEAR,
            4,
        ),
        ControlRole.ORIGINAL_VUV: (
            ControlDataFormat.U8_BINARY_ZERO_UNVOICED,
            ControlInterpolation.STEP,
            1,
        ),
        ControlRole.ORIGINAL_RMS_ENVELOPE: (
            ControlDataFormat.F32_LE_LINEAR_RMS,
            ControlInterpolation.LINEAR,
            4,
        ),
    }[role]
    return ControlArtifactReference(
        artifact_id=f"control_{role.value}",
        sha256_digest=digest,
        source_audio_sha256=ORIGINAL_HASH,
        role=role,
        data_format=data_format,
        interpolation=interpolation,
        covered_span=SPANS.render_span,
        frame_origin_sample=SPANS.render_span.start_sample,
        frame_count=53,
        hop_length_samples=480,
        window_length_samples=1_024,
        byte_size=53 * item_size,
    )


def make_guide_request(
    *,
    backend: str = "rvc_v2_f0",
    use_reference: bool = False,
    job_id: str = "job_00000000000000000000000000000001",
    project_id: str = "project_contract_fixture",
    repair_region_id: str = "repair_contract_fixture",
    candidate_base: AudioArtifactReference | None = None,
    original: AudioArtifactReference | None = None,
    guide: AudioArtifactReference | None = None,
    corrupted_source: AudioArtifactReference | None = None,
    original_span: SampleSpan = ORIGINAL_SOURCE_SPAN,
    guide_span: SampleSpan | None = None,
    corrupted_source_span: SampleSpan = SPANS.render_span,
) -> GuideAudioRepairRequest:
    candidate_base = candidate_base or audio_reference(
        artifact_id="artifact_current_cover",
        digest=BASE_HASH,
        role=AudioRole.CANDIDATE_BASE_CURRENT_COVER,
    )
    original = original or audio_reference(
        artifact_id="artifact_original_performance",
        digest=ORIGINAL_HASH,
        role=AudioRole.ORIGINAL_PERFORMANCE,
    )
    guide = guide or audio_reference(
        artifact_id="artifact_corrected_guide",
        digest=GUIDE_HASH,
        role=AudioRole.CORRECTED_GUIDE_CONTENT,
    )
    guide_span = guide_span or GUIDE_SOURCE_SPAN
    corrupted_source = corrupted_source or audio_reference(
        artifact_id="artifact_corrupted_source",
        digest=candidate_base.sha256_digest,
        role=AudioRole.CORRUPTED_SOURCE_CONTENT,
        sample_count=candidate_base.sample_count,
    )
    f0 = control_reference(ControlRole.ORIGINAL_F0, F0_HASH)
    vuv = control_reference(ControlRole.ORIGINAL_VUV, VUV_HASH)
    rms = control_reference(ControlRole.ORIGINAL_RMS_ENVELOPE, RMS_HASH)
    reference = (
        audio_reference(
            artifact_id="artifact_target_timbre",
            digest=REFERENCE_HASH,
            role=AudioRole.TARGET_TIMBRE_REFERENCE,
            sample_count=12_000,
        )
        if use_reference
        else None
    )
    model = (
        None
        if use_reference
        else SingerModelReference(
            model_id="tsukuyomi_normal_1",
            bundle_id="tsukuyomi_rvc_v1",
            bundle_descriptor_sha256=MODEL_DESCRIPTOR_HASH,
            checkpoint_sha256=MODEL_HASH,
        )
    )
    checksums = GuideAudioRepairRequest.checksum_bindings(
        candidate_base_audio=candidate_base,
        original_audio=original,
        guide_audio=guide,
        corrupted_source_audio=corrupted_source,
        original_f0=f0,
        original_vuv=vuv,
        original_rms=rms,
        target_singer_reference=reference,
        target_singer_model=model,
    )
    return GuideAudioRepairRequest(
        schema_version="vocal-repairer.guide-audio-repair-request/1.0",
        job_id=job_id,
        project_id=project_id,
        repair_region_id=repair_region_id,
        control_pair_id="control_pair_easy_v1",
        canonical_sample_rate=48_000,
        spans=SPANS,
        candidate_base_audio=candidate_base,
        original_audio=original,
        original_audio_span=original_span,
        guide_audio=guide,
        guide_audio_span=guide_span,
        corrupted_source_audio=corrupted_source,
        corrupted_source_audio_span=corrupted_source_span,
        original_f0=f0,
        original_vuv=vuv,
        original_rms=rms,
        target_singer_reference=reference,
        target_singer_model=model,
        backend=backend,
        seed=7,
        generation_config_json=(
            '{"guide_alignment":{"duration":"prealigned","f0":"intent_bound",'
            '"rms":"intent_bound"},"target_text":"いーいー"}'
        ),
        provenance_json=(
            '{"correct":"いーいー","corrupted":"いーじー","target":"いーいー"}'
        ),
        checksums=checksums,
    )


def make_separation_evidence(
    *,
    approval_scope: BundleApprovalScope = BundleApprovalScope.PREFLIGHT_ONLY,
    approved_by: str | None = "user",
    runtime_available: bool = True,
    model_asset_declared: bool = True,
    available_devices: tuple[str, ...] = ("cuda:0",),
) -> SeparationRuntimeEvidence:
    return SeparationRuntimeEvidence(
        backend_id=STRICT_LEAD_BACKEND_ID,
        runtime_profile_id="audio_separator_0.44.2_isolated",
        runtime_profile_sha256=RUNTIME_HASH,
        package_name=AUDIO_SEPARATOR_BASELINE_PACKAGE,
        package_version=AUDIO_SEPARATOR_BASELINE_VERSION,
        runtime_available=runtime_available,
        required_packages_present=True,
        model_id="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        model_descriptor_sha256=MODEL_DESCRIPTOR_HASH,
        model_asset_sha256=MODEL_HASH,
        model_asset_declared=model_asset_declared,
        approval_scope=approval_scope,
        approved_by=approved_by,
        load_authority=LoadAuthority.DENIED,
        production_approved=False,
        requested_device="cuda:0",
        available_devices=available_devices,
    )


def make_separation_request(
    evidence: SeparationRuntimeEvidence | None = None,
    *,
    heavy_backing_present: bool = True,
) -> SeparationRequest:
    evidence = evidence or make_separation_evidence()
    decision = decide_stage2_routing(Stage2RoutingPolicy(heavy_backing_present=heavy_backing_present))
    input_audio = audio_reference(
        artifact_id="artifact_stage1_vocal",
        digest=SEPARATION_INPUT_HASH,
        role=AudioRole.SEPARATION_INPUT,
        sample_count=SPANS.render_span.length,
    )
    return SeparationRequest(
        schema_version="vocal-repairer.separation-request/1.0",
        request_id="separation_request_fixture",
        job_id="job_00000000000000000000000000000002",
        project_id="project_contract_fixture",
        input_audio=input_audio,
        input_parent_execution_sha256=STAGE1_EXECUTION_HASH,
        task=SeparationTask.CONDITIONAL_LEAD_EXTRACTION,
        model_id=evidence.model_id,
        model_descriptor_sha256=evidence.model_descriptor_sha256,
        model_asset_sha256=evidence.model_asset_sha256,
        runtime_profile_id=evidence.runtime_profile_id,
        runtime_profile_sha256=evidence.runtime_profile_sha256,
        approval_snapshot_sha256=evidence.approval_snapshot_sha256(),
        execution_policy_sha256=evidence.execution_policy_sha256(),
        render_span=SampleSpan(0, SPANS.render_span.length),
        preserve_stereo=False,
        output_format=SeparationOutputFormat.PCM16_WAV,
        provenance_json='{"stage1_profile":"vocal_clean"}',
        routing_decision=decision,
        timeout_seconds=120,
    )
