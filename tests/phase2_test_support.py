from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

from vocal_repairer.adapters import TimeMap, TimeMapKnot, VoiceConversionRequest
from vocal_repairer.domain import RepairSpans, repair_revision_sha256
from vocal_repairer.generation import (
    AssetBinding,
    BundleApprovalScope,
    BundleApprovalSnapshot,
    DevicePolicy,
    GenerationJobRepository,
    GenerationService,
    JobOperation,
    LoadAuthority,
    ModelBundleReference,
    ProjectCandidateSink,
    RepairGenerationJob,
    RuntimePreflightEvidence,
)
from vocal_repairer.project_store import ProjectStore

from tests.helpers import wav_fixture


RUNTIME_HASH = "A" * 64
MODEL_HASH = "B" * 64
ADAPTER_DESCRIPTOR_HASH = "C" * 64
BUNDLE_DESCRIPTOR_HASH = "D" * 64


@dataclass(slots=True)
class Phase2Environment:
    root: Path
    store: ProjectStore
    repository: GenerationJobRepository
    sink: ProjectCandidateSink
    service: GenerationService
    project_id: str
    repair_id: str
    job: RepairGenerationJob


def make_phase2_environment(
    root: Path,
    *,
    runner_id: str = "fake.v1",
    operation: JobOperation = JobOperation.GENERATE,
    approval_scope: BundleApprovalScope | None = None,
    approved_by: str | None = "user",
    available_devices: tuple[str, ...] | None = None,
    declared_assets: tuple[str, ...] | None = None,
    timeout_seconds: float = 3.0,
    runner_parameters: dict[str, object] | None = None,
    request_id: str | None = None,
    model_hash: str = MODEL_HASH,
    model_logical_name: str = "generator.checkpoint",
    runtime_hash: str = RUNTIME_HASH,
    bundle_descriptor_hash: str = BUNDLE_DESCRIPTOR_HASH,
    bundle_id: str = "tsukuyomi_rvc_v1_normal_1",
    repair_spans: RepairSpans | None = None,
) -> Phase2Environment:
    data_root = root / "project-data"
    store = ProjectStore(data_root)
    project = store.create_project("Phase 2-A.4", 48_000)
    project_id = project["project_id"]
    store.set_track(
        project_id,
        "original_vocal",
        wav_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=220),
        "original.wav",
    )
    project = store.set_track(
        project_id,
        "current_cover",
        wav_fixture(sample_rate=48_000, seconds=0.1, frequency_hz=330),
        "cover.wav",
    )
    selected_spans = repair_spans or RepairSpans.from_dict({
        "semantic_span": {"start_sample": 1_000, "end_sample": 1_500},
        "blend_span": {"start_sample": 900, "end_sample": 1_600},
        "render_span": {"start_sample": 800, "end_sample": 1_800},
    })
    project = store.create_repair(
        project_id,
        {
            "spans": selected_spans.to_dict(),
            "label": "いーじー",
            "target_text": "いーいー",
        },
    )
    repair = project["repairs"][0]
    repair_id = repair["repair_id"]
    spans = RepairSpans.from_dict(repair["spans"])
    guide_id = repair["guide_source"]["resolved_audio_artifact_id"]
    guide_artifact = project["artifacts"][guide_id]
    base_id = repair["base_current_cover_artifact_id"]
    base_artifact = project["artifacts"][base_id]
    guide_wav = (
        data_root
        / "projects"
        / project_id
        / guide_artifact["relative_path"]
    ).read_bytes()
    content_map = TimeMap(
        (
            TimeMapKnot(spans.render_span.start_sample, spans.render_span.start_sample),
            TimeMapKnot(spans.render_span.end_sample, spans.render_span.end_sample),
        )
    )
    request = VoiceConversionRequest(
        request_id=request_id or f"request_{uuid4().hex}",
        project_id=project_id,
        repair_revision_id=repair_revision_sha256(repair),
        canonical_sample_rate=48_000,
        project_sample_count=project["timeline"]["end_sample"],
        spans=spans,
        input_artifact_hashes=(
            ("content_guide", guide_artifact["blob_sha256"]),
            ("current_cover", base_artifact["blob_sha256"]),
        ),
        input_artifact_sample_counts=(
            ("content_guide", guide_artifact["audio"]["sample_count"]),
            ("current_cover", base_artifact["audio"]["sample_count"]),
        ),
        model_bundle_hashes=((model_logical_name, model_hash),),
        runtime_manifest_sha256=runtime_hash,
        adapter_id="phase2.fake.adapter",
        adapter_descriptor_sha256=ADAPTER_DESCRIPTOR_HASH,
        parameters_json='{"f0_method":"pm","pitch_shift":0}',
        resource_policy_json='{"network":"deny"}',
        timeout_seconds=10,
        seed=7,
        content_source_artifact_hash=guide_artifact["blob_sha256"],
        target_model_hash=model_hash,
        content_time_map=content_map,
    )
    bundle = ModelBundleReference(
        bundle_id=bundle_id,
        descriptor_sha256=bundle_descriptor_hash,
        asset_hashes=(AssetBinding(model_logical_name, model_hash),),
        runtime_profile_id="rvc_upstream_pinned",
        runtime_profile_sha256=runtime_hash,
    )
    if approval_scope is None:
        approval_scope = (
            BundleApprovalScope.FAKE_EXECUTION
            if runner_id == "fake.v1"
            else BundleApprovalScope.PREFLIGHT_ONLY
        )
    if approval_scope == BundleApprovalScope.DENIED:
        approved_by = None
    approval = BundleApprovalSnapshot(
        bundle_descriptor_sha256=bundle_descriptor_hash,
        runtime_profile_sha256=runtime_hash,
        approval_scope=approval_scope,
        approved_by=approved_by,
        load_authority=LoadAuthority.DENIED,
        production_approved=False,
    )
    if available_devices is None:
        available_devices = ("fake",) if runner_id == "fake.v1" else ("cuda:0",)
    if declared_assets is None:
        declared_assets = (model_logical_name,)
    evidence = RuntimePreflightEvidence(
        runtime_profile_id="rvc_upstream_pinned",
        runtime_profile_sha256=runtime_hash,
        runtime_exists=True,
        required_packages_present=True,
        available_devices=available_devices,
        declared_asset_names=declared_assets,
    )
    policy = DevicePolicy("fake" if runner_id == "fake.v1" else "cuda:0")
    job = RepairGenerationJob(
        job_id=f"job_{uuid4().hex}",
        repair_region_id=repair_id,
        request=request,
        guide_wav=guide_wav,
        guide_source_artifact_id=guide_id,
        model_bundle=bundle,
        bundle_approval=approval,
        runtime_evidence=evidence,
        runner_id=runner_id,
        device_policy=policy,
        operation=operation,
        timeout_seconds=timeout_seconds,
        runner_parameters_json=json.dumps(
            runner_parameters or {},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    repository = GenerationJobRepository(root / "generation-jobs")
    sink = ProjectCandidateSink(store, repository)
    service = GenerationService(repository, sink)
    return Phase2Environment(root, store, repository, sink, service, project_id, repair_id, job)
