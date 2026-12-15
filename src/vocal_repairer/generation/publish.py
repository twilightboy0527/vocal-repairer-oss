from __future__ import annotations

from typing import Any

from ..adapters import (
    AdapterResult,
    SingingSynthesisRequest,
    VerifiedCandidateOutput,
    VoiceConversionRequest,
    adapter_request_manifest_sha256,
    validate_candidate_handoff,
)
from ..project_store import ProjectStore
from .contracts import FailureCode, GenerationFailure, JobStatus, strict_json_loads
from .repository import GenerationJobRepository


class ProjectCandidateSink:
    """Trusted host sink backed by an immutable verified execution record."""

    def __init__(self, project_store: ProjectStore, job_repository: GenerationJobRepository) -> None:
        self.project_store = project_store
        self.job_repository = job_repository

    def accept_adapter_output(
        self,
        request: VoiceConversionRequest | SingingSynthesisRequest,
        result: AdapterResult,
        verified_output: VerifiedCandidateOutput,
    ) -> str:
        record = self.job_repository.get_verified_record(request.request_id)
        if (
            record.status != JobStatus.VERIFIED
            or record.request_id != request.request_id
            or record.request_manifest_sha256 != adapter_request_manifest_sha256(request)
            or record.runtime_profile_sha256 != request.runtime_manifest_sha256
            or record.output_sha256 != verified_output.audio.sha256
            or record.output_sample_rate != verified_output.audio.sample_rate
            or record.output_sample_count != verified_output.audio.sample_count
            or record.output_channels != 1
        ):
            raise GenerationFailure(
                FailureCode.PUBLISH_FAILED,
                "verified execution record does not match the Candidate handoff",
            )
        validate_candidate_handoff(request, result, verified_output.audio.wav_bytes)
        provenance = strict_json_loads(result.provenance_json, field="adapter result provenance")
        expected_keys = {
            "schema_version",
            "job_id",
            "request_id",
            "runner",
            "model_bundle",
            "generation_spec_sha256",
            "staging_manifest_sha256",
            "asset_execution_manifest_sha256",
            "execution_envelope_sha256",
            "execution_record_sha256",
            "checkpoint_loading_permitted",
            "production_approved",
        }
        if not isinstance(provenance, dict) or set(provenance) != expected_keys:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "adapter provenance shape is invalid")
        runner = provenance["runner"]
        bundle = provenance["model_bundle"]
        if not isinstance(runner, dict) or set(runner) != {"id", "version"}:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "adapter runner provenance is invalid")
        if not isinstance(bundle, dict) or set(bundle) != {"id", "descriptor_sha256"}:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "adapter bundle provenance is invalid")
        comparisons: tuple[tuple[Any, Any], ...] = (
            (provenance["schema_version"], "generation-provenance/1.0"),
            (provenance["job_id"], record.job_id),
            (provenance["request_id"], record.request_id),
            (runner["id"], record.runner_id),
            (runner["version"], record.runner_version),
            (bundle["id"], record.model_bundle_id),
            (bundle["descriptor_sha256"], record.bundle_descriptor_sha256),
            (provenance["generation_spec_sha256"], record.generation_spec_sha256),
            (provenance["staging_manifest_sha256"], record.staging_manifest_sha256),
            (provenance["asset_execution_manifest_sha256"], record.asset_execution_manifest_sha256),
            (provenance["execution_envelope_sha256"], record.execution_envelope_sha256),
            (provenance["execution_record_sha256"], record.sha256()),
            (provenance["checkpoint_loading_permitted"], False),
            (provenance["production_approved"], False),
        )
        if any(actual != expected for actual, expected in comparisons):
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "adapter provenance differs from host evidence")

        producer = {
            "kind": "adapter_generated",
            "schema_version": "adapter-candidate-producer/1.0",
            "job_id": record.job_id,
            "request_id": record.request_id,
            "adapter_id": result.adapter_id,
            "runner_id": record.runner_id,
            "runner_version": record.runner_version,
            "model_bundle_id": record.model_bundle_id,
            "model_bundle_descriptor_sha256": record.bundle_descriptor_sha256,
            "approval_snapshot_sha256": record.approval_snapshot_sha256,
            "runtime_profile_id": record.runtime_profile_id,
            "runtime_profile_sha256": record.runtime_profile_sha256,
            "request_manifest_sha256": record.request_manifest_sha256,
            "generation_spec_sha256": record.generation_spec_sha256,
            "staging_manifest_sha256": record.staging_manifest_sha256,
            "asset_execution_manifest_sha256": record.asset_execution_manifest_sha256,
            "execution_envelope_sha256": record.execution_envelope_sha256,
            "execution_record_sha256": record.sha256(),
            "output_sha256": record.output_sha256,
            "checkpoint_loading_permitted": False,
            "production_approved": False,
        }
        return self.project_store.publish_verified_adapter_candidate(
            request,
            result,
            verified_output,
            repair_id=record.repair_region_id,
            guide_source_artifact_id=record.guide_source_artifact_id,
            producer=producer,
        )
