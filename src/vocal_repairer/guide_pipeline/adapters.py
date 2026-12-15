from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
import json
import re

from ..adapters import TimeMap, TimeMapKnot, VoiceConversionRequest
from ..errors import AdapterUnavailableError, ValidationError
from .contracts import (
    BackendCapabilities,
    GuideAudioRepairRequest,
    RVC_V2_F0_CAPABILITIES,
    SEED_VC_CHALLENGER_CAPABILITIES,
)


_SHA256 = re.compile(r"^[0-9A-F]{64}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


class GuideControlKind(StrEnum):
    CORRUPTED_SOURCE_NEGATIVE = "corrupted_source_negative_control"
    CORRECTED_GUIDE_POSITIVE = "corrected_guide_positive_control"


@dataclass(frozen=True, slots=True)
class GuideBackendPlan:
    schema_version: str
    request_sha256: str
    control_pair_id: str
    backend_id: str
    control_kind: GuideControlKind
    content_audio_sha256: str
    target_timbre_kind: str
    target_timbre_sha256: str
    original_f0_sha256: str
    original_vuv_sha256: str
    original_rms_sha256: str
    capability_profile_sha256: str
    content_expectation: str
    candidate_publish_compatible: bool
    adoption_eligible: bool
    external_f0_consumed_by_backend: bool = False
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.guide-backend-plan/1.0":
            raise ValidationError("Guide backend plan version is unsupported")
        for value, field in (
            (self.request_sha256, "Guide request hash"),
            (self.content_audio_sha256, "content audio hash"),
            (self.target_timbre_sha256, "target timbre hash"),
            (self.original_f0_sha256, "original F0 hash"),
            (self.original_vuv_sha256, "original VUV hash"),
            (self.original_rms_sha256, "original RMS hash"),
            (self.capability_profile_sha256, "capability profile hash"),
        ):
            _require_sha256(value, field)
        if not self.backend_id or not isinstance(self.control_kind, GuideControlKind):
            raise ValidationError("Guide backend plan identity is invalid")
        if not self.control_pair_id:
            raise ValidationError("Guide backend plan requires a control pair ID")
        if self.target_timbre_kind not in {"singer_checkpoint", "timbre_reference"}:
            raise ValidationError("Guide backend target timbre kind is invalid")
        expected = {
            GuideControlKind.CORRUPTED_SOURCE_NEGATIVE: "phoneme_change_not_expected",
            GuideControlKind.CORRECTED_GUIDE_POSITIVE: "corrected_guide_content_preserved",
        }[self.control_kind]
        if self.content_expectation != expected:
            raise ValidationError("Guide backend control expectation is invalid")
        publish_expected = self.control_kind == GuideControlKind.CORRECTED_GUIDE_POSITIVE
        if (
            not isinstance(self.candidate_publish_compatible, bool)
            or not isinstance(self.adoption_eligible, bool)
            or self.candidate_publish_compatible != publish_expected
            or self.adoption_eligible != publish_expected
        ):
            raise ValidationError("only a corrected-Guide positive control may enter Candidate publication")
        if self.external_f0_consumed_by_backend:
            raise ValidationError("no Phase 2-A backend is qualified to consume an external F0 curve")
        if self.checkpoint_loading_permitted or self.production_approved:
            raise ValidationError("Guide backend plan cannot grant model or production approval")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "control_pair_id": self.control_pair_id,
            "backend_id": self.backend_id,
            "control_kind": self.control_kind.value,
            "content_audio_sha256": self.content_audio_sha256,
            "target_timbre_kind": self.target_timbre_kind,
            "target_timbre_sha256": self.target_timbre_sha256,
            "original_f0_sha256": self.original_f0_sha256,
            "original_vuv_sha256": self.original_vuv_sha256,
            "original_rms_sha256": self.original_rms_sha256,
            "capability_profile_sha256": self.capability_profile_sha256,
            "content_expectation": self.content_expectation,
            "candidate_publish_compatible": self.candidate_publish_compatible,
            "adoption_eligible": self.adoption_eligible,
            "external_f0_consumed_by_backend": self.external_f0_consumed_by_backend,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
        }

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return sha256(payload).hexdigest().upper()


@dataclass(frozen=True, slots=True)
class AdapterMappingContext:
    request_id: str
    repair_revision_id: str
    project_sample_count: int
    runtime_manifest_sha256: str
    adapter_id: str
    adapter_descriptor_sha256: str
    model_bundle_id: str
    model_bundle_descriptor_sha256: str
    model_bundle_hashes: tuple[tuple[str, str], ...]
    timeout_seconds: int = 120
    control_kind: GuideControlKind = GuideControlKind.CORRECTED_GUIDE_POSITIVE

    def __post_init__(self) -> None:
        if not self.request_id or not self.adapter_id or not self.model_bundle_id:
            raise ValidationError("Adapter mapping identity is required")
        for value, field in (
            (self.repair_revision_id, "repair revision hash"),
            (self.runtime_manifest_sha256, "runtime manifest hash"),
            (self.adapter_descriptor_sha256, "adapter descriptor hash"),
            (self.model_bundle_descriptor_sha256, "Model Bundle descriptor hash"),
        ):
            _require_sha256(value, field)
        if (
            not isinstance(self.project_sample_count, int)
            or isinstance(self.project_sample_count, bool)
            or self.project_sample_count <= 0
            or not isinstance(self.timeout_seconds, int)
            or isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds <= 0
        ):
            raise ValidationError("Adapter mapping timeline or timeout is invalid")
        if not isinstance(self.control_kind, GuideControlKind):
            raise ValidationError("Adapter mapping control kind is invalid")
        if not isinstance(self.model_bundle_hashes, tuple) or not self.model_bundle_hashes:
            raise ValidationError("Adapter mapping requires immutable Model Bundle hashes")
        if tuple(sorted(self.model_bundle_hashes)) != self.model_bundle_hashes:
            raise ValidationError("Adapter Model Bundle hashes must be sorted")
        names: set[str] = set()
        for name, digest in self.model_bundle_hashes:
            if not name or name in names:
                raise ValidationError("Adapter Model Bundle roles must be unique")
            _require_sha256(digest, f"Model Bundle {name}")
            names.add(name)


class GuideAudioBackendAdapter(ABC):
    backend_id: str

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    @abstractmethod
    def prepare(
        self,
        request: GuideAudioRepairRequest,
        control_kind: GuideControlKind,
    ) -> GuideBackendPlan: ...

    @abstractmethod
    def to_voice_conversion_request(
        self,
        request: GuideAudioRepairRequest,
        context: AdapterMappingContext,
    ) -> VoiceConversionRequest: ...


class RvcV2F0GuideAdapter(GuideAudioBackendAdapter):
    backend_id = "rvc_v2_f0"

    @property
    def capabilities(self) -> BackendCapabilities:
        return RVC_V2_F0_CAPABILITIES

    def prepare(
        self,
        request: GuideAudioRepairRequest,
        control_kind: GuideControlKind,
    ) -> GuideBackendPlan:
        if not isinstance(request, GuideAudioRepairRequest) or request.backend != self.backend_id:
            raise ValidationError("RVC Guide adapter received another backend request")
        if request.target_singer_model is None or request.target_singer_reference is not None:
            raise ValidationError("RVC Guide adapter requires a singer checkpoint, not a timbre reference")
        _validate_control_kind(request, control_kind)
        return _plan(request, self.capabilities, control_kind, "singer_checkpoint")

    def to_voice_conversion_request(
        self,
        request: GuideAudioRepairRequest,
        context: AdapterMappingContext,
    ) -> VoiceConversionRequest:
        plan = self.prepare(request, context.control_kind)
        if not plan.candidate_publish_compatible:
            raise AdapterUnavailableError(
                "negative controls require a future diagnostic-output sink and cannot enter Candidate publication"
            )
        assert request.target_singer_model is not None
        if request.spans.render_span.end_sample > context.project_sample_count:
            raise ValidationError("Guide render span exceeds the Adapter project timeline")
        if request.candidate_base_audio.sample_count != context.project_sample_count:
            raise ValidationError("Candidate base duration differs from the Adapter project timeline")
        model_hashes = dict(context.model_bundle_hashes)
        if (
            request.target_singer_model.bundle_id != context.model_bundle_id
            or request.target_singer_model.bundle_descriptor_sha256
            != context.model_bundle_descriptor_sha256
            or model_hashes.get("generator.checkpoint")
            != request.target_singer_model.checkpoint_sha256
        ):
            raise ValidationError("RVC singer checkpoint is absent from the exact Model Bundle checkpoint role")

        content_audio, content_span = (
            (request.corrupted_source_audio, request.corrupted_source_audio_span)
            if context.control_kind == GuideControlKind.CORRUPTED_SOURCE_NEGATIVE
            else (request.guide_audio, request.guide_audio_span)
        )
        inputs = (
            ("corrected_guide", request.guide_audio.sha256_digest, request.guide_audio.sample_count),
            (
                "corrupted_source",
                request.corrupted_source_audio.sha256_digest,
                request.corrupted_source_audio.sample_count,
            ),
            ("current_cover", request.candidate_base_audio.sha256_digest, request.candidate_base_audio.sample_count),
            ("original_f0", request.original_f0.sha256_digest, request.original_f0.frame_count),
            ("original_performance", request.original_audio.sha256_digest, request.original_audio.sample_count),
            ("original_rms", request.original_rms.sha256_digest, request.original_rms.frame_count),
            ("original_vuv", request.original_vuv.sha256_digest, request.original_vuv.frame_count),
        )
        input_hashes = tuple((name, digest) for name, digest, _ in inputs)
        input_counts = tuple((name, count) for name, _, count in inputs)
        render = request.spans.render_span
        parameters = {
            "guide_audio_request_sha256": request.sha256(),
            "guide_content_role": content_audio.role.value,
            "control_pair_id": request.control_pair_id,
            "original_f0_binding_sha256": request.original_f0.sha256_digest,
            "external_f0_consumed": False,
            "f0_consumption_status": "unverified",
            # High-level semantic intent can contain target_text, phonemes, or
            # alignment notes. RVC has no qualified interface for those fields,
            # so only their canonical identity crosses this translation layer.
            # Runtime parameters require a separate, explicit allowlist once a
            # real runtime profile is approved.
            "semantic_generation_config_sha256": sha256(
                json.dumps(
                    request.generation_config,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest().upper(),
            "rvc_runtime_parameters": {},
        }
        return VoiceConversionRequest(
            request_id=context.request_id,
            project_id=request.project_id,
            repair_revision_id=context.repair_revision_id,
            canonical_sample_rate=request.canonical_sample_rate,
            project_sample_count=context.project_sample_count,
            spans=request.spans,
            input_artifact_hashes=input_hashes,
            input_artifact_sample_counts=input_counts,
            model_bundle_hashes=context.model_bundle_hashes,
            runtime_manifest_sha256=context.runtime_manifest_sha256,
            adapter_id=context.adapter_id,
            adapter_descriptor_sha256=context.adapter_descriptor_sha256,
            parameters_json=json.dumps(parameters, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            resource_policy_json='{"auto_download":false,"network":"deny"}',
            timeout_seconds=context.timeout_seconds,
            seed=request.seed,
            content_source_artifact_hash=content_audio.sha256_digest,
            target_model_hash=request.target_singer_model.checkpoint_sha256,
            content_time_map=TimeMap(
                (
                    TimeMapKnot(render.start_sample, content_span.start_sample),
                    TimeMapKnot(render.end_sample, content_span.end_sample),
                )
            ),
        )


class SeedVcGuideAdapter(GuideAudioBackendAdapter):
    backend_id = "seed_vc_challenger"

    @property
    def capabilities(self) -> BackendCapabilities:
        return SEED_VC_CHALLENGER_CAPABILITIES

    def prepare(
        self,
        request: GuideAudioRepairRequest,
        control_kind: GuideControlKind,
    ) -> GuideBackendPlan:
        if not isinstance(request, GuideAudioRepairRequest) or request.backend != self.backend_id:
            raise ValidationError("Seed-VC Guide adapter received another backend request")
        if request.target_singer_reference is None or request.target_singer_model is not None:
            raise ValidationError("Seed-VC challenger requires a timbre reference, not a singer checkpoint")
        _validate_control_kind(request, control_kind)
        return _plan(request, self.capabilities, control_kind, "timbre_reference")

    def to_voice_conversion_request(
        self,
        request: GuideAudioRepairRequest,
        context: AdapterMappingContext,
    ) -> VoiceConversionRequest:
        self.prepare(request, context.control_kind)
        raise AdapterUnavailableError(
            "Seed-VC is contract-only in Phase 2-A; no runtime Adapter or model execution is registered"
        )


def _plan(
    request: GuideAudioRepairRequest,
    capabilities: BackendCapabilities,
    control_kind: GuideControlKind,
    target_timbre_kind: str,
) -> GuideBackendPlan:
    if not isinstance(control_kind, GuideControlKind):
        raise ValidationError("Guide control kind is invalid")
    target_hash = (
        request.target_singer_model.checkpoint_sha256
        if request.target_singer_model is not None
        else request.target_singer_reference.sha256_digest  # type: ignore[union-attr]
    )
    return GuideBackendPlan(
        schema_version="vocal-repairer.guide-backend-plan/1.0",
        request_sha256=request.sha256(),
        control_pair_id=request.control_pair_id,
        backend_id=capabilities.backend_id,
        control_kind=control_kind,
        content_audio_sha256=(
            request.corrupted_source_audio.sha256_digest
            if control_kind == GuideControlKind.CORRUPTED_SOURCE_NEGATIVE
            else request.guide_audio.sha256_digest
        ),
        target_timbre_kind=target_timbre_kind,
        target_timbre_sha256=target_hash,
        original_f0_sha256=request.original_f0.sha256_digest,
        original_vuv_sha256=request.original_vuv.sha256_digest,
        original_rms_sha256=request.original_rms.sha256_digest,
        capability_profile_sha256=capabilities.sha256(),
        content_expectation=(
            "phoneme_change_not_expected"
            if control_kind == GuideControlKind.CORRUPTED_SOURCE_NEGATIVE
            else "corrected_guide_content_preserved"
        ),
        candidate_publish_compatible=(
            control_kind == GuideControlKind.CORRECTED_GUIDE_POSITIVE
        ),
        adoption_eligible=(
            control_kind == GuideControlKind.CORRECTED_GUIDE_POSITIVE
        ),
    )


def _validate_control_kind(
    request: GuideAudioRepairRequest,
    control_kind: GuideControlKind,
) -> None:
    if not isinstance(request, GuideAudioRepairRequest) or not isinstance(control_kind, GuideControlKind):
        raise ValidationError("Guide control selection is invalid")
