from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from ..adapters import VoiceConversionRequest, adapter_request_manifest_sha256
from ..audio import PCM16Audio, decode_pcm16_wav, encode_pcm16_wav, slice_audio
from ..domain import SampleSpan
from ..guide_pipeline.reinsertion import DeltaBaseAudioRole, VerifiedDeltaReinsertion
from .contracts import ExecutionRecord, FailureCode, GenerationFailure, JobStatus, RunnerStage
from .repository import GenerationJobRepository


@dataclass(frozen=True, slots=True)
class DeltaCandidatePublicationRecord:
    schema_version: str
    job_id: str
    request_id: str
    repair_region_id: str
    request_manifest_sha256: str
    base_audio_sha256: str
    base_audio_span: SampleSpan
    render_span: SampleSpan
    repaired_lead_execution_record_sha256: str
    delta_manifest_sha256: str
    delta_output_sha256: str
    candidate_output_sha256: str
    candidate_sample_rate: int
    candidate_channels: int
    candidate_sample_count: int
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.delta-candidate-publication/1.0":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "delta Candidate publication version is unsupported")
        for value, field in (
            (self.request_manifest_sha256, "request manifest"),
            (self.base_audio_sha256, "base audio"),
            (self.repaired_lead_execution_record_sha256, "repaired Lead execution record"),
            (self.delta_manifest_sha256, "delta manifest"),
            (self.delta_output_sha256, "delta output"),
            (self.candidate_output_sha256, "Candidate output"),
        ):
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789ABCDEF" for c in value):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} hash is invalid")
        if not isinstance(self.base_audio_span, SampleSpan) or not isinstance(self.render_span, SampleSpan):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "delta Candidate spans are invalid")
        if not self.base_audio_span.contains(self.render_span):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "delta Candidate render span is outside its base")
        if (
            self.candidate_sample_rate not in (44_100, 48_000)
            or self.candidate_channels != 1
            or not isinstance(self.candidate_sample_count, int)
            or isinstance(self.candidate_sample_count, bool)
            or self.candidate_sample_count <= 0
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "delta Candidate output format is invalid")
        if self.checkpoint_loading_permitted or self.production_approved:
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "delta publication cannot grant model authority")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "request_id": self.request_id,
            "repair_region_id": self.repair_region_id,
            "request_manifest_sha256": self.request_manifest_sha256,
            "base_audio_sha256": self.base_audio_sha256,
            "base_audio_span": self.base_audio_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "repaired_lead_execution_record_sha256": self.repaired_lead_execution_record_sha256,
            "delta_manifest_sha256": self.delta_manifest_sha256,
            "delta_output_sha256": self.delta_output_sha256,
            "candidate_output_sha256": self.candidate_output_sha256,
            "candidate_sample_rate": self.candidate_sample_rate,
            "candidate_channels": self.candidate_channels,
            "candidate_sample_count": self.candidate_sample_count,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
        }

    def sha256(self) -> str:
        return sha256(
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest().upper()


@dataclass(frozen=True, slots=True)
class VerifiedDeltaCandidate:
    publication: DeltaCandidatePublicationRecord
    wav_bytes: bytes
    audio: PCM16Audio

    def __post_init__(self) -> None:
        if encode_pcm16_wav(self.audio) != self.wav_bytes:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "delta Candidate WAV is not canonical PCM16")
        if sha256(self.wav_bytes).hexdigest().upper() != self.publication.candidate_output_sha256:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "delta Candidate hash differs from publication evidence")


def qualify_delta_candidate(
    request: VoiceConversionRequest,
    delta: VerifiedDeltaReinsertion,
    repaired_lead_record: ExecutionRecord,
) -> VerifiedDeltaCandidate:
    if not isinstance(request, VoiceConversionRequest) or not isinstance(delta, VerifiedDeltaReinsertion):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "delta Candidate handoff is invalid")
    manifest = delta.manifest
    if (
        repaired_lead_record.status != JobStatus.VERIFIED
        or repaired_lead_record.runner_id != "fake.v1"
        or repaired_lead_record.request_id != request.request_id
        or repaired_lead_record.repair_region_id != manifest.repair_region_id
        or repaired_lead_record.request_manifest_sha256 != adapter_request_manifest_sha256(request)
        or repaired_lead_record.output_sha256 != manifest.repaired_lead_sha256
        or repaired_lead_record.sha256() != manifest.repaired_lead_execution_record_sha256
    ):
        raise GenerationFailure(
            FailureCode.PUBLISH_FAILED,
            "delta Candidate is not bound to the verified Fake Runner record",
            stage=RunnerStage.CANDIDATE_PUBLISH,
        )
    if (
        manifest.base_audio_role != DeltaBaseAudioRole.CURRENT_COVER_DRY_VOCAL
        or manifest.channels != 1
        or manifest.sample_rate != request.canonical_sample_rate
        or manifest.render_span != request.spans.render_span
        or not manifest.base_audio_span.contains(request.spans.render_span)
    ):
        raise GenerationFailure(
            FailureCode.PUBLISH_FAILED,
            "only aligned mono Current Cover delta output can become a Phase 1 Candidate",
            stage=RunnerStage.CANDIDATE_PUBLISH,
        )
    local_render = SampleSpan(
        request.spans.render_span.start_sample - manifest.base_audio_span.start_sample,
        request.spans.render_span.end_sample - manifest.base_audio_span.start_sample,
    )
    candidate_audio = slice_audio(delta.audio, local_render)
    candidate_wav = encode_pcm16_wav(candidate_audio)
    publication = DeltaCandidatePublicationRecord(
        schema_version="vocal-repairer.delta-candidate-publication/1.0",
        job_id=repaired_lead_record.job_id,
        request_id=request.request_id,
        repair_region_id=manifest.repair_region_id,
        request_manifest_sha256=repaired_lead_record.request_manifest_sha256,
        base_audio_sha256=manifest.base_audio_sha256,
        base_audio_span=manifest.base_audio_span,
        render_span=manifest.render_span,
        repaired_lead_execution_record_sha256=repaired_lead_record.sha256(),
        delta_manifest_sha256=manifest.sha256(),
        delta_output_sha256=manifest.output_sha256,
        candidate_output_sha256=sha256(candidate_wav).hexdigest().upper(),
        candidate_sample_rate=candidate_audio.sample_rate,
        candidate_channels=candidate_audio.channels,
        candidate_sample_count=candidate_audio.frame_count,
    )
    return VerifiedDeltaCandidate(publication, candidate_wav, candidate_audio)


class DeltaCandidateSink:
    def __init__(self, project_store: object, job_repository: GenerationJobRepository) -> None:
        self.project_store = project_store
        self.job_repository = job_repository

    def accept(
        self,
        request: VoiceConversionRequest,
        delta: VerifiedDeltaReinsertion,
        *,
        guide_source_artifact_id: str,
    ) -> str:
        record = self.job_repository.get_verified_record(request.request_id)
        verified = qualify_delta_candidate(request, delta, record)
        publish = getattr(self.project_store, "publish_verified_delta_candidate", None)
        if not callable(publish):
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "ProjectStore has no delta Candidate sink")
        return publish(
            request,
            verified,
            repair_id=record.repair_region_id,
            guide_source_artifact_id=guide_source_artifact_id,
        )
