from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import threading

from ..adapters import (
    AdapterCandidateSink,
    AdapterOutputPurpose,
    AdapterResult,
    SingingSynthesisRequest,
    TimeMap,
    TimeMapKnot,
    validate_candidate_handoff,
)
from ..artifacts import sha256_bytes
from ..audio import decode_pcm16_wav, encode_pcm16_wav, slice_audio
from ..domain import utc_now
from .contracts import (
    AssetExecutionManifest,
    ArtifactRecord,
    ExecutionEnvelope,
    ExecutionManifest,
    ExecutionRecord,
    FailureCode,
    GenerationFailure,
    GenerationFailureRecord,
    GenerationOutcome,
    JobOperation,
    JobStatus,
    MAX_GUIDE_BYTES,
    RUNNER_VERSIONS,
    RepairGenerationJob,
    RunnerStage,
    StagingManifest,
    WorkerEnvelope,
    canonical_json_bytes,
    canonical_sha256,
)
from .process_control import ProcessResult, WorkerProcessController
from .repository import GenerationJobRepository


MAX_WORKER_RESULT_BYTES = 2 * 1024 * 1024


def _is_reparse(path: Path) -> bool:
    try:
        attributes = path.lstat().st_file_attributes
    except AttributeError:
        attributes = 0
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)) or (
        hasattr(os.path, "isjunction") and os.path.isjunction(path)
    )


def _read_untrusted_regular(
    path: Path,
    *,
    missing_code: FailureCode,
    invalid_code: FailureCode = FailureCode.OUTPUT_ARTIFACT_INVALID,
) -> bytes:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise GenerationFailure(missing_code, "expected worker artifact is missing", stage=RunnerStage.HOST_VERIFY) from exc
    if path.is_symlink() or _is_reparse(path) or not stat.S_ISREG(metadata.st_mode):
        raise GenerationFailure(
            invalid_code,
            "worker artifact must be a regular non-reparse file",
            stage=RunnerStage.HOST_VERIFY,
        )
    if getattr(metadata, "st_nlink", 1) != 1 or metadata.st_size <= 0 or metadata.st_size > MAX_GUIDE_BYTES:
        raise GenerationFailure(
            invalid_code,
            "worker artifact size or link count is invalid",
            stage=RunnerStage.HOST_VERIFY,
        )
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if opened.st_size != metadata.st_size:
            raise GenerationFailure(
                invalid_code,
                "worker artifact changed before verification",
                stage=RunnerStage.HOST_VERIFY,
            )
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            payload = handle.read(MAX_GUIDE_BYTES + 1)
    finally:
        os.close(descriptor)
    if len(payload) != metadata.st_size or len(payload) > MAX_GUIDE_BYTES:
        raise GenerationFailure(
            invalid_code,
            "worker artifact changed during verification",
            stage=RunnerStage.HOST_VERIFY,
        )
    return payload


def _move_to_quarantine(workspace: Path, name: str) -> Path:
    source = workspace / "staging" / name
    _read_untrusted_regular(source, missing_code=FailureCode.OUTPUT_ARTIFACT_INVALID)
    destination = workspace / "quarantine" / name
    if destination.exists():
        raise GenerationFailure(
            FailureCode.OUTPUT_ARTIFACT_INVALID,
            "quarantine destination already exists",
            stage=RunnerStage.HOST_VERIFY,
        )
    os.rename(source, destination)
    return destination


def _quarantine_residual_outputs(workspace: Path) -> None:
    staging = workspace / "staging"
    for source in tuple(staging.iterdir()):
        if source.name not in {"candidate.wav", "candidate.wav.part"}:
            continue
        try:
            _read_untrusted_regular(source, missing_code=FailureCode.OUTPUT_ARTIFACT_INVALID)
            destination = workspace / "quarantine" / source.name
            if not destination.exists():
                os.rename(source, destination)
        except (GenerationFailure, OSError):
            # Unsafe residuals never become verified or Project artifacts.
            continue


class GenerationService:
    def __init__(
        self,
        job_repository: GenerationJobRepository,
        candidate_sink: AdapterCandidateSink,
        *,
        process_controller: WorkerProcessController | None = None,
    ) -> None:
        self.job_repository = job_repository
        self.candidate_sink = candidate_sink
        self.process_controller = process_controller or WorkerProcessController()

    def run(
        self,
        job: RepairGenerationJob,
        *,
        cancellation: threading.Event | None = None,
    ) -> GenerationOutcome:
        workspace = self.job_repository.create_workspace(job.job_id)
        staged_payload, staging_manifest = self._stage_content(job, workspace)
        asset_manifest = AssetExecutionManifest(
            schema_version="asset-execution-manifest/1.0",
            model_bundle_id=job.model_bundle.bundle_id,
            bundle_descriptor_sha256=job.model_bundle.descriptor_sha256,
            runtime_profile_sha256=job.model_bundle.runtime_profile_sha256,
            approval_snapshot_sha256=job.bundle_approval.sha256(),
            handoff_policy="declaration_only_no_asset_access",
            components=job.model_bundle.asset_hashes,
        )
        manifest = ExecutionManifest.from_job(
            job,
            staging_manifest=staging_manifest,
            asset_execution_manifest=asset_manifest,
        ).transition(JobStatus.PREPARED)
        self.job_repository.write_immutable(workspace, "staging-manifest.json", staging_manifest.canonical_bytes())
        self.job_repository.write_immutable(
            workspace,
            "asset-execution-manifest.json",
            asset_manifest.canonical_bytes(),
        )
        launch_bytes = manifest.canonical_bytes()
        self.job_repository.write_immutable(workspace, "launch-manifest.json", launch_bytes)
        runner_version = RUNNER_VERSIONS.get(job.runner_id)
        if runner_version is None:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runner_id is not allowlisted")
        execution_envelope = ExecutionEnvelope(
            schema_version="phase2-execution/1.0",
            job_id=job.job_id,
            generation_spec_sha256=job.generation_spec_sha256,
            request_manifest_sha256=job.request_manifest_sha256,
            staging_manifest_sha256=staging_manifest.sha256(),
            asset_execution_manifest_sha256=asset_manifest.sha256(),
            launch_manifest_sha256=sha256(launch_bytes).hexdigest().upper(),
            runner_id=job.runner_id,
            runner_version=runner_version,
        )
        self.job_repository.write_immutable(
            workspace,
            "execution-envelope.json",
            execution_envelope.canonical_bytes(),
        )
        self.job_repository.write_status_manifest(workspace, manifest)

        try:
            process = self.process_controller.run(
                workspace,
                execution_envelope_sha256=execution_envelope.sha256(),
                timeout_seconds=float(job.timeout_seconds),
                cancellation=cancellation,
            )
        except Exception:
            process = ProcessResult(
                exit_code=None,
                started_at=utc_now(),
                finished_at=utc_now(),
                elapsed_milliseconds=0,
                stdout="",
                stderr="process launch failed",
                controller_failure=FailureCode.RUNNER_CRASH,
                ready_observed=False,
            )
        self.job_repository.write_immutable(workspace, "stdout.log", process.stdout.encode("utf-8"))
        self.job_repository.write_immutable(workspace, "stderr.log", process.stderr.encode("utf-8"))

        if process.controller_failure is not None:
            _quarantine_residual_outputs(workspace)
            failure = GenerationFailureRecord(
                process.controller_failure,
                RunnerStage.PROCESS,
                "worker process was stopped by the host controller",
                retryable=process.controller_failure in {FailureCode.RUNNER_TIMEOUT, FailureCode.RUNNER_CRASH},
            )
            return self._finish_failure(
                job,
                workspace,
                manifest,
                execution_envelope,
                process,
                failure,
            )

        worker_result = self._read_worker_result(workspace, execution_envelope)
        if worker_result is None:
            _quarantine_residual_outputs(workspace)
            failure = GenerationFailureRecord(
                FailureCode.RUNNER_CRASH if process.exit_code else FailureCode.WORKER_PROTOCOL_ERROR,
                RunnerStage.PROCESS,
                "worker exited without a valid result envelope",
                retryable=True,
            )
            return self._finish_failure(job, workspace, manifest, execution_envelope, process, failure)
        if worker_result.status == "failed":
            _quarantine_residual_outputs(workspace)
            assert worker_result.failure is not None
            return self._finish_failure(
                job,
                workspace,
                manifest,
                execution_envelope,
                process,
                worker_result.failure,
            )
        if process.exit_code != 0:
            _quarantine_residual_outputs(workspace)
            failure = GenerationFailureRecord(
                FailureCode.RUNNER_CRASH,
                RunnerStage.PROCESS,
                "worker returned success metadata with a non-zero exit code",
            )
            return self._finish_failure(job, workspace, manifest, execution_envelope, process, failure)

        if worker_result.status == "preflight_passed":
            if job.operation != JobOperation.PREFLIGHT:
                failure = GenerationFailureRecord(
                    FailureCode.WORKER_PROTOCOL_ERROR,
                    RunnerStage.PROCESS,
                    "generation job returned a preflight-only result",
                )
                return self._finish_failure(job, workspace, manifest, execution_envelope, process, failure)
            manifest = manifest.transition(JobStatus.PREFLIGHT_PASSED)
            self.job_repository.write_status_manifest(workspace, manifest)
            record = self._make_execution_record(
                job,
                manifest,
                execution_envelope,
                process,
                status=JobStatus.PREFLIGHT_PASSED,
            )
            self.job_repository.write_execution_record(workspace, record)
            return GenerationOutcome(
                job_id=job.job_id,
                status=JobStatus.PREFLIGHT_PASSED,
                manifest_relative_path=f"{job.job_id}/manifest.json",
                execution_record_relative_path=f"{job.job_id}/execution-record.json",
            )

        if job.operation != JobOperation.GENERATE or worker_result.output is None:
            failure = GenerationFailureRecord(
                FailureCode.WORKER_PROTOCOL_ERROR,
                RunnerStage.PROCESS,
                "worker result does not match the requested operation",
            )
            return self._finish_failure(job, workspace, manifest, execution_envelope, process, failure)

        manifest = manifest.transition(JobStatus.PREFLIGHT_PASSED).transition(JobStatus.RUNNING)
        manifest = manifest.transition(JobStatus.WORKER_SUCCEEDED).transition(JobStatus.VERIFYING)
        try:
            verified_payload, verified_artifact = self._host_verify(
                job,
                workspace,
                staging_manifest,
                asset_manifest,
                execution_envelope,
                worker_result,
                staged_payload,
            )
            self.job_repository.write_immutable(workspace, "verified/candidate.wav", verified_payload)
            manifest = manifest.with_output(verified_artifact).transition(JobStatus.VERIFIED)
            self.job_repository.write_immutable(
                workspace,
                "verified-manifest.json",
                manifest.canonical_bytes(),
            )
            self.job_repository.write_status_manifest(workspace, manifest)
            record = self._make_execution_record(
                job,
                manifest,
                execution_envelope,
                process,
                status=JobStatus.VERIFIED,
                output_artifact=verified_artifact,
            )
            self.job_repository.write_execution_record(workspace, record)
        except GenerationFailure as exc:
            _quarantine_residual_outputs(workspace)
            return self._finish_failure(job, workspace, manifest, execution_envelope, process, exc.record)
        except Exception as exc:
            failure = GenerationFailureRecord(
                FailureCode.VERIFY_FAILED,
                RunnerStage.HOST_VERIFY,
                f"host verification stopped with {type(exc).__name__}",
            )
            return self._finish_failure(job, workspace, manifest, execution_envelope, process, failure)

        try:
            result, verified = self._candidate_handoff(job, record, verified_payload)
            candidate_id = self.candidate_sink.accept_adapter_output(job.request, result, verified)
        except Exception as exc:
            failure = GenerationFailureRecord(
                FailureCode.PUBLISH_FAILED,
                RunnerStage.CANDIDATE_PUBLISH,
                f"Candidate publish stopped with {type(exc).__name__}",
            )
            manifest = manifest.transition(JobStatus.FAILED, failure_code=failure.code)
            self.job_repository.write_status_manifest(workspace, manifest)
            self.job_repository.write_immutable(
                workspace,
                "publish-failure.json",
                canonical_json_bytes(failure.to_dict()),
            )
            return GenerationOutcome(
                job_id=job.job_id,
                status=JobStatus.FAILED,
                manifest_relative_path=f"{job.job_id}/manifest.json",
                execution_record_relative_path=f"{job.job_id}/execution-record.json",
                output_sha256=verified_artifact.sha256,
                failure=failure,
            )

        manifest = manifest.transition(JobStatus.PUBLISHED)
        self.job_repository.write_status_manifest(workspace, manifest)
        return GenerationOutcome(
            job_id=job.job_id,
            status=JobStatus.PUBLISHED,
            manifest_relative_path=f"{job.job_id}/manifest.json",
            execution_record_relative_path=f"{job.job_id}/execution-record.json",
            candidate_id=candidate_id,
            output_sha256=verified.audio.sha256,
        )

    def _stage_content(self, job: RepairGenerationJob, workspace: Path) -> tuple[bytes, StagingManifest]:
        source_audio = decode_pcm16_wav(job.guide_wav)
        staged_audio = slice_audio(source_audio, job.guide_crop_span)
        staged_payload = encode_pcm16_wav(staged_audio)
        self.job_repository.write_immutable(workspace, "input/content.wav", staged_payload)
        request_payload = json.loads(job.request_payload_json)["request"]
        source_time_map = request_payload.get("content_time_map")
        staging = StagingManifest(
            schema_version="staging-manifest/1.0",
            project_sample_rate=job.request.canonical_sample_rate,
            project_render_span=job.request.spans.render_span,
            source_artifact_id=job.guide_source_artifact_id,
            source_sha256=job.guide_sha256,
            source_sample_count=source_audio.frame_count,
            source_time_map_sha256=canonical_sha256(source_time_map),
            mapped_source_span=job.guide_crop_span,
            staged_artifact=ArtifactRecord(
                logical_name="content_audio",
                relative_path="input/content.wav",
                sha256=sha256_bytes(staged_payload),
                byte_size=len(staged_payload),
                sample_rate=staged_audio.sample_rate,
                channels=staged_audio.channels,
                sample_count=staged_audio.frame_count,
            ),
        )
        return staged_payload, staging

    def _read_worker_result(
        self,
        workspace: Path,
        execution: ExecutionEnvelope,
    ) -> WorkerEnvelope | None:
        path = workspace / "worker-result.json"
        try:
            payload = _read_untrusted_regular(
                path,
                missing_code=FailureCode.WORKER_PROTOCOL_ERROR,
                invalid_code=FailureCode.WORKER_PROTOCOL_ERROR,
            )
            if not payload or len(payload) > MAX_WORKER_RESULT_BYTES:
                return None
            result = WorkerEnvelope.from_json_bytes(payload)
        except (OSError, TypeError, ValueError, GenerationFailure):
            return None
        if (
            result.job_id != execution.job_id
            or result.runner_id != execution.runner_id
            or result.runner_version != execution.runner_version
            or result.execution_envelope_sha256 != execution.sha256()
        ):
            return None
        return result

    def _host_verify(
        self,
        job: RepairGenerationJob,
        workspace: Path,
        staging_manifest: StagingManifest,
        asset_manifest: AssetExecutionManifest,
        execution: ExecutionEnvelope,
        worker_result: WorkerEnvelope,
        staged_payload: bytes,
    ) -> tuple[bytes, ArtifactRecord]:
        for name, expected in (
            ("launch-manifest.json", execution.launch_manifest_sha256),
            ("staging-manifest.json", execution.staging_manifest_sha256),
            ("asset-execution-manifest.json", execution.asset_execution_manifest_sha256),
            ("execution-envelope.json", execution.sha256()),
        ):
            control_payload = _read_untrusted_regular(
                workspace / name,
                missing_code=FailureCode.VERIFY_FAILED,
                invalid_code=FailureCode.VERIFY_FAILED,
            )
            if sha256(control_payload).hexdigest().upper() != expected:
                raise GenerationFailure(FailureCode.VERIFY_FAILED, f"{name} changed during worker execution", stage=RunnerStage.HOST_VERIFY)
        staged_after = _read_untrusted_regular(
            workspace / "input" / "content.wav",
            missing_code=FailureCode.VERIFY_FAILED,
            invalid_code=FailureCode.VERIFY_FAILED,
        )
        if staged_after != staged_payload:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "staged content changed during worker execution", stage=RunnerStage.HOST_VERIFY)
        if staging_manifest.sha256() != execution.staging_manifest_sha256 or asset_manifest.sha256() != execution.asset_execution_manifest_sha256:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "immutable launch evidence is inconsistent", stage=RunnerStage.HOST_VERIFY)
        if worker_result.output is None or worker_result.output.relative_path != "staging/candidate.wav":
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "worker output path is invalid", stage=RunnerStage.HOST_VERIFY)
        quarantine_path = _move_to_quarantine(workspace, "candidate.wav")
        payload = _read_untrusted_regular(quarantine_path, missing_code=FailureCode.OUTPUT_ARTIFACT_INVALID)
        output = worker_result.output
        if len(payload) != output.byte_size or sha256_bytes(payload) != output.sha256:
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "worker output checksum mismatch", stage=RunnerStage.HOST_VERIFY)
        try:
            audio = decode_pcm16_wav(payload)
        except Exception as exc:
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "worker output is not PCM16 WAV", stage=RunnerStage.HOST_VERIFY) from exc
        if (
            audio.sample_rate != job.request.canonical_sample_rate
            or audio.channels != 1
            or audio.frame_count != job.request.spans.render_span.length
            or output.sample_rate != audio.sample_rate
            or output.channels != audio.channels
            or output.sample_count != audio.frame_count
        ):
            raise GenerationFailure(FailureCode.OUTPUT_ARTIFACT_INVALID, "worker output format or duration is invalid", stage=RunnerStage.HOST_VERIFY)
        artifact = ArtifactRecord(
            logical_name="candidate_audio",
            relative_path="verified/candidate.wav",
            sha256=sha256_bytes(payload),
            byte_size=len(payload),
            sample_rate=audio.sample_rate,
            channels=audio.channels,
            sample_count=audio.frame_count,
        )
        preliminary = self._adapter_result(job, artifact.sha256, {"phase": "host_verification"})
        verified = validate_candidate_handoff(job.request, preliminary, payload)
        if verified.audio.sample_count != job.request.spans.render_span.length:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "verified output duration differs from render_span", stage=RunnerStage.HOST_VERIFY)
        return payload, artifact

    def _candidate_handoff(
        self,
        job: RepairGenerationJob,
        record: ExecutionRecord,
        payload: bytes,
    ):
        provenance = {
            "schema_version": "generation-provenance/1.0",
            "job_id": record.job_id,
            "request_id": record.request_id,
            "runner": {"id": record.runner_id, "version": record.runner_version},
            "model_bundle": {"id": record.model_bundle_id, "descriptor_sha256": record.bundle_descriptor_sha256},
            "generation_spec_sha256": record.generation_spec_sha256,
            "staging_manifest_sha256": record.staging_manifest_sha256,
            "asset_execution_manifest_sha256": record.asset_execution_manifest_sha256,
            "execution_envelope_sha256": record.execution_envelope_sha256,
            "execution_record_sha256": record.sha256(),
            "checkpoint_loading_permitted": False,
            "production_approved": False,
        }
        result = self._adapter_result(job, sha256_bytes(payload), provenance)
        return result, validate_candidate_handoff(job.request, result, payload)

    def _adapter_result(self, job: RepairGenerationJob, output_sha256: str, provenance: dict[str, object]) -> AdapterResult:
        request = job.request
        render = request.spans.render_span
        purpose = (
            request.output_purpose
            if isinstance(request, SingingSynthesisRequest)
            else AdapterOutputPurpose.DIRECT_CANDIDATE
        )
        return AdapterResult(
            request_id=request.request_id,
            project_id=request.project_id,
            repair_revision_id=request.repair_revision_id,
            request_manifest_sha256=job.request_manifest_sha256,
            adapter_id=request.adapter_id,
            adapter_descriptor_sha256=request.adapter_descriptor_sha256,
            runtime_manifest_sha256=request.runtime_manifest_sha256,
            output_artifact_hash=output_sha256,
            output_purpose=purpose,
            route=request.route,
            time_map=TimeMap((TimeMapKnot(render.start_sample, 0), TimeMapKnot(render.end_sample, render.length))),
            provenance_json=canonical_json_bytes(provenance).decode("utf-8"),
            effective_parameters_json=request.parameters_json,
            effective_seed=request.seed,
            effective_content_json=(
                canonical_json_bytes({"language": request.language}).decode("utf-8")
                if isinstance(request, SingingSynthesisRequest)
                else "{}"
            ),
            warnings=("synthetic Fake Runner output; not model inference",) if job.runner_id == "fake.v1" else (),
        )

    def _finish_failure(
        self,
        job: RepairGenerationJob,
        workspace: Path,
        manifest: ExecutionManifest,
        execution: ExecutionEnvelope,
        process: ProcessResult,
        failure: GenerationFailureRecord,
    ) -> GenerationOutcome:
        if failure.stage in {RunnerStage.EXECUTE, RunnerStage.VERIFY, RunnerStage.PUBLISH} and manifest.status == JobStatus.PREPARED:
            manifest = manifest.transition(JobStatus.PREFLIGHT_PASSED).transition(JobStatus.RUNNING)
        if failure.stage in {RunnerStage.VERIFY, RunnerStage.PUBLISH} and manifest.status == JobStatus.RUNNING:
            manifest = manifest.transition(JobStatus.WORKER_SUCCEEDED)
        terminal = JobStatus.CANCELLED if failure.code == FailureCode.RUNNER_CANCELLED else JobStatus.FAILED
        manifest = manifest.transition(terminal, failure_code=failure.code)
        self.job_repository.write_status_manifest(workspace, manifest)
        record = self._make_execution_record(
            job,
            manifest,
            execution,
            process,
            status=terminal,
            failure_code=failure.code,
        )
        self.job_repository.write_execution_record(workspace, record)
        return GenerationOutcome(
            job_id=job.job_id,
            status=terminal,
            manifest_relative_path=f"{job.job_id}/manifest.json",
            execution_record_relative_path=f"{job.job_id}/execution-record.json",
            failure=failure,
        )

    def _make_execution_record(
        self,
        job: RepairGenerationJob,
        manifest: ExecutionManifest,
        execution: ExecutionEnvelope,
        process: ProcessResult,
        *,
        status: JobStatus,
        failure_code: FailureCode | None = None,
        output_artifact: ArtifactRecord | None = None,
    ) -> ExecutionRecord:
        return ExecutionRecord(
            schema_version="vocal-repairer.execution-record/1.0",
            job_id=job.job_id,
            request_id=job.request.request_id,
            repair_region_id=job.repair_region_id,
            guide_source_artifact_id=job.guide_source_artifact_id,
            runner_id=job.runner_id,
            runner_version=execution.runner_version,
            model_bundle_id=job.model_bundle.bundle_id,
            bundle_descriptor_sha256=job.model_bundle.descriptor_sha256,
            approval_snapshot_sha256=job.bundle_approval.sha256(),
            runtime_profile_id=job.model_bundle.runtime_profile_id,
            runtime_profile_sha256=job.model_bundle.runtime_profile_sha256,
            request_manifest_sha256=job.request_manifest_sha256,
            generation_spec_sha256=job.generation_spec_sha256,
            staging_manifest_sha256=execution.staging_manifest_sha256,
            asset_execution_manifest_sha256=execution.asset_execution_manifest_sha256,
            execution_envelope_sha256=execution.sha256(),
            launch_manifest_sha256=execution.launch_manifest_sha256,
            manifest_sha256=manifest.sha256(),
            status=status,
            failure_code=failure_code,
            exit_code=process.exit_code,
            started_at=process.started_at,
            finished_at=process.finished_at,
            elapsed_milliseconds=process.elapsed_milliseconds,
            stdout_log="stdout.log",
            stderr_log="stderr.log",
            output_sha256=output_artifact.sha256 if output_artifact else None,
            output_sample_rate=output_artifact.sample_rate if output_artifact else None,
            output_channels=output_artifact.channels if output_artifact else None,
            output_sample_count=output_artifact.sample_count if output_artifact else None,
        )
