from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path
import re
import tempfile

from .contracts import (
    ExecutionManifest,
    ExecutionRecord,
    FailureCode,
    GenerationFailure,
    JobStatus,
    canonical_json_bytes,
)


_JOB_ID = re.compile(r"^job_[0-9a-f]{32}$")
MAX_RECORD_BYTES = 2 * 1024 * 1024


def _write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _write_atomic(path: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class GenerationJobRepository:
    """Machine-local job state kept outside Project history and model runtimes."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.records_root = self.root / "records-by-request"
        self.records_root.mkdir(parents=True, exist_ok=True)

    def create_workspace(self, job_id: str) -> Path:
        if not _JOB_ID.fullmatch(job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job workspace ID is invalid")
        workspace = self.root / job_id
        workspace.mkdir(exist_ok=False)
        for name in ("input", "staging", "quarantine", "verified", "control"):
            (workspace / name).mkdir(exist_ok=False)
        return workspace

    def workspace(self, job_id: str) -> Path:
        if not _JOB_ID.fullmatch(job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job workspace ID is invalid")
        path = (self.root / job_id).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job workspace escapes repository") from exc
        return path

    def write_immutable(self, workspace: Path, relative_name: str, payload: bytes) -> Path:
        allowed = {
            "input/content.wav",
            "staging-manifest.json",
            "asset-execution-manifest.json",
            "launch-manifest.json",
            "execution-envelope.json",
            "verified-manifest.json",
            "stdout.log",
            "stderr.log",
            "execution-record.json",
            "publish-failure.json",
            "verified/candidate.wav",
        }
        if relative_name not in allowed:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job repository file name is not allowlisted")
        path = workspace / Path(relative_name)
        _write_exclusive(path, payload)
        return path

    def write_status_manifest(self, workspace: Path, manifest: ExecutionManifest) -> None:
        _write_atomic(workspace / "manifest.json", manifest.canonical_bytes())

    def write_execution_record(self, workspace: Path, record: ExecutionRecord) -> None:
        if record.status != JobStatus.VERIFIED:
            self.write_immutable(workspace, "execution-record.json", record.canonical_bytes())
            return
        request_key = sha256(record.request_id.encode("utf-8")).hexdigest().upper()
        index_payload = canonical_json_bytes(
            {
                "schema_version": "verified-record-index/1.0",
                "request_id": record.request_id,
                "job_id": record.job_id,
                "execution_record_sha256": record.sha256(),
            }
        )
        index_path = self.records_root / f"{request_key}.json"
        created_index = False
        try:
            _write_exclusive(index_path, index_payload)
            created_index = True
        except FileExistsError:
            if index_path.read_bytes() != index_payload:
                raise GenerationFailure(
                    FailureCode.PUBLISH_FAILED,
                    "request ID already belongs to another verified generation job",
                )
        try:
            self.write_immutable(workspace, "execution-record.json", record.canonical_bytes())
        except Exception:
            if created_index:
                try:
                    if index_path.read_bytes() == index_payload:
                        index_path.unlink()
                except OSError:
                    pass
            raise

    def get_verified_record(self, request_id: str) -> ExecutionRecord:
        if not isinstance(request_id, str) or not request_id:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified record request ID is invalid")
        request_key = sha256(request_id.encode("utf-8")).hexdigest().upper()
        index_path = self.records_root / f"{request_key}.json"
        try:
            index_payload = index_path.read_bytes()
        except FileNotFoundError as exc:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified execution record is missing") from exc
        if len(index_payload) > MAX_RECORD_BYTES:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified record index is oversized")
        from .contracts import strict_json_loads

        index = strict_json_loads(index_payload, field="verified record index")
        if not isinstance(index, dict) or set(index) != {
            "schema_version", "request_id", "job_id", "execution_record_sha256"
        }:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified record index is invalid")
        if index["schema_version"] != "verified-record-index/1.0" or index["request_id"] != request_id:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified record index identity mismatch")
        record_path = self.workspace(index["job_id"]) / "execution-record.json"
        try:
            payload = record_path.read_bytes()
        except FileNotFoundError as exc:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified execution record is missing") from exc
        if len(payload) > MAX_RECORD_BYTES or sha256(payload).hexdigest().upper() != index["execution_record_sha256"]:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified execution record hash mismatch")
        try:
            record = ExecutionRecord.from_json_bytes(payload)
        except (TypeError, ValueError) as exc:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified execution record is invalid") from exc
        if record.status != JobStatus.VERIFIED or record.request_id != request_id:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "execution record is not publishable")
        try:
            verified_manifest_payload = (record_path.parent / "verified-manifest.json").read_bytes()
            current_manifest_payload = (record_path.parent / "manifest.json").read_bytes()
        except FileNotFoundError as exc:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified manifest evidence is missing") from exc
        if (
            len(verified_manifest_payload) > MAX_RECORD_BYTES
            or len(current_manifest_payload) > MAX_RECORD_BYTES
            or sha256(verified_manifest_payload).hexdigest().upper() != record.manifest_sha256
        ):
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified manifest evidence hash mismatch")
        try:
            verified_manifest = ExecutionManifest.from_json_bytes(verified_manifest_payload)
            current_manifest = ExecutionManifest.from_json_bytes(current_manifest_payload)
        except (TypeError, ValueError, GenerationFailure) as exc:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified manifest evidence is invalid") from exc
        if (
            verified_manifest_payload != verified_manifest.canonical_bytes()
            or current_manifest_payload != current_manifest.canonical_bytes()
            or verified_manifest.status != JobStatus.VERIFIED
            or verified_manifest.failure_code is not None
            or len(verified_manifest.output_artifacts) != 1
        ):
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified manifest snapshot is not canonical")
        output = verified_manifest.output_artifacts[0]
        manifest_bindings = (
            (verified_manifest.job_id, record.job_id),
            (verified_manifest.request_id, record.request_id),
            (verified_manifest.repair_region_id, record.repair_region_id),
            (verified_manifest.runner_id, record.runner_id),
            (verified_manifest.model_bundle.bundle_id, record.model_bundle_id),
            (verified_manifest.model_bundle.descriptor_sha256, record.bundle_descriptor_sha256),
            (verified_manifest.bundle_approval.sha256(), record.approval_snapshot_sha256),
            (verified_manifest.model_bundle.runtime_profile_id, record.runtime_profile_id),
            (verified_manifest.model_bundle.runtime_profile_sha256, record.runtime_profile_sha256),
            (verified_manifest.request_manifest_sha256, record.request_manifest_sha256),
            (verified_manifest.generation_spec_sha256, record.generation_spec_sha256),
            (verified_manifest.staging_manifest_sha256, record.staging_manifest_sha256),
            (verified_manifest.asset_execution_manifest_sha256, record.asset_execution_manifest_sha256),
            (output.logical_name, "candidate_audio"),
            (output.relative_path, "verified/candidate.wav"),
            (output.sha256, record.output_sha256),
            (output.sample_rate, record.output_sample_rate),
            (output.channels, record.output_channels),
            (output.sample_count, record.output_sample_count),
        )
        if any(actual != expected for actual, expected in manifest_bindings):
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "verified manifest differs from execution record")
        if current_manifest.status == JobStatus.VERIFIED:
            if current_manifest_payload != verified_manifest_payload:
                raise GenerationFailure(FailureCode.PUBLISH_FAILED, "current verified manifest differs from its snapshot")
        elif current_manifest.status == JobStatus.PUBLISHED:
            verified_dict = verified_manifest.to_dict()
            current_dict = current_manifest.to_dict()
            for field in ("status", "failure_code", "status_history"):
                verified_dict.pop(field)
                current_dict.pop(field)
            verified_history = [event.to_dict() for event in verified_manifest.status_history]
            current_history = [event.to_dict() for event in current_manifest.status_history]
            if (
                current_dict != verified_dict
                or current_manifest.failure_code is not None
                or current_history[:-1] != verified_history
                or current_history[-1]["status"] != JobStatus.PUBLISHED.value
            ):
                raise GenerationFailure(FailureCode.PUBLISH_FAILED, "published manifest breaks verified evidence chain")
        else:
            raise GenerationFailure(FailureCode.PUBLISH_FAILED, "generation job is no longer publishable")
        return record
