"""Integrated model-free proof of the Phase 2-A pre-load contracts.

Only an extensionless synthetic CAS object may cross the retained-handle boundary.
The real checkpoint, model runtime and CUDA are never accepted by this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
import threading
from typing import Any

from ..artifacts import CasExecutionBinding, CasObjectRecord, DurableContentAddressedStore, sha256_bytes
from ..audio import decode_pcm16_wav, encode_pcm16_wav, slice_audio
from ..errors import ValidationError
from .authorization import (
    ApprovedSyntheticAssetPolicy,
    NativeSameHandleAuthorizationBroker,
    SingleUseLoadAuthorization,
)
from .contracts import (
    BundleApprovalScope,
    GenerationOutcome,
    GenerationFailure,
    JobOperation,
    RepairGenerationJob,
    canonical_json_bytes,
    canonical_sha256,
    strict_json_loads,
)
from .external_f0 import ExternalF0InputVerifier, ExternalF0Request
from .media_tools import NETWORK_ISOLATION, PHASE_2A10_NETWORK_BLOCKER
from .process_control import ManagedSubprocessController, _sanitized_environment
from .service import GenerationService


SECURE_FAKE_SCHEMA = "vocal-repairer.secure-fake-preload/1.0"
SECURE_FAKE_EVIDENCE_SCHEMA = "vocal-repairer.secure-fake-consumption/1.0"
_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_FORBIDDEN_MODEL_SUFFIXES = (".pth", ".pt", ".ckpt", ".safetensors", ".onnx", ".index")
_MAX_INPUT_MANIFEST_BYTES = 2 * 1024 * 1024
_MAX_SYNTHETIC_ASSET_BYTES = 16 * 1024 * 1024
_WORKER_MODULE = "vocal_repairer.generation.secure_fake_worker"
_RUNTIME_MANIFEST_SCHEMA = "vocal-repairer.secure-fake-runtime/1.0"
_BUNDLE_MANIFEST_SCHEMA = "vocal-repairer.secure-fake-bundle/1.0"


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValidationError(f"{field} must be uppercase SHA-256")


def _canonical_manifest(payload: bytes, *, field: str) -> dict[str, Any]:
    if not isinstance(payload, bytes) or not payload or len(payload) > _MAX_INPUT_MANIFEST_BYTES:
        raise ValidationError(f"{field} is missing or too large")
    value = strict_json_loads(payload, field=field)
    if not isinstance(value, dict) or canonical_json_bytes(value) != payload:
        raise ValidationError(f"{field} must be one canonical JSON object")
    return value


def _contains_model_path(value: object) -> bool:
    if isinstance(value, str):
        lowered = value.lower()
        return lowered.endswith(_FORBIDDEN_MODEL_SUFFIXES) or any(
            marker in lowered for marker in ("torch.load", "checkpoint_path", "model_path")
        )
    if isinstance(value, dict):
        return any(_contains_model_path(key) or _contains_model_path(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_model_path(item) for item in value)
    return False


def _hash_regular_file(path: Path, *, field: str) -> str:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ValidationError(f"{field} is missing") from exc
    attributes = getattr(metadata, "st_file_attributes", 0)
    if (
        path.is_symlink()
        or bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
        or (hasattr(os.path, "isjunction") and os.path.isjunction(path))
        or not stat.S_ISREG(metadata.st_mode)
        or getattr(metadata, "st_nlink", 1) != 1
    ):
        raise ValidationError(f"{field} must be a non-reparse single-link regular file")
    digest = sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def _qualified_worker_identity() -> tuple[str, str]:
    executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve(strict=True)
    worker = Path(__file__).with_name("secure_fake_worker.py").resolve(strict=True)
    return (
        _hash_regular_file(executable, field="secure fake Python executable"),
        _hash_regular_file(worker, field="secure fake worker module"),
    )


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


@dataclass(frozen=True, slots=True)
class SecureFakePreloadInputs:
    runtime_manifest_bytes: bytes
    model_bundle_manifest_bytes: bytes
    external_f0_request: ExternalF0Request
    external_f0_job_root: Path

    def __post_init__(self) -> None:
        runtime = _canonical_manifest(self.runtime_manifest_bytes, field="secure fake runtime manifest")
        bundle = _canonical_manifest(self.model_bundle_manifest_bytes, field="secure fake bundle manifest")
        if _contains_model_path(runtime) or _contains_model_path(bundle):
            raise ValidationError("secure fake manifests must not contain a model/checkpoint path")
        if not isinstance(self.external_f0_request, ExternalF0Request):
            raise ValidationError("secure fake inputs require a typed external-F0 request")
        if not isinstance(self.external_f0_job_root, Path) or not self.external_f0_job_root.is_absolute():
            raise ValidationError("secure fake external-F0 root must be absolute")
        try:
            root_metadata = self.external_f0_job_root.lstat()
        except FileNotFoundError as exc:
            raise ValidationError("secure fake external-F0 root is missing") from exc
        root_attributes = getattr(root_metadata, "st_file_attributes", 0)
        if (
            self.external_f0_job_root.is_symlink()
            or bool(root_attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
            or (hasattr(os.path, "isjunction") and os.path.isjunction(self.external_f0_job_root))
            or not stat.S_ISDIR(root_metadata.st_mode)
        ):
            raise ValidationError("secure fake external-F0 root must be a non-reparse directory")


@dataclass(frozen=True, slots=True)
class SecureFakePreloadManifest:
    schema_version: str
    job_id: str
    generation_spec_sha256: str
    cas_binding_id: str
    cas_execution_context_sha256: str
    provenance_manifest_sha256: str
    synthetic_asset_sha256: str
    synthetic_asset_byte_size: int
    native_volume_serial_number: int
    native_file_id_128_hex: str
    authorization_token_id: str
    runtime_manifest_sha256: str
    runtime_profile_sha256: str
    python_executable_sha256: str
    worker_module_sha256: str
    worker_mode: str
    model_bundle_manifest_sha256: str
    bundle_descriptor_sha256: str
    external_f0_request_sha256: str
    external_f0_plan_sha256: str
    guide_audio_sha256: str
    f0_payload_sha256: str
    vuv_payload_sha256: str
    rms_payload_sha256: str
    control_source_audio_sha256: str
    network_isolation: str = NETWORK_ISOLATION
    blocker: str = PHASE_2A10_NETWORK_BLOCKER
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "DENIED"

    def __post_init__(self) -> None:
        if self.schema_version != SECURE_FAKE_SCHEMA or not re.fullmatch(r"job_[0-9a-f]{32}", self.job_id):
            raise ValidationError("secure fake preload manifest identity is invalid")
        if not isinstance(self.cas_binding_id, str) or not self.cas_binding_id.startswith("casbind_"):
            raise ValidationError("secure fake CAS binding ID is invalid")
        if not isinstance(self.authorization_token_id, str) or not self.authorization_token_id.startswith("auth_"):
            raise ValidationError("secure fake authorization token ID is invalid")
        for value, field in (
            (self.generation_spec_sha256, "generation spec hash"),
            (self.cas_execution_context_sha256, "CAS execution context hash"),
            (self.provenance_manifest_sha256, "CAS provenance hash"),
            (self.synthetic_asset_sha256, "synthetic asset hash"),
            (self.runtime_manifest_sha256, "runtime manifest artifact hash"),
            (self.runtime_profile_sha256, "runtime profile hash"),
            (self.python_executable_sha256, "Python executable hash"),
            (self.worker_module_sha256, "worker module hash"),
            (self.model_bundle_manifest_sha256, "bundle manifest artifact hash"),
            (self.bundle_descriptor_sha256, "bundle descriptor hash"),
            (self.external_f0_request_sha256, "external-F0 request hash"),
            (self.external_f0_plan_sha256, "external-F0 plan hash"),
            (self.guide_audio_sha256, "Guide hash"),
            (self.f0_payload_sha256, "F0 payload hash"),
            (self.vuv_payload_sha256, "VUV payload hash"),
            (self.rms_payload_sha256, "RMS payload hash"),
            (self.control_source_audio_sha256, "control source hash"),
        ):
            _require_sha256(value, field)
        if not isinstance(self.synthetic_asset_byte_size, int) or self.synthetic_asset_byte_size <= 0:
            raise ValidationError("synthetic asset size is invalid")
        if self.worker_mode not in {"success", "crash", "sleep", "partial_output", "network_violation", "wrong_asset"}:
            raise ValidationError("secure fake worker mode is invalid")
        if not isinstance(self.native_volume_serial_number, int) or self.native_volume_serial_number < 0:
            raise ValidationError("native volume serial is invalid")
        if not isinstance(self.native_file_id_128_hex, str) or not re.fullmatch(r"[0-9A-F]{32}", self.native_file_id_128_hex):
            raise ValidationError("native 128-bit file ID is invalid")
        if self.network_isolation != NETWORK_ISOLATION or self.blocker != PHASE_2A10_NETWORK_BLOCKER:
            raise ValidationError("secure fake preload must preserve the network blocker")
        if self.checkpoint_loading_permitted or self.production_approved or self.load_authority != "DENIED":
            raise ValidationError("secure fake preload cannot grant production load authority")

    def to_dict(self) -> dict[str, object]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: object) -> "SecureFakePreloadManifest":
        expected = {field.name for field in fields(cls)}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("secure fake preload manifest shape is invalid")
        return cls(**value)


@dataclass(frozen=True, slots=True)
class SecureFakeConsumptionEvidence:
    schema_version: str
    preload_manifest_sha256: str
    job_id: str
    worker_process_id: int
    consumed_asset_sha256: str
    consumed_asset_byte_size: int
    native_volume_serial_number: int
    native_file_id_128_hex: str
    runtime_manifest_sha256: str
    python_executable_sha256: str
    worker_module_sha256: str
    model_bundle_manifest_sha256: str
    external_f0_request_sha256: str
    external_f0_plan_sha256: str
    guide_audio_sha256: str
    f0_payload_sha256: str
    vuv_payload_sha256: str
    rms_payload_sha256: str
    network_attempt_detected: bool
    network_isolation: str = NETWORK_ISOLATION
    blocker: str = PHASE_2A10_NETWORK_BLOCKER
    model_loading_performed: bool = False
    checkpoint_deserialization_performed: bool = False
    cuda_model_initialization_performed: bool = False
    rvc_inference_performed: bool = False
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "DENIED"

    def __post_init__(self) -> None:
        if self.schema_version != SECURE_FAKE_EVIDENCE_SCHEMA:
            raise ValidationError("secure fake evidence version is unsupported")
        if not re.fullmatch(r"job_[0-9a-f]{32}", self.job_id):
            raise ValidationError("secure fake evidence job ID is invalid")
        for value, field in (
            (self.preload_manifest_sha256, "preload manifest hash"),
            (self.consumed_asset_sha256, "consumed asset hash"),
            (self.runtime_manifest_sha256, "runtime manifest hash"),
            (self.python_executable_sha256, "Python executable hash"),
            (self.worker_module_sha256, "worker module hash"),
            (self.model_bundle_manifest_sha256, "bundle manifest hash"),
            (self.external_f0_request_sha256, "external-F0 request hash"),
            (self.external_f0_plan_sha256, "external-F0 plan hash"),
            (self.guide_audio_sha256, "Guide hash"),
            (self.f0_payload_sha256, "F0 payload hash"),
            (self.vuv_payload_sha256, "VUV payload hash"),
            (self.rms_payload_sha256, "RMS payload hash"),
        ):
            _require_sha256(value, field)
        if not isinstance(self.worker_process_id, int) or self.worker_process_id <= 0:
            raise ValidationError("secure fake worker PID is invalid")
        if not isinstance(self.consumed_asset_byte_size, int) or self.consumed_asset_byte_size <= 0:
            raise ValidationError("secure fake consumed byte size is invalid")
        if not isinstance(self.native_volume_serial_number, int) or self.native_volume_serial_number < 0:
            raise ValidationError("secure fake native volume identity is invalid")
        if not re.fullmatch(r"[0-9A-F]{32}", self.native_file_id_128_hex):
            raise ValidationError("secure fake native file ID is invalid")
        if self.network_isolation != NETWORK_ISOLATION or self.blocker != PHASE_2A10_NETWORK_BLOCKER:
            raise ValidationError("secure fake evidence must retain the network blocker")
        forbidden = (
            self.model_loading_performed,
            self.checkpoint_deserialization_performed,
            self.cuda_model_initialization_performed,
            self.rvc_inference_performed,
            self.checkpoint_loading_permitted,
            self.production_approved,
        )
        if any(forbidden) or self.load_authority != "DENIED":
            raise ValidationError("secure fake evidence cannot claim a model or production action")

    def to_dict(self) -> dict[str, object]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "SecureFakeConsumptionEvidence":
        value = strict_json_loads(payload, field="secure fake consumption evidence")
        expected = {field.name for field in fields(cls)}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValidationError("secure fake evidence shape is invalid")
        evidence = cls(**value)
        if evidence.canonical_bytes() != payload:
            raise ValidationError("secure fake evidence must use canonical JSON bytes")
        return evidence


@dataclass(frozen=True, slots=True)
class _VerifiedSecureFakeInputs:
    runtime_manifest_bytes: bytes
    model_bundle_manifest_bytes: bytes
    external_f0_request_bytes: bytes
    external_f0_plan_bytes: bytes
    guide_wav_bytes: bytes
    f0_payload_bytes: bytes
    vuv_payload_bytes: bytes
    rms_payload_bytes: bytes
    python_executable_sha256: str
    worker_module_sha256: str


@dataclass(frozen=True, slots=True)
class PreparedSecureFakeAuthorization:
    job: RepairGenerationJob
    cas_binding: CasExecutionBinding
    cas_object: CasObjectRecord
    execution_context: dict[str, str | int]
    policy: ApprovedSyntheticAssetPolicy
    token: SingleUseLoadAuthorization
    manifest: SecureFakePreloadManifest
    runtime_manifest_bytes: bytes
    model_bundle_manifest_bytes: bytes
    external_f0_request_bytes: bytes
    external_f0_plan_bytes: bytes
    guide_wav_bytes: bytes
    f0_payload_bytes: bytes
    vuv_payload_bytes: bytes
    rms_payload_bytes: bytes
    external_f0_request: ExternalF0Request


@dataclass(frozen=True, slots=True)
class SecureFakeRunResult:
    evidence: SecureFakeConsumptionEvidence
    candidate_outcome: GenerationOutcome
    generation_job: RepairGenerationJob


class SecureFakeFailure(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class SecureFakePreloadCoordinator:
    """CAS → retained handle → isolated fake consumer → existing Candidate flow."""

    def __init__(
        self,
        cas: DurableContentAddressedStore,
        authorization: NativeSameHandleAuthorizationBroker,
        generation_service: GenerationService,
        workspace_root: Path,
    ) -> None:
        self.cas = cas
        self.authorization = authorization
        self.generation_service = generation_service
        self.workspace_root = workspace_root.resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._controller = ManagedSubprocessController()
        self._run_claim_lock = threading.Lock()
        self._claimed_authorization_tokens: set[str] = set()

    @staticmethod
    def execution_context(job: RepairGenerationJob) -> dict[str, str]:
        return {
            "schema_version": "vocal-repairer.secure-fake-execution-context/1.0",
            "job_id": job.job_id,
            "generation_spec_sha256": job.generation_spec_sha256,
            "bundle_descriptor_sha256": job.model_bundle.descriptor_sha256,
            "runtime_profile_sha256": job.model_bundle.runtime_profile_sha256,
            "approval_record_sha256": job.bundle_approval.sha256(),
        }

    @staticmethod
    def qualified_worker_identity() -> tuple[str, str]:
        """Return the current Python and standalone worker SHA-256 identities."""

        return _qualified_worker_identity()

    @staticmethod
    def _validate_job(job: RepairGenerationJob, object_record: CasObjectRecord) -> None:
        if (
            job.runner_id != "fake.v1"
            or job.operation != JobOperation.GENERATE
            or job.bundle_approval.approval_scope != BundleApprovalScope.FAKE_EXECUTION
            or job.bundle_approval.production_approved
            or job.bundle_approval.load_authority.value != "denied"
            or job.device_policy.requested_device != "fake"
        ):
            raise SecureFakeFailure("BUNDLE_NOT_APPROVED", "secure fake execution requires denied fake-only approval")
        if object_record.byte_size <= 0 or object_record.byte_size > _MAX_SYNTHETIC_ASSET_BYTES:
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "synthetic CAS object size is outside the qualification limit")
        asset_hashes = {item.logical_name: item.sha256 for item in job.model_bundle.asset_hashes}
        if asset_hashes != {"synthetic.preload.asset": object_record.sha256_digest}:
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "job bundle is not bound to the synthetic CAS object")

    @staticmethod
    def _verified_inputs(job: RepairGenerationJob, inputs: SecureFakePreloadInputs) -> _VerifiedSecureFakeInputs:
        runtime_value = _canonical_manifest(inputs.runtime_manifest_bytes, field="secure fake runtime manifest")
        bundle_value = _canonical_manifest(inputs.model_bundle_manifest_bytes, field="secure fake bundle manifest")
        python_sha256, worker_sha256 = _qualified_worker_identity()
        if set(runtime_value) != {
            "schema_version",
            "runtime_profile_sha256",
            "python_executable_sha256",
            "worker_module",
            "worker_module_sha256",
        } or runtime_value.get("schema_version") != _RUNTIME_MANIFEST_SCHEMA:
            raise SecureFakeFailure("RUNTIME_NOT_READY", "secure fake runtime manifest shape is invalid")
        if set(bundle_value) != {
            "schema_version",
            "bundle_descriptor_sha256",
            "synthetic_asset_sha256",
        } or bundle_value.get("schema_version") != _BUNDLE_MANIFEST_SCHEMA:
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "secure fake bundle manifest shape is invalid")
        if runtime_value.get("runtime_profile_sha256") != job.model_bundle.runtime_profile_sha256:
            raise SecureFakeFailure("RUNTIME_NOT_READY", "runtime manifest is bound to another runtime profile")
        if (
            runtime_value.get("python_executable_sha256") != python_sha256
            or runtime_value.get("worker_module") != _WORKER_MODULE
            or runtime_value.get("worker_module_sha256") != worker_sha256
        ):
            raise SecureFakeFailure("RUNTIME_NOT_READY", "secure fake runtime entrypoint identity mismatch")
        if bundle_value.get("bundle_descriptor_sha256") != job.model_bundle.descriptor_sha256:
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "bundle manifest is bound to another descriptor")
        if bundle_value.get("synthetic_asset_sha256") != dict(
            (item.logical_name, item.sha256) for item in job.model_bundle.asset_hashes
        ).get("synthetic.preload.asset"):
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "bundle manifest is bound to another synthetic asset")
        request = inputs.external_f0_request
        localized_guide = encode_pcm16_wav(
            slice_audio(decode_pcm16_wav(job.guide_wav), job.guide_crop_span)
        )
        if (
            request.bundle_id != job.model_bundle.bundle_id
            or request.bundle_descriptor_sha256 != job.model_bundle.descriptor_sha256
            or request.guide_audio_sha256 != sha256_bytes(localized_guide)
        ):
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "external-F0 request is bound to another job input")
        verified = ExternalF0InputVerifier.verify(request, inputs.external_f0_job_root)
        guide_bytes = verified.guide_path.read_bytes()
        if guide_bytes != localized_guide:
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "verified Guide differs from the frozen localized job Guide")
        plan_bytes = canonical_json_bytes(asdict(verified.tensor_plan))
        return _VerifiedSecureFakeInputs(
            inputs.runtime_manifest_bytes,
            inputs.model_bundle_manifest_bytes,
            request.canonical_bytes(),
            plan_bytes,
            guide_bytes,
            verified.f0_path.read_bytes(),
            verified.vuv_path.read_bytes(),
            verified.rms_path.read_bytes(),
            python_sha256,
            worker_sha256,
        )

    @classmethod
    def build_execution_context(
        cls,
        job: RepairGenerationJob,
        *,
        inputs: SecureFakePreloadInputs,
        cas_object: CasObjectRecord,
        worker_mode: str = "success",
    ) -> dict[str, str | int]:
        """Build the complete CAS/native authorization context without loading a model."""

        cls._validate_job(job, cas_object)
        if worker_mode not in {"success", "crash", "sleep", "partial_output", "network_violation", "wrong_asset"}:
            raise SecureFakeFailure("INVALID_REQUEST", "secure fake worker mode is invalid")
        verified = cls._verified_inputs(job, inputs)
        return {
            **cls.execution_context(job),
            "synthetic_asset_sha256": cas_object.sha256_digest,
            "synthetic_asset_byte_size": cas_object.byte_size,
            "provenance_manifest_sha256": cas_object.provenance_manifest_sha256,
            "runtime_manifest_sha256": sha256_bytes(verified.runtime_manifest_bytes),
            "model_bundle_manifest_sha256": sha256_bytes(verified.model_bundle_manifest_bytes),
            "external_f0_request_sha256": sha256_bytes(verified.external_f0_request_bytes),
            "external_f0_plan_sha256": sha256_bytes(verified.external_f0_plan_bytes),
            "guide_audio_sha256": sha256_bytes(verified.guide_wav_bytes),
            "f0_payload_sha256": sha256_bytes(verified.f0_payload_bytes),
            "vuv_payload_sha256": sha256_bytes(verified.vuv_payload_bytes),
            "rms_payload_sha256": sha256_bytes(verified.rms_payload_bytes),
            "python_executable_sha256": verified.python_executable_sha256,
            "worker_module_sha256": verified.worker_module_sha256,
            "worker_mode": worker_mode,
            "network_isolation": NETWORK_ISOLATION,
            "network_blocker": PHASE_2A10_NETWORK_BLOCKER,
        }

    def prepare(
        self,
        job: RepairGenerationJob,
        *,
        cas_binding_id: str,
        cas_object: CasObjectRecord,
        inputs: SecureFakePreloadInputs,
        worker_mode: str = "success",
        ttl_milliseconds: int = 30_000,
        now_unix_ms: int | None = None,
    ) -> PreparedSecureFakeAuthorization:
        context = self.build_execution_context(
            job,
            inputs=inputs,
            cas_object=cas_object,
            worker_mode=worker_mode,
        )
        record, binding = self.cas.consume_execution_binding(
            cas_binding_id,
            execution_context=context,
            expected_purpose="phase2a10.secure_fake",
        )
        if record.to_portable_dict() != cas_object.to_portable_dict() or binding.status != "REVOKED":
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "consumed CAS binding identity mismatch")
        verified = self._verified_inputs(job, inputs)
        relative_path = record.path.relative_to(self.cas.root).as_posix()
        authorization_identity = canonical_sha256({
            "execution_context": context,
            "cas_binding_id": binding.binding_id,
            "cas_binding_revoked_at": binding.revoked_at,
        })
        policy = ApprovedSyntheticAssetPolicy(
            asset_id="secure_fake_preload_asset",
            approved_root=self.cas.root,
            relative_asset_path=relative_path,
            asset_sha256=record.sha256_digest,
            execution_identity_sha256=authorization_identity,
            approval_record_sha256=job.bundle_approval.sha256(),
        )
        token = self.authorization.issue(
            policy,
            job_id=job.job_id,
            approval_confirmed=True,
            ttl_milliseconds=ttl_milliseconds,
            now_unix_ms=now_unix_ms,
        )
        try:
            native = self.authorization.get_issued_snapshot(
                token,
                policy,
                job_id=job.job_id,
                now_unix_ms=now_unix_ms,
            )
            if native.native_volume_serial_number is None or native.native_file_id_128_hex is None:
                raise SecureFakeFailure("AUTHORIZATION_INVALID", "native file identity is unavailable")
            manifest = SecureFakePreloadManifest(
                schema_version=SECURE_FAKE_SCHEMA,
                job_id=job.job_id,
                generation_spec_sha256=job.generation_spec_sha256,
                cas_binding_id=binding.binding_id,
                cas_execution_context_sha256=binding.execution_context_sha256,
                provenance_manifest_sha256=binding.provenance_manifest_sha256,
                synthetic_asset_sha256=record.sha256_digest,
                synthetic_asset_byte_size=record.byte_size,
                native_volume_serial_number=native.native_volume_serial_number,
                native_file_id_128_hex=native.native_file_id_128_hex,
                authorization_token_id=token.token_id,
                runtime_manifest_sha256=sha256_bytes(verified.runtime_manifest_bytes),
                runtime_profile_sha256=job.model_bundle.runtime_profile_sha256,
                python_executable_sha256=verified.python_executable_sha256,
                worker_module_sha256=verified.worker_module_sha256,
                worker_mode=worker_mode,
                model_bundle_manifest_sha256=sha256_bytes(verified.model_bundle_manifest_bytes),
                bundle_descriptor_sha256=job.model_bundle.descriptor_sha256,
                external_f0_request_sha256=sha256_bytes(verified.external_f0_request_bytes),
                external_f0_plan_sha256=sha256_bytes(verified.external_f0_plan_bytes),
                guide_audio_sha256=sha256_bytes(verified.guide_wav_bytes),
                f0_payload_sha256=sha256_bytes(verified.f0_payload_bytes),
                vuv_payload_sha256=sha256_bytes(verified.vuv_payload_bytes),
                rms_payload_sha256=sha256_bytes(verified.rms_payload_bytes),
                control_source_audio_sha256=inputs.external_f0_request.control_source_audio_sha256,
            )
        except Exception:
            self.authorization.revoke(token.token_id)
            raise
        return PreparedSecureFakeAuthorization(
            job,
            binding,
            record,
            context,
            policy,
            token,
            manifest,
            verified.runtime_manifest_bytes,
            verified.model_bundle_manifest_bytes,
            verified.external_f0_request_bytes,
            verified.external_f0_plan_bytes,
            verified.guide_wav_bytes,
            verified.f0_payload_bytes,
            verified.vuv_payload_bytes,
            verified.rms_payload_bytes,
            inputs.external_f0_request,
        )

    def _validate_prepared_authorization(
        self,
        prepared: PreparedSecureFakeAuthorization,
        *,
        now_unix_ms: int | None,
    ) -> None:
        """Rebuild every token-bound value before a prepared execution is used.

        ``frozen=True`` prevents ordinary mutation but is not an authorization
        boundary: callers can construct a new instance with ``dataclasses.replace``.
        The retained native handle therefore remains authoritative and every
        replaceable job/context/manifest field is checked against its HMAC-bound
        policy immediately before launch.
        """

        if not isinstance(prepared, PreparedSecureFakeAuthorization):
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared authorization type is invalid")
        self._validate_job(prepared.job, prepared.cas_object)
        if prepared.cas_binding.purpose != "phase2a10.secure_fake":
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared CAS purpose is invalid")
        if prepared.external_f0_request.canonical_bytes() != prepared.external_f0_request_bytes:
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared external-F0 request was replaced")
        if (
            prepared.cas_binding.object_sha256 != prepared.cas_object.sha256_digest
            or prepared.cas_binding.provenance_manifest_sha256
            != prepared.cas_object.provenance_manifest_sha256
            or prepared.cas_binding.status != "REVOKED"
            or prepared.cas_binding.revoked_at is None
        ):
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "prepared CAS identity is inconsistent")

        python_sha256, worker_sha256 = _qualified_worker_identity()
        expected_context: dict[str, str | int] = {
            **self.execution_context(prepared.job),
            "synthetic_asset_sha256": prepared.cas_object.sha256_digest,
            "synthetic_asset_byte_size": prepared.cas_object.byte_size,
            "provenance_manifest_sha256": prepared.cas_object.provenance_manifest_sha256,
            "runtime_manifest_sha256": sha256_bytes(prepared.runtime_manifest_bytes),
            "model_bundle_manifest_sha256": sha256_bytes(prepared.model_bundle_manifest_bytes),
            "external_f0_request_sha256": sha256_bytes(prepared.external_f0_request_bytes),
            "external_f0_plan_sha256": sha256_bytes(prepared.external_f0_plan_bytes),
            "guide_audio_sha256": sha256_bytes(prepared.guide_wav_bytes),
            "f0_payload_sha256": sha256_bytes(prepared.f0_payload_bytes),
            "vuv_payload_sha256": sha256_bytes(prepared.vuv_payload_bytes),
            "rms_payload_sha256": sha256_bytes(prepared.rms_payload_bytes),
            "python_executable_sha256": python_sha256,
            "worker_module_sha256": worker_sha256,
            "worker_mode": prepared.manifest.worker_mode,
            "network_isolation": NETWORK_ISOLATION,
            "network_blocker": PHASE_2A10_NETWORK_BLOCKER,
        }
        if prepared.execution_context != expected_context:
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared execution context was replaced")
        if prepared.cas_binding.execution_context_sha256 != canonical_sha256(expected_context):
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared CAS context hash is inconsistent")

        relative_path = prepared.cas_object.path.relative_to(self.cas.root).as_posix()
        authorization_identity = canonical_sha256({
            "execution_context": expected_context,
            "cas_binding_id": prepared.cas_binding.binding_id,
            "cas_binding_revoked_at": prepared.cas_binding.revoked_at,
        })
        expected_policy = ApprovedSyntheticAssetPolicy(
            asset_id="secure_fake_preload_asset",
            approved_root=self.cas.root,
            relative_asset_path=relative_path,
            asset_sha256=prepared.cas_object.sha256_digest,
            execution_identity_sha256=authorization_identity,
            approval_record_sha256=prepared.job.bundle_approval.sha256(),
        )
        if prepared.policy != expected_policy:
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared authorization policy was replaced")

        snapshot = self.authorization.get_issued_snapshot(
            prepared.token,
            expected_policy,
            job_id=prepared.job.job_id,
            now_unix_ms=now_unix_ms,
        )
        if snapshot.native_volume_serial_number is None or snapshot.native_file_id_128_hex is None:
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared native identity is unavailable")
        expected_manifest = SecureFakePreloadManifest(
            schema_version=SECURE_FAKE_SCHEMA,
            job_id=prepared.job.job_id,
            generation_spec_sha256=prepared.job.generation_spec_sha256,
            cas_binding_id=prepared.cas_binding.binding_id,
            cas_execution_context_sha256=prepared.cas_binding.execution_context_sha256,
            provenance_manifest_sha256=prepared.cas_binding.provenance_manifest_sha256,
            synthetic_asset_sha256=prepared.cas_object.sha256_digest,
            synthetic_asset_byte_size=prepared.cas_object.byte_size,
            native_volume_serial_number=snapshot.native_volume_serial_number,
            native_file_id_128_hex=snapshot.native_file_id_128_hex,
            authorization_token_id=prepared.token.token_id,
            runtime_manifest_sha256=expected_context["runtime_manifest_sha256"],
            runtime_profile_sha256=prepared.job.model_bundle.runtime_profile_sha256,
            python_executable_sha256=python_sha256,
            worker_module_sha256=worker_sha256,
            worker_mode=prepared.manifest.worker_mode,
            model_bundle_manifest_sha256=expected_context["model_bundle_manifest_sha256"],
            bundle_descriptor_sha256=prepared.job.model_bundle.descriptor_sha256,
            external_f0_request_sha256=expected_context["external_f0_request_sha256"],
            external_f0_plan_sha256=expected_context["external_f0_plan_sha256"],
            guide_audio_sha256=expected_context["guide_audio_sha256"],
            f0_payload_sha256=expected_context["f0_payload_sha256"],
            vuv_payload_sha256=expected_context["vuv_payload_sha256"],
            rms_payload_sha256=expected_context["rms_payload_sha256"],
            control_source_audio_sha256=prepared.external_f0_request.control_source_audio_sha256,
        )
        if prepared.manifest != expected_manifest:
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared preload manifest was replaced")

    @staticmethod
    def _stage(prepared: PreparedSecureFakeAuthorization, workspace: Path) -> Path:
        partial = workspace / "inputs.partial"
        final = workspace / "inputs"
        partial.mkdir(parents=False, exist_ok=False)
        _write_exclusive(partial / "runtime-manifest.json", prepared.runtime_manifest_bytes)
        _write_exclusive(partial / "model-bundle.json", prepared.model_bundle_manifest_bytes)
        _write_exclusive(partial / "external-f0-request.json", prepared.external_f0_request_bytes)
        _write_exclusive(partial / "external-f0-plan.json", prepared.external_f0_plan_bytes)
        paths = prepared.external_f0_request.paths
        for relative, payload in (
            (paths.guide_wav, prepared.guide_wav_bytes),
            (paths.f0, prepared.f0_payload_bytes),
            (paths.vuv, prepared.vuv_payload_bytes),
            (paths.rms, prepared.rms_payload_bytes),
        ):
            _write_exclusive(partial / Path(*Path(relative).parts), payload)
        # Manifest last; the complete directory becomes visible in one rename.
        _write_exclusive(partial / "preload-manifest.json", prepared.manifest.canonical_bytes())
        os.replace(partial, final)
        return final

    @staticmethod
    def _read_evidence(path: Path) -> bytes:
        try:
            metadata = path.lstat()
        except FileNotFoundError as exc:
            raise SecureFakeFailure("WORKER_PROTOCOL_ERROR", "secure fake evidence is missing") from exc
        attributes = getattr(metadata, "st_file_attributes", 0)
        if (
            path.is_symlink()
            or bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
            or (hasattr(os.path, "isjunction") and os.path.isjunction(path))
            or not stat.S_ISREG(metadata.st_mode)
            or getattr(metadata, "st_nlink", 1) != 1
            or metadata.st_size <= 0
            or metadata.st_size > _MAX_INPUT_MANIFEST_BYTES
        ):
            raise SecureFakeFailure("WORKER_PROTOCOL_ERROR", "secure fake evidence file is invalid")
        payload = path.read_bytes()
        if len(payload) != metadata.st_size:
            raise SecureFakeFailure("WORKER_PROTOCOL_ERROR", "secure fake evidence changed while reading")
        return payload

    @staticmethod
    def _environment(workspace: Path) -> dict[str, str]:
        environment = _sanitized_environment()
        environment.update({
            "TEMP": str(workspace),
            "TMP": str(workspace),
            "CUDA_VISIBLE_DEVICES": "-1",
            "VOCAL_REPAIRER_CHECKPOINT_LOADING_PERMITTED": "0",
            "VOCAL_REPAIRER_PRODUCTION_APPROVED": "0",
            "VOCAL_REPAIRER_LOAD_AUTHORITY": "DENIED",
            "VOCAL_REPAIRER_NETWORK_ISOLATION": NETWORK_ISOLATION,
            "VOCAL_REPAIRER_NETWORK_BLOCKER": PHASE_2A10_NETWORK_BLOCKER,
        })
        return environment

    def run(
        self,
        prepared: PreparedSecureFakeAuthorization,
        *,
        worker_mode: str | None = None,
        timeout_seconds: float = 10.0,
        cancellation: threading.Event | None = None,
        now_unix_ms: int | None = None,
    ) -> SecureFakeRunResult:
        """Claim one prepared authorization and burn it on every terminal path."""

        if not isinstance(prepared, PreparedSecureFakeAuthorization):
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "prepared authorization type is invalid")
        token_id = prepared.token.token_id
        with self._run_claim_lock:
            if token_id in self._claimed_authorization_tokens:
                raise SecureFakeFailure("JOB_REPLAY_REJECTED", "prepared authorization was already claimed")
            self._claimed_authorization_tokens.add(token_id)
        try:
            self._validate_prepared_authorization(prepared, now_unix_ms=now_unix_ms)
            return self._run_claimed(
                prepared,
                worker_mode=worker_mode,
                timeout_seconds=timeout_seconds,
                cancellation=cancellation,
                now_unix_ms=now_unix_ms,
            )
        except BaseException:
            # If native consumption has already happened this is a harmless no-op;
            # otherwise it closes the retained handle and burns the token.
            self.authorization.revoke(token_id)
            raise

    def _run_claimed(
        self,
        prepared: PreparedSecureFakeAuthorization,
        *,
        worker_mode: str | None = None,
        timeout_seconds: float = 10.0,
        cancellation: threading.Event | None = None,
        now_unix_ms: int | None = None,
    ) -> SecureFakeRunResult:
        selected_mode = prepared.manifest.worker_mode
        if worker_mode is not None and worker_mode != selected_mode:
            self.authorization.revoke(prepared.token.token_id)
            raise SecureFakeFailure("AUTHORIZATION_INVALID", "worker mode differs from the authorized execution")
        current_binding = self.cas.binding_status(prepared.cas_binding.binding_id)
        if current_binding != prepared.cas_binding or current_binding.status != "REVOKED":
            self.authorization.revoke(prepared.token.token_id)
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "consumed CAS binding identity changed")
        if _qualified_worker_identity() != (
            prepared.manifest.python_executable_sha256,
            prepared.manifest.worker_module_sha256,
        ):
            raise SecureFakeFailure("RUNTIME_NOT_READY", "secure fake runtime entrypoint changed after authorization")
        workspace = self.workspace_root / prepared.job.job_id
        try:
            workspace.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise SecureFakeFailure("JOB_REPLAY_REJECTED", "secure fake job workspace already exists") from exc
        try:
            input_root = self._stage(prepared, workspace)
        except Exception:
            self.authorization.revoke(prepared.token.token_id)
            raise

        try:
            lease = self.authorization.consume_for_verified_handle(
                prepared.token,
                prepared.policy,
                job_id=prepared.job.job_id,
                now_unix_ms=now_unix_ms,
            )
        except Exception:
            raise
        try:
            if sys.platform != "win32":
                raise SecureFakeFailure("AUTHORIZATION_INVALID", "secure fake native handle handoff requires Windows")
            with lease.duplicate_for_child_handoff() as handoff:
                result = self._controller.run(
                    (
                        str(Path(getattr(sys, "_base_executable", sys.executable)).resolve(strict=True)),
                        "-I",
                        "-S",
                        "-B",
                        str(Path(__file__).with_name("secure_fake_worker.py").resolve(strict=True)),
                        str(input_root),
                        str(handoff.native_handle),
                        prepared.manifest.sha256(),
                        selected_mode,
                    ),
                    work_directory=workspace,
                    environment=self._environment(workspace),
                    timeout_seconds=timeout_seconds,
                    cancellation=cancellation,
                    inherited_handles=(handoff.native_handle,),
                    redacted_paths=(self.cas.root, self.workspace_root),
                )
        finally:
            lease.close()

        evidence_path = workspace / "consumption-evidence.json"
        if result.controller_failure is not None:
            raise SecureFakeFailure(result.controller_failure.value, "secure fake worker did not complete")
        if selected_mode == "network_violation":
            if evidence_path.is_file():
                evidence = SecureFakeConsumptionEvidence.from_json_bytes(self._read_evidence(evidence_path))
                if evidence.network_attempt_detected:
                    raise SecureFakeFailure("NETWORK_POLICY_VIOLATION", "fake worker network attempt was detected")
            raise SecureFakeFailure("WORKER_PROTOCOL_ERROR", "network violation evidence is missing")
        if result.exit_code != 0:
            raise SecureFakeFailure("RUNNER_CRASH", "secure fake worker exited abnormally")
        try:
            evidence = SecureFakeConsumptionEvidence.from_json_bytes(self._read_evidence(evidence_path))
        except (FileNotFoundError, ValidationError, GenerationFailure) as exc:
            raise SecureFakeFailure("WORKER_PROTOCOL_ERROR", "secure fake consumption evidence is invalid") from exc
        expected = prepared.manifest
        if (
            evidence.preload_manifest_sha256 != expected.sha256()
            or evidence.job_id != expected.job_id
            or evidence.worker_process_id != result.process_id
            or evidence.consumed_asset_sha256 != expected.synthetic_asset_sha256
            or evidence.consumed_asset_byte_size != expected.synthetic_asset_byte_size
            or evidence.native_volume_serial_number != expected.native_volume_serial_number
            or evidence.native_file_id_128_hex != expected.native_file_id_128_hex
            or evidence.runtime_manifest_sha256 != expected.runtime_manifest_sha256
            or evidence.python_executable_sha256 != expected.python_executable_sha256
            or evidence.worker_module_sha256 != expected.worker_module_sha256
            or evidence.model_bundle_manifest_sha256 != expected.model_bundle_manifest_sha256
            or evidence.external_f0_request_sha256 != expected.external_f0_request_sha256
            or evidence.external_f0_plan_sha256 != expected.external_f0_plan_sha256
            or evidence.guide_audio_sha256 != expected.guide_audio_sha256
            or evidence.f0_payload_sha256 != expected.f0_payload_sha256
            or evidence.vuv_payload_sha256 != expected.vuv_payload_sha256
            or evidence.rms_payload_sha256 != expected.rms_payload_sha256
            or evidence.network_attempt_detected
        ):
            raise SecureFakeFailure("ASSET_IDENTITY_MISMATCH", "secure fake worker evidence does not match the prepared execution")

        # Execute exactly the job bound into the CAS context, preload manifest,
        # and retained-handle authorization.  Consumption evidence is returned
        # separately so it cannot mutate the authorized generation spec.
        outcome = self.generation_service.run(prepared.job, cancellation=cancellation)
        return SecureFakeRunResult(evidence, outcome, prepared.job)
