from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from hashlib import sha256
import json
import math
import re
from typing import Any

from ..adapters import (
    AdapterOutputPurpose,
    FrozenAdapterRequest,
    SingingSynthesisRequest,
    VoiceConversionRequest,
    adapter_request_manifest_payload,
    adapter_request_manifest_sha256,
)
from ..audio import decode_pcm16_wav
from ..artifacts import sha256_bytes
from ..domain import RepairSpans, SampleSpan, utc_now


MANIFEST_SCHEMA_VERSION = "vocal-repairer.execution-manifest/1.0"
WORKER_PROTOCOL_VERSION = "vocal-repairer.worker/1.0"
RUNNER_CONTRACT_VERSION = "1.0"
MAX_GUIDE_BYTES = 512 * 1024 * 1024
RUNNER_VERSIONS = {
    "fake.v1": "1.0.0",
    "strict_rvc_preflight.v1": "0.1.0-preflight",
}

_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_LOGICAL_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_JOB_ID = re.compile(r"^job_[0-9a-f]{32}$")
_REPAIR_ID = re.compile(r"^repair_[0-9a-f]{32}$")
_RELATIVE_FILE = re.compile(r"^[a-z][a-z0-9_-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be uppercase SHA-256")


def _require_logical_name(value: str, field: str) -> None:
    if not isinstance(value, str) or not _LOGICAL_NAME.fullmatch(value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} is invalid")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(payload: str | bytes, *, field: str = "JSON") -> Any:
    try:
        return json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (TypeError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} is invalid") from exc


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "value is not canonical JSON") from exc


def canonical_sha256(value: Any) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest().upper()


class FailureCode(StrEnum):
    BUNDLE_NOT_APPROVED = "BUNDLE_NOT_APPROVED"
    ASSET_IDENTITY_MISMATCH = "ASSET_IDENTITY_MISMATCH"
    RUNTIME_NOT_READY = "RUNTIME_NOT_READY"
    DEVICE_UNAVAILABLE = "DEVICE_UNAVAILABLE"
    INVALID_REQUEST = "INVALID_REQUEST"
    INVALID_SPAN = "INVALID_SPAN"
    INPUT_ARTIFACT_MISSING = "INPUT_ARTIFACT_MISSING"
    ASSET_MISSING = "ASSET_MISSING"
    OUTPUT_ARTIFACT_INVALID = "OUTPUT_ARTIFACT_INVALID"
    RUNNER_TIMEOUT = "RUNNER_TIMEOUT"
    RUNNER_CANCELLED = "RUNNER_CANCELLED"
    RUNNER_CRASH = "RUNNER_CRASH"
    RUNNER_TERMINATION_FAILED = "RUNNER_TERMINATION_FAILED"
    VERIFY_FAILED = "VERIFY_FAILED"
    PUBLISH_FAILED = "PUBLISH_FAILED"
    MODEL_LOADING_BLOCKED = "MODEL_LOADING_BLOCKED"
    WORKER_PROTOCOL_ERROR = "WORKER_PROTOCOL_ERROR"
    SEPARATION_BACKEND_UNAVAILABLE = "SEPARATION_BACKEND_UNAVAILABLE"
    AUTHORIZATION_INVALID = "AUTHORIZATION_INVALID"
    AUTHORIZATION_EXPIRED = "AUTHORIZATION_EXPIRED"
    AUTHORIZATION_REUSED = "AUTHORIZATION_REUSED"


class JobStatus(StrEnum):
    CREATED = "created"
    PREPARED = "prepared"
    PREFLIGHT_PASSED = "preflight_passed"
    RUNNING = "running"
    WORKER_SUCCEEDED = "worker_succeeded"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    PUBLISHED = "published"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobOperation(StrEnum):
    GENERATE = "generate"
    PREFLIGHT = "preflight"


class RunnerStage(StrEnum):
    PREPARE = "prepare"
    PREFLIGHT = "preflight"
    EXECUTE = "execute"
    VERIFY = "verify"
    PUBLISH = "publish"
    HOST_VERIFY = "host_verify"
    CANDIDATE_PUBLISH = "candidate_publish"
    PROCESS = "process"


class BundleApprovalScope(StrEnum):
    DENIED = "denied"
    PREFLIGHT_ONLY = "preflight_only"
    FAKE_EXECUTION = "fake_execution"


class LoadAuthority(StrEnum):
    DENIED = "denied"
    PENDING_USER_APPROVAL = "pending_user_approval"
    APPROVED = "approved"


@dataclass(frozen=True, slots=True)
class GenerationFailureRecord:
    code: FailureCode
    stage: RunnerStage
    message: str
    retryable: bool = False
    details: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.code, FailureCode) or not isinstance(self.stage, RunnerStage):
            raise ValueError("failure record must use typed code and stage")
        if not isinstance(self.message, str) or not self.message or len(self.message) > 512:
            raise ValueError("failure message is invalid")
        if not isinstance(self.retryable, bool):
            raise ValueError("failure retryable flag must be boolean")
        if not isinstance(self.details, tuple):
            raise ValueError("failure details must be immutable")
        names: set[str] = set()
        for name, value in self.details:
            if not _LOGICAL_NAME.fullmatch(name) or name in names or not isinstance(value, str):
                raise ValueError("failure details are invalid")
            if len(value) > 512:
                raise ValueError("failure detail value is too long")
            names.add(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "stage": self.stage.value,
            "message": self.message,
            "retryable": self.retryable,
            "details": {name: value for name, value in self.details},
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GenerationFailureRecord":
        if not isinstance(value, dict) or set(value) != {
            "code",
            "stage",
            "message",
            "retryable",
            "details",
        }:
            raise ValueError("worker failure record has an invalid shape")
        details = value["details"]
        if not isinstance(details, dict):
            raise ValueError("worker failure details must be an object")
        if any(not isinstance(name, str) or not isinstance(item, str) for name, item in details.items()):
            raise ValueError("worker failure details must contain strings")
        return cls(
            code=FailureCode(value["code"]),
            stage=RunnerStage(value["stage"]),
            message=value["message"],
            retryable=value["retryable"],
            details=tuple(sorted(details.items())),
        )


class GenerationFailure(Exception):
    def __init__(
        self,
        code: FailureCode,
        message: str,
        *,
        stage: RunnerStage = RunnerStage.PREPARE,
        retryable: bool = False,
        details: dict[str, str] | None = None,
    ) -> None:
        self.record = GenerationFailureRecord(
            code=code,
            stage=stage,
            message=message,
            retryable=retryable,
            details=tuple(sorted((details or {}).items())),
        )
        super().__init__(message)

    @property
    def code(self) -> FailureCode:
        return self.record.code


@dataclass(frozen=True, slots=True)
class AssetBinding:
    logical_name: str
    sha256: str

    def __post_init__(self) -> None:
        _require_logical_name(self.logical_name, "asset logical name")
        _require_sha256(self.sha256, f"asset {self.logical_name} hash")

    def to_dict(self) -> dict[str, str]:
        return {"logical_name": self.logical_name, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AssetBinding":
        if not isinstance(value, dict) or set(value) != {"logical_name", "sha256"}:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset binding is invalid")
        return cls(logical_name=value["logical_name"], sha256=value["sha256"])


@dataclass(frozen=True, slots=True)
class ModelBundleReference:
    bundle_id: str
    descriptor_sha256: str
    asset_hashes: tuple[AssetBinding, ...]
    runtime_profile_id: str
    runtime_profile_sha256: str

    def __post_init__(self) -> None:
        _require_logical_name(self.bundle_id, "bundle_id")
        _require_logical_name(self.runtime_profile_id, "runtime_profile_id")
        _require_sha256(self.descriptor_sha256, "bundle descriptor hash")
        _require_sha256(self.runtime_profile_sha256, "runtime profile hash")
        if not isinstance(self.asset_hashes, tuple) or not self.asset_hashes:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle assets must be immutable and non-empty")
        if any(not isinstance(asset, AssetBinding) for asset in self.asset_hashes):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle assets must use AssetBinding")
        names = [asset.logical_name for asset in self.asset_hashes]
        if len(set(names)) != len(names):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle asset names must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "descriptor_sha256": self.descriptor_sha256,
            "asset_hashes": [item.to_dict() for item in sorted(self.asset_hashes, key=lambda item: item.logical_name)],
            "runtime_profile_id": self.runtime_profile_id,
            "runtime_profile_sha256": self.runtime_profile_sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ModelBundleReference":
        expected = {
            "bundle_id",
            "descriptor_sha256",
            "asset_hashes",
            "runtime_profile_id",
            "runtime_profile_sha256",
        }
        if not isinstance(value, dict) or set(value) != expected or not isinstance(value["asset_hashes"], list):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "model bundle reference is invalid")
        return cls(
            bundle_id=value["bundle_id"],
            descriptor_sha256=value["descriptor_sha256"],
            asset_hashes=tuple(AssetBinding.from_dict(item) for item in value["asset_hashes"]),
            runtime_profile_id=value["runtime_profile_id"],
            runtime_profile_sha256=value["runtime_profile_sha256"],
        )


@dataclass(frozen=True, slots=True)
class BundleApprovalSnapshot:
    bundle_descriptor_sha256: str
    runtime_profile_sha256: str
    approval_scope: BundleApprovalScope
    approved_by: str | None
    load_authority: LoadAuthority = LoadAuthority.DENIED
    production_approved: bool = False

    def __post_init__(self) -> None:
        _require_sha256(self.bundle_descriptor_sha256, "approval bundle descriptor hash")
        _require_sha256(self.runtime_profile_sha256, "approval runtime profile hash")
        if not isinstance(self.approval_scope, BundleApprovalScope) or not isinstance(
            self.load_authority, LoadAuthority
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle approval state is invalid")
        if self.approval_scope == BundleApprovalScope.DENIED:
            if self.approved_by is not None:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "denied bundle cannot name an approver")
        elif self.approved_by != "user":
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "bundle approval must come from the user")
        if not isinstance(self.production_approved, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "production approval must be boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_descriptor_sha256": self.bundle_descriptor_sha256,
            "runtime_profile_sha256": self.runtime_profile_sha256,
            "approval_scope": self.approval_scope.value,
            "approved_by": self.approved_by,
            "load_authority": self.load_authority.value,
            "production_approved": self.production_approved,
        }

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BundleApprovalSnapshot":
        expected = {
            "bundle_descriptor_sha256",
            "runtime_profile_sha256",
            "approval_scope",
            "approved_by",
            "load_authority",
            "production_approved",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle approval snapshot is invalid")
        return cls(
            bundle_descriptor_sha256=value["bundle_descriptor_sha256"],
            runtime_profile_sha256=value["runtime_profile_sha256"],
            approval_scope=BundleApprovalScope(value["approval_scope"]),
            approved_by=value["approved_by"],
            load_authority=LoadAuthority(value["load_authority"]),
            production_approved=value["production_approved"],
        )


@dataclass(frozen=True, slots=True)
class RuntimePreflightEvidence:
    runtime_profile_id: str
    runtime_profile_sha256: str
    runtime_exists: bool
    required_packages_present: bool
    available_devices: tuple[str, ...]
    declared_asset_names: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_logical_name(self.runtime_profile_id, "runtime evidence profile_id")
        _require_sha256(self.runtime_profile_sha256, "runtime evidence profile hash")
        if not isinstance(self.runtime_exists, bool) or not isinstance(self.required_packages_present, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime evidence flags must be boolean")
        if not isinstance(self.available_devices, tuple) or not isinstance(
            self.declared_asset_names, tuple
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime evidence must be immutable")
        if len(set(self.available_devices)) != len(self.available_devices):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime devices must be unique")
        if any(
            not isinstance(device, str) or not re.fullmatch(r"(?:fake|cuda:\d+)", device)
            for device in self.available_devices
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime devices are invalid")
        names: set[str] = set()
        for name in self.declared_asset_names:
            _require_logical_name(name, "declared asset name")
            if name in names:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "declared assets must be unique")
            names.add(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime_profile_id": self.runtime_profile_id,
            "runtime_profile_sha256": self.runtime_profile_sha256,
            "runtime_exists": self.runtime_exists,
            "required_packages_present": self.required_packages_present,
            "available_devices": sorted(self.available_devices),
            "declared_asset_names": sorted(self.declared_asset_names),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RuntimePreflightEvidence":
        expected = {
            "runtime_profile_id",
            "runtime_profile_sha256",
            "runtime_exists",
            "required_packages_present",
            "available_devices",
            "declared_asset_names",
        }
        if (
            not isinstance(value, dict)
            or set(value) != expected
            or not isinstance(value["available_devices"], list)
            or not isinstance(value["declared_asset_names"], list)
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime evidence is invalid")
        return cls(
            runtime_profile_id=value["runtime_profile_id"],
            runtime_profile_sha256=value["runtime_profile_sha256"],
            runtime_exists=value["runtime_exists"],
            required_packages_present=value["required_packages_present"],
            available_devices=tuple(value["available_devices"]),
            declared_asset_names=tuple(value["declared_asset_names"]),
        )


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    requested_device: str
    allow_fallback: bool = False
    fallback_devices: tuple[str, ...] = ()
    network_access: str = "deny"
    auto_download: bool = False
    auto_discovery: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.requested_device, str) or not re.fullmatch(
            r"(?:fake|cuda:\d+)", self.requested_device
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "requested device must be fake or explicit cuda:N")
        if not isinstance(self.allow_fallback, bool) or not isinstance(self.auto_download, bool) or not isinstance(
            self.auto_discovery, bool
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution policy flags must be boolean")
        if not isinstance(self.fallback_devices, tuple):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "fallback device list must be immutable")
        if self.allow_fallback or self.fallback_devices:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "device fallback is forbidden")
        if self.network_access != "deny" or self.auto_download or self.auto_discovery:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution must be offline without discovery")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DevicePolicy":
        expected = {
            "requested_device",
            "allow_fallback",
            "fallback_devices",
            "network_access",
            "auto_download",
            "auto_discovery",
        }
        if not isinstance(value, dict) or set(value) != expected or not isinstance(value["fallback_devices"], list):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "device policy is invalid")
        return cls(
            requested_device=value["requested_device"],
            allow_fallback=value["allow_fallback"],
            fallback_devices=tuple(value["fallback_devices"]),
            network_access=value["network_access"],
            auto_download=value["auto_download"],
            auto_discovery=value["auto_discovery"],
        )


@dataclass(frozen=True, slots=True)
class RepairGenerationJob:
    job_id: str
    repair_region_id: str
    request: FrozenAdapterRequest
    guide_wav: bytes
    guide_source_artifact_id: str
    model_bundle: ModelBundleReference
    bundle_approval: BundleApprovalSnapshot
    runtime_evidence: RuntimePreflightEvidence
    runner_id: str
    device_policy: DevicePolicy
    operation: JobOperation = JobOperation.GENERATE
    timeout_seconds: float = 30.0
    runner_parameters_json: str = "{}"
    created_at: str = ""

    def __post_init__(self) -> None:
        if not _JOB_ID.fullmatch(self.job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job_id must be a generated job UUID")
        if not _REPAIR_ID.fullmatch(self.repair_region_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "repair_region_id is invalid")
        if not isinstance(self.request, (VoiceConversionRequest, SingingSynthesisRequest)):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job requires a candidate generation request")
        if isinstance(self.request, SingingSynthesisRequest) and (
            self.request.output_purpose != AdapterOutputPurpose.DIRECT_CANDIDATE
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job cannot publish a synthesis Guide as Candidate")
        if not isinstance(self.guide_wav, bytes) or not self.guide_wav or len(self.guide_wav) > MAX_GUIDE_BYTES:
            raise GenerationFailure(FailureCode.INPUT_ARTIFACT_MISSING, "guide WAV is missing or exceeds the limit")
        if not re.fullmatch(r"artifact_[0-9a-f]{32}", self.guide_source_artifact_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "guide source artifact ID is invalid")
        _require_logical_name(self.runner_id, "runner_id")
        if self.runner_id not in RUNNER_VERSIONS:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runner_id is not allowlisted")
        if not isinstance(self.device_policy, DevicePolicy) or not isinstance(self.operation, JobOperation):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job policy is invalid")
        if not isinstance(self.timeout_seconds, (int, float)) or isinstance(self.timeout_seconds, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "timeout must be numeric")
        if not math.isfinite(float(self.timeout_seconds)) or self.timeout_seconds <= 0:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "timeout must be finite and positive")
        if self.timeout_seconds > self.request.timeout_seconds:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job timeout exceeds the frozen request timeout")
        params = strict_json_loads(self.runner_parameters_json, field="runner_parameters_json")
        if not isinstance(params, dict):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runner_parameters_json must be an object")
        if not self.created_at:
            object.__setattr__(self, "created_at", utc_now())
        elif not isinstance(self.created_at, str):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "job timestamp is invalid")
        guide_hash = sha256_bytes(self.guide_wav)
        input_hashes = {digest for _, digest in self.request.input_artifact_hashes}
        if guide_hash not in input_hashes:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "guide WAV is not frozen in request inputs")
        if isinstance(self.request, VoiceConversionRequest) and guide_hash != self.request.content_source_artifact_hash:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "guide WAV does not match the Voice Conversion source")
        request_assets = dict(self.request.model_bundle_hashes)
        bundle_assets = {asset.logical_name: asset.sha256 for asset in self.model_bundle.asset_hashes}
        if request_assets != bundle_assets:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "request model bindings do not match the bundle")
        if (
            self.bundle_approval.bundle_descriptor_sha256 != self.model_bundle.descriptor_sha256
            or self.bundle_approval.runtime_profile_sha256 != self.model_bundle.runtime_profile_sha256
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "approval snapshot is bound to another bundle")
        if (
            self.bundle_approval.load_authority != LoadAuthority.DENIED
            or self.bundle_approval.production_approved
        ):
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "Phase 2-A.4 requires denied checkpoint loading and no production approval",
            )
        if (
            self.request.runtime_manifest_sha256 != self.model_bundle.runtime_profile_sha256
            or self.runtime_evidence.runtime_profile_id != self.model_bundle.runtime_profile_id
            or self.runtime_evidence.runtime_profile_sha256 != self.model_bundle.runtime_profile_sha256
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime identity is not bound consistently")
        if self.request.spans.render_span.end_sample > self.request.project_sample_count:
            raise GenerationFailure(FailureCode.INVALID_SPAN, "render span exceeds the project timeline")
        try:
            guide = decode_pcm16_wav(self.guide_wav)
        except Exception as exc:
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "guide input must be a valid PCM16 WAV",
            ) from exc
        if guide.sample_rate != self.request.canonical_sample_rate or guide.channels != 1:
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "guide input must be canonical mono PCM16 audio",
            )
        if guide.frame_count != dict(self.request.input_artifact_sample_counts).get(
            next(name for name, digest in self.request.input_artifact_hashes if digest == guide_hash)
        ):
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "guide WAV sample count does not match its frozen input binding",
            )
        crop = self.guide_crop_span
        if crop.end_sample > guide.frame_count or crop.length != self.request.spans.render_span.length:
            raise GenerationFailure(
                FailureCode.INVALID_SPAN,
                "guide time map must resolve render_span to an equal-length input window",
            )

    @property
    def guide_sha256(self) -> str:
        return sha256_bytes(self.guide_wav)

    @property
    def request_manifest_sha256(self) -> str:
        return adapter_request_manifest_sha256(self.request)

    @property
    def request_payload_json(self) -> str:
        return canonical_json_bytes(adapter_request_manifest_payload(self.request)).decode("utf-8")

    @property
    def guide_crop_span(self) -> SampleSpan:
        if not isinstance(self.request, VoiceConversionRequest):
            return SampleSpan(0, self.request.spans.render_span.length)
        time_map = self.request.content_time_map
        if time_map is None:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "voice conversion input time map is missing")

        def map_sample(project_sample: int) -> int:
            for left, right in zip(time_map.knots, time_map.knots[1:]):
                if left.project_sample <= project_sample <= right.project_sample:
                    project_delta = right.project_sample - left.project_sample
                    artifact_delta = right.artifact_sample - left.artifact_sample
                    numerator = (project_sample - left.project_sample) * artifact_delta
                    if numerator % project_delta:
                        raise GenerationFailure(
                            FailureCode.INVALID_SPAN,
                            "guide time map does not resolve render boundary to an integer sample",
                        )
                    return left.artifact_sample + numerator // project_delta
            raise GenerationFailure(FailureCode.INVALID_SPAN, "guide time map does not cover render_span")

        render = self.request.spans.render_span
        return SampleSpan(map_sample(render.start_sample), map_sample(render.end_sample))

    @property
    def candidate_basis_sha256(self) -> str:
        request_semantics = strict_json_loads(self.request_payload_json)["request"]
        for administrative_field in (
            "request_id",
            "project_id",
            "repair_revision_id",
            "timeout_seconds",
        ):
            request_semantics.pop(administrative_field, None)
        runner_parameters = strict_json_loads(self.runner_parameters_json)
        if self.runner_id == "fake.v1":
            runner_semantics = {
                "transform_profile": runner_parameters.get("transform_profile", "gain_v1")
            }
        else:
            runner_semantics = runner_parameters
        bundle_identity = {
            "bundle_id": self.model_bundle.bundle_id,
            "descriptor_sha256": self.model_bundle.descriptor_sha256,
            "asset_hashes": [
                item.to_dict()
                for item in sorted(self.model_bundle.asset_hashes, key=lambda item: item.logical_name)
            ],
            "runtime_profile_id": self.model_bundle.runtime_profile_id,
            "runtime_profile_sha256": self.model_bundle.runtime_profile_sha256,
        }
        return canonical_sha256(
            {
                "schema": "candidate-basis/1.0",
                "request_semantics": request_semantics,
                "guide_sha256": self.guide_sha256,
                "guide_crop_span": self.guide_crop_span.to_dict(),
                "bundle": bundle_identity,
                "runner_id": self.runner_id,
                "runner_parameters": runner_semantics,
            }
        )

    @property
    def generation_spec_sha256(self) -> str:
        return canonical_sha256(
            {
                "schema": "repair-generation-spec/1.0",
                "repair_region_id": self.repair_region_id,
                "request_manifest_sha256": self.request_manifest_sha256,
                "candidate_basis_sha256": self.candidate_basis_sha256,
                "operation": self.operation.value,
                "device_policy": self.device_policy.to_dict(),
                "timeout_seconds": float(self.timeout_seconds),
            }
        )


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    logical_name: str
    relative_path: str
    sha256: str
    byte_size: int
    sample_rate: int | None = None
    channels: int | None = None
    sample_count: int | None = None

    def __post_init__(self) -> None:
        _require_logical_name(self.logical_name, "artifact logical name")
        if not isinstance(self.relative_path, str) or not _RELATIVE_FILE.fullmatch(self.relative_path):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "artifact path must be a safe job-relative file")
        _require_sha256(self.sha256, "artifact hash")
        if (
            not isinstance(self.byte_size, int)
            or isinstance(self.byte_size, bool)
            or self.byte_size <= 0
            or self.byte_size > MAX_GUIDE_BYTES
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "artifact byte size is invalid")
        optional = (self.sample_rate, self.channels, self.sample_count)
        if any(value is not None for value in optional):
            if (
                not isinstance(self.sample_rate, int)
                or isinstance(self.sample_rate, bool)
                or self.sample_rate <= 0
                or self.channels not in (1, 2)
                or not isinstance(self.sample_count, int)
                or isinstance(self.sample_count, bool)
                or self.sample_count < 0
            ):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "audio artifact metadata is invalid")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ArtifactRecord":
        expected = {
            "logical_name",
            "relative_path",
            "sha256",
            "byte_size",
            "sample_rate",
            "channels",
            "sample_count",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "artifact record is invalid")
        return cls(**value)


@dataclass(frozen=True, slots=True)
class StagingManifest:
    schema_version: str
    project_sample_rate: int
    project_render_span: SampleSpan
    source_artifact_id: str
    source_sha256: str
    source_sample_count: int
    source_time_map_sha256: str
    mapped_source_span: SampleSpan
    staged_artifact: ArtifactRecord

    def __post_init__(self) -> None:
        if self.schema_version != "staging-manifest/1.0":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging manifest version is unsupported")
        if self.project_sample_rate not in (44_100, 48_000):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging sample rate is unsupported")
        if not re.fullmatch(r"artifact_[0-9a-f]{32}", self.source_artifact_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging source artifact ID is invalid")
        _require_sha256(self.source_sha256, "staging source hash")
        _require_sha256(self.source_time_map_sha256, "staging time map hash")
        if not isinstance(self.source_sample_count, int) or isinstance(self.source_sample_count, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging source sample count is invalid")
        if self.source_sample_count <= 0 or self.mapped_source_span.end_sample > self.source_sample_count:
            raise GenerationFailure(FailureCode.INVALID_SPAN, "staging source span exceeds the source artifact")
        staged = self.staged_artifact
        if (
            staged.logical_name != "content_audio"
            or staged.relative_path != "input/content.wav"
            or staged.sample_rate != self.project_sample_rate
            or staged.channels != 1
            or staged.sample_count != self.project_render_span.length
            or self.mapped_source_span.length != self.project_render_span.length
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staged content contract is inconsistent")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_sample_rate": self.project_sample_rate,
            "project_render_span": self.project_render_span.to_dict(),
            "source": {
                "artifact_id": self.source_artifact_id,
                "sha256": self.source_sha256,
                "sample_count": self.source_sample_count,
                "content_time_map_sha256": self.source_time_map_sha256,
                "mapped_source_span": self.mapped_source_span.to_dict(),
            },
            "staged": self.staged_artifact.to_dict(),
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StagingManifest":
        if not isinstance(value, dict) or set(value) != {
            "schema_version", "project_sample_rate", "project_render_span", "source", "staged"
        }:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging manifest shape is invalid")
        source = value["source"]
        if not isinstance(source, dict) or set(source) != {
            "artifact_id", "sha256", "sample_count", "content_time_map_sha256", "mapped_source_span"
        }:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging source record is invalid")
        return cls(
            schema_version=value["schema_version"],
            project_sample_rate=value["project_sample_rate"],
            project_render_span=SampleSpan.from_dict(value["project_render_span"]),
            source_artifact_id=source["artifact_id"],
            source_sha256=source["sha256"],
            source_sample_count=source["sample_count"],
            source_time_map_sha256=source["content_time_map_sha256"],
            mapped_source_span=SampleSpan.from_dict(source["mapped_source_span"]),
            staged_artifact=ArtifactRecord.from_dict(value["staged"]),
        )

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "StagingManifest":
        try:
            return cls.from_dict(strict_json_loads(payload, field="staging manifest"))
        except GenerationFailure:
            raise
        except Exception as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "staging manifest is invalid") from exc


@dataclass(frozen=True, slots=True)
class AssetExecutionManifest:
    schema_version: str
    model_bundle_id: str
    bundle_descriptor_sha256: str
    runtime_profile_sha256: str
    approval_snapshot_sha256: str
    handoff_policy: str
    components: tuple[AssetBinding, ...]

    def __post_init__(self) -> None:
        if self.schema_version != "asset-execution-manifest/1.0":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset manifest version is unsupported")
        _require_logical_name(self.model_bundle_id, "asset manifest bundle ID")
        _require_sha256(self.bundle_descriptor_sha256, "asset manifest bundle hash")
        _require_sha256(self.runtime_profile_sha256, "asset manifest runtime hash")
        _require_sha256(self.approval_snapshot_sha256, "asset manifest approval hash")
        if self.handoff_policy != "declaration_only_no_asset_access":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Phase 2-A.4 cannot hand model files to a worker")
        if not isinstance(self.components, tuple) or not self.components or any(
            not isinstance(item, AssetBinding) for item in self.components
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset manifest components are invalid")
        names = [item.logical_name for item in self.components]
        if len(set(names)) != len(names):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset manifest component names must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_bundle_id": self.model_bundle_id,
            "bundle_descriptor_sha256": self.bundle_descriptor_sha256,
            "runtime_profile_sha256": self.runtime_profile_sha256,
            "approval_snapshot_sha256": self.approval_snapshot_sha256,
            "handoff_policy": self.handoff_policy,
            "components": [item.to_dict() for item in sorted(self.components, key=lambda item: item.logical_name)],
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AssetExecutionManifest":
        expected = {
            "schema_version", "model_bundle_id", "bundle_descriptor_sha256",
            "runtime_profile_sha256", "approval_snapshot_sha256", "handoff_policy", "components"
        }
        if not isinstance(value, dict) or set(value) != expected or not isinstance(value["components"], list):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset execution manifest is invalid")
        return cls(
            schema_version=value["schema_version"],
            model_bundle_id=value["model_bundle_id"],
            bundle_descriptor_sha256=value["bundle_descriptor_sha256"],
            runtime_profile_sha256=value["runtime_profile_sha256"],
            approval_snapshot_sha256=value["approval_snapshot_sha256"],
            handoff_policy=value["handoff_policy"],
            components=tuple(AssetBinding.from_dict(item) for item in value["components"]),
        )

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "AssetExecutionManifest":
        try:
            return cls.from_dict(strict_json_loads(payload, field="asset execution manifest"))
        except GenerationFailure:
            raise
        except Exception as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset execution manifest is invalid") from exc


@dataclass(frozen=True, slots=True)
class StatusEvent:
    status: JobStatus
    timestamp: str

    def __post_init__(self) -> None:
        if not isinstance(self.status, JobStatus) or not isinstance(self.timestamp, str) or not self.timestamp:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "status event is invalid")

    def to_dict(self) -> dict[str, str]:
        return {"status": self.status.value, "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StatusEvent":
        if not isinstance(value, dict) or set(value) != {"status", "timestamp"}:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "status event is invalid")
        return cls(status=JobStatus(value["status"]), timestamp=value["timestamp"])


_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.CREATED: {JobStatus.PREPARED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.PREPARED: {JobStatus.PREFLIGHT_PASSED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.PREFLIGHT_PASSED: {JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.RUNNING: {JobStatus.WORKER_SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.WORKER_SUCCEEDED: {JobStatus.VERIFYING, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.VERIFYING: {JobStatus.VERIFIED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.VERIFIED: {JobStatus.PUBLISHED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.PUBLISHED: set(),
    JobStatus.FAILED: set(),
    JobStatus.CANCELLED: set(),
}


@dataclass(frozen=True, slots=True)
class ExecutionManifest:
    schema_version: str
    job_id: str
    project_id: str
    repair_region_id: str
    request_id: str
    request_manifest_sha256: str
    request_payload_json: str
    generation_spec_sha256: str
    candidate_basis_sha256: str
    staging_manifest_sha256: str
    asset_execution_manifest_sha256: str
    semantic_span: SampleSpan
    render_span: SampleSpan
    blend_span: SampleSpan
    canonical_sample_rate: int
    guide_crop_span: SampleSpan
    model_bundle: ModelBundleReference
    bundle_approval: BundleApprovalSnapshot
    runtime_evidence: RuntimePreflightEvidence
    runner_id: str
    requested_device: str
    operation: JobOperation
    created_at: str
    timeout_seconds: float
    execution_policy: DevicePolicy
    runner_parameters_json: str
    input_artifacts: tuple[ArtifactRecord, ...]
    output_artifacts: tuple[ArtifactRecord, ...]
    status: JobStatus
    failure_code: FailureCode | None
    status_history: tuple[StatusEvent, ...]

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION or not _JOB_ID.fullmatch(self.job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest identity is invalid")
        if not self.project_id or not _REPAIR_ID.fullmatch(self.repair_region_id) or not self.request_id:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest request identity is invalid")
        for field, value in (
            ("request manifest", self.request_manifest_sha256),
            ("generation spec", self.generation_spec_sha256),
            ("candidate basis", self.candidate_basis_sha256),
            ("staging manifest", self.staging_manifest_sha256),
            ("asset execution manifest", self.asset_execution_manifest_sha256),
        ):
            _require_sha256(value, f"{field} hash")
        request_payload = strict_json_loads(self.request_payload_json, field="frozen request payload")
        if not isinstance(request_payload, dict) or canonical_sha256(request_payload) != self.request_manifest_sha256:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "frozen request payload hash mismatch")
        spans = RepairSpans(self.semantic_span, self.render_span, self.blend_span)
        if spans.render_span != self.render_span:
            raise GenerationFailure(FailureCode.INVALID_SPAN, "manifest spans are invalid")
        if self.canonical_sample_rate not in (44_100, 48_000):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest sample rate is unsupported")
        if self.guide_crop_span.length != self.render_span.length:
            raise GenerationFailure(FailureCode.INVALID_SPAN, "manifest Guide crop length must match render_span")
        if (
            self.model_bundle.runtime_profile_id != self.runtime_evidence.runtime_profile_id
            or self.model_bundle.runtime_profile_sha256 != self.runtime_evidence.runtime_profile_sha256
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest runtime bindings are inconsistent")
        if (
            self.bundle_approval.bundle_descriptor_sha256 != self.model_bundle.descriptor_sha256
            or self.bundle_approval.runtime_profile_sha256 != self.model_bundle.runtime_profile_sha256
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest approval binding is inconsistent")
        _require_logical_name(self.runner_id, "manifest runner_id")
        if self.requested_device != self.execution_policy.requested_device:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest device policy is inconsistent")
        if not isinstance(self.operation, JobOperation) or not isinstance(self.status, JobStatus):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest state is invalid")
        if (
            not isinstance(self.timeout_seconds, (int, float))
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(float(self.timeout_seconds))
            or self.timeout_seconds <= 0
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest timeout is invalid")
        if not isinstance(self.model_bundle, ModelBundleReference) or not isinstance(
            self.bundle_approval, BundleApprovalSnapshot
        ) or not isinstance(self.runtime_evidence, RuntimePreflightEvidence) or not isinstance(
            self.execution_policy, DevicePolicy
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest policy values are invalid")
        if not isinstance(self.input_artifacts, tuple) or not self.input_artifacts:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest requires input artifacts")
        if not isinstance(self.output_artifacts, tuple) or not isinstance(self.status_history, tuple):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest collections must be immutable")
        input_names = [item.logical_name for item in self.input_artifacts]
        output_names = [item.logical_name for item in self.output_artifacts]
        if len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest artifact roles must be unique")
        if len(self.input_artifacts) != 1 or (
            self.input_artifacts[0].logical_name != "content_audio"
            or self.input_artifacts[0].relative_path != "input/content.wav"
            or self.input_artifacts[0].sample_rate != self.canonical_sample_rate
            or self.input_artifacts[0].channels != 1
            or self.input_artifacts[0].sample_count != self.render_span.length
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest staged input contract is invalid")
        if len(self.output_artifacts) > 1:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest can bind at most one output")
        if self.output_artifacts:
            output = self.output_artifacts[0]
            if (
                output.logical_name != "candidate_audio"
                or output.relative_path != "verified/candidate.wav"
                or output.sample_rate != self.canonical_sample_rate
                or output.channels != 1
                or output.sample_count != self.render_span.length
            ):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest verified output contract is invalid")
        if self.status in {JobStatus.VERIFIED, JobStatus.PUBLISHED} and len(self.output_artifacts) != 1:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "verified manifest requires one output")
        if not self.status_history or self.status_history[-1].status != self.status:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest status history is inconsistent")
        if self.status_history[0].status != JobStatus.CREATED:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest history must begin at created")
        for previous, current in zip(self.status_history, self.status_history[1:]):
            if current.status not in _TRANSITIONS[previous.status]:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "manifest history contains an invalid transition")
        if self.status in {JobStatus.FAILED, JobStatus.CANCELLED}:
            if self.failure_code is None:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "terminal failure requires a typed code")
        elif self.failure_code is not None:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "non-failure manifest cannot carry a failure code")
        if self.status == JobStatus.CANCELLED and self.failure_code != FailureCode.RUNNER_CANCELLED:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "cancelled manifest requires RUNNER_CANCELLED")
        strict_json_loads(self.runner_parameters_json, field="manifest runner parameters")

    @classmethod
    def from_job(
        cls,
        job: RepairGenerationJob,
        *,
        staging_manifest: StagingManifest,
        asset_execution_manifest: AssetExecutionManifest,
    ) -> "ExecutionManifest":
        return cls(
            schema_version=MANIFEST_SCHEMA_VERSION,
            job_id=job.job_id,
            project_id=job.request.project_id,
            repair_region_id=job.repair_region_id,
            request_id=job.request.request_id,
            request_manifest_sha256=job.request_manifest_sha256,
            request_payload_json=job.request_payload_json,
            generation_spec_sha256=job.generation_spec_sha256,
            candidate_basis_sha256=job.candidate_basis_sha256,
            staging_manifest_sha256=staging_manifest.sha256(),
            asset_execution_manifest_sha256=asset_execution_manifest.sha256(),
            semantic_span=job.request.spans.semantic_span,
            render_span=job.request.spans.render_span,
            blend_span=job.request.spans.blend_span,
            canonical_sample_rate=job.request.canonical_sample_rate,
            guide_crop_span=job.guide_crop_span,
            model_bundle=job.model_bundle,
            bundle_approval=job.bundle_approval,
            runtime_evidence=job.runtime_evidence,
            runner_id=job.runner_id,
            requested_device=job.device_policy.requested_device,
            operation=job.operation,
            created_at=job.created_at,
            timeout_seconds=float(job.timeout_seconds),
            execution_policy=job.device_policy,
            runner_parameters_json=job.runner_parameters_json,
            input_artifacts=(staging_manifest.staged_artifact,),
            output_artifacts=(),
            status=JobStatus.CREATED,
            failure_code=None,
            status_history=(StatusEvent(JobStatus.CREATED, job.created_at),),
        )

    def transition(
        self,
        status: JobStatus,
        *,
        timestamp: str | None = None,
        failure_code: FailureCode | None = None,
    ) -> "ExecutionManifest":
        if status not in _TRANSITIONS[self.status]:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "invalid job state transition")
        if status == JobStatus.CANCELLED and failure_code != FailureCode.RUNNER_CANCELLED:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "cancelled job requires RUNNER_CANCELLED")
        if status == JobStatus.FAILED and failure_code is None:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "failed job requires a failure code")
        if status not in {JobStatus.FAILED, JobStatus.CANCELLED} and failure_code is not None:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "successful transition cannot have failure code")
        event = StatusEvent(status, timestamp or utc_now())
        return replace(
            self,
            status=status,
            failure_code=failure_code,
            status_history=(*self.status_history, event),
        )

    def with_output(self, output: ArtifactRecord) -> "ExecutionManifest":
        if self.status != JobStatus.VERIFYING or self.output_artifacts:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "output can only be bound once while verifying")
        return replace(self, output_artifacts=(output,))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "project_id": self.project_id,
            "repair_region_id": self.repair_region_id,
            "request_id": self.request_id,
            "request_manifest_sha256": self.request_manifest_sha256,
            "frozen_request": strict_json_loads(self.request_payload_json),
            "generation_spec_sha256": self.generation_spec_sha256,
            "candidate_basis_sha256": self.candidate_basis_sha256,
            "staging_manifest_sha256": self.staging_manifest_sha256,
            "asset_execution_manifest_sha256": self.asset_execution_manifest_sha256,
            "semantic_span": self.semantic_span.to_dict(),
            "render_span": self.render_span.to_dict(),
            "blend_span": self.blend_span.to_dict(),
            "canonical_sample_rate": self.canonical_sample_rate,
            "guide_crop_span": self.guide_crop_span.to_dict(),
            "model_bundle": self.model_bundle.to_dict(),
            "bundle_approval": self.bundle_approval.to_dict(),
            "runtime_evidence": self.runtime_evidence.to_dict(),
            "runner_id": self.runner_id,
            "requested_device": self.requested_device,
            "operation": self.operation.value,
            "created_at": self.created_at,
            "timeout_seconds": self.timeout_seconds,
            "execution_policy": self.execution_policy.to_dict(),
            "runner_parameters": strict_json_loads(self.runner_parameters_json),
            "input_artifacts": [item.to_dict() for item in sorted(self.input_artifacts, key=lambda item: item.logical_name)],
            "output_artifacts": [item.to_dict() for item in sorted(self.output_artifacts, key=lambda item: item.logical_name)],
            "status": self.status.value,
            "failure_code": self.failure_code.value if self.failure_code else None,
            "status_history": [event.to_dict() for event in self.status_history],
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ExecutionManifest":
        expected = {
            "schema_version",
            "job_id",
            "project_id",
            "repair_region_id",
            "request_id",
            "request_manifest_sha256",
            "frozen_request",
            "generation_spec_sha256",
            "candidate_basis_sha256",
            "staging_manifest_sha256",
            "asset_execution_manifest_sha256",
            "semantic_span",
            "render_span",
            "blend_span",
            "canonical_sample_rate",
            "guide_crop_span",
            "model_bundle",
            "bundle_approval",
            "runtime_evidence",
            "runner_id",
            "requested_device",
            "operation",
            "created_at",
            "timeout_seconds",
            "execution_policy",
            "runner_parameters",
            "input_artifacts",
            "output_artifacts",
            "status",
            "failure_code",
            "status_history",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution manifest has unknown or missing fields")
        return cls(
            schema_version=value["schema_version"],
            job_id=value["job_id"],
            project_id=value["project_id"],
            repair_region_id=value["repair_region_id"],
            request_id=value["request_id"],
            request_manifest_sha256=value["request_manifest_sha256"],
            request_payload_json=canonical_json_bytes(value["frozen_request"]).decode("utf-8"),
            generation_spec_sha256=value["generation_spec_sha256"],
            candidate_basis_sha256=value["candidate_basis_sha256"],
            staging_manifest_sha256=value["staging_manifest_sha256"],
            asset_execution_manifest_sha256=value["asset_execution_manifest_sha256"],
            semantic_span=SampleSpan.from_dict(value["semantic_span"]),
            render_span=SampleSpan.from_dict(value["render_span"]),
            blend_span=SampleSpan.from_dict(value["blend_span"]),
            canonical_sample_rate=value["canonical_sample_rate"],
            guide_crop_span=SampleSpan.from_dict(value["guide_crop_span"], field="guide_crop_span"),
            model_bundle=ModelBundleReference.from_dict(value["model_bundle"]),
            bundle_approval=BundleApprovalSnapshot.from_dict(value["bundle_approval"]),
            runtime_evidence=RuntimePreflightEvidence.from_dict(value["runtime_evidence"]),
            runner_id=value["runner_id"],
            requested_device=value["requested_device"],
            operation=JobOperation(value["operation"]),
            created_at=value["created_at"],
            timeout_seconds=value["timeout_seconds"],
            execution_policy=DevicePolicy.from_dict(value["execution_policy"]),
            runner_parameters_json=canonical_json_bytes(value["runner_parameters"]).decode("utf-8"),
            input_artifacts=tuple(ArtifactRecord.from_dict(item) for item in value["input_artifacts"]),
            output_artifacts=tuple(ArtifactRecord.from_dict(item) for item in value["output_artifacts"]),
            status=JobStatus(value["status"]),
            failure_code=FailureCode(value["failure_code"]) if value["failure_code"] else None,
            status_history=tuple(StatusEvent.from_dict(item) for item in value["status_history"]),
        )

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "ExecutionManifest":
        try:
            value = strict_json_loads(payload, field="execution manifest")
            return cls.from_dict(value)
        except GenerationFailure:
            raise
        except Exception as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution manifest is invalid") from exc


@dataclass(frozen=True, slots=True)
class ExecutionEnvelope:
    schema_version: str
    job_id: str
    generation_spec_sha256: str
    request_manifest_sha256: str
    staging_manifest_sha256: str
    asset_execution_manifest_sha256: str
    launch_manifest_sha256: str
    runner_id: str
    runner_version: str

    def __post_init__(self) -> None:
        if self.schema_version != "phase2-execution/1.0" or not _JOB_ID.fullmatch(self.job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution envelope identity is invalid")
        for field, value in (
            ("generation spec", self.generation_spec_sha256),
            ("request manifest", self.request_manifest_sha256),
            ("staging manifest", self.staging_manifest_sha256),
            ("asset execution manifest", self.asset_execution_manifest_sha256),
            ("launch manifest", self.launch_manifest_sha256),
        ):
            _require_sha256(value, f"{field} hash")
        _require_logical_name(self.runner_id, "execution envelope runner ID")
        if RUNNER_VERSIONS.get(self.runner_id) != self.runner_version:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution envelope runner version mismatch")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ExecutionEnvelope":
        expected = {
            "schema_version", "job_id", "generation_spec_sha256", "request_manifest_sha256",
            "staging_manifest_sha256", "asset_execution_manifest_sha256", "launch_manifest_sha256",
            "runner_id", "runner_version"
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution envelope shape is invalid")
        return cls(**value)

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "ExecutionEnvelope":
        try:
            return cls.from_dict(strict_json_loads(payload, field="execution envelope"))
        except GenerationFailure:
            raise
        except Exception as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "execution envelope is invalid") from exc


@dataclass(frozen=True, slots=True)
class RunnerOutput:
    relative_path: str
    sha256: str
    byte_size: int
    sample_rate: int
    channels: int
    sample_count: int

    def __post_init__(self) -> None:
        ArtifactRecord(
            logical_name="candidate_audio",
            relative_path=self.relative_path,
            sha256=self.sha256,
            byte_size=self.byte_size,
            sample_rate=self.sample_rate,
            channels=self.channels,
            sample_count=self.sample_count,
        )

    def to_artifact_record(self, *, relative_path: str | None = None) -> ArtifactRecord:
        return ArtifactRecord(
            logical_name="candidate_audio",
            relative_path=relative_path or self.relative_path,
            sha256=self.sha256,
            byte_size=self.byte_size,
            sample_rate=self.sample_rate,
            channels=self.channels,
            sample_count=self.sample_count,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunnerOutput":
        expected = {"relative_path", "sha256", "byte_size", "sample_rate", "channels", "sample_count"}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("runner output has an invalid shape")
        return cls(**value)


@dataclass(frozen=True, slots=True)
class WorkerEnvelope:
    protocol_version: str
    job_id: str
    runner_id: str
    runner_version: str
    execution_envelope_sha256: str
    status: str
    started_at: str
    finished_at: str
    output: RunnerOutput | None = None
    failure: GenerationFailureRecord | None = None

    def __post_init__(self) -> None:
        if self.protocol_version != WORKER_PROTOCOL_VERSION or not _JOB_ID.fullmatch(self.job_id):
            raise ValueError("worker envelope identity is invalid")
        _require_logical_name(self.runner_id, "worker runner_id")
        _require_sha256(self.execution_envelope_sha256, "worker execution envelope hash")
        if RUNNER_VERSIONS.get(self.runner_id) != self.runner_version:
            raise ValueError("worker runner version is invalid")
        if not isinstance(self.started_at, str) or not self.started_at or not isinstance(self.finished_at, str) or not self.finished_at:
            raise ValueError("worker timestamps are invalid")
        if self.status not in {"preflight_passed", "succeeded", "failed"}:
            raise ValueError("worker status is invalid")
        if self.status == "succeeded" and (self.output is None or self.failure is not None):
            raise ValueError("successful worker result requires exactly one output")
        if self.status == "preflight_passed" and (self.output is not None or self.failure is not None):
            raise ValueError("preflight result cannot carry output or failure")
        if self.status == "failed" and (self.failure is None or self.output is not None):
            raise ValueError("failed worker result requires a typed failure")

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "job_id": self.job_id,
            "runner_id": self.runner_id,
            "runner_version": self.runner_version,
            "execution_envelope_sha256": self.execution_envelope_sha256,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "output": self.output.to_dict() if self.output else None,
            "failure": self.failure.to_dict() if self.failure else None,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WorkerEnvelope":
        expected = {
            "protocol_version",
            "job_id",
            "runner_id",
            "runner_version",
            "execution_envelope_sha256",
            "status",
            "started_at",
            "finished_at",
            "output",
            "failure",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("worker envelope has unknown or missing fields")
        return cls(
            protocol_version=value["protocol_version"],
            job_id=value["job_id"],
            runner_id=value["runner_id"],
            runner_version=value["runner_version"],
            execution_envelope_sha256=value["execution_envelope_sha256"],
            status=value["status"],
            started_at=value["started_at"],
            finished_at=value["finished_at"],
            output=RunnerOutput.from_dict(value["output"]) if value["output"] is not None else None,
            failure=(
                GenerationFailureRecord.from_dict(value["failure"])
                if value["failure"] is not None
                else None
            ),
        )

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "WorkerEnvelope":
        return cls.from_dict(strict_json_loads(payload, field="worker envelope"))


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    schema_version: str
    job_id: str
    request_id: str
    repair_region_id: str
    guide_source_artifact_id: str
    runner_id: str
    runner_version: str
    model_bundle_id: str
    bundle_descriptor_sha256: str
    approval_snapshot_sha256: str
    runtime_profile_id: str
    runtime_profile_sha256: str
    request_manifest_sha256: str
    generation_spec_sha256: str
    staging_manifest_sha256: str
    asset_execution_manifest_sha256: str
    execution_envelope_sha256: str
    launch_manifest_sha256: str
    manifest_sha256: str
    status: JobStatus
    failure_code: FailureCode | None
    exit_code: int | None
    started_at: str
    finished_at: str
    elapsed_milliseconds: int
    stdout_log: str
    stderr_log: str
    output_sha256: str | None = None
    output_sample_rate: int | None = None
    output_channels: int | None = None
    output_sample_count: int | None = None
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.execution-record/1.0" or not _JOB_ID.fullmatch(self.job_id):
            raise ValueError("execution record identity is invalid")
        if not self.request_id or not _REPAIR_ID.fullmatch(self.repair_region_id):
            raise ValueError("execution record request identity is invalid")
        if not re.fullmatch(r"artifact_[0-9a-f]{32}", self.guide_source_artifact_id):
            raise ValueError("execution record Guide Source identity is invalid")
        _require_logical_name(self.runner_id, "execution runner ID")
        _require_logical_name(self.model_bundle_id, "execution model bundle ID")
        _require_logical_name(self.runtime_profile_id, "execution runtime profile ID")
        if RUNNER_VERSIONS.get(self.runner_id) != self.runner_version:
            raise ValueError("execution runner version is invalid")
        for field, value in (
            ("runtime profile", self.runtime_profile_sha256),
            ("bundle descriptor", self.bundle_descriptor_sha256),
            ("approval snapshot", self.approval_snapshot_sha256),
            ("request manifest", self.request_manifest_sha256),
            ("generation spec", self.generation_spec_sha256),
            ("staging manifest", self.staging_manifest_sha256),
            ("asset execution manifest", self.asset_execution_manifest_sha256),
            ("execution envelope", self.execution_envelope_sha256),
            ("launch manifest", self.launch_manifest_sha256),
            ("manifest", self.manifest_sha256),
        ):
            _require_sha256(value, f"{field} hash")
        if (
            not isinstance(self.elapsed_milliseconds, int)
            or isinstance(self.elapsed_milliseconds, bool)
            or self.elapsed_milliseconds < 0
        ):
            raise ValueError("execution elapsed time cannot be negative")
        if self.exit_code is not None and (
            not isinstance(self.exit_code, int) or isinstance(self.exit_code, bool)
        ):
            raise ValueError("execution exit code is invalid")
        if self.stdout_log != "stdout.log" or self.stderr_log != "stderr.log":
            raise ValueError("execution log paths must remain job-relative and fixed")
        if self.output_sha256 is not None:
            _require_sha256(self.output_sha256, "execution output hash")
        output_metadata = (self.output_sample_rate, self.output_channels, self.output_sample_count)
        if self.output_sha256 is None and any(value is not None for value in output_metadata):
            raise ValueError("execution output metadata requires an output hash")
        if self.output_sha256 is not None and (
            self.output_sample_rate not in (44_100, 48_000)
            or self.output_channels != 1
            or not isinstance(self.output_sample_count, int)
            or isinstance(self.output_sample_count, bool)
            or self.output_sample_count <= 0
        ):
            raise ValueError("execution output metadata is invalid")
        if self.status == JobStatus.VERIFIED and self.output_sha256 is None:
            raise ValueError("verified execution record requires output metadata")
        if self.status in {JobStatus.FAILED, JobStatus.CANCELLED} and self.failure_code is None:
            raise ValueError("failed execution record requires a failure code")
        if self.status not in {JobStatus.FAILED, JobStatus.CANCELLED} and self.failure_code is not None:
            raise ValueError("successful execution record cannot carry a failure code")
        if self.candidate_id is not None:
            raise ValueError("immutable execution record is written before Candidate publication")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        value["failure_code"] = self.failure_code.value if self.failure_code else None
        return value

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ExecutionRecord":
        expected = {
            "schema_version", "job_id", "request_id", "repair_region_id", "guide_source_artifact_id", "runner_id",
            "runner_version", "model_bundle_id", "bundle_descriptor_sha256", "approval_snapshot_sha256",
            "runtime_profile_id", "runtime_profile_sha256",
            "request_manifest_sha256", "generation_spec_sha256", "staging_manifest_sha256",
            "asset_execution_manifest_sha256", "execution_envelope_sha256", "launch_manifest_sha256",
            "manifest_sha256", "status", "failure_code", "exit_code", "started_at", "finished_at",
            "elapsed_milliseconds", "stdout_log", "stderr_log", "output_sha256",
            "output_sample_rate", "output_channels", "output_sample_count", "candidate_id"
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("execution record has unknown or missing fields")
        return cls(
            **{
                **value,
                "status": JobStatus(value["status"]),
                "failure_code": FailureCode(value["failure_code"]) if value["failure_code"] else None,
            }
        )

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "ExecutionRecord":
        return cls.from_dict(strict_json_loads(payload, field="execution record"))


@dataclass(frozen=True, slots=True)
class GenerationOutcome:
    job_id: str
    status: JobStatus
    manifest_relative_path: str
    execution_record_relative_path: str
    candidate_id: str | None = None
    output_sha256: str | None = None
    failure: GenerationFailureRecord | None = None

    @property
    def succeeded(self) -> bool:
        return self.status in {JobStatus.PREFLIGHT_PASSED, JobStatus.PUBLISHED}
