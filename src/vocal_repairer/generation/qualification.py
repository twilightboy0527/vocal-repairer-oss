from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
from typing import Any, Iterable

from .contracts import FailureCode, GenerationFailure, RunnerStage


_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_LOGICAL_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_RELATIVE_PATH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,511}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be uppercase SHA-256")


def _require_logical_name(value: str, field: str) -> None:
    if not isinstance(value, str) or not _LOGICAL_NAME.fullmatch(value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} is invalid")


def _require_https(value: str, field: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"https:[/][/][^/@\s]+(?:/[^@\s]*)?", value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be an HTTPS URL without credentials")


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest().upper()


class ClosureState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"


class EvidenceStatus(StrEnum):
    CONFIRMED = "confirmed"
    DERIVED = "derived"
    UNKNOWN = "unknown"


class ApprovalStatus(StrEnum):
    DENIED = "denied"
    PENDING_USER_APPROVAL = "pending_user_approval"
    APPROVED = "approved"


@dataclass(frozen=True, slots=True)
class FileArtifactRequirement:
    logical_name: str
    filename: str
    source_url: str
    publisher: str
    role: str
    license: str
    required: bool
    expected_size: int | None
    expected_sha256: str | None
    provenance_status: EvidenceStatus
    approval_status: ApprovalStatus = ApprovalStatus.DENIED

    def __post_init__(self) -> None:
        _require_logical_name(self.logical_name, "asset logical name")
        if (
            not isinstance(self.filename, str)
            or not _RELATIVE_PATH.fullmatch(self.filename)
            or ".." in Path(self.filename).parts
            or Path(self.filename).is_absolute()
            or "\\" in self.filename
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset filename must be a portable relative path")
        _require_https(self.source_url, "asset source URL")
        if not all(isinstance(value, str) and value for value in (self.publisher, self.role, self.license)):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset provenance fields must be non-empty")
        if not isinstance(self.required, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset required flag must be boolean")
        if self.expected_size is not None and (
            not isinstance(self.expected_size, int)
            or isinstance(self.expected_size, bool)
            or self.expected_size <= 0
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset expected size is invalid")
        if self.expected_sha256 is not None:
            _require_sha256(self.expected_sha256, "asset expected hash")
        if self.provenance_status == EvidenceStatus.CONFIRMED and (
            self.expected_size is None or self.expected_sha256 is None
        ):
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "confirmed asset identity requires exact size and SHA-256",
            )
        if self.approval_status == ApprovalStatus.APPROVED and self.provenance_status != EvidenceStatus.CONFIRMED:
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "unconfirmed asset cannot be approved")

    def to_dict(self) -> dict[str, object]:
        return {
            "logical_name": self.logical_name,
            "filename": self.filename,
            "source_url": self.source_url,
            "publisher": self.publisher,
            "role": self.role,
            "license": self.license,
            "required": self.required,
            "expected_size": self.expected_size,
            "expected_sha256": self.expected_sha256,
            "provenance_status": self.provenance_status.value,
            "approval_status": self.approval_status.value,
        }


@dataclass(frozen=True, slots=True)
class ObservedFileIdentity:
    logical_name: str
    approved_root: str
    relative_path: str
    byte_size: int
    sha256_digest: str
    regular_file: bool
    reparse_point: bool
    single_link: bool

    def __post_init__(self) -> None:
        _require_logical_name(self.logical_name, "observed asset logical name")
        if not isinstance(self.approved_root, str) or not Path(self.approved_root).is_absolute():
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed approved root must be absolute")
        if (
            not isinstance(self.relative_path, str)
            or not _RELATIVE_PATH.fullmatch(self.relative_path)
            or Path(self.relative_path).is_absolute()
            or ".." in Path(self.relative_path).parts
            or "\\" in self.relative_path
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed asset path must remain relative")
        if not isinstance(self.byte_size, int) or isinstance(self.byte_size, bool) or self.byte_size <= 0:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed asset size is invalid")
        _require_sha256(self.sha256_digest, "observed asset hash")
        if not all(isinstance(value, bool) for value in (self.regular_file, self.reparse_point, self.single_link)):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed filesystem flags must be boolean")

    @classmethod
    def inspect(cls, logical_name: str, approved_root: Path, relative_path: str) -> "ObservedFileIdentity":
        _require_logical_name(logical_name, "observed asset logical name")
        root = approved_root.resolve(strict=True)
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset inspection path escapes the approved root")
        candidate = root / relative
        try:
            metadata = candidate.lstat()
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
        except (FileNotFoundError, ValueError) as exc:
            raise GenerationFailure(
                FailureCode.ASSET_MISSING,
                "asset is missing or outside the approved root",
                stage=RunnerStage.PREFLIGHT,
            ) from exc
        reparse = candidate.is_symlink() or bool(
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
        regular = stat.S_ISREG(metadata.st_mode)
        single_link = getattr(metadata, "st_nlink", 1) == 1
        if reparse or not regular or not single_link or metadata.st_size <= 0:
            raise GenerationFailure(
                FailureCode.VERIFY_FAILED,
                "asset must be a non-reparse regular file with one link",
                stage=RunnerStage.PREFLIGHT,
            )
        digest = sha256()
        with candidate.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
        return cls(
            logical_name=logical_name,
            approved_root=str(root),
            relative_path=relative.as_posix(),
            byte_size=metadata.st_size,
            sha256_digest=digest.hexdigest().upper(),
            regular_file=regular,
            reparse_point=reparse,
            single_link=single_link,
        )


@dataclass(frozen=True, slots=True)
class VerifiedFileIdentity:
    requirement: FileArtifactRequirement
    observation: ObservedFileIdentity

    def __post_init__(self) -> None:
        if self.requirement.logical_name != self.observation.logical_name:
            raise GenerationFailure(FailureCode.ASSET_IDENTITY_MISMATCH, "asset logical identity mismatch")
        if self.requirement.filename != self.observation.relative_path:
            raise GenerationFailure(FailureCode.ASSET_IDENTITY_MISMATCH, "asset path identity mismatch")
        if self.requirement.expected_size != self.observation.byte_size:
            raise GenerationFailure(FailureCode.ASSET_IDENTITY_MISMATCH, "asset size identity mismatch")
        if self.requirement.expected_sha256 != self.observation.sha256_digest:
            raise GenerationFailure(FailureCode.ASSET_IDENTITY_MISMATCH, "asset SHA-256 identity mismatch")
        if not self.observation.regular_file or self.observation.reparse_point or not self.observation.single_link:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "asset filesystem identity is unsafe")


class AssetIdentityVerifier:
    @staticmethod
    def verify(
        requirement: FileArtifactRequirement,
        observation: ObservedFileIdentity,
    ) -> VerifiedFileIdentity:
        if requirement.provenance_status != EvidenceStatus.CONFIRMED:
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "asset provenance is not confirmed")
        return VerifiedFileIdentity(requirement, observation)


@dataclass(frozen=True, slots=True)
class PackageArtifactIdentity:
    package: str
    version: str
    filename: str
    sha256_digest: str
    source_url: str
    direct: bool

    def __post_init__(self) -> None:
        if not isinstance(self.package, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.package):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "package name is invalid")
        if not isinstance(self.version, str) or not _VERSION.fullmatch(self.version):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "package version must be exact")
        if not isinstance(self.filename, str) or not self.filename.endswith((".whl", ".tar.gz", ".zip")):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "package artifact filename is invalid")
        _require_sha256(self.sha256_digest, "package artifact hash")
        _require_https(self.source_url, "package artifact source URL")
        if not isinstance(self.direct, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "package direct flag must be boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "package": self.package,
            "version": self.version,
            "filename": self.filename,
            "sha256": self.sha256_digest,
            "source_url": self.source_url,
            "direct": self.direct,
        }


@dataclass(frozen=True, slots=True)
class DependencyLockManifest:
    lock_id: str
    target_python: str
    target_platform: str
    source_requirements_sha256: str
    resolver: str
    packages: tuple[PackageArtifactIdentity, ...]
    transitive_resolution_complete: bool
    native_dll_inventory_complete: bool

    def __post_init__(self) -> None:
        _require_logical_name(self.lock_id, "dependency lock ID")
        if not re.fullmatch(r"3\.12\.\d+", self.target_python):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime Python must be exact CPython 3.12.x")
        if self.target_platform != "win_amd64":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime lock must target win_amd64")
        _require_sha256(self.source_requirements_sha256, "source requirements hash")
        if self.resolver != "uv":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Phase 2-A runtime lock must use uv")
        if not isinstance(self.packages, tuple) or any(
            not isinstance(item, PackageArtifactIdentity) for item in self.packages
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "package lock entries must be immutable")
        names = [(item.package.casefold(), item.version, item.filename) for item in self.packages]
        if len(names) != len(set(names)):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "package lock contains duplicate artifacts")
        if not isinstance(self.transitive_resolution_complete, bool) or not isinstance(
            self.native_dll_inventory_complete, bool
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "dependency closure flags must be boolean")

    @property
    def closure_state(self) -> ClosureState:
        return (
            ClosureState.CLOSED
            if self.packages and self.transitive_resolution_complete and self.native_dll_inventory_complete
            else ClosureState.OPEN
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "lock_id": self.lock_id,
            "target_python": self.target_python,
            "target_platform": self.target_platform,
            "source_requirements_sha256": self.source_requirements_sha256,
            "resolver": self.resolver,
            "packages": [item.to_dict() for item in self.packages],
            "transitive_resolution_complete": self.transitive_resolution_complete,
            "native_dll_inventory_complete": self.native_dll_inventory_complete,
            "closure_state": self.closure_state.value,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class GpuHardwareEvidence:
    index: int
    name: str
    memory_mib: int
    driver_version: str
    compute_capability: str
    evidence_source: str = "nvidia-smi"

    def __post_init__(self) -> None:
        if not isinstance(self.index, int) or isinstance(self.index, bool) or self.index < 0:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "GPU index is invalid")
        if not isinstance(self.name, str) or not self.name:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "GPU name is missing")
        if not isinstance(self.memory_mib, int) or isinstance(self.memory_mib, bool) or self.memory_mib <= 0:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "GPU memory is invalid")
        if not re.fullmatch(r"\d+(?:\.\d+)+", self.driver_version):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "GPU driver version is invalid")
        if not re.fullmatch(r"\d+\.\d+", self.compute_capability):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "GPU compute capability is invalid")
        if self.evidence_source != "nvidia-smi":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "GPU evidence source is unsupported")

    @classmethod
    def parse_nvidia_smi_csv(cls, value: str) -> "GpuHardwareEvidence":
        fields = [item.strip() for item in value.strip().split(",")]
        if len(fields) != 6:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "nvidia-smi evidence has an invalid shape")
        index, name, memory, _uuid, driver, compute = fields
        try:
            return cls(int(index), name, int(memory), driver, compute)
        except ValueError as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "nvidia-smi evidence is invalid") from exc


@dataclass(frozen=True, slots=True)
class CudaRuntimeEvidence:
    requested_device: str
    runtime_executable_sha256: str
    torch_version: str
    torch_cuda_version: str
    cuda_available: bool
    observed_device_name: str
    observed_memory_mib: int
    probe_exit_code: int

    def __post_init__(self) -> None:
        if not re.fullmatch(r"cuda:\d+", self.requested_device):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime CUDA device must be explicit")
        _require_sha256(self.runtime_executable_sha256, "runtime executable hash")
        if not all(isinstance(value, str) and value for value in (
            self.torch_version,
            self.torch_cuda_version,
            self.observed_device_name,
        )):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime CUDA metadata is incomplete")
        if not isinstance(self.cuda_available, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime CUDA availability must be boolean")
        if not isinstance(self.observed_memory_mib, int) or self.observed_memory_mib <= 0:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime CUDA memory observation is invalid")
        if not isinstance(self.probe_exit_code, int):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime CUDA probe exit code is invalid")


class StrictCudaVerifier:
    def __init__(self, *, expected_name: str, minimum_memory_mib: int = 15_000) -> None:
        if not expected_name or minimum_memory_mib <= 0:
            raise ValueError("strict CUDA verifier configuration is invalid")
        self.expected_name = expected_name
        self.minimum_memory_mib = minimum_memory_mib

    def verify_hardware(self, requested_device: str, evidence: GpuHardwareEvidence) -> None:
        match = re.fullmatch(r"cuda:(\d+)", requested_device)
        if (
            match is None
            or int(match.group(1)) != evidence.index
            or evidence.name != self.expected_name
            or evidence.memory_mib < self.minimum_memory_mib
        ):
            raise GenerationFailure(
                FailureCode.DEVICE_UNAVAILABLE,
                "the exact CUDA hardware is unavailable; fallback is forbidden",
                stage=RunnerStage.PREFLIGHT,
            )

    def verify_runtime(
        self,
        requested_device: str,
        hardware: GpuHardwareEvidence,
        runtime: CudaRuntimeEvidence,
        *,
        executable_sha256: str,
        torch_version: str,
        torch_cuda_version: str,
    ) -> None:
        self.verify_hardware(requested_device, hardware)
        _require_sha256(executable_sha256, "expected runtime executable hash")
        if (
            runtime.requested_device != requested_device
            or runtime.runtime_executable_sha256 != executable_sha256
            or runtime.torch_version != torch_version
            or runtime.torch_cuda_version != torch_cuda_version
            or not runtime.cuda_available
            or runtime.probe_exit_code != 0
            or runtime.observed_device_name != hardware.name
            or runtime.observed_memory_mib < self.minimum_memory_mib
        ):
            raise GenerationFailure(
                FailureCode.DEVICE_UNAVAILABLE,
                "the isolated runtime did not prove the requested CUDA device",
                stage=RunnerStage.PREFLIGHT,
            )


@dataclass(frozen=True, slots=True)
class RuntimeSourceIdentity:
    repository_url: str
    commit: str
    tree_sha1: str
    source_archive_url: str
    source_archive_sha256: str
    source_archive_size: int
    entrypoint: str
    entrypoint_sha256: str
    config_sha256: str
    requirements_sha256: str
    release_tag: str | None

    def __post_init__(self) -> None:
        for value, field in ((self.repository_url, "repository URL"), (self.source_archive_url, "source archive URL")):
            _require_https(value, field)
        if not _COMMIT.fullmatch(self.commit) or not _COMMIT.fullmatch(self.tree_sha1):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime commit/tree identity is invalid")
        for value, field in (
            (self.source_archive_sha256, "source archive hash"),
            (self.entrypoint_sha256, "entrypoint hash"),
            (self.config_sha256, "config hash"),
            (self.requirements_sha256, "requirements hash"),
        ):
            _require_sha256(value, field)
        if not isinstance(self.source_archive_size, int) or self.source_archive_size <= 0:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "source archive size is invalid")
        if self.entrypoint != "infer/cli.py":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime entrypoint is unsupported")


@dataclass(frozen=True, slots=True)
class ClosureReport:
    closure_state: ClosureState
    blockers: tuple[str, ...]
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.blockers, tuple) or any(not isinstance(item, str) or not item for item in self.blockers):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "closure blockers must be immutable strings")
        if self.closure_state == ClosureState.CLOSED and self.blockers:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "closed qualification cannot retain blockers")
        if self.closure_state == ClosureState.OPEN and not self.blockers:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "open qualification must name blockers")
        if self.checkpoint_loading_permitted or self.production_approved:
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "Phase 2-A.5 cannot grant load or production authority")


def evaluate_closure(
    *,
    source: RuntimeSourceIdentity,
    dependency_lock: DependencyLockManifest,
    required_assets: Iterable[FileArtifactRequirement],
    verified_assets: Iterable[VerifiedFileIdentity],
    hardware_evidence: GpuHardwareEvidence | None,
    runtime_cuda_evidence: CudaRuntimeEvidence | None,
    checkpoint_metadata_complete: bool,
    rights_complete: bool,
    external_f0_path_supported: bool,
) -> ClosureReport:
    del source  # Construction already validates the fixed source identity.
    required = {item.logical_name: item for item in required_assets if item.required}
    verified = {item.requirement.logical_name: item for item in verified_assets}
    blockers: list[str] = []
    if dependency_lock.closure_state != ClosureState.CLOSED:
        blockers.append("dependency_lock_open")
    for name, requirement in sorted(required.items()):
        if name not in verified:
            blockers.append(f"required_asset_unverified:{name}")
        elif requirement.approval_status != ApprovalStatus.APPROVED:
            blockers.append(f"required_asset_unapproved:{name}")
    if hardware_evidence is None:
        blockers.append("gpu_hardware_unobserved")
    if runtime_cuda_evidence is None:
        blockers.append("isolated_runtime_cuda_probe_missing")
    if not checkpoint_metadata_complete:
        blockers.append("checkpoint_metadata_unknown")
    if not rights_complete:
        blockers.append("asset_rights_open")
    if not external_f0_path_supported:
        blockers.append("external_f0_path_not_supported_by_cli")
    return ClosureReport(
        ClosureState.OPEN if blockers else ClosureState.CLOSED,
        tuple(blockers),
    )


class OfflineSchemaRegistry:
    """Resolve only in-memory schema IDs and local fragments.

    The `$schema` metaschema declaration is treated as data. It is never
    fetched. Any `$ref` outside the supplied registry fails closed.
    """

    def __init__(self, schemas: Iterable[dict[str, Any]]) -> None:
        registry: dict[str, dict[str, Any]] = {}
        for schema in schemas:
            if not isinstance(schema, dict) or not isinstance(schema.get("$id"), str):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "schema registry entry requires an $id")
            schema_id = schema["$id"]
            if not re.fullmatch(r"https:[/][/]vocal-repairer[.]local/schemas/[^#\s]+", schema_id):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "schema ID must use vocal-repairer.local")
            if schema_id in registry:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "schema registry IDs must be unique")
            registry[schema_id] = schema
        self._registry = registry

    @property
    def schema_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._registry))

    def verify_reference_closure(self) -> None:
        for schema_id, schema in self._registry.items():
            self._walk(schema, schema_id)

    def _walk(self, value: Any, base_id: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "$ref":
                    self._verify_ref(item, base_id)
                else:
                    self._walk(item, base_id)
        elif isinstance(value, list):
            for item in value:
                self._walk(item, base_id)

    def _verify_ref(self, reference: Any, base_id: str) -> None:
        if not isinstance(reference, str) or not reference:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "schema reference must be a string")
        if reference.startswith("#/") or reference == "#":
            return
        reference_base = reference.split("#", 1)[0]
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", reference_base):
            base = reference_base
        else:
            base = base_id.rsplit("/", 1)[0] + "/" + reference_base
        if base not in self._registry:
            raise GenerationFailure(
                FailureCode.VERIFY_FAILED,
                "schema reference is not present in the in-memory offline registry",
                stage=RunnerStage.PREFLIGHT,
            )
