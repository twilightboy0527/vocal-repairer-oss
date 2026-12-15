from __future__ import annotations

"""Fail-closed, model-free qualification for an approved Model Bundle.

This module deliberately has no model framework, network, downloader, archive
extraction, or process imports. It compares declarations with caller-supplied
static observations and never loads an asset.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
import math
import re
from typing import Iterable, Mapping

from .contracts import FailureCode, GenerationFailure, RunnerStage
from .qualification import (
    ApprovalStatus,
    AssetIdentityVerifier,
    ClosureState,
    EvidenceStatus,
    FileArtifactRequirement,
    ObservedFileIdentity,
    VerifiedFileIdentity,
)


_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_BUNDLE_ID = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class RightsStatus(StrEnum):
    SUFFICIENT_PERSONAL_LOCAL = "sufficient_personal_local"
    UNKNOWN = "unknown"
    PROHIBITED = "prohibited"


class CompatibilityStatus(StrEnum):
    CONFIRMED = "confirmed"
    DERIVED = "derived"
    UNKNOWN = "unknown"


class NetworkIsolation(StrEnum):
    PARTIAL = "partial"
    FULL = "full"


class NetworkControlStrategy(StrEnum):
    AUDIT_HOOK_ONLY = "audit_hook_only"
    EPHEMERAL_FIREWALL = "ephemeral_firewall"
    RESTRICTED_TOKEN = "restricted_token"
    COMBINATION = "audit_hook_ephemeral_firewall_restricted_worker"


class PreloadPermission(StrEnum):
    FALSE = "false"
    PENDING_USER_APPROVAL = "pending_user_approval"


class MetricEvidenceKind(StrEnum):
    OBSERVED = "observed"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ResourceMetricEvidence:
    """Prevents estimates and no-load observations being labelled model measurements."""

    metric_name: str
    kind: MetricEvidenceKind
    value: float | None
    unit: str
    method: str | None
    evidence_sha256: str | None
    assumptions: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.metric_name, str) or not _BUNDLE_ID.fullmatch(self.metric_name):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "resource metric name is invalid")
        if not isinstance(self.kind, MetricEvidenceKind) or self.unit not in {"bytes", "milliseconds"}:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "resource metric evidence type/unit is invalid")
        if self.kind == MetricEvidenceKind.OBSERVED:
            if (
                not isinstance(self.value, (int, float)) or isinstance(self.value, bool)
                or not math.isfinite(float(self.value)) or self.value < 0
                or not self.method or self.evidence_sha256 is None or self.assumptions is not None
            ):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed metric requires value, method, and evidence only")
            if "no-load" in self.method.lower() and self.metric_name in {"model_peak_vram", "model_latency"}:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "no-load evidence cannot become a model measurement")
            if not _SHA256.fullmatch(self.evidence_sha256):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed metric evidence hash is invalid")
        elif self.kind == MetricEvidenceKind.ESTIMATED:
            if (
                not isinstance(self.value, (int, float)) or isinstance(self.value, bool)
                or not math.isfinite(float(self.value)) or self.value < 0
                or not self.assumptions or self.method is not None or self.evidence_sha256 is not None
            ):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "estimated metric requires value and assumptions only")
        elif any(value is not None for value in (self.value, self.method, self.evidence_sha256, self.assumptions)):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "unknown metric cannot carry a value or evidence")


@dataclass(frozen=True, slots=True)
class NetworkEnforcementEvidence:
    isolation: NetworkIsolation
    os_egress_rule_observed: bool
    negative_connect_probe_passed: bool
    rollback_verified: bool

    def __post_init__(self) -> None:
        flags = (self.os_egress_rule_observed, self.negative_connect_probe_passed, self.rollback_verified)
        if not isinstance(self.isolation, NetworkIsolation) or any(not isinstance(item, bool) for item in flags):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "network enforcement evidence is invalid")
        if self.isolation == NetworkIsolation.FULL and not all(flags):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "full network isolation requires OS rule, negative probe, and rollback evidence")


@dataclass(frozen=True, slots=True)
class WindowsWorkerNetworkPolicy:
    strategy: NetworkControlStrategy
    worker_scoped: bool
    permanent_global_rule: bool
    audit_hook_enabled: bool
    os_egress_deny_observed: bool
    external_connect_denied: bool
    required_local_ipc_passed: bool
    rollback_verified: bool

    def __post_init__(self) -> None:
        flags = (
            self.worker_scoped, self.permanent_global_rule, self.audit_hook_enabled,
            self.os_egress_deny_observed, self.external_connect_denied,
            self.required_local_ipc_passed, self.rollback_verified,
        )
        if not isinstance(self.strategy, NetworkControlStrategy) or any(not isinstance(item, bool) for item in flags):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Windows worker network policy is invalid")
        if self.permanent_global_rule:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "permanent global firewall rules are forbidden")

    @property
    def isolation(self) -> NetworkIsolation:
        qualified = (
            self.strategy == NetworkControlStrategy.COMBINATION
            and self.worker_scoped
            and self.audit_hook_enabled
            and self.os_egress_deny_observed
            and self.external_connect_denied
            and self.required_local_ipc_passed
            and self.rollback_verified
        )
        return NetworkIsolation.FULL if qualified else NetworkIsolation.PARTIAL


@dataclass(frozen=True, slots=True)
class ObservedBundleAssetSet:
    """Assets collected directly from the approved filesystem root."""

    verified_assets: tuple[VerifiedFileIdentity, ...]

    def __post_init__(self) -> None:
        names = tuple(item.requirement.logical_name for item in self.verified_assets)
        if len(names) != len(set(names)):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed asset set contains duplicates")

    def as_mapping(self) -> dict[str, VerifiedFileIdentity]:
        return {item.requirement.logical_name: item for item in self.verified_assets}


@dataclass(frozen=True, slots=True)
class BundleAssetPolicy:
    requirement: FileArtifactRequirement
    rights_status: RightsStatus
    compatibility_status: CompatibilityStatus
    optional_enhancement: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.requirement, FileArtifactRequirement):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle asset requires a file declaration")
        if not isinstance(self.rights_status, RightsStatus) or not isinstance(
            self.compatibility_status, CompatibilityStatus
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle asset closure status is invalid")
        if not isinstance(self.optional_enhancement, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "optional enhancement flag must be boolean")
        if self.optional_enhancement and self.requirement.required:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "a required asset cannot be an optional enhancement")


@dataclass(frozen=True, slots=True)
class RuntimePreloadPolicy:
    runtime_profile_id: str
    python_version: str
    torch_version: str
    torchaudio_version: str
    rvc_commit: str
    dependency_lock_sha256: str
    requested_device: str
    gpu_name: str
    network_isolation: NetworkIsolation
    offline_required: bool = True
    auto_download_allowed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.runtime_profile_id, str) or not _BUNDLE_ID.fullmatch(self.runtime_profile_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime profile ID is invalid")
        if not all(isinstance(value, str) and value for value in (
            self.python_version,
            self.torch_version,
            self.torchaudio_version,
            self.requested_device,
            self.gpu_name,
        )):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime identity values must be non-empty")
        if not _COMMIT.fullmatch(self.rvc_commit):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime commit is invalid")
        if not _SHA256.fullmatch(self.dependency_lock_sha256):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "dependency lock hash is invalid")
        if self.requested_device != "cuda:0":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Phase 2-A.7 requires explicit cuda:0")
        if not isinstance(self.network_isolation, NetworkIsolation):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "network isolation declaration is invalid")
        if self.offline_required is not True or self.auto_download_allowed is not False:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pre-load qualification must be offline with downloads disabled")


@dataclass(frozen=True, slots=True)
class RuntimePreloadObservation:
    runtime_profile_id: str
    python_version: str
    torch_version: str
    torchaudio_version: str
    rvc_commit: str
    dependency_lock_sha256: str
    requested_device: str
    actual_device: str
    gpu_name: str
    network_isolation: NetworkIsolation
    network_attempted: bool
    auto_download_observed: bool

    def __post_init__(self) -> None:
        flags = (self.network_attempted, self.auto_download_observed)
        if any(not isinstance(flag, bool) for flag in flags):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime observation flags must be boolean")
        if not isinstance(self.network_isolation, NetworkIsolation):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed network isolation is invalid")


@dataclass(frozen=True, slots=True)
class PreloadGateDecision:
    closure_state: ClosureState
    blockers: tuple[str, ...]
    checkpoint_loading_permitted: PreloadPermission
    production_approved: bool = False
    load_authority: str = "denied"

    def __post_init__(self) -> None:
        if not isinstance(self.closure_state, ClosureState):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pre-load closure state is invalid")
        if not isinstance(self.blockers, tuple) or any(not isinstance(item, str) or not item for item in self.blockers):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pre-load blockers must be immutable strings")
        if self.closure_state == ClosureState.OPEN:
            if not self.blockers or self.checkpoint_loading_permitted != PreloadPermission.FALSE:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "an open bundle must remain denied and name blockers")
        elif self.blockers or self.checkpoint_loading_permitted != PreloadPermission.PENDING_USER_APPROVAL:
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "a technically closed bundle may only wait for explicit user approval",
            )
        if self.production_approved or self.load_authority != "denied":
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "Phase 2-A.7 cannot grant production or load authority")


class ApprovedAssetResolver:
    """Resolve by bundle identity and logical asset name, never by caller path."""

    def __init__(self, bundle_id: str, approved_root: Path, assets: Iterable[BundleAssetPolicy]) -> None:
        if not isinstance(bundle_id, str) or not _BUNDLE_ID.fullmatch(bundle_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle ID is invalid")
        if not isinstance(approved_root, Path) or not approved_root.is_absolute():
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "approved asset root must be absolute")
        declared: dict[str, BundleAssetPolicy] = {}
        for asset in assets:
            name = asset.requirement.logical_name
            if name in declared:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle asset logical names must be unique")
            declared[name] = asset
        if not declared:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle must declare at least one asset")
        self.bundle_id = bundle_id
        self.approved_root = approved_root
        self._assets = declared

    def inspect(self, logical_name: str) -> VerifiedFileIdentity:
        try:
            asset = self._assets[logical_name]
        except KeyError as exc:
            raise GenerationFailure(FailureCode.ASSET_MISSING, "asset is not declared by the approved bundle") from exc
        observation = ObservedFileIdentity.inspect(
            logical_name,
            self.approved_root,
            asset.requirement.filename,
        )
        return AssetIdentityVerifier.verify(asset.requirement, observation)

    def resolve_for_load(self, logical_name: str) -> Path:
        try:
            asset = self._assets[logical_name]
        except KeyError as exc:
            raise GenerationFailure(FailureCode.ASSET_MISSING, "asset is not declared by the approved bundle") from exc
        if asset.requirement.approval_status != ApprovalStatus.APPROVED:
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "asset path cannot be released before explicit approval",
                stage=RunnerStage.PREFLIGHT,
            )
        if (
            asset.rights_status != RightsStatus.SUFFICIENT_PERSONAL_LOCAL
            or asset.compatibility_status != CompatibilityStatus.CONFIRMED
        ):
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "asset rights and runtime compatibility must be closed before path release",
                stage=RunnerStage.PREFLIGHT,
            )
        verified = self.inspect(logical_name)
        return (Path(verified.observation.approved_root) / verified.observation.relative_path).resolve(strict=True)

    def observe_all(self) -> ObservedBundleAssetSet:
        """Collect declared assets from disk; optional missing files remain absent."""

        verified: list[VerifiedFileIdentity] = []
        for logical_name, asset in sorted(self._assets.items()):
            try:
                verified.append(self.inspect(logical_name))
            except GenerationFailure as exc:
                if not asset.requirement.required and exc.code == FailureCode.ASSET_MISSING:
                    continue
                raise
        return ObservedBundleAssetSet(tuple(verified))


class ModelBundlePreloadVerifier:
    @staticmethod
    def verify_runtime(policy: RuntimePreloadPolicy, observation: RuntimePreloadObservation) -> None:
        if not isinstance(policy, RuntimePreloadPolicy) or not isinstance(observation, RuntimePreloadObservation):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime qualification values are invalid")
        expected = (
            policy.runtime_profile_id,
            policy.python_version,
            policy.torch_version,
            policy.torchaudio_version,
            policy.rvc_commit,
            policy.dependency_lock_sha256,
            policy.requested_device,
            policy.gpu_name,
            policy.network_isolation,
        )
        observed = (
            observation.runtime_profile_id,
            observation.python_version,
            observation.torch_version,
            observation.torchaudio_version,
            observation.rvc_commit,
            observation.dependency_lock_sha256,
            observation.requested_device,
            observation.gpu_name,
            observation.network_isolation,
        )
        if expected != observed:
            raise GenerationFailure(
                FailureCode.RUNTIME_NOT_READY,
                "observed runtime differs from the approved declaration",
                stage=RunnerStage.PREFLIGHT,
            )
        if observation.actual_device != policy.requested_device:
            raise GenerationFailure(
                FailureCode.DEVICE_UNAVAILABLE,
                "requested CUDA device was not selected; fallback is forbidden",
                stage=RunnerStage.PREFLIGHT,
            )
        if observation.network_attempted or observation.auto_download_observed:
            raise GenerationFailure(
                FailureCode.RUNTIME_NOT_READY,
                "network or automatic download activity was observed during pre-load qualification",
                stage=RunnerStage.PREFLIGHT,
            )

    @staticmethod
    def evaluate(
        assets: Iterable[BundleAssetPolicy],
        verified_assets: Mapping[str, VerifiedFileIdentity],
        *,
        checkpoint_metadata_complete: bool,
        external_f0_consumption_supported: bool,
        control_artifact_contract_closed: bool,
    ) -> PreloadGateDecision:
        for value, field in (
            (checkpoint_metadata_complete, "checkpoint metadata closure"),
            (external_f0_consumption_supported, "external F0 consumption closure"),
            (control_artifact_contract_closed, "control artifact contract closure"),
        ):
            if not isinstance(value, bool):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be boolean")
        declared: dict[str, BundleAssetPolicy] = {}
        blockers: list[str] = []
        for asset in assets:
            name = asset.requirement.logical_name
            if name in declared:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle asset logical names must be unique")
            declared[name] = asset
            verified = verified_assets.get(name)
            if verified is not None and verified.requirement != asset.requirement:
                raise GenerationFailure(
                    FailureCode.ASSET_IDENTITY_MISMATCH,
                    "verified asset does not match the bundle declaration",
                    stage=RunnerStage.PREFLIGHT,
                )
            if not asset.requirement.required:
                continue
            if verified is None:
                blockers.append(f"required_asset_missing:{name}")
            if asset.requirement.provenance_status != EvidenceStatus.CONFIRMED:
                blockers.append(f"required_asset_provenance_open:{name}")
            if asset.rights_status != RightsStatus.SUFFICIENT_PERSONAL_LOCAL:
                blockers.append(f"required_asset_rights_open:{name}")
            if asset.compatibility_status != CompatibilityStatus.CONFIRMED:
                blockers.append(f"required_asset_compatibility_open:{name}")
            if asset.requirement.approval_status == ApprovalStatus.DENIED:
                blockers.append(f"required_asset_approval_denied:{name}")
        unexpected = sorted(set(verified_assets) - set(declared))
        if unexpected:
            raise GenerationFailure(
                FailureCode.ASSET_IDENTITY_MISMATCH,
                "observed asset is not declared by the bundle",
                stage=RunnerStage.PREFLIGHT,
            )
        if not checkpoint_metadata_complete:
            blockers.append("checkpoint_metadata_open")
        if not external_f0_consumption_supported:
            blockers.append("external_f0_consumption_open")
        if not control_artifact_contract_closed:
            blockers.append("control_artifact_contract_open")
        unique_blockers = tuple(dict.fromkeys(blockers))
        if unique_blockers:
            return PreloadGateDecision(
                ClosureState.OPEN,
                unique_blockers,
                PreloadPermission.FALSE,
            )
        return PreloadGateDecision(
            ClosureState.CLOSED,
            (),
            PreloadPermission.PENDING_USER_APPROVAL,
        )

    @classmethod
    def evaluate_observed(
        cls,
        assets: Iterable[BundleAssetPolicy],
        resolver: ApprovedAssetResolver,
        network_evidence: NetworkEnforcementEvidence,
        *,
        checkpoint_metadata_complete: bool,
        external_f0_consumption_supported: bool,
        control_artifact_contract_closed: bool,
    ) -> PreloadGateDecision:
        """Strict A.8 gate: observations come from the resolver, not caller DTOs."""

        policies = tuple(assets)
        if not isinstance(resolver, ApprovedAssetResolver) or not isinstance(network_evidence, NetworkEnforcementEvidence):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "observed preload inputs are invalid")
        if resolver.bundle_id == "":  # structurally unreachable; keeps identity check explicit
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "bundle resolver identity is invalid")
        observed = resolver.observe_all()
        decision = cls.evaluate(
            policies,
            observed.as_mapping(),
            checkpoint_metadata_complete=checkpoint_metadata_complete,
            external_f0_consumption_supported=external_f0_consumption_supported,
            control_artifact_contract_closed=control_artifact_contract_closed,
        )
        if network_evidence.isolation != NetworkIsolation.FULL:
            blockers = tuple(dict.fromkeys((*decision.blockers, "os_network_isolation_open")))
            return PreloadGateDecision(ClosureState.OPEN, blockers, PreloadPermission.FALSE)
        return decision
