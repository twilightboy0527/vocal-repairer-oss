from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re

from ..generation.contracts import (
    BundleApprovalScope,
    FailureCode,
    GenerationFailure,
    LoadAuthority,
    RunnerStage,
)
from .contracts import (
    LeadExtractionExecutionManifest,
    SeparationRequest,
    SeparationResult,
    SeparationTask,
    Stage2Route,
    Stage2RoutingDecision,
)


AUDIO_SEPARATOR_BASELINE_PACKAGE = "audio-separator"
AUDIO_SEPARATOR_BASELINE_VERSION = "0.44.2"
STRICT_LEAD_BACKEND_ID = "audio_separator.stage2.strict"
STAGE2_MINIMUM_WINDOW_MILLISECONDS = 500

STAGE1_BASELINE_PROFILES = (
    "vocal_balanced",
    "vocal_clean",
    "vocal_rvc",
)
STAGE2_MODEL_CANDIDATES = (
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "mel_band_roformer_karaoke_becruily.ckpt",
    "audio_separator_karaoke_ensemble",
)

_SHA256 = re.compile(r"^[0-9A-F]{64}$")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be uppercase SHA-256")


def _canonical_sha256(value: dict[str, object]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(payload).hexdigest().upper()


@dataclass(frozen=True, slots=True)
class SeparationRuntimeEvidence:
    """Declarative preflight evidence; construction never probes or loads a runtime."""

    backend_id: str
    runtime_profile_id: str
    runtime_profile_sha256: str
    package_name: str
    package_version: str
    runtime_available: bool
    required_packages_present: bool
    model_id: str
    model_descriptor_sha256: str
    model_asset_sha256: str
    model_asset_declared: bool
    approval_scope: BundleApprovalScope
    approved_by: str | None
    load_authority: LoadAuthority
    production_approved: bool
    requested_device: str
    available_devices: tuple[str, ...]
    stereo_qualified: bool = False
    network_access: str = "deny"
    auto_download: bool = False
    auto_discovery: bool = False

    def __post_init__(self) -> None:
        if self.backend_id != STRICT_LEAD_BACKEND_ID:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation evidence backend is not allowlisted")
        if not self.runtime_profile_id or not self.model_id:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation evidence identity is missing")
        for value, field in (
            (self.runtime_profile_sha256, "runtime profile hash"),
            (self.model_descriptor_sha256, "model descriptor hash"),
            (self.model_asset_sha256, "model asset hash"),
        ):
            _require_sha256(value, field)
        for name in (
            "runtime_available",
            "required_packages_present",
            "model_asset_declared",
            "production_approved",
            "stereo_qualified",
            "auto_download",
            "auto_discovery",
        ):
            if not isinstance(getattr(self, name), bool):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{name} must be boolean")
        if not isinstance(self.approval_scope, BundleApprovalScope) or not isinstance(self.load_authority, LoadAuthority):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation approval state is invalid")
        if self.load_authority != LoadAuthority.DENIED or self.production_approved:
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "Phase 2-A separation evidence must keep model loading denied",
            )
        if not re.fullmatch(r"cuda:\d+", self.requested_device):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Stage 2 requires an explicit CUDA device")
        if not isinstance(self.available_devices, tuple) or any(
            not isinstance(item, str) or not re.fullmatch(r"cuda:\d+", item)
            for item in self.available_devices
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "available devices must be explicit immutable CUDA IDs")
        if self.network_access != "deny" or self.auto_download or self.auto_discovery:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Stage 2 must remain offline without auto-discovery")

    def approval_snapshot_sha256(self) -> str:
        return _canonical_sha256(
            {
                "schema_version": "vocal-repairer.separation-approval/1.0",
                "backend_id": self.backend_id,
                "runtime_profile_sha256": self.runtime_profile_sha256,
                "model_descriptor_sha256": self.model_descriptor_sha256,
                "model_asset_sha256": self.model_asset_sha256,
                "approval_scope": self.approval_scope.value,
                "approved_by": self.approved_by,
                "load_authority": self.load_authority.value,
                "production_approved": self.production_approved,
            }
        )

    def execution_policy_sha256(self) -> str:
        return _canonical_sha256(
            {
                "schema_version": "vocal-repairer.separation-execution-policy/1.0",
                "requested_device": self.requested_device,
                "fallback_devices": [],
                "network_access": self.network_access,
                "auto_download": self.auto_download,
                "auto_discovery": self.auto_discovery,
            }
        )


@dataclass(frozen=True, slots=True)
class SeparationPreflightReport:
    schema_version: str
    backend_id: str
    request_sha256: str
    runtime_profile_sha256: str
    model_descriptor_sha256: str
    model_asset_sha256: str
    approval_snapshot_sha256: str
    execution_policy_sha256: str
    package_name: str
    package_version: str
    requested_device: str
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.separation-preflight/1.0":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation preflight schema is unsupported")
        if self.backend_id != STRICT_LEAD_BACKEND_ID:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation preflight backend is invalid")
        for value, field in (
            (self.request_sha256, "request hash"),
            (self.runtime_profile_sha256, "runtime profile hash"),
            (self.model_descriptor_sha256, "model descriptor hash"),
            (self.model_asset_sha256, "model asset hash"),
            (self.approval_snapshot_sha256, "approval snapshot hash"),
            (self.execution_policy_sha256, "execution policy hash"),
        ):
            _require_sha256(value, field)
        if self.checkpoint_loading_permitted or self.production_approved:
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "preflight cannot grant load or production authority")

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            {
                "schema_version": self.schema_version,
                "backend_id": self.backend_id,
                "request_sha256": self.request_sha256,
                "runtime_profile_sha256": self.runtime_profile_sha256,
                "model_descriptor_sha256": self.model_descriptor_sha256,
                "model_asset_sha256": self.model_asset_sha256,
                "approval_snapshot_sha256": self.approval_snapshot_sha256,
                "execution_policy_sha256": self.execution_policy_sha256,
                "package_name": self.package_name,
                "package_version": self.package_version,
                "requested_device": self.requested_device,
                "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
                "production_approved": self.production_approved,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest().upper()


class SeparationBackend(ABC):
    backend_id: str

    @abstractmethod
    def prepare(self, request: SeparationRequest) -> None: ...

    @abstractmethod
    def preflight(
        self,
        request: SeparationRequest,
        evidence: SeparationRuntimeEvidence,
    ) -> SeparationPreflightReport: ...

    @abstractmethod
    def execute(self, request: SeparationRequest) -> SeparationResult: ...

    @abstractmethod
    def verify(self, request: SeparationRequest, result: SeparationResult) -> SeparationResult: ...

    @abstractmethod
    def publish(
        self,
        request: SeparationRequest,
        manifest: LeadExtractionExecutionManifest,
    ) -> SeparationResult: ...


class StrictLeadSeparationBackend(SeparationBackend):
    """Non-loading Stage 2 boundary for the pinned audio-separator baseline."""

    backend_id = STRICT_LEAD_BACKEND_ID

    def prepare(self, request: SeparationRequest) -> None:
        if not isinstance(request, SeparationRequest):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Stage 2 requires SeparationRequest")
        if request.task != SeparationTask.CONDITIONAL_LEAD_EXTRACTION:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "strict Stage 2 cannot replace the Stage 1 splitter")
        if request.model_id not in STAGE2_MODEL_CANDIDATES:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Stage 2 model ID is not an allowlisted static candidate")
        minimum_samples = math.ceil(
            request.input_audio.sample_rate * STAGE2_MINIMUM_WINDOW_MILLISECONDS / 1_000
        )
        if request.render_span.length < minimum_samples:
            raise GenerationFailure(
                FailureCode.INVALID_SPAN,
                "localized Stage 2 input must include at least 500 ms of render context",
                stage=RunnerStage.PREPARE,
            )

    def preflight(
        self,
        request: SeparationRequest,
        evidence: SeparationRuntimeEvidence,
    ) -> SeparationPreflightReport:
        self.prepare(request)
        if evidence.approval_scope != BundleApprovalScope.PREFLIGHT_ONLY or evidence.approved_by != "user":
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "Stage 2 bundle has no explicit user preflight approval",
                stage=RunnerStage.PREFLIGHT,
            )
        if (
            not evidence.runtime_available
            or not evidence.required_packages_present
            or evidence.package_name != AUDIO_SEPARATOR_BASELINE_PACKAGE
            or evidence.package_version != AUDIO_SEPARATOR_BASELINE_VERSION
        ):
            raise GenerationFailure(
                FailureCode.RUNTIME_NOT_READY,
                "the pinned audio-separator 0.44.2 runtime is not declaratively qualified",
                stage=RunnerStage.PREFLIGHT,
            )
        if (
            evidence.runtime_profile_id != request.runtime_profile_id
            or evidence.runtime_profile_sha256 != request.runtime_profile_sha256
            or evidence.model_id != request.model_id
            or evidence.model_descriptor_sha256 != request.model_descriptor_sha256
            or evidence.model_asset_sha256 != request.model_asset_sha256
            or evidence.approval_snapshot_sha256() != request.approval_snapshot_sha256
            or evidence.execution_policy_sha256() != request.execution_policy_sha256
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "Stage 2 evidence differs from the frozen request")
        if not evidence.model_asset_declared:
            raise GenerationFailure(
                FailureCode.ASSET_MISSING,
                "Stage 2 model asset is not declared; fetching is forbidden",
                stage=RunnerStage.PREFLIGHT,
            )
        if evidence.requested_device not in evidence.available_devices:
            raise GenerationFailure(
                FailureCode.DEVICE_UNAVAILABLE,
                "the exact CUDA device is unavailable and fallback is forbidden",
                stage=RunnerStage.PREFLIGHT,
            )
        if request.preserve_stereo and not evidence.stereo_qualified:
            raise GenerationFailure(
                FailureCode.RUNTIME_NOT_READY,
                "stereo preservation is not qualified for this Stage 2 profile",
                stage=RunnerStage.PREFLIGHT,
            )
        return SeparationPreflightReport(
            schema_version="vocal-repairer.separation-preflight/1.0",
            backend_id=self.backend_id,
            request_sha256=request.sha256(),
            runtime_profile_sha256=request.runtime_profile_sha256,
            model_descriptor_sha256=request.model_descriptor_sha256,
            model_asset_sha256=request.model_asset_sha256,
            approval_snapshot_sha256=request.approval_snapshot_sha256,
            execution_policy_sha256=request.execution_policy_sha256,
            package_name=evidence.package_name,
            package_version=evidence.package_version,
            requested_device=evidence.requested_device,
        )

    def execute(self, request: SeparationRequest) -> SeparationResult:
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "Stage 2 checkpoint loading is denied in Phase 2-A",
            stage=RunnerStage.EXECUTE,
        )

    def verify(self, request: SeparationRequest, result: SeparationResult) -> SeparationResult:
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "no Stage 2 result can exist before model loading approval",
            stage=RunnerStage.VERIFY,
        )

    def publish(
        self,
        request: SeparationRequest,
        manifest: LeadExtractionExecutionManifest,
    ) -> SeparationResult:
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "Stage 2 output publication is denied in Phase 2-A",
            stage=RunnerStage.PUBLISH,
        )


class SeparationBackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, SeparationBackend] = {}

    def register(self, backend: SeparationBackend) -> None:
        # Phase 2-A's production-facing registry is deliberately closed. A new
        # backend needs a reviewed source change and cannot be injected through
        # an arbitrary in-process subclass.
        if type(backend) is not StrictLeadSeparationBackend:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation backend is invalid")
        if backend.backend_id in self._backends:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "separation backend is already registered")
        self._backends[backend.backend_id] = backend

    def resolve(self, backend_id: str) -> SeparationBackend:
        try:
            return self._backends[backend_id]
        except KeyError as exc:
            raise GenerationFailure(
                FailureCode.SEPARATION_BACKEND_UNAVAILABLE,
                "the requested separation backend is unavailable; fallback is forbidden",
                stage=RunnerStage.PREFLIGHT,
            ) from exc


@dataclass(frozen=True, slots=True)
class GuideLeadPipelinePlan:
    schema_version: str
    plan_id: str
    repair_revision_sha256: str
    candidate_base_sha256: str
    stage1_profile: str
    stage1_execution_sha256: str
    routing_decision: Stage2RoutingDecision
    execution_route: Stage2Route
    stage2_backend_id: str | None
    stage2_request: SeparationRequest | None
    routing_adoption_eligible: bool
    comparison_only: bool
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "vocal-repairer.guide-lead-pipeline-plan/1.0":
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pipeline plan schema is unsupported")
        if not re.fullmatch(r"plan_[0-9a-f]{32}", self.plan_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pipeline plan ID is invalid")
        for value, field in (
            (self.repair_revision_sha256, "repair revision hash"),
            (self.candidate_base_sha256, "Candidate base hash"),
            (self.stage1_execution_sha256, "Stage 1 execution hash"),
        ):
            _require_sha256(value, field)
        if self.stage1_profile not in STAGE1_BASELINE_PROFILES:
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "Stage 1 Lead path must use vocal_clean, vocal_balanced, or vocal_rvc",
            )
        if not isinstance(self.routing_decision, Stage2RoutingDecision):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pipeline plan requires a routing decision")
        if not isinstance(self.execution_route, Stage2Route) or self.execution_route not in self.routing_decision.selected_routes:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pipeline plan must select exactly one declared route")
        expected_comparison_only = self.execution_route in self.routing_decision.comparison_only_routes
        expected_adoptable = self.execution_route == self.routing_decision.production_route
        if (
            not isinstance(self.comparison_only, bool)
            or not isinstance(self.routing_adoption_eligible, bool)
            or self.comparison_only != expected_comparison_only
            or self.routing_adoption_eligible != expected_adoptable
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pipeline route adoption policy is inconsistent")
        if self.execution_route == Stage2Route.LEAD_EXTRACTION:
            if self.stage2_backend_id != STRICT_LEAD_BACKEND_ID or self.stage2_request is None:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "Stage 2 route requires backend and request")
            if (
                self.stage2_request.task != SeparationTask.CONDITIONAL_LEAD_EXTRACTION
                or self.stage2_request.routing_decision != self.routing_decision
                or self.stage2_request.input_parent_execution_sha256 != self.stage1_execution_sha256
            ):
                raise GenerationFailure(
                    FailureCode.INVALID_REQUEST,
                    "Stage 2 request must bind the exact pipeline routing decision",
                )
        elif self.stage2_backend_id is not None or self.stage2_request is not None:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "clean bypass cannot carry a Stage 2 request")
        if (
            not isinstance(self.checkpoint_loading_permitted, bool)
            or not isinstance(self.production_approved, bool)
            or self.checkpoint_loading_permitted
            or self.production_approved
        ):
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "Phase 2-A plan cannot grant approval")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "repair_revision_sha256": self.repair_revision_sha256,
            "candidate_base_sha256": self.candidate_base_sha256,
            "stage1_profile": self.stage1_profile,
            "stage1_execution_sha256": self.stage1_execution_sha256,
            "routing_decision": self.routing_decision.to_dict(),
            "execution_route": self.execution_route.value,
            "stage2_backend_id": self.stage2_backend_id,
            "stage2_request": self.stage2_request.to_dict() if self.stage2_request is not None else None,
            "routing_adoption_eligible": self.routing_adoption_eligible,
            "comparison_only": self.comparison_only,
            "checkpoint_loading_permitted": self.checkpoint_loading_permitted,
            "production_approved": self.production_approved,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, value: object) -> "GuideLeadPipelinePlan":
        expected = {
            "schema_version", "plan_id", "repair_revision_sha256", "candidate_base_sha256",
            "stage1_profile", "stage1_execution_sha256", "routing_decision", "execution_route",
            "stage2_backend_id", "stage2_request", "routing_adoption_eligible", "comparison_only",
            "checkpoint_loading_permitted", "production_approved",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "pipeline plan has unknown or missing fields")
        return cls(
            schema_version=value["schema_version"],
            plan_id=value["plan_id"],
            repair_revision_sha256=value["repair_revision_sha256"],
            candidate_base_sha256=value["candidate_base_sha256"],
            stage1_profile=value["stage1_profile"],
            stage1_execution_sha256=value["stage1_execution_sha256"],
            routing_decision=Stage2RoutingDecision.from_dict(value["routing_decision"]),
            execution_route=Stage2Route(value["execution_route"]),
            stage2_backend_id=value["stage2_backend_id"],
            stage2_request=(
                SeparationRequest.from_dict(value["stage2_request"])
                if value["stage2_request"] is not None
                else None
            ),
            routing_adoption_eligible=value["routing_adoption_eligible"],
            comparison_only=value["comparison_only"],
            checkpoint_loading_permitted=value["checkpoint_loading_permitted"],
            production_approved=value["production_approved"],
        )


class GuideLeadPipelinePlanner:
    def __init__(self, registry: SeparationBackendRegistry) -> None:
        self.registry = registry

    def plan(
        self,
        *,
        plan_id: str,
        repair_revision_sha256: str,
        candidate_base_sha256: str,
        stage1_profile: str,
        stage1_execution_sha256: str,
        routing_decision: Stage2RoutingDecision,
        execution_route: Stage2Route | None = None,
        stage2_backend_id: str | None = None,
        stage2_request: SeparationRequest | None = None,
    ) -> GuideLeadPipelinePlan:
        if execution_route is None:
            if routing_decision.comparison_only_routes:
                raise GenerationFailure(
                    FailureCode.INVALID_REQUEST,
                    "comparison routing requires one explicit route per job",
                )
            execution_route = routing_decision.production_route
        plan = GuideLeadPipelinePlan(
            schema_version="vocal-repairer.guide-lead-pipeline-plan/1.0",
            plan_id=plan_id,
            repair_revision_sha256=repair_revision_sha256,
            candidate_base_sha256=candidate_base_sha256,
            stage1_profile=stage1_profile,
            stage1_execution_sha256=stage1_execution_sha256,
            routing_decision=routing_decision,
            execution_route=execution_route,
            stage2_backend_id=stage2_backend_id,
            stage2_request=stage2_request,
            routing_adoption_eligible=(execution_route == routing_decision.production_route),
            comparison_only=(execution_route in routing_decision.comparison_only_routes),
        )
        if plan.stage2_backend_id is not None and plan.stage2_request is not None:
            backend = self.registry.resolve(plan.stage2_backend_id)
            backend.prepare(plan.stage2_request)
        return plan

    def preflight(
        self,
        plan: GuideLeadPipelinePlan,
        evidence: SeparationRuntimeEvidence | None,
    ) -> SeparationPreflightReport | None:
        if plan.execution_route == Stage2Route.BYPASS:
            if evidence is not None:
                raise GenerationFailure(FailureCode.INVALID_REQUEST, "bypass must not probe Stage 2 runtime")
            return None
        if evidence is None or plan.stage2_backend_id is None or plan.stage2_request is None:
            raise GenerationFailure(FailureCode.RUNTIME_NOT_READY, "Stage 2 preflight evidence is missing")
        return self.registry.resolve(plan.stage2_backend_id).preflight(plan.stage2_request, evidence)
