"""Guide-driven local repair contracts with non-loading Phase 2-A boundaries."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "AdapterMappingContext": (".adapters", "AdapterMappingContext"),
    "GuideAudioBackendAdapter": (".adapters", "GuideAudioBackendAdapter"),
    "GuideBackendPlan": (".adapters", "GuideBackendPlan"),
    "GuideControlKind": (".adapters", "GuideControlKind"),
    "RvcV2F0GuideAdapter": (".adapters", "RvcV2F0GuideAdapter"),
    "SeedVcGuideAdapter": (".adapters", "SeedVcGuideAdapter"),
    "apply_delta_reinsertion": (".audio", "apply_delta_reinsertion"),
    "blend_envelope_weight": (".audio", "blend_envelope_weight"),
    "AUDIO_SEPARATOR_BASELINE_PACKAGE": (".backends", "AUDIO_SEPARATOR_BASELINE_PACKAGE"),
    "AUDIO_SEPARATOR_BASELINE_VERSION": (".backends", "AUDIO_SEPARATOR_BASELINE_VERSION"),
    "GuideLeadPipelinePlan": (".backends", "GuideLeadPipelinePlan"),
    "GuideLeadPipelinePlanner": (".backends", "GuideLeadPipelinePlanner"),
    "SeparationBackend": (".backends", "SeparationBackend"),
    "SeparationBackendRegistry": (".backends", "SeparationBackendRegistry"),
    "SeparationPreflightReport": (".backends", "SeparationPreflightReport"),
    "SeparationRuntimeEvidence": (".backends", "SeparationRuntimeEvidence"),
    "StrictLeadSeparationBackend": (".backends", "StrictLeadSeparationBackend"),
    "AudioArtifactReference": (".contracts", "AudioArtifactReference"),
    "AudioRole": (".contracts", "AudioRole"),
    "BackendCapabilities": (".contracts", "BackendCapabilities"),
    "CapabilitySupport": (".contracts", "CapabilitySupport"),
    "ChecksumBinding": (".contracts", "ChecksumBinding"),
    "ControlArtifactReference": (".contracts", "ControlArtifactReference"),
    "ControlDataFormat": (".contracts", "ControlDataFormat"),
    "ControlInterpolation": (".contracts", "ControlInterpolation"),
    "ControlRole": (".contracts", "ControlRole"),
    "GuideAudioRepairRequest": (".contracts", "GuideAudioRepairRequest"),
    "LeadExecutionStatus": (".contracts", "LeadExecutionStatus"),
    "LeadExtractionExecutionManifest": (".contracts", "LeadExtractionExecutionManifest"),
    "LeadFailureCode": (".contracts", "LeadFailureCode"),
    "OutputDurationBehavior": (".contracts", "OutputDurationBehavior"),
    "RVC_V2_F0_CAPABILITIES": (".contracts", "RVC_V2_F0_CAPABILITIES"),
    "SEED_VC_CHALLENGER_CAPABILITIES": (".contracts", "SEED_VC_CHALLENGER_CAPABILITIES"),
    "SeparationExecutionMode": (".contracts", "SeparationExecutionMode"),
    "SeparationOutputFormat": (".contracts", "SeparationOutputFormat"),
    "SeparationOutputReference": (".contracts", "SeparationOutputReference"),
    "SeparationOutputRole": (".contracts", "SeparationOutputRole"),
    "SeparationRequest": (".contracts", "SeparationRequest"),
    "SeparationResult": (".contracts", "SeparationResult"),
    "SeparationTask": (".contracts", "SeparationTask"),
    "SingerModelReference": (".contracts", "SingerModelReference"),
    "Stage2Route": (".contracts", "Stage2Route"),
    "Stage2RoutingDecision": (".contracts", "Stage2RoutingDecision"),
    "Stage2RoutingMode": (".contracts", "Stage2RoutingMode"),
    "Stage2RoutingPolicy": (".contracts", "Stage2RoutingPolicy"),
    "decide_stage2_routing": (".contracts", "decide_stage2_routing"),
    "DeltaBaseAudioRole": (".reinsertion", "DeltaBaseAudioRole"),
    "DeltaApplicationBinding": (".reinsertion", "DeltaApplicationBinding"),
    "DeltaApplicationMode": (".reinsertion", "DeltaApplicationMode"),
    "DeltaApplicationPlan": (".reinsertion", "DeltaApplicationPlan"),
    "DeltaReinsertionManifest": (".reinsertion", "DeltaReinsertionManifest"),
    "VerifiedDeltaReinsertion": (".reinsertion", "VerifiedDeltaReinsertion"),
    "render_verified_delta_reinsertion": (".reinsertion", "render_verified_delta_reinsertion"),
    "plan_delta_applications": (".reinsertion", "plan_delta_applications"),
    "ControlArtifactEnvelope": (".artifacts", "ControlArtifactEnvelope"),
    "AudioRouteMatrix": (".artifacts", "AudioRouteMatrix"),
    "ExtractionRuntimeIdentity": (".artifacts", "ExtractionRuntimeIdentity"),
    "GuideArtifactOrigin": (".artifacts", "GuideArtifactOrigin"),
    "GuideArtifactRecord": (".artifacts", "GuideArtifactRecord"),
    "GuideArtifactSink": (".artifacts", "GuideArtifactSink"),
    "GuideContentRole": (".artifacts", "GuideContentRole"),
    "MissingFramePolicy": (".artifacts", "MissingFramePolicy"),
    "OriginalControlArtifactSet": (".artifacts", "OriginalControlArtifactSet"),
    "ControlArtifactCodec": (".control_runtime", "ControlArtifactCodec"),
    "ControlArtifactPayloadSet": (".control_runtime", "ControlArtifactPayloadSet"),
    "ControlFrameSeries": (".control_runtime", "ControlFrameSeries"),
    "DeterministicPcmControlExtractor": (".control_runtime", "DeterministicPcmControlExtractor"),
    "VerifiedGuideArtifact": (".artifacts", "VerifiedGuideArtifact"),
    "StereoDeltaPolicy": (".artifacts", "StereoDeltaPolicy"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute_name = target
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
