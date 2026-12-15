from __future__ import annotations

from dataclasses import replace
import unittest

from vocal_repairer.errors import ValidationError
from vocal_repairer.generation import BundleApprovalScope, FailureCode, GenerationFailure
from vocal_repairer.guide_pipeline.backends import (
    AUDIO_SEPARATOR_BASELINE_VERSION,
    GuideLeadPipelinePlanner,
    SeparationBackend,
    SeparationBackendRegistry,
    StrictLeadSeparationBackend,
)
from vocal_repairer.guide_pipeline.contracts import (
    AudioRole,
    BackendCapabilities,
    CapabilitySupport,
    ControlDataFormat,
    GuideAudioRepairRequest,
    LeadExecutionStatus,
    LeadExtractionExecutionManifest,
    LeadFailureCode,
    RVC_V2_F0_CAPABILITIES,
    SEED_VC_CHALLENGER_CAPABILITIES,
    SeparationRequest,
    SeparationExecutionMode,
    SeparationOutputReference,
    SeparationOutputRole,
    SeparationResult,
    Stage2Route,
    Stage2RoutingMode,
    Stage2RoutingPolicy,
    decide_stage2_routing,
)

from tests.guide_pipeline_test_support import (
    SPANS,
    STAGE1_EXECUTION_HASH,
    audio_reference,
    make_guide_request,
    make_separation_evidence,
    make_separation_request,
)


class GuidePipelineContractTests(unittest.TestCase):
    def test_guide_request_round_trip_closes_roles_spans_and_checksums(self) -> None:
        request = make_guide_request()
        restored = GuideAudioRepairRequest.from_dict(request.to_dict())
        self.assertEqual(restored, request)
        self.assertEqual(restored.sha256(), request.sha256())
        self.assertEqual(restored.guide_audio.role, AudioRole.CORRECTED_GUIDE_CONTENT)
        self.assertEqual(restored.guide_audio_span.length, restored.spans.render_span.length)
        self.assertIn("candidate_base_audio", restored.expected_checksums())
        self.assertEqual(restored.generation_config["target_text"], "いーいー")
        self.assertEqual(
            restored.original_f0.data_format,
            ControlDataFormat.F32_LE_HZ_ZERO_UNVOICED,
        )
        with self.assertRaises(ValidationError):
            replace(
                restored,
                original_f0=replace(
                    restored.original_f0,
                    source_audio_sha256="0" * 64,
                ),
            )

    def test_negative_and_positive_controls_are_closed_by_one_request(self) -> None:
        request = make_guide_request()
        self.assertNotEqual(
            request.guide_audio.sha256_digest,
            request.corrupted_source_audio.sha256_digest,
        )
        self.assertEqual(request.guide_audio.role, AudioRole.CORRECTED_GUIDE_CONTENT)
        self.assertEqual(request.corrupted_source_audio.role, AudioRole.CORRUPTED_SOURCE_CONTENT)
        self.assertIn("corrupted_source_audio", request.expected_checksums())
        with self.assertRaises(ValidationError):
            replace(request, corrupted_source_audio=request.guide_audio)

    def test_missing_or_incorrect_duration_guide_is_rejected(self) -> None:
        request = make_guide_request()
        with self.assertRaises(ValidationError):
            replace(request, guide_audio=None)
        short_guide = audio_reference(
            artifact_id="artifact_short_guide",
            digest="8" * 64,
            role=AudioRole.CORRECTED_GUIDE_CONTENT,
            sample_count=1_000,
        )
        with self.assertRaises(ValidationError):
            make_guide_request(guide=short_guide)
        with self.assertRaises(ValidationError):
            replace(request, guide_audio_span=SPANS.semantic_span)

    def test_backend_capability_profiles_keep_unknowns_and_rvc_is_not_a_phoneme_editor(self) -> None:
        restored = BackendCapabilities.from_dict(RVC_V2_F0_CAPABILITIES.to_dict())
        self.assertEqual(restored, RVC_V2_F0_CAPABILITIES)
        self.assertEqual(restored.supports_guide_audio, CapabilitySupport.SUPPORTED)
        self.assertEqual(restored.supports_target_text, CapabilitySupport.UNSUPPORTED)
        self.assertEqual(restored.supports_target_phonemes, CapabilitySupport.UNSUPPORTED)
        self.assertEqual(restored.supports_external_f0, CapabilitySupport.UNKNOWN)
        self.assertEqual(restored.supports_source_f0_extraction, CapabilitySupport.CONDITIONAL)
        self.assertIsNone(restored.supported_languages)
        self.assertEqual(SEED_VC_CHALLENGER_CAPABILITIES.supports_external_f0, CapabilitySupport.UNKNOWN)
        with self.assertRaises(ValidationError):
            replace(restored, supports_source_f0_extraction="supported")

    def test_conditional_routing_bypasses_clean_and_supports_forced_comparison(self) -> None:
        clean = decide_stage2_routing(Stage2RoutingPolicy(False))
        heavy = decide_stage2_routing(Stage2RoutingPolicy(True))
        compare = decide_stage2_routing(
            Stage2RoutingPolicy(False, mode=Stage2RoutingMode.FORCE_COMPARISON)
        )
        self.assertEqual(clean.selected_routes, (Stage2Route.BYPASS,))
        self.assertEqual(heavy.selected_routes, (Stage2Route.LEAD_EXTRACTION,))
        self.assertEqual(compare.selected_routes, (Stage2Route.BYPASS, Stage2Route.LEAD_EXTRACTION))
        self.assertEqual(compare.production_route, Stage2Route.BYPASS)
        self.assertEqual(compare.comparison_only_routes, (Stage2Route.LEAD_EXTRACTION,))
        heavy_compare = decide_stage2_routing(
            Stage2RoutingPolicy(True, mode=Stage2RoutingMode.FORCE_COMPARISON)
        )
        self.assertEqual(heavy_compare.production_route, Stage2Route.LEAD_EXTRACTION)
        self.assertEqual(heavy_compare.comparison_only_routes, (Stage2Route.BYPASS,))
        with self.assertRaises(ValidationError):
            Stage2RoutingPolicy(True, mode=Stage2RoutingMode.FORCE_BYPASS)

    def test_separation_contract_and_static_preflight_are_hash_bound_and_non_loading(self) -> None:
        evidence = make_separation_evidence()
        request = make_separation_request(evidence)
        self.assertEqual(SeparationRequest.from_dict(request.to_dict()), request)
        registry = SeparationBackendRegistry()
        backend = StrictLeadSeparationBackend()
        registry.register(backend)
        planner = GuideLeadPipelinePlanner(registry)
        plan = planner.plan(
            **pipeline_plan_identity(),
            stage1_profile="vocal_clean",
            stage1_execution_sha256=STAGE1_EXECUTION_HASH,
            routing_decision=request.routing_decision,
            stage2_backend_id=backend.backend_id,
            stage2_request=request,
        )
        report = planner.preflight(plan, evidence)
        self.assertEqual(report.package_version, AUDIO_SEPARATOR_BASELINE_VERSION)
        self.assertFalse(report.checkpoint_loading_permitted)
        self.assertFalse(report.production_approved)
        with self.assertRaises(GenerationFailure) as blocked:
            backend.execute(request)
        self.assertEqual(blocked.exception.code, FailureCode.MODEL_LOADING_BLOCKED)

    def test_lead_manifest_round_trip_binds_static_and_fake_fixture_evidence(self) -> None:
        request = make_separation_request()
        static = lead_manifest(request, status=LeadExecutionStatus.PREFLIGHT_PASSED)
        static.validate_request_binding(request)
        self.assertEqual(LeadExtractionExecutionManifest.from_dict(static.to_dict()), static)
        self.assertFalse(static.checkpoint_loaded)
        blocked = replace(
            static,
            status=LeadExecutionStatus.BLOCKED,
            failure_code=LeadFailureCode.MODEL_LOADING_BLOCKED,
        )
        self.assertEqual(
            LeadExtractionExecutionManifest.from_dict(blocked.to_dict()),
            blocked,
        )

        succeeded = lead_manifest(request, status=LeadExecutionStatus.SUCCEEDED)
        succeeded.validate_request_binding(request)
        result = SeparationResult(
            request_id=request.request_id,
            job_id=request.job_id,
            project_id=request.project_id,
            request_sha256=request.sha256(),
            lead_path="verified/lead.wav",
            residual_path="verified/residual.wav",
            manifest=succeeded,
            execution_mode=SeparationExecutionMode.FAKE_FIXTURE,
            model_sha256=request.model_asset_sha256,
            runtime_version="fake-fixture/1.0",
            sample_rate=48_000,
            channels=1,
            latency_samples=0,
            gain_applied_db=0.0,
            provenance_json='{"fixture":"contract_only"}',
        )
        self.assertEqual(SeparationResult.from_dict(result.to_dict()), result)
        with self.assertRaises(ValidationError):
            replace(succeeded, checkpoint_loaded=True)
        with self.assertRaises(ValidationError):
            replace(
                succeeded,
                outputs=(
                    replace(succeeded.outputs[0], relative_path="verified/nested/lead.wav"),
                    succeeded.outputs[1],
                ),
            )
        with self.assertRaises(ValidationError):
            replace(
                succeeded,
                outputs=(
                    replace(succeeded.outputs[0], relative_path="verified/lead.WAV"),
                    succeeded.outputs[1],
                ),
            )
        with self.assertRaises(ValidationError):
            replace(
                succeeded,
                outputs=(
                    replace(succeeded.outputs[0], relative_path="quarantine/lead.wav"),
                    succeeded.outputs[1],
                ),
            )

    def test_clean_bypass_never_resolves_or_probes_stage2(self) -> None:
        registry = SeparationBackendRegistry()
        planner = GuideLeadPipelinePlanner(registry)
        decision = decide_stage2_routing(Stage2RoutingPolicy(False))
        plan = planner.plan(
            **pipeline_plan_identity(),
            stage1_profile="vocal_balanced",
            stage1_execution_sha256=STAGE1_EXECUTION_HASH,
            routing_decision=decision,
        )
        self.assertIsNone(planner.preflight(plan, None))
        with self.assertRaises(GenerationFailure):
            planner.preflight(plan, make_separation_evidence())
        with self.assertRaises(GenerationFailure):
            planner.plan(
                **pipeline_plan_identity(),
                stage1_profile="vocal_full",
                stage1_execution_sha256=STAGE1_EXECUTION_HASH,
                routing_decision=decision,
            )

    def test_comparison_expands_to_one_route_per_plan_and_forced_route_is_not_adoptable(self) -> None:
        registry = SeparationBackendRegistry()
        backend = StrictLeadSeparationBackend()
        registry.register(backend)
        planner = GuideLeadPipelinePlanner(registry)
        decision = decide_stage2_routing(
            Stage2RoutingPolicy(False, mode=Stage2RoutingMode.FORCE_COMPARISON)
        )
        request = replace(make_separation_request(), routing_decision=decision)
        with self.assertRaises(GenerationFailure):
            planner.plan(
                **pipeline_plan_identity(),
                stage1_profile="vocal_clean",
                stage1_execution_sha256=STAGE1_EXECUTION_HASH,
                routing_decision=decision,
                stage2_backend_id=backend.backend_id,
                stage2_request=request,
            )
        bypass = planner.plan(
            **pipeline_plan_identity(),
            stage1_profile="vocal_clean",
            stage1_execution_sha256=STAGE1_EXECUTION_HASH,
            routing_decision=decision,
            execution_route=Stage2Route.BYPASS,
        )
        stage2 = planner.plan(
            **{**pipeline_plan_identity(), "plan_id": "plan_00000000000000000000000000000002"},
            stage1_profile="vocal_clean",
            stage1_execution_sha256=STAGE1_EXECUTION_HASH,
            routing_decision=decision,
            execution_route=Stage2Route.LEAD_EXTRACTION,
            stage2_backend_id=backend.backend_id,
            stage2_request=request,
        )
        self.assertTrue(bypass.routing_adoption_eligible)
        self.assertFalse(bypass.comparison_only)
        self.assertFalse(stage2.routing_adoption_eligible)
        self.assertTrue(stage2.comparison_only)
        self.assertNotEqual(bypass.sha256(), stage2.sha256())
        self.assertEqual(type(stage2).from_dict(stage2.to_dict()), stage2)

    def test_separation_registry_rejects_unreviewed_in_process_backend(self) -> None:
        with self.assertRaises(GenerationFailure) as rejected:
            SeparationBackendRegistry().register(UnreviewedSeparationBackend())
        self.assertEqual(rejected.exception.code, FailureCode.INVALID_REQUEST)

    def test_denied_missing_unavailable_and_short_stage2_fail_closed(self) -> None:
        registry = SeparationBackendRegistry()
        planner = GuideLeadPipelinePlanner(registry)
        approved = make_separation_evidence()
        request = make_separation_request(approved)
        with self.assertRaises(GenerationFailure) as unavailable:
            planner.plan(
                **pipeline_plan_identity(),
                stage1_profile="vocal_rvc",
                stage1_execution_sha256=STAGE1_EXECUTION_HASH,
                routing_decision=request.routing_decision,
                stage2_backend_id="audio_separator.stage2.strict",
                stage2_request=request,
            )
        self.assertEqual(unavailable.exception.code, FailureCode.SEPARATION_BACKEND_UNAVAILABLE)

        with self.assertRaises(GenerationFailure) as unapproved_backend:
            GuideLeadPipelinePlanner(SeparationBackendRegistry()).plan(
                **pipeline_plan_identity(),
                stage1_profile="vocal_rvc",
                stage1_execution_sha256=STAGE1_EXECUTION_HASH,
                routing_decision=request.routing_decision,
                stage2_backend_id="other.reviewed_backend",
                stage2_request=request,
            )
        self.assertEqual(unapproved_backend.exception.code, FailureCode.INVALID_REQUEST)

        backend = StrictLeadSeparationBackend()
        registry.register(backend)
        plan = planner.plan(
            **pipeline_plan_identity(),
            stage1_profile="vocal_rvc",
            stage1_execution_sha256=STAGE1_EXECUTION_HASH,
            routing_decision=request.routing_decision,
            stage2_backend_id=backend.backend_id,
            stage2_request=request,
        )
        denied = make_separation_evidence(
            approval_scope=BundleApprovalScope.DENIED,
            approved_by=None,
        )
        with self.assertRaises(GenerationFailure) as denied_error:
            planner.preflight(plan, denied)
        self.assertEqual(denied_error.exception.code, FailureCode.BUNDLE_NOT_APPROVED)
        missing = make_separation_evidence(model_asset_declared=False)
        with self.assertRaises(GenerationFailure) as missing_error:
            planner.preflight(plan, missing)
        self.assertEqual(missing_error.exception.code, FailureCode.ASSET_MISSING)

        unavailable_device = make_separation_evidence(available_devices=())
        with self.assertRaises(GenerationFailure) as device_error:
            planner.preflight(plan, unavailable_device)
        self.assertEqual(device_error.exception.code, FailureCode.DEVICE_UNAVAILABLE)

        unavailable_runtime = make_separation_evidence(runtime_available=False)
        with self.assertRaises(GenerationFailure) as runtime_error:
            planner.preflight(plan, unavailable_runtime)
        self.assertEqual(runtime_error.exception.code, FailureCode.RUNTIME_NOT_READY)

        unpinned_runtime = replace(make_separation_evidence(), package_version="0.44.5")
        with self.assertRaises(GenerationFailure) as version_error:
            planner.preflight(plan, unpinned_runtime)
        self.assertEqual(version_error.exception.code, FailureCode.RUNTIME_NOT_READY)

        short_input = replace(request.input_audio, sample_count=1_000, byte_size=2_044)
        short = replace(request, input_audio=short_input, render_span=replace_span(0, 1_000))
        with self.assertRaises(GenerationFailure) as short_error:
            backend.prepare(short)
        self.assertEqual(short_error.exception.code, FailureCode.INVALID_SPAN)


def replace_span(start_sample: int, end_sample: int):
    from vocal_repairer.domain import SampleSpan

    return SampleSpan(start_sample, end_sample)


def pipeline_plan_identity() -> dict[str, str]:
    return {
        "plan_id": "plan_00000000000000000000000000000001",
        "repair_revision_sha256": "9" * 64,
        "candidate_base_sha256": "A" * 64,
    }


class UnreviewedSeparationBackend(SeparationBackend):
    backend_id = "unreviewed.backend"

    def prepare(self, request):
        return None

    def preflight(self, request, evidence):
        return None

    def execute(self, request):
        return None

    def verify(self, request, result):
        return result

    def publish(self, request, manifest):
        return None


def lead_manifest(
    request: SeparationRequest,
    *,
    status: LeadExecutionStatus,
) -> LeadExtractionExecutionManifest:
    succeeded = status == LeadExecutionStatus.SUCCEEDED
    outputs = (
        (
            SeparationOutputReference(
                role=SeparationOutputRole.LEAD,
                relative_path="verified/lead.wav",
                sha256_digest="C" * 64,
                byte_size=44 + request.render_span.length * 2,
                sample_rate=48_000,
                channels=1,
                sample_count=request.render_span.length,
            ),
            SeparationOutputReference(
                role=SeparationOutputRole.RESIDUAL,
                relative_path="verified/residual.wav",
                sha256_digest="D" * 64,
                byte_size=44 + request.render_span.length * 2,
                sample_rate=48_000,
                channels=1,
                sample_count=request.render_span.length,
            ),
        )
        if succeeded
        else ()
    )
    return LeadExtractionExecutionManifest(
        schema_version="vocal-repairer.lead-extraction-execution/1.0",
        execution_id="execution_contract_fixture",
        request_id=request.request_id,
        job_id=request.job_id,
        project_id=request.project_id,
        request_sha256=request.sha256(),
        task=request.task,
        routing_decision_sha256=request.routing_decision.sha256(),
        model_id=request.model_id,
        model_sha256=request.model_asset_sha256,
        runtime_profile_id=request.runtime_profile_id,
        runtime_profile_sha256=request.runtime_profile_sha256,
        runtime_version="fake-fixture/1.0" if succeeded else "static-preflight/1.0",
        render_span=request.render_span,
        input_sha256=request.input_audio.sha256_digest,
        input_parent_execution_sha256=request.input_parent_execution_sha256,
        outputs=outputs,
        sample_rate=request.input_audio.sample_rate,
        channels=1,
        latency_samples=0,
        gain_applied_db=0.0,
        provenance_json='{"fixture":"contract_only"}',
        execution_mode=(
            SeparationExecutionMode.FAKE_FIXTURE
            if succeeded
            else SeparationExecutionMode.STATIC_PREFLIGHT
        ),
        status=status,
        production_eligible=False,
        failure_code=None,
        started_at="2026-08-24T00:00:00Z",
        finished_at="2026-08-24T00:00:01Z",
    )


if __name__ == "__main__":
    unittest.main()
