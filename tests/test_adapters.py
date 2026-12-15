from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import unittest

from vocal_repairer.adapters import (
    AdapterDescriptor,
    AdapterOutputPurpose,
    AdapterProbe,
    AdapterRegistry,
    AdapterResult,
    CandidateRoute,
    GuideSourceKind,
    GuideSourceRequest,
    GuideSourceResult,
    RuntimeApprovalRecord,
    SingingSynthesisRequest,
    SingingSynthesisAdapter,
    TimeMap,
    TimeMapKnot,
    VoiceConversionRequest,
    VoiceConversionAdapter,
    VerifiedCandidateOutput,
    VerifiedGuideOutput,
    GuideSourceProvider,
    adapter_descriptor_sha256,
    adapter_request_manifest_sha256,
    validate_candidate_handoff,
    validate_guide_handoff,
    validate_synthesis_guide_handoff,
)
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import AdapterUnavailableError, ValidationError
from vocal_repairer.audio import encode_pcm16_wav
from tests.helpers import constant_audio


HASH_A = "A" * 64
HASH_B = "B" * 64
HASH_C = "C" * 64


class _ContractOnlyAdapter(VoiceConversionAdapter):
    def describe(self) -> AdapterDescriptor:
        return AdapterDescriptor(
            adapter_id="contract-only",
            contract_version="1.0",
            engine_name="No engine",
            request_family="voice_conversion",
            runtime_manifest_sha256=HASH_A,
            capabilities=(),
        )

    def probe(self) -> AdapterProbe:
        return AdapterProbe(True, None, None, HASH_A, ("cpu",))

    def validate(self, request: VoiceConversionRequest) -> tuple[str, ...]:
        return ()

    def execute(self, request: VoiceConversionRequest) -> AdapterResult:
        raise AssertionError("Phase 1 must not execute an adapter")

    def cancel(self, request_id: str) -> None:
        return None

    def cleanup(self, request_id: str) -> None:
        return None


class _DescribeOnly:
    def describe(self) -> AdapterDescriptor:
        return _ContractOnlyAdapter().describe()


class _GuideProvider(GuideSourceProvider):
    def describe(self) -> AdapterDescriptor:
        return AdapterDescriptor(
            adapter_id="guide-provider",
            contract_version="1.0",
            engine_name="No guide engine",
            request_family="guide_source",
            runtime_manifest_sha256=HASH_B,
            capabilities=(),
        )

    def probe(self) -> AdapterProbe:
        return AdapterProbe(True, None, None, HASH_B, ("cpu",))

    def validate(self, request: GuideSourceRequest) -> tuple[str, ...]:
        return ()

    def resolve(self, request: GuideSourceRequest) -> GuideSourceResult:
        raise AssertionError("Phase 1 must not resolve a Guide Source")

    def cancel(self, request_id: str) -> None:
        return None

    def cleanup(self, request_id: str) -> None:
        return None


class _WrongFamilyAdapter(_ContractOnlyAdapter):
    def describe(self) -> AdapterDescriptor:
        return AdapterDescriptor(
            adapter_id="wrong-family",
            contract_version="1.0",
            engine_name="Wrong family declaration",
            request_family="singing_synthesis",
            runtime_manifest_sha256=HASH_A,
            capabilities=(),
        )


class _ProbeMismatchAdapter(_ContractOnlyAdapter):
    def probe(self) -> AdapterProbe:
        return AdapterProbe(True, None, None, HASH_B, ("cpu",))


class _AmbiguousFamilyAdapter(_ContractOnlyAdapter, SingingSynthesisAdapter):
    pass


class AdapterContractTests(unittest.TestCase):
    def _spans(self) -> RepairSpans:
        return RepairSpans(
            semantic_span=SampleSpan(20, 30),
            render_span=SampleSpan(10, 40),
            blend_span=SampleSpan(15, 35),
        )

    def _output_wav(self, frames: int = 30) -> bytes:
        return encode_pcm16_wav(constant_audio(48_000, frames, 100))

    def test_duplicate_registration_never_probes_second_runtime(self) -> None:
        class Duplicate(_ContractOnlyAdapter):
            def probe(self):
                raise AssertionError("duplicate runtime was contacted")

        registry = AdapterRegistry()
        approval = RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z")
        original = _ContractOnlyAdapter()
        registry.register(original, approval=approval)
        with self.assertRaisesRegex(ValidationError, "already registered"):
            registry.register(Duplicate(), approval=approval)
        self.assertIs(registry.require("contract-only"), original)

    def test_phase_one_registry_is_empty_and_requires_user_runtime_approval(self) -> None:
        registry = AdapterRegistry()
        self.assertEqual(registry.list_descriptors(), ())
        with self.assertRaises(AdapterUnavailableError):
            registry.require("rvc")
        with self.assertRaises(ValidationError):
            registry.register(
                _DescribeOnly(),
                approval=RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z"),
            )
        with self.assertRaises(ValidationError):
            registry.register(
                _ContractOnlyAdapter(),
                approval=RuntimeApprovalRecord(HASH_A, "codex", "2026-08-22T00:00:00Z"),
            )
        registry.register(
            _ContractOnlyAdapter(),
            approval=RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z"),
        )
        self.assertEqual(registry.list_descriptors()[0].adapter_id, "contract-only")
        guide_registry = AdapterRegistry()
        guide_registry.register(
            _GuideProvider(),
            approval=RuntimeApprovalRecord(HASH_B, "user", "2026-08-22T00:00:00Z"),
        )
        self.assertEqual(guide_registry.list_descriptors()[0].request_family, "guide_source")
        with self.assertRaises(ValidationError):
            AdapterRegistry().register(
                _WrongFamilyAdapter(),
                approval=RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z"),
            )
        with self.assertRaises(ValidationError):
            AdapterRegistry().register(
                _ProbeMismatchAdapter(),
                approval=RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z"),
            )
        with self.assertRaises(ValidationError):
            AdapterRegistry().register(
                _AmbiguousFamilyAdapter(),
                approval=RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z"),
            )

    def test_synthesis_contract_supports_both_future_candidate_routes(self) -> None:
        common = dict(
            request_id="request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("guide", HASH_A),),
            input_artifact_sample_counts=(("guide", 30),),
            model_bundle_hashes=(("model", HASH_B),),
            runtime_manifest_sha256=HASH_A,
            adapter_id="synthesis-contract",
            adapter_descriptor_sha256=HASH_C,
        )
        direct = SingingSynthesisRequest(**common)
        chained = SingingSynthesisRequest(
            **common,
            route=CandidateRoute.SYNTHESIS_THEN_VOICE_CONVERSION,
            output_purpose=AdapterOutputPurpose.GUIDE_FOR_VOICE_CONVERSION,
        )
        self.assertEqual(direct.output_purpose, AdapterOutputPurpose.DIRECT_CANDIDATE)
        self.assertEqual(chained.output_purpose, AdapterOutputPurpose.GUIDE_FOR_VOICE_CONVERSION)
        with self.assertRaises(FrozenInstanceError):
            direct.seed = 7
        output_wav = self._output_wav()
        chained_result = AdapterResult(
            request_id=chained.request_id,
            project_id=chained.project_id,
            repair_revision_id=chained.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(chained),
            adapter_id=chained.adapter_id,
            adapter_descriptor_sha256=chained.adapter_descriptor_sha256,
            runtime_manifest_sha256=chained.runtime_manifest_sha256,
            output_artifact_hash=sha256(output_wav).hexdigest().upper(),
            output_purpose=AdapterOutputPurpose.GUIDE_FOR_VOICE_CONVERSION,
            route=CandidateRoute.SYNTHESIS_THEN_VOICE_CONVERSION,
            time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
            provenance_json="{}",
            effective_parameters_json="{}",
            effective_seed=None,
            effective_content_json='{"lyrics":"いーいー"}',
        )
        with self.assertRaises(ValidationError):
            validate_candidate_handoff(chained, chained_result, output_wav)
        verified = validate_synthesis_guide_handoff(chained, chained_result, output_wav)
        self.assertEqual(verified.audio.sample_count, 30)

    def test_probe_cannot_claim_a_loaded_checkpoint_by_default(self) -> None:
        probe = AdapterProbe(True, None, None, HASH_A, ("cpu",))
        self.assertFalse(probe.checkpoint_loaded)
        with self.assertRaises(ValidationError):
            AdapterProbe(True, None, None, HASH_A, ("cpu",), checkpoint_loaded=True)

    def test_voice_conversion_and_result_require_hashes_routes_and_time_maps(self) -> None:
        time_map = TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30)))
        common = dict(
            request_id="request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("guide", HASH_A),),
            input_artifact_sample_counts=(("guide", 30),),
            model_bundle_hashes=(("model", HASH_B),),
            runtime_manifest_sha256=HASH_A,
            adapter_id="contract-only",
            adapter_descriptor_sha256=HASH_C,
        )
        request = VoiceConversionRequest(
            **common,
            content_source_artifact_hash=HASH_A,
            target_model_hash=HASH_B,
            content_time_map=time_map,
        )
        self.assertEqual(request.route, CandidateRoute.GUIDE_TO_VOICE_CONVERSION)
        with self.assertRaises(ValidationError):
            VoiceConversionRequest(**common)
        with self.assertRaises(ValidationError):
            VoiceConversionRequest(
                **common,
                content_source_artifact_hash="bad",
                target_model_hash=HASH_B,
                content_time_map=time_map,
            )
        with self.assertRaises(ValidationError):
            VoiceConversionRequest(
                **common,
                content_source_artifact_hash=HASH_A,
                target_model_hash=HASH_B,
                content_time_map=TimeMap((TimeMapKnot(0, 0), TimeMapKnot(5, 5))),
            )
        with self.assertRaises(ValidationError):
            VoiceConversionRequest(
                **common,
                content_source_artifact_hash=HASH_A,
                target_model_hash=HASH_B,
                content_time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 31))),
            )
        with self.assertRaises(ValidationError):
            VoiceConversionRequest(
                **common,
                content_source_artifact_hash=HASH_A,
                target_model_hash=HASH_B,
                content_time_map=TimeMap(
                    (TimeMapKnot(10, 0), TimeMapKnot(40, 20), TimeMapKnot(101, 30))
                ),
            )
        output_wav = self._output_wav()
        result = AdapterResult(
            request_id=request.request_id,
            project_id=request.project_id,
            repair_revision_id=request.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(request),
            adapter_id=request.adapter_id,
            adapter_descriptor_sha256=request.adapter_descriptor_sha256,
            runtime_manifest_sha256=request.runtime_manifest_sha256,
            output_artifact_hash=sha256(output_wav).hexdigest().upper(),
            output_purpose=AdapterOutputPurpose.DIRECT_CANDIDATE,
            route=CandidateRoute.GUIDE_TO_VOICE_CONVERSION,
            time_map=time_map,
            provenance_json='{"runtime":"approved"}',
            effective_parameters_json="{}",
            effective_seed=7,
        )
        self.assertEqual(result.effective_seed, 7)
        with self.assertRaises(ValidationError):
            TimeMap((TimeMapKnot(10, 0), TimeMapKnot(9, 30)))

    def test_adapter_values_are_deeply_immutable_and_handoffs_are_cross_checked(self) -> None:
        with self.assertRaises(ValidationError):
            TimeMap([TimeMapKnot(10, 0), TimeMapKnot(40, 30)])
        time_map = TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30)))
        common = dict(
            request_id="request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("guide", HASH_A),),
            input_artifact_sample_counts=(("guide", 30),),
            model_bundle_hashes=(("model", HASH_B),),
            runtime_manifest_sha256=HASH_A,
            adapter_id="contract-only",
            adapter_descriptor_sha256=HASH_C,
        )
        with self.assertRaises(ValidationError):
            VoiceConversionRequest(
                **{**common, "input_artifact_hashes": [["guide", HASH_A]]},
                content_source_artifact_hash=HASH_A,
                target_model_hash=HASH_B,
                content_time_map=time_map,
            )
        request = VoiceConversionRequest(
            **common,
            content_source_artifact_hash=HASH_A,
            target_model_hash=HASH_B,
            content_time_map=time_map,
        )
        output_wav = self._output_wav()
        result = AdapterResult(
            request_id=request.request_id,
            project_id=request.project_id,
            repair_revision_id=request.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(request),
            adapter_id=request.adapter_id,
            adapter_descriptor_sha256=request.adapter_descriptor_sha256,
            runtime_manifest_sha256=request.runtime_manifest_sha256,
            output_artifact_hash=sha256(output_wav).hexdigest().upper(),
            output_purpose=AdapterOutputPurpose.DIRECT_CANDIDATE,
            route=CandidateRoute.GUIDE_TO_VOICE_CONVERSION,
            time_map=time_map,
            provenance_json="{}",
            effective_parameters_json="{}",
            effective_seed=None,
        )
        verified_candidate = validate_candidate_handoff(request, result, output_wav)
        self.assertIsInstance(verified_candidate, VerifiedCandidateOutput)
        with self.assertRaises(ValidationError):
            AdapterResult(
                request_id=request.request_id,
                project_id=request.project_id,
                repair_revision_id=request.repair_revision_id,
                request_manifest_sha256=adapter_request_manifest_sha256(request),
                adapter_id=request.adapter_id,
                adapter_descriptor_sha256=request.adapter_descriptor_sha256,
                runtime_manifest_sha256=request.runtime_manifest_sha256,
                output_artifact_hash=HASH_A,
                output_purpose="bogus_purpose",
                route="bogus_route",
                time_map=time_map,
                provenance_json="{}",
                effective_parameters_json="{}",
                effective_seed=None,
            )

        guide_request = GuideSourceRequest(
            request_id="guide_request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(),
            input_artifact_sample_counts=(),
            model_bundle_hashes=(),
            runtime_manifest_sha256=HASH_A,
            adapter_id="guide-provider",
            adapter_descriptor_sha256=HASH_C,
            source_kind=GuideSourceKind.SINGING_SYNTHESIS,
            source_artifact_hash=None,
            expected_content_json='{"lyrics":"いーいー"}',
        )
        guide_result = GuideSourceResult(
            request_id=guide_request.request_id,
            project_id=guide_request.project_id,
            repair_revision_id=guide_request.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(guide_request),
            adapter_id=guide_request.adapter_id,
            adapter_descriptor_sha256=guide_request.adapter_descriptor_sha256,
            runtime_manifest_sha256=guide_request.runtime_manifest_sha256,
            guide_artifact_hash=sha256(output_wav).hexdigest().upper(),
            source_kind=GuideSourceKind.SINGING_SYNTHESIS,
            time_map=time_map,
            effective_content_json='{"lyrics":"いーいー"}',
            provenance_json='{"provider":"future"}',
            rights_status="user_confirmed",
            user_confirmed=True,
        )
        verified_guide = validate_guide_handoff(guide_request, guide_result, output_wav)
        self.assertIsInstance(verified_guide, VerifiedGuideOutput)
        with self.assertRaises(ValidationError):
            GuideSourceRequest(
                request_id="missing_audio_guide",
                project_id="project_1",
                repair_revision_id=HASH_B,
                canonical_sample_rate=48_000,
                project_sample_count=100,
                spans=self._spans(),
                input_artifact_hashes=(),
                input_artifact_sample_counts=(),
                model_bundle_hashes=(),
                runtime_manifest_sha256=HASH_A,
                adapter_id="guide-provider",
                adapter_descriptor_sha256=HASH_C,
                source_kind=GuideSourceKind.ORIGINAL_VOCAL,
            )

    def test_result_cannot_be_swapped_between_two_same_span_jobs(self) -> None:
        common = dict(
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("guide", HASH_A),),
            input_artifact_sample_counts=(("guide", 30),),
            runtime_manifest_sha256=HASH_A,
            adapter_id="contract-only",
            adapter_descriptor_sha256=HASH_C,
            content_source_artifact_hash=HASH_A,
            content_time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
        )
        request_a = VoiceConversionRequest(
            **common,
            request_id="request_a",
            model_bundle_hashes=(("model", HASH_B),),
            target_model_hash=HASH_B,
        )
        request_b = VoiceConversionRequest(
            **common,
            request_id="request_b",
            model_bundle_hashes=(("model", HASH_C),),
            target_model_hash=HASH_C,
        )
        output_wav = self._output_wav()
        result_b = AdapterResult(
            request_id=request_b.request_id,
            project_id=request_b.project_id,
            repair_revision_id=request_b.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(request_b),
            adapter_id=request_b.adapter_id,
            adapter_descriptor_sha256=request_b.adapter_descriptor_sha256,
            runtime_manifest_sha256=request_b.runtime_manifest_sha256,
            output_artifact_hash=sha256(output_wav).hexdigest().upper(),
            output_purpose=AdapterOutputPurpose.DIRECT_CANDIDATE,
            route=CandidateRoute.GUIDE_TO_VOICE_CONVERSION,
            time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
            provenance_json="{}",
            effective_parameters_json="{}",
            effective_seed=None,
        )
        with self.assertRaises(ValidationError):
            validate_candidate_handoff(request_a, result_b, output_wav)
        validate_candidate_handoff(request_b, result_b, output_wav)

    def test_handoff_rejects_output_bytes_or_time_map_that_do_not_match(self) -> None:
        request = VoiceConversionRequest(
            request_id="request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("guide", HASH_A),),
            input_artifact_sample_counts=(("guide", 30),),
            model_bundle_hashes=(("model", HASH_B),),
            runtime_manifest_sha256=HASH_A,
            adapter_id="contract-only",
            adapter_descriptor_sha256=HASH_C,
            content_source_artifact_hash=HASH_A,
            target_model_hash=HASH_B,
            content_time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
        )
        output_wav = self._output_wav()
        result = AdapterResult(
            request_id=request.request_id,
            project_id=request.project_id,
            repair_revision_id=request.repair_revision_id,
            request_manifest_sha256=adapter_request_manifest_sha256(request),
            adapter_id=request.adapter_id,
            adapter_descriptor_sha256=request.adapter_descriptor_sha256,
            runtime_manifest_sha256=request.runtime_manifest_sha256,
            output_artifact_hash=sha256(output_wav).hexdigest().upper(),
            output_purpose=AdapterOutputPurpose.DIRECT_CANDIDATE,
            route=request.route,
            time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
            provenance_json="{}",
            effective_parameters_json="{}",
            effective_seed=None,
        )
        with self.assertRaises(ValidationError):
            validate_candidate_handoff(request, result, self._output_wav(29))

    def test_request_manifest_canonicalizes_json_and_binds_generation_inputs(self) -> None:
        common = dict(
            request_id="request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("z-guide", HASH_A), ("a-reference", HASH_B)),
            input_artifact_sample_counts=(("z-guide", 30), ("a-reference", 30)),
            model_bundle_hashes=(("z-index", HASH_C), ("a-model", HASH_B)),
            runtime_manifest_sha256=HASH_A,
            adapter_id="contract-only",
            adapter_descriptor_sha256=HASH_C,
            content_source_artifact_hash=HASH_A,
            target_model_hash=HASH_B,
            content_time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
        )
        request_a = VoiceConversionRequest(**common, parameters_json='{"b":2,"a":1}')
        request_b = VoiceConversionRequest(
            **{
                **common,
                "input_artifact_hashes": tuple(reversed(common["input_artifact_hashes"])),
                "input_artifact_sample_counts": tuple(
                    reversed(common["input_artifact_sample_counts"])
                ),
                "model_bundle_hashes": tuple(reversed(common["model_bundle_hashes"])),
            },
            parameters_json='{ "a": 1, "b": 2 }',
        )
        self.assertEqual(
            adapter_request_manifest_sha256(request_a),
            adapter_request_manifest_sha256(request_b),
        )
        self.assertNotEqual(
            adapter_request_manifest_sha256(request_a),
            adapter_request_manifest_sha256(replace(request_a, seed=7)),
        )

    def test_registry_dispatch_binds_request_to_approved_descriptor_snapshot(self) -> None:
        adapter = _ContractOnlyAdapter()
        descriptor = adapter.describe()
        registry = AdapterRegistry()
        registry.register(
            adapter,
            approval=RuntimeApprovalRecord(HASH_A, "user", "2026-08-22T00:00:00Z"),
        )
        request = VoiceConversionRequest(
            request_id="request_1",
            project_id="project_1",
            repair_revision_id=HASH_B,
            canonical_sample_rate=48_000,
            project_sample_count=100,
            spans=self._spans(),
            input_artifact_hashes=(("guide", HASH_A),),
            input_artifact_sample_counts=(("guide", 30),),
            model_bundle_hashes=(("model", HASH_B),),
            runtime_manifest_sha256=HASH_A,
            adapter_id=descriptor.adapter_id,
            adapter_descriptor_sha256=adapter_descriptor_sha256(descriptor),
            content_source_artifact_hash=HASH_A,
            target_model_hash=HASH_B,
            content_time_map=TimeMap((TimeMapKnot(10, 0), TimeMapKnot(40, 30))),
        )
        self.assertIs(registry.require_for_request(descriptor.adapter_id, request), adapter)
        with self.assertRaises(ValidationError):
            registry.require_for_request(
                descriptor.adapter_id,
                replace(request, adapter_descriptor_sha256=HASH_C),
            )


if __name__ == "__main__":
    unittest.main()
