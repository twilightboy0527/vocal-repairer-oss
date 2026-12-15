from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import tempfile
import threading
import unittest
from pathlib import Path

from vocal_repairer.artifacts import CasObjectRecord, DurableContentAddressedStore
from vocal_repairer.audio import decode_pcm16_wav, encode_pcm16_wav, slice_audio
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.errors import ValidationError
from vocal_repairer.generation.authorization import NativeSameHandleAuthorizationBroker
from vocal_repairer.generation.contracts import (
    FailureCode,
    GenerationFailure,
    JobStatus,
    canonical_json_bytes,
    canonical_sha256,
)
from vocal_repairer.generation.external_f0 import (
    EXTERNAL_F0_REQUEST_SCHEMA,
    ExternalF0ArtifactPaths,
    ExternalF0Request,
)
from vocal_repairer.generation.secure_fake import (
    NETWORK_ISOLATION,
    PHASE_2A10_NETWORK_BLOCKER,
    PreparedSecureFakeAuthorization,
    SecureFakeFailure,
    SecureFakePreloadCoordinator,
    SecureFakePreloadInputs,
)
from vocal_repairer.guide_pipeline.control_runtime import DeterministicPcmControlExtractor

from tests.phase2_test_support import Phase2Environment, make_phase2_environment
from tests.helpers import source_tree_worker_imports


@dataclass(slots=True)
class SecureFixture:
    root: Path
    environment: Phase2Environment
    cas: DurableContentAddressedStore
    cas_object: CasObjectRecord
    broker: NativeSameHandleAuthorizationBroker
    coordinator: SecureFakePreloadCoordinator
    inputs: SecureFakePreloadInputs
    binding_id: str
    prepared: PreparedSecureFakeAuthorization


def build_secure_fixture(root: Path, *, worker_mode: str = "success", ttl_milliseconds: int = 30_000) -> SecureFixture:
    cas = DurableContentAddressedStore(root / "cas")
    synthetic_payload = b"vocal-repairer phase2a10 approved synthetic preload bytes\x00\x01"
    record = cas.publish_bytes(
        synthetic_payload,
        provenance={
            "asset_kind": "synthetic.preload",
            "created_by": "test_phase2a10_secure_fake",
            "model_asset": False,
        },
    )
    spans = RepairSpans(
        semantic_span=SampleSpan(900, 1_300),
        render_span=SampleSpan(480, 1_920),
        blend_span=SampleSpan(800, 1_400),
    )
    environment = make_phase2_environment(
        root / "phase2",
        model_hash=record.sha256_digest,
        model_logical_name="synthetic.preload.asset",
        bundle_descriptor_hash="E" * 64,
        runtime_hash="F" * 64,
        bundle_id="secure_fake_bundle",
        repair_spans=spans,
    )

    external_root = (root / "external-f0").resolve()
    (external_root / "input").mkdir(parents=True)
    (external_root / "staging").mkdir()
    guide = slice_audio(
        decode_pcm16_wav(environment.job.guide_wav),
        environment.job.guide_crop_span,
    )
    localized_guide_wav = encode_pcm16_wav(guide)
    controls = DeterministicPcmControlExtractor().extract(
        guide,
        render_span=spans.render_span,
        source_artifact_id="secure_fake_control_source",
    )
    paths = ExternalF0ArtifactPaths(
        "input/guide.wav",
        "input/original-f0.f32le",
        "input/original-vuv.u8",
        "input/original-rms.f32le",
        "staging/candidate.wav",
    )
    (external_root / paths.guide_wav).write_bytes(localized_guide_wav)
    (external_root / paths.f0).write_bytes(controls.f0_payload)
    (external_root / paths.vuv).write_bytes(controls.vuv_payload)
    (external_root / paths.rms).write_bytes(controls.rms_payload)
    request = ExternalF0Request(
        schema_version=EXTERNAL_F0_REQUEST_SCHEMA,
        request_id=f"external_{environment.job.job_id}",
        bundle_id=environment.job.model_bundle.bundle_id,
        bundle_descriptor_sha256=environment.job.model_bundle.descriptor_sha256,
        guide_audio_sha256=sha256(localized_guide_wav).hexdigest().upper(),
        control_source_audio_sha256=controls.artifacts.f0.reference.source_audio_sha256,
        sample_rate=48_000,
        render_span=spans.render_span,
        control_artifacts=controls.artifacts,
        paths=paths,
    )

    broker = NativeSameHandleAuthorizationBroker(secret=b"S" * 32)
    coordinator = SecureFakePreloadCoordinator(
        cas,
        broker,
        environment.service,
        (root / "secure-workspaces").resolve(),
    )
    python_sha256, worker_sha256 = coordinator.qualified_worker_identity()
    runtime_manifest = canonical_json_bytes({
        "schema_version": "vocal-repairer.secure-fake-runtime/1.0",
        "runtime_profile_sha256": environment.job.model_bundle.runtime_profile_sha256,
        "python_executable_sha256": python_sha256,
        "worker_module": "vocal_repairer.generation.secure_fake_worker",
        "worker_module_sha256": worker_sha256,
    })
    bundle_manifest = canonical_json_bytes({
        "schema_version": "vocal-repairer.secure-fake-bundle/1.0",
        "bundle_descriptor_sha256": environment.job.model_bundle.descriptor_sha256,
        "synthetic_asset_sha256": record.sha256_digest,
    })
    inputs = SecureFakePreloadInputs(runtime_manifest, bundle_manifest, request, external_root)
    context = coordinator.build_execution_context(
        environment.job,
        inputs=inputs,
        cas_object=record,
        worker_mode=worker_mode,
    )
    binding = cas.create_execution_binding(
        record.sha256_digest,
        purpose="phase2a10.secure_fake",
        execution_context=context,
        provenance_manifest_sha256=record.provenance_manifest_sha256,
    )
    prepared = coordinator.prepare(
        environment.job,
        cas_binding_id=binding.binding_id,
        cas_object=record,
        inputs=inputs,
        worker_mode=worker_mode,
        ttl_milliseconds=ttl_milliseconds,
        now_unix_ms=1_000 if ttl_milliseconds != 30_000 else None,
    )
    return SecureFixture(root, environment, cas, record, broker, coordinator, inputs, binding.binding_id, prepared)


@unittest.skipUnless(__import__("sys").platform == "win32", "native same-handle qualification is Windows-only")
class SecureFakeIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(source_tree_worker_imports())
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_complete_preload_path_publishes_candidate_and_preserves_lifecycle(self) -> None:
        fixture = build_secure_fixture(self.root)
        result = fixture.coordinator.run(fixture.prepared)
        self.assertEqual(result.candidate_outcome.status, JobStatus.PUBLISHED)
        self.assertIsNotNone(result.candidate_outcome.candidate_id)
        self.assertEqual(result.generation_job.generation_spec_sha256, fixture.prepared.manifest.generation_spec_sha256)
        self.assertEqual(result.evidence.network_isolation, NETWORK_ISOLATION)
        self.assertEqual(result.evidence.blocker, PHASE_2A10_NETWORK_BLOCKER)
        self.assertFalse(result.evidence.model_loading_performed)
        self.assertFalse(result.evidence.checkpoint_deserialization_performed)
        self.assertFalse(result.evidence.cuda_model_initialization_performed)
        self.assertFalse(result.evidence.rvc_inference_performed)
        self.assertEqual(fixture.cas.binding_status(fixture.binding_id).status, "REVOKED")

        candidate_id = result.candidate_outcome.candidate_id
        adopted = fixture.environment.store.adopt_candidate(fixture.environment.project_id, candidate_id)
        self.assertEqual(len(adopted["adoptions"]), 1)
        self.assertEqual(len(fixture.environment.store.undo(fixture.environment.project_id)["adoptions"]), 0)
        self.assertEqual(len(fixture.environment.store.redo(fixture.environment.project_id)["adoptions"]), 1)

    def test_authorized_mode_cannot_be_switched(self) -> None:
        fixture = build_secure_fixture(self.root)
        with self.assertRaises(SecureFakeFailure) as raised:
            fixture.coordinator.run(fixture.prepared, worker_mode="crash")
        self.assertEqual(raised.exception.code, "AUTHORIZATION_INVALID")
        with self.assertRaises(GenerationFailure) as replay:
            fixture.broker.consume_for_verified_handle(
                fixture.prepared.token,
                fixture.prepared.policy,
                job_id=fixture.environment.job.job_id,
            )
        self.assertEqual(replay.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_stale_native_token_fails_before_worker_launch(self) -> None:
        fixture = build_secure_fixture(self.root, ttl_milliseconds=1)
        with self.assertRaises(GenerationFailure) as raised:
            fixture.coordinator.run(fixture.prepared, now_unix_ms=1_002)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_EXPIRED)
        self.assertEqual(fixture.environment.store.get_project(fixture.environment.project_id)["candidates"], [])

    def test_cas_wrong_context_does_not_consume_binding(self) -> None:
        fixture = build_secure_fixture(self.root)
        second = fixture.cas.create_execution_binding(
            fixture.cas_object.sha256_digest,
            purpose="wrong-context",
            execution_context={"wrong": "context"},
            provenance_manifest_sha256=fixture.cas_object.provenance_manifest_sha256,
        )
        with self.assertRaises(ValidationError):
            fixture.coordinator.prepare(
                fixture.environment.job,
                cas_binding_id=second.binding_id,
                cas_object=fixture.cas_object,
                inputs=fixture.inputs,
            )
        self.assertEqual(fixture.cas.binding_status(second.binding_id).status, "ACTIVE")

    def test_cas_wrong_purpose_does_not_consume_binding(self) -> None:
        fixture = build_secure_fixture(self.root)
        context = fixture.coordinator.build_execution_context(
            fixture.environment.job,
            inputs=fixture.inputs,
            cas_object=fixture.cas_object,
        )
        second = fixture.cas.create_execution_binding(
            fixture.cas_object.sha256_digest,
            purpose="another.execution.route",
            execution_context=context,
            provenance_manifest_sha256=fixture.cas_object.provenance_manifest_sha256,
        )
        with self.assertRaises(ValidationError):
            fixture.coordinator.prepare(
                fixture.environment.job,
                cas_binding_id=second.binding_id,
                cas_object=fixture.cas_object,
                inputs=fixture.inputs,
            )
        self.assertEqual(fixture.cas.binding_status(second.binding_id).status, "ACTIVE")

    def test_replaced_prepared_job_context_and_manifest_are_rejected_and_burned(self) -> None:
        fixture = build_secure_fixture(self.root)
        tampered_job = replace(
            fixture.prepared.job,
            runner_parameters_json='{"transform_profile":"identity_v1"}',
        )
        tampered_context = dict(fixture.prepared.execution_context)
        tampered_context["generation_spec_sha256"] = tampered_job.generation_spec_sha256
        tampered_binding = replace(
            fixture.prepared.cas_binding,
            execution_context_sha256=canonical_sha256(tampered_context),
        )
        tampered_manifest = replace(
            fixture.prepared.manifest,
            generation_spec_sha256=tampered_job.generation_spec_sha256,
            cas_execution_context_sha256=tampered_binding.execution_context_sha256,
        )
        tampered = replace(
            fixture.prepared,
            job=tampered_job,
            execution_context=tampered_context,
            cas_binding=tampered_binding,
            manifest=tampered_manifest,
        )
        with self.assertRaises(SecureFakeFailure) as raised:
            fixture.coordinator.run(tampered)
        self.assertEqual(raised.exception.code, "AUTHORIZATION_INVALID")
        with self.assertRaises(GenerationFailure) as replay:
            fixture.broker.consume_for_verified_handle(
                fixture.prepared.token,
                fixture.prepared.policy,
                job_id=fixture.environment.job.job_id,
            )
        self.assertEqual(replay.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_runtime_source_and_manifest_mismatch_fail_closed(self) -> None:
        fixture = build_secure_fixture(self.root)
        runtime = canonical_json_bytes({
            "schema_version": "vocal-repairer.secure-fake-runtime/1.0",
            "runtime_profile_sha256": fixture.environment.job.model_bundle.runtime_profile_sha256,
            "python_executable_sha256": "0" * 64,
            "worker_module": "vocal_repairer.generation.secure_fake_worker",
            "worker_module_sha256": fixture.prepared.manifest.worker_module_sha256,
        })
        bad = replace(fixture.inputs, runtime_manifest_bytes=runtime)
        with self.assertRaises(SecureFakeFailure) as raised:
            fixture.coordinator.build_execution_context(
                fixture.environment.job,
                inputs=bad,
                cas_object=fixture.cas_object,
            )
        self.assertEqual(raised.exception.code, "RUNTIME_NOT_READY")
        with self.assertRaises(ValidationError):
            replace(fixture.inputs, model_bundle_manifest_bytes=fixture.inputs.model_bundle_manifest_bytes + b"\n")

    def test_wrong_asset_evidence_is_rejected(self) -> None:
        fixture = build_secure_fixture(self.root, worker_mode="wrong_asset")
        with self.assertRaises(SecureFakeFailure) as raised:
            fixture.coordinator.run(fixture.prepared)
        self.assertEqual(raised.exception.code, "ASSET_IDENTITY_MISMATCH")

    def test_worker_failure_modes_are_deterministic(self) -> None:
        cases = (
            ("crash", 5.0, None, "RUNNER_CRASH"),
            ("partial_output", 5.0, None, "WORKER_PROTOCOL_ERROR"),
            ("network_violation", 5.0, None, "NETWORK_POLICY_VIOLATION"),
            ("sleep", 0.1, None, "RUNNER_TIMEOUT"),
            ("sleep", 5.0, threading.Event(), "RUNNER_CANCELLED"),
        )
        for index, (mode, timeout, cancellation, code) in enumerate(cases):
            with self.subTest(mode=mode, code=code):
                case_root = self.root / f"case-{index}"
                fixture = build_secure_fixture(case_root, worker_mode=mode)
                if cancellation is not None:
                    cancellation.set()
                with self.assertRaises(SecureFakeFailure) as raised:
                    fixture.coordinator.run(
                        fixture.prepared,
                        timeout_seconds=timeout,
                        cancellation=cancellation,
                    )
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(fixture.environment.store.get_project(fixture.environment.project_id)["candidates"], [])

    def test_same_prepared_execution_has_exactly_one_concurrent_winner(self) -> None:
        fixture = build_secure_fixture(self.root)
        outcomes: list[object] = []
        lock = threading.Lock()

        def invoke() -> None:
            try:
                value: object = fixture.coordinator.run(fixture.prepared)
            except Exception as exc:  # captured for exact winner assertion
                value = exc
            with lock:
                outcomes.append(value)

        threads = [threading.Thread(target=invoke) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        successes = [item for item in outcomes if not isinstance(item, Exception)]
        self.assertEqual(len(successes), 1)
        self.assertEqual(len(fixture.environment.store.get_project(fixture.environment.project_id)["candidates"]), 1)

    def test_distinct_jobs_run_concurrently_without_cross_job_reuse(self) -> None:
        fixtures = [build_secure_fixture(self.root / f"job-{index}") for index in range(2)]
        outcomes: list[object] = []
        lock = threading.Lock()

        def invoke(fixture: SecureFixture) -> None:
            try:
                value: object = fixture.coordinator.run(fixture.prepared)
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append(value)

        threads = [threading.Thread(target=invoke, args=(fixture,)) for fixture in fixtures]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertEqual(len(outcomes), 2)
        self.assertTrue(all(not isinstance(item, Exception) for item in outcomes))
        self.assertEqual(
            {fixture.prepared.manifest.job_id for fixture in fixtures},
            {item.generation_job.job_id for item in outcomes},  # type: ignore[attr-defined]
        )

    def test_repeated_job_is_rejected(self) -> None:
        fixture = build_secure_fixture(self.root)
        fixture.coordinator.run(fixture.prepared)
        with self.assertRaises(SecureFakeFailure) as raised:
            fixture.coordinator.run(fixture.prepared)
        self.assertEqual(raised.exception.code, "JOB_REPLAY_REJECTED")

    def test_standalone_worker_has_no_model_runtime_imports(self) -> None:
        source = Path("src/vocal_repairer/generation/secure_fake_worker.py").read_text(encoding="utf-8")
        for forbidden in (
            "import torch",
            "torch.load",
            "import faiss",
            "import onnxruntime",
            "from vocal_repairer",
            "from .",
        ):
            self.assertNotIn(forbidden, source)

    def test_machine_gate_preserves_partial_blocker_and_denied_authority(self) -> None:
        gate = json.loads(
            Path("runtime-profiles/rvc-v2-f0/phase2a10-partial-gate.json").read_text(encoding="utf-8")
        )
        self.assertEqual(gate["phase"], "Phase 2-A.10 PARTIAL")
        self.assertEqual(gate["network_isolation"], "PARTIAL_BLOCKED")
        self.assertEqual(gate["blockers"], ["PHASE_2A10_BLOCKER_NETWORK_ISOLATION"])
        self.assertEqual(gate["authorized_scope"]["C_worker_os_network_deny"], "BLOCKED_NOT_IMPLEMENTED")
        self.assertFalse(gate["checkpoint_loading_permitted"])
        self.assertFalse(gate["production_approved"])
        self.assertEqual(gate["load_authority"], "DENIED")


if __name__ == "__main__":
    unittest.main()
