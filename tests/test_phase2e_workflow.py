from __future__ import annotations

from array import array
from dataclasses import replace
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Iterator

from vocal_repairer.audio import PCM16Audio
from vocal_repairer.domain import RepairSpans, SampleSpan, quality_payload_sha256
from vocal_repairer.errors import ConflictError, ValidationError
from vocal_repairer.evaluators import (
    EvaluatorKind,
    EvaluationContext,
    ExternalEvaluatorRequest,
    ExternalEvaluatorResponse,
    PHASE2D_EVALUATOR_REGISTRY,
)
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.qualification import (
    PHASE2E_QUALIFICATION_REGISTRY,
    admit_qualified_external_response,
    validate_qualified_external_response,
)
from vocal_repairer.quality import (
    CalibrationStatus,
    EvaluatorEvidence,
    EvaluatorEvidenceStatus,
    EvaluatorObservation,
    pcm_sha256,
)
from vocal_repairer.quality_workflow import CandidateEvaluationWorkflowService
from vocal_repairer.server import create_server

from tests.helpers import wav_fixture


CREATED_AT = "2026-08-28T00:00:00Z"


def _all_strings(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _all_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_strings(child)
    elif isinstance(value, str):
        yield value


def _all_keys(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _all_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_keys(child)


def _measured_response(
    profile,
    *,
    profile_sha256: str | None = None,
    request_sha256: str = "C" * 64,
) -> ExternalEvaluatorResponse:
    evidence = EvaluatorEvidence(
        profile.evaluator_id,
        profile.evaluator_version,
        EvaluatorEvidenceStatus.MEASURED,
        "candidate_phase2e_external",
        "execution_phase2e_external",
        "A" * 64,
        "B" * 64,
        profile.output_schema,
        "phase2e-uncalibrated/1",
        CalibrationStatus.UNCALIBRATED,
        CREATED_AT,
        tuple(
            EvaluatorObservation(name, "qualification-only", (0.0,))
            for name in profile.required_observations
        ),
        (("qualification_profile_sha256", profile_sha256 or profile.profile_sha256),),
    )
    return ExternalEvaluatorResponse(
        request_sha256,
        evidence,
        provider_provenance=tuple(
            f"{requirement}=phase2e-test"
            for requirement in profile.provenance_requirements
        ),
    )


class Phase2EWorkflowBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary.name))
        self.service = CandidateEvaluationWorkflowService(self.store)
        project = self.store.create_project("Phase 2-E workflow", 48_000)
        self.project_id = project["project_id"]
        self.store.set_track(
            self.project_id,
            "original_vocal",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=220),
            "original.wav",
        )
        self.store.set_track(
            self.project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330),
            "current.wav",
        )
        project = self.store.create_repair(
            self.project_id,
            {
                "label": "いーじー",
                "target_text": "いーいー",
                "spans": {
                    "semantic_span": {"start_sample": 3_000, "end_sample": 4_000},
                    "blend_span": {"start_sample": 2_800, "end_sample": 4_200},
                    "render_span": {"start_sample": 2_500, "end_sample": 4_500},
                },
            },
        )
        self.repair_id = project["repairs"][0]["repair_id"]
        project = self.store.import_candidate(
            self.project_id,
            self.repair_id,
            wav_fixture(
                sample_rate=48_000,
                seconds=2_000 / 48_000,
                frequency_hz=550,
            ),
            "candidate.wav",
        )
        self.candidate_id = project["candidates"][0]["candidate_id"]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_evaluation_request_pins_qualification_registry_and_original_target(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        original_id = project["tracks"]["original_vocal"]["canonical_artifact_id"]
        original = project["artifacts"][original_id]
        original_pcm_sha256 = pcm_sha256(
            self.store.track_audio(self.project_id, "original_vocal")
        )

        records = {
            record["payload"]["candidate_id"]: record
            for record in project["quality"]["evaluations"]
        }
        generated = records[self.candidate_id]["payload"]
        generated_bindings = generated["evaluator_input_bindings"]
        self.assertEqual(
            set(generated_bindings),
            {
                "target_artifact_id",
                "target_artifact_sha256",
                "target_pcm_sha256",
                "evaluator_inventory_sha256",
                "qualification_profile_sha256",
            },
        )
        self.assertEqual(generated_bindings["target_artifact_id"], original_id)
        self.assertEqual(
            generated_bindings["target_artifact_sha256"], original["blob_sha256"]
        )
        self.assertEqual(generated_bindings["target_pcm_sha256"], original_pcm_sha256)
        self.assertEqual(
            generated_bindings["qualification_profile_sha256"],
            PHASE2E_QUALIFICATION_REGISTRY.registry_sha256,
        )
        self.assertEqual(
            generated_bindings["evaluator_inventory_sha256"],
            quality_payload_sha256(generated["evaluator_inventory"]),
        )

        no_op = next(
            record["payload"]
            for record in project["quality"]["evaluations"]
            if record["payload"]["candidate_type"] == "NO_OP"
        )
        no_op_bindings = no_op["evaluator_input_bindings"]
        self.assertIsNone(no_op_bindings["target_artifact_id"])
        self.assertIsNone(no_op_bindings["target_artifact_sha256"])
        self.assertIsNone(no_op_bindings["target_pcm_sha256"])
        self.assertEqual(
            no_op_bindings["qualification_profile_sha256"],
            PHASE2E_QUALIFICATION_REGISTRY.registry_sha256,
        )

    def test_review_rejects_evidence_after_original_vocal_replacement(self) -> None:
        project = self.service.evaluate_repair(self.project_id, self.repair_id)
        review_id = project["quality_state"]["latest_review"]["review_id"]
        no_op_id = project["quality_state"]["latest_ranking"]["no_op_candidate_id"]

        self.store.set_track(
            self.project_id,
            "original_vocal",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=247),
            "replacement-original.wav",
        )

        with self.assertRaisesRegex(
            ConflictError, "quality target evidence changed; re-evaluate before review"
        ):
            self.service.complete_review(
                self.project_id,
                review_id,
                selected_candidate_id=no_op_id,
            )

    def test_external_measurement_requires_exact_qualification_profile_hash(self) -> None:
        descriptor = PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.F0).descriptor
        profile = PHASE2E_QUALIFICATION_REGISTRY.profile_for(descriptor)
        validate_qualified_external_response(profile, _measured_response(profile))

        mismatched = _measured_response(profile, profile_sha256="D" * 64)
        with self.assertRaisesRegex(
            ValidationError, "lacks exact qualification profile binding"
        ):
            validate_qualified_external_response(profile, mismatched)
        empty_provenance_value = replace(
            _measured_response(profile),
            provider_provenance=(
                "extractor_id=",
                "extractor_version=phase2e-test",
                "runtime_sha256=phase2e-test",
                "parameters_sha256=phase2e-test",
            ),
        )
        with self.assertRaisesRegex(ValidationError, "missing extractor_id"):
            validate_qualified_external_response(profile, empty_provenance_value)

    def test_blocked_singer_profile_cannot_admit_measurements(self) -> None:
        descriptor = PHASE2D_EVALUATOR_REGISTRY.evaluator_for(
            EvaluatorKind.SINGER_SIMILARITY
        ).descriptor
        profile = PHASE2E_QUALIFICATION_REGISTRY.profile_for(descriptor)
        with self.assertRaisesRegex(
            ValidationError, "blocked or unavailable qualification profile"
        ):
            validate_qualified_external_response(profile, _measured_response(profile))

    def test_external_admission_boundary_binds_request_context_and_profile(self) -> None:
        descriptor = PHASE2D_EVALUATOR_REGISTRY.evaluator_for(EvaluatorKind.F0).descriptor
        profile = PHASE2E_QUALIFICATION_REGISTRY.profile_for(descriptor)
        pcm = PCM16Audio(48_000, 1, array("h", [0] * 100))
        context = EvaluationContext(
            "candidate_phase2e_external",
            "execution_phase2e_external",
            "artifact_source",
            "artifact_candidate",
            pcm,
            pcm,
            RepairSpans(SampleSpan(40, 60), SampleSpan(10, 90), SampleSpan(30, 70)),
            "phase2e-uncalibrated/1",
            target_artifact_id="artifact_original",
            target=pcm,
            created_at=CREATED_AT,
        )
        request = ExternalEvaluatorRequest(descriptor, context)
        response = _measured_response(profile, request_sha256=request.request_sha256)
        response = replace(
            response,
            evidence=replace(
                response.evidence,
                input_hash=context.input_hash,
                output_hash=context.output_hash,
            ),
        )
        result = admit_qualified_external_response(profile, descriptor, context, response)
        self.assertEqual(result.evidence.status, EvaluatorEvidenceStatus.MEASURED)
        missing_target_context = replace(context, target_artifact_id=None, target=None)
        missing_target_response = replace(
            response,
            request_sha256=ExternalEvaluatorRequest(
                descriptor, missing_target_context
            ).request_sha256,
        )
        with self.assertRaisesRegex(ValidationError, "requires Original Vocal"):
            admit_qualified_external_response(
                profile,
                descriptor,
                missing_target_context,
                missing_target_response,
            )
        stale_threshold_response = replace(
            response,
            evidence=replace(response.evidence, threshold_version="stale-threshold/1"),
        )
        with self.assertRaisesRegex(ValidationError, "threshold/context mismatch"):
            admit_qualified_external_response(
                profile,
                descriptor,
                context,
                stale_threshold_response,
            )
        with self.assertRaisesRegex(ValidationError, "request/version binding mismatch"):
            admit_qualified_external_response(
                profile,
                descriptor,
                replace(context, execution_id="different-execution"),
                response,
            )

    def test_api_health_and_project_view_are_fail_closed_and_path_free(self) -> None:
        self.service.evaluate_repair(self.project_id, self.repair_id)
        server = create_server(self.store, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_address[1], timeout=5
        )
        try:
            connection.request("GET", "/api/health")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            health = json.loads(response.read())
            self.assertEqual(health["phase"], "2-F")
            self.assertFalse(health["model_execution"])
            self.assertEqual(health["quality_pipeline"], "MODEL_FREE")
            self.assertEqual(health["fixture_status"], "MISSING_AUDIO")
            self.assertEqual(health["fixture_admission"], "MISSING_AUDIO")
            self.assertEqual(
                health["real_evaluator_evidence"], "BLOCKED_MISSING_REAL_FIXTURE"
            )
            self.assertEqual(
                health["fixture_calibration"], "BLOCKED_MISSING_REAL_FIXTURE"
            )
            self.assertEqual(health["network_isolation"], "PARTIAL_BLOCKED")
            self.assertEqual(
                health["network_isolation_blocker"],
                "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
            )
            self.assertFalse(health["checkpoint_loading_permitted"])
            self.assertFalse(health["production_approved"])
            self.assertEqual(health["load_authority"], "DENIED")

            connection.request("GET", "/api/session")
            session_response = connection.getresponse()
            self.assertEqual(session_response.status, 200)
            cookie = dict(session_response.getheaders())["Set-Cookie"].split(";", 1)[0]
            session_response.read()
            connection.request(
                "GET",
                f"/api/projects/{self.project_id}",
                headers={"Cookie": cookie},
            )
            project_response = connection.getresponse()
            self.assertEqual(project_response.status, 200)
            public_project = json.loads(project_response.read())
            forbidden_public_keys = {
                "private_path",
                "manifest_path",
                "audio_path",
                "rights_evidence",
                "rights_evidence_reference",
                "source_identity",
                "fixture_qualification_receipt",
                "raw_pcm",
                "pcm16le_bytes",
                "audio_bytes",
                "wav_bytes",
            }
            for payload in (health, public_project):
                self.assertTrue(
                    forbidden_public_keys.isdisjoint(set(_all_keys(payload)))
                )
                for value in _all_strings(payload):
                    self.assertFalse(Path(value).is_absolute(), value)
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class Phase2EUiBoundaryTests(unittest.TestCase):
    def test_ui_exposes_readiness_not_private_fixture_or_model_controls(self) -> None:
        root = Path(__file__).resolve().parents[1]
        static = root / "src" / "vocal_repairer" / "static"
        html = (static / "index.html").read_text(encoding="utf-8")
        js = (static / "app.js").read_text(encoding="utf-8")
        combined = f"{html}\n{js}"

        # Workspace Shell no longer displays the old phase banner. Keep the
        # actual quality/review surface and its honest readiness states fixed.
        for element_id in ("qualityWorkflowButton", "qualityStateBadge", "qualityOverview",
                           "humanReviewPanel", "blindReviewList"):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("model-free", combined.lower())
        self.assertIn("EVIDENCE_INCOMPLETE", js)
        self.assertIn("UNCALIBRATED", js)
        self.assertIn("NOT_EVALUATED", js)
        for route in (
            "quality/workflows/",
            "quality/reviews/",
            "quality/benchmarks/burst-noise",
        ):
            self.assertIn(route, js)
        for private_contract_field in (
            "private_path",
            "rights_evidence",
            "source_identity",
            "fixture_qualification_receipt",
        ):
            self.assertNotIn(private_contract_field, combined)


if __name__ == "__main__":
    unittest.main()
