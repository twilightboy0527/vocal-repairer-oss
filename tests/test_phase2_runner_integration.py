from __future__ import annotations

import json
from hashlib import sha256
import tempfile
import threading
import unittest
from pathlib import Path

from vocal_repairer.generation import (
    BundleApprovalScope,
    ExecutionManifest,
    FailureCode,
    GenerationFailure,
    JobOperation,
    JobStatus,
)

from tests.phase2_test_support import make_phase2_environment
from tests.helpers import source_tree_worker_imports


class Phase2RunnerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(source_tree_worker_imports())
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_fake_runner_success_publishes_one_candidate_and_preserves_phase1_lifecycle(self) -> None:
        first = make_phase2_environment(self.root / "first")
        outcome = first.service.run(first.job)
        self.assertEqual(outcome.status, JobStatus.PUBLISHED)
        self.assertIsNotNone(outcome.candidate_id)
        project = first.store.get_project(first.project_id)
        self.assertEqual(len(project["candidates"]), 1)
        candidate = project["candidates"][0]
        self.assertEqual(candidate["producer"]["job_id"], first.job.job_id)
        self.assertFalse(candidate["producer"]["checkpoint_loading_permitted"])
        self.assertFalse(candidate["producer"]["production_approved"])
        self.assertEqual(first.store.candidate_audio(first.project_id, outcome.candidate_id).frame_count, 1_000)
        adopted = first.store.adopt_candidate(first.project_id, outcome.candidate_id)
        self.assertEqual(len(adopted["adoptions"]), 1)
        self.assertEqual(len(first.store.undo(first.project_id)["adoptions"]), 0)
        self.assertEqual(len(first.store.redo(first.project_id)["adoptions"]), 1)
        workspace = first.repository.workspace(first.job.job_id)
        self.assertTrue((workspace / "quarantine" / "candidate.wav").is_file())
        self.assertTrue((workspace / "verified" / "candidate.wav").is_file())
        verified_manifest = (workspace / "verified-manifest.json").read_bytes()
        execution_record = json.loads((workspace / "execution-record.json").read_text(encoding="utf-8"))
        final_manifest = json.loads((workspace / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(execution_record["manifest_sha256"], sha256(verified_manifest).hexdigest().upper())
        self.assertEqual(json.loads(verified_manifest)["status"], "verified")
        self.assertEqual(final_manifest["status"], "published")

        second = make_phase2_environment(self.root / "second")
        second_outcome = second.service.run(second.job)
        self.assertEqual(first.job.candidate_basis_sha256, second.job.candidate_basis_sha256)
        self.assertEqual(outcome.output_sha256, second_outcome.output_sha256)

    def test_fake_runner_controlled_failure_creates_no_candidate(self) -> None:
        environment = make_phase2_environment(
            self.root,
            runner_parameters={"mode": "failure"},
        )
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.RUNNER_CRASH)
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])
        workspace = environment.repository.workspace(environment.job.job_id)
        self.assertTrue((workspace / "execution-record.json").is_file())
        record = json.loads((workspace / "execution-record.json").read_text(encoding="utf-8"))
        self.assertEqual(record["stdout_log"], "stdout.log")
        self.assertEqual(record["stderr_log"], "stderr.log")
        self.assertIsInstance(record["exit_code"], int)
        self.assertNotIn(str(self.root), (workspace / "stderr.log").read_text(encoding="utf-8"))

    def test_abrupt_worker_crash_is_detected_and_publishes_nothing(self) -> None:
        environment = make_phase2_environment(
            self.root,
            runner_parameters={"mode": "crash"},
        )
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.RUNNER_CRASH)
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])

    def test_parent_timeout_terminates_worker_and_publishes_nothing(self) -> None:
        environment = make_phase2_environment(
            self.root,
            timeout_seconds=0.2,
            runner_parameters={"mode": "sleep", "sleep_milliseconds": 2_000},
        )
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.RUNNER_TIMEOUT)
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])

    def test_parent_cancellation_terminates_worker_and_records_cancelled(self) -> None:
        environment = make_phase2_environment(
            self.root,
            runner_parameters={"mode": "sleep", "sleep_milliseconds": 2_000},
        )
        cancellation = threading.Event()
        cancellation.set()
        outcome = environment.service.run(environment.job, cancellation=cancellation)
        self.assertEqual(outcome.status, JobStatus.CANCELLED)
        self.assertEqual(outcome.failure.code, FailureCode.RUNNER_CANCELLED)
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])

    def test_invalid_worker_output_remains_quarantined_and_unpublished(self) -> None:
        environment = make_phase2_environment(
            self.root,
            runner_parameters={"output_mode": "corrupt"},
        )
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.OUTPUT_ARTIFACT_INVALID)
        workspace = environment.repository.workspace(environment.job.job_id)
        self.assertTrue((workspace / "quarantine" / "candidate.wav").is_file())
        self.assertFalse((workspace / "verified" / "candidate.wav").exists())
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])

    def test_missing_declared_asset_fails_without_fetching(self) -> None:
        environment = make_phase2_environment(self.root, declared_assets=())
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.ASSET_MISSING)
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])

    def test_denied_bundle_cannot_execute(self) -> None:
        environment = make_phase2_environment(
            self.root,
            approval_scope=BundleApprovalScope.DENIED,
        )
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.BUNDLE_NOT_APPROVED)
        manifest = json.loads(
            (environment.repository.workspace(environment.job.job_id) / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["bundle_approval"]["load_authority"], "denied")

    def test_unavailable_cuda_fails_closed_without_cpu_or_directml(self) -> None:
        qualified = make_phase2_environment(
            self.root / "available",
            runner_id="strict_rvc_preflight.v1",
            operation=JobOperation.PREFLIGHT,
        )
        qualified_outcome = qualified.service.run(qualified.job)
        self.assertEqual(qualified_outcome.status, JobStatus.PREFLIGHT_PASSED)
        self.assertEqual(qualified.store.get_project(qualified.project_id)["candidates"], [])

        blocked = make_phase2_environment(
            self.root / "blocked",
            runner_id="strict_rvc_preflight.v1",
            operation=JobOperation.GENERATE,
        )
        blocked_outcome = blocked.service.run(blocked.job)
        self.assertEqual(blocked_outcome.status, JobStatus.FAILED)
        self.assertEqual(blocked_outcome.failure.code, FailureCode.MODEL_LOADING_BLOCKED)
        self.assertEqual(blocked.store.get_project(blocked.project_id)["candidates"], [])

        environment = make_phase2_environment(
            self.root / "unavailable",
            runner_id="strict_rvc_preflight.v1",
            operation=JobOperation.PREFLIGHT,
            available_devices=(),
        )
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.FAILED)
        self.assertEqual(outcome.failure.code, FailureCode.DEVICE_UNAVAILABLE)
        self.assertEqual(environment.job.device_policy.fallback_devices, ())
        self.assertFalse(environment.job.device_policy.allow_fallback)
        self.assertEqual(environment.store.get_project(environment.project_id)["candidates"], [])

    def test_verified_record_rejects_a_job_that_later_failed_publication(self) -> None:
        environment = make_phase2_environment(self.root)
        outcome = environment.service.run(environment.job)
        self.assertEqual(outcome.status, JobStatus.PUBLISHED)
        workspace = environment.repository.workspace(environment.job.job_id)
        verified = ExecutionManifest.from_json_bytes((workspace / "verified-manifest.json").read_bytes())
        failed = verified.transition(JobStatus.FAILED, failure_code=FailureCode.PUBLISH_FAILED)
        environment.repository.write_status_manifest(workspace, failed)
        with self.assertRaises(GenerationFailure) as caught:
            environment.repository.get_verified_record(environment.job.request.request_id)
        self.assertEqual(caught.exception.record.code, FailureCode.PUBLISH_FAILED)


if __name__ == "__main__":
    unittest.main()
