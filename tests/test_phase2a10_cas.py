from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import vocal_repairer.artifacts as artifacts_module
from vocal_repairer.artifacts import ArtifactStore, DurableContentAddressedStore
from vocal_repairer.audio import sine_fixture
from vocal_repairer.errors import ValidationError


def digest(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


class DurableContentAddressedStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve() / "shared-cas"
        self.store = DurableContentAddressedStore(self.root)
        self.payload = b"synthetic-qualified-asset-v1\x00\x01"
        self.provenance = {
            "source": "synthetic_test_fixture",
            "publisher": "vocal-repairer-tests",
            "approval_status": "test_only",
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def publish(self):
        return self.store.publish_bytes(self.payload, provenance=self.provenance)

    def test_sha256_is_primary_identity_and_portable_manifest_has_no_host_path(self) -> None:
        record = self.publish()
        self.assertEqual(record.sha256_digest, digest(self.payload))
        self.assertEqual(record.path.name, record.sha256_digest)
        self.assertEqual(record.path.suffix, "")
        self.assertEqual(record.path.read_bytes(), self.payload)
        self.assertNotIn("path", record.to_portable_dict())

        manifest_path = (
            self.store.manifests_directory
            / record.sha256_digest[:2]
            / record.sha256_digest
            / f"{record.provenance_manifest_sha256}.json"
        )
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
        self.assertEqual(manifest["object_sha256"], record.sha256_digest)
        self.assertEqual(manifest["provenance"], self.provenance)
        self.assertNotIn(str(self.root), manifest_text)

    def test_publish_deduplicates_identical_object_and_provenance(self) -> None:
        first = self.publish()
        second = self.publish()
        self.assertEqual(first, second)
        object_files = [path for path in self.store.objects_directory.glob("*/*") if path.is_file()]
        manifest_files = [path for path in self.store.manifests_directory.glob("*/*/*.json") if path.is_file()]
        self.assertEqual(object_files, [first.path])
        self.assertEqual(len(manifest_files), 1)

        with closing(sqlite3.connect(self.store.catalog_path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM cas_objects").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM cas_provenance").fetchone()[0], 1)

    def test_concurrent_publish_is_atomic_and_leaves_no_partial_files(self) -> None:
        with ThreadPoolExecutor(max_workers=12) as executor:
            records = tuple(executor.map(lambda _: self.publish(), range(36)))
        self.assertEqual({record.sha256_digest for record in records}, {digest(self.payload)})
        self.assertEqual({record.path for record in records}, {records[0].path})
        self.assertEqual(self.store.audit().incomplete_writes, ())
        self.assertEqual(self.store.audit().verified_objects, (digest(self.payload),))

    def test_existing_corrupt_object_is_never_replaced(self) -> None:
        record = self.publish()
        record.path.write_bytes(b"deliberately-corrupt")
        with self.assertRaisesRegex(ValidationError, "collision"):
            self.publish()
        self.assertEqual(record.path.read_bytes(), b"deliberately-corrupt")
        self.assertEqual(self.store.audit().corrupt_objects, (record.sha256_digest,))
        self.assertEqual(self.store.audit().incomplete_writes, ())

    def test_binding_survives_store_restart_and_context_is_canonical(self) -> None:
        record = self.publish()
        context = {"runtime_sha256": "A" * 64, "job_id": "synthetic_job"}
        binding = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="fake_preload",
            execution_context=context,
            provenance_manifest_sha256=record.provenance_manifest_sha256,
        )
        reopened = DurableContentAddressedStore(self.root)
        resolved = reopened.resolve_execution_binding(
            binding.binding_id,
            execution_context={"job_id": "synthetic_job", "runtime_sha256": "A" * 64},
        )
        self.assertEqual(resolved, record)
        self.assertNotIn("path", binding.to_portable_dict())
        with self.assertRaisesRegex(ValidationError, "context mismatch"):
            reopened.resolve_execution_binding(
                binding.binding_id,
                execution_context={"job_id": "other", "runtime_sha256": "A" * 64},
            )
        self.assertEqual(reopened.binding_status(binding.binding_id).status, "ACTIVE")

    def test_multiple_provenance_records_require_explicit_manifest_binding(self) -> None:
        first = self.publish()
        second = self.store.publish_bytes(
            self.payload,
            provenance={"source": "second-qualified-source"},
        )
        self.assertEqual(first.sha256_digest, second.sha256_digest)
        self.assertNotEqual(first.provenance_manifest_sha256, second.provenance_manifest_sha256)
        with self.assertRaisesRegex(ValidationError, "selected explicitly"):
            self.store.create_execution_binding(
                first.sha256_digest,
                purpose="ambiguous",
                execution_context={"job": "one"},
            )
        binding = self.store.create_execution_binding(
            first.sha256_digest,
            purpose="selected",
            execution_context={"job": "one"},
            provenance_manifest_sha256=first.provenance_manifest_sha256,
        )
        self.assertEqual(binding.provenance_manifest_sha256, first.provenance_manifest_sha256)

    def test_expired_and_revoked_bindings_do_not_collect_objects(self) -> None:
        record = self.publish()
        expired = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="immediately_stale",
            execution_context={"job": "expired"},
            ttl_seconds=0,
        )
        self.assertEqual(self.store.binding_status(expired.binding_id).status, "STALE")
        still_stale = self.store.revoke_execution_binding(expired.binding_id)
        self.assertEqual(still_stale.status, "STALE")
        self.assertIsNone(still_stale.revoked_at)
        with self.assertRaisesRegex(ValidationError, "stale"):
            self.store.resolve_execution_binding(expired.binding_id, execution_context={"job": "expired"})

        revoked = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="revoked",
            execution_context={"job": "revoked"},
        )
        self.assertEqual(self.store.revoke_execution_binding(revoked.binding_id).status, "REVOKED")
        self.assertEqual(self.store.revoke_execution_binding(revoked.binding_id).status, "REVOKED")
        with self.assertRaisesRegex(ValidationError, "revoked"):
            self.store.resolve_execution_binding(revoked.binding_id, execution_context={"job": "revoked"})
        self.assertTrue(record.path.is_file())
        self.assertEqual(self.store.audit().verified_objects, (record.sha256_digest,))

    def test_missing_or_mutated_bound_object_marks_binding_stale(self) -> None:
        record = self.publish()
        binding = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="tamper_test",
            execution_context={"job": "tamper"},
        )
        record.path.write_bytes(b"mutation")
        with self.assertRaisesRegex(ValidationError, "immutable verification"):
            self.store.resolve_execution_binding(binding.binding_id, execution_context={"job": "tamper"})
        self.assertEqual(self.store.binding_status(binding.binding_id).status, "STALE")

    def test_atomic_consume_returns_verified_object_and_durable_revocation(self) -> None:
        record = self.publish()
        context = {"job": "single_winner", "runtime": "fake"}
        binding = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="atomic_consume",
            execution_context=context,
        )
        verified, consumed = self.store.consume_execution_binding(
            binding.binding_id,
            execution_context=context,
            expected_purpose="atomic_consume",
        )
        self.assertEqual(verified, record)
        self.assertEqual(consumed.status, "REVOKED")
        self.assertIsNotNone(consumed.revoked_at)
        reopened = DurableContentAddressedStore(self.root)
        self.assertEqual(reopened.binding_status(binding.binding_id).status, "REVOKED")
        with self.assertRaisesRegex(ValidationError, "revoked"):
            reopened.consume_execution_binding(
                binding.binding_id,
                execution_context=context,
                expected_purpose="atomic_consume",
            )

    def test_wrong_expected_purpose_does_not_burn_atomic_binding(self) -> None:
        record = self.publish()
        context = {"job": "purpose_guard"}
        binding = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="phase2a10.secure_fake",
            execution_context=context,
        )
        with self.assertRaisesRegex(ValidationError, "purpose mismatch"):
            self.store.consume_execution_binding(
                binding.binding_id,
                execution_context=context,
                expected_purpose="another.execution.route",
            )
        self.assertEqual(self.store.binding_status(binding.binding_id).status, "ACTIVE")
        _, consumed = self.store.consume_execution_binding(
            binding.binding_id,
            execution_context=context,
            expected_purpose="phase2a10.secure_fake",
        )
        self.assertEqual(consumed.status, "REVOKED")

    def test_concurrent_atomic_consume_has_exactly_one_winner(self) -> None:
        record = self.publish()
        context = {"job": "concurrent_consume"}
        binding = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="concurrent_consume",
            execution_context=context,
        )
        barrier = threading.Barrier(12)

        def consume(_: int) -> str:
            barrier.wait(timeout=5)
            try:
                self.store.consume_execution_binding(binding.binding_id, execution_context=context)
            except ValidationError:
                return "rejected"
            return "winner"

        with ThreadPoolExecutor(max_workers=12) as executor:
            outcomes = tuple(executor.map(consume, range(12)))
        self.assertEqual(outcomes.count("winner"), 1)
        self.assertEqual(outcomes.count("rejected"), 11)
        self.assertEqual(self.store.binding_status(binding.binding_id).status, "REVOKED")

    def test_wrong_context_does_not_burn_atomic_binding(self) -> None:
        record = self.publish()
        binding = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="context_guard",
            execution_context={"job": "right"},
        )
        with self.assertRaisesRegex(ValidationError, "context mismatch"):
            self.store.consume_execution_binding(
                binding.binding_id,
                execution_context={"job": "wrong"},
            )
        self.assertEqual(self.store.binding_status(binding.binding_id).status, "ACTIVE")
        _, consumed = self.store.consume_execution_binding(
            binding.binding_id,
            execution_context={"job": "right"},
        )
        self.assertEqual(consumed.status, "REVOKED")

    def test_atomic_consume_commits_expired_and_corrupt_stale_states(self) -> None:
        record = self.publish()
        expired = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="expired_consume",
            execution_context={"job": "expired_consume"},
            ttl_seconds=0,
        )
        with self.assertRaisesRegex(ValidationError, "stale"):
            self.store.consume_execution_binding(
                expired.binding_id,
                execution_context={"job": "expired_consume"},
            )
        self.assertEqual(self.store.binding_status(expired.binding_id).status, "STALE")

        active = self.store.create_execution_binding(
            record.sha256_digest,
            purpose="corrupt_consume",
            execution_context={"job": "corrupt_consume"},
        )
        record.path.write_bytes(b"corrupted-before-consume")
        with self.assertRaisesRegex(ValidationError, "immutable verification"):
            self.store.consume_execution_binding(
                active.binding_id,
                execution_context={"job": "corrupt_consume"},
            )
        self.assertEqual(self.store.binding_status(active.binding_id).status, "STALE")

    def test_recovery_is_explicit_and_only_removes_old_partial_files(self) -> None:
        old_partial = self.store.staging_directory / "old.partial"
        recent_partial = self.store.staging_directory / "recent.partial"
        unrelated = self.store.staging_directory / "keep.txt"
        old_partial.write_bytes(b"interrupted-write")
        recent_partial.write_bytes(b"active-write")
        unrelated.write_bytes(b"not-owned-by-recovery")
        old_time = time.time() - 3_600
        os.utime(old_partial, (old_time, old_time))

        reopened = DurableContentAddressedStore(self.root)
        self.assertTrue(old_partial.exists(), "construction must not run automatic cleanup")
        recovered = reopened.recover_incomplete_writes(older_than_seconds=60)
        self.assertEqual(recovered, (old_partial.name,))
        self.assertFalse(old_partial.exists())
        self.assertTrue(recent_partial.exists())
        self.assertTrue(unrelated.exists())

    def test_recovery_cannot_race_an_active_publisher(self) -> None:
        entered_publish = threading.Event()
        allow_publish = threading.Event()
        entered_recovery = threading.Event()
        active_partial = self.store.staging_directory / "publisher-active.partial"
        original_publish = artifacts_module._atomic_publish_immutable
        delayed_once = False

        def delayed_publish(path: Path, payload: bytes, *, staging_directory: Path) -> None:
            nonlocal delayed_once
            if not delayed_once:
                delayed_once = True
                active_partial.write_bytes(b"active-publisher")
                entered_publish.set()
                if not allow_publish.wait(timeout=5):
                    raise AssertionError("test publisher was not released")
                if not active_partial.is_file():
                    raise AssertionError("recovery removed an active publisher's staging file")
                active_partial.unlink()
            original_publish(path, payload, staging_directory=staging_directory)

        def recover() -> tuple[str, ...]:
            entered_recovery.set()
            return self.store.recover_incomplete_writes(older_than_seconds=0)

        with patch.object(artifacts_module, "_atomic_publish_immutable", side_effect=delayed_publish):
            with ThreadPoolExecutor(max_workers=2) as executor:
                published = executor.submit(self.publish)
                self.assertTrue(entered_publish.wait(timeout=5))
                recovered = executor.submit(recover)
                self.assertTrue(entered_recovery.wait(timeout=5))
                try:
                    time.sleep(0.05)
                    self.assertFalse(recovered.done(), "recovery must wait for the active publisher lock")
                    self.assertTrue(active_partial.is_file())
                finally:
                    allow_publish.set()
                self.assertEqual(published.result(timeout=5).sha256_digest, digest(self.payload))
                self.assertEqual(recovered.result(timeout=5), ())

    def test_audit_reports_orphan_without_automatic_garbage_collection(self) -> None:
        orphan_payload = b"published-before-catalog-commit"
        orphan_digest = digest(orphan_payload)
        orphan_path = self.store.objects_directory / orphan_digest[:2] / orphan_digest
        orphan_path.parent.mkdir(parents=True, exist_ok=True)
        orphan_path.write_bytes(orphan_payload)

        report = self.store.audit()
        self.assertEqual(report.orphan_objects, (orphan_digest,))
        self.assertTrue(orphan_path.exists())
        self.store.recover_incomplete_writes()
        self.assertTrue(orphan_path.exists(), "staging recovery must not become object GC")
        reconciled = self.store.publish_bytes(
            orphan_payload,
            provenance={"source": "replayed_after_catalog_commit_crash"},
        )
        self.assertEqual(reconciled.path, orphan_path)
        self.assertEqual(self.store.audit().orphan_objects, ())
        self.assertEqual(self.store.audit().verified_objects, (orphan_digest,))

    def test_phase1_artifact_public_path_and_read_behavior_are_unchanged(self) -> None:
        project = Path(self.temporary.name).resolve() / "phase1-project"
        artifact_store = ArtifactStore(project)
        audio = sine_fixture(sample_rate=44_100, seconds=0.05, frequency_hz=220)
        artifact = artifact_store.store_generated_wav(audio, purpose="phase1_compatibility")
        expected = f"artifacts/generated/{artifact['blob_sha256'][:2]}/{artifact['blob_sha256']}.wav"
        self.assertEqual(artifact["relative_path"], expected)
        self.assertEqual(artifact_store.read_audio(artifact), audio)

    def test_invalid_payload_provenance_and_ttl_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValidationError, "payload"):
            self.store.publish_bytes(bytearray(b"not-bytes"), provenance=self.provenance)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValidationError, "provenance"):
            self.store.publish_bytes(b"payload", provenance={})
        record = self.publish()
        with self.assertRaisesRegex(ValidationError, "TTL"):
            self.store.create_execution_binding(
                record.sha256_digest,
                purpose="bad_ttl",
                execution_context={"job": "bad"},
                ttl_seconds=-1,
            )


if __name__ == "__main__":
    unittest.main()
