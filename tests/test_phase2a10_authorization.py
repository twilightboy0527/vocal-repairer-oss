from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

import vocal_repairer.generation.authorization as authorization_module
from vocal_repairer.generation.authorization import (
    ApprovedCheckpointPolicy,
    ApprovedSyntheticAssetPolicy,
    NativeSameHandleAuthorizationBroker,
)
from vocal_repairer.generation.contracts import FailureCode, GenerationFailure


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


@unittest.skipUnless(sys.platform == "win32", "CreateFile3 qualification is Windows-only")
class NativeSameHandleAuthorizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.payload = b"SYNTHETIC PRELOAD OBJECT - NEVER DESERIALIZED"
        self.asset = self.root / "qualified-object.bin"
        self.asset.write_bytes(self.payload)
        self.policy = ApprovedSyntheticAssetPolicy(
            "synthetic.qualified-object",
            self.root,
            self.asset.name,
            digest(self.payload),
            "A" * 64,
            "B" * 64,
        )
        self.job_id = "job_" + "1" * 32
        self.broker = NativeSameHandleAuthorizationBroker(b"phase2a10-native-qualification-key")

    def tearDown(self) -> None:
        self.broker.close()
        self.temporary.cleanup()

    def issue(self, *, now: int = 1_000):
        return self.broker.issue(
            self.policy,
            job_id=self.job_id,
            approval_confirmed=True,
            now_unix_ms=now,
        )

    def consume(self, token, *, now: int = 1_001):
        return self.broker.consume_for_verified_handle(
            token,
            self.policy,
            job_id=self.job_id,
            now_unix_ms=now,
        )

    def test_issue_handle_is_the_exact_handle_returned_to_consumer(self) -> None:
        token = self.issue()
        retained_handle = self.broker._issued[token.token_id].handle
        retained_descriptor = retained_handle.fileno()
        retained_identity = self.broker._issued[token.token_id].snapshot.native_file_id_128_hex

        with self.consume(token) as lease:
            self.assertIs(lease.handle, retained_handle)
            self.assertEqual(lease.file_descriptor, retained_descriptor)
            self.assertEqual(lease.snapshot.open_strategy, "win32_createfile3_retained_handle")
            self.assertEqual(lease.native_file_identity.file_id_128_hex, retained_identity)
            self.assertEqual(lease.handle.read(), self.payload)

    def test_public_snapshot_is_immutable_and_does_not_consume_authorization(self) -> None:
        token = self.issue()
        first = self.broker.get_issued_snapshot(
            token,
            self.policy,
            job_id=self.job_id,
            now_unix_ms=1_001,
        )
        second = self.broker.get_issued_snapshot(
            token,
            self.policy,
            job_id=self.job_id,
            now_unix_ms=1_002,
        )
        self.assertIs(first, second)
        self.assertEqual(first.sha256_digest, digest(self.payload))
        self.assertEqual(first.open_strategy, "win32_createfile3_retained_handle")
        with self.assertRaises(FrozenInstanceError):
            first.byte_size = 0
        with self.consume(token, now=1_003) as lease:
            self.assertIs(lease.snapshot, first)

    def test_snapshot_inspection_rejects_cross_job_without_burning_valid_token(self) -> None:
        token = self.issue()
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.get_issued_snapshot(
                token,
                self.policy,
                job_id="job_" + "2" * 32,
                now_unix_ms=1_001,
            )
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_INVALID)
        with self.consume(token, now=1_002) as lease:
            self.assertEqual(lease.handle.read(), self.payload)

    def test_stale_snapshot_inspection_burns_token_and_releases_handle(self) -> None:
        token = self.issue()
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.get_issued_snapshot(
                token,
                self.policy,
                job_id=self.job_id,
                now_unix_ms=31_001,
            )
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_EXPIRED)
        with self.assertRaises(GenerationFailure) as replay:
            self.consume(token, now=31_002)
        self.assertEqual(replay.exception.code, FailureCode.AUTHORIZATION_REUSED)
        self.asset.write_bytes(b"released-after-stale-inspection")

    def test_issue_time_handle_denies_write_delete_and_rename_until_consumed(self) -> None:
        token = self.issue()
        for operation in (
            lambda: self.asset.write_bytes(b"replacement"),
            lambda: self.asset.unlink(),
            lambda: self.asset.rename(self.root / "replacement.bin"),
        ):
            with self.assertRaises(PermissionError):
                operation()
        with self.consume(token) as lease:
            self.assertEqual(lease.handle.read(), self.payload)
        self.asset.write_bytes(b"released")
        self.assertEqual(self.asset.read_bytes(), b"released")

    def test_single_use_replay_is_rejected(self) -> None:
        token = self.issue()
        with self.consume(token):
            pass
        with self.assertRaises(GenerationFailure) as raised:
            self.consume(token, now=1_002)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_wrong_job_is_rejected_and_burns_authorization(self) -> None:
        token = self.issue()
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(
                token,
                self.policy,
                job_id="job_" + "2" * 32,
                now_unix_ms=1_001,
            )
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_INVALID)
        with self.assertRaises(GenerationFailure) as replay:
            self.consume(token, now=1_002)
        self.assertEqual(replay.exception.code, FailureCode.AUTHORIZATION_REUSED)
        self.asset.write_bytes(b"released-after-burn")

    def test_wrong_execution_binding_is_rejected_and_burns_authorization(self) -> None:
        token = self.issue()
        wrong_policy = replace(self.policy, execution_identity_sha256="C" * 64)
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.consume_for_verified_handle(
                token,
                wrong_policy,
                job_id=self.job_id,
                now_unix_ms=1_001,
            )
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_INVALID)
        with self.assertRaises(GenerationFailure) as replay:
            self.consume(token, now=1_002)
        self.assertEqual(replay.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_stale_authorization_is_rejected_burned_and_unlocks_object(self) -> None:
        token = self.issue()
        with self.assertRaises(GenerationFailure) as raised:
            self.consume(token, now=31_001)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_EXPIRED)
        with self.assertRaises(GenerationFailure) as replay:
            self.consume(token, now=31_002)
        self.assertEqual(replay.exception.code, FailureCode.AUTHORIZATION_REUSED)
        self.asset.write_bytes(b"released-after-expiry")

    def test_concurrent_consumers_have_one_same_handle_success(self) -> None:
        token = self.issue()

        def consume() -> str:
            try:
                with self.consume(token):
                    return "success"
            except GenerationFailure as exc:
                return exc.code.value

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _value: consume(), range(2)))
        self.assertEqual(results.count("success"), 1)
        self.assertEqual(results.count(FailureCode.AUTHORIZATION_REUSED.value), 1)

    def test_late_hardlink_is_detected_on_the_retained_object(self) -> None:
        token = self.issue()
        link = self.root / "late-link.bin"
        try:
            os.link(self.asset, link)
        except OSError as exc:
            self.skipTest(f"hardlinks unavailable: {exc}")
        with self.assertRaises(GenerationFailure) as raised:
            self.consume(token)
        self.assertEqual(raised.exception.code, FailureCode.ASSET_IDENTITY_MISMATCH)
        link.unlink()

    def test_reparse_asset_is_rejected_before_native_authorization(self) -> None:
        target = self.root / "symlink-target.bin"
        target.write_bytes(self.payload)
        link = self.root / "symlink.bin"
        try:
            link.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"symbolic links unavailable: {exc}")
        linked_policy = replace(
            self.policy,
            relative_asset_path=link.name,
            asset_sha256=digest(self.payload),
        )
        with self.assertRaises(GenerationFailure) as raised:
            self.broker.issue(
                linked_policy,
                job_id=self.job_id,
                approval_confirmed=True,
                now_unix_ms=1_000,
            )
        self.assertEqual(raised.exception.code, FailureCode.VERIFY_FAILED)

    def test_child_handoff_duplicate_has_the_same_native_file_identity(self) -> None:
        import ctypes
        from ctypes import wintypes

        token = self.issue()
        with self.consume(token) as lease, lease.duplicate_for_child_handoff() as handoff:
            self.assertEqual(handoff.identity, lease.native_file_identity)
            flags = wintypes.DWORD()
            get_flags = ctypes.WinDLL("kernel32", use_last_error=True).GetHandleInformation
            get_flags.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            get_flags.restype = wintypes.BOOL
            self.assertTrue(get_flags(handoff.native_handle, ctypes.byref(flags)))
            self.assertEqual(flags.value & 1, 1)  # HANDLE_FLAG_INHERIT

    def test_close_revokes_outstanding_authorization_and_releases_lock(self) -> None:
        token = self.issue()
        self.broker.close()
        self.asset.write_bytes(b"released-after-close")
        with self.assertRaises(GenerationFailure) as raised:
            self.consume(token)
        self.assertEqual(raised.exception.code, FailureCode.AUTHORIZATION_REUSED)

    def test_checkpoint_policy_accepts_only_synthetic_bytes_without_parsing(self) -> None:
        checkpoint_payload = b"STATIC TEST BYTES - NOT A CHECKPOINT FORMAT"
        checkpoint = self.root / "fake.pth"
        checkpoint.write_bytes(checkpoint_payload)
        policy = ApprovedCheckpointPolicy(
            "synthetic.checkpoint",
            self.root,
            checkpoint.name,
            digest(checkpoint_payload),
            "C" * 64,
            "D" * 64,
            "E" * 64,
            "F" * 64,
        )
        token = self.broker.issue(
            policy,
            job_id=self.job_id,
            approval_confirmed=True,
            now_unix_ms=1_000,
        )
        with self.broker.consume_for_verified_handle(
            token,
            policy,
            job_id=self.job_id,
            now_unix_ms=1_001,
        ) as lease:
            self.assertEqual(lease.handle.read(), checkpoint_payload)


class NativeAuthorizationFailClosedTests(unittest.TestCase):
    def test_synthetic_policy_rejects_checkpoint_suffix(self) -> None:
        root = Path(tempfile.gettempdir()).resolve()
        with self.assertRaises(GenerationFailure):
            ApprovedSyntheticAssetPolicy(
                "synthetic.asset", root, "forbidden.pth", "A" * 64, "B" * 64, "C" * 64
            )

    def test_unsupported_platform_fails_closed_before_issuing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            payload = b"synthetic"
            (root / "asset.bin").write_bytes(payload)
            policy = ApprovedSyntheticAssetPolicy(
                "synthetic.asset", root, "asset.bin", digest(payload), "A" * 64, "B" * 64
            )
            broker = NativeSameHandleAuthorizationBroker(b"phase2a10-native-qualification-key")
            with patch.object(authorization_module.sys, "platform", "unsupported"):
                with self.assertRaises(GenerationFailure) as raised:
                    broker.issue(
                        policy,
                        job_id="job_" + "1" * 32,
                        approval_confirmed=True,
                    )
            self.assertEqual(raised.exception.code, FailureCode.VERIFY_FAILED)
            broker.close()

    def test_module_contains_no_deserializer_or_model_framework(self) -> None:
        source = Path("src/vocal_repairer/generation/authorization.py").read_text(encoding="utf-8").lower()
        for forbidden in ("torch.load", "import torch", "safetensors", "onnxruntime", "cuda"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
