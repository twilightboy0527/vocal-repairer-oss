from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from vocal_repairer.generation.media_tools import (
    MediaToolFailure,
    MediaToolProfile,
    NETWORK_ISOLATION,
    PHASE_2A10_NETWORK_BLOCKER,
    QualifiedMediaToolRunner,
)
from vocal_repairer.generation.process_control import ProcessResult

from tests.helpers import wav_fixture


class Phase2A10MediaToolTests(unittest.TestCase):
    @property
    def repository_root(self) -> Path:
        return Path(__file__).parents[1]

    @property
    def profile(self) -> MediaToolProfile:
        return MediaToolProfile.from_json_bytes(
            (self.repository_root / "runtime-profiles/rvc-v2-f0/phase2a10-media-tools.json").read_bytes()
        )

    @property
    def installation_root(self) -> Path:
        return (
            self.repository_root.parents[1]
            / "runtimes/vocal-repairer/media-tools/ffmpeg-n8.1.2-34-g9b6c8969e0-win64-lgpl-8.1"
        )

    def test_profile_binds_exact_pair_and_keeps_network_gate_blocked(self) -> None:
        profile = self.profile
        self.assertEqual(profile.ffmpeg.sha256_digest, "6099366F31293CDC6C283EA44FFB32F07E3139CD0CAF6D0DB652A7D064D089CB")
        self.assertEqual(profile.ffprobe.sha256_digest, "4C2F730969C9551AEC21C5CA07EB73F63BB0920204C9CD6C9A6E7BE6BE0458D2")
        self.assertEqual(profile.network_isolation, NETWORK_ISOLATION)
        self.assertEqual(profile.blocker, PHASE_2A10_NETWORK_BLOCKER)
        self.assertFalse(profile.auto_download_allowed)
        self.assertFalse(profile.path_search_allowed)
        self.assertFalse(profile.remote_protocol_allowed)

    def test_pair_version_is_observed_from_explicit_hash_bound_paths(self) -> None:
        if not self.installation_root.is_dir():
            self.skipTest("qualified repository-external media pair is not installed on this host")
        with tempfile.TemporaryDirectory() as directory:
            evidence = QualifiedMediaToolRunner(self.profile, self.installation_root).verify_pair(
                work_directory=Path(directory), timeout_seconds=15
            )
        self.assertEqual([item.exit_code for item in evidence], [0, 0])
        self.assertEqual(evidence[0].executable_version, evidence[1].executable_version)
        self.assertTrue(all(item.network_isolation == NETWORK_ISOLATION for item in evidence))
        self.assertTrue(all(str(self.installation_root) not in item.stdout for item in evidence))

    def test_local_pcm_transcode_is_verified_and_does_not_use_host_path(self) -> None:
        if not self.installation_root.is_dir():
            self.skipTest("qualified repository-external media pair is not installed on this host")
        original_path = os.environ.get("PATH")
        os.environ["PATH"] = "Z:\\poisoned-path-that-must-not-be-used"
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "input.wav"
                destination = root / "output.wav"
                source.write_bytes(wav_fixture(sample_rate=44_100, seconds=0.25, channels=2))
                evidence = QualifiedMediaToolRunner(self.profile, self.installation_root).transcode_pcm16_wav(
                    source,
                    destination,
                    work_directory=root,
                    sample_rate=48_000,
                    channels=1,
                    timeout_seconds=15,
                )
                self.assertTrue(destination.is_file())
                self.assertEqual(evidence.output_sample_rate, 48_000)
                self.assertEqual(evidence.output_channels, 1)
                self.assertEqual(evidence.output_sample_count, 12_000)
                self.assertEqual(evidence.network_isolation, NETWORK_ISOLATION)
        finally:
            if original_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = original_path

    def test_identity_mismatch_fails_before_executable_launch(self) -> None:
        if not self.installation_root.is_dir():
            self.skipTest("qualified repository-external media pair is not installed on this host")
        bad_profile = replace(
            self.profile,
            ffmpeg=replace(self.profile.ffmpeg, sha256_digest="0" * 64),
        )
        runner = QualifiedMediaToolRunner(bad_profile, self.installation_root)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(MediaToolFailure) as raised:
            runner.verify_pair(work_directory=Path(directory), timeout_seconds=5)
        self.assertEqual(raised.exception.code, "MEDIA_TOOL_IDENTITY_MISMATCH")

    @unittest.skipUnless(os.name == "nt", "retained executable launch binding is Windows-only")
    def test_executable_denies_write_while_controller_opens_launch_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile, installation = self.profile, self.installation_root
            synthetic = not installation.is_dir()
            if synthetic:
                # The controller never launches a process in this lock test.
                # Exercise the real hash and native handle checks on inert bytes.
                installation = Path(directory) / "fixture"
                executable = installation / profile.ffmpeg.relative_path
                executable.parent.mkdir(parents=True)
                payload = b"synthetic lock probe, not executable"
                executable.write_bytes(payload)
                profile = replace(profile, ffmpeg=replace(
                    profile.ffmpeg, byte_size=len(payload), sha256_digest=sha256(payload).hexdigest().upper()
                ))
            runner = QualifiedMediaToolRunner(profile, installation)

            def probe(command: tuple[str, ...], **_kwargs: object) -> ProcessResult:
                self.assertEqual(Path(command[0]), (installation / profile.ffmpeg.relative_path).resolve())
                with self.assertRaises(PermissionError), Path(command[0]).open("r+b"):
                    pass
                return ProcessResult(0, "start", "finish", 0, "", "", None, False, 123)

            with patch.object(runner._controller, "run", side_effect=probe) as launch:
                runner._run(profile.ffmpeg, ("-version",), work_directory=Path(directory),
                            timeout_seconds=5, cancellation=None)
                launch.assert_called_once()
            if synthetic:
                with executable.open("r+b") as released:
                    self.assertEqual(released.read(), payload)

    def test_output_escape_and_preexisting_output_fail_closed(self) -> None:
        if not self.installation_root.is_dir():
            self.skipTest("qualified repository-external media pair is not installed on this host")
        runner = QualifiedMediaToolRunner(self.profile, self.installation_root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.wav"
            source.write_bytes(wav_fixture())
            with self.assertRaises(MediaToolFailure):
                runner.transcode_pcm16_wav(
                    source, root.parent / "escaped.wav", work_directory=root, sample_rate=48_000, channels=1
                )
            output = root / "exists.wav"
            output.write_bytes(b"do-not-replace")
            with self.assertRaises(MediaToolFailure) as raised:
                runner.transcode_pcm16_wav(
                    source, output, work_directory=root, sample_rate=48_000, channels=1
                )
            self.assertEqual(raised.exception.code, "MEDIA_OUTPUT_EXISTS")
            self.assertEqual(output.read_bytes(), b"do-not-replace")

    def test_cancel_maps_to_existing_typed_controller_failure(self) -> None:
        if not self.installation_root.is_dir():
            self.skipTest("qualified repository-external media pair is not installed on this host")
        cancellation = threading.Event()
        cancellation.set()
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(MediaToolFailure) as raised:
            QualifiedMediaToolRunner(self.profile, self.installation_root).verify_pair(
                work_directory=Path(directory), timeout_seconds=5, cancellation=cancellation
            )
        self.assertEqual(raised.exception.code, "RUNNER_CANCELLED")


if __name__ == "__main__":
    unittest.main()
