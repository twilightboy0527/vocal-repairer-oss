from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import unittest
import venv
from pathlib import Path

from vocal_repairer.generation import (
    FailureCode,
    GenerationFailure,
    RuntimeProbeLaunch,
    RuntimeProbeMode,
    RuntimeProbeObservation,
    RuntimeProbeProcessController,
    StrictPreloadQualification,
)


ROOT = Path(__file__).parents[1]
PROFILE = ROOT / "runtime-profiles" / "rvc-v2-f0"
EVIDENCE = PROFILE / "runtime-smoke-evidence.json"
PACKAGE_MANIFEST = PROFILE / "package-artifact-manifest.json"
NATIVE_MANIFEST = PROFILE / "native-artifact-manifest.json"
EXACT_LOCK = PROFILE / "requirements-wheelhouse.lock"
PROBE = PROFILE / "preload_probe.py"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


class RuntimeProbeControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        venv_root = self.root / "venv"
        venv.EnvBuilder(with_pip=False, symlinks=False).create(venv_root)
        if os.name == "nt":
            self.python = venv_root / "Scripts" / "python.exe"
        else:
            # The launch contract requires an .exe and rejects links. Keep the
            # real POSIX interpreter inside the fixture, with the required suffix.
            self.python = (venv_root / "bin/python").rename(venv_root / "bin/python.exe")
        (self.root / "probe").mkdir()
        self.probe = self.root / "probe" / "probe.py"
        self.probe.write_text(
            "import json, os, sys, time\n"
            "mode=sys.argv[1]\n"
            "if mode=='process_hold': time.sleep(60)\n"
            "status={'preload_denied':'MODEL_LOADING_BLOCKED','network_denied':'NETWORK_DENIED','cuda':'DEVICE_UNAVAILABLE','dependency_import':'PASS'}.get(mode,'PASS')\n"
            "code={'MODEL_LOADING_BLOCKED':43,'DEVICE_UNAVAILABLE':42}.get(status,0)\n"
            "print(json.dumps({'mode':mode,'status':status,'secret_present':'PHASE2A6_SECRET' in os.environ,'load_authority':os.environ.get('VOCAL_REPAIRER_LOAD_AUTHORITY'),'cwd':os.getcwd()},sort_keys=True))\n"
            "raise SystemExit(code)\n",
            encoding="utf-8",
        )
        self.controller = RuntimeProbeProcessController()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def launch(self, mode: RuntimeProbeMode, *, hide_cuda: bool = False) -> RuntimeProbeLaunch:
        return RuntimeProbeLaunch(
            self.root,
            self.root / "work" / mode.value,
            self.python.relative_to(self.root).as_posix(),
            _hash(self.python),
            "probe/probe.py",
            _hash(self.probe),
            mode,
            hide_cuda,
        )

    def test_launch_rejects_escape_absolute_and_hash_errors(self) -> None:
        values = {
            "runtime_root": self.root,
            "work_directory": self.root / "work",
            "python_relative_path": self.python.relative_to(self.root).as_posix(),
            "python_sha256": "A" * 64,
            "probe_relative_path": "probe/probe.py",
            "probe_sha256": "B" * 64,
            "mode": RuntimeProbeMode.CUDA,
        }
        for key, value in (
            ("work_directory", self.root.parent / "escape"),
            ("python_relative_path", "../python.exe"),
            ("probe_relative_path", "C:/probe.py"),
            ("python_sha256", "bad"),
        ):
            changed = dict(values)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(GenerationFailure):
                RuntimeProbeLaunch(**changed)

    def test_controller_hash_binds_python_and_probe_before_launch(self) -> None:
        launch = self.launch(RuntimeProbeMode.PRELOAD_DENIED)
        self.probe.write_text("raise SystemExit(0)\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.controller.run(launch, timeout_seconds=1)

    def test_controller_sanitizes_environment_and_redacts_runtime_path(self) -> None:
        old = os.environ.get("PHASE2A6_SECRET")
        os.environ["PHASE2A6_SECRET"] = "must-not-cross"
        try:
            result = self.controller.run(self.launch(RuntimeProbeMode.PRELOAD_DENIED), timeout_seconds=2)
        finally:
            if old is None:
                os.environ.pop("PHASE2A6_SECRET", None)
            else:
                os.environ["PHASE2A6_SECRET"] = old
        self.assertIsNone(result.controller_failure)
        self.assertNotIn(str(self.root), result.stdout)
        observation = RuntimeProbeObservation.from_process_output(
            RuntimeProbeMode.PRELOAD_DENIED,
            result.stdout,
            result.exit_code,
        )
        payload = dict(observation.payload)
        self.assertFalse(payload["secret_present"])
        self.assertEqual(payload["load_authority"], "DENIED")

    def test_controller_times_out_and_terminates_job(self) -> None:
        result = self.controller.run(self.launch(RuntimeProbeMode.PROCESS_HOLD), timeout_seconds=0.1)
        self.assertEqual(result.controller_failure, FailureCode.RUNNER_TIMEOUT)
        self.assertIsNotNone(result.exit_code)

    def test_controller_cancels_and_terminates_job(self) -> None:
        cancellation = threading.Event()
        cancellation.set()
        result = self.controller.run(
            self.launch(RuntimeProbeMode.PROCESS_HOLD),
            timeout_seconds=2,
            cancellation=cancellation,
        )
        self.assertEqual(result.controller_failure, FailureCode.RUNNER_CANCELLED)
        self.assertIsNotNone(result.exit_code)

    def test_observation_requires_one_json_object_and_matching_exit(self) -> None:
        with self.assertRaises(GenerationFailure):
            RuntimeProbeObservation.from_process_output(RuntimeProbeMode.CUDA, "not json", 0)
        with self.assertRaises(GenerationFailure):
            RuntimeProbeObservation.from_process_output(
                RuntimeProbeMode.CUDA,
                '{"mode":"cuda","status":"DEVICE_UNAVAILABLE"}',
                0,
            )


class StrictPreloadGateTests(unittest.TestCase):
    def qualification(self, **changes: bool) -> StrictPreloadQualification:
        values = {
            "runtime_identity_verified": True,
            "dependency_lock_verified": True,
            "gpu_verified": True,
            "ffmpeg_verified": True,
            "checkpoint_asset_declared": True,
            "checkpoint_asset_verified": True,
        }
        values.update(changes)
        return StrictPreloadQualification(**values)

    def test_runtime_identity_and_dependency_fail_closed(self) -> None:
        for field in ("runtime_identity_verified", "dependency_lock_verified", "ffmpeg_verified"):
            with self.subTest(field=field), self.assertRaises(GenerationFailure) as raised:
                self.qualification(**{field: False}).enforce()
            self.assertEqual(raised.exception.code, FailureCode.RUNTIME_NOT_READY)

    def test_cuda_unavailable_never_falls_back(self) -> None:
        with self.assertRaises(GenerationFailure) as raised:
            self.qualification(gpu_verified=False).enforce()
        self.assertEqual(raised.exception.code, FailureCode.DEVICE_UNAVAILABLE)

    def test_missing_checkpoint_stops_before_approval(self) -> None:
        with self.assertRaises(GenerationFailure) as raised:
            self.qualification(checkpoint_asset_declared=False, checkpoint_asset_verified=False).enforce()
        self.assertEqual(raised.exception.code, FailureCode.ASSET_MISSING)

    def test_verified_asset_still_stops_at_model_loading_gate(self) -> None:
        with self.assertRaises(GenerationFailure) as raised:
            self.qualification().enforce()
        self.assertEqual(raised.exception.code, FailureCode.MODEL_LOADING_BLOCKED)

    def test_phase2a6_cannot_construct_an_approved_gate(self) -> None:
        with self.assertRaises(GenerationFailure) as raised:
            StrictPreloadQualification(True, True, True, True, True, True, True, False, "denied")
        self.assertEqual(raised.exception.code, FailureCode.BUNDLE_NOT_APPROVED)


class CheckedInRuntimeEvidenceTests(unittest.TestCase):
    def test_exact_wheel_lock_has_one_hash_for_each_unique_artifact(self) -> None:
        lines = [line for line in EXACT_LOCK.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(lines), 122)
        self.assertEqual(len({line.split("==", 1)[0].casefold() for line in lines}), 122)
        self.assertTrue(all(re.fullmatch(r"[^=\s]+==\S+ --hash=sha256:[0-9a-f]{64}", line) for line in lines))

    def test_package_manifest_closes_all_122_official_sources(self) -> None:
        value = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(value["artifact_count"], 122)
        self.assertTrue(value["all_sources_verified"])
        self.assertEqual(len(value["artifacts"]), 122)
        self.assertTrue(all(re.fullmatch(r"[0-9A-F]{64}", item["sha256"]) for item in value["artifacts"]))
        websockets = next(item for item in value["artifacts"] if item["distribution"] == "websockets")
        self.assertTrue(websockets["built_locally"])
        self.assertEqual(websockets["source_sha256"], "EEF610B23933C54D5D921C92578AE5F89813438FDED840C2E9809D378DC765D3")

    def test_native_manifest_is_relative_complete_and_marks_cuda_payload(self) -> None:
        value = json.loads(NATIVE_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(value["artifact_count"], 537)
        self.assertEqual(value["cuda_artifact_count"], 26)
        self.assertTrue(value["bundled_native_inventory_complete"])
        self.assertTrue(value["os_runtime_components_external"])
        for item in value["artifacts"]:
            self.assertFalse(Path(item["relative_path"]).is_absolute())
            self.assertNotIn("..", Path(item["relative_path"]).parts)
            self.assertRegex(item["sha256"], r"^[0-9A-F]{64}$")

    def test_runtime_evidence_keeps_gate_denied_and_records_model_free_smoke(self) -> None:
        value = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        self.assertEqual(value["source"]["closure"], "closed")
        self.assertEqual(value["dependencies"]["closure"], "closed")
        self.assertEqual(value["gpu"]["runtime_probe"], "pass")
        self.assertEqual(value["gpu"]["hidden_cuda_probe"], "device_unavailable")
        self.assertEqual(value["smoke"]["preload_gate"], "model_loading_blocked")
        self.assertEqual(value["approval"], {
            "checkpoint_present_in_runtime": False,
            "checkpoint_loaded": False,
            "checkpoint_deserialized": False,
            "inference": False,
            "cuda_model_initialization": False,
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
        })

    def test_evidence_and_schema_have_identical_top_level_contract(self) -> None:
        value = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        schema = json.loads((ROOT / "schemas/runtime-smoke-evidence.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(set(value), set(schema["required"]))
        self.assertEqual(set(value), set(schema["properties"]))

    def test_probe_has_no_loader_download_inference_or_checkpoint_argument(self) -> None:
        source = PROBE.read_text(encoding="utf-8").lower()
        for forbidden in (
            "torch.load(",
            "safetensors.load",
            "onnxruntime.inferencesession(",
            "urlretrieve",
            "requests.get",
            "--model",
            "checkpoint_path",
        ):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("subprocess", source)

    def test_repository_contains_no_model_binary(self) -> None:
        suffixes = {".pth", ".pt", ".ckpt", ".safetensors", ".onnx", ".index"}
        excluded = {".git", ".venv", ".uv-cache", "__pycache__", "work"}
        found = [
            path
            for path in ROOT.rglob("*")
            if path.is_file() and path.suffix.lower() in suffixes and excluded.isdisjoint(path.parts)
        ]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
