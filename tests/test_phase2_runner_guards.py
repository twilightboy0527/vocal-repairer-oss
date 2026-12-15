from __future__ import annotations

import ast
import re
import subprocess
import sys
import unittest
from pathlib import Path

from vocal_repairer.generation import DevicePolicy, FailureCode, GenerationFailure
from vocal_repairer.generation.runners import StrictRvcPreflightRunner
from tests.helpers import isolated_source_python


class Phase2RunnerGuardTests(unittest.TestCase):
    @property
    def root(self) -> Path:
        return Path(__file__).parents[1]

    def _generation_sources(self) -> dict[Path, str]:
        root = self.root / "src" / "vocal_repairer" / "generation"
        return {path: path.read_text(encoding="utf-8") for path in root.glob("*.py")}

    def test_generation_runtime_has_no_download_or_network_client_dependency(self) -> None:
        self.assertIn("dependencies = []", (self.root / "pyproject.toml").read_text(encoding="utf-8"))
        forbidden_roots = {"requests", "httpx", "urllib", "huggingface_hub", "boto3"}
        for path, source in self._generation_sources().items():
            tree = ast.parse(source, filename=str(path))
            imported = {
                alias.name.split(".", 1)[0]
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            }
            imported.update(
                node.module.split(".", 1)[0]
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module
            )
            self.assertTrue(forbidden_roots.isdisjoint(imported), path)
            self.assertIsNone(re.search(r"https?://", source), path)

    def test_device_contract_has_no_cpu_directml_or_other_fallback(self) -> None:
        policy = DevicePolicy("cuda:0")
        self.assertFalse(policy.allow_fallback)
        self.assertEqual(policy.fallback_devices, ())
        for device in ("cpu", "directml", "cuda", "mps"):
            with self.subTest(device=device), self.assertRaises(GenerationFailure):
                DevicePolicy(device)
        strict_source = (self.root / "src/vocal_repairer/generation/runners.py").read_text(encoding="utf-8").lower()
        self.assertNotIn("directml", strict_source)

    def test_strict_execute_is_blocked_before_any_checkpoint_loader(self) -> None:
        with self.assertRaises(GenerationFailure) as raised:
            StrictRvcPreflightRunner().execute(None)  # type: ignore[arg-type]
        self.assertEqual(raised.exception.code, FailureCode.MODEL_LOADING_BLOCKED)
        source = "\n".join(self._generation_sources().values())
        for forbidden_call in ("torch.load(", "safetensors.load", "onnxruntime.inferencesession("):
            self.assertNotIn(forbidden_call, source.lower())

    def test_no_applio_rvc_engine_import_or_model_asset_is_in_repository(self) -> None:
        forbidden_imports = {"applio", "torch", "faiss", "onnxruntime", "infer"}
        for path in (self.root / "src").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            roots = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots.update(alias.name.split(".", 1)[0].lower() for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots.add(node.module.split(".", 1)[0].lower())
            # Phase 1 app and RVC/fake runners remain model-free. Vevo2's
            # separately invoked worker alone has a lazy torch import, also
            # covered by the application-import guard in test_phase1_guards.
            allowed = {"torch"} if path.relative_to(self.root).as_posix() == "src/vocal_repairer/adapters/vevo2_fm_worker.py" else set()
            self.assertTrue((forbidden_imports - allowed).isdisjoint(roots), path)
        model_suffixes = {".pth", ".pt", ".ckpt", ".safetensors", ".onnx", ".index"}
        excluded_parts = {".git", ".venv", ".uv-cache", "__pycache__", "work"}
        discovered = [
            path
            for path in self.root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in model_suffixes
            and excluded_parts.isdisjoint(path.parts)
        ]
        self.assertEqual(discovered, [])

    def test_fake_runner_module_has_no_network_or_child_process_api(self) -> None:
        path = self.root / "src/vocal_repairer/generation/runners.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".", 1)[0])
        self.assertTrue({"socket", "subprocess", "urllib", "requests", "httpx"}.isdisjoint(imported))
        probe = subprocess.run(
            isolated_source_python(
                "from vocal_repairer.generation.worker import _install_phase2a4_audit_guard;"
                "_install_phase2a4_audit_guard();"
                "import socket;socket.socket()"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            check=False,
        )
        self.assertNotEqual(probe.returncode, 0)
        self.assertIn(b"denies network", probe.stderr)
        bootstrap = subprocess.run(
            isolated_source_python(
                "import vocal_repairer.generation.worker;"
                "print('vocal_repairer.project_store' in sys.modules);"
                "print('subprocess' in sys.modules)"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(bootstrap.returncode, 0)
        self.assertEqual(bootstrap.stdout.splitlines(), [b"False", b"False"])

    def test_source_checkout_probe_still_ignores_environment_and_user_site(self) -> None:
        command = isolated_source_python(
            "assert sys.flags.isolated == 1; assert sys.flags.ignore_environment == 1; "
            "assert sys.flags.no_user_site == 1; print('ISOLATION_RETAINED')")
        self.assertEqual(command[:3], [sys.executable, "-I", "-B"])
        probe = subprocess.run(command, capture_output=True, timeout=5, check=False)
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), b"ISOLATION_RETAINED")


if __name__ == "__main__":
    unittest.main()
