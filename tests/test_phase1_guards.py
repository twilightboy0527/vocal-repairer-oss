from __future__ import annotations

import ast
import re
import subprocess
import unittest
from pathlib import Path

from tests.helpers import isolated_source_python


class PhaseOneBoundaryTests(unittest.TestCase):
    def test_product_has_no_model_or_network_dependencies(self) -> None:
        root = Path(__file__).parents[1]
        pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("dependencies = []", pyproject)
        source_paths = tuple((root / "src").rglob("*.py"))
        forbidden_imports = ["torch", "faiss", "requests", "httpx", "huggingface_hub"]
        for path in source_paths:
            source = path.read_text(encoding="utf-8")
            isolated_worker = path.relative_to(root).as_posix() == "src/vocal_repairer/adapters/vevo2_fm_worker.py"
            for name in forbidden_imports:
                if name == "torch" and isolated_worker:
                    tree = ast.parse(source)
                    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
                    imports = [node for node in ast.walk(tree) if isinstance(node, ast.Import)
                               and any(alias.name == "torch" for alias in node.names)]
                    self.assertEqual(len(imports), 1)
                    self.assertIn(imports[0], list(ast.walk(main)))
                    self.assertFalse(any(isinstance(node, ast.ImportFrom) and node.module
                                         and node.module.split(".")[0] == "torch" for node in ast.walk(tree)))
                    continue  # Only the explicit isolated worker's lazy main import is permitted.
                self.assertIsNone(re.search(rf"^\s*(?:from|import)\s+{re.escape(name)}\b", source, re.MULTILINE), path)
        subprocess_importers = {
            path.relative_to(root).as_posix()
            for path in source_paths
            if re.search(
                r"^\s*(?:from|import)\s+subprocess\b",
                path.read_text(encoding="utf-8"),
                re.MULTILINE,
            )
        }
        self.assertEqual(
            subprocess_importers,
            {"src/vocal_repairer/generation/process_control.py"},
        )

    def test_application_and_worker_imports_do_not_load_model_runtimes(self) -> None:
        probe = subprocess.run(isolated_source_python(
            "import vocal_repairer.server, vocal_repairer.project_store; "
            "import vocal_repairer.adapters.vevo2_fm, vocal_repairer.adapters.vevo2_fm_worker; "
            "assert not {'torch', 'faiss', 'onnxruntime', 'numpy', 'soundfile', 'scipy'} & set(sys.modules); "
            "print('MODEL_RUNTIME_NOT_LOADED')"),
            capture_output=True, text=True, timeout=5, check=False)
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), "MODEL_RUNTIME_NOT_LOADED")

    def test_no_engine_implementation_is_present(self) -> None:
        root = Path(__file__).parents[1] / "src" / "vocal_repairer"
        file_names = {path.name.lower() for path in root.rglob("*.py")}
        self.assertNotIn("rvc.py", file_names)
        self.assertNotIn("applio.py", file_names)
        self.assertNotIn("seed_vc.py", file_names)


if __name__ == "__main__":
    unittest.main()
