"""Run unittest discovery once and require every native Windows case to pass."""
from pathlib import Path
import sys
import unittest


class CoverageResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed: set[str] = set()

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.add(test.id())


def main() -> int:
    if sys.argv[1:] != [sys.platform] or sys.platform not in {"win32", "linux"}:
        raise SystemExit("Expected the matrix platform to match this Python interpreter")
    manifest = Path(__file__).with_name("windows-required.txt")
    ids = manifest.read_text(encoding="utf-8").splitlines()
    required = set(ids)
    if len(ids) != 30 or len(required) != 30 or "" in required:
        raise SystemExit("Expected 30 distinct native Windows test IDs")

    suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=2, resultclass=CoverageResult).run(suite)
    missing = required - result.passed
    if sys.platform == "linux":
        # Catch removed or renamed native cases even where they cannot run.
        missing -= {test.id() for test, _ in result.skipped}
    else:
        print(f"Required native Windows tests passed: {len(required) - len(missing)}/{len(required)}")
    if missing:
        for name in sorted(missing):
            print(f"Unaccounted required test: {name}", file=sys.stderr)
        return 1
    return int(not result.testsRun or not result.wasSuccessful())


if __name__ == "__main__":
    sys.exit(main())
