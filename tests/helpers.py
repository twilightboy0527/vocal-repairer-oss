from __future__ import annotations

from array import array
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from vocal_repairer.audio import PCM16Audio, encode_pcm16_wav, sine_fixture


def isolated_source_python(code: str) -> list[str]:
    """Expose only this checkout's src to an otherwise isolated test Python.

    No install, inherited PYTHONPATH or production launch-policy change.
    """
    source = str(Path(__file__).resolve().parents[1] / "src")
    return [sys.executable, "-I", "-B", "-c",
            f"import sys; sys.path.insert(0, {source!r}); {code}"]


@contextmanager
def source_tree_worker_imports():
    """Run the real fake-worker controller from an uninstalled src checkout.

    Keep its sanitized environment, Job Object, timeouts and audit guard. Only
    resolve the fixed worker module; all other child commands pass unchanged.
    Scope one patch to a test (including its concurrent worker threads).
    """
    popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if (isinstance(command, list) and len(command) >= 5
                and command[:5] == [sys.executable, "-I", "-B", "-m",
                                    "vocal_repairer.generation.worker"]):
            command = isolated_source_python(
                "import runpy; runpy.run_module('vocal_repairer.generation.worker', "
                "run_name='__main__', alter_sys=True)") + command[5:]
        return popen(command, *args, **kwargs)

    with patch("vocal_repairer.generation.process_control.subprocess.Popen", side_effect=launch):
        yield


def wav_fixture(
    *,
    sample_rate: int = 48_000,
    seconds: float = 0.2,
    frequency_hz: float = 220.0,
    channels: int = 1,
    amplitude: int = 10_000,
) -> bytes:
    return encode_pcm16_wav(
        sine_fixture(
            sample_rate=sample_rate,
            seconds=seconds,
            frequency_hz=frequency_hz,
            channels=channels,
            amplitude=amplitude,
        )
    )


def constant_audio(sample_rate: int, frames: int, value: int) -> PCM16Audio:
    return PCM16Audio(sample_rate, 1, array("h", [value] * frames))

