from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from typing import BinaryIO

from ..domain import utc_now
from .contracts import FailureCode
from .runtime_preload import RuntimeProbeLaunch


MAX_LOG_BYTES = 64 * 1024
POLL_SECONDS = 0.01
TERMINATION_GRACE_SECONDS = 0.25
_HANDLE_INHERITANCE_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ProcessResult:
    exit_code: int | None
    started_at: str
    finished_at: str
    elapsed_milliseconds: int
    stdout: str
    stderr: str
    controller_failure: FailureCode | None
    ready_observed: bool
    process_id: int | None = None


class _BoundedLog:
    def __init__(self, limit: int = MAX_LOG_BYTES) -> None:
        self.limit = limit
        self.buffer = bytearray()
        self.truncated = False

    def drain(self, stream: BinaryIO) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    return
                remaining = self.limit - len(self.buffer)
                if remaining > 0:
                    self.buffer.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    self.truncated = True
        finally:
            stream.close()

    def text(self, job_directory: Path, *additional_paths: Path) -> str:
        value = self.buffer.decode("utf-8", errors="replace")
        for path in (job_directory, *additional_paths):
            literal = str(path)
            value = value.replace(literal.replace("\\", "\\\\"), "<runtime>")
            value = value.replace(literal, "<runtime>")
        value = re.sub(r"(?i)\b(token|password|secret|api[_-]?key)\s*[=:]\s*\S+", r"\1=<redacted>", value)
        value = re.sub(r"(?i)\b[A-Z]:\\[^\r\n\t ]+", "<absolute-path>", value)
        if self.truncated:
            value += "\n<log-truncated>\n"
        return value


class _WindowsJob:
    def __init__(self) -> None:
        self.handle = None

    def assign(self, process: subprocess.Popen[bytes]) -> None:
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        information = ExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = 0x00002000
        if not kernel32.SetInformationJobObject(handle, 9, ctypes.byref(information), ctypes.sizeof(information)):
            error = ctypes.get_last_error()
            close_error = None
            if not kernel32.CloseHandle(handle):
                close_error = ctypes.get_last_error()
            exception = OSError(error, "SetInformationJobObject failed")
            if close_error is not None:
                exception.add_note(f"CloseHandle also failed with Windows error {close_error}")
            raise exception
        if not kernel32.AssignProcessToJobObject(handle, wintypes.HANDLE(process._handle)):
            error = ctypes.get_last_error()
            close_error = None
            if not kernel32.CloseHandle(handle):
                close_error = ctypes.get_last_error()
            exception = OSError(error, "AssignProcessToJobObject failed")
            if close_error is not None:
                exception.add_note(f"CloseHandle also failed with Windows error {close_error}")
            raise exception
        self.handle = handle

    def terminate(self, exit_code: int = 1) -> None:
        if os.name != "nt" or self.handle is None:
            return
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        kernel32.TerminateJobObject.restype = wintypes.BOOL
        if not kernel32.TerminateJobObject(self.handle, exit_code):
            raise OSError(ctypes.get_last_error(), "TerminateJobObject failed")

    def close(self) -> bool:
        if os.name != "nt" or self.handle is None:
            return True
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        if not kernel32.CloseHandle(self.handle):
            return False
        self.handle = None
        return True


def _sanitized_environment() -> dict[str, str]:
    retained = {
        name: value
        for name, value in os.environ.items()
        if name.upper() in {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP"}
    }
    retained.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PIP_NO_INDEX": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "NO_PROXY": "*",
        }
    )
    return retained


def _create_signal(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _terminate_process_tree(process: subprocess.Popen[bytes], windows_job: _WindowsJob) -> bool:
    try:
        if os.name == "nt":
            windows_job.terminate(70)
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        if process.poll() is None:
            return False
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
            process.wait(timeout=TERMINATION_GRACE_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            return False
    return process.poll() is not None


def _resume_windows_process(process: subprocess.Popen[bytes]) -> None:
    """Resume a process created suspended after its Job Object is assigned."""

    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    native_process = getattr(process, "_handle", None)
    if not isinstance(native_process, int) or native_process <= 0:
        raise OSError("created process handle is unavailable")
    resume = ctypes.WinDLL("ntdll", use_last_error=True).NtResumeProcess
    resume.argtypes = (wintypes.HANDLE,)
    resume.restype = ctypes.c_long
    status = int(resume(wintypes.HANDLE(native_process)))
    if status < 0:
        raise OSError(status, "NtResumeProcess failed")


class WorkerProcessController:
    def run(
        self,
        job_directory: Path,
        *,
        execution_envelope_sha256: str,
        timeout_seconds: float,
        cancellation: threading.Event | None = None,
    ) -> ProcessResult:
        started_at = utc_now()
        started = time.monotonic()
        deadline = started + timeout_seconds
        stdout_log = _BoundedLog()
        stderr_log = _BoundedLog()
        windows_job = _WindowsJob()
        creation_flags = 0
        if os.name == "nt":
            # Start suspended so the process cannot spawn an uncontained child in
            # the interval between CreateProcess and Job Object assignment.
            creation_flags = (
                subprocess.CREATE_NO_WINDOW
                | subprocess.CREATE_NEW_PROCESS_GROUP
                | 0x00000004  # CREATE_SUSPENDED
            )
        command = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "vocal_repairer.generation.worker",
            str(job_directory),
            execution_envelope_sha256,
        ]
        process = subprocess.Popen(
            command,
            cwd=job_directory,
            env=_sanitized_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            creationflags=creation_flags,
            start_new_session=os.name != "nt",
        )
        assert process.stdout is not None and process.stderr is not None
        stdout_thread = threading.Thread(target=stdout_log.drain, args=(process.stdout,), daemon=True)
        stderr_thread = threading.Thread(target=stderr_log.drain, args=(process.stderr,), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        controller_failure: FailureCode | None = None
        ready_observed = False
        try:
            try:
                windows_job.assign(process)
                _resume_windows_process(process)
            except OSError:
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
                _terminate_process_tree(process, windows_job)
            if controller_failure is None:
                ready_path = job_directory / "control" / "ready.signal"
                while process.poll() is None and time.monotonic() < deadline:
                    if cancellation is not None and cancellation.is_set():
                        controller_failure = FailureCode.RUNNER_CANCELLED
                        _create_signal(job_directory / "control" / "cancel.signal", b"cancel\n")
                        break
                    if ready_path.is_file():
                        ready_observed = True
                        _create_signal(job_directory / "control" / "start.signal", b"start\n")
                        break
                    time.sleep(POLL_SECONDS)
                if process.poll() is None and not ready_observed and controller_failure is None:
                    controller_failure = FailureCode.RUNNER_TIMEOUT
                while process.poll() is None and controller_failure is None:
                    now = time.monotonic()
                    if cancellation is not None and cancellation.is_set():
                        controller_failure = FailureCode.RUNNER_CANCELLED
                        try:
                            _create_signal(job_directory / "control" / "cancel.signal", b"cancel\n")
                        except FileExistsError:
                            pass
                    elif now >= deadline:
                        controller_failure = FailureCode.RUNNER_TIMEOUT
                    else:
                        time.sleep(POLL_SECONDS)
                if controller_failure is not None and process.poll() is None:
                    if not _terminate_process_tree(process, windows_job):
                        controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            if process.poll() is None:
                process.wait(timeout=TERMINATION_GRACE_SECONDS)
        finally:
            if process.poll() is None:
                if not _terminate_process_tree(process, windows_job):
                    controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            if not windows_job.close():
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)
        elapsed = int((time.monotonic() - started) * 1000)
        return ProcessResult(
            exit_code=process.poll(),
            started_at=started_at,
            finished_at=utc_now(),
            elapsed_milliseconds=max(0, elapsed),
            stdout=stdout_log.text(job_directory),
            stderr=stderr_log.text(job_directory),
            controller_failure=controller_failure,
            ready_observed=ready_observed,
        )


def _verified_runtime_file(root: Path, relative_path: str, expected_sha256: str) -> Path:
    try:
        resolved_root = root.resolve(strict=True)
        unresolved = resolved_root / Path(relative_path)
        metadata = unresolved.lstat()
        if unresolved.is_symlink() or bool(
            getattr(metadata, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise ValueError("runtime probe file cannot be a reparse point")
        candidate = unresolved.resolve(strict=True)
        candidate.relative_to(resolved_root)
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError("runtime probe file is missing or outside the runtime root") from exc
    if not candidate.is_file() or getattr(metadata, "st_nlink", 1) != 1:
        raise ValueError("runtime probe file must be a non-link regular file")
    digest = sha256()
    with candidate.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest().upper() != expected_sha256:
        raise ValueError("runtime probe file hash mismatch")
    return candidate


class RuntimeProbeProcessController:
    """Launch only the hash-bound, model-free runtime qualification probe."""

    def run(
        self,
        launch: RuntimeProbeLaunch,
        *,
        timeout_seconds: float,
        cancellation: threading.Event | None = None,
    ) -> ProcessResult:
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("runtime probe timeout must be positive")
        runtime_root = launch.runtime_root.resolve(strict=True)
        work_directory = launch.work_directory
        work_directory.mkdir(parents=True, exist_ok=True)
        resolved_work = work_directory.resolve(strict=True)
        resolved_work.relative_to(runtime_root)
        temp_directory = resolved_work / "temp"
        temp_directory.mkdir(exist_ok=True)
        python = _verified_runtime_file(runtime_root, launch.python_relative_path, launch.python_sha256)
        probe = _verified_runtime_file(runtime_root, launch.probe_relative_path, launch.probe_sha256)

        environment = _sanitized_environment()
        system_root = environment.get("SYSTEMROOT", environment.get("WINDIR", ""))
        runtime_tools = runtime_root / "tools"
        path_parts = [str(runtime_tools)] if runtime_tools.is_dir() else []
        if system_root:
            path_parts.append(str(Path(system_root) / "System32"))
        environment.update(
            {
                "PATH": os.pathsep.join(path_parts),
                "TEMP": str(temp_directory),
                "TMP": str(temp_directory),
                "VOCAL_REPAIRER_CHECKPOINT_LOADING_PERMITTED": "0",
                "VOCAL_REPAIRER_PRODUCTION_APPROVED": "0",
                "VOCAL_REPAIRER_LOAD_AUTHORITY": "DENIED",
            }
        )
        if launch.hide_cuda:
            environment["CUDA_VISIBLE_DEVICES"] = "-1"

        started_at = utc_now()
        started = time.monotonic()
        deadline = started + float(timeout_seconds)
        stdout_log = _BoundedLog()
        stderr_log = _BoundedLog()
        windows_job = _WindowsJob()
        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        process = subprocess.Popen(
            [str(python), "-I", "-B", str(probe), launch.mode.value],
            cwd=resolved_work,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
            creationflags=creation_flags,
            start_new_session=os.name != "nt",
        )
        assert process.stdout is not None and process.stderr is not None
        stdout_thread = threading.Thread(target=stdout_log.drain, args=(process.stdout,), daemon=True)
        stderr_thread = threading.Thread(target=stderr_log.drain, args=(process.stderr,), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        controller_failure: FailureCode | None = None
        try:
            try:
                windows_job.assign(process)
            except OSError:
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            while process.poll() is None and controller_failure is None:
                if cancellation is not None and cancellation.is_set():
                    controller_failure = FailureCode.RUNNER_CANCELLED
                elif time.monotonic() >= deadline:
                    controller_failure = FailureCode.RUNNER_TIMEOUT
                else:
                    time.sleep(POLL_SECONDS)
            if controller_failure is not None and process.poll() is None:
                if not _terminate_process_tree(process, windows_job):
                    controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            if process.poll() is None:
                process.wait(timeout=TERMINATION_GRACE_SECONDS)
        finally:
            if process.poll() is None and not _terminate_process_tree(process, windows_job):
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            if not windows_job.close():
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)
        elapsed = int((time.monotonic() - started) * 1000)
        return ProcessResult(
            exit_code=process.poll(),
            started_at=started_at,
            finished_at=utc_now(),
            elapsed_milliseconds=max(0, elapsed),
            stdout=stdout_log.text(resolved_work, runtime_root),
            stderr=stderr_log.text(resolved_work, runtime_root),
            controller_failure=controller_failure,
            ready_observed=False,
            process_id=process.pid,
        )


class ManagedSubprocessController:
    """Run one explicitly selected executable under the existing bounded process controls.

    This controller deliberately does not claim OS network containment.  Callers must
    record ``PARTIAL_BLOCKED`` and the Phase 2-A.10 network blocker in their evidence.
    Optional inherited handles are allowlisted only for the model-free secure fake
    consumer; no pathname-based model handoff is provided here.
    """

    def run(
        self,
        command: tuple[str, ...],
        *,
        work_directory: Path,
        environment: dict[str, str],
        timeout_seconds: float,
        cancellation: threading.Event | None = None,
        inherited_handles: tuple[int, ...] = (),
        redacted_paths: tuple[Path, ...] = (),
    ) -> ProcessResult:
        if (
            not isinstance(command, tuple)
            or not command
            or any(not isinstance(item, str) or not item for item in command)
        ):
            raise ValueError("managed process command must be a non-empty tuple of strings")
        executable = Path(command[0])
        if not executable.is_absolute():
            raise ValueError("managed process executable must be an explicit absolute path")
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or timeout_seconds <= 0
        ):
            raise ValueError("managed process timeout must be positive")
        resolved_work = work_directory.resolve(strict=True)
        if not resolved_work.is_dir():
            raise ValueError("managed process work directory must be a directory")
        if not isinstance(environment, dict) or any(
            not isinstance(name, str) or not isinstance(value, str)
            for name, value in environment.items()
        ):
            raise ValueError("managed process environment must contain strings")
        if any(not isinstance(handle, int) or isinstance(handle, bool) or handle < 0 for handle in inherited_handles):
            raise ValueError("managed process inherited handle list is invalid")

        started_at = utc_now()
        started = time.monotonic()
        deadline = started + float(timeout_seconds)
        stdout_log = _BoundedLog()
        stderr_log = _BoundedLog()
        windows_job = _WindowsJob()
        creation_flags = 0
        startupinfo = None
        popen_options: dict[str, object] = {}
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            if inherited_handles:
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.lpAttributeList = {"handle_list": list(inherited_handles)}
        elif inherited_handles:
            popen_options["pass_fds"] = inherited_handles

        process: subprocess.Popen[bytes] | None = None
        inheritance_lock = _HANDLE_INHERITANCE_LOCK if os.name == "nt" and inherited_handles else None
        if inheritance_lock is not None:
            inheritance_lock.acquire()
        try:
            if os.name == "nt":
                for handle in inherited_handles:
                    os.set_handle_inheritable(handle, True)
            try:
                process = subprocess.Popen(
                    list(command),
                    cwd=resolved_work,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=False,
                    close_fds=True,
                    creationflags=creation_flags,
                    startupinfo=startupinfo,
                    start_new_session=os.name != "nt",
                    **popen_options,
                )
            finally:
                if os.name == "nt":
                    for handle in inherited_handles:
                        os.set_handle_inheritable(handle, False)
        finally:
            if inheritance_lock is not None:
                inheritance_lock.release()

        assert process is not None and process.stdout is not None and process.stderr is not None
        stdout_thread = threading.Thread(target=stdout_log.drain, args=(process.stdout,), daemon=True)
        stderr_thread = threading.Thread(target=stderr_log.drain, args=(process.stderr,), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        controller_failure: FailureCode | None = None
        try:
            try:
                windows_job.assign(process)
            except OSError:
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            while process.poll() is None and controller_failure is None:
                if cancellation is not None and cancellation.is_set():
                    controller_failure = FailureCode.RUNNER_CANCELLED
                elif time.monotonic() >= deadline:
                    controller_failure = FailureCode.RUNNER_TIMEOUT
                else:
                    time.sleep(POLL_SECONDS)
            if controller_failure is not None and process.poll() is None:
                if not _terminate_process_tree(process, windows_job):
                    controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            if process.poll() is None:
                process.wait(timeout=TERMINATION_GRACE_SECONDS)
        finally:
            if process.poll() is None and not _terminate_process_tree(process, windows_job):
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            if not windows_job.close():
                controller_failure = FailureCode.RUNNER_TERMINATION_FAILED
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)
        elapsed = int((time.monotonic() - started) * 1000)
        return ProcessResult(
            exit_code=process.poll(),
            started_at=started_at,
            finished_at=utc_now(),
            elapsed_milliseconds=max(0, elapsed),
            stdout=stdout_log.text(resolved_work, *redacted_paths),
            stderr=stderr_log.text(resolved_work, *redacted_paths),
            controller_failure=controller_failure,
            ready_observed=False,
            process_id=process.pid,
        )
