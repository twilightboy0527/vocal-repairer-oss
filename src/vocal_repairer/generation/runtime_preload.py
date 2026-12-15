from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
import re

from .contracts import (
    FailureCode,
    GenerationFailure,
    RunnerStage,
    strict_json_loads,
)


_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_RELATIVE_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,511}$")


class RuntimeProbeMode(StrEnum):
    CUDA = "cuda"
    DEPENDENCY_IMPORT = "dependency_import"
    PRELOAD_DENIED = "preload_denied"
    NETWORK_DENIED = "network_denied"
    PROCESS_HOLD = "process_hold"


@dataclass(frozen=True, slots=True)
class RuntimeProbeLaunch:
    runtime_root: Path
    work_directory: Path
    python_relative_path: str
    python_sha256: str
    probe_relative_path: str
    probe_sha256: str
    mode: RuntimeProbeMode
    hide_cuda: bool = False

    def __post_init__(self) -> None:
        root = self.runtime_root
        work = self.work_directory
        if not isinstance(root, Path) or not root.is_absolute():
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime root must be absolute")
        if not isinstance(work, Path) or not work.is_absolute():
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime work directory must be absolute")
        try:
            work.relative_to(root)
        except ValueError as exc:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime work directory escapes its root") from exc
        for value, field, suffix in (
            (self.python_relative_path, "runtime Python path", ".exe"),
            (self.probe_relative_path, "runtime probe path", ".py"),
        ):
            relative = Path(value)
            if (
                not isinstance(value, str)
                or not _RELATIVE_FILE.fullmatch(value)
                or relative.is_absolute()
                or ".." in relative.parts
                or "\\" in value
                or not value.lower().endswith(suffix)
            ):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} is invalid")
        for value, field in (
            (self.python_sha256, "runtime Python hash"),
            (self.probe_sha256, "runtime probe hash"),
        ):
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be uppercase SHA-256")
        if not isinstance(self.mode, RuntimeProbeMode) or not isinstance(self.hide_cuda, bool):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "runtime probe policy is invalid")
        if self.hide_cuda and self.mode != RuntimeProbeMode.CUDA:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "CUDA may only be hidden for the CUDA fail-closed probe")


@dataclass(frozen=True, slots=True)
class RuntimeProbeObservation:
    mode: RuntimeProbeMode
    status: str
    payload: tuple[tuple[str, object], ...]
    exit_code: int

    @classmethod
    def from_process_output(
        cls,
        mode: RuntimeProbeMode,
        stdout: str,
        exit_code: int | None,
    ) -> "RuntimeProbeObservation":
        if exit_code is None:
            raise GenerationFailure(
                FailureCode.RUNNER_CRASH,
                "runtime probe did not report an exit code",
                stage=RunnerStage.PROCESS,
            )
        lines = [line for line in stdout.splitlines() if line.strip()]
        if len(lines) != 1:
            raise GenerationFailure(
                FailureCode.WORKER_PROTOCOL_ERROR,
                "runtime probe must emit exactly one JSON object",
                stage=RunnerStage.PROCESS,
            )
        value = strict_json_loads(lines[0], field="runtime probe output")
        if not isinstance(value, dict) or value.get("mode") != mode.value or not isinstance(value.get("status"), str):
            raise GenerationFailure(
                FailureCode.WORKER_PROTOCOL_ERROR,
                "runtime probe output has an invalid identity",
                stage=RunnerStage.PROCESS,
            )
        expected_exit = {
            "PASS": 0,
            "NETWORK_DENIED": 0,
            "MODEL_LOADING_BLOCKED": 43,
            "DEVICE_UNAVAILABLE": 42,
        }.get(value["status"])
        if expected_exit is None or exit_code != expected_exit:
            raise GenerationFailure(
                FailureCode.WORKER_PROTOCOL_ERROR,
                "runtime probe status and exit code disagree",
                stage=RunnerStage.PROCESS,
            )
        return cls(
            mode=mode,
            status=value["status"],
            payload=tuple(sorted(value.items())),
            exit_code=exit_code,
        )


@dataclass(frozen=True, slots=True)
class StrictPreloadQualification:
    runtime_identity_verified: bool
    dependency_lock_verified: bool
    gpu_verified: bool
    ffmpeg_verified: bool
    checkpoint_asset_declared: bool
    checkpoint_asset_verified: bool
    checkpoint_loading_permitted: bool = False
    production_approved: bool = False
    load_authority: str = "denied"

    def __post_init__(self) -> None:
        flags = (
            self.runtime_identity_verified,
            self.dependency_lock_verified,
            self.gpu_verified,
            self.ffmpeg_verified,
            self.checkpoint_asset_declared,
            self.checkpoint_asset_verified,
            self.checkpoint_loading_permitted,
            self.production_approved,
        )
        if any(not isinstance(flag, bool) for flag in flags):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "preload qualification flags must be boolean")
        if self.checkpoint_loading_permitted or self.production_approved or self.load_authority != "denied":
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "Phase 2-A.6 cannot grant model loading or production authority",
            )

    def enforce(self) -> None:
        if not self.runtime_identity_verified or not self.dependency_lock_verified or not self.ffmpeg_verified:
            raise GenerationFailure(
                FailureCode.RUNTIME_NOT_READY,
                "isolated runtime identity is incomplete",
                stage=RunnerStage.PREFLIGHT,
            )
        if not self.gpu_verified:
            raise GenerationFailure(
                FailureCode.DEVICE_UNAVAILABLE,
                "requested CUDA device is unavailable; fallback is forbidden",
                stage=RunnerStage.PREFLIGHT,
            )
        if not self.checkpoint_asset_declared or not self.checkpoint_asset_verified:
            raise GenerationFailure(
                FailureCode.ASSET_MISSING,
                "checkpoint is absent or unverified",
                stage=RunnerStage.PREFLIGHT,
            )
        raise GenerationFailure(
            FailureCode.MODEL_LOADING_BLOCKED,
            "checkpoint loading remains denied after successful preload qualification",
            stage=RunnerStage.EXECUTE,
        )
