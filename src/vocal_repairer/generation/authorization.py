"""Single-use, hash-bound pre-load authorization without any model loading."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

from .contracts import FailureCode, GenerationFailure, RunnerStage


_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_JOB = re.compile(r"^job_[0-9a-f]{32}$")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class _AuthorizationPolicy(Protocol):
    approved_root: Path

    @property
    def authorization_relative_path(self) -> str: ...

    @property
    def authorization_sha256(self) -> str: ...

    def binding_dict(self) -> dict[str, str]: ...


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise GenerationFailure(FailureCode.INVALID_REQUEST, f"{field} must be uppercase SHA-256")


def _validate_portable_relative_path(value: str, *, suffix: str | None) -> None:
    if not isinstance(value, str) or not value:
        raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset path must be a non-empty string")
    relative = Path(value)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or "\\" in value
        or ":" in value
        or (suffix is not None and relative.suffix.lower() != suffix)
    ):
        qualifier = f" {suffix}" if suffix is not None else ""
        raise GenerationFailure(
            FailureCode.INVALID_REQUEST,
            f"asset path must be a portable bundle-relative{qualifier} path",
        )
    for part in relative.parts:
        stem = part.split(".", 1)[0].upper()
        if (
            part in {"", "."}
            or part.rstrip(" .") != part
            or stem in _WINDOWS_RESERVED
            or any(ord(character) < 32 for character in part)
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "asset path uses a forbidden Windows alias")


def _is_reparse(path: Path, metadata: os.stat_result) -> bool:
    return path.is_symlink() or bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest().upper()


def _hash_handle(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    handle.seek(0)
    while block := handle.read(1024 * 1024):
        digest.update(block)
    handle.seek(0)
    return digest.hexdigest().upper()


def _open_read_locked(path: Path) -> BinaryIO:
    """Open a read handle; Windows denies concurrent write/delete until close."""

    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        handle = create_file(
            str(path),
            0x80000000,  # GENERIC_READ
            0x00000001,  # FILE_SHARE_READ; deny write/delete while lease is alive
            None,
            3,  # OPEN_EXISTING
            0x08000000,  # FILE_FLAG_SEQUENTIAL_SCAN
            None,
        )
        invalid = ctypes.c_void_p(-1).value
        if handle == invalid:
            raise OSError(ctypes.get_last_error(), "CreateFileW failed")
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except Exception:
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)
            raise
        return os.fdopen(descriptor, "rb")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    return os.fdopen(descriptor, "rb")


@dataclass(frozen=True, slots=True)
class NativeFileObjectIdentity:
    """Stable Win32 object identity for one already-open file handle."""

    volume_serial_number: int
    file_id_128_hex: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.volume_serial_number, int)
            or isinstance(self.volume_serial_number, bool)
            or self.volume_serial_number < 0
            or not isinstance(self.file_id_128_hex, str)
            or not re.fullmatch(r"[0-9A-F]{32}", self.file_id_128_hex)
        ):
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "native file object identity is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "volume_serial_number": self.volume_serial_number,
            "file_id_128_hex": self.file_id_128_hex,
        }


def _win32_native_identity_from_handle(native_handle: int) -> NativeFileObjectIdentity:
    if sys.platform != "win32":
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            "native FILE_ID_INFO authorization is unavailable on this platform",
            stage=RunnerStage.PREFLIGHT,
        )
    import ctypes
    from ctypes import wintypes

    class _FILE_ID_128(ctypes.Structure):
        _fields_ = (("identifier", ctypes.c_ubyte * 16),)

    class _FILE_ID_INFO(ctypes.Structure):
        _fields_ = (
            ("volume_serial_number", ctypes.c_ulonglong),
            ("file_id", _FILE_ID_128),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        query = kernel32.GetFileInformationByHandleEx
    except AttributeError as exc:
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            "GetFileInformationByHandleEx is unavailable",
            stage=RunnerStage.PREFLIGHT,
        ) from exc
    query.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    query.restype = wintypes.BOOL
    info = _FILE_ID_INFO()
    if not query(native_handle, 18, ctypes.byref(info), ctypes.sizeof(info)):  # FileIdInfo
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            f"FILE_ID_INFO query failed with Win32 error {ctypes.get_last_error()}",
            stage=RunnerStage.PREFLIGHT,
        )
    return NativeFileObjectIdentity(
        int(info.volume_serial_number),
        bytes(info.file_id.identifier).hex().upper(),
    )


def _native_identity_from_binary_handle(handle: BinaryIO) -> NativeFileObjectIdentity:
    if sys.platform != "win32":
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            "native same-handle authorization is Windows-only",
            stage=RunnerStage.PREFLIGHT,
        )
    import msvcrt

    return _win32_native_identity_from_handle(msvcrt.get_osfhandle(handle.fileno()))


def open_win32_no_redirect_read_handle(path: Path) -> tuple[BinaryIO, NativeFileObjectIdentity]:
    """Open once with CreateFile3 redirect denial and retain that exact object."""

    if sys.platform != "win32":
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            "CreateFile3 same-handle authorization is unavailable on this platform",
            stage=RunnerStage.PREFLIGHT,
        )
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _CREATEFILE3_EXTENDED_PARAMETERS(ctypes.Structure):
        _fields_ = (
            ("dwSize", wintypes.DWORD),
            ("dwFileAttributes", wintypes.DWORD),
            ("dwFileFlags", wintypes.DWORD),
            ("dwSecurityQosFlags", wintypes.DWORD),
            ("lpSecurityAttributes", wintypes.LPVOID),
            ("hTemplateFile", wintypes.HANDLE),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        create_file = kernel32.CreateFile3
    except AttributeError as exc:
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            "CreateFile3 redirect denial is unavailable",
            stage=RunnerStage.PREFLIGHT,
        ) from exc
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_CREATEFILE3_EXTENDED_PARAMETERS),
    )
    create_file.restype = wintypes.HANDLE
    parameters = _CREATEFILE3_EXTENDED_PARAMETERS(
        ctypes.sizeof(_CREATEFILE3_EXTENDED_PARAMETERS),
        0x00000080,  # FILE_ATTRIBUTE_NORMAL
        0x00010000 | 0x08000000,  # DISALLOW_PATH_REDIRECTS | SEQUENTIAL_SCAN
        0,
        None,
        None,
    )
    native_handle = create_file(
        str(path),
        0x80000000,  # GENERIC_READ
        0x00000001,  # FILE_SHARE_READ; deny write/delete/rename until close
        3,  # OPEN_EXISTING
        ctypes.byref(parameters),
    )
    invalid = ctypes.c_void_p(-1).value
    if native_handle == invalid:
        raise GenerationFailure(
            FailureCode.VERIFY_FAILED,
            f"CreateFile3 protected open failed with Win32 error {ctypes.get_last_error()}",
            stage=RunnerStage.PREFLIGHT,
        )
    try:
        identity = _win32_native_identity_from_handle(native_handle)
        descriptor = msvcrt.open_osfhandle(
            native_handle,
            os.O_RDONLY | getattr(os, "O_BINARY", 0),
        )
    except Exception:
        kernel32.CloseHandle(native_handle)
        raise
    return os.fdopen(descriptor, "rb"), identity


@dataclass(frozen=True, slots=True)
class ApprovedCheckpointPolicy:
    bundle_id: str
    approved_root: Path
    relative_checkpoint_path: str
    checkpoint_sha256: str
    bundle_descriptor_sha256: str
    runtime_sha256: str
    device_policy_sha256: str
    approval_record_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_id, str) or not _IDENTIFIER.fullmatch(self.bundle_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization bundle ID is invalid")
        if not isinstance(self.approved_root, Path) or not self.approved_root.is_absolute():
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "approved checkpoint root must be absolute")
        _validate_portable_relative_path(self.relative_checkpoint_path, suffix=".pth")
        for value, field in (
            (self.checkpoint_sha256, "checkpoint hash"),
            (self.bundle_descriptor_sha256, "bundle descriptor hash"),
            (self.runtime_sha256, "runtime hash"),
            (self.device_policy_sha256, "device policy hash"),
            (self.approval_record_sha256, "approval record hash"),
        ):
            _require_sha256(value, field)

    @property
    def authorization_relative_path(self) -> str:
        return self.relative_checkpoint_path

    @property
    def authorization_sha256(self) -> str:
        return self.checkpoint_sha256

    def binding_dict(self) -> dict[str, str]:
        return {
            "bundle_id": self.bundle_id,
            "relative_checkpoint_path": self.relative_checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "bundle_descriptor_sha256": self.bundle_descriptor_sha256,
            "runtime_sha256": self.runtime_sha256,
            "device_policy_sha256": self.device_policy_sha256,
            "approval_record_sha256": self.approval_record_sha256,
        }


@dataclass(frozen=True, slots=True)
class ApprovedSyntheticAssetPolicy:
    """Qualification-only policy; it cannot express a production checkpoint."""

    asset_id: str
    approved_root: Path
    relative_asset_path: str
    asset_sha256: str
    execution_identity_sha256: str
    approval_record_sha256: str
    asset_role: str = "synthetic.preload"

    def __post_init__(self) -> None:
        if not isinstance(self.asset_id, str) or not _IDENTIFIER.fullmatch(self.asset_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "synthetic asset ID is invalid")
        if not isinstance(self.asset_role, str) or not _IDENTIFIER.fullmatch(self.asset_role):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "synthetic asset role is invalid")
        if not isinstance(self.approved_root, Path) or not self.approved_root.is_absolute():
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "approved synthetic asset root must be absolute")
        _validate_portable_relative_path(self.relative_asset_path, suffix=None)
        if Path(self.relative_asset_path).suffix.lower() == ".pth":
            raise GenerationFailure(
                FailureCode.INVALID_REQUEST,
                "qualification-only synthetic assets must not use the .pth checkpoint suffix",
            )
        for value, field in (
            (self.asset_sha256, "synthetic asset hash"),
            (self.execution_identity_sha256, "execution identity hash"),
            (self.approval_record_sha256, "approval record hash"),
        ):
            _require_sha256(value, field)

    @property
    def authorization_relative_path(self) -> str:
        return self.relative_asset_path

    @property
    def authorization_sha256(self) -> str:
        return self.asset_sha256

    def binding_dict(self) -> dict[str, str]:
        return {
            "schema": "synthetic_asset_authorization.v1",
            "asset_id": self.asset_id,
            "asset_role": self.asset_role,
            "relative_asset_path": self.relative_asset_path,
            "asset_sha256": self.asset_sha256,
            "execution_identity_sha256": self.execution_identity_sha256,
            "approval_record_sha256": self.approval_record_sha256,
        }


@dataclass(frozen=True, slots=True)
class CheckpointFileSnapshot:
    relative_path: str
    sha256_digest: str
    byte_size: int
    device_id: int
    file_id: int
    modified_time_ns: int
    change_time_ns: int
    link_count: int
    approved_root_device_id: int
    approved_root_file_id: int
    native_volume_serial_number: int | None = None
    native_file_id_128_hex: str | None = None
    open_strategy: str = "portable_path_reopen"

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "sha256_digest": self.sha256_digest,
            "byte_size": self.byte_size,
            "device_id": self.device_id,
            "file_id": self.file_id,
            "modified_time_ns": self.modified_time_ns,
            "change_time_ns": self.change_time_ns,
            "link_count": self.link_count,
            "approved_root_device_id": self.approved_root_device_id,
            "approved_root_file_id": self.approved_root_file_id,
            "native_volume_serial_number": self.native_volume_serial_number,
            "native_file_id_128_hex": self.native_file_id_128_hex,
            "open_strategy": self.open_strategy,
        }


@dataclass(frozen=True, slots=True)
class SingleUseLoadAuthorization:
    token_id: str
    job_id: str
    policy_binding_sha256: str
    asset_snapshot_sha256: str
    issued_at_unix_ms: int
    expires_at_unix_ms: int
    mac_sha256: str

    def unsigned_dict(self) -> dict[str, object]:
        return {
            "token_id": self.token_id,
            "job_id": self.job_id,
            "policy_binding_sha256": self.policy_binding_sha256,
            "asset_snapshot_sha256": self.asset_snapshot_sha256,
            "issued_at_unix_ms": self.issued_at_unix_ms,
            "expires_at_unix_ms": self.expires_at_unix_ms,
        }


@dataclass(slots=True)
class AuthorizedCheckpointLease:
    token_id: str
    snapshot: CheckpointFileSnapshot
    handle: BinaryIO

    @property
    def file_descriptor(self) -> int:
        if self.handle.closed:
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorized asset lease is closed")
        return self.handle.fileno()

    @property
    def native_file_identity(self) -> NativeFileObjectIdentity:
        if self.snapshot.native_volume_serial_number is None or self.snapshot.native_file_id_128_hex is None:
            raise GenerationFailure(
                FailureCode.AUTHORIZATION_INVALID,
                "lease was not issued by native same-handle authorization",
            )
        return NativeFileObjectIdentity(
            self.snapshot.native_volume_serial_number,
            self.snapshot.native_file_id_128_hex,
        )

    def duplicate_for_child_handoff(self) -> "NativeHandleHandoff":
        """Duplicate this object for an explicit Windows subprocess handle list.

        The caller must place only ``native_handle`` in STARTUPINFO's handle_list
        and must close this handoff after process creation.  Merely setting
        ``close_fds=False`` is deliberately not treated as a safe handoff.
        """

        if self.handle.closed or sys.platform != "win32":
            raise GenerationFailure(
                FailureCode.AUTHORIZATION_INVALID,
                "native child handle handoff is unavailable",
            )
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        duplicate = kernel32.DuplicateHandle
        duplicate.argtypes = (
            wintypes.HANDLE,
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.HANDLE),
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        duplicate.restype = wintypes.BOOL
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = ()
        get_current_process.restype = wintypes.HANDLE
        current_process = get_current_process()
        duplicated = wintypes.HANDLE()
        if not duplicate(
            current_process,
            msvcrt.get_osfhandle(self.handle.fileno()),
            current_process,
            ctypes.byref(duplicated),
            0,
            True,
            0x00000002,  # DUPLICATE_SAME_ACCESS
        ):
            raise GenerationFailure(
                FailureCode.VERIFY_FAILED,
                f"DuplicateHandle failed with Win32 error {ctypes.get_last_error()}",
            )
        native_value = int(duplicated.value)
        try:
            identity = _win32_native_identity_from_handle(native_value)
            if identity != self.native_file_identity:
                raise GenerationFailure(
                    FailureCode.ASSET_IDENTITY_MISMATCH,
                    "duplicated child handle references another file object",
                )
        except Exception:
            kernel32.CloseHandle(duplicated)
            raise
        return NativeHandleHandoff(native_value, identity)

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "AuthorizedCheckpointLease":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@dataclass(slots=True)
class NativeHandleHandoff:
    native_handle: int
    identity: NativeFileObjectIdentity
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        if sys.platform != "win32":
            self._closed = True
            return
        import ctypes
        from ctypes import wintypes

        close_handle = ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL
        if not close_handle(self.native_handle):
            raise OSError(ctypes.get_last_error(), "CloseHandle failed")
        self._closed = True

    def __enter__(self) -> "NativeHandleHandoff":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


# The historical name remains public; this alias makes synthetic use explicit.
AuthorizedAssetLease = AuthorizedCheckpointLease


class CheckpointPathObserver:
    @staticmethod
    def _validated_path(policy: _AuthorizationPolicy) -> tuple[Path, os.stat_result]:
        root = policy.approved_root.absolute()
        try:
            root_metadata = root.lstat()
        except FileNotFoundError as exc:
            raise GenerationFailure(FailureCode.ASSET_MISSING, "approved checkpoint root is missing") from exc
        if _is_reparse(root, root_metadata) or not stat.S_ISDIR(root_metadata.st_mode):
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "approved checkpoint root must be a non-reparse directory")
        current = root
        parts = Path(policy.authorization_relative_path).parts
        for part in parts[:-1]:
            current = current / part
            try:
                metadata = current.lstat()
            except FileNotFoundError as exc:
                raise GenerationFailure(FailureCode.ASSET_MISSING, "checkpoint parent directory is missing") from exc
            if _is_reparse(current, metadata) or not stat.S_ISDIR(metadata.st_mode):
                raise GenerationFailure(FailureCode.VERIFY_FAILED, "checkpoint parent must be a non-reparse directory")
        candidate = root / Path(policy.authorization_relative_path)
        try:
            metadata = candidate.lstat()
            resolved_root = root.resolve(strict=True)
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(resolved_root)
        except (FileNotFoundError, ValueError) as exc:
            raise GenerationFailure(FailureCode.ASSET_MISSING, "checkpoint is missing or outside approved root") from exc
        if (
            _is_reparse(candidate, metadata)
            or not stat.S_ISREG(metadata.st_mode)
            or getattr(metadata, "st_nlink", 1) != 1
        ):
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "checkpoint must be a non-reparse single-link regular file")
        return candidate, root_metadata

    @classmethod
    def open_snapshot(cls, policy: _AuthorizationPolicy) -> tuple[CheckpointFileSnapshot, BinaryIO]:
        candidate, root_metadata = cls._validated_path(policy)
        try:
            handle = _open_read_locked(candidate)
        except OSError as exc:
            raise GenerationFailure(FailureCode.VERIFY_FAILED, "checkpoint could not be opened with a protected read handle") from exc
        try:
            before = os.fstat(handle.fileno())
            digest = _hash_handle(handle)
            after = os.fstat(handle.fileno())
            identity_before = (
                before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
                before.st_ctime_ns, getattr(before, "st_nlink", 1),
            )
            identity_after = (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                after.st_ctime_ns, getattr(after, "st_nlink", 1),
            )
            if identity_before != identity_after or digest != policy.authorization_sha256:
                raise GenerationFailure(FailureCode.ASSET_IDENTITY_MISMATCH, "checkpoint changed or hash mismatched during observation")
            snapshot = CheckpointFileSnapshot(
                policy.authorization_relative_path,
                digest,
                before.st_size,
                before.st_dev,
                before.st_ino,
                before.st_mtime_ns,
                before.st_ctime_ns,
                getattr(before, "st_nlink", 1),
                root_metadata.st_dev,
                root_metadata.st_ino,
            )
            return snapshot, handle
        except Exception:
            handle.close()
            raise


class NativeSameHandleAssetObserver:
    """Windows-only observer that returns the exact handle it qualified."""

    @classmethod
    def open_snapshot(cls, policy: _AuthorizationPolicy) -> tuple[CheckpointFileSnapshot, BinaryIO]:
        candidate, root_metadata = CheckpointPathObserver._validated_path(policy)
        try:
            handle, native_before = open_win32_no_redirect_read_handle(candidate)
        except GenerationFailure:
            raise
        except OSError as exc:
            raise GenerationFailure(
                FailureCode.VERIFY_FAILED,
                "asset could not be opened with native redirect denial",
                stage=RunnerStage.PREFLIGHT,
            ) from exc
        try:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or getattr(before, "st_nlink", 1) != 1:
                raise GenerationFailure(
                    FailureCode.VERIFY_FAILED,
                    "native-authorized asset must remain a single-link regular file",
                )
            digest = _hash_handle(handle)
            after = os.fstat(handle.fileno())
            native_after = _native_identity_from_binary_handle(handle)
            identity_before = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
                getattr(before, "st_nlink", 1),
                native_before,
            )
            identity_after = (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
                getattr(after, "st_nlink", 1),
                native_after,
            )
            if identity_before != identity_after or digest != policy.authorization_sha256:
                raise GenerationFailure(
                    FailureCode.ASSET_IDENTITY_MISMATCH,
                    "asset changed or hash mismatched during native observation",
                )
            snapshot = CheckpointFileSnapshot(
                policy.authorization_relative_path,
                digest,
                before.st_size,
                before.st_dev,
                before.st_ino,
                before.st_mtime_ns,
                before.st_ctime_ns,
                getattr(before, "st_nlink", 1),
                root_metadata.st_dev,
                root_metadata.st_ino,
                native_before.volume_serial_number,
                native_before.file_id_128_hex,
                "win32_createfile3_retained_handle",
            )
            return snapshot, handle
        except Exception:
            handle.close()
            raise

    @staticmethod
    def verify_retained_handle(
        handle: BinaryIO,
        expected: CheckpointFileSnapshot,
        expected_sha256: str,
    ) -> None:
        if handle.closed:
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "retained asset handle is closed")
        metadata = os.fstat(handle.fileno())
        native_identity = _native_identity_from_binary_handle(handle)
        digest = _hash_handle(handle)
        observed_identity = (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
            getattr(metadata, "st_nlink", 1),
            native_identity.volume_serial_number,
            native_identity.file_id_128_hex,
        )
        expected_identity = (
            expected.device_id,
            expected.file_id,
            expected.byte_size,
            expected.modified_time_ns,
            expected.change_time_ns,
            expected.link_count,
            expected.native_volume_serial_number,
            expected.native_file_id_128_hex,
        )
        if (
            observed_identity != expected_identity
            or getattr(metadata, "st_nlink", 1) != 1
            or digest != expected_sha256
        ):
            raise GenerationFailure(
                FailureCode.ASSET_IDENTITY_MISMATCH,
                "retained native asset handle no longer matches its authorization snapshot",
            )


class SingleUseAuthorizationBroker:
    """Issues in-memory HMAC tokens and burns each token on first consume attempt."""

    def __init__(self, secret: bytes | None = None) -> None:
        self._secret = secret if secret is not None else secrets.token_bytes(32)
        if not isinstance(self._secret, bytes) or len(self._secret) < 32:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization broker secret is too short")
        self._issued: dict[str, tuple[SingleUseLoadAuthorization, CheckpointFileSnapshot]] = {}
        self._consumed: set[str] = set()
        self._lock = threading.Lock()

    def _mac(self, unsigned: dict[str, object]) -> str:
        payload = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest().upper()

    def issue(
        self,
        policy: ApprovedCheckpointPolicy,
        *,
        job_id: str,
        approval_confirmed: bool,
        ttl_milliseconds: int = 30_000,
        now_unix_ms: int | None = None,
    ) -> SingleUseLoadAuthorization:
        if not approval_confirmed:
            raise GenerationFailure(FailureCode.BUNDLE_NOT_APPROVED, "explicit bundle approval is required", stage=RunnerStage.PREFLIGHT)
        if not isinstance(job_id, str) or not _JOB.fullmatch(job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization job ID is invalid")
        if not isinstance(ttl_milliseconds, int) or isinstance(ttl_milliseconds, bool) or not 1 <= ttl_milliseconds <= 300_000:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization TTL must be 1..300000 ms")
        now = int(time.time() * 1000) if now_unix_ms is None else now_unix_ms
        snapshot, handle = CheckpointPathObserver.open_snapshot(policy)
        handle.close()
        unsigned = {
            "token_id": f"auth_{secrets.token_hex(16)}",
            "job_id": job_id,
            "policy_binding_sha256": _canonical_hash(policy.binding_dict()),
            "asset_snapshot_sha256": _canonical_hash(snapshot.to_dict()),
            "issued_at_unix_ms": now,
            "expires_at_unix_ms": now + ttl_milliseconds,
        }
        token = SingleUseLoadAuthorization(**unsigned, mac_sha256=self._mac(unsigned))
        with self._lock:
            self._issued[token.token_id] = (token, snapshot)
        return token

    def consume_for_verified_handle(
        self,
        token: SingleUseLoadAuthorization,
        policy: ApprovedCheckpointPolicy,
        *,
        now_unix_ms: int | None = None,
    ) -> AuthorizedCheckpointLease:
        if not isinstance(token, SingleUseLoadAuthorization):
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization token type is invalid")
        with self._lock:
            issued = self._issued.get(token.token_id)
            if issued is None or not hmac.compare_digest(token.mac_sha256, self._mac(token.unsigned_dict())) or issued[0] != token:
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization token is unknown or forged")
            if token.token_id in self._consumed:
                raise GenerationFailure(FailureCode.AUTHORIZATION_REUSED, "load authorization token was already consumed")
        if token.policy_binding_sha256 != _canonical_hash(policy.binding_dict()):
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization is bound to another policy")
        now = int(time.time() * 1000) if now_unix_ms is None else now_unix_ms
        if now < token.issued_at_unix_ms or now > token.expires_at_unix_ms:
            with self._lock:
                self._consumed.add(token.token_id)
            raise GenerationFailure(FailureCode.AUTHORIZATION_EXPIRED, "load authorization token expired")
        # First valid consume attempt burns the token even if a mutation is found.
        with self._lock:
            if token.token_id in self._consumed:
                raise GenerationFailure(FailureCode.AUTHORIZATION_REUSED, "load authorization token was already consumed")
            self._consumed.add(token.token_id)
        expected_snapshot = issued[1]
        snapshot, handle = CheckpointPathObserver.open_snapshot(policy)
        if snapshot != expected_snapshot or _canonical_hash(snapshot.to_dict()) != token.asset_snapshot_sha256:
            handle.close()
            raise GenerationFailure(FailureCode.ASSET_IDENTITY_MISMATCH, "checkpoint identity changed after authorization")
        return AuthorizedCheckpointLease(token.token_id, snapshot, handle)


@dataclass(slots=True)
class _RetainedAuthorization:
    token: SingleUseLoadAuthorization
    snapshot: CheckpointFileSnapshot
    handle: BinaryIO
    expected_asset_sha256: str


class NativeSameHandleAuthorizationBroker:
    """Windows qualification broker that never reopens an issued asset path.

    This model-free broker is intentionally separate from the historical broker.
    It proves object-bound authorization but does not grant production authority.
    """

    def __init__(self, secret: bytes | None = None) -> None:
        self._secret = secret if secret is not None else secrets.token_bytes(32)
        if not isinstance(self._secret, bytes) or len(self._secret) < 32:
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization broker secret is too short")
        self._issued: dict[str, _RetainedAuthorization] = {}
        self._consumed: set[str] = set()
        self._closed = False
        self._lock = threading.Lock()

    def _mac(self, unsigned: dict[str, object]) -> str:
        payload = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest().upper()

    @staticmethod
    def _validate_job_id(job_id: str) -> None:
        if not isinstance(job_id, str) or not _JOB.fullmatch(job_id):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization job ID is invalid")

    def issue(
        self,
        policy: _AuthorizationPolicy,
        *,
        job_id: str,
        approval_confirmed: bool,
        ttl_milliseconds: int = 30_000,
        now_unix_ms: int | None = None,
    ) -> SingleUseLoadAuthorization:
        if not approval_confirmed:
            raise GenerationFailure(
                FailureCode.BUNDLE_NOT_APPROVED,
                "explicit asset approval is required",
                stage=RunnerStage.PREFLIGHT,
            )
        self._validate_job_id(job_id)
        if (
            not isinstance(ttl_milliseconds, int)
            or isinstance(ttl_milliseconds, bool)
            or not 1 <= ttl_milliseconds <= 300_000
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization TTL must be 1..300000 ms")
        if now_unix_ms is not None and (
            not isinstance(now_unix_ms, int) or isinstance(now_unix_ms, bool) or now_unix_ms < 0
        ):
            raise GenerationFailure(FailureCode.INVALID_REQUEST, "authorization clock value is invalid")
        with self._lock:
            if self._closed:
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization broker is closed")
        now = int(time.time() * 1000) if now_unix_ms is None else now_unix_ms
        snapshot, handle = NativeSameHandleAssetObserver.open_snapshot(policy)
        try:
            unsigned = {
                "token_id": f"auth_{secrets.token_hex(16)}",
                "job_id": job_id,
                "policy_binding_sha256": _canonical_hash(policy.binding_dict()),
                "asset_snapshot_sha256": _canonical_hash(snapshot.to_dict()),
                "issued_at_unix_ms": now,
                "expires_at_unix_ms": now + ttl_milliseconds,
            }
            token = SingleUseLoadAuthorization(**unsigned, mac_sha256=self._mac(unsigned))
            with self._lock:
                if self._closed:
                    raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization broker is closed")
                if token.token_id in self._issued or token.token_id in self._consumed:
                    raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization token collision")
                self._issued[token.token_id] = _RetainedAuthorization(
                    token,
                    snapshot,
                    handle,
                    policy.authorization_sha256,
                )
            return token
        except Exception:
            handle.close()
            raise

    def _burn_locked(self, token_id: str) -> _RetainedAuthorization:
        retained = self._issued.pop(token_id)
        self._consumed.add(token_id)
        return retained

    def get_issued_snapshot(
        self,
        token: SingleUseLoadAuthorization,
        policy: _AuthorizationPolicy,
        *,
        job_id: str,
        now_unix_ms: int | None = None,
    ) -> CheckpointFileSnapshot:
        """Return the immutable snapshot without exposing or consuming its handle.

        This is a coordinator-facing inspection operation, not load authority.  It
        validates the same job, execution policy, clock, token, retained object,
        and hash bindings as consumption.  An expired or mutated object is burned
        and unlocked; an untrusted caller cannot burn a valid token merely by
        presenting the wrong job or policy.
        """

        if not isinstance(token, SingleUseLoadAuthorization):
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization token type is invalid")
        self._validate_job_id(job_id)
        if now_unix_ms is not None and (
            not isinstance(now_unix_ms, int) or isinstance(now_unix_ms, bool) or now_unix_ms < 0
        ):
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization clock value is invalid")
        now = int(time.time() * 1000) if now_unix_ms is None else now_unix_ms
        with self._lock:
            retained = self._issued.get(token.token_id)
            if token.token_id in self._consumed:
                raise GenerationFailure(FailureCode.AUTHORIZATION_REUSED, "load authorization token was already consumed")
            if (
                retained is None
                or not hmac.compare_digest(token.mac_sha256, self._mac(token.unsigned_dict()))
                or retained.token != token
            ):
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization token is unknown or forged")
            if token.job_id != job_id:
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization is bound to another job")
            if token.policy_binding_sha256 != _canonical_hash(policy.binding_dict()):
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization is bound to another execution")
            if now < token.issued_at_unix_ms or now > token.expires_at_unix_ms:
                expired = self._burn_locked(token.token_id)
                expired.handle.close()
                raise GenerationFailure(FailureCode.AUTHORIZATION_EXPIRED, "load authorization token expired")
            if _canonical_hash(retained.snapshot.to_dict()) != token.asset_snapshot_sha256:
                invalid = self._burn_locked(token.token_id)
                invalid.handle.close()
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization snapshot binding is invalid")
            try:
                NativeSameHandleAssetObserver.verify_retained_handle(
                    retained.handle,
                    retained.snapshot,
                    retained.expected_asset_sha256,
                )
            except Exception:
                invalid = self._burn_locked(token.token_id)
                invalid.handle.close()
                raise
            return retained.snapshot

    def consume_for_verified_handle(
        self,
        token: SingleUseLoadAuthorization,
        policy: _AuthorizationPolicy,
        *,
        job_id: str,
        now_unix_ms: int | None = None,
    ) -> AuthorizedCheckpointLease:
        if not isinstance(token, SingleUseLoadAuthorization):
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization token type is invalid")
        self._validate_job_id(job_id)
        with self._lock:
            retained = self._issued.get(token.token_id)
            if token.token_id in self._consumed:
                raise GenerationFailure(FailureCode.AUTHORIZATION_REUSED, "load authorization token was already consumed")
            if (
                retained is None
                or not hmac.compare_digest(token.mac_sha256, self._mac(token.unsigned_dict()))
                or retained.token != token
            ):
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization token is unknown or forged")
            # Every authentic consume attempt is single-use, including a wrong
            # job, wrong execution policy, stale clock, or failed final check.
            retained = self._burn_locked(token.token_id)
        try:
            if token.job_id != job_id:
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization is bound to another job")
            if token.policy_binding_sha256 != _canonical_hash(policy.binding_dict()):
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "load authorization is bound to another execution")
            if now_unix_ms is not None and (
                not isinstance(now_unix_ms, int) or isinstance(now_unix_ms, bool) or now_unix_ms < 0
            ):
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization clock value is invalid")
            now = int(time.time() * 1000) if now_unix_ms is None else now_unix_ms
            if now < token.issued_at_unix_ms or now > token.expires_at_unix_ms:
                raise GenerationFailure(FailureCode.AUTHORIZATION_EXPIRED, "load authorization token expired")
            if _canonical_hash(retained.snapshot.to_dict()) != token.asset_snapshot_sha256:
                raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization snapshot binding is invalid")
            NativeSameHandleAssetObserver.verify_retained_handle(
                retained.handle,
                retained.snapshot,
                retained.expected_asset_sha256,
            )
            return AuthorizedCheckpointLease(token.token_id, retained.snapshot, retained.handle)
        except Exception:
            retained.handle.close()
            raise

    def revoke(self, token_id: str) -> None:
        if not isinstance(token_id, str):
            raise GenerationFailure(FailureCode.AUTHORIZATION_INVALID, "authorization token ID is invalid")
        with self._lock:
            retained = self._issued.pop(token_id, None)
            if retained is not None:
                self._consumed.add(token_id)
        if retained is not None:
            retained.handle.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            retained = tuple(self._issued.values())
            self._consumed.update(self._issued)
            self._issued.clear()
        for record in retained:
            record.handle.close()

    def __enter__(self) -> "NativeSameHandleAuthorizationBroker":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
