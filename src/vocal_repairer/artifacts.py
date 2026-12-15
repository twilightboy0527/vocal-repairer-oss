from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import stat
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterator, Mapping
from uuid import uuid4

from .audio import PCM16Audio, canonicalize, decode_pcm16_wav, encode_pcm16_wav
from .domain import new_id, utc_now
from .errors import NotFoundError, ValidationError

_SAFE_SUFFIX = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
_SHA256 = re.compile(r"^[0-9A-F]{64}$")
_CAS_SCHEMA = "vocal-repairer.cas-provenance/1.0"
_BINDING_SCHEMA = "vocal-repairer.cas-execution-binding/1.0"
_RECOVERY_DEFAULT_MINIMUM_AGE_SECONDS = 300.0
_STAGING_LOCK_TIMEOUT_SECONDS = 30.0


def sha256_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest().upper()


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if _SAFE_SUFFIX.fullmatch(suffix) else ".bin"


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValidationError("CAS metadata must be canonical JSON data") from exc
    return encoded


def _fsync_directory(path: Path) -> None:
    """Best-effort directory fsync; file fsync remains mandatory on Windows."""

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        # Python cannot portably open Windows directories for fsync.  The staged
        # file and its published hard link are both fsynced separately below.
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _exclusive_file_lock(path: Path, *, timeout_seconds: float = _STAGING_LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Hold a cross-process exclusive lock for CAS publication or recovery."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_RDWR
        | os.O_CREAT
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    locked = False
    deadline = time.monotonic() + timeout_seconds
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValidationError("CAS staging lock is not a regular file")
        if metadata.st_size == 0:
            os.write(descriptor, b"\0")
            os.fsync(descriptor)
            _fsync_directory(path.parent)

        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise ValidationError("CAS staging lock acquisition timed out") from exc
                    time.sleep(0.01)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise ValidationError("CAS staging lock acquisition timed out") from exc
                    time.sleep(0.01)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            except OSError:
                # Closing the descriptor also releases the OS lock.  Do not mask
                # the operation's primary exception with a best-effort unlock.
                pass
        os.close(descriptor)


def _verify_immutable_payload(path: Path, payload: bytes) -> None:
    if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
        raise ValidationError("content-addressed artifact collision")


def _atomic_publish_immutable(path: Path, payload: bytes, *, staging_directory: Path) -> None:
    """Publish bytes without ever exposing a partial or replacing an object.

    A unique file is created and fsynced on the same volume, then an atomic hard
    link creates the final name with no replace semantics.  A losing concurrent
    publisher verifies the winning bytes.  Unsupported hard links fail closed.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    staging_directory.mkdir(parents=True, exist_ok=True)
    if path.parent.stat().st_dev != staging_directory.stat().st_dev:
        raise ValidationError("CAS staging and destination must be on the same volume")

    staged = staging_directory / f"{path.name}.{uuid4().hex}.partial"
    descriptor = os.open(
        staged,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
        0o600,
    )
    published = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(staged, path, follow_symlinks=False)
            published = True
        except FileExistsError:
            _verify_immutable_payload(path, payload)

        if published:
            # Windows' CRT fsync (`_commit`) requires a writable descriptor.
            final_descriptor = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
            try:
                os.fsync(final_descriptor)
            finally:
                os.close(final_descriptor)
            _fsync_directory(path.parent)
    finally:
        staged.unlink(missing_ok=True)
        _fsync_directory(staging_directory)


def _write_immutable(path: Path, payload: bytes) -> None:
    # Preserve every Phase 1 final path while using the shared crash-safe writer.
    _atomic_publish_immutable(path, payload, staging_directory=path.parent / ".staging")


def _validate_sha256(value: str, *, field: str = "sha256") -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValidationError(f"{field} must be an uppercase SHA-256 digest")
    return value


def _utc_datetime() -> datetime:
    return datetime.now(timezone.utc)


def _format_datetime(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValidationError("CAS timestamp is invalid") from exc
    if parsed.tzinfo is None:
        raise ValidationError("CAS timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class CasObjectRecord:
    sha256_digest: str
    byte_size: int
    path: Path
    provenance_manifest_sha256: str

    def to_portable_dict(self) -> dict[str, Any]:
        """Return identity metadata without leaking the host-only object path."""

        return {
            "sha256": self.sha256_digest,
            "byte_size": self.byte_size,
            "provenance_manifest_sha256": self.provenance_manifest_sha256,
        }


@dataclass(frozen=True, slots=True)
class CasExecutionBinding:
    binding_id: str
    object_sha256: str
    provenance_manifest_sha256: str
    purpose: str
    execution_context_sha256: str
    status: str
    created_at: str
    expires_at: str | None
    revoked_at: str | None = None

    def to_portable_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _BINDING_SCHEMA,
            "binding_id": self.binding_id,
            "object_sha256": self.object_sha256,
            "provenance_manifest_sha256": self.provenance_manifest_sha256,
            "purpose": self.purpose,
            "execution_context_sha256": self.execution_context_sha256,
            "status": self.status,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
        }


@dataclass(frozen=True, slots=True)
class CasAuditReport:
    verified_objects: tuple[str, ...]
    orphan_objects: tuple[str, ...]
    missing_objects: tuple[str, ...]
    corrupt_objects: tuple[str, ...]
    missing_manifests: tuple[str, ...]
    corrupt_manifests: tuple[str, ...]
    incomplete_writes: tuple[str, ...]


class DurableContentAddressedStore:
    """Durable immutable object storage and revocable execution catalog.

    Object paths are host-only capabilities.  Portable records contain hashes,
    sizes, provenance and binding state, but never local absolute paths.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.objects_directory = self.root / "objects" / "sha256"
        self.manifests_directory = self.root / "manifests" / "sha256"
        self.staging_directory = self.root / "staging"
        self._staging_lock_path = self.root / ".staging.lock"
        self.catalog_path = self.root / "catalog.sqlite3"
        self.root.mkdir(parents=True, exist_ok=True)
        self.objects_directory.mkdir(parents=True, exist_ok=True)
        self.manifests_directory.mkdir(parents=True, exist_ok=True)
        self.staging_directory.mkdir(parents=True, exist_ok=True)
        self._initialize_catalog()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.catalog_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialize_catalog(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS cas_objects (
                    object_sha256 TEXT PRIMARY KEY,
                    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cas_provenance (
                    object_sha256 TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (object_sha256, manifest_sha256),
                    FOREIGN KEY (object_sha256) REFERENCES cas_objects(object_sha256)
                );
                CREATE TABLE IF NOT EXISTS cas_execution_bindings (
                    binding_id TEXT PRIMARY KEY,
                    object_sha256 TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    execution_context_json TEXT NOT NULL,
                    execution_context_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'STALE', 'REVOKED')),
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    revoked_at TEXT,
                    FOREIGN KEY (object_sha256, manifest_sha256)
                        REFERENCES cas_provenance(object_sha256, manifest_sha256)
                );
                CREATE INDEX IF NOT EXISTS cas_bindings_object_idx
                    ON cas_execution_bindings(object_sha256);
                """
            )
        _fsync_directory(self.root)

    def _object_path(self, digest: str) -> Path:
        _validate_sha256(digest, field="object_sha256")
        return self.objects_directory / digest[:2] / digest

    def _manifest_path(self, object_digest: str, manifest_digest: str) -> Path:
        _validate_sha256(object_digest, field="object_sha256")
        _validate_sha256(manifest_digest, field="manifest_sha256")
        return self.manifests_directory / object_digest[:2] / object_digest / f"{manifest_digest}.json"

    def publish_bytes(self, payload: bytes, *, provenance: Mapping[str, Any]) -> CasObjectRecord:
        if not isinstance(payload, bytes):
            raise ValidationError("CAS payload must be bytes")
        if not isinstance(provenance, Mapping) or not provenance:
            raise ValidationError("CAS provenance must be a non-empty JSON object")

        object_digest = sha256_bytes(payload)
        object_path = self._object_path(object_digest)
        manifest = {
            "schema_version": _CAS_SCHEMA,
            "object_sha256": object_digest,
            "byte_size": len(payload),
            "provenance": dict(provenance),
        }
        manifest_payload = _canonical_json(manifest)
        manifest_digest = sha256_bytes(manifest_payload)
        manifest_path = self._manifest_path(object_digest, manifest_digest)
        created_at = utc_now()
        with _exclusive_file_lock(self._staging_lock_path):
            _atomic_publish_immutable(object_path, payload, staging_directory=self.staging_directory)
            _atomic_publish_immutable(manifest_path, manifest_payload, staging_directory=self.staging_directory)

            with closing(self._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT byte_size FROM cas_objects WHERE object_sha256 = ?",
                    (object_digest,),
                ).fetchone()
                if existing is not None and int(existing["byte_size"]) != len(payload):
                    raise ValidationError("content-addressed catalog collision")
                connection.execute(
                    "INSERT OR IGNORE INTO cas_objects(object_sha256, byte_size, created_at) VALUES (?, ?, ?)",
                    (object_digest, len(payload), created_at),
                )
                connection.execute(
                    """INSERT OR IGNORE INTO cas_provenance(
                           object_sha256, manifest_sha256, created_at
                       ) VALUES (?, ?, ?)""",
                    (object_digest, manifest_digest, created_at),
                )
        return CasObjectRecord(object_digest, len(payload), object_path, manifest_digest)

    def create_execution_binding(
        self,
        object_sha256: str,
        *,
        purpose: str,
        execution_context: Mapping[str, Any],
        provenance_manifest_sha256: str | None = None,
        ttl_seconds: float | None = None,
    ) -> CasExecutionBinding:
        object_sha256 = _validate_sha256(object_sha256, field="object_sha256")
        if not isinstance(purpose, str) or not purpose.strip():
            raise ValidationError("CAS execution binding purpose is required")
        if not isinstance(execution_context, Mapping) or not execution_context:
            raise ValidationError("CAS execution context must be a non-empty JSON object")
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(ttl_seconds)
            or ttl_seconds < 0
        ):
            raise ValidationError("CAS execution binding TTL must be a finite non-negative number")

        context_payload = _canonical_json(dict(execution_context))
        context_json = context_payload.decode("utf-8")
        context_digest = sha256_bytes(context_payload)
        created = _utc_datetime()
        expires = None if ttl_seconds is None else created + timedelta(seconds=float(ttl_seconds))

        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            object_row = connection.execute(
                "SELECT byte_size FROM cas_objects WHERE object_sha256 = ?",
                (object_sha256,),
            ).fetchone()
            if object_row is None:
                raise NotFoundError("CAS object is not cataloged")
            if provenance_manifest_sha256 is None:
                rows = connection.execute(
                    "SELECT manifest_sha256 FROM cas_provenance WHERE object_sha256 = ? ORDER BY manifest_sha256",
                    (object_sha256,),
                ).fetchall()
                if len(rows) != 1:
                    raise ValidationError("CAS provenance manifest must be selected explicitly")
                provenance_manifest_sha256 = str(rows[0]["manifest_sha256"])
            else:
                provenance_manifest_sha256 = _validate_sha256(
                    provenance_manifest_sha256,
                    field="provenance_manifest_sha256",
                )
                row = connection.execute(
                    """SELECT 1 FROM cas_provenance
                       WHERE object_sha256 = ? AND manifest_sha256 = ?""",
                    (object_sha256, provenance_manifest_sha256),
                ).fetchone()
                if row is None:
                    raise NotFoundError("CAS provenance manifest is not cataloged for the object")

            binding = CasExecutionBinding(
                binding_id=f"casbind_{uuid4().hex}",
                object_sha256=object_sha256,
                provenance_manifest_sha256=provenance_manifest_sha256,
                purpose=purpose.strip(),
                execution_context_sha256=context_digest,
                status="ACTIVE",
                created_at=_format_datetime(created),
                expires_at=None if expires is None else _format_datetime(expires),
            )
            connection.execute(
                """INSERT INTO cas_execution_bindings(
                       binding_id, object_sha256, manifest_sha256, purpose,
                       execution_context_json, execution_context_sha256, status,
                       created_at, expires_at, revoked_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)""",
                (
                    binding.binding_id,
                    binding.object_sha256,
                    binding.provenance_manifest_sha256,
                    binding.purpose,
                    context_json,
                    binding.execution_context_sha256,
                    binding.status,
                    binding.created_at,
                    binding.expires_at,
                ),
            )
        return binding

    def _binding_from_row(self, row: sqlite3.Row) -> CasExecutionBinding:
        return CasExecutionBinding(
            binding_id=str(row["binding_id"]),
            object_sha256=str(row["object_sha256"]),
            provenance_manifest_sha256=str(row["manifest_sha256"]),
            purpose=str(row["purpose"]),
            execution_context_sha256=str(row["execution_context_sha256"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            expires_at=None if row["expires_at"] is None else str(row["expires_at"]),
            revoked_at=None if row["revoked_at"] is None else str(row["revoked_at"]),
        )

    def _load_binding(self, connection: sqlite3.Connection, binding_id: str) -> sqlite3.Row:
        if not isinstance(binding_id, str) or not binding_id.startswith("casbind_"):
            raise ValidationError("CAS execution binding id is invalid")
        row = connection.execute(
            "SELECT * FROM cas_execution_bindings WHERE binding_id = ?",
            (binding_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError("CAS execution binding was not found")
        return row

    def _mark_stale_if_expired(self, connection: sqlite3.Connection, row: sqlite3.Row) -> sqlite3.Row:
        expires_at = row["expires_at"]
        if row["status"] == "ACTIVE" and expires_at is not None:
            if _parse_datetime(str(expires_at)) <= _utc_datetime():
                connection.execute(
                    """UPDATE cas_execution_bindings SET status = 'STALE'
                       WHERE binding_id = ? AND status = 'ACTIVE'""",
                    (row["binding_id"],),
                )
                row = self._load_binding(connection, str(row["binding_id"]))
        return row

    def binding_status(self, binding_id: str) -> CasExecutionBinding:
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._mark_stale_if_expired(connection, self._load_binding(connection, binding_id))
        return self._binding_from_row(row)

    def revoke_execution_binding(self, binding_id: str) -> CasExecutionBinding:
        revoked_at = utc_now()
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._mark_stale_if_expired(connection, self._load_binding(connection, binding_id))
            if row["status"] == "ACTIVE":
                connection.execute(
                    """UPDATE cas_execution_bindings
                       SET status = 'REVOKED', revoked_at = ?
                       WHERE binding_id = ? AND status = 'ACTIVE'""",
                    (revoked_at, binding_id),
                )
            row = self._load_binding(connection, binding_id)
        return self._binding_from_row(row)

    def _verified_record(
        self,
        object_digest: str,
        byte_size: int,
        manifest_digest: str,
    ) -> CasObjectRecord:
        object_path = self._object_path(object_digest)
        manifest_path = self._manifest_path(object_digest, manifest_digest)
        if not object_path.is_file() or object_path.is_symlink():
            raise ValidationError("CAS object is missing or is not a regular file")
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise ValidationError("CAS provenance manifest is missing or is not a regular file")
        try:
            object_payload = object_path.read_bytes()
            manifest_payload = manifest_path.read_bytes()
        except OSError as exc:
            raise ValidationError("CAS bound object changed during verification") from exc
        if len(object_payload) != byte_size or sha256_bytes(object_payload) != object_digest:
            raise ValidationError("CAS object failed immutable verification")
        if sha256_bytes(manifest_payload) != manifest_digest:
            raise ValidationError("CAS provenance manifest failed immutable verification")
        try:
            manifest = json.loads(manifest_payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("CAS provenance manifest is not valid JSON") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != _CAS_SCHEMA
            or manifest.get("object_sha256") != object_digest
            or manifest.get("byte_size") != byte_size
            or not isinstance(manifest.get("provenance"), dict)
        ):
            raise ValidationError("CAS provenance manifest identity mismatch")
        return CasObjectRecord(object_digest, byte_size, object_path, manifest_digest)

    def resolve_execution_binding(
        self,
        binding_id: str,
        *,
        execution_context: Mapping[str, Any],
        expected_purpose: str | None = None,
    ) -> CasObjectRecord:
        if not isinstance(execution_context, Mapping) or not execution_context:
            raise ValidationError("CAS execution context must be a non-empty JSON object")
        if expected_purpose is not None and (
            not isinstance(expected_purpose, str) or not expected_purpose.strip()
        ):
            raise ValidationError("CAS expected execution purpose must be a non-empty string")
        normalized_purpose = None if expected_purpose is None else expected_purpose.strip()
        context_digest = sha256_bytes(_canonical_json(dict(execution_context)))
        verified: CasObjectRecord | None = None
        verification_error: ValidationError | None = None
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            _, verified, verification_error = self._verify_active_binding_in_transaction(
                connection,
                binding_id,
                context_digest,
                normalized_purpose,
            )
        if verification_error is not None:
            raise verification_error
        if verified is None:  # Defensive: every non-error branch assigns it.
            raise ValidationError("CAS execution binding could not be resolved")
        return verified

    def _verify_active_binding_in_transaction(
        self,
        connection: sqlite3.Connection,
        binding_id: str,
        context_digest: str,
        expected_purpose: str | None,
    ) -> tuple[sqlite3.Row, CasObjectRecord | None, ValidationError | None]:
        """Verify one binding while its caller holds a write transaction."""

        row = self._mark_stale_if_expired(connection, self._load_binding(connection, binding_id))
        if row["status"] == "REVOKED":
            return row, None, ValidationError("CAS execution binding is revoked")
        if row["status"] == "STALE":
            return row, None, ValidationError("CAS execution binding is stale")
        if expected_purpose is not None and row["purpose"] != expected_purpose:
            return row, None, ValidationError("CAS execution binding purpose mismatch")
        if row["execution_context_sha256"] != context_digest:
            return row, None, ValidationError("CAS execution binding context mismatch")

        object_row = connection.execute(
            "SELECT byte_size FROM cas_objects WHERE object_sha256 = ?",
            (row["object_sha256"],),
        ).fetchone()
        if object_row is None:
            error = ValidationError("CAS object catalog entry is missing")
            verified = None
        else:
            try:
                verified = self._verified_record(
                    str(row["object_sha256"]),
                    int(object_row["byte_size"]),
                    str(row["manifest_sha256"]),
                )
                error = None
            except ValidationError as exc:
                verified = None
                error = exc
        if error is not None:
            connection.execute(
                """UPDATE cas_execution_bindings SET status = 'STALE'
                   WHERE binding_id = ? AND status = 'ACTIVE'""",
                (binding_id,),
            )
            row = self._load_binding(connection, binding_id)
        return row, verified, error

    def consume_execution_binding(
        self,
        binding_id: str,
        *,
        execution_context: Mapping[str, Any],
        expected_purpose: str | None = None,
    ) -> tuple[CasObjectRecord, CasExecutionBinding]:
        """Atomically verify and revoke one durable execution binding.

        ``BEGIN IMMEDIATE`` serializes consumers before any state or byte
        verification.  The sole successful consumer receives the verified object
        plus the durable REVOKED record; every replay observes that terminal
        state.  Integrity failures transition ACTIVE to STALE before surfacing.
        A purpose or context mismatch is not allowed to burn another execution's
        binding.
        """

        if not isinstance(execution_context, Mapping) or not execution_context:
            raise ValidationError("CAS execution context must be a non-empty JSON object")
        if expected_purpose is not None and (
            not isinstance(expected_purpose, str) or not expected_purpose.strip()
        ):
            raise ValidationError("CAS expected execution purpose must be a non-empty string")
        normalized_purpose = None if expected_purpose is None else expected_purpose.strip()
        context_digest = sha256_bytes(_canonical_json(dict(execution_context)))
        verified: CasObjectRecord | None = None
        consumed: CasExecutionBinding | None = None
        verification_error: ValidationError | None = None
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            _, verified, verification_error = self._verify_active_binding_in_transaction(
                connection,
                binding_id,
                context_digest,
                normalized_purpose,
            )
            if verification_error is None:
                revoked_at = utc_now()
                cursor = connection.execute(
                    """UPDATE cas_execution_bindings
                       SET status = 'REVOKED', revoked_at = ?
                       WHERE binding_id = ? AND status = 'ACTIVE'""",
                    (revoked_at, binding_id),
                )
                if cursor.rowcount != 1:
                    verification_error = ValidationError("CAS execution binding was consumed concurrently")
                else:
                    consumed = self._binding_from_row(self._load_binding(connection, binding_id))
        if verification_error is not None:
            raise verification_error
        if verified is None or consumed is None:  # Defensive: success assigns both.
            raise ValidationError("CAS execution binding could not be consumed")
        return verified, consumed

    def recover_incomplete_writes(
        self,
        *,
        older_than_seconds: float = _RECOVERY_DEFAULT_MINIMUM_AGE_SECONDS,
    ) -> tuple[str, ...]:
        if (
            isinstance(older_than_seconds, bool)
            or not isinstance(older_than_seconds, (int, float))
            or not math.isfinite(older_than_seconds)
            or older_than_seconds < 0
        ):
            raise ValidationError("CAS recovery age must be a finite non-negative number")
        recovered: list[str] = []
        with _exclusive_file_lock(self._staging_lock_path):
            cutoff = time.time() - float(older_than_seconds)
            for candidate in sorted(self.staging_directory.iterdir(), key=lambda item: item.name):
                try:
                    metadata = candidate.lstat()
                except FileNotFoundError:
                    continue
                if (
                    not candidate.name.endswith(".partial")
                    or stat.S_ISLNK(metadata.st_mode)
                    or not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_mtime > cutoff
                ):
                    continue
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    continue
                recovered.append(candidate.name)
            if recovered:
                _fsync_directory(self.staging_directory)
        return tuple(recovered)

    def audit(self) -> CasAuditReport:
        with closing(self._connect()) as connection, connection:
            object_rows = connection.execute(
                "SELECT object_sha256, byte_size FROM cas_objects ORDER BY object_sha256"
            ).fetchall()
            manifest_rows = connection.execute(
                """SELECT object_sha256, manifest_sha256 FROM cas_provenance
                   ORDER BY object_sha256, manifest_sha256"""
            ).fetchall()

        cataloged = {str(row["object_sha256"]) for row in object_rows}
        on_disk: set[str] = set()
        for candidate in self.objects_directory.glob("*/*"):
            if candidate.is_file() and not candidate.is_symlink() and _SHA256.fullmatch(candidate.name):
                on_disk.add(candidate.name)

        verified: list[str] = []
        missing: list[str] = []
        corrupt: list[str] = []
        for row in object_rows:
            digest = str(row["object_sha256"])
            path = self._object_path(digest)
            if not path.is_file() or path.is_symlink():
                missing.append(digest)
                continue
            payload = path.read_bytes()
            if len(payload) != int(row["byte_size"]) or sha256_bytes(payload) != digest:
                corrupt.append(digest)
            else:
                verified.append(digest)

        missing_manifests: list[str] = []
        corrupt_manifests: list[str] = []
        for row in manifest_rows:
            object_digest = str(row["object_sha256"])
            manifest_digest = str(row["manifest_sha256"])
            path = self._manifest_path(object_digest, manifest_digest)
            identity = f"{object_digest}:{manifest_digest}"
            if not path.is_file() or path.is_symlink():
                missing_manifests.append(identity)
            elif sha256_bytes(path.read_bytes()) != manifest_digest:
                corrupt_manifests.append(identity)

        incomplete = tuple(
            sorted(
                candidate.name
                for candidate in self.staging_directory.iterdir()
                if candidate.name.endswith(".partial")
            )
        )
        return CasAuditReport(
            verified_objects=tuple(verified),
            orphan_objects=tuple(sorted(on_disk - cataloged)),
            missing_objects=tuple(missing),
            corrupt_objects=tuple(corrupt),
            missing_manifests=tuple(missing_manifests),
            corrupt_manifests=tuple(corrupt_manifests),
            incomplete_writes=incomplete,
        )


class ArtifactStore:
    def __init__(self, project_directory: Path) -> None:
        self.project_directory = project_directory.resolve()
        self.root = self.project_directory / "artifacts"

    def _relative_blob_path(self, category: str, digest: str, suffix: str) -> Path:
        return Path("artifacts") / category / digest[:2] / f"{digest}{suffix}"

    def ingest_wav(
        self,
        payload: bytes,
        *,
        filename: str,
        canonical_sample_rate: int,
        purpose: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        decoded = decode_pcm16_wav(payload)
        source_digest = sha256_bytes(payload)
        source_relative = self._relative_blob_path("source", source_digest, _safe_suffix(filename))
        _write_immutable(self.project_directory / source_relative, payload)

        canonical_audio = canonicalize(decoded, canonical_sample_rate)
        canonical_payload = encode_pcm16_wav(canonical_audio)
        canonical_digest = sha256_bytes(canonical_payload)
        canonical_relative = self._relative_blob_path("canonical", canonical_digest, ".wav")
        _write_immutable(self.project_directory / canonical_relative, canonical_payload)

        source_id = new_id("asset")
        canonical_id = new_id("artifact")
        source = {
            "artifact_id": source_id,
            "kind": "source_audio",
            "purpose": purpose,
            "blob_sha256": source_digest,
            "relative_path": source_relative.as_posix(),
            "original_filename": Path(filename).name,
            "audio": {
                "sample_rate": decoded.sample_rate,
                "channels": decoded.channels,
                "sample_width_bytes": 2,
                "sample_count": decoded.frame_count,
            },
            "created_at": utc_now(),
        }
        canonical_artifact = {
            "artifact_id": canonical_id,
            "kind": "canonical_audio",
            "purpose": purpose,
            "blob_sha256": canonical_digest,
            "relative_path": canonical_relative.as_posix(),
            "source_artifact_id": source_id,
            "audio": {
                "sample_rate": canonical_audio.sample_rate,
                "channels": 1,
                "sample_width_bytes": 2,
                "sample_count": canonical_audio.frame_count,
            },
            "derivation": {
                "channel_conversion": "identity" if decoded.channels == 1 else "equal_weight_mono_downmix",
                "resampler": "identity" if decoded.sample_rate == canonical_sample_rate else "phase1_linear_v1",
                "source_sample_rate": decoded.sample_rate,
                "target_sample_rate": canonical_sample_rate,
                "rounding": "round_half_to_even",
                "dither": "none",
            },
            "created_at": utc_now(),
        }
        return source, canonical_artifact

    def store_generated_wav(
        self,
        audio: PCM16Audio,
        *,
        purpose: str,
        derivation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = encode_pcm16_wav(audio)
        digest = sha256_bytes(payload)
        relative = self._relative_blob_path("generated", digest, ".wav")
        _write_immutable(self.project_directory / relative, payload)
        artifact = {
            "artifact_id": new_id("artifact"),
            "kind": "generated_audio",
            "purpose": purpose,
            "blob_sha256": digest,
            "relative_path": relative.as_posix(),
            "audio": {
                "sample_rate": audio.sample_rate,
                "channels": audio.channels,
                "sample_width_bytes": 2,
                "sample_count": audio.frame_count,
            },
            "created_at": utc_now(),
        }
        if derivation is not None:
            artifact["derivation"] = derivation
        return artifact

    def store_verified_wav_bytes(
        self,
        payload: bytes,
        *,
        purpose: str,
        expected_sha256: str,
        derivation: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist already host-verified adapter bytes without re-encoding them."""

        if not isinstance(payload, bytes) or sha256_bytes(payload) != expected_sha256:
            raise ValidationError("verified generated WAV hash mismatch")
        audio = decode_pcm16_wav(payload)
        if audio.channels != 1:
            raise ValidationError("verified generated WAV must be mono")
        relative = self._relative_blob_path("generated", expected_sha256, ".wav")
        _write_immutable(self.project_directory / relative, payload)
        return {
            "artifact_id": new_id("artifact"),
            "kind": "generated_audio",
            "purpose": purpose,
            "blob_sha256": expected_sha256,
            "relative_path": relative.as_posix(),
            "audio": {
                "sample_rate": audio.sample_rate,
                "channels": audio.channels,
                "sample_width_bytes": 2,
                "sample_count": audio.frame_count,
            },
            "derivation": derivation,
            "created_at": utc_now(),
        }

    def resolve_path(self, artifact: dict[str, Any]) -> Path:
        relative = artifact.get("relative_path")
        if not isinstance(relative, str):
            raise ValidationError("artifact relative_path is invalid")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValidationError("artifact path must remain project-relative")
        resolved = (self.project_directory / relative_path).resolve()
        try:
            resolved.relative_to(self.project_directory)
        except ValueError as exc:
            raise ValidationError("artifact path escapes project directory") from exc
        if not resolved.is_file():
            raise NotFoundError("artifact blob is missing")
        return resolved

    def read_audio(self, artifact: dict[str, Any]) -> PCM16Audio:
        return decode_pcm16_wav(self.read_bytes(artifact))

    def read_bytes(self, artifact: dict[str, Any]) -> bytes:
        payload = self.resolve_path(artifact).read_bytes()
        expected = artifact.get("blob_sha256")
        if not isinstance(expected, str) or sha256_bytes(payload) != expected:
            raise ValidationError("artifact hash mismatch")
        return payload
