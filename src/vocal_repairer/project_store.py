from __future__ import annotations

import copy
from array import array
from hashlib import sha256
from contextlib import contextmanager
import json
from math import gcd, isfinite, log10, sqrt
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .adapters import (
    AdapterResult,
    FrozenAdapterRequest,
    SingingSynthesisRequest,
    TimeMap,
    TimeMapKnot,
    VerifiedCandidateOutput,
    VoiceConversionRequest,
    validate_candidate_handoff,
)
from .artifacts import ArtifactStore, _fsync_directory, _write_immutable
from .audio import (
    AdoptedCandidate,
    PCM16Audio,
    canonicalize,
    compose_candidates,
    decode_pcm16_wav,
    encode_pcm16_wav,
    slice_audio,
    waveform_peaks,
)
from .domain import (
    MARGIN_OVERLAP_POLICY,
    QUALITY_COLLECTION_RECORD_TYPES,
    TRACK_ROLES,
    RepairSpans,
    SampleSpan,
    build_composite_regions,
    create_project_document,
    empty_quality_state,
    make_repair,
    new_id,
    quality_decision_selected_candidate_id,
    repair_revision_sha256,
    resolve_frozen_guide_render_span,
    utc_now,
    validate_quality_record,
    validate_project_document,
)
from .errors import ConflictError, NotFoundError, ValidationError

_PROJECT_ID = re.compile(r"^project_[0-9a-f]{32}$")
_REVISION_ID = re.compile(r"revision_[0-9a-f]{32}")
_PREVIEW_ID_PATTERN = r"(?:[0-9a-f]{32}|v2_[0-9a-f]{32})"


def _vevo2_local_session_spans(spans: RepairSpans, controls: Any, *,
                               rate: int, total: int) -> RepairSpans:
    """Verify normal Session margins, then extend only render for one Local FM intent."""
    if not isinstance(controls, dict) or set(controls) != {"render_context_ms", "blend_margin_ms"}:
        raise ValidationError("Local Vevo2 Repair requires render/blend margin inputs")
    render_ms = controls["render_context_ms"]
    blend_ms = controls["blend_margin_ms"]
    if (type(render_ms) is not int or not 0 <= render_ms <= 2000
            or type(blend_ms) is not int or not 0 <= blend_ms <= 500
            or blend_ms > render_ms):
        raise ValidationError("Local Vevo2 Repair margins must be valid integer milliseconds")
    semantic = spans.semantic_span
    if semantic.end_sample > total:
        raise ValidationError("semantic_span exceeds Current Cover")
    render_padding = (render_ms * rate + 500) // 1000
    blend_padding = (blend_ms * rate + 500) // 1000
    normal = RepairSpans(
        semantic,
        SampleSpan(max(0, semantic.start_sample - render_padding),
                   min(total, semantic.end_sample + render_padding)),
        SampleSpan(max(0, semantic.start_sample - blend_padding),
                   min(total, semantic.end_sample + blend_padding)),
    )
    if spans != normal:
        raise ValidationError("Local Vevo2 Repair spans differ from the selected Session margins")

    # Reuse the isolated adapter's pinned frame contract; do not duplicate it in the UI.
    from .adapters.vevo2_fm import (
        _LOCAL_MODEL_RATE, _LOCAL_MEL_HOP, _LOCAL_FM_FRAME_GROUP,
        _validate_local_frame_compatibility,
    )
    model_group_samples = _LOCAL_MEL_HOP * _LOCAL_FM_FRAME_GROUP
    quantum = rate * model_group_samples // gcd(rate * model_group_samples, _LOCAL_MODEL_RATE)
    length = spans.render_span.length
    compatible_length = ((length + quantum - 1) // quantum) * quantum
    if compatible_length > 30 * rate:
        raise ValidationError("この区間はLocal Vevo2の30秒以内の生成範囲に収まりません")
    if compatible_length > total:
        raise ValidationError("このtrack/区間では現在のLocal Vevo2互換windowを作れません")
    _validate_local_frame_compatibility(compatible_length, rate)
    extra = compatible_length - length
    right = min(extra, total - spans.render_span.end_sample)
    left = extra - right
    if left > spans.render_span.start_sample:
        raise ValidationError("このtrack/区間では現在のLocal Vevo2互換windowを作れません")
    render = SampleSpan(spans.render_span.start_sample - left,
                        spans.render_span.end_sample + right)
    return RepairSpans(semantic, render, spans.blend_span)


def _preview_id_version(preview_id: str) -> int:
    if not isinstance(preview_id, str) or re.fullmatch(_PREVIEW_ID_PATTERN, preview_id) is None:
        raise ValidationError("Invalid preview_id")
    return 2 if preview_id.startswith("v2_") else 1


def _overlay_affected_span(geometry: dict[str, Any], target_count: int) -> SampleSpan:
    """Conservatively bound every frame the human-specified overlay may change."""
    if not isinstance(geometry, dict) or "attenuation_span" not in geometry:
        raise ValidationError("Overlay placement and attenuation selection are required")
    source = SampleSpan(geometry.get("source_start_sample"), geometry.get("source_end_sample"))
    placement = geometry.get("placement_sample")
    if type(placement) is not int or placement < 0:
        raise ValidationError("placement_sample must be a non-negative integer")
    placed = SampleSpan(placement, placement + source.length)
    if placed.end_sample > target_count:
        raise ValidationError("Overlay material exceeds Current Cover timeline")
    attenuation_value = geometry["attenuation_span"]
    if attenuation_value is None:
        return placed
    attenuation = SampleSpan.from_dict(attenuation_value, field="attenuation_span")
    if attenuation.end_sample > target_count:
        raise ValidationError("attenuation_span exceeds Current Cover timeline")
    return placed.union(attenuation)


_TIMEBASE_FIELDS = ("sample_rate", "channels", "sample_width_bytes", "sample_count")


def _full_track_timebase_readiness(project: dict[str, Any]) -> dict[str, Any]:
    """Compare canonical sample grids only; this does not establish acoustic alignment."""
    shapes: dict[str, dict[str, int] | None] = {}
    for role in ("original_vocal", "current_cover"):
        track = project["tracks"].get(role)
        artifact = project["artifacts"].get(track["canonical_artifact_id"]) if track else None
        audio = artifact.get("audio") if artifact else None
        shapes[role] = (
            {field: audio[field] for field in _TIMEBASE_FIELDS}
            if isinstance(audio, dict) and all(field in audio for field in _TIMEBASE_FIELDS)
            else None
        )
    original, converted = shapes["original_vocal"], shapes["current_cover"]
    mismatches = ([field for field in _TIMEBASE_FIELDS if original[field] != converted[field]]
                  if original is not None and converted is not None else [])
    canonical = project["canonical_sample_rate"]
    valid_canonical = all(
        shape is not None and shape["sample_rate"] == canonical
        and shape["channels"] == 1 and shape["sample_width_bytes"] == 2
        and type(shape["sample_count"]) is int and shape["sample_count"] > 0
        for shape in (original, converted)
    )
    # Full-track lengths may differ (for example, trailing stem silence).
    # Session Repair creation separately checks the entire mapped Guide render.
    ready = valid_canonical and not any(field != "sample_count" for field in mismatches)
    reason = (None if ready else "missing_original" if original is None
              else "missing_current_cover" if converted is None
              else "invalid_canonical_shape" if not valid_canonical
              else "canonical_shape_mismatch")
    return {"project_id": project["project_id"], "document_revision": project["document_revision"],
            "head_revision_id": project["history_state"]["head_revision_id"],
            "original_vocal": original, "current_cover": converted,
            "timebase_compatible": ready, "mismatch_fields": mismatches, "reason": reason}


def _normalize_legacy_quality_state(project: dict[str, Any]) -> None:
    """Add the Phase 2-C empty catalog when reading a pre-Phase-2-C snapshot."""

    if "quality" not in project and project.get("schema_version") == "1.0.0":
        project["quality"] = empty_quality_state()


def _assert_quality_append_only(before: dict[str, Any], after: dict[str, Any]) -> None:
    """Reject mutation/removal of finalized evidence within a new snapshot."""

    before_quality = before.get("quality", empty_quality_state())
    after_quality = after.get("quality")
    if not isinstance(after_quality, dict):
        raise ValidationError("quality state cannot be removed")
    for collection in QUALITY_COLLECTION_RECORD_TYPES:
        old_records = before_quality.get(collection, [])
        new_records = after_quality.get(collection, [])
        if not isinstance(old_records, list) or not isinstance(new_records, list):
            raise ValidationError("quality collections must remain arrays")
        if new_records[: len(old_records)] != old_records:
            raise ConflictError("finalized quality records are append-only")


def _drop_stale_adoptions(project: dict[str, Any]) -> None:
    """Remove active links invalidated by a base or Repair-intent revision change.

    Candidate and Guide Artifact catalog entries are deliberately retained.  An
    Adoption is active composition state, however, so it cannot survive when its
    Candidate no longer targets the current Repair revision.
    """

    repairs = {item.get("repair_id"): item for item in project.get("repairs", []) if isinstance(item, dict)}
    candidates = {
        item.get("candidate_id"): item
        for item in project.get("candidates", [])
        if isinstance(item, dict)
    }
    current_track = project.get("tracks", {}).get("current_cover")
    active_base_id = current_track.get("canonical_artifact_id") if isinstance(current_track, dict) else None

    retained: list[dict[str, Any]] = []
    for adoption in project.get("adoptions", []):
        if not isinstance(adoption, dict):
            retained.append(adoption)
            continue
        repair = repairs.get(adoption.get("repair_id"))
        candidate = candidates.get(adoption.get("candidate_id"))
        # Preserve malformed links so the document validator reports corruption;
        # only a well-formed but stale active link is normalized away.
        if repair is None or candidate is None:
            retained.append(adoption)
            continue
        is_current = (
            repair.get("status") != "stale_base"
            and repair.get("base_current_cover_artifact_id") == active_base_id
            and candidate.get("repair_id") == repair.get("repair_id")
            and candidate.get("repair_revision_sha256") == repair_revision_sha256(repair)
        )
        if is_current:
            retained.append(adoption)
    project["adoptions"] = retained


def _detach_stale_guide_selections(project: dict[str, Any]) -> None:
    """Detach a stale Guide from the active Repair while retaining its catalog record."""

    guides = {
        item.get("guide_artifact_id"): item
        for item in project.get("guide_artifacts", [])
        if isinstance(item, dict)
    }
    for repair in project.get("repairs", []):
        if not isinstance(repair, dict) or not isinstance(repair.get("guide_source"), dict):
            continue
        guide_source = repair["guide_source"]
        guide_id = guide_source.get("guide_artifact_id")
        if guide_id is None:
            continue
        guide = guides.get(guide_id)
        if guide is None:
            # Leave broken references intact so validation reports corruption.
            continue
        if guide.get("target_repair_revision_sha256") != repair_revision_sha256(repair):
            guide_source["resolved_audio_artifact_id"] = None
            guide_source["guide_artifact_id"] = None
            guide_source["confirmed"] = False


_held_project_locks = threading.local()


@contextmanager
def _exclusive_project_write_lock(path: Path, *, timeout_seconds: float = 5.0):
    """Serialize writers across local processes while keeping reads lock-free."""

    # A verified promotion calls the existing import/get/_mutate chain under
    # one OS lock. Reentry is allowed only for this thread and exact lock path.
    key = str(path.resolve())
    held = getattr(_held_project_locks, "paths", None)
    if held is None:
        held = _held_project_locks.paths = set()
    if key in held:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + timeout_seconds
        while not acquired:
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise ConflictError("project is busy in another Vocal Repairer process") from exc
                time.sleep(0.02)
        held.add(key)
        yield
    finally:
        held.discard(key)
        if acquired:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _write_json_and_sync(descriptor: int, value: dict[str, Any]) -> None:
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        _write_json_and_sync(descriptor, value)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _append_quality_records_to_project(
    project: dict[str, Any],
    records_by_collection: dict[str, list[dict[str, Any]]],
) -> None:
    quality = project.get("quality")
    if not isinstance(quality, dict):
        raise ValidationError("project quality state is unavailable")
    existing_by_id = {
        record["record_id"]: record
        for collection in QUALITY_COLLECTION_RECORD_TYPES
        for record in quality[collection]
    }
    for collection, records in records_by_collection.items():
        if collection not in QUALITY_COLLECTION_RECORD_TYPES or not isinstance(records, list):
            raise ValidationError("quality batch contains an unknown collection")
        for record in records:
            validated = validate_quality_record(collection, record)
            existing = existing_by_id.get(validated["record_id"])
            if existing is not None:
                if existing != validated:
                    raise ConflictError("quality record ID is already finalized with another payload")
                continue
            quality[collection].append(copy.deepcopy(validated))
            existing_by_id[validated["record_id"]] = validated


class ProjectStore:
    """JSON project repository with immutable snapshots and linear undo/redo."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root.resolve()
        self.projects_root = self.data_root / "projects"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    def _lock(self, project_id: str) -> threading.RLock:
        with self._locks_guard:
            return self._locks.setdefault(project_id, threading.RLock())

    def _project_directory(self, project_id: str) -> Path:
        if not _PROJECT_ID.fullmatch(project_id):
            raise NotFoundError("project does not exist")
        directory = (self.projects_root / project_id).resolve()
        try:
            directory.relative_to(self.projects_root)
        except ValueError as exc:
            raise NotFoundError("project does not exist") from exc
        return directory

    def _manifest_path(self, project_id: str) -> Path:
        return self._project_directory(project_id) / "project.json"

    def _history_path(self, project_id: str) -> Path:
        return self._project_directory(project_id) / "history" / "index.json"

    def _snapshot_path(self, project_id: str, revision_id: str) -> Path:
        return self._project_directory(project_id) / "history" / "snapshots" / f"{revision_id}.json"

    def _read_json(self, path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise NotFoundError("project does not exist") from exc
        except (OSError, ValueError, RecursionError) as exc:
            raise ValidationError("stored project data is unreadable") from exc
        if not isinstance(value, dict):
            raise ValidationError("stored JSON root must be an object")
        return value

    def _read_history(self, project_id: str) -> dict[str, Any]:
        history = self._read_json(self._history_path(project_id))
        active = history.get("active_revision_ids")
        cursor = history.get("cursor")
        entries = history.get("entries")
        abandoned = history.get("abandoned_revision_ids")
        if (
            history.get("schema_version") != "1.0"
            or not isinstance(active, list)
            or type(cursor) is not int or not 0 <= cursor < len(active)
            or not isinstance(entries, dict)
            or not isinstance(abandoned, list)
        ):
            raise ValidationError("project history head is invalid")
        parent = None
        for revision_id in active:
            if not isinstance(revision_id, str) or not _REVISION_ID.fullmatch(revision_id):
                raise ValidationError("project history revision ID is invalid")
            entry = entries.get(revision_id)
            if (not isinstance(entry, dict) or entry.get("revision_id") != revision_id
                    or entry.get("parent_revision_id") != parent):
                raise ValidationError("project history chain is invalid")
            parent = revision_id
        return history

    def _read_snapshot(self, project_id: str, history: dict[str, Any]) -> dict[str, Any]:
        cursor = history["cursor"]
        revision_id = history["active_revision_ids"][cursor]
        project = self._read_json(self._snapshot_path(project_id, revision_id))
        if (project.get("project_id") != project_id or type(project.get("document_revision")) is not int
                or project["document_revision"] != cursor):
            raise ValidationError("snapshot does not match project history")
        _normalize_legacy_quality_state(project)
        validate_project_document(project)
        return project

    def _read_head(self, project_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read the single atomic history HEAD; project.json is only a repaired cache."""
        history = self._read_history(project_id)
        return self._read_snapshot(project_id, history), history

    def _write_snapshot(self, project_id: str, revision_id: str, project: dict[str, Any]) -> None:
        # Only the index publishes a snapshot. A crash here can leave an
        # unreferenced file, but never replaces a revision or requires hard links.
        path = self._snapshot_path(project_id, revision_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise ValidationError("project snapshot already exists") from exc
        _write_json_and_sync(descriptor, project)
        _fsync_directory(path.parent)

    def create_project(self, name: str, canonical_sample_rate: int) -> dict[str, Any]:
        project = create_project_document(name, canonical_sample_rate)
        project_id = project["project_id"]
        directory = self._project_directory(project_id)
        directory.mkdir(parents=True, exist_ok=False)
        revision_id = new_id("revision")
        history = {
            "schema_version": "1.0",
            "active_revision_ids": [revision_id],
            "cursor": 0,
            "abandoned_revision_ids": [],
            "entries": {
                revision_id: {
                    "revision_id": revision_id,
                    "parent_revision_id": None,
                    "action": "project_created",
                    "created_at": utc_now(),
                }
            },
        }
        validate_project_document(project)
        self._write_snapshot(project_id, revision_id, project)
        # Persist the new directory hierarchy before publishing the first index.
        _fsync_directory(directory / "history")
        _fsync_directory(directory)
        _fsync_directory(self.projects_root)
        with self._lock(project_id), _exclusive_project_write_lock(directory / "history" / ".write.lock"):
            _atomic_write_json(self._history_path(project_id), history)
            return self._project_view(project, history)

    def list_projects(self) -> list[dict[str, Any]]:
        projects: list[dict[str, Any]] = []
        for directory in sorted(self.projects_root.iterdir() if self.projects_root.exists() else []):
            if not directory.is_dir() or not _PROJECT_ID.fullmatch(directory.name):
                continue
            try:
                with self._lock(directory.name):
                    project, _ = self._read_head(directory.name)
                projects.append(
                    {
                        "project_id": project["project_id"],
                        "name": project["name"],
                        "canonical_sample_rate": project["canonical_sample_rate"],
                        "updated_at": project["updated_at"],
                    }
                )
            except (KeyError, ValidationError, NotFoundError):
                continue
        projects.sort(key=lambda item: item["updated_at"], reverse=True)
        return projects

    def get_project(self, project_id: str) -> dict[str, Any]:
        write_lock = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(write_lock):
            return self._project_view(*self._read_head(project_id))

    def _project_view(self, project: dict[str, Any], history: dict[str, Any]) -> dict[str, Any]:
        """Return this exact committed revision while the writer lock is held."""
        manifest_path = self._manifest_path(project["project_id"])
        try:
            manifest = self._read_json(manifest_path)
        except (NotFoundError, ValidationError):
            manifest = None
        if manifest != project:
            try:
                _atomic_write_json(manifest_path, project)
            except OSError:
                # The commit is durable. Retry cache repair on the next open.
                pass
        result = copy.deepcopy(project)
        # Legacy snapshots have no alignment field; expose the effective default
        # without rewriting their immutable history or cached document.
        result["guide_alignment_offset_samples"] = project.get("guide_alignment_offset_samples", 0)
        cursor = history["cursor"]
        active = history["active_revision_ids"]
        result["history_state"] = {
            "head_revision_id": active[cursor],
            "cursor": cursor,
            "length": len(active),
            "can_undo": cursor > 0,
            "can_redo": cursor < len(active) - 1,
        }
        return result

    @contextmanager
    def overlay_preview_base(self, project_id: str, document_revision: int,
                             head_revision_id: str, target: PCM16Audio,
                             *, repair_id: str | None = None, affected_span: SampleSpan | None = None):
        """Freeze/verify a preview base without creating a Project revision."""
        from .quality import pcm_sha256

        if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
            raise ValidationError("An explicit project_id is required")
        if type(document_revision) is not int or not isinstance(head_revision_id, str):
            raise ValidationError("document_revision and head_revision_id are required")
        directory = self._project_directory(project_id)
        with self._lock(project_id), _exclusive_project_write_lock(directory / "history" / ".write.lock"):
            project, history = self._read_head(project_id)
            head = history["active_revision_ids"][history["cursor"]]
            if project["document_revision"] != document_revision or head != head_revision_id:
                raise ConflictError("Preview Project revision/history head changed")
            artifact = self._artifact_for_track(project, "current_cover")
            cover = ArtifactStore(directory).read_audio(artifact)
            if ((target.sample_rate, target.channels, target.frame_count)
                    != (cover.sample_rate, cover.channels, cover.frame_count)
                    or pcm_sha256(target) != pcm_sha256(cover)
                    or target.samples != cover.samples):
                raise ValidationError("Preview TARGET must exactly match Current Cover PCM and format")
            base = {
                "project": {"project_id": project_id, "document_revision": document_revision,
                            "head_revision_id": head},
                "target": {"artifact_id": artifact["artifact_id"],
                           "blob_sha256": artifact["blob_sha256"], "pcm_sha256": pcm_sha256(cover)},
            }
            if repair_id is not None:
                if not isinstance(repair_id, str) or not isinstance(affected_span, SampleSpan):
                    raise ValidationError("A bound Overlay Preview requires a Repair and affected span")
                full = SampleSpan(0, cover.frame_count)
                expected_spans = RepairSpans(affected_span, full, affected_span).to_dict()
                repair = next((item for item in project["repairs"] if item["repair_id"] == repair_id), None)
                if (repair is None or repair.get("status") == "stale_base"
                        or repair["base_current_cover_artifact_id"] != artifact["artifact_id"]
                        or repair["base_current_cover_sha256"] != artifact["blob_sha256"]
                        or repair["spans"] != expected_spans
                        or repair["strategy"] == "self_donor_micro_repair"):
                    raise ConflictError("Overlay Repair does not match the current base and placement")
                base["repair"] = {"repair_id": repair_id,
                                  "repair_revision_sha256": repair_revision_sha256(repair),
                                  "spans": expected_spans}
            elif affected_span is not None:
                raise ValidationError("An affected span requires an Overlay Repair ID")
            yield base

    def save_overlay_preview(self, preview_id: str, wav: bytes, target: PCM16Audio,
                             base: dict[str, Any] | None) -> Path:
        """Publish WAV then provenance; legacy unbound previews remain audition-only."""
        from .quality import pcm_sha256

        generation_version = 2 if base is not None and "repair" in base else 1
        if _preview_id_version(preview_id) != generation_version:
            raise ValidationError("Preview ID does not match generation version")

        def publish() -> Path:
            directory = self.data_root / "overlay-previews"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{preview_id}.wav"
            metadata = path.with_suffix(".json")
            # Also serialize IDs across different Projects and unbound requests.
            with _exclusive_project_write_lock(directory / ".write.lock"):
                if path.exists() or metadata.exists():
                    raise ConflictError("Preview ID already exists; overwrite forbidden")
                record = None
                if base is not None:
                    audio = decode_pcm16_wav(wav)
                    if (audio.sample_rate, audio.channels, audio.frame_count) != (
                            target.sample_rate, target.channels, target.frame_count):
                        raise ValidationError("Preview must preserve TARGET format and length")
                    record = {"record_version": generation_version,
                              "preview_id": preview_id, "created_at": utc_now(),
                              **base, "preview": {"wav_sha256": sha256(wav).hexdigest().upper(),
                                                   "pcm_sha256": pcm_sha256(audio)},
                              "audio": {"sample_rate": audio.sample_rate, "channels": audio.channels,
                                        "sample_width_bytes": 2, "sample_count": audio.frame_count}}
                _write_immutable(path, wav)
                try:
                    if record is not None:
                        _write_immutable(metadata, json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8"))
                except Exception:
                    # Only our newly published WAV; never remove an existing preview.
                    path.unlink(missing_ok=True)
                    raise
            return path

        if base is None:
            return publish()
        project = base["project"]
        repair = base.get("repair")
        with self.overlay_preview_base(project["project_id"], project["document_revision"],
                                       project["head_revision_id"], target,
                                       repair_id=repair["repair_id"] if repair else None,
                                       affected_span=SampleSpan.from_dict(repair["spans"]["blend_span"])
                                       if repair else None) as current:
            if current != base:
                raise ConflictError("Preview Current Cover identity changed")
            return publish()

    def promote_overlay_preview(self, project_id: str, preview_id: str) -> dict[str, Any]:
        """Validate immutable generation evidence, then use ordinary manual import."""
        from .quality import pcm_sha256

        generation_version = _preview_id_version(preview_id)
        directory = self._project_directory(project_id)
        path = self.data_root / "overlay-previews" / f"{preview_id}.wav"
        metadata = path.with_suffix(".json")
        with self._lock(project_id), _exclusive_project_write_lock(directory / "history" / ".write.lock"):
            try:
                if path.is_symlink() or metadata.is_symlink():
                    raise ValidationError("Preview symlinks are not permitted")
                record = self._read_json(metadata)
                payload = path.read_bytes()
            except (OSError, NotFoundError) as exc:
                raise ValidationError("Preview WAV and generation provenance are required") from exc
            current = self.get_project(project_id)
            base = self._artifact_for_track(current, "current_cover")
            cover = ArtifactStore(directory).read_audio(base)
            preview = decode_pcm16_wav(payload)
            expected_project = {"project_id": project_id, "document_revision": current["document_revision"],
                                "head_revision_id": current["history_state"]["head_revision_id"]}
            expected_target = {"artifact_id": base["artifact_id"], "blob_sha256": base["blob_sha256"],
                               "pcm_sha256": pcm_sha256(cover)}
            count = current["timeline"]["end_sample"]
            audio = {"sample_rate": current["canonical_sample_rate"], "channels": 1,
                     "sample_width_bytes": 2, "sample_count": count}
            version = record.get("record_version")
            if (type(version) is not int or version != generation_version
                    or record.get("preview_id") != preview_id
                    or record.get("project") != expected_project
                    or record.get("target") != expected_target
                    or record.get("audio") != audio
                    or record.get("preview") != {"wav_sha256": sha256(payload).hexdigest().upper(),
                                                  "pcm_sha256": pcm_sha256(preview)}):
                raise ConflictError("Preview provenance does not match the current Project or audio")
            # Reject boolean/float stand-ins for integer metadata too.
            if (any(type(record["audio"].get(k)) is not int for k in audio)
                    or type(record["project"].get("document_revision")) is not int):
                raise ValidationError("Invalid provenance integer fields")
            for item in (cover, preview):
                if (item.sample_rate, item.channels, item.frame_count) != (audio["sample_rate"], 1, count):
                    raise ValidationError("Preview and Current Cover must be canonical full-project mono PCM16")
            if current["adoptions"]:
                raise ConflictError("Full-project promotion requires no adopted Candidates")
            full = SampleSpan(0, count)
            if version == 1:
                if "repair" in record:
                    raise ConflictError("v1 Preview provenance cannot contain a v2 Repair binding")
                spans = RepairSpans(full, full, full)
                repairs = [r for r in current["repairs"] if r["spans"] == spans.to_dict()
                           and r.get("status") != "stale_base"
                           and r["base_current_cover_artifact_id"] == base["artifact_id"]
                           and r["base_current_cover_sha256"] == base["blob_sha256"]
                           and r["strategy"] != "self_donor_micro_repair"]
                if len(repairs) != 1:
                    raise ConflictError("Exactly one existing full-span Repair is required before Preview generation")
                repair = repairs[0]
            else:
                binding = record.get("repair")
                if not isinstance(binding, dict) or set(binding) != {
                        "repair_id", "repair_revision_sha256", "spans"}:
                    raise ConflictError("Overlay Preview Repair binding is missing or malformed")
                repair = next((r for r in current["repairs"] if r["repair_id"] == binding["repair_id"]), None)
                if (repair is None or repair.get("status") == "stale_base"
                        or repair["base_current_cover_artifact_id"] != base["artifact_id"]
                        or repair["base_current_cover_sha256"] != base["blob_sha256"]
                        or repair["strategy"] == "self_donor_micro_repair"
                        or binding["repair_revision_sha256"] != repair_revision_sha256(repair)
                        or binding["spans"] != repair["spans"]):
                    raise ConflictError("Overlay Preview Repair binding no longer matches the Project")
                spans = RepairSpans.from_dict(repair["spans"])
                if spans.render_span != full or spans.semantic_span != spans.blend_span:
                    raise ConflictError("Overlay Preview Repair must use local semantic/blend and full render")
            # Match manual import's conversion/slice in memory before it writes
            # any artifact. No second overlay or other repair processing.
            candidate = slice_audio(canonicalize(preview, current["canonical_sample_rate"]), full)
            composed = compose_candidates(cover, [AdoptedCandidate("preview", candidate, spans)])
            if (candidate.samples != preview.samples or composed.samples != preview.samples
                    or pcm_sha256(candidate) != pcm_sha256(preview)
                    or pcm_sha256(composed) != pcm_sha256(preview)):
                raise ValidationError("Candidate/import composition must preserve Preview PCM exactly")
            # Ordinary import owns Candidate persistence and its single history
            # update. Content-addressed blobs can be shared by concurrent
            # publishers before either Project mutation; a failed request does
            # not own deletion, so leave any unreferenced blob for future GC.
            return self.import_candidate(project_id, repair["repair_id"], payload,
                                         f"overlay-preview-{preview_id}.wav")

    def _mutate(
        self,
        project_id: str,
        action: str,
        transform: Callable[[dict[str, Any]], None],
        *,
        expected_head_revision_id: str,
        expected_document_revision: int,
    ) -> dict[str, Any]:
        write_lock = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(write_lock):
            project, history = self._read_head(project_id)
            current_head_revision_id = history["active_revision_ids"][history["cursor"]]
            if current_head_revision_id != expected_head_revision_id:
                raise ConflictError("project history head changed; reload before retrying")
            if project["document_revision"] != expected_document_revision:
                raise ConflictError("project revision changed; reload before retrying")

            updated = copy.deepcopy(project)
            updated.setdefault("guide_alignment_offset_samples", 0)
            transform(updated)
            if updated.get("project_id") != project_id:
                raise ValidationError("project identity cannot change")
            _assert_quality_append_only(project, updated)
            _detach_stale_guide_selections(updated)
            _drop_stale_adoptions(updated)
            updated["composite_repair_regions"] = build_composite_regions(updated.get("repairs", []))
            updated["document_revision"] = int(project["document_revision"]) + 1
            updated["updated_at"] = utc_now()
            validate_project_document(updated)

            active = list(history["active_revision_ids"])
            cursor = int(history["cursor"])
            discarded = active[cursor + 1 :]
            if discarded:
                history["abandoned_revision_ids"].extend(discarded)
                active = active[: cursor + 1]
            parent = active[-1]
            revision_id = new_id("revision")
            if revision_id in history["entries"]:
                raise ConflictError("project revision ID already exists")
            history["entries"][revision_id] = {
                "revision_id": revision_id,
                "parent_revision_id": parent,
                "action": action,
                "created_at": utc_now(),
            }
            active.append(revision_id)
            history["active_revision_ids"] = active
            history["cursor"] = len(active) - 1

            self._write_snapshot(project_id, revision_id, updated)
            _atomic_write_json(self._history_path(project_id), history)
            return self._project_view(updated, history)

    def undo(self, project_id: str) -> dict[str, Any]:
        return self._move_history(project_id, -1)

    def redo(self, project_id: str) -> dict[str, Any]:
        return self._move_history(project_id, 1)

    def _move_history(self, project_id: str, delta: int) -> dict[str, Any]:
        write_lock = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(write_lock):
            history = self._read_history(project_id)
            target = history["cursor"] + delta
            active = history["active_revision_ids"]
            if target < 0:
                raise ConflictError("nothing to undo")
            if target >= len(active):
                raise ConflictError("nothing to redo")
            history["cursor"] = target
            project = self._read_snapshot(project_id, history)
            _atomic_write_json(self._history_path(project_id), history)
            return self._project_view(project, history)

    def set_track(self, project_id: str, role: str, payload: bytes, filename: str) -> dict[str, Any]:
        if role not in TRACK_ROLES:
            raise ValidationError("unknown track role")
        current = self.get_project(project_id)
        store = ArtifactStore(self._project_directory(project_id))
        source, canonical = store.ingest_wav(
            payload,
            filename=filename,
            canonical_sample_rate=current["canonical_sample_rate"],
            purpose=f"track:{role}",
        )

        def transform(project: dict[str, Any]) -> None:
            project["artifacts"][source["artifact_id"]] = source
            project["artifacts"][canonical["artifact_id"]] = canonical
            placement = {
                "start_sample": 0,
                "time_map": (
                    "identity_at_project_rate"
                    if role == "current_cover"
                    else "unverified_identity_placeholder"
                ),
                "sync_status": "reference_timeline" if role == "current_cover" else "unverified",
            }
            project["tracks"][role] = {
                "role": role,
                "source_artifact_id": source["artifact_id"],
                "canonical_artifact_id": canonical["artifact_id"],
                "placement": placement,
            }
            if role in ("original_vocal", "current_cover"):
                project["guide_alignment_offset_samples"] = 0
            if role == "current_cover":
                project["timeline"]["end_sample"] = canonical["audio"]["sample_count"]
                stale_repair_ids: set[str] = set()
                for repair in project["repairs"]:
                    if (
                        repair.get("base_current_cover_artifact_id") != canonical["artifact_id"]
                        or repair.get("base_current_cover_sha256") != canonical["blob_sha256"]
                    ):
                        repair["status"] = "stale_base"
                        repair["updated_at"] = utc_now()
                        stale_repair_ids.add(repair["repair_id"])
                if stale_repair_ids:
                    project["adoptions"] = [
                        adoption
                        for adoption in project["adoptions"]
                        if adoption["repair_id"] not in stale_repair_ids
                    ]

        return self._mutate(
            project_id,
            f"track_set:{role}",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )

    def set_guide_alignment(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Set a signed Guide-to-Project translation against one frozen Project snapshot."""
        required = {"expected_document_revision", "expected_head_revision_id",
                    "expected_original_vocal_artifact_id", "expected_original_vocal_blob_sha256",
                    "expected_current_cover_artifact_id", "expected_current_cover_blob_sha256",
                    "guide_alignment_offset_samples"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValidationError("Guide alignment requires a complete Project and track snapshot")
        offset = payload["guide_alignment_offset_samples"]
        revision = payload["expected_document_revision"]
        if type(offset) is not int or type(revision) is not int or revision < 0 or any(
            not isinstance(payload[key], str) or not payload[key]
            for key in required - {"guide_alignment_offset_samples", "expected_document_revision"}
        ):
            raise ValidationError("Guide alignment snapshot and offset must be valid")
        directory = self._project_directory(project_id)
        with self._lock(project_id), _exclusive_project_write_lock(directory / "history" / ".write.lock"):
            current = self.get_project(project_id)
            if (revision != current["document_revision"]
                    or payload["expected_head_revision_id"] != current["history_state"]["head_revision_id"]):
                raise ConflictError("Project changed; reload before changing Guide alignment")
            for role in ("original_vocal", "current_cover"):
                track = current["tracks"][role]
                artifact = current["artifacts"].get(track["canonical_artifact_id"]) if track else None
                if (artifact is None
                        or payload[f"expected_{role}_artifact_id"] != artifact["artifact_id"]
                        or payload[f"expected_{role}_blob_sha256"] != artifact["blob_sha256"]):
                    raise ConflictError("Guide alignment track identity changed or is unavailable")
            if current["repairs"]:
                raise ConflictError("Guide alignment cannot change while Repairs exist")
            cover_count = current["timeline"]["end_sample"]
            original = current["tracks"]["original_vocal"]
            guide_count = current["artifacts"][original["canonical_artifact_id"]]["audio"]["sample_count"]
            if max(0, -offset) >= min(cover_count, guide_count - offset):
                raise ValidationError("Guide alignment must overlap Current Cover and Original")
            if offset == current["guide_alignment_offset_samples"]:
                return current

            def transform(project: dict[str, Any]) -> None:
                project["guide_alignment_offset_samples"] = offset

            return self._mutate(
                project_id, "guide_alignment_changed", transform,
                expected_head_revision_id=payload["expected_head_revision_id"],
                expected_document_revision=revision,
            )

    def prepare_overlay_repair(self, project_id: str,
                               geometry: dict[str, Any] | None = None) -> dict[str, Any]:
        """Prepare one Repair against the Current Cover without generating audio."""
        directory = self._project_directory(project_id)
        with self._lock(project_id), _exclusive_project_write_lock(directory / "history" / ".write.lock"):
            current = self.get_project(project_id)
            artifact = self._artifact_for_track(current, "current_cover")
            cover = ArtifactStore(directory).read_audio(artifact)
            audio = {"sample_rate": cover.sample_rate, "channels": cover.channels,
                     "sample_width_bytes": 2, "sample_count": cover.frame_count}
            if (artifact["audio"] != audio or cover.channels != 1
                    or cover.sample_rate != current["canonical_sample_rate"]
                    or cover.frame_count != current["timeline"]["end_sample"]
                    or cover.frame_count <= 0):
                raise ValidationError("Current Cover identity/format/timeline is inconsistent")
            full = SampleSpan(0, cover.frame_count)
            affected = _overlay_affected_span(geometry, cover.frame_count) if geometry else full
            spans = RepairSpans(affected, full, affected).to_dict()
            matches = [repair for repair in current["repairs"]
                       if repair["base_current_cover_artifact_id"] == artifact["artifact_id"]
                       and repair["base_current_cover_sha256"] == artifact["blob_sha256"]
                       and repair["status"] != "stale_base" and repair["spans"] == spans]
            if len(matches) > 1:
                raise ConflictError("Multiple Overlay Repairs match; refusing to choose")
            created = not matches
            if matches:
                repair = matches[0]
                if repair["strategy"] == "self_donor_micro_repair":
                    raise ConflictError("Existing Overlay Repair does not allow manual Candidate import")
            else:
                before_ids = {repair["repair_id"] for repair in current["repairs"]}
                current = self.create_repair(project_id, {
                    "spans": spans, "label": "Overlay full-project Candidate", "strategy": "voice_conversion"})
                repair = next(repair for repair in current["repairs"] if repair["repair_id"] not in before_ids)
            return {"repair_id": repair["repair_id"], "created": created, "project_id": project_id,
                    "document_revision": current["document_revision"],
                    "head_revision_id": current["history_state"]["head_revision_id"]}

    def full_track_timebase_readiness(self, project_id: str) -> dict[str, Any]:
        return _full_track_timebase_readiness(self.get_project(project_id))

    def create_repair(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        session_requested = payload.get("require_timebase_compatible", False)
        if type(session_requested) is not bool:
            raise ValidationError("require_timebase_compatible must be a boolean")
        if "generation_profile" in payload:
            if payload["generation_profile"] != "vevo2_local" or not session_requested:
                raise ValidationError("Unknown or non-Session generation profile")
        elif "span_controls" in payload:
            raise ValidationError("span_controls require a Local Vevo2 generation profile")
        if session_requested:
            directory = self._project_directory(project_id)
            with self._lock(project_id), _exclusive_project_write_lock(directory / "history" / ".write.lock"):
                return self._create_repair_from_snapshot(project_id, payload, session_requested)
        return self._create_repair_from_snapshot(project_id, payload, session_requested)

    def cancel_draft_repair(self, project_id: str, repair_id: str,
                            payload: dict[str, Any]) -> dict[str, Any]:
        """Remove only an unreferenced current draft from a new history snapshot."""
        if not isinstance(payload, dict):
            raise ValidationError("Repair cancellation requires a Project snapshot")
        expected_revision = payload.get("expected_document_revision")
        expected_head = payload.get("expected_head_revision_id")
        expected_repair_revision = payload.get("expected_repair_revision_sha256")
        if (type(expected_revision) is not int or expected_revision < 0
                or not isinstance(expected_head, str) or not expected_head
                or (expected_repair_revision is not None
                    and (not isinstance(expected_repair_revision, str)
                         or not re.fullmatch(r"[0-9A-F]{64}", expected_repair_revision)))):
            raise ValidationError("Repair cancellation requires a valid Project/Repair snapshot")

        def transform(project: dict[str, Any]) -> None:
            repair = next((item for item in project["repairs"] if item["repair_id"] == repair_id), None)
            if repair is None:
                raise NotFoundError("repair does not exist in the current Project")
            if repair["status"] != "draft":
                raise ConflictError("only a current draft Repair may be cancelled")
            cover_track = project["tracks"]["current_cover"]
            cover = (project["artifacts"].get(cover_track["canonical_artifact_id"])
                     if cover_track else None)
            if (cover is None
                    or repair["base_current_cover_artifact_id"] != cover["artifact_id"]
                    or repair["base_current_cover_sha256"] != cover["blob_sha256"]):
                raise ConflictError("Repair Current Cover identity changed")
            if (expected_repair_revision is not None
                    and expected_repair_revision != repair_revision_sha256(repair)):
                raise ConflictError("Repair intent changed; reload before cancelling")
            if any(item["repair_id"] == repair_id for item in project["candidates"]):
                raise ConflictError("Repair already has a Candidate")
            if any(item["repair_id"] == repair_id for item in project["adoptions"]):
                raise ConflictError("Repair already has an adoption")
            if any(item["target_repair_id"] == repair_id for item in project["guide_artifacts"]):
                raise ConflictError("Repair is referenced by a Guide Artifact")
            if any(record.get("payload", {}).get("repair_id") == repair_id
                   for records in project["quality"].values() if isinstance(records, list)
                   for record in records):
                raise ConflictError("Repair is referenced by quality evidence")
            project["repairs"] = [item for item in project["repairs"] if item["repair_id"] != repair_id]

        return self._mutate(
            project_id, "repair_cancelled", transform,
            expected_head_revision_id=expected_head,
            expected_document_revision=expected_revision,
        )

    def _create_repair_from_snapshot(self, project_id: str, payload: dict[str, Any],
                                     session_requested: bool) -> dict[str, Any]:
        current = self.get_project(project_id)
        if session_requested:
            expected_revision = payload.get("expected_document_revision")
            expected_head = payload.get("expected_head_revision_id")
            expected_artifact = payload.get("expected_current_cover_artifact_id")
            expected_hash = payload.get("expected_current_cover_blob_sha256")
            if (type(expected_revision) is not int or expected_revision < 0
                    or any(not isinstance(value, str) or not value
                           for value in (expected_head, expected_artifact, expected_hash))):
                raise ValidationError("Session Repair requires a complete Project/Current Cover snapshot")
            base_track = current["tracks"]["current_cover"]
            base_artifact = (current["artifacts"].get(base_track["canonical_artifact_id"])
                             if base_track else None)
            if (expected_revision != current["document_revision"]
                    or expected_head != current["history_state"]["head_revision_id"]
                    or not base_artifact
                    or expected_artifact != base_artifact["artifact_id"]
                    or expected_hash != base_artifact["blob_sha256"]):
                raise ConflictError("Session selection is stale; reload the Current Cover and select again")
        if session_requested and not _full_track_timebase_readiness(current)["timebase_compatible"]:
            raise ValidationError("Original and Current Cover do not share the same canonical timebase")
        if current["tracks"]["current_cover"] is None:
            raise ValidationError("Current Cover must be loaded before creating a repair")
        spans = RepairSpans.from_dict(payload.get("spans"))
        if spans.render_span.end_sample > current["timeline"]["end_sample"]:
            raise ValidationError("render_span exceeds Current Cover")
        if "generation_profile" in payload:
            spans = _vevo2_local_session_spans(
                spans, payload.get("span_controls"), rate=current["canonical_sample_rate"],
                total=current["timeline"]["end_sample"],
            )
        base_track = current["tracks"]["current_cover"]
        base_artifact = current["artifacts"][base_track["canonical_artifact_id"]]
        strategy = payload.get("strategy", "voice_conversion")
        alignment_offset = (current["guide_alignment_offset_samples"]
                            if session_requested and strategy == "voice_conversion" else 0)
        if session_requested and strategy == "voice_conversion":
            original_track = current["tracks"]["original_vocal"]
            original_count = current["artifacts"][original_track["canonical_artifact_id"]]["audio"]["sample_count"]
            if (spans.render_span.start_sample + alignment_offset < 0
                    or spans.render_span.end_sample + alignment_offset > original_count):
                raise ValidationError("Aligned Guide render is outside the Original artifact")
        if strategy == "self_donor_micro_repair":
            guide_input_id = base_artifact["artifact_id"]
        else:
            original_track = current["tracks"]["original_vocal"]
            original_candidate_id = original_track["canonical_artifact_id"] if original_track else None
            guide_input_id = (
                original_candidate_id
                if original_candidate_id
                and current["artifacts"][original_candidate_id]["audio"]["sample_count"]
                >= spans.render_span.end_sample + alignment_offset
                else None
            )
        guide_input_hash = (
            current["artifacts"][guide_input_id]["blob_sha256"] if guide_input_id else None
        )
        repair = make_repair(
            spans=spans,
            label=payload.get("label", ""),
            issue_type=payload.get("issue_type", "pronunciation"),
            target_text=payload.get("target_text", ""),
            strategy=strategy,
            base_current_cover_artifact_id=base_artifact["artifact_id"],
            base_current_cover_sha256=base_artifact["blob_sha256"],
            guide_source_input_artifact_id=guide_input_id,
            guide_source_input_sha256=guide_input_hash,
            guide_alignment_offset_samples=alignment_offset,
        )

        def transform(project: dict[str, Any]) -> None:
            project["repairs"].append(repair)

        return self._mutate(
            project_id,
            "repair_created",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )

    def import_candidate(self, project_id: str, repair_id: str, payload: bytes, filename: str) -> dict[str, Any]:
        current = self.get_project(project_id)
        repair = next((item for item in current["repairs"] if item["repair_id"] == repair_id), None)
        if repair is None:
            raise NotFoundError("repair does not exist")
        if repair.get("status") == "stale_base":
            raise ConflictError("repair is bound to an older Current Cover; create a new repair revision")
        if repair.get("strategy") == "self_donor_micro_repair":
            raise ConflictError(
                "self-donor Repairs require the verified self-donor publication path; manual import is forbidden"
            )
        guide_source = repair["guide_source"]
        guide_record_id = guide_source.get("guide_artifact_id")
        if guide_record_id is not None:
            guide_record = next(
                (
                    item
                    for item in current["guide_artifacts"]
                    if item.get("guide_artifact_id") == guide_record_id
                ),
                None,
            )
            if (
                guide_record is None
                or guide_record.get("target_repair_revision_sha256")
                != repair_revision_sha256(repair)
            ):
                raise ConflictError("selected Guide Artifact targets an older Repair revision")
        elif guide_source.get("source_kind") != "original_vocal" and not guide_source.get("confirmed"):
            raise ConflictError("Repair Guide Source must be reselected and confirmed")
        spans = RepairSpans.from_dict(repair["spans"])
        preview = canonicalize(decode_pcm16_wav(payload), current["canonical_sample_rate"])
        allowed_lengths = {spans.render_span.length, current["timeline"]["end_sample"]}
        if preview.frame_count not in allowed_lengths:
            raise ValidationError(
                "candidate must match render_span length or the full project length",
                details={
                    "candidate_samples": preview.frame_count,
                    "render_samples": spans.render_span.length,
                    "project_samples": current["timeline"]["end_sample"],
                },
            )
        store = ArtifactStore(self._project_directory(project_id))
        source, canonical = store.ingest_wav(
            payload,
            filename=filename,
            canonical_sample_rate=current["canonical_sample_rate"],
            purpose=f"manual_candidate:{repair_id}",
        )
        audio = store.read_audio(canonical)
        if audio.frame_count == current["timeline"]["end_sample"]:
            audio = slice_audio(audio, spans.render_span)
            render_artifact = store.store_generated_wav(
                audio,
                purpose=f"manual_candidate_clip:{repair_id}",
                derivation={
                    "operation": "non_destructive_slice",
                    "source_artifact_id": canonical["artifact_id"],
                    "source_blob_sha256": canonical["blob_sha256"],
                    "project_span": spans.render_span.to_dict(),
                },
            )
        elif audio.frame_count == spans.render_span.length:
            render_artifact = canonical
        candidate = {
            "candidate_id": new_id("candidate"),
            "repair_id": repair_id,
            "repair_revision_sha256": repair_revision_sha256(repair),
            "artifact_id": render_artifact["artifact_id"],
            "producer": {"kind": "manual_import", "adapter_id": None, "model_hash": None},
            "base_current_cover_artifact_id": repair["base_current_cover_artifact_id"],
            "base_current_cover_sha256": repair["base_current_cover_sha256"],
            "guide_source_artifact_id": repair["guide_source"].get("resolved_audio_artifact_id"),
            "guide_artifact_id": repair["guide_source"].get("guide_artifact_id"),
            "render_span": spans.render_span.to_dict(),
            "composition_time_map": {
                "knots": [
                    {"project_sample": spans.render_span.start_sample, "artifact_sample": 0},
                    {
                        "project_sample": spans.render_span.end_sample,
                        "artifact_sample": spans.render_span.length,
                    },
                ],
                "interpolation": "linear_monotonic",
                "extrapolation": "forbidden",
            },
            "status": "available",
            "created_at": utc_now(),
        }

        def transform(project: dict[str, Any]) -> None:
            for artifact in (source, canonical, render_artifact):
                project["artifacts"][artifact["artifact_id"]] = artifact
            project["candidates"].append(candidate)

        return self._mutate(
            project_id,
            "candidate_imported",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )

    def match_candidate_volume(
        self, project_id: str, candidate_id: str, payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Explicitly derive an unadopted WAV; never alter the raw Candidate or base.

        Use the requested dB, or semantic RMS when no dB is supplied. Composition
        still edits only blend. Clipping is rejected, not silently limited.
        """
        revision, head, gain_db = self._candidate_volume_request(payload)
        write_lock = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(write_lock):
            current = self.get_project(project_id)
            if (current["document_revision"] != revision
                    or current["history_state"]["head_revision_id"] != head):
                raise ConflictError("Projectが変更されています。再読み込みしてから音量補正してください")
            source, repair, adjusted, evidence = self._candidate_volume_audio(
                project_id, current, candidate_id, gain_db)
            store = ArtifactStore(self._project_directory(project_id))
            if adjusted.samples == store.read_audio(current["artifacts"][source["artifact_id"]]).samples:
                raise ValidationError("この設定では音声が変わりません。元の候補をそのまま使えます")
            artifact = store.store_generated_wav(
                adjusted, purpose=f"volume_matched_candidate:{repair['repair_id']}",
                derivation={"operation": "candidate_gain", **evidence},
            )
            candidate = copy.deepcopy(source)
            candidate.update({
                "candidate_id": new_id("candidate"), "artifact_id": artifact["artifact_id"],
                "producer": {"kind": "manual_import", "adapter_id": None, "model_hash": None,
                             "volume_match": evidence},
                "status": "available", "created_at": utc_now(),
            })

            def transform(project: dict[str, Any]) -> None:
                project["artifacts"][artifact["artifact_id"]] = artifact
                project["candidates"].append(candidate)

            return self._mutate(
                project_id, "candidate_imported", transform,
                expected_head_revision_id=head, expected_document_revision=revision,
            )

    @staticmethod
    def _candidate_volume_request(payload: dict[str, Any]) -> tuple[int, str, float | None]:
        required = {"document_revision", "head_revision_id"}
        if not isinstance(payload, dict) or not required <= set(payload) or set(payload) - required - {"gain_db"}:
            raise ValidationError("音量補正には現在のProject revision/headが必要です")
        revision, head = payload["document_revision"], payload["head_revision_id"]
        if type(revision) is not int or revision < 0 or not isinstance(head, str) or not head:
            raise ValidationError("音量補正のProject revision/headが不正です")
        gain_db = payload.get("gain_db")
        if "gain_db" in payload and (type(gain_db) not in (int, float)
                or not -24 <= gain_db <= 24 or not isfinite(gain_db)):
            raise ValidationError("音量は-24〜+24 dBの数値で指定してください")
        return revision, head, gain_db

    def preview_candidate_volume(
        self, project_id: str, candidate_id: str, payload: dict[str, Any],
    ) -> tuple[bytes, float]:
        """Read-only Context B at a chosen gain; no blob or Project publication.

        Auto suggest rounds to the UI's 0.1 dB grid, then uses the same explicit
        dB calculation as saving. Thus the returned PCM is the later export PCM.
        """
        revision, head, gain_db = self._candidate_volume_request(payload)
        write_lock = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(write_lock):
            current = self.get_project(project_id)
            if (current["document_revision"] != revision
                    or current["history_state"]["head_revision_id"] != head):
                raise ConflictError("Projectが変更されています。再読み込みしてから音量補正してください")
            source, repair, adjusted, evidence = self._candidate_volume_audio(
                project_id, current, candidate_id, gain_db, quantize_auto=True)
            store = ArtifactStore(self._project_directory(project_id))
            repairs = {item["repair_id"]: item for item in current["repairs"]}
            candidates = {item["candidate_id"]: item for item in current["candidates"]}
            adopted = [AdoptedCandidate(
                item["candidate_id"], store.read_audio(current["artifacts"][
                    candidates[item["candidate_id"]]["artifact_id"]]),
                RepairSpans.from_dict(repairs[item["repair_id"]]["spans"]))
                for item in current["adoptions"]]
            hypothetical = AdoptedCandidate(source["candidate_id"], adjusted,
                                            RepairSpans.from_dict(repair["spans"]))
            audio = compose_candidates(store.read_audio(self._artifact_for_track(current, "current_cover")),
                                       [*adopted, hypothetical])
            return encode_pcm16_wav(audio), evidence["gain_db"]

    def _candidate_volume_audio(
        self, project_id: str, current: dict[str, Any], candidate_id: str,
        gain_db: float | None, *, quantize_auto: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], PCM16Audio, dict[str, Any]]:
        source, repair = self._adoption_eligible_candidate(current, candidate_id, allow_margin_overlap=True)
        if any(item["repair_id"] == repair["repair_id"] for item in current["adoptions"]):
            raise ConflictError("音量補正は採用前に行ってください。採用済みの音声は変更しません")
        if source.get("producer", {}).get("kind") == "no_op":
            raise ConflictError("NO_OPは元音声をそのまま保持します")
        base = self._artifact_for_track(current, "current_cover")
        if (repair["base_current_cover_artifact_id"] != base["artifact_id"]
                or source["base_current_cover_artifact_id"] != base["artifact_id"]
                or source["base_current_cover_sha256"] != base["blob_sha256"]):
            raise ConflictError("CandidateのCurrent Cover identityが一致しません")
        spans = RepairSpans.from_dict(repair["spans"])
        store = ArtifactStore(self._project_directory(project_id))
        source_artifact = current["artifacts"][source["artifact_id"]]
        clip, cover = store.read_audio(source_artifact), store.read_audio(base)
        if (clip.channels != 1 or cover.channels != 1
                or clip.sample_rate != current["canonical_sample_rate"]
                or cover.sample_rate != clip.sample_rate
                or clip.frame_count != spans.render_span.length
                or cover.frame_count != current["timeline"]["end_sample"]):
            raise ValidationError("音量補正の音声形式・長さが一致しません")
        semantic = spans.semantic_span
        start = semantic.start_sample - spans.render_span.start_sample
        end = semantic.end_sample - spans.render_span.start_sample
        reference_energy = sum(value * value for value in
                               cover.samples[semantic.start_sample:semantic.end_sample])
        candidate_energy = sum(value * value for value in clip.samples[start:end])
        if gain_db is None and (not reference_energy or not candidate_energy):
            raise ValidationError("修復区間が無音のため、音量を安全に合わせられません")
        mode = "semantic_rms" if gain_db is None else "manual_db"
        if gain_db is None:
            gain = sqrt(reference_energy / candidate_energy)
            gain_db = 20 * log10(gain)
            if quantize_auto:
                gain_db = round(gain_db, 1)
                if not -24 <= gain_db <= 24:
                    raise ValidationError("自動合わせが±24 dBを超えます。手動で調整してください")
                gain = 10 ** (gain_db / 20)
        else:
            gain = 10 ** (gain_db / 20)
        adjusted_samples = array("h")
        for value in clip.samples:
            scaled = round(value * gain)
            if not -32768 <= scaled <= 32767:
                raise ValidationError("この音量では音割れします。音量を下げてください。保存はしていません")
            adjusted_samples.append(scaled)
        evidence = {
            "source_candidate_id": candidate_id,
            "source_artifact_id": source_artifact["artifact_id"],
            "source_blob_sha256": source_artifact["blob_sha256"],
            "reference_artifact_id": base["artifact_id"],
            "reference_blob_sha256": base["blob_sha256"],
            "measurement_span": semantic.to_dict(),
            "reference_rms": sqrt(reference_energy / semantic.length),
            "candidate_rms": sqrt(candidate_energy / semantic.length),
            "gain_mode": mode,
            "gain_db": gain_db,
            "gain_linear": gain,
            "rounding": "round_half_to_even",
            "clipping": "reject",
        }
        return source, repair, PCM16Audio(clip.sample_rate, 1, adjusted_samples), evidence

    def publish_verified_adapter_candidate(
        self,
        request: VoiceConversionRequest | SingingSynthesisRequest,
        result: AdapterResult,
        verified_output: VerifiedCandidateOutput,
        *,
        repair_id: str,
        guide_source_artifact_id: str,
        producer: dict[str, Any],
    ) -> str:
        """Atomically publish one host-verified adapter result into Phase 1 state."""

        if not isinstance(request, FrozenAdapterRequest) or request.project_id == "":
            raise ValidationError("verified Candidate request is invalid")
        if not isinstance(producer, dict) or producer.get("kind") != "adapter_generated":
            raise ValidationError("verified Candidate producer snapshot is invalid")
        job_id = producer.get("job_id")
        if not isinstance(job_id, str):
            raise ValidationError("verified Candidate producer requires a job ID")
        verified_again = validate_candidate_handoff(request, result, verified_output.audio.wav_bytes)
        render = request.spans.render_span
        expected_time_map = TimeMap(
            (
                TimeMapKnot(render.start_sample, 0),
                TimeMapKnot(render.end_sample, render.length),
            )
        )
        if (
            result.time_map != expected_time_map
            or verified_again.audio.sample_count != render.length
            or verified_again.audio.sha256 != verified_output.audio.sha256
        ):
            raise ValidationError("verified Candidate must use exact Phase 1 identity alignment")

        current = self.get_project(request.project_id)
        existing = next(
            (
                item
                for item in current["candidates"]
                if item.get("producer", {}).get("job_id") == job_id
            ),
            None,
        )
        if existing is not None:
            if existing.get("producer", {}).get("output_sha256") != verified_output.audio.sha256:
                raise ConflictError("generation job ID is already bound to another Candidate output")
            return existing["candidate_id"]

        repair = next((item for item in current["repairs"] if item["repair_id"] == repair_id), None)
        if repair is None:
            raise NotFoundError("Repair Region no longer exists")
        if (
            current["project_id"] != request.project_id
            or current["canonical_sample_rate"] != request.canonical_sample_rate
            or current["timeline"]["end_sample"] != request.project_sample_count
            or repair_revision_sha256(repair) != request.repair_revision_id
            or RepairSpans.from_dict(repair["spans"]) != request.spans
            or repair.get("status") == "stale_base"
        ):
            raise ConflictError("Project or Repair intent changed while Candidate generation was running")
        active_base_id = current["tracks"]["current_cover"]["canonical_artifact_id"]
        active_base = current["artifacts"][active_base_id]
        local_scope = (isinstance(request, VoiceConversionRequest)
                       and json.loads(request.parameters_json).get("input_scope") == "repair_render")
        if (
            repair["base_current_cover_artifact_id"] != active_base_id
            or repair["base_current_cover_sha256"] != active_base["blob_sha256"]
            or (not local_scope and active_base["blob_sha256"] not in {
                digest for _, digest in request.input_artifact_hashes})
        ):
            raise ConflictError("Candidate base Current Cover binding is stale")
        resolved_guide_id = repair["guide_source"].get("resolved_audio_artifact_id")
        if resolved_guide_id != guide_source_artifact_id or resolved_guide_id not in current["artifacts"]:
            raise ConflictError("Candidate Guide Source binding is stale")
        resolved_guide = current["artifacts"][resolved_guide_id]
        if isinstance(request, VoiceConversionRequest) and (
            request.content_source_artifact_hash != resolved_guide["blob_sha256"]
        ):
            if not local_scope:
                raise ConflictError("Candidate Guide Source hash differs from the frozen request")

        if local_scope:
            from .quality import pcm_sha256

            frozen = json.loads(request.parameters_json).get("frozen_inputs")
            bindings = producer.get("input_bindings")
            if (not isinstance(frozen, dict) or not isinstance(bindings, dict)
                    or frozen.get("repair_id") != repair_id
                    or frozen.get("guide_artifact_id") != resolved_guide_id
                    or frozen.get("guide_blob_sha256") != resolved_guide["blob_sha256"]
                    or frozen.get("target_artifact_id") != active_base_id
                    or frozen.get("target_blob_sha256") != active_base["blob_sha256"]
                    or producer.get("input_scope") != "repair_render"
                    or bindings.get("frozen_full") != frozen):
                raise ConflictError("Local Candidate frozen full-input binding changed")
            input_store = ArtifactStore(self._project_directory(request.project_id))
            try:
                frozen_guide = input_store.read_audio(resolved_guide)
                guide_span = resolve_frozen_guide_render_span(repair, frozen_guide.frame_count)
                guide_local = slice_audio(frozen_guide, guide_span)
                target_local = slice_audio(input_store.read_audio(active_base), render)
            except ValidationError as exc:
                raise ConflictError("Local Candidate render exceeds frozen full inputs") from exc
            local_bytes = {"guide": encode_pcm16_wav(guide_local),
                           "target": encode_pcm16_wav(target_local)}
            local_hashes = {role: sha256(payload).hexdigest().upper()
                            for role, payload in local_bytes.items()}
            local_pcm_hashes = {"guide": pcm_sha256(guide_local),
                                "target": pcm_sha256(target_local)}
            if (dict(request.input_artifact_hashes) != local_hashes
                    or dict(request.input_artifact_sample_counts) != {
                        "guide": render.length, "target": render.length}
                    or request.content_source_artifact_hash != local_hashes["guide"]
                    or request.reference_voice_artifact_hash != local_hashes["target"]
                    or frozen.get("guide_pcm_sha256") != local_pcm_hashes["guide"]
                    or frozen.get("target_pcm_sha256") != local_pcm_hashes["target"]
                    or bindings.get("local_wav_sha256") != local_hashes
                    or bindings.get("local_sample_count") != render.length
                    or bindings.get("spans") != request.spans.to_dict()):
                raise ConflictError("Local Candidate inputs differ from frozen full-artifact slices")

        artifact_store = ArtifactStore(self._project_directory(request.project_id))
        artifact = artifact_store.store_verified_wav_bytes(
            verified_output.audio.wav_bytes,
            purpose=f"adapter_candidate:{repair_id}",
            expected_sha256=verified_output.audio.sha256,
            derivation={
                "operation": "verified_adapter_generation",
                "job_id": job_id,
                "request_manifest_sha256": verified_output.request_manifest_sha256,
                "execution_record_sha256": producer.get("execution_record_sha256"),
            },
        )
        if (
            artifact["audio"]["sample_rate"] != current["canonical_sample_rate"]
            or artifact["audio"]["channels"] != 1
            or artifact["audio"]["sample_count"] != render.length
        ):
            raise ValidationError("verified Candidate artifact format is invalid")

        candidate_id = new_id("candidate")
        candidate = {
            "candidate_id": candidate_id,
            "repair_id": repair_id,
            "repair_revision_sha256": request.repair_revision_id,
            "artifact_id": artifact["artifact_id"],
            "producer": copy.deepcopy(producer),
            "base_current_cover_artifact_id": repair["base_current_cover_artifact_id"],
            "base_current_cover_sha256": repair["base_current_cover_sha256"],
            "guide_source_artifact_id": resolved_guide_id,
            "guide_artifact_id": repair["guide_source"].get("guide_artifact_id"),
            "render_span": render.to_dict(),
            "composition_time_map": {
                "knots": [
                    {"project_sample": render.start_sample, "artifact_sample": 0},
                    {"project_sample": render.end_sample, "artifact_sample": render.length},
                ],
                "interpolation": "linear_monotonic",
                "extrapolation": "forbidden",
            },
            "status": "available",
            "created_at": utc_now(),
        }

        def transform(project: dict[str, Any]) -> None:
            if any(item.get("producer", {}).get("job_id") == job_id for item in project["candidates"]):
                raise ConflictError("generation job already published a Candidate")
            project["artifacts"][artifact["artifact_id"]] = artifact
            project["candidates"].append(candidate)

        self._mutate(
            request.project_id,
            "adapter_candidate_published",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )
        return candidate_id

    def publish_verified_delta_candidate(
        self,
        request: VoiceConversionRequest,
        verified_delta_candidate: object,
        *,
        repair_id: str,
        guide_source_artifact_id: str,
    ) -> str:
        """Publish one Fake-Runner-bound, host-verified dry-vocal delta crop."""

        # Local import keeps Phase 1 startup independent from Phase 2 modules.
        from .generation.delta_publish import VerifiedDeltaCandidate

        if not isinstance(request, VoiceConversionRequest) or not isinstance(
            verified_delta_candidate, VerifiedDeltaCandidate
        ):
            raise ValidationError("verified delta Candidate handoff is invalid")
        publication = verified_delta_candidate.publication
        render = request.spans.render_span
        if (
            publication.request_id != request.request_id
            or publication.repair_region_id != repair_id
            or publication.render_span != render
            or publication.candidate_sample_count != render.length
            or publication.candidate_sample_rate != request.canonical_sample_rate
            or publication.candidate_channels != 1
        ):
            raise ValidationError("delta Candidate publication differs from the frozen request")

        current = self.get_project(request.project_id)
        existing = next(
            (
                item
                for item in current["candidates"]
                if item.get("producer", {}).get("delta_publication_sha256") == publication.sha256()
            ),
            None,
        )
        if existing is not None:
            if existing.get("producer", {}).get("output_sha256") != publication.candidate_output_sha256:
                raise ConflictError("delta publication is already bound to another Candidate output")
            return existing["candidate_id"]

        repair = next((item for item in current["repairs"] if item["repair_id"] == repair_id), None)
        if repair is None:
            raise NotFoundError("Repair Region no longer exists")
        if (
            current["canonical_sample_rate"] != request.canonical_sample_rate
            or current["timeline"]["end_sample"] != request.project_sample_count
            or repair_revision_sha256(repair) != request.repair_revision_id
            or RepairSpans.from_dict(repair["spans"]) != request.spans
            or repair.get("status") == "stale_base"
        ):
            raise ConflictError("Project or Repair intent changed before delta Candidate publication")
        active_base_id = current["tracks"]["current_cover"]["canonical_artifact_id"]
        active_base = current["artifacts"][active_base_id]
        if (
            repair["base_current_cover_artifact_id"] != active_base_id
            or repair["base_current_cover_sha256"] != active_base["blob_sha256"]
            or publication.base_audio_sha256 != active_base["blob_sha256"]
            or publication.base_audio_span != SampleSpan(0, current["timeline"]["end_sample"])
            or active_base["blob_sha256"] not in {digest for _, digest in request.input_artifact_hashes}
        ):
            raise ConflictError("delta Candidate base Current Cover binding is stale")
        resolved_guide_id = repair["guide_source"].get("resolved_audio_artifact_id")
        if resolved_guide_id != guide_source_artifact_id or resolved_guide_id not in current["artifacts"]:
            raise ConflictError("delta Candidate Guide Source binding is stale")
        if request.content_source_artifact_hash != current["artifacts"][resolved_guide_id]["blob_sha256"]:
            raise ConflictError("delta Candidate Guide Source hash differs from the frozen request")

        store = ArtifactStore(self._project_directory(request.project_id))
        artifact = store.store_verified_wav_bytes(
            verified_delta_candidate.wav_bytes,
            purpose=f"verified_delta_candidate:{repair_id}",
            expected_sha256=publication.candidate_output_sha256,
            derivation={
                "operation": "verified_delta_reinsertion_crop",
                "job_id": publication.job_id,
                "delta_manifest_sha256": publication.delta_manifest_sha256,
                "delta_output_sha256": publication.delta_output_sha256,
                "delta_publication_sha256": publication.sha256(),
                "execution_record_sha256": publication.repaired_lead_execution_record_sha256,
            },
        )
        if (
            artifact["audio"]["sample_rate"] != current["canonical_sample_rate"]
            or artifact["audio"]["channels"] != 1
            or artifact["audio"]["sample_count"] != render.length
        ):
            raise ValidationError("verified delta Candidate artifact format is invalid")

        producer = {
            "kind": "verified_delta_reinsertion",
            "job_id": publication.job_id,
            "request_id": publication.request_id,
            "delta_publication_sha256": publication.sha256(),
            "delta_manifest_sha256": publication.delta_manifest_sha256,
            "delta_output_sha256": publication.delta_output_sha256,
            "execution_record_sha256": publication.repaired_lead_execution_record_sha256,
            "output_sha256": publication.candidate_output_sha256,
            "checkpoint_loading_permitted": False,
            "production_approved": False,
        }
        candidate_id = new_id("candidate")
        candidate = {
            "candidate_id": candidate_id,
            "repair_id": repair_id,
            "repair_revision_sha256": request.repair_revision_id,
            "artifact_id": artifact["artifact_id"],
            "producer": producer,
            "base_current_cover_artifact_id": repair["base_current_cover_artifact_id"],
            "base_current_cover_sha256": repair["base_current_cover_sha256"],
            "guide_source_artifact_id": resolved_guide_id,
            "guide_artifact_id": repair["guide_source"].get("guide_artifact_id"),
            "render_span": render.to_dict(),
            "composition_time_map": {
                "knots": [
                    {"project_sample": render.start_sample, "artifact_sample": 0},
                    {"project_sample": render.end_sample, "artifact_sample": render.length},
                ],
                "interpolation": "linear_monotonic",
                "extrapolation": "forbidden",
            },
            "status": "available",
            "created_at": utc_now(),
        }

        def transform(project: dict[str, Any]) -> None:
            if any(
                item.get("producer", {}).get("delta_publication_sha256") == publication.sha256()
                for item in project["candidates"]
            ):
                raise ConflictError("delta publication was concurrently published")
            project["artifacts"][artifact["artifact_id"]] = artifact
            project["candidates"].append(candidate)

        self._mutate(
            request.project_id,
            "delta_candidate_published",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )
        return candidate_id

    def publish_no_op_candidate(
        self,
        project_id: str,
        repair_id: str,
        *,
        evaluator_version: str = "vocal-repairer.quality.no-op/1",
        threshold_profile_version: str = "uncalibrated/1",
    ) -> str:
        """Publish the current signal as a first-class, zero-delta Candidate.

        The persisted Candidate uses the existing Phase 1 lifecycle and schema.
        Phase 2-B quality artifacts are stored as immutable producer evidence;
        no parallel Candidate or Artifact store is introduced.
        """

        # Local import keeps Phase 1 startup independent from Phase 2 quality code.
        from .quality import build_no_op_evidence

        if not isinstance(evaluator_version, str) or not evaluator_version.strip():
            raise ValidationError("NO_OP evaluator version is required")
        if not isinstance(threshold_profile_version, str) or not threshold_profile_version.strip():
            raise ValidationError("NO_OP threshold profile version is required")
        current = self.get_project(project_id)
        repair = next((item for item in current["repairs"] if item["repair_id"] == repair_id), None)
        if repair is None:
            raise NotFoundError("Repair Region no longer exists")
        if repair.get("status") == "stale_base":
            raise ConflictError("NO_OP cannot target a stale Repair Region")
        active_track = current["tracks"]["current_cover"]
        if active_track is None:
            raise NotFoundError("Current Cover has not been loaded")
        base_artifact_id = active_track["canonical_artifact_id"]
        base_artifact = current["artifacts"][base_artifact_id]
        revision_sha256 = repair_revision_sha256(repair)
        existing = next(
            (
                item
                for item in current["candidates"]
                if item.get("producer", {}).get("kind") == "no_op"
                and item.get("repair_id") == repair_id
                and item.get("repair_revision_sha256") == revision_sha256
                and item.get("base_current_cover_sha256") == base_artifact["blob_sha256"]
            ),
            None,
        )
        if existing is not None:
            report = existing.get("producer", {}).get("quality_report", {})
            if (
                report.get("evaluator_version") != evaluator_version
                or report.get("gate_results", {}).get("threshold_profile_version")
                != threshold_profile_version
            ):
                raise ConflictError("NO_OP Candidate already exists with another quality profile")
            return existing["candidate_id"]
        if (
            repair.get("base_current_cover_artifact_id") != base_artifact_id
            or repair.get("base_current_cover_sha256") != base_artifact["blob_sha256"]
        ):
            raise ConflictError("NO_OP Repair Region base is stale")

        spans = RepairSpans.from_dict(repair["spans"])
        store = ArtifactStore(self._project_directory(project_id))
        base_audio = store.read_audio(base_artifact)
        render_audio = slice_audio(base_audio, spans.render_span)
        candidate_id = new_id("candidate")
        execution_id = new_id("execution")
        no_op, quality_report = build_no_op_evidence(
            base_audio,
            candidate_id=candidate_id,
            execution_id=execution_id,
            original_artifact_id=base_artifact_id,
            spans=spans,
            evaluator_version=evaluator_version,
            threshold_profile_version=threshold_profile_version,
        )
        artifact = store.store_generated_wav(
            render_audio,
            purpose=f"no_op_candidate:{repair_id}",
            derivation={
                "operation": "no_op_render_identity",
                "source_artifact_id": base_artifact_id,
                "source_blob_sha256": base_artifact["blob_sha256"],
                "project_span": spans.render_span.to_dict(),
                "quality_input_pcm_sha256": quality_report.input_hash,
            },
        )
        producer = {
            "kind": "no_op",
            "execution_id": execution_id,
            "output_sha256": artifact["blob_sha256"],
            "no_op_evidence": no_op.to_dict(),
            "quality_report": quality_report.to_dict(),
            "checkpoint_loading_permitted": False,
            "production_approved": False,
        }
        candidate = {
            "candidate_id": candidate_id,
            "repair_id": repair_id,
            "repair_revision_sha256": revision_sha256,
            "artifact_id": artifact["artifact_id"],
            "producer": producer,
            "base_current_cover_artifact_id": base_artifact_id,
            "base_current_cover_sha256": base_artifact["blob_sha256"],
            "guide_source_artifact_id": repair["guide_source"].get("resolved_audio_artifact_id"),
            "guide_artifact_id": repair["guide_source"].get("guide_artifact_id"),
            "render_span": spans.render_span.to_dict(),
            "composition_time_map": {
                "knots": [
                    {"project_sample": spans.render_span.start_sample, "artifact_sample": 0},
                    {"project_sample": spans.render_span.end_sample, "artifact_sample": spans.render_span.length},
                ],
                "interpolation": "linear_monotonic",
                "extrapolation": "forbidden",
            },
            "status": "available",
            "created_at": utc_now(),
        }

        def transform(project: dict[str, Any]) -> None:
            if any(
                item.get("producer", {}).get("kind") == "no_op"
                and item.get("repair_id") == repair_id
                and item.get("repair_revision_sha256") == revision_sha256
                and item.get("base_current_cover_sha256") == base_artifact["blob_sha256"]
                for item in project["candidates"]
            ):
                raise ConflictError("NO_OP Candidate was concurrently published")
            project["artifacts"][artifact["artifact_id"]] = artifact
            project["candidates"].append(candidate)

        self._mutate(
            project_id,
            "no_op_candidate_published",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )
        return candidate_id

    def publish_self_donor_candidate(
        self,
        project_id: str,
        repair_id: str,
        publication: object,
        wav_bytes: bytes,
    ) -> str:
        """Publish one verified, unblended render-local Self-Donor Candidate.

        This path is intentionally separate from the Fake-Runner-only delta
        publisher.  Phase 1 composition applies the outer blend envelope once;
        the publication proves that result is sample-identical to the canonical
        delta reinsertion equation before persistence.
        """

        from .quality import pcm_sha256
        from .self_donor import (
            SelfDonorCandidatePublication,
            validate_self_donor_locality,
        )

        if not isinstance(publication, SelfDonorCandidatePublication):
            raise ValidationError("self-donor publication must use the typed contract")
        if not isinstance(wav_bytes, bytes):
            raise ValidationError("self-donor Candidate must be PCM WAV bytes")
        current = self.get_project(project_id)
        repair = next((item for item in current["repairs"] if item["repair_id"] == repair_id), None)
        if repair is None:
            raise NotFoundError("Repair Region does not exist")
        if repair.get("status") == "stale_base":
            raise ConflictError("self-donor Candidate cannot target a stale Repair Region")
        if repair.get("strategy") != "self_donor_micro_repair":
            raise ConflictError("self-donor Candidate requires a self-donor Repair strategy")
        if publication.repair_id != repair_id or publication.repair_revision_sha256 != repair_revision_sha256(repair):
            raise ConflictError("self-donor publication targets another Repair revision")
        spans = RepairSpans.from_dict(repair["spans"])
        if publication.spans.repair_spans != spans:
            raise ConflictError("self-donor publication spans differ from the Repair intent")
        guide = repair.get("guide_source", {})
        if (
            guide.get("source_kind") != "current_cover_self_donor"
            or guide.get("resolved_audio_artifact_id") != repair.get("base_current_cover_artifact_id")
            or not guide.get("confirmed")
        ):
            raise ConflictError("self-donor Repair is not bound to its frozen Current Cover")
        base_id = repair["base_current_cover_artifact_id"]
        base_artifact = current["artifacts"][base_id]
        if (
            publication.base_current_cover_artifact_id != base_id
            or publication.base_current_cover_artifact_sha256 != base_artifact["blob_sha256"]
        ):
            raise ConflictError("self-donor publication base identity mismatch")
        store = ArtifactStore(self._project_directory(project_id))
        base_audio = store.read_audio(base_artifact)
        if pcm_sha256(base_audio) != publication.base_current_cover_pcm_sha256:
            raise ConflictError("self-donor publication base PCM identity mismatch")
        candidate_audio = decode_pcm16_wav(wav_bytes)
        if (
            candidate_audio.sample_rate != current["canonical_sample_rate"]
            or candidate_audio.channels != 1
            or candidate_audio.frame_count != spans.render_span.length
            or pcm_sha256(candidate_audio) != publication.candidate_render_pcm_sha256
        ):
            raise ValidationError("self-donor render Candidate format, length, or PCM hash mismatch")
        preview = compose_candidates(
            base_audio,
            (AdoptedCandidate(publication.candidate_id, candidate_audio, spans),),
        )
        if pcm_sha256(preview) != publication.full_preview_pcm_sha256:
            raise ValidationError("self-donor full composition hash mismatch")
        locality = validate_self_donor_locality(base_audio, preview, plan=publication.spans)
        if (
            not locality.outside_sample_equal
            or locality.max_abs_error_outside != 0
            or locality.rms_error_outside != 0.0
            or locality.actual_edit_span != publication.actual_edit_span
        ):
            raise ValidationError("self-donor locality or actual edit evidence mismatch")
        existing = next(
            (
                item
                for item in current["candidates"]
                if item.get("producer", {}).get("self_donor_publication_sha256")
                == publication.publication_sha256
            ),
            None,
        )
        if existing is not None:
            if existing.get("candidate_id") != publication.candidate_id:
                raise ConflictError("self-donor publication identity was reused by another Candidate")
            return existing["candidate_id"]
        if any(item.get("candidate_id") == publication.candidate_id for item in current["candidates"]):
            raise ConflictError("self-donor Candidate ID already exists")
        artifact = store.store_verified_wav_bytes(
            wav_bytes,
            purpose=f"self_donor_candidate:{repair_id}",
            expected_sha256=publication.candidate_render_wav_sha256,
            derivation={
                "operation": "self_donor_model_free_render_signal",
                "base_current_cover_artifact_id": base_id,
                "base_current_cover_sha256": base_artifact["blob_sha256"],
                "self_donor_publication_sha256": publication.publication_sha256,
                "algorithm_id": publication.algorithm_id,
                "parameter_sha256": publication.parameter_sha256,
                "actual_edit_span": publication.actual_edit_span.to_dict(),
            },
        )
        producer = {
            "kind": "self_donor_micro_repair",
            "strategy": publication.strategy,
            "execution_id": publication.execution_id,
            "self_donor_publication_sha256": publication.publication_sha256,
            "publication": publication.to_dict(),
            "locality_report": locality.to_dict(),
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
            "network_isolation": "PARTIAL_BLOCKED",
            "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        }
        candidate = {
            "candidate_id": publication.candidate_id,
            "repair_id": repair_id,
            "repair_revision_sha256": publication.repair_revision_sha256,
            "artifact_id": artifact["artifact_id"],
            "producer": producer,
            "base_current_cover_artifact_id": base_id,
            "base_current_cover_sha256": base_artifact["blob_sha256"],
            "guide_source_artifact_id": base_id,
            "guide_artifact_id": None,
            "render_span": spans.render_span.to_dict(),
            "composition_time_map": {
                "knots": [
                    {"project_sample": spans.render_span.start_sample, "artifact_sample": 0},
                    {
                        "project_sample": spans.render_span.end_sample,
                        "artifact_sample": spans.render_span.length,
                    },
                ],
                "interpolation": "linear_monotonic",
                "extrapolation": "forbidden",
            },
            "status": "available",
            "created_at": publication.created_at,
        }

        def transform(project: dict[str, Any]) -> None:
            if any(
                item.get("producer", {}).get("self_donor_publication_sha256")
                == publication.publication_sha256
                for item in project["candidates"]
            ):
                raise ConflictError("self-donor publication was concurrently published")
            project["artifacts"][artifact["artifact_id"]] = artifact
            project["candidates"].append(candidate)

        self._mutate(
            project_id,
            "self_donor_candidate_published",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )
        return publication.candidate_id

    def publish_multi_reference_self_donor_candidate(
        self,
        project_id: str,
        repair_id: str,
        publication: object,
        wav_bytes: bytes,
    ) -> str:
        """Publish a target-waveform-only Phase 2-I timing Candidate.

        Reference recordings are hash-bound evidence only.  This method accepts
        only the render-local TARGET_CONVERTED signal, applies the Phase 1 outer
        blend exactly once, and verifies sample equality outside ``blend_span``
        before storing the Candidate.
        """

        from .multi_reference import (
            MultiReferenceCandidatePublication,
            MultiReferenceRole,
            validate_multi_reference_locality,
        )
        from .quality import pcm_sha256

        if not isinstance(publication, MultiReferenceCandidatePublication):
            raise ValidationError("multi-reference publication must use the typed contract")
        if not isinstance(wav_bytes, bytes):
            raise ValidationError("multi-reference Candidate must be PCM WAV bytes")
        current = self.get_project(project_id)
        repair = next((item for item in current["repairs"] if item["repair_id"] == repair_id), None)
        if repair is None:
            raise NotFoundError("Repair Region does not exist")
        if repair.get("status") == "stale_base":
            raise ConflictError("multi-reference Candidate cannot target a stale Repair Region")
        if repair.get("strategy") != "self_donor_micro_repair":
            raise ConflictError("multi-reference Candidate requires a self-donor Repair strategy")
        if (
            publication.repair_id != repair_id
            or publication.repair_revision_sha256 != repair_revision_sha256(repair)
        ):
            raise ConflictError("multi-reference publication targets another Repair revision")
        spans = RepairSpans.from_dict(repair["spans"])
        if publication.spans.repair_spans != spans:
            raise ConflictError("multi-reference publication spans differ from the Repair intent")
        guide = repair.get("guide_source", {})
        if (
            guide.get("source_kind") != "current_cover_self_donor"
            or guide.get("resolved_audio_artifact_id") != repair.get("base_current_cover_artifact_id")
            or not guide.get("confirmed")
        ):
            raise ConflictError("multi-reference Repair is not bound to its frozen Current Cover")
        base_id = repair["base_current_cover_artifact_id"]
        base_artifact = current["artifacts"][base_id]
        if (
            publication.base_current_cover_artifact_id != base_id
            or publication.base_current_cover_artifact_sha256 != base_artifact["blob_sha256"]
        ):
            raise ConflictError("multi-reference publication base identity mismatch")
        store = ArtifactStore(self._project_directory(project_id))
        base_audio = store.read_audio(base_artifact)
        base_pcm_sha = pcm_sha256(base_audio)
        derived_hashes = dict(publication.derived_asset_pcm_hashes)
        if (
            base_pcm_sha != publication.base_current_cover_pcm_sha256
            or derived_hashes.get(MultiReferenceRole.TARGET_CONVERTED.value) != base_pcm_sha
        ):
            raise ConflictError("multi-reference publication TARGET_CONVERTED PCM identity mismatch")
        candidate_audio = decode_pcm16_wav(wav_bytes)
        if (
            candidate_audio.sample_rate != current["canonical_sample_rate"]
            or candidate_audio.channels != 1
            or candidate_audio.frame_count != spans.render_span.length
            or pcm_sha256(candidate_audio) != publication.candidate_render_pcm_sha256
        ):
            raise ValidationError("multi-reference render Candidate format, length, or PCM hash mismatch")
        preview = compose_candidates(
            base_audio,
            (AdoptedCandidate(publication.candidate_id, candidate_audio, spans),),
        )
        if pcm_sha256(preview) != publication.full_preview_pcm_sha256:
            raise ValidationError("multi-reference full composition hash mismatch")
        locality = validate_multi_reference_locality(base_audio, preview, plan=publication.spans)
        if (
            not locality.outside_sample_equal
            or locality.outside_samples_compared <= 0
            or locality.max_abs_error_outside != 0
            or locality.rms_error_outside != 0.0
            or locality.actual_edit_span != publication.actual_edit_span
        ):
            raise ValidationError("multi-reference locality or actual edit evidence mismatch")
        existing = next(
            (
                item
                for item in current["candidates"]
                if item.get("producer", {}).get("multi_reference_publication_sha256")
                == publication.publication_sha256
            ),
            None,
        )
        if existing is not None:
            if existing.get("candidate_id") != publication.candidate_id:
                raise ConflictError("multi-reference publication identity was reused by another Candidate")
            return existing["candidate_id"]
        if any(item.get("candidate_id") == publication.candidate_id for item in current["candidates"]):
            raise ConflictError("multi-reference Candidate ID already exists")
        artifact = store.store_verified_wav_bytes(
            wav_bytes,
            purpose=f"multi_reference_self_donor_candidate:{repair_id}",
            expected_sha256=publication.candidate_render_wav_sha256,
            derivation={
                "operation": "target_only_multi_reference_timing_repair",
                "base_current_cover_artifact_id": base_id,
                "base_current_cover_sha256": base_artifact["blob_sha256"],
                "multi_reference_publication_sha256": publication.publication_sha256,
                "analysis_record_sha256": publication.analysis_record_sha256,
                "algorithm_id": publication.algorithm_id,
                "parameter_sha256": publication.parameter_sha256,
                "actual_edit_span": publication.actual_edit_span.to_dict(),
                "direct_reference_pcm_used": False,
            },
        )
        producer = {
            "kind": "self_donor_multi_reference_timing_repair",
            "strategy": publication.strategy,
            "execution_id": publication.execution_id,
            "multi_reference_publication_sha256": publication.publication_sha256,
            "publication": publication.to_dict(),
            "locality_report": locality.to_dict(),
            "target_waveform_only": True,
            "direct_reference_pcm_used": False,
            "checkpoint_loading_permitted": False,
            "production_approved": False,
            "load_authority": "DENIED",
            "network_isolation": "PARTIAL_BLOCKED",
            "phase_2a10_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
        }
        candidate = {
            "candidate_id": publication.candidate_id,
            "repair_id": repair_id,
            "repair_revision_sha256": publication.repair_revision_sha256,
            "artifact_id": artifact["artifact_id"],
            "producer": producer,
            "base_current_cover_artifact_id": base_id,
            "base_current_cover_sha256": base_artifact["blob_sha256"],
            "guide_source_artifact_id": base_id,
            "guide_artifact_id": None,
            "render_span": spans.render_span.to_dict(),
            "composition_time_map": {
                "knots": [
                    {"project_sample": spans.render_span.start_sample, "artifact_sample": 0},
                    {
                        "project_sample": spans.render_span.end_sample,
                        "artifact_sample": spans.render_span.length,
                    },
                ],
                "interpolation": "linear_monotonic",
                "extrapolation": "forbidden",
            },
            "status": "available",
            "created_at": publication.created_at,
        }

        def transform(project: dict[str, Any]) -> None:
            if any(
                item.get("producer", {}).get("multi_reference_publication_sha256")
                == publication.publication_sha256
                for item in project["candidates"]
            ):
                raise ConflictError("multi-reference publication was concurrently published")
            project["artifacts"][artifact["artifact_id"]] = artifact
            project["candidates"].append(candidate)

        self._mutate(
            project_id,
            "multi_reference_self_donor_candidate_published",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )
        return publication.candidate_id

    def append_quality_records(
        self,
        project_id: str,
        records_by_collection: dict[str, list[dict[str, Any]]],
        *,
        expected_head_revision_id: str,
        expected_document_revision: int,
    ) -> dict[str, Any]:
        """Atomically append immutable quality envelopes to one Project snapshot."""

        if not isinstance(records_by_collection, dict) or not records_by_collection:
            raise ValidationError("quality append batch must not be empty")

        current = self.get_project(project_id)
        if (
            current["history_state"]["head_revision_id"] != expected_head_revision_id
            or current["document_revision"] != expected_document_revision
        ):
            raise ConflictError("project revision changed; reload before finalizing quality evidence")
        existing_by_id = {
            record["record_id"]: record
            for collection in QUALITY_COLLECTION_RECORD_TYPES
            for record in current["quality"][collection]
        }
        all_present = True
        record_count = 0
        for collection, records in records_by_collection.items():
            if collection not in QUALITY_COLLECTION_RECORD_TYPES or not isinstance(records, list):
                raise ValidationError("quality batch contains an unknown collection")
            for record in records:
                record_count += 1
                validated = validate_quality_record(collection, record)
                existing = existing_by_id.get(validated["record_id"])
                if existing is not None and existing != validated:
                    raise ConflictError("quality record ID is already finalized with another payload")
                all_present = all_present and existing is not None
        if record_count == 0:
            raise ValidationError("quality append batch must contain a record")
        if all_present:
            return current

        def transform(project: dict[str, Any]) -> None:
            _append_quality_records_to_project(project, records_by_collection)

        return self._mutate(
            project_id,
            "quality_records_finalized",
            transform,
            expected_head_revision_id=expected_head_revision_id,
            expected_document_revision=expected_document_revision,
        )

    def append_quality_record(
        self,
        project_id: str,
        collection: str,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        current = self.get_project(project_id)
        return self.append_quality_records(
            project_id,
            {collection: [record]},
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )

    def finalize_quality_selection(
        self,
        project_id: str,
        records_by_collection: dict[str, list[dict[str, Any]]],
        *,
        selected_candidate_id: str,
        quality_decision_record_id: str,
        expected_head_revision_id: str,
        expected_document_revision: int,
    ) -> dict[str, Any]:
        """Append evidence and adopt its exact decision in one history revision."""

        if not isinstance(records_by_collection, dict) or not records_by_collection:
            raise ValidationError("quality finalization batch must not be empty")

        def transform(project: dict[str, Any]) -> None:
            _append_quality_records_to_project(project, records_by_collection)
            candidate = next(
                (
                    item
                    for item in project["candidates"]
                    if item.get("candidate_id") == selected_candidate_id
                ),
                None,
            )
            if candidate is None:
                raise NotFoundError("quality decision Candidate no longer exists")
            if any(item["candidate_id"] == selected_candidate_id
                   for item in project.get("candidate_rejections", [])):
                raise ConflictError("rejected Candidate cannot be selected for adoption")
            decision = next(
                (
                    item
                    for item in project["quality"]["decisions"]
                    if item.get("record_id") == quality_decision_record_id
                ),
                None,
            )
            if decision is None or quality_decision_selected_candidate_id(decision) != selected_candidate_id:
                raise ConflictError("quality decision does not authorize the selected Candidate")
            repair = next(
                item for item in project["repairs"] if item["repair_id"] == candidate["repair_id"]
            )
            active_track = project["tracks"]["current_cover"]
            if active_track is None:
                raise ConflictError("Current Cover is no longer available")
            active_artifact = project["artifacts"][active_track["canonical_artifact_id"]]
            if (
                repair.get("status") == "stale_base"
                or repair.get("base_current_cover_sha256") != active_artifact["blob_sha256"]
                or candidate.get("repair_revision_sha256") != repair_revision_sha256(repair)
            ):
                raise ConflictError("quality decision targets stale Candidate evidence")
            composite = next(
                region
                for region in project["composite_repair_regions"]
                if candidate["repair_id"] in region["repair_ids"]
            )
            if any(
                item["repair_id"] in composite["repair_ids"]
                and item["repair_id"] != candidate["repair_id"]
                for item in project["adoptions"]
            ):
                raise ConflictError(
                    "another Repair in this Composite Repair Region is already adopted"
                )
            project["adoptions"] = [
                item
                for item in project["adoptions"]
                if item["repair_id"] != candidate["repair_id"]
            ]
            project["adoptions"].append(
                {
                    "adoption_id": new_id("adoption"),
                    "repair_id": candidate["repair_id"],
                    "candidate_id": selected_candidate_id,
                    "composition_policy": "single_candidate_blend_phase_1",
                    "created_at": utc_now(),
                    "quality_decision_id": quality_decision_record_id,
                }
            )

        return self._mutate(
            project_id,
            "quality_selection_finalized",
            transform,
            expected_head_revision_id=expected_head_revision_id,
            expected_document_revision=expected_document_revision,
        )

    def reject_candidate(self, project_id: str, candidate_id: str,
                         payload: dict[str, Any]) -> dict[str, Any]:
        """Persist a human non-adoption decision without changing Candidate evidence."""
        if not isinstance(payload, dict) or set(payload) != {"document_revision", "head_revision_id"}:
            raise ValidationError("Candidate rejection requires a Project snapshot")
        revision = payload["document_revision"]
        head = payload["head_revision_id"]
        if type(revision) is not int or revision < 0 or not isinstance(head, str) or not head:
            raise ValidationError("Candidate rejection requires valid revision and head")

        def transform(project: dict[str, Any]) -> None:
            if not any(item["candidate_id"] == candidate_id for item in project["candidates"]):
                raise NotFoundError("candidate does not exist")
            if any(item["candidate_id"] == candidate_id
                   for item in project.get("candidate_rejections", [])):
                raise ConflictError("candidate is already rejected")
            if any(item["candidate_id"] == candidate_id for item in project["adoptions"]):
                raise ConflictError("adopted candidate cannot be rejected")
            project.setdefault("candidate_rejections", []).append(
                {"candidate_id": candidate_id, "created_at": utc_now()}
            )

        return self._mutate(
            project_id, "candidate_rejected", transform,
            expected_head_revision_id=head,
            expected_document_revision=revision,
        )

    def adopt_candidate(self, project_id: str, candidate_id: str,
                        value: dict[str, Any] | None = None) -> dict[str, Any]:
        # Empty-body / {} legacy clients retain the single-adoption Region contract.
        if value == {}:
            value = None
        resolve = False
        if value is not None:
            if (not isinstance(value, dict) or set(value) != {
                "document_revision", "head_revision_id", "resolve_margin_overlap",
            } or type(value.get("document_revision")) is not int
                    or value["document_revision"] < 0
                    or not isinstance(value.get("head_revision_id"), str) or not value["head_revision_id"]
                    or type(value.get("resolve_margin_overlap")) is not bool):
                raise ValidationError("adoption requires a Project snapshot and explicit margin resolution flag")
            resolve = value["resolve_margin_overlap"]
        lock_path = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(lock_path):
            current, history = self._read_head(project_id)
            revision = current["document_revision"]
            head = history["active_revision_ids"][history["cursor"]]
            if value is not None and (value["document_revision"] != revision or value["head_revision_id"] != head):
                raise ConflictError("Project changed; listen to Context B again before adopting")
            candidate, _ = self._adoption_eligible_candidate(current, candidate_id, allow_margin_overlap=resolve)

            def transform(project: dict[str, Any]) -> None:
                self._adoption_eligible_candidate(project, candidate_id, allow_margin_overlap=resolve)
                region = next(item for item in project["composite_repair_regions"]
                              if candidate["repair_id"] in item["repair_ids"])
                others = [item for item in project["adoptions"]
                          if item["repair_id"] in region["repair_ids"]
                          and item["repair_id"] != candidate["repair_id"]]
                if resolve and any(item["repair_id"] == candidate["repair_id"] for item in project["adoptions"]):
                    raise ConflictError("margin resolution cannot replace an adopted Candidate")
                project["adoptions"] = [
                    item for item in project["adoptions"] if item["repair_id"] != candidate["repair_id"]
                ]
                policy = "single_candidate_blend_phase_1"
                if others:
                    policy = MARGIN_OVERLAP_POLICY
                    for item in others:
                        item["composition_policy"] = policy
                project["adoptions"].append({
                    "adoption_id": new_id("adoption"), "repair_id": candidate["repair_id"],
                    "candidate_id": candidate_id, "composition_policy": policy, "created_at": utc_now(),
                })

            return self._mutate(project_id, "candidate_adopted", transform,
                                expected_head_revision_id=head, expected_document_revision=revision)

    @staticmethod
    def _context_candidate_binding(current: dict[str, Any], candidate_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate the Candidate/Repair binding needed to locate either context window."""
        candidate = next((item for item in current["candidates"] if item["candidate_id"] == candidate_id), None)
        if candidate is None:
            raise NotFoundError("candidate does not exist")
        repair = next((item for item in current["repairs"] if item["repair_id"] == candidate["repair_id"]), None)
        if repair is None:
            raise ConflictError("candidate Repair is missing")
        active_track = current["tracks"]["current_cover"]
        active_artifact = current["artifacts"][active_track["canonical_artifact_id"]]
        if repair.get("status") == "stale_base" or repair.get("base_current_cover_sha256") != active_artifact["blob_sha256"]:
            raise ConflictError("candidate belongs to an older Current Cover revision")
        if candidate.get("repair_revision_sha256") != repair_revision_sha256(repair):
            raise ConflictError("candidate belongs to an older Repair intent revision")
        return candidate, repair

    @staticmethod
    def _adoption_eligible_candidate(current: dict[str, Any], candidate_id: str, *,
                                     allow_margin_overlap: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        """Adoption and hypothetical Context B preconditions; Context A is read-only."""
        candidate, repair = ProjectStore._context_candidate_binding(current, candidate_id)
        if any(item["candidate_id"] == candidate_id
               for item in current.get("candidate_rejections", [])):
            raise ConflictError("rejected Candidate is not eligible for adoption or Context B")
        quality_evaluated = {
            record["payload"].get("repair_id")
            for record in current.get("quality", {}).get("evaluations", [])
        }
        if candidate["repair_id"] in quality_evaluated:
            raise ConflictError(
                "quality-evaluated Candidate must be selected through finalized HumanReview"
            )
        composite = next((region for region in current["composite_repair_regions"]
                          if candidate["repair_id"] in region["repair_ids"]), None)
        if composite is None:
            raise ConflictError("candidate Composite Repair Region is missing")
        adopted_in_composite = {
            item["repair_id"]
            for item in current["adoptions"]
            if item["repair_id"] in composite["repair_ids"]
            and item["repair_id"] != candidate["repair_id"]
        }
        if adopted_in_composite:
            if not allow_margin_overlap:
                raise ConflictError(
                    "another repair in this Composite Repair Region is adopted; "
                    "Phase 1 requires explicit overlap resolution before adopting both"
                )
            semantic = RepairSpans.from_dict(repair["spans"]).semantic_span
            for other in current["repairs"]:
                if other["repair_id"] in adopted_in_composite and semantic.overlaps(
                        RepairSpans.from_dict(other["spans"]).semantic_span):
                    raise ConflictError("修復対象そのものが採用済みの範囲と重なっています。つなぎ余白だけの重なりではありません")
        return candidate, repair

    def contextual_candidate_wav(
        self, project_id: str, candidate_id: str, side: str, *,
        expected_document_revision: int, expected_head_revision_id: str,
    ) -> tuple[bytes, SampleSpan]:
        """Compose current and hypothetical states from one immutable Project HEAD."""
        if side not in {"a", "b"}:
            raise ValidationError("Contextual Audition side must be A or B")
        if (type(expected_document_revision) is not int or expected_document_revision < 0
                or not isinstance(expected_head_revision_id, str) or not expected_head_revision_id):
            raise ValidationError("Contextual Audition requires a Project revision and history head")
        lock_path = self._project_directory(project_id) / "history" / ".write.lock"
        with self._lock(project_id), _exclusive_project_write_lock(lock_path):
            current, history = self._read_head(project_id)
            head = history["active_revision_ids"][history["cursor"]]
            if current["document_revision"] != expected_document_revision or head != expected_head_revision_id:
                raise ConflictError("Project changed; reload before Contextual Audition")
            selected, repair = (self._context_candidate_binding(current, candidate_id) if side == "a"
                                else self._adoption_eligible_candidate(current, candidate_id, allow_margin_overlap=True))
            if side == "b" and any(item["repair_id"] == selected["repair_id"] for item in current["adoptions"]):
                raise ConflictError("Contextual Audition cannot replace an adopted Candidate")
            base_artifact = self._artifact_for_track(current, "current_cover")
            repairs = {item["repair_id"]: item for item in current["repairs"]}
            candidates = {item["candidate_id"]: item for item in current["candidates"]}
            adopted_refs = [
                (item["candidate_id"], current["artifacts"][candidates[item["candidate_id"]]["artifact_id"]],
                 RepairSpans.from_dict(repairs[item["repair_id"]]["spans"]))
                for item in current["adoptions"]
            ]
            selected_ref = current["artifacts"][selected["artifact_id"]] if side == "b" else None
            selected_spans = RepairSpans.from_dict(repair["spans"])

        # Immutable blobs are read outside the Project write lock; only B adds a hypothetical Candidate.
        store = ArtifactStore(self._project_directory(project_id))
        base = store.read_audio(base_artifact)
        adopted = [AdoptedCandidate(cid, store.read_audio(artifact), spans)
                   for cid, artifact, spans in adopted_refs]
        context_a = compose_candidates(base, adopted)
        if side == "b":
            hypothetical = AdoptedCandidate(candidate_id, store.read_audio(selected_ref), selected_spans)
            context_audio = compose_candidates(base, [*adopted, hypothetical])
        else:
            context_audio = context_a
        payload = encode_pcm16_wav(context_audio)
        with self._lock(project_id), _exclusive_project_write_lock(lock_path):
            latest, history = self._read_head(project_id)
            if (latest["document_revision"] != expected_document_revision
                    or history["active_revision_ids"][history["cursor"]] != expected_head_revision_id):
                raise ConflictError("Project changed during Contextual Audition; reload and retry")
        return payload, selected_spans.render_span

    def create_clip(self, project_id: str, span_value: dict[str, Any]) -> dict[str, Any]:
        current = self.get_project(project_id)
        span = SampleSpan.from_dict(span_value)
        composed = self._composed_audio_from_project(project_id, current)
        clip_audio = slice_audio(composed, span)
        artifact = ArtifactStore(self._project_directory(project_id)).store_generated_wav(
            clip_audio,
            purpose="repaired_selection_clip",
            derivation={
                "operation": "non_destructive_composed_slice",
                "base_document_revision": current["document_revision"],
                "project_span": span.to_dict(),
                "adoption_ids": sorted(item["adoption_id"] for item in current["adoptions"]),
            },
        )
        clip = {
            "clip_id": new_id("clip"),
            "artifact_id": artifact["artifact_id"],
            "project_span": span.to_dict(),
            "base_document_revision": current["document_revision"],
            "created_at": utc_now(),
        }

        def transform(project: dict[str, Any]) -> None:
            project["artifacts"][artifact["artifact_id"]] = artifact
            project["clips"].append(clip)

        return self._mutate(
            project_id,
            "selection_clip_created",
            transform,
            expected_head_revision_id=current["history_state"]["head_revision_id"],
            expected_document_revision=current["document_revision"],
        )

    def _artifact_for_track(self, project: dict[str, Any], role: str) -> dict[str, Any]:
        if role not in TRACK_ROLES:
            raise ValidationError("unknown track role")
        track = project["tracks"][role]
        if track is None:
            raise NotFoundError(f"{role} has not been loaded")
        return project["artifacts"][track["canonical_artifact_id"]]

    def track_audio(self, project_id: str, role: str) -> PCM16Audio:
        project = self.get_project(project_id)
        artifact = self._artifact_for_track(project, role)
        return ArtifactStore(self._project_directory(project_id)).read_audio(artifact)

    def candidate_audio(self, project_id: str, candidate_id: str) -> PCM16Audio:
        project = self.get_project(project_id)
        candidate = next((item for item in project["candidates"] if item["candidate_id"] == candidate_id), None)
        if candidate is None:
            raise NotFoundError("candidate does not exist")
        artifact = project["artifacts"][candidate["artifact_id"]]
        return ArtifactStore(self._project_directory(project_id)).read_audio(artifact)

    def composed_audio(self, project_id: str) -> PCM16Audio:
        project = self.get_project(project_id)
        return self._composed_audio_from_project(project_id, project)

    def _composed_audio_from_project(
        self, project_id: str, project: dict[str, Any]
    ) -> PCM16Audio:
        """Render from exactly one validated Project snapshot.

        Callers that also make decisions from Project state must pass the same
        snapshot here so an Undo/Redo or another writer cannot mix revisions.
        """

        if project.get("project_id") != project_id:
            raise ValidationError("composition snapshot belongs to another project")
        base_artifact = self._artifact_for_track(project, "current_cover")
        store = ArtifactStore(self._project_directory(project_id))
        base = store.read_audio(base_artifact)
        repairs = {item["repair_id"]: item for item in project["repairs"]}
        candidates = {item["candidate_id"]: item for item in project["candidates"]}
        adopted: list[AdoptedCandidate] = []
        for adoption in project["adoptions"]:
            candidate = candidates[adoption["candidate_id"]]
            repair = repairs[adoption["repair_id"]]
            artifact = project["artifacts"][candidate["artifact_id"]]
            adopted.append(
                AdoptedCandidate(
                    candidate_id=candidate["candidate_id"],
                    audio=store.read_audio(artifact),
                    spans=RepairSpans.from_dict(repair["spans"]),
                )
            )
        return compose_candidates(base, adopted)

    def waveform(self, project_id: str, role: str, points: int) -> dict[str, Any]:
        project = self.get_project(project_id)
        artifact = self._artifact_for_track(project, role)
        audio = ArtifactStore(self._project_directory(project_id)).read_audio(artifact)
        return {
            "role": role,
            "sample_rate": audio.sample_rate,
            "sample_count": audio.frame_count,
            "peaks": waveform_peaks(audio, points),
            "artifact_id": artifact["artifact_id"],
            "blob_sha256": artifact["blob_sha256"],
        }

    def track_wav_bytes(self, project_id: str, role: str) -> bytes:
        return encode_pcm16_wav(self.track_audio(project_id, role))

    def candidate_wav_bytes(self, project_id: str, candidate_id: str) -> bytes:
        return encode_pcm16_wav(self.candidate_audio(project_id, candidate_id))

    def export_full_wav(self, project_id: str) -> bytes:
        return encode_pcm16_wav(self.composed_audio(project_id))

    def _export_selection_wav(self, project_id: str, span: SampleSpan) -> bytes:
        return encode_pcm16_wav(slice_audio(self.composed_audio(project_id), span))

    def export_repair_region_wav(self, project_id: str, repair_id: str) -> tuple[bytes, SampleSpan]:
        project = self.get_project(project_id)
        region = next(
            (item for item in project["composite_repair_regions"] if repair_id in item["repair_ids"]),
            None,
        )
        if region is None:
            raise NotFoundError("repair region does not exist")
        adopted_repairs = {item["repair_id"] for item in project["adoptions"]}
        if not adopted_repairs.intersection(region["repair_ids"]):
            raise ConflictError("repair region has no adopted candidate")
        span = SampleSpan.from_dict(region["blend_span"], field="composite blend_span")
        composed = self._composed_audio_from_project(project_id, project)
        return encode_pcm16_wav(slice_audio(composed, span)), span
