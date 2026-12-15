from __future__ import annotations

import json
import base64
import binascii
from hashlib import sha256
import mimetypes
import re
import secrets
import threading
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from . import __version__
from .artifacts import ArtifactStore
from .audio import decode_pcm16_wav, encode_pcm16_wav, slice_audio, overlay_audio
from .domain import SampleSpan, RepairSpans, repair_revision_sha256, resolve_frozen_guide_render_span
from .errors import ConflictError, PayloadTooLargeError, ValidationError, VocalRepairerError
from .project_store import ProjectStore, _PREVIEW_ID_PATTERN, _overlay_affected_span
from .quality_workflow import CandidateEvaluationWorkflowService

MAX_REQUEST_BYTES = 512 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
_PROJECT_ROUTE = re.compile(r"^/api/projects/(project_[0-9a-f]{32})(?:/(.*))?$")
_STATIC_FILES = {"/": "index.html", "/index.html": "index.html", "/app.css": "app.css", "/app.js": "app.js"}
for _asset in ("locale.js", "messages.js", "messages-a.js", "messages-b.js"):
    _STATIC_FILES["/" + _asset] = _asset


class LocalAppServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], store: ProjectStore, static_root: Path,
                 *, vevo2_runtime_root: Path | None = None) -> None:
        self.project_store = store
        self.quality_workflow = CandidateEvaluationWorkflowService(store)
        self.static_root = static_root.resolve()
        self.session_token = secrets.token_urlsafe(32)
        self.vevo2_runtime_root = vevo2_runtime_root
        self.vevo2_generation_lock = threading.Lock()
        super().__init__(address, LocalRequestHandler)

    @staticmethod
    def _local_vevo2_seed(project: dict, repair_id: str) -> int:
        used: set[int] = set()
        for candidate in project["candidates"]:
            producer = candidate.get("producer", {})
            if (candidate["repair_id"] != repair_id
                    or producer.get("kind") != "adapter_generated"
                    or producer.get("input_scope") != "repair_render"):
                continue
            seed = producer.get("seed")
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValidationError("Existing Local Vevo2 Candidate has invalid seed provenance")
            used.add(seed)
        if not used:
            return 20260905
        for _ in range(32):
            seed = secrets.randbelow(2**32)
            if seed not in used:
                return seed
        raise ConflictError("Could not allocate a distinct Local Vevo2 seed")

    def create_overlay_preview(self, body: dict) -> dict:
        """Human-specified preview only; never modifies a Project or Candidate."""
        audio = []
        for role in ("source", "target"):
            try:
                encoded = body.get(f"{role}_wav")
                if not isinstance(encoded, str):
                    raise ValueError
                payload = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValidationError(f"{role}: PCM16 WAVファイルを指定してください") from exc
            audio.append(decode_pcm16_wav(payload))
        source, target = audio
        span = SampleSpan(body.get("source_start_sample"), body.get("source_end_sample"))
        attenuation = body.get("attenuation_span")
        if attenuation is not None:
            attenuation = SampleSpan.from_dict(attenuation, field="attenuation_span")
        base = None
        binding_fields = ("project_id", "document_revision", "head_revision_id", "repair_id")
        if any(name in body for name in binding_fields):
            repair_id = body.get("repair_id")
            if "repair_id" in body and repair_id is None:
                raise ValidationError("An explicit Overlay Repair ID cannot be null")
            affected = _overlay_affected_span(body, target.frame_count) if repair_id is not None else None
            with self.project_store.overlay_preview_base(
                    body.get("project_id"), body.get("document_revision"),
                    body.get("head_revision_id"), target,
                    repair_id=repair_id, affected_span=affected) as verified:
                base = verified
        for name in ("placement_sample", "source_gain_db", "target_gain_db"):
            if name not in body:
                raise ValidationError(f"{name} is required")
        # Check the original formats, before a source slice can hide malformed input.
        if (source.sample_rate, source.channels) != (target.sample_rate, target.channels):
            raise ValidationError("SOURCE/TARGETのsample rate・channelsを一致させてください（自動変換なし）")
        material = slice_audio(source, span)
        preview = overlay_audio(target, material, placement_sample=body["placement_sample"],
                                attenuation_span=attenuation, target_gain_db=body["target_gain_db"],
                                source_gain_db=body["source_gain_db"])
        wav = encode_pcm16_wav(preview)
        preview_id = f"v2_{secrets.token_hex(16)}" if base is not None and "repair" in base else secrets.token_hex(16)
        path = self.project_store.save_overlay_preview(preview_id, wav, target, base)
        return {"audio_url": f"/api/overlay-previews/{preview_id}.wav", "path": str(path.resolve()),
                "sha256": sha256(wav).hexdigest().upper(), "sample_rate": preview.sample_rate,
                "channels": preview.channels, "samples": preview.frame_count,
                "source_span": span.to_dict(), "placement_sample": body["placement_sample"],
                "attenuation_span": attenuation.to_dict() if attenuation else None,
                "source_gain_db": body["source_gain_db"], "target_gain_db": body["target_gain_db"],
                "candidate_registered": False, "provenance_recorded": base is not None}

    def generate_vevo2_candidate(self, project_id: str, repair_id: str, body: dict) -> str:
        # Only an explicitly configured isolated runtime; never the production registry.
        if self.vevo2_runtime_root is None:
            raise ValidationError("Vevo2 is disabled; start with --vevo2-runtime-root for isolated experiments")
        if (body.get("experimental_authorized") is not True
                or body.get("guide_alignment_confirmed") is not True
                or body.get("shifted_src") is not False):
            raise ValidationError("Explicit experiment/alignment confirmations and shifted_src=False required")
        offset = body.get("alignment_offset_samples")
        if type(offset) is not int or type(body.get("target_preservation_confirmed")) is not bool:
            raise ValidationError("An explicit integer sample offset and boolean TARGET confirmation are required")
        if not self.vevo2_generation_lock.acquire(blocking=False):
            raise ConflictError("A Vevo2 attempt is already running; no additional attempt started")
        try:
            store = self.project_store
            project = store.get_project(project_id)
            if (type(body.get("document_revision")) is not int
                    or body["document_revision"] != project["document_revision"]):
                raise ConflictError("Project changed; reload and review the case before generation")
            repair = next((r for r in project["repairs"] if r["repair_id"] == repair_id), None)
            if repair is None or repair.get("status") == "stale_base":
                raise ValidationError("Select a current Repair")
            guide_id = repair["guide_source"].get("resolved_audio_artifact_id")
            target_id = repair["base_current_cover_artifact_id"]
            if (not guide_id or body.get("guide_artifact_id") != guide_id
                    or body.get("target_artifact_id") != target_id
                    or body.get("spans") != repair["spans"]):
                raise ValidationError("GUIDE/TARGET/spans must match the selected Repair; create a new Repair after changes")
            render = repair["spans"]["render_span"]
            count = project["timeline"]["end_sample"]
            if (render != {"start_sample": 0, "end_sample": count}
                    or count > 30 * project["canonical_sample_rate"] or abs(offset) >= count):
                raise ValidationError("Vevo2 requires a full-phrase render of at most 30 seconds and abs(offset) < length")
            artifacts = ArtifactStore(store.projects_root / project_id)
            from .adapters.vevo2_fm import generate_vevo2_fm_candidate

            return generate_vevo2_fm_candidate(
                store, project_id, repair_id, runtime_root=self.vevo2_runtime_root,
                jobs_root=store.data_root / "vevo2-jobs",
                guide_audio=artifacts.read_bytes(project["artifacts"][guide_id]),
                target_audio=artifacts.read_bytes(project["artifacts"][target_id]),
                experimental_authorized=True, guide_alignment_confirmed=True,
                alignment_offset_samples=offset,
                target_preservation_confirmed=body["target_preservation_confirmed"],
            )
        finally:
            self.vevo2_generation_lock.release()

    def generate_vevo2_local_candidate(self, project_id: str, repair_id: str, body: dict) -> str:
        """One explicit FM attempt using the Repair's frozen full audio, sliced to render."""
        if self.vevo2_runtime_root is None:
            raise ValidationError("Vevo2 is disabled; an isolated runtime is required")
        if set(body) != {"document_revision", "head_revision_id", "experimental_authorized",
                         "guide_alignment_confirmed", "shifted_src"}:
            raise ValidationError("Local FM request must contain only its explicit snapshot and confirmations")
        if (body.get("experimental_authorized") is not True
                or body.get("guide_alignment_confirmed") is not True
                or body.get("shifted_src") is not False):
            raise ValidationError("Explicit experiment/alignment confirmations and shifted_src=False required")
        if not self.vevo2_generation_lock.acquire(blocking=False):
            raise ConflictError("A Vevo2 attempt is already running; no additional attempt started")
        try:
            store = self.project_store
            project = store.get_project(project_id)
            if (type(body.get("document_revision")) is not int
                    or body["document_revision"] != project["document_revision"]
                    or not isinstance(body.get("head_revision_id"), str)
                    or body.get("head_revision_id") != project["history_state"]["head_revision_id"]):
                raise ConflictError("Project changed; reload before local generation")
            repair = next((item for item in project["repairs"] if item["repair_id"] == repair_id), None)
            if repair is None or repair["status"] == "stale_base" or repair["strategy"] != "voice_conversion":
                raise ValidationError("A current voice-conversion Repair is required")
            spans = RepairSpans.from_dict(repair["spans"])
            render = spans.render_span
            rate = project["canonical_sample_rate"]
            total = project["timeline"]["end_sample"]
            if render.end_sample > total or render.length > 30 * rate:
                raise ValidationError("Local FM render must fit the Project and be at most 30 seconds")
            guide_id = repair["guide_source"].get("resolved_audio_artifact_id")
            base_id = repair["base_current_cover_artifact_id"]
            cover = project["tracks"]["current_cover"]
            if (not guide_id or guide_id not in project["artifacts"]
                    or base_id not in project["artifacts"] or cover is None
                    or cover["canonical_artifact_id"] != base_id
                    or project["artifacts"][base_id]["blob_sha256"] != repair["base_current_cover_sha256"]
                    or project["artifacts"][guide_id]["blob_sha256"]
                    != repair["guide_source"].get("source_artifact_sha256")):
                raise ConflictError("Frozen GUIDE or Current Cover binding is unavailable or stale")
            artifacts = ArtifactStore(store.projects_root / project_id)
            guide = decode_pcm16_wav(artifacts.read_bytes(project["artifacts"][guide_id]))
            target = decode_pcm16_wav(artifacts.read_bytes(project["artifacts"][base_id]))
            if (guide.sample_rate != rate or target.sample_rate != rate
                    or guide.channels != 1 or target.channels != 1
                    or target.frame_count != total):
                raise ValidationError("Frozen GUIDE/TARGET must use canonical mono audio")
            guide_span = resolve_frozen_guide_render_span(repair, guide.frame_count)
            guide_local = slice_audio(guide, guide_span)
            target_local = slice_audio(target, render)
            if guide_local.frame_count != render.length or target_local.frame_count != render.length:
                raise ValidationError("Local FM slices must exactly match render_span")
            from .adapters.vevo2_fm import generate_vevo2_fm_candidate

            return generate_vevo2_fm_candidate(
                store, project_id, repair_id, runtime_root=self.vevo2_runtime_root,
                jobs_root=store.data_root / "vevo2-jobs",
                guide_audio=encode_pcm16_wav(guide_local),
                target_audio=encode_pcm16_wav(target_local),
                experimental_authorized=True, guide_alignment_confirmed=True,
                input_scope="repair_render",
                expected_repair_revision_sha256=repair_revision_sha256(repair),
                seed=self._local_vevo2_seed(project, repair_id),
            )
        finally:
            self.vevo2_generation_lock.release()


class LocalRequestHandler(BaseHTTPRequestHandler):
    server: LocalAppServer
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(20)

    def log_message(self, format_string: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {format_string % args}")

    def _security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "media-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        content_type: str,
        *,
        disposition: str | None = None,
        session_cookie: bool = False,
        gain_db: float | None = None,
    ) -> None:
        audio_range = None
        range_capable = status == HTTPStatus.OK and content_type == "audio/wav" and self.command in {"GET", "HEAD"}
        if range_capable:
            # Browser media seeking requires byte ranges; the WAV/PCM is unchanged.
            total = len(payload)
            ranges = self.headers.get_all("Range", [])
            if ranges:
                match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", ranges[0].strip()) if len(ranges) == 1 else None
                try:
                    if match is None or not any(match.groups()):
                        raise ValueError("invalid byte range")
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), total - 1) if last else total - 1
                    else:
                        suffix = int(last)
                        if suffix <= 0:
                            raise ValueError("invalid suffix range")
                        start, end = max(0, total - suffix), total - 1
                    if start >= total or end < start:
                        raise ValueError("unsatisfiable byte range")
                    audio_range = f"bytes {start}-{end}/{total}"
                    payload = payload[start:end + 1]
                    status = HTTPStatus.PARTIAL_CONTENT
                except ValueError:
                    audio_range = f"bytes */{total}"
                    payload = b""
                    status = HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE
        self.send_response(status)
        self._security_headers()
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if gain_db is not None:
            self.send_header("X-VR-Gain-Db", str(gain_db))
        if range_capable:
            self.send_header("Accept-Ranges", "bytes")
        if audio_range is not None:
            self.send_header("Content-Range", audio_range)
        if disposition:
            self.send_header("Content-Disposition", disposition)
        if session_cookie:
            self.send_header(
                "Set-Cookie",
                f"vr_session={self.server.session_token}; Path=/api/; HttpOnly; SameSite=Strict",
            )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_json(self, status: int, value: Any, *, session_cookie: bool = False) -> None:
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(
            status,
            payload,
            "application/json; charset=utf-8",
            session_cookie=session_cookie,
        )

    def _send_project(self, status: int, project: dict[str, Any]) -> None:
        project["quality_state"] = self.server.quality_workflow.quality_state(project)
        self._send_json(status, project)

    def _send_error(self, error: Exception) -> None:
        if isinstance(error, VocalRepairerError):
            self._send_json(
                error.status_code,
                {"error": {"code": error.code, "message": error.message, "details": error.details}},
            )
            return
        print(f"Unhandled server error: {error!r}")
        self._send_json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {"error": {"code": "INTERNAL_ERROR", "message": "unexpected local server error", "details": {}}},
        )

    def _matches_session(self, value: str) -> bool:
        # HTTP header values may contain non-ASCII bytes. compare_digest
        # accepts only ASCII strings, so reject invalid input before comparing.
        return value.isascii() and secrets.compare_digest(value, self.server.session_token)

    def _require_token(self) -> None:
        if not self._matches_session(self.headers.get("X-VR-Token", "")):
            self.close_connection = True
            error = VocalRepairerError("invalid local session token")
            error.code = "INVALID_SESSION_TOKEN"
            error.status_code = 403
            raise error

    def _require_read_session(self) -> None:
        header_token = self.headers.get("X-VR-Token", "")
        if self._matches_session(header_token):
            return
        cookie_token = ""
        try:
            cookies = SimpleCookie()
            cookies.load(self.headers.get("Cookie", ""))
            session = cookies.get("vr_session")
            if session is not None:
                cookie_token = session.value
        except CookieError:
            cookie_token = ""
        if self._matches_session(cookie_token):
            return
        self.close_connection = True
        error = VocalRepairerError("invalid local read session")
        error.code = "INVALID_READ_SESSION"
        error.status_code = 403
        raise error

    def _validate_host_and_origin(self) -> None:
        port = self.server.server_address[1]
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if len(self.headers.get_all("Host", [])) != 1 or host not in allowed_hosts:
            self.close_connection = True
            error = VocalRepairerError("invalid Host header for local application")
            error.code = "INVALID_LOCAL_HOST"
            error.status_code = 403
            raise error
        if origin is not None and (
            len(self.headers.get_all("Origin")) != 1
            or origin.lower() not in {f"http://{item}" for item in allowed_hosts}
        ):
            self.close_connection = True
            error = VocalRepairerError("cross-origin request rejected")
            error.code = "CROSS_ORIGIN_REJECTED"
            error.status_code = 403
            raise error

    def _read_body(self, *, maximum_bytes: int = MAX_REQUEST_BYTES) -> bytes:
        if self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            raise VocalRepairerError("Transfer-Encoding is not accepted")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            self.close_connection = True
            raise VocalRepairerError("exactly one Content-Length header is required")
        if not re.fullmatch(r"[0-9]+", lengths[0]):
            self.close_connection = True
            raise VocalRepairerError("invalid Content-Length")
        try:
            length = int(lengths[0])
        except ValueError as exc:
            self.close_connection = True
            raise VocalRepairerError("invalid Content-Length") from exc
        if length > maximum_bytes:
            self.close_connection = True
            raise PayloadTooLargeError("upload exceeds the Phase 1 size limit")
        payload = self.rfile.read(length)
        if len(payload) != length:
            self.close_connection = True
            raise VocalRepairerError("request body ended before Content-Length bytes were received")
        return payload

    def _read_json(self, *, maximum_bytes: int = MAX_JSON_BYTES) -> dict[str, Any]:
        payload = self._read_body(maximum_bytes=maximum_bytes)
        try:
            value = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VocalRepairerError("request body must be valid UTF-8 JSON") from exc
        if not isinstance(value, dict):
            raise VocalRepairerError("JSON body must be an object")
        return value

    def _route(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urlsplit(self.path)
        return parsed.path, parse_qs(parsed.query)

    def _project_route(self, path: str) -> tuple[str, str] | None:
        match = _PROJECT_ROUTE.fullmatch(path)
        if not match:
            return None
        return match.group(1), match.group(2) or ""

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        try:
            self._validate_host_and_origin()
            path, query = self._route()
            if path in _STATIC_FILES:
                static_path = self.server.static_root / _STATIC_FILES[path]
                payload = static_path.read_bytes()
                content_type = mimetypes.guess_type(static_path.name)[0] or "application/octet-stream"
                if static_path.suffix in {".html", ".css", ".js"}:
                    content_type += "; charset=utf-8"
                self._send_bytes(HTTPStatus.OK, payload, content_type)
                return
            if path == "/api/session":
                self._send_json(
                    HTTPStatus.OK,
                    {"token": self.server.session_token, "version": __version__,
                     "vevo2_experimental_enabled": self.server.vevo2_runtime_root is not None},
                    session_cookie=True,
                )
                return
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": __version__,
                        "phase": "2-F",
                        "model_execution": False,
                        "vevo2_experimental_enabled": self.server.vevo2_runtime_root is not None,
                        "quality_pipeline": "MODEL_FREE",
                        "fixture_status": "MISSING_AUDIO",
                        "fixture_admission": "MISSING_AUDIO",
                        "real_evaluator_evidence": "BLOCKED_MISSING_REAL_FIXTURE",
                        "fixture_calibration": "BLOCKED_MISSING_REAL_FIXTURE",
                        "network_isolation": "PARTIAL_BLOCKED",
                        "network_isolation_blocker": "PHASE_2A10_BLOCKER_NETWORK_ISOLATION",
                        "checkpoint_loading_permitted": False,
                        "production_approved": False,
                        "load_authority": "DENIED",
                    },
                )
                return
            if path.startswith("/api/"):
                self._require_read_session()
            preview_match = re.fullmatch(rf"/api/overlay-previews/({_PREVIEW_ID_PATTERN})\.wav", path)
            if preview_match:
                preview = self.server.project_store.data_root / "overlay-previews" / f"{preview_match.group(1)}.wav"
                if not preview.is_file():
                    self._send_json(404, {"error": {"message": "Preview not found"}})
                    return
                self._send_bytes(HTTPStatus.OK, preview.read_bytes(), "audio/wav")
                return
            if path == "/api/projects":
                self._send_json(HTTPStatus.OK, {"projects": self.server.project_store.list_projects()})
                return

            route = self._project_route(path)
            if route is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"code": "NOT_FOUND", "message": "route not found"}})
                return
            project_id, tail = route
            if tail == "":
                self._send_json(HTTPStatus.OK, self.server.quality_workflow.project_view(project_id))
                return
            if tail == "timebase-readiness":
                self._send_json(HTTPStatus.OK, self.server.project_store.full_track_timebase_readiness(project_id))
                return
            if tail == "quality":
                project = self.server.project_store.get_project(project_id)
                self._send_json(HTTPStatus.OK, self.server.quality_workflow.quality_state(project))
                return
            if tail.startswith("waveform/"):
                role = tail.removeprefix("waveform/")
                points = int(query.get("points", ["1200"])[0])
                self._send_json(HTTPStatus.OK, self.server.project_store.waveform(project_id, role, points))
                return
            if tail.startswith("audio/"):
                role = tail.removeprefix("audio/")
                self._send_bytes(
                    HTTPStatus.OK,
                    self.server.project_store.track_wav_bytes(project_id, role),
                    "audio/wav",
                )
                return
            candidate_match = re.fullmatch(r"candidates/(candidate_[0-9a-f]{32})/audio", tail)
            if candidate_match:
                self._send_bytes(
                    HTTPStatus.OK,
                    self.server.project_store.candidate_wav_bytes(project_id, candidate_match.group(1)),
                    "audio/wav",
                )
                return
            context_match = re.fullmatch(r"candidates/(candidate_[0-9a-f]{32})/context/(a|b)\.wav", tail)
            if context_match:
                revisions = query.get("document_revision", [])
                heads = query.get("head_revision_id", [])
                if len(revisions) != 1 or len(heads) != 1 or not revisions[0].isdecimal():
                    raise ValidationError("Contextual Audition requires expected revision and history head")
                payload, _ = self.server.project_store.contextual_candidate_wav(
                    project_id, context_match.group(1), context_match.group(2),
                    expected_document_revision=int(revisions[0]),
                    expected_head_revision_id=heads[0],
                )
                self._send_bytes(HTTPStatus.OK, payload, "audio/wav")
                return
            if tail == "export/full.wav":
                payload = self.server.project_store.export_full_wav(project_id)
                self._send_bytes(
                    HTTPStatus.OK,
                    payload,
                    "audio/wav",
                    disposition='attachment; filename="repaired-full-length-vocal.wav"',
                )
                return
            if tail == "export/region.wav":
                repair_id = query.get("repair_id", [""])[0]
                payload, span = self.server.project_store.export_repair_region_wav(project_id, repair_id)
                self._send_bytes(
                    HTTPStatus.OK,
                    payload,
                    "audio/wav",
                    disposition=(
                        'attachment; filename="repaired-dry-vocal-'
                        f'{span.start_sample}-{span.end_sample}.wav"'
                    ),
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"code": "NOT_FOUND", "message": "route not found"}})
        except (ValueError, OSError) as exc:
            self._send_error(VocalRepairerError(str(exc) or "invalid request"))
        except Exception as exc:
            self._send_error(exc)

    def do_POST(self) -> None:
        self._handle_mutation("POST")

    def do_PUT(self) -> None:
        self._handle_mutation("PUT")

    def _handle_mutation(self, method: str) -> None:
        try:
            self._validate_host_and_origin()
            self._require_token()
            path, _ = self._route()
            if method == "POST" and path == "/api/overlay-previews":
                self._send_json(HTTPStatus.CREATED, self.server.create_overlay_preview(
                    self._read_json(maximum_bytes=64 * 1024 * 1024)))
                return
            if method == "POST" and path == "/api/projects":
                body = self._read_json()
                project = self.server.project_store.create_project(
                    body.get("name", ""), body.get("canonical_sample_rate")
                )
                self._send_project(HTTPStatus.CREATED, project)
                return

            route = self._project_route(path)
            if route is None:
                self.close_connection = True
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"code": "NOT_FOUND", "message": "route not found"}})
                return
            project_id, tail = route
            track_match = re.fullmatch(r"tracks/(original_vocal|current_cover|reference_voice)", tail)
            if method == "PUT" and track_match:
                filename = unquote(self.headers.get("X-Filename", "audio.wav"))
                project = self.server.project_store.set_track(
                    project_id, track_match.group(1), self._read_body(), filename
                )
                self._send_project(HTTPStatus.OK, project)
                return
            if method == "POST" and tail == "repairs/prepare-overlay":
                geometry = self._read_json()
                self._send_json(HTTPStatus.OK, self.server.project_store.prepare_overlay_repair(
                    project_id, geometry))
                return
            if method == "POST" and tail == "alignment":
                self._send_project(HTTPStatus.OK, self.server.project_store.set_guide_alignment(
                    project_id, self._read_json()))
                return
            if method == "POST" and tail == "repairs":
                self._send_project(
                    HTTPStatus.CREATED,
                    self.server.project_store.create_repair(project_id, self._read_json()),
                )
                return
            cancel_match = re.fullmatch(r"repairs/(repair_[0-9a-f]{32})/cancel", tail)
            if method == "POST" and cancel_match:
                self._send_project(
                    HTTPStatus.OK,
                    self.server.project_store.cancel_draft_repair(
                        project_id, cancel_match.group(1), self._read_json()),
                )
                return
            if method == "POST" and tail == "clips":
                body = self._read_json()
                self._send_project(
                    HTTPStatus.CREATED,
                    self.server.project_store.create_clip(project_id, body.get("span")),
                )
                return
            vevo2_match = re.fullmatch(r"candidates/(repair_[0-9a-f]{32})/vevo2-fm", tail)
            if method == "POST" and vevo2_match:
                candidate_id = self.server.generate_vevo2_candidate(
                    project_id, vevo2_match.group(1), self._read_json(),
                )
                self._send_json(HTTPStatus.CREATED, {
                    "candidate_id": candidate_id,
                    "project": self.server.quality_workflow.project_view(project_id),
                })
                return
            local_vevo2_match = re.fullmatch(r"candidates/(repair_[0-9a-f]{32})/vevo2-fm-local", tail)
            if method == "POST" and local_vevo2_match:
                candidate_id = self.server.generate_vevo2_local_candidate(
                    project_id, local_vevo2_match.group(1), self._read_json(),
                )
                self._send_json(HTTPStatus.CREATED, {
                    "candidate_id": candidate_id,
                    "project": self.server.quality_workflow.project_view(project_id),
                })
                return
            if method == "POST" and tail == "candidates/overlay-preview":
                body = self._read_json()
                self._send_project(HTTPStatus.CREATED, self.server.project_store.promote_overlay_preview(
                    project_id, body.get("preview_id")))
                return
            candidate_match = re.fullmatch(r"candidates/(repair_[0-9a-f]{32})", tail)
            if method == "POST" and candidate_match:
                filename = unquote(self.headers.get("X-Filename", "candidate.wav"))
                self._send_project(
                    HTTPStatus.CREATED,
                    self.server.project_store.import_candidate(
                        project_id, candidate_match.group(1), self._read_body(), filename
                    ),
                )
                return
            adoption_match = re.fullmatch(r"adoptions/(candidate_[0-9a-f]{32})", tail)
            if method == "POST" and adoption_match:
                payload = self._read_body(maximum_bytes=MAX_JSON_BYTES)
                value = None
                if payload:
                    try:
                        value = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValidationError("adoption body must be valid UTF-8 JSON") from exc
                    if not isinstance(value, dict):
                        raise ValidationError("adoption body must be a JSON object")
                self._send_project(
                    HTTPStatus.OK,
                    self.server.project_store.adopt_candidate(project_id, adoption_match.group(1), value),
                )
                return
            volume_preview = re.fullmatch(r"candidates/(candidate_[0-9a-f]{32})/volume-preview", tail)
            if method == "POST" and volume_preview:
                wav, gain_db = self.server.project_store.preview_candidate_volume(
                    project_id, volume_preview.group(1), self._read_json(),
                )
                self._send_bytes(HTTPStatus.OK, wav, "audio/wav", gain_db=gain_db)
                return
            volume_match = re.fullmatch(r"candidates/(candidate_[0-9a-f]{32})/match-volume", tail)
            if method == "POST" and volume_match:
                self._send_project(
                    HTTPStatus.CREATED,
                    self.server.project_store.match_candidate_volume(
                        project_id, volume_match.group(1), self._read_json(),
                    ),
                )
                return
            rejection_match = re.fullmatch(r"candidates/(candidate_[0-9a-f]{32})/reject", tail)
            if method == "POST" and rejection_match:
                self._send_project(
                    HTTPStatus.OK,
                    self.server.project_store.reject_candidate(
                        project_id, rejection_match.group(1), self._read_json(),
                    ),
                )
                return
            workflow_match = re.fullmatch(r"quality/workflows/(repair_[0-9a-f]{32})", tail)
            if method == "POST" and workflow_match:
                self._read_json()
                self._send_json(
                    HTTPStatus.OK,
                    self.server.quality_workflow.evaluate_repair(
                        project_id, workflow_match.group(1)
                    ),
                )
                return
            review_match = re.fullmatch(
                r"quality/reviews/(review_[0-9a-f]{32})/complete", tail
            )
            if method == "POST" and review_match:
                body = self._read_json()
                selected_candidate_id = body.get("selected_candidate_id")
                if not isinstance(selected_candidate_id, str):
                    raise ValidationError("selected_candidate_id is required")
                reviewer_id = body.get("reviewer_id", "local_user")
                if not isinstance(reviewer_id, str) or not reviewer_id.strip():
                    raise ValidationError("reviewer_id must be a non-empty string")
                self._send_json(
                    HTTPStatus.OK,
                    self.server.quality_workflow.complete_review(
                        project_id,
                        review_match.group(1),
                        selected_candidate_id=selected_candidate_id,
                        reviewer_id=reviewer_id,
                    ),
                )
                return
            if method == "POST" and tail == "quality/benchmarks/burst-noise":
                self._read_json()
                self._send_json(
                    HTTPStatus.CREATED,
                    self.server.quality_workflow.run_burst_noise_smoke(project_id),
                )
                return
            history_match = re.fullmatch(r"history/(undo|redo)", tail)
            if method == "POST" and history_match:
                self._read_body()
                operation = self.server.project_store.undo if history_match.group(1) == "undo" else self.server.project_store.redo
                self._send_project(HTTPStatus.OK, operation(project_id))
                return
            self.close_connection = True
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"code": "NOT_FOUND", "message": "route not found"}})
        except Exception as exc:
            self._send_error(exc)


def create_server(
    store: ProjectStore,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    static_root: Path | None = None,
    vevo2_runtime_root: Path | None = None,
) -> LocalAppServer:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValidationError("Phase 1 server may bind only to a loopback host")
    root = static_root or (Path(__file__).parent / "static")
    return LocalAppServer((host, port), store, root, vevo2_runtime_root=vevo2_runtime_root)
