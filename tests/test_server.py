from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from array import array
from hashlib import sha256
from pathlib import Path

from vocal_repairer.audio import (
    AdoptedCandidate, PCM16Audio, compose_candidates, decode_pcm16_wav, encode_pcm16_wav,
)
from vocal_repairer.artifacts import ArtifactStore
from vocal_repairer.domain import RepairSpans, SampleSpan
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.server import create_server
from vocal_repairer.errors import ValidationError

from tests.helpers import wav_fixture


class LocalServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.server = create_server(ProjectStore(Path(self.temporary.name)), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        status, headers, payload = self._request("GET", "/api/session")
        self.assertEqual(status, 200)
        session = json.loads(payload.decode("utf-8"))
        self.token = session["token"]
        self.cookie = headers["Set-Cookie"].split(";", 1)[0]
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", headers["Set-Cookie"])

    def test_rejects_ambiguous_local_request_headers(self) -> None:
        for header, value in (("Host", "localhost"), ("Origin", "http://invalid.example")):
            with self.subTest(header=header):
                self.connection.putrequest("GET", "/api/session")
                self.connection.putheader("Origin", f"http://127.0.0.1:{self.server.server_port}")
                self.connection.putheader(header, value)
                self.connection.endheaders()
                response = self.connection.getresponse()
                response.read()
                self.assertEqual(response.status, 403)

    def test_rejects_invalid_credentials_and_non_decimal_lengths(self) -> None:
        for headers, expected in [
            ({"X-VR-Token": "é"}, 403),
            ({"X-VR-Token": self.token, "Content-Length": "+0"}, 400),
            ({"X-VR-Token": self.token, "Content-Length": "0_0"}, 400),
        ]:
            with self.subTest(expected=expected):
                status, _, data = self._request("POST", "/api/projects", headers=headers)
                self.assertEqual(status, expected)
                if expected == 400:
                    self.assertEqual(json.loads(data)["error"]["message"], "invalid Content-Length")
                self.assertIsNone(self.connection.sock)

    def tearDown(self) -> None:
        self.connection.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temporary.cleanup()

    def _request(self, method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None):
        headers = dict(headers or {})
        headers.setdefault("Content-Length", str(len(body)))
        self.connection.request(method, path, body=body, headers=headers)
        response = self.connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()

    def _json_request(
        self,
        method: str,
        path: str,
        value: dict | None = None,
        *,
        token: bool = False,
    ):
        body = b"" if value is None else json.dumps(value).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-VR-Token"] = getattr(self, "token", "")
        status, _, payload = self._request(method, path, body, headers)
        return status, json.loads(payload.decode("utf-8"))

    def test_static_health_and_token_protection(self) -> None:
        status, _, payload = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Vocal Repairer", payload)
        status, health = self._json_request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertFalse(health["model_execution"])
        status, error = self._json_request(
            "POST", "/api/projects", {"name": "blocked", "canonical_sample_rate": 48_000}
        )
        self.assertEqual(status, 403)
        self.assertEqual(error["error"]["code"], "INVALID_SESSION_TOKEN")

    def test_audio_byte_ranges_preserve_wav_and_allow_browser_seeking(self) -> None:
        store = self.server.project_store
        project = store.create_project("seekable WAV", 48_000)
        project_id = project["project_id"]
        store.set_track(project_id, "current_cover", wav_fixture(seconds=0.1), "cover.wav")
        route = f"/api/projects/{project_id}/audio/current_cover"
        before = store.get_project(project_id)
        status, headers, wav = self._request("GET", route, headers={"Cookie": self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        for byte_range, start, end in (
            ("bytes=44-143", 44, 143),
            ("bytes=44-", 44, len(wav) - 1),
            ("bytes=-100", len(wav) - 100, len(wav) - 1),
            (f"bytes=44-{len(wav) + 100}", 44, len(wav) - 1),
        ):
            with self.subTest(byte_range=byte_range):
                status, headers, part = self._request(
                    "GET", route, headers={"Cookie": self.cookie, "Range": byte_range})
                self.assertEqual(status, 206)
                self.assertEqual(headers["Content-Range"], f"bytes {start}-{end}/{len(wav)}")
                self.assertEqual(int(headers["Content-Length"]), end - start + 1)
                self.assertEqual(part, wav[start:end + 1])
        status, headers, body = self._request(
            "HEAD", route, headers={"Cookie": self.cookie, "Range": "bytes=44-143"})
        self.assertEqual(status, 206)
        self.assertEqual(headers["Content-Length"], "100")
        self.assertEqual(body, b"")
        self.assertEqual(store.get_project(project_id), before)

    def test_audio_invalid_byte_ranges_reject_without_bypassing_session(self) -> None:
        store = self.server.project_store
        project = store.create_project("invalid seek", 48_000)
        project_id = project["project_id"]
        store.set_track(project_id, "current_cover", wav_fixture(seconds=0.1), "cover.wav")
        route = f"/api/projects/{project_id}/audio/current_cover"
        wav = store.track_wav_bytes(project_id, "current_cover")
        before = store.get_project(project_id)
        for byte_range in ("bytes=200-100", f"bytes={len(wav)}-", "bytes=-0",
                           "bytes=-", "bytes=0-1,4-5", "bytes=nope", "bytes=1.5-9"):
            with self.subTest(byte_range=byte_range):
                status, headers, body = self._request(
                    "GET", route, headers={"Cookie": self.cookie, "Range": byte_range})
                self.assertEqual(status, 416)
                self.assertEqual(headers["Content-Range"], f"bytes */{len(wav)}")
                self.assertEqual(body, b"")
        status, _, _ = self._request("GET", route, headers={"Range": "bytes=0-99"})
        self.assertEqual(status, 403)
        self.assertEqual(store.get_project(project_id), before)

    def test_candidate_reject_endpoint_uses_project_snapshot_and_keeps_clip(self) -> None:
        store = self.server.project_store
        project = store.create_project("reject endpoint", 44_100)
        project_id = project["project_id"]
        store.set_track(project_id, "original_vocal", wav_fixture(sample_rate=44_100), "guide.wav")
        store.set_track(project_id, "current_cover", wav_fixture(sample_rate=44_100), "target.wav")
        project = store.create_repair(project_id, {"spans": {
            "semantic_span": {"start_sample": 1_000, "end_sample": 1_400},
            "blend_span": {"start_sample": 900, "end_sample": 1_500},
            "render_span": {"start_sample": 800, "end_sample": 1_800},
        }})
        repair_id = project["repairs"][0]["repair_id"]
        project = store.import_candidate(project_id, repair_id,
                                         wav_fixture(sample_rate=44_100, seconds=1_000 / 44_100), "candidate.wav")
        candidate_id = project["candidates"][0]["candidate_id"]
        route = f"/api/projects/{project_id}/candidates/{candidate_id}/reject"
        binding = {"document_revision": project["document_revision"],
                   "head_revision_id": project["history_state"]["head_revision_id"]}
        status, rejected = self._json_request("POST", route, binding, token=True)
        self.assertEqual(status, 200)
        self.assertEqual([item["candidate_id"] for item in rejected["candidate_rejections"]], [candidate_id])
        status, _ = self._json_request("POST", route, binding, token=True)
        self.assertEqual(status, 409)
        status, headers, clip = self._request(
            "GET", f"/api/projects/{project_id}/candidates/{candidate_id}/audio",
            headers={"Cookie": self.cookie})
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(decode_pcm16_wav(clip).frame_count, 1_000)
        status, _ = self._json_request("POST", f"/api/projects/{project_id}/adoptions/{candidate_id}",
                                       {}, token=True)
        self.assertEqual(status, 409)

    def test_project_upload_waveform_and_export_api(self) -> None:
        status, project = self._json_request(
            "POST",
            "/api/projects",
            {"name": "API test", "canonical_sample_rate": 44_100},
            token=True,
        )
        self.assertEqual(status, 201)
        project_id = project["project_id"]
        audio = wav_fixture(sample_rate=48_000, seconds=0.1, channels=2)
        status, _, response = self._request(
            "PUT",
            f"/api/projects/{project_id}/tracks/current_cover",
            audio,
            {
                "X-VR-Token": self.token,
                "X-Filename": "current.wav",
                "Content-Type": "audio/wav",
            },
        )
        self.assertEqual(status, 200)
        uploaded = json.loads(response.decode("utf-8"))
        self.assertEqual(uploaded["timeline"]["end_sample"], 4_410)

        status, headers, track_audio = self._request(
            "GET",
            f"/api/projects/{project_id}/audio/current_cover",
            headers={"Cookie": self.cookie},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(decode_pcm16_wav(track_audio).frame_count, 4_410)

        status, _, waveform = self._request(
            "GET",
            f"/api/projects/{project_id}/waveform/current_cover?points=64",
            headers={"X-VR-Token": self.token},
        )
        self.assertEqual(status, 200)
        peaks = json.loads(waveform.decode("utf-8"))["peaks"]
        self.assertEqual(len(peaks), 64)

        status, project = self._json_request(
            "POST",
            f"/api/projects/{project_id}/repairs",
            {
                "label": "API region",
                "spans": {
                    "semantic_span": {"start_sample": 200, "end_sample": 400},
                    "blend_span": {"start_sample": 150, "end_sample": 450},
                    "render_span": {"start_sample": 100, "end_sample": 600},
                },
            },
            token=True,
        )
        self.assertEqual(status, 201)
        repair_id = project["repairs"][0]["repair_id"]
        status, _, candidate_response = self._request(
            "POST",
            f"/api/projects/{project_id}/candidates/{repair_id}",
            wav_fixture(sample_rate=44_100, seconds=500 / 44_100, frequency_hz=550),
            {"X-VR-Token": self.token, "X-Filename": "candidate.wav"},
        )
        self.assertEqual(status, 201)
        candidate_id = json.loads(candidate_response.decode("utf-8"))["candidates"][0]["candidate_id"]
        status, headers, candidate_audio = self._request(
            "GET",
            f"/api/projects/{project_id}/candidates/{candidate_id}/audio",
            headers={"Cookie": self.cookie},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(decode_pcm16_wav(candidate_audio).frame_count, 500)
        status, _ = self._json_request(
            "POST", f"/api/projects/{project_id}/adoptions/{candidate_id}", {}, token=True
        )
        self.assertEqual(status, 200)

        status, headers, exported = self._request(
            "GET",
            f"/api/projects/{project_id}/export/region.wav?repair_id={repair_id}",
            headers={"X-VR-Token": self.token},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(decode_pcm16_wav(exported).frame_count, 300)

    def test_full_span_manual_candidate_preserves_pcm_through_audition_and_export(self) -> None:
        count = 257
        target = PCM16Audio(44_100, 1, array("h", (1000 + i for i in range(count))))
        candidate = PCM16Audio(44_100, 1, array("h", (
            (-32768, 32767, 0, -12345, 23456)[i % 5] for i in range(count)
        )))
        target_before, candidate_before = target.samples[:], candidate.samples[:]
        target_wav, candidate_wav = encode_pcm16_wav(target), encode_pcm16_wav(candidate)
        expected_hash = sha256(candidate_wav).hexdigest().upper()
        self.assertTrue(all(t != c for t, c in zip(target.samples, candidate.samples, strict=True)))
        full = SampleSpan(0, count)
        spans = RepairSpans(full, full, full)

        # Full semantic == blend == render gives alpha=1, including both endpoints.
        composed = compose_candidates(target, [AdoptedCandidate("single", candidate, spans)])
        self.assertEqual(composed.samples, candidate_before)
        self.assertEqual(encode_pcm16_wav(composed), candidate_wav)

        status, project = self._json_request(
            "POST", "/api/projects",
            {"name": "Precomposed full-span PCM", "canonical_sample_rate": 44_100}, token=True,
        )
        self.assertEqual(status, 201)
        project_id = project["project_id"]
        route = f"/api/projects/{project_id}"
        status, _, _ = self._request(
            "PUT", f"{route}/tracks/current_cover", target_wav,
            {"X-VR-Token": self.token, "X-Filename": "target.wav"},
        )
        self.assertEqual(status, 200)
        status, project = self._json_request(
            "POST", f"{route}/repairs", {"spans": spans.to_dict()}, token=True,
        )
        self.assertEqual(status, 201)
        self.assertEqual(project["candidates"], [])
        repair_id = project["repairs"][0]["repair_id"]
        self.assertEqual(project["repairs"][0]["spans"], spans.to_dict())
        status, _, payload = self._request(
            "POST", f"{route}/candidates/{repair_id}", candidate_wav,
            {"X-VR-Token": self.token, "X-Filename": "completed-preview.wav"},
        )
        self.assertEqual(status, 201)
        project = json.loads(payload)
        self.assertEqual(len(project["candidates"]), 1)
        self.assertEqual(project["adoptions"], [])
        record = project["candidates"][0]
        self.assertEqual(record["producer"]["kind"], "manual_import")
        self.assertEqual(record["render_span"], full.to_dict())
        candidate_id = record["candidate_id"]
        artifact = project["artifacts"][record["artifact_id"]]
        artifact_store = ArtifactStore(Path(self.temporary.name) / "projects" / project_id)
        stored_wav = artifact_store.read_bytes(artifact)
        self.assertEqual(artifact["blob_sha256"], expected_hash)

        # Use the actual cookie-authenticated WAV endpoint used by Audition B.
        status, headers, audition_wav = self._request(
            "GET", f"{route}/candidates/{candidate_id}/audio", headers={"Cookie": self.cookie},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        status, project = self._json_request(
            "POST", f"{route}/adoptions/{candidate_id}", {}, token=True,
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(project["candidates"]), 1)
        self.assertEqual(len(project["adoptions"]), 1)
        self.assertEqual(project["adoptions"][0]["candidate_id"], candidate_id)
        status, headers, exported_wav = self._request(
            "GET", f"{route}/export/full.wav", headers={"Cookie": self.cookie},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        for stage, wav in (("artifact", stored_wav), ("audition B", audition_wav), ("export", exported_wav)):
            with self.subTest(stage=stage):
                audio = decode_pcm16_wav(wav)
                self.assertEqual((audio.sample_rate, audio.channels, audio.frame_count), (44_100, 1, count))
                self.assertEqual(audio.samples, candidate_before)
                self.assertEqual(wav, candidate_wav)
                self.assertEqual(sha256(wav).hexdigest().upper(), expected_hash)
        self.assertEqual(exported_wav, audition_wav)
        self.assertNotEqual(exported_wav, target_wav)

        # Adoption never overwrites the base track or either input buffer.
        status, _, unchanged_target = self._request(
            "GET", f"{route}/audio/current_cover", headers={"Cookie": self.cookie},
        )
        self.assertEqual(status, 200)
        self.assertEqual(unchanged_target, target_wav)
        self.assertEqual(target.samples, target_before)
        self.assertEqual(candidate.samples, candidate_before)

    def test_dns_rebinding_and_cross_origin_requests_are_rejected(self) -> None:
        status, _, payload = self._request("GET", "/api/session", headers={"Host": "attacker.example:8765"})
        self.assertEqual(status, 403)
        self.connection.close()
        self.connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        status, _, payload = self._request(
            "GET",
            "/api/session",
            headers={"Origin": "https://attacker.example"},
        )
        self.assertEqual(status, 403)

    def test_server_factory_rejects_non_loopback_binding(self) -> None:
        with self.assertRaises(ValidationError):
            create_server(ProjectStore(Path(self.temporary.name) / "remote"), host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main()
