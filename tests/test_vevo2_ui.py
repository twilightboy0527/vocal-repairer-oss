from __future__ import annotations

from copy import deepcopy
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from vocal_repairer.adapters.vevo2_fm import _ASSETS
from vocal_repairer.audio import decode_pcm16_wav
from vocal_repairer.cli import build_parser
from vocal_repairer.generation.process_control import ProcessResult
from vocal_repairer.project_store import ProjectStore
from vocal_repairer.server import create_server
from tests.helpers import wav_fixture


class Vevo2UiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.enterContext(patch.dict("os.environ", LOCALAPPDATA=str(self.root / "local-app-data")))
        self.runtime = self.root / "isolated-test-runtime"
        for name in _ASSETS:
            path = self.runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic test asset; never executed")
        self.store = ProjectStore(self.root / "data")
        project = self.store.create_project("Vevo2 UI synthetic test", 48000)
        self.project_id = project["project_id"]
        for role, frequency in (("original_vocal", 220), ("current_cover", 330)):
            self.store.set_track(self.project_id, role, wav_fixture(seconds=.08, frequency_hz=frequency), role + ".wav")
        span = {"start_sample": 0, "end_sample": 3840}
        project = self.store.create_repair(self.project_id, {"spans": {
            name: span for name in ("semantic_span", "render_span", "blend_span")}})
        repair = project["repairs"][0]
        self.repair_id = repair["repair_id"]
        self.no_op = self.store.publish_no_op_candidate(self.project_id, self.repair_id)
        self.before = self.store.get_project(self.project_id)
        self.body = {
            "document_revision": self.before["document_revision"],
            "guide_artifact_id": repair["guide_source"]["resolved_audio_artifact_id"],
            "target_artifact_id": repair["base_current_cover_artifact_id"],
            "spans": repair["spans"], "shifted_src": False,
            "alignment_offset_samples": 24, "target_preservation_confirmed": True,
            "experimental_authorized": True, "guide_alignment_confirmed": True,
        }
        self.route = f"/api/projects/{self.project_id}/candidates/{self.repair_id}/vevo2-fm"
        self.server = create_server(self.store, port=0, vevo2_runtime_root=self.runtime)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        self.calls = []

    def tearDown(self):
        self.connection.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temporary.cleanup()

    def request(self, method="POST", path=None, body=None, token=True):
        payload = json.dumps(self.body if body is None else body).encode()
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-VR-Token"] = self.server.session_token
        self.connection.request(method, path or self.route, body=payload if method == "POST" else None, headers=headers)
        response = self.connection.getresponse()
        data = response.read()
        if response.getheader("Content-Type", "").startswith("application/json"):
            data = json.loads(data)
        return response.status, data

    def fake_process(self, command, **kwargs):
        request = json.loads((kwargs["work_directory"] / "request.json").read_text())
        self.calls.append(request)
        self.assertEqual(Path(command[command.index("--guide") + 1]).read_bytes(),
                         self.store.track_wav_bytes(self.project_id, "original_vocal"))
        self.assertEqual(Path(command[command.index("--target") + 1]).read_bytes(),
                         self.store.track_wav_bytes(self.project_id, "current_cover"))
        Path(command[command.index("--output") + 1]).write_bytes(wav_fixture(seconds=.08, frequency_hz=660))
        return ProcessResult(0, "2026-09-07T00:00:00Z", "2026-09-07T00:00:01Z", 1000, "", "", None, False)

    def test_ui_route_reuses_real_adapter_publication_and_audition_without_adoption(self):
        no_op_audio = self.store.candidate_wav_bytes(self.project_id, self.no_op)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", side_effect=self.fake_process):
            status, response = self.request()
        self.assertEqual(status, 201, response)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]["spans"], self.body["spans"])
        self.assertEqual(json.loads(self.calls[0]["parameters_json"]), {
            "shifted_src": False, "alignment_offset_samples": 24, "target_preservation_confirmed": True})
        project = response["project"]
        candidate = next(c for c in project["candidates"] if c["candidate_id"] == response["candidate_id"])
        self.assertEqual(candidate["producer"]["kind"], "adapter_generated")
        self.assertTrue(candidate["producer"]["experimental"])
        self.assertFalse(candidate["producer"]["production_approved"])
        self.assertEqual(project["adoptions"], self.before["adoptions"])
        self.assertEqual(project["quality"], self.before["quality"])
        for key in ("tracks", "model_registry", "adapter_contract"):
            self.assertEqual(project[key], self.before[key])
        self.assertEqual(self.store.candidate_wav_bytes(self.project_id, self.no_op), no_op_audio)
        self.assertEqual(project["candidates"][0], self.before["candidates"][0])
        status, wav = self.request("GET", f"/api/projects/{self.project_id}/candidates/{response['candidate_id']}/audio")
        self.assertEqual(status, 200)
        self.assertEqual(decode_pcm16_wav(wav).frame_count, 3840)

    def test_rejects_invalid_or_stale_inputs_before_worker(self):
        variants = [
            {"alignment_offset_samples": value} for value in (None, True, 1.2, "24", 3840)
        ] + [
            {"shifted_src": True}, {"shifted_src": 0}, {"experimental_authorized": False},
            {"guide_alignment_confirmed": False}, {"target_preservation_confirmed": "true"},
            {"guide_artifact_id": "other"}, {"target_artifact_id": "other"},
            {"spans": {}}, {"document_revision": -1},
        ]
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as worker:
            for update in variants:
                with self.subTest(update=update):
                    status, _ = self.request(body={**self.body, **update})
                    self.assertIn(status, (400, 409))
            worker.assert_not_called()
        self.assertEqual(self.store.get_project(self.project_id), self.before)

    def test_default_runtime_disabled_and_no_token_rejected(self):
        self.assertIsNone(build_parser().parse_args([]).vevo2_runtime_root)
        self.server.vevo2_runtime_root = None
        with patch("vocal_repairer.adapters.vevo2_fm.generate_vevo2_fm_candidate") as generate:
            status, session = self.request("GET", "/api/session")
            self.assertFalse(session["vevo2_experimental_enabled"])
            self.assertEqual(self.request()[0], 400)
            self.assertEqual(self.request(token=False)[0], 403)
            generate.assert_not_called()

    def test_concurrent_attempt_rejected_and_failure_is_not_retried(self):
        self.server.vevo2_generation_lock.acquire()
        try:
            self.assertEqual(self.request()[0], 409)
        finally:
            self.server.vevo2_generation_lock.release()
        failure = ProcessResult(1, "start", "end", 1000, "", "fixture failure", None, False)
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run", return_value=failure) as worker:
            self.assertEqual(self.request()[0], 501)
            worker.assert_called_once()
        self.assertEqual(self.store.get_project(self.project_id), self.before)
        self.assertFalse(self.server.vevo2_generation_lock.locked())

    def test_non_full_render_stops_before_worker(self):
        spans = deepcopy(self.body["spans"])
        for span in spans.values():
            span["start_sample"] = 100
        project = self.store.create_repair(self.project_id, {"spans": spans})
        repair = project["repairs"][-1]
        body = {**self.body, "spans": spans, "document_revision": project["document_revision"]}
        with patch("vocal_repairer.adapters.vevo2_fm.ManagedSubprocessController.run") as worker:
            self.assertEqual(self.request(path=f"/api/projects/{self.project_id}/candidates/{repair['repair_id']}/vevo2-fm", body=body)[0], 400)
            worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
