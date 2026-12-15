from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from vocal_repairer.project_store import ProjectStore
from vocal_repairer.server import create_server

from tests.helpers import wav_fixture


class Phase2CServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary.name))
        project = self.store.create_project("Phase 2-C API", 48_000)
        self.project_id = project["project_id"]
        self.store.set_track(
            self.project_id,
            "current_cover",
            wav_fixture(sample_rate=48_000, seconds=0.2, frequency_hz=330),
            "current.wav",
        )
        project = self.store.create_repair(
            self.project_id,
            {
                "label": "API quality",
                "spans": {
                    "semantic_span": {"start_sample": 3_000, "end_sample": 4_000},
                    "blend_span": {"start_sample": 2_800, "end_sample": 4_200},
                    "render_span": {"start_sample": 2_500, "end_sample": 4_500},
                },
            },
        )
        self.repair_id = project["repairs"][0]["repair_id"]
        project = self.store.import_candidate(
            self.project_id,
            self.repair_id,
            wav_fixture(sample_rate=48_000, seconds=2_000 / 48_000, frequency_hz=550),
            "candidate.wav",
        )
        self.manual_id = project["candidates"][0]["candidate_id"]
        self.server = create_server(self.store, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=5
        )
        status, headers, session = self._request("GET", "/api/session")
        self.assertEqual(status, 200)
        self.token = json.loads(session)["token"]
        self.cookie = headers["Set-Cookie"].split(";", 1)[0]

    def tearDown(self) -> None:
        self.connection.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temporary.cleanup()

    def _request(self, method: str, path: str, value: dict | None = None, *, token: bool = False):
        body = b"" if value is None else json.dumps(value).encode("utf-8")
        headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
        if token:
            headers["X-VR-Token"] = self.token
        else:
            headers["Cookie"] = getattr(self, "cookie", "")
        self.connection.request(method, path, body=body, headers=headers)
        response = self.connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()

    def _json(self, method: str, path: str, value: dict | None = None, *, token: bool = False):
        status, _, body = self._request(method, path, value, token=token)
        return status, json.loads(body)

    def test_workflow_quality_projection_and_review_api(self) -> None:
        status, project = self._json(
            "POST",
            f"/api/projects/{self.project_id}/quality/workflows/{self.repair_id}",
            {},
            token=True,
        )
        self.assertEqual(status, 200)
        projection = project["quality_state"]
        self.assertEqual(len(projection["candidate_summaries"]), 2)
        self.assertEqual(projection["latest_ranking"]["weight_profile_status"], "EXPERIMENTAL")
        self.assertEqual(projection["latest_review"]["status"], "PENDING")
        self.assertTrue(any(item["candidate_type"] == "NO_OP" for item in projection["candidate_summaries"]))

        status, quality = self._json(
            "GET", f"/api/projects/{self.project_id}/quality"
        )
        self.assertEqual(status, 200)
        self.assertEqual(quality["latest_review"]["review_id"], projection["latest_review"]["review_id"])

        review_id = projection["latest_review"]["review_id"]
        status, error = self._json(
            "POST",
            f"/api/projects/{self.project_id}/quality/reviews/{review_id}/complete",
            {"selected_candidate_id": self.manual_id},
            token=True,
        )
        self.assertEqual(status, 409)
        self.assertEqual(error["error"]["code"], "CONFLICT")

        no_op_id = projection["latest_ranking"]["no_op_candidate_id"]
        status, completed = self._json(
            "POST",
            f"/api/projects/{self.project_id}/quality/reviews/{review_id}/complete",
            {"selected_candidate_id": no_op_id},
            token=True,
        )
        self.assertEqual(status, 200)
        self.assertEqual(completed["quality_state"]["latest_review"]["status"], "COMPLETED")
        self.assertEqual(completed["adoptions"][0]["candidate_id"], no_op_id)

    def test_quality_mutations_require_session_token_and_direct_bypass_is_rejected(self) -> None:
        status, error = self._json(
            "POST",
            f"/api/projects/{self.project_id}/quality/workflows/{self.repair_id}",
            {},
        )
        self.assertEqual(status, 403)
        self.assertEqual(error["error"]["code"], "INVALID_SESSION_TOKEN")
        self.connection.close()
        self.connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_address[1], timeout=5
        )
        status, _ = self._json(
            "POST",
            f"/api/projects/{self.project_id}/quality/workflows/{self.repair_id}",
            {},
            token=True,
        )
        self.assertEqual(status, 200)
        status, error = self._json(
            "POST",
            f"/api/projects/{self.project_id}/adoptions/{self.manual_id}",
            {},
            token=True,
        )
        self.assertEqual(status, 409)
        self.assertIn("finalized HumanReview", error["error"]["message"])

    def test_burst_noise_api_records_only_model_free_evidence(self) -> None:
        status, project = self._json(
            "POST",
            f"/api/projects/{self.project_id}/quality/benchmarks/burst-noise",
            {},
            token=True,
        )
        self.assertEqual(status, 201)
        self.assertEqual(project["quality_state"]["benchmark_runs"][0]["corruption_family"], "BURST_NOISE")
        status, health = self._json("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertFalse(health["model_execution"])
        self.assertEqual(health["quality_pipeline"], "MODEL_FREE")


if __name__ == "__main__":
    unittest.main()
