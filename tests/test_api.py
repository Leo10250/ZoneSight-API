import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from core.config import Settings
from models.metrics import Detection, Event, Metrics
from services.zones_store import ZoneStore

ORIGIN = "http://localhost:5173"
ZONE = {
    "id": "a",
    "name": "Lobby",
    "color": "#6095d4",
    "kind": "area",
    "capacity": None,
    "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
}


class ApiTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "zones.json"
        self.settings = Settings(
            _env_file=None,
            ZONES_PATH=self.path,
            DATA_DIR=self.path.parent / "data",
            SOURCE="rtsp://user:private@camera",
            ALLOW_ORIGINS=ORIGIN,
            CAMERA_ID="cam-1",
        )
        self.app = create_app(self.settings, worker=lambda cam: None)
        client = TestClient(
            self.app, base_url="http://localhost", client=("127.0.0.1", 50000)
        )
        self.client = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.cam = self.app.state.camera

    def publish(self, age=0):
        self.observed = time.time()
        event = Event(ts=self.observed, type="entry", track_id=7, zone="lobby")
        detection = Detection(
            tracking_id=7,
            cls="person",
            conf=0.9,
            xyxy=(40, 40, 160, 200),
            zone="lobby",
            dwell_s=0,
        )
        self.cam.publish(
            b"test",
            Metrics(
                camera_id="cam-1",
                status="live",
                ts=event.ts,
                fps=20,
                img_shape=(480, 640),
                counts={"person": 1},
                detections=[detection],
                occupancy={"lobby": 1},
            ),
            [event],
            time.monotonic() - age,
        )

    def test_websocket(self):
        data = json.loads(Path("tests/fixtures/metrics.json").read_text())
        with self.client.websocket_connect(
            "ws://localhost/ws", headers={"Origin": ORIGIN}
        ) as ws:
            waiting = ws.receive_json()
            self.assertEqual(waiting.keys(), data.keys())
            self.assertIsNone(waiting["occupancy"])
            self.publish()
            data["layout_version"] = self.cam.zones.snapshot()[1]
            data["ts"] = data["recent_events"][0]["ts"] = self.observed
            self.assertEqual(ws.receive_json(), data)
        self.assertEqual(self.client.get("/events").json(), data["recent_events"])
        self.assertTrue(self.client.get("/health").json()["ok"])

    def test_expired_events_are_hidden_in_live_and_database(self):
        self.publish()
        with patch("time.time", return_value=self.observed + 86400 * 31):
            self.assertEqual(self.cam.snapshot().recent_events, [])
            self.assertEqual(self.cam.history.events(1), [])
        self.assertEqual(
            self.client.get("/events?before_id=9223372036854775808").status_code, 422
        )

    def test_disallowed_origin(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(
                "ws://localhost/ws", headers={"Origin": "https://not.example"}
            ):
                self.fail("disallowed socket")

    def test_stale_frame(self):
        self.publish(120)
        health = self.client.get("/health")
        self.assertNotIn("private", health.text)
        self.assertFalse(health.json()["ok"])
        self.assertEqual(health.json()["status"], "stale")
        self.assertIsNone(self.cam.frame()[1])
        self.assertIsNone(self.cam.snapshot().occupancy)
        self.assertFalse(self.cam.snapshot().counts)

    def test_zones_round_trip_conflict_and_disk_failure(self):
        tag = self.client.get("/zones").headers["etag"]
        saved = self.client.put("/zones", json=[ZONE], headers={"If-Match": tag})
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(
            self.client.put("/zones", json=[], headers={"If-Match": tag}).status_code,
            412,
        )
        with patch("services.zones_store.os.replace", side_effect=OSError):
            self.assertEqual(self.client.put("/zones", json=[]).status_code, 503)
        self.assertEqual(self.client.get("/zones").json(), [ZONE])
        self.assertEqual(json.loads(self.path.read_text()), [ZONE])
        self.assertEqual(list(self.path.parent.glob("tmp*")), [])

    def test_reject_bad_polygons(self):
        for body in [
            [ZONE, ZONE],
            [dict(ZONE, id=" ")],
            [dict(ZONE, points=[[0, 0], [0, 0], [1, 1]])],
            [dict(ZONE, points=[[0, 0], [1, 1], [1, 0], [0, 1]])],
            [dict(ZONE, points=[[0, 0], [0.5, 0.5], [1, 1]])],
            [dict(ZONE, points=[[0, 0], [1, 0], [1, 2]])],
        ]:
            self.assertEqual(self.client.put("/zones", json=body).status_code, 422)

    def test_corrupt_file_is_not_silently_discarded(self):
        self.path.write_text("[")
        with self.assertRaises(ValidationError):
            ZoneStore(self.path)
