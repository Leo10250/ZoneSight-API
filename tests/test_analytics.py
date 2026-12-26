import unittest
import time
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient

from app.main import create_app
from core.config import Settings
from models.metrics import Detection, Event, Metrics
from models.zone import Zones
from services.analytics import boundaries
from services.tracker import Tracker


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.settings = Settings(
            _env_file=None,
            DATA_DIR=Path(temp.name),
            ZONES_PATH=Path(temp.name) / "zones.json",
        )
        self.tracker = Tracker(self.settings)
        self.layout = Zones.model_validate(
            [
                {
                    "id": "A",
                    "name": "Hall",
                    "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                    "capacity": 1,
                },
                {
                    "id": "L",
                    "name": "Door",
                    "kind": "line",
                    "points": [[0.2, 0.5], [0.8, 0.5]],
                },
            ]
        )

    def step(self, t, y, x=50, second=False):
        ds = [
            Detection(
                tracking_id=i, cls="person", conf=1, xyxy=(x - 2, y - 2, x + 2, y + 2)
            )
            for i in range(1, 3 if second else 2)
        ]
        return self.tracker.process_detections(
            ds, self.layout.root, (100, 100), now=t, ts=100 + t
        )

    def test_direction_jitter_and_finite_segment(self):
        self.step(0, 25)
        self.assertEqual(self.step(1, 50.1)[1], [])
        self.assertEqual([e.type for e in self.step(2, 60)[1]], ["cross_in"])
        self.assertEqual([e.type for e in self.step(3, 40)[1]], ["cross_out"])
        self.assertEqual(self.step(4, 40, 90)[1], [])
        self.assertEqual(self.step(5, 60, 90)[1], [])
        self.assertFalse(any(e.type.startswith("cross") for e in self.step(60, 40)[1]))

    def test_around_endpoint_is_not_a_crossing(self):
        self.step(0, 40)
        self.step(1, 49.9, 90)
        self.assertEqual(self.step(2, 60, 90)[1], [])

    def test_threshold_edge_triggers_and_ttl(self):
        self.assertEqual([e.type for e in self.step(0, 20)[1]], ["entry"])
        occupancy, events = self.step(1, 20, second=True)
        self.assertEqual(occupancy, {"A": 2})
        self.assertEqual([e.type for e in events], ["entry", "capacity"])
        self.assertEqual((events[-1].value, events[-1].capacity), (2, 1))
        self.assertEqual(self.step(2, 20, second=True)[1], [])
        self.assertEqual(self.step(3, 20)[1], [])
        self.assertEqual([e.type for e in self.step(4, 20)[1]], ["lost", "cleared"])

    def test_dst_boundaries(self):
        tz = ZoneInfo("America/New_York")
        self.assertEqual(len(boundaries(date(2025, 3, 9), 1, tz)) - 1, 23)
        self.assertEqual(len(boundaries(date(2025, 11, 2), 1, tz)) - 1, 25)

    def test_reports_preserve_observation_gaps_and_transfer_semantics(self):
        app = create_app(self.settings, worker=lambda cam: None)
        with TestClient(
            app, base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            cam = app.state.camera
            cam.zones.replace(self.layout)
            ts = time.time()
            events = [
                Event(type="entry", zone="A", ts=ts, track_id=1),
                Event(
                    type="transfer",
                    zone="B",
                    from_zone="A",
                    ts=ts,
                    track_id=1,
                    dwell_s=12,
                ),
                Event(
                    type="lost", zone="B", from_zone="B", ts=ts, track_id=1, dwell_s=60
                ),
                Event(type="capacity", zone="A", ts=ts, capacity=1, value=2),
                Event(type="cross_in", zone="L", ts=ts, track_id=1),
            ]
            metrics = Metrics(
                camera_id=cam.settings.CAMERA_ID,
                ts=ts,
                status="live",
                occupancy={"A": 2},
                img_shape=(100, 100),
                detections=[
                    Detection(
                        cls="person",
                        tracking_id=1,
                        zone="A",
                        xyxy=(0, 0, 100, 100),
                        conf=0.9,
                    ),
                    Detection(
                        cls="person",
                        tracking_id=None,
                        zone="A",
                        xyxy=(0, 0, 100, 100),
                        conf=0.9,
                    ),
                ],
            )
            cam.publish(b"test", metrics, events, time.monotonic())
            params = {
                "day": datetime.fromtimestamp(ts, timezone.utc).date().isoformat()
            }
            result = client.get("/analytics", params=params).json()
            total = result["total"]
            self.assertEqual(
                (
                    total["peak"],
                    total["entries"],
                    total["mean_dwell"],
                    total["alerts"],
                    total["cross_in"],
                ),
                (2, 2, 12, 1, 1),
            )
            self.assertEqual(result["heatmap"]["cells"], [[16, 9, 1]])
            self.assertEqual(sum(b["peak"] is None for b in result["series"]), 23)
            dest = client.get("/analytics", params=dict(params, zone="B")).json()
            self.assertIsNone(dest["total"]["mean_dwell"])
            self.assertEqual(dest["total"]["lost"], 1)
            self.assertEqual(dest["heatmap"]["cells"], [])
            src = client.get("/analytics", params=dict(params, zone="A", days=7)).json()
            self.assertEqual(src["total"]["mean_dwell"], 12)
            self.assertEqual(src["total"]["entries"], 1)
            self.assertEqual(len(src["series"]), 7)
            line = client.get("/analytics", params=dict(params, zone="L")).json()[
                "total"
            ]
            self.assertEqual(line["samples"], 1)
            self.assertIsNone(line["peak"])
            self.assertEqual(
                client.get(
                    "/analytics", params=dict(params, tz="not-a-zone")
                ).status_code,
                422,
            )
