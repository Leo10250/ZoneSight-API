import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from core.config import Settings
from models.metrics import Detection
from models.zone import Zone
from services.detector import parse_boxes, annotate
from services.geometry import point_inside_polygon
from services.tracker import Tracker


def detection(x=10, key=7, label="person"):
    return Detection(tracking_id=key, cls=label, conf=0.9, xyxy=(x - 5, 10, x + 5, 30))


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker(
            Settings(
                _env_file=None, OCCUPANCY_CLASSES="person", TRACK_EXPIRATION_TIME=1.5
            )
        )
        self.zones = (
            Zone(id="a", name="A", points=[(0, 0), (0.4, 0), (0.4, 1), (0, 1)]),
            Zone(id="b", name="B", points=[(0.4, 0), (0.8, 0), (0.8, 1), (0.4, 1)]),
        )

    def step(self, now, *detections):
        return self.tracker.process_detections(
            list(detections), self.zones, (100, 100), now=now, ts=1000 + now
        )

    def test_entry_transfer_exit_and_dwell(self):
        occupancy, events = self.step(0, detection())
        self.assertEqual(occupancy, {"a": 1, "b": 0})
        self.assertEqual(events[0].type, "entry")
        d = detection(40)
        self.assertEqual(self.step(1, d)[1], [])
        self.assertEqual(d.dwell_s, 1)
        _, events = self.step(2, detection(60))
        self.assertEqual(
            (events[0].type, events[0].from_zone, events[0].zone, events[0].dwell_s),
            ("transfer", "a", "b", 2),
        )
        occupancy, events = self.step(3, detection(90))
        self.assertEqual(events[0].type, "exit")
        self.assertEqual(events[0].dwell_s, 1)
        self.assertEqual(occupancy["b"], 0)

    def test_gap_is_not_credited_to_dwell_or_confirmed_exit(self):
        self.step(0, detection())
        self.step(1, detection())
        self.assertEqual(self.step(2)[0]["a"], 1)
        occupancy, events = self.step(61)
        self.assertEqual(occupancy["a"], 0)
        self.assertEqual((events[0].type, events[0].dwell_s), ("lost", 1))
        self.assertFalse(self.step(62)[1])

    def test_renaming_and_unrelated_edits_preserve_dwell(self):
        self.step(0, detection())
        self.zones = (self.zones[0].model_copy(update={"name": "Renamed"}),)
        d = detection()
        self.assertEqual(self.step(1, d)[1], [])
        self.assertEqual(d.dwell_s, 1)
        self.zones = ()
        self.assertEqual([e.type for e in self.step(2, detection())[1]], ["lost"])

    def test_id_reuse_after_gap(self):
        self.step(0, detection())
        d = detection()
        _, events = self.step(20, d)
        self.assertEqual([e.type for e in events], ["lost", "entry"])
        self.assertEqual(d.dwell_s, 0)

    def test_non_person_and_untracked_excluded(self):
        self.assertEqual(
            self.step(1, detection(label="dog"), detection(key=None)),
            ({"a": 0, "b": 0}, []),
        )

    def test_edges_are_inclusive(self):
        for point in [(0, 0), (0.4, 1), (0.2, 0), (0.2, 1), (0, 0.4), (0.4, 0.3)]:
            self.assertTrue(point_inside_polygon(*point, self.zones[0].points))
        self.assertFalse(point_inside_polygon(0.41, 0.6, self.zones[0].points))

    def test_untracked_boxes_are_kept(self):
        class Boxes:
            id = None
            cls = np.array([0])
            conf = np.array([0.9])
            xyxy = np.array([[0, 1, 2, 3]])

            def cpu(self):
                return self

            def __len__(self):
                return 1

        result = parse_boxes(Boxes(), {0: "person"})
        self.assertEqual(len(result), 1)
        self.assertIsNone(result[0].tracking_id)
        original = np.zeros((64, 120, 3), dtype=np.uint8)
        self.assertTrue(annotate(original, result).any())
        self.assertFalse(original.any())

    def test_settings(self):
        with patch.dict("os.environ", {"HALF": "0", "TRACK_MISS_TTL": "9"}, clear=True):
            s = Settings(_env_file=None)
            self.assertFalse(s.USE_HALF_PRECISION)
            self.assertEqual(s.TRACK_EXPIRATION_TIME, 9)
            self.assertEqual(s.occupancy_classes_set, {"person"})
        for setting in [{"CONF": 1.2}, {"STREAM_FPS": 0}, {"OCCUPANCY_CLASSES": " , "}]:
            with self.assertRaises(ValidationError):
                Settings(_env_file=None, **setting)
