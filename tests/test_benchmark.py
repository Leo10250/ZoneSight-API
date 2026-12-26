from io import StringIO
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from core.config import ExplicitSettings
from models.metrics import Detection
from models.zone import Zones
from services.detector import Detector
from tools.benchmark import main, measure, sample_frames, summarize
from tools.demo import EXAMPLE


class BenchmarkTests(unittest.TestCase):
    def test_camera_rejects_zero_confidence_like_the_benchmark(self):
        with self.assertRaisesRegex(ValueError, "CONF"):
            ExplicitSettings(CONF=0)

    def test_zero_confidence_would_be_silently_changed_by_ultralytics(self):
        with (
            patch.dict(sys.modules, torch=Mock()),
            patch("sys.argv", ["benchmark", "clip.mp4", "--conf", "0"]),
            patch("sys.stderr", new_callable=StringIO) as stderr,
            self.assertRaises(SystemExit) as failure,
        ):
            main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("confidence greater than 0", stderr.getvalue())

    def test_fps_uses_total_time(self):
        self.assertEqual(
            summarize([10, 20, 30, 40]),
            dict(fps=40, median_ms=25, p95_ms=38.5, iterations=4),
        )

    def test_replay_uses_video_frames_with_a_limit_or_the_whole_clip(self):
        for limit, expected in [(2, 2), (None, 300)]:
            with sample_frames(EXAMPLE / "input.mp4", limit) as (frames, rate):
                self.assertEqual(rate, 25)
                first = next(frames)
                self.assertEqual(first.shape, (540, 960, 3))
                self.assertEqual(1 + sum(1 for _ in frames), expected)
        with sample_frames(EXAMPLE / "frame.jpg", 3) as (frames, rate):
            self.assertIsNone(rate)
            self.assertEqual(len(list(frames)), 3)

    @patch("tools.benchmark.cv2.VideoCapture")
    @patch("tools.benchmark.cv2.imread", return_value=None)
    def test_truncation_fails_and_unknown_length_allows_eof(self, _, video):
        capture = video.return_value
        for length in (20, 0):
            capture.get.side_effect = [25.0, length]
            capture.read.side_effect = [(True, object()), (False, None)]
            with sample_frames(Path("clip.mp4"), 5) as (frames, _):
                if length:
                    with self.assertRaisesRegex(ValueError, "after 1 of 5"):
                        list(frames)
                else:
                    self.assertEqual(len(list(frames)), 1)
            capture.release.assert_called_once()
            capture.reset_mock()

    def test_explicit_cpu_keeps_the_same_persistent_bytetrack_configuration(self):
        torch, ultralytics = Mock(), Mock()
        torch.cuda.is_available.return_value = True
        model = ultralytics.YOLO.return_value
        tracker = Mock()
        model.predictor.trackers = [tracker]
        model.track.return_value = [Mock(boxes=None, names={})]
        with patch.dict(sys.modules, torch=torch, ultralytics=ultralytics):
            settings = ExplicitSettings(CONF=0.65)
            detector = Detector(settings, device="cpu")
            self.assertTrue(Detector(settings).half)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detector.track(frame)
        options = model.track.call_args.kwargs
        self.assertEqual(options["device"], "cpu")
        self.assertFalse(options["half"])
        self.assertEqual(options["tracker"], "bytetrack.yaml")
        self.assertTrue(options["persist"])
        self.assertEqual(options["conf"], 0.65)
        detector.reset()
        tracker.reset.assert_called_once()

    def test_replays_start_fresh_and_use_video_time_for_crossings_and_expiry(self):
        zones = Zones.model_validate_json((EXAMPLE / "zones.json").read_bytes())
        detector = Mock(settings=ExplicitSettings(TRACK_EXPIRATION_TIME=1.5))
        sync = Mock()
        frame = np.zeros((100, 200, 3), dtype=np.uint8)

        def detection(y):
            return Detection(
                tracking_id=12, cls="person", conf=0.9, xyxy=(90, y - 5, 110, y + 5)
            )

        for _ in range(2):
            inside = detection(60)
            detector.track.side_effect = [
                ([detection(40)], {}, frame),
                ([inside], {}, frame),
                ([], {}, frame),
                ([], {}, frame),
            ]
            timings, stats = measure(detector, zones, [frame] * 4, 1, sync)
            self.assertEqual(inside.dwell_s, 1.0)
            self.assertEqual(len(timings), 4)
            self.assertEqual(stats["frames_with_tracks"], 2)
            self.assertEqual(stats["distinct_track_ids"], 1)
            self.assertEqual(stats["peak_occupancy"], 1)
            self.assertEqual(stats["events"], {"entry": 1, "cross_in": 1, "lost": 1})
        self.assertEqual(detector.reset.call_count, 2)
        self.assertEqual(sync.call_count, 8)
