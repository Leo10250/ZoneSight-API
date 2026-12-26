import time
import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from core.config import ExplicitSettings, Settings
from core.state import Camera
from worker.infer import FrameRate, monitor, run_inference
from worker.capture import Frame, capture_loop, stream
from models.metrics import Detection
from services.tracker import Tracker


class WorkerTests(unittest.TestCase):
    def test_pause_during_receive_discards_the_pending_observation(self):
        with TemporaryDirectory() as folder:
            cam = Camera(
                ExplicitSettings(
                    DATA_DIR=Path(folder), ZONES_PATH=Path(folder) / "zones.json"
                )
            )
            channel = Mock()
            channel.poll.return_value = True

            def receive():
                with cam.controls:
                    cam.paused.set()
                    cam.restart.set()
                return Frame(
                    b"late",
                    [],
                    {},
                    (32, 64),
                    time.time(),
                    time.monotonic(),
                    1.0,
                    "cpu",
                    False,
                )

            channel.recv.side_effect = receive
            tracker = Tracker(cam.settings)
            with (
                patch.object(cam.history, "record", return_value=[]) as write,
                patch.object(
                    tracker, "process_detections", return_value=({}, [])
                ) as process,
            ):
                monitor(cam, channel, tracker)
            process.assert_not_called()
            write.assert_not_called()
            self.assertEqual(cam.snapshot().ts, 0)

    def test_paused_worker_flushes_without_a_camera(self):
        with TemporaryDirectory() as folder:
            cam = Camera(
                Settings(
                    _env_file=None,
                    DATA_DIR=Path(folder),
                    ZONES_PATH=Path(folder) / "zones.json",
                )
            )
            cam.paused.set()
            cam.history.next_cleanup = 0
            with (
                patch.object(cam.stop, "wait", side_effect=lambda _: cam.stop.set()),
                patch("worker.infer.run_process") as capture,
            ):
                run_inference(cam)
            capture.assert_not_called()
            self.assertGreater(cam.history.next_cleanup, 0)

    def test_uneven_frame_rate_uses_elapsed_time(self):
        rate = FrameRate()
        for cycle in range(5):
            rate.measure(cycle * 0.2)
            rate.measure(cycle * 0.2 + 0.01)
        self.assertAlmostEqual(rate.measure(1.0), 10)

    def test_failed_jpeg_does_not_commit_tracks(self):
        with TemporaryDirectory() as folder:
            cam = Camera(
                Settings(
                    _env_file=None,
                    DATA_DIR=Path(folder),
                    ZONES_PATH=Path(folder) / "zones.json",
                )
            )
            published = []
            image = np.zeros((32, 64, 3), dtype=np.uint8)
            capture = Mock()
            capture.read.return_value = (True, image)
            detector = Mock()
            detector.track.return_value = (
                [Detection(tracking_id=1, cls="person", conf=0.9, xyxy=(2, 4, 15, 30))],
                {"person": 1},
                image,
            )
            with (
                patch("worker.capture._open_capture", return_value=capture),
                patch("worker.capture.cv2.imencode", return_value=(False, None)),
                self.assertRaises(RuntimeError),
            ):
                stream(cam.settings, detector, published.append, cam.stop)
            self.assertFalse(published)
            capture.release.assert_called_once()

    def test_reconnect_and_release(self):
        with TemporaryDirectory() as folder:
            cam = Camera(
                Settings(
                    _env_file=None,
                    DATA_DIR=Path(folder),
                    ZONES_PATH=Path(folder) / "zones.json",
                )
            )
            capture = Mock()
            capture.isOpened.return_value = True
            image = np.zeros((32, 64, 3), dtype=np.uint8)
            capture.read.side_effect = [(False, None), (True, image), (False, None)]
            detector = Mock(device="cpu", half=False)
            detector.track.return_value = ([], {}, image)
            published = []

            def publish(frame, metrics, events, captured_at, layout):
                published.append(metrics)
                cam.stop.set()

            with (
                patch("worker.capture._open_capture", return_value=capture),
                patch("worker.capture.Detector", return_value=detector),
                patch.object(cam, "publish", side_effect=publish),
                patch.object(cam.stop, "wait"),
            ):
                packets = []

                def emit(item):
                    packets.append(item)
                    if len(packets) == 2:
                        cam.stop.set()

                capture_loop(cam.settings, emit, cam.stop)
                self.assertEqual(packets[0], "offline")
                cam.stop.clear()
                channel = Mock()
                channel.recv.side_effect = packets
                monitor(cam, channel, Tracker(cam.settings))
            self.assertEqual(capture.release.call_count, 2)
            self.assertEqual(published[0].img_shape, (32, 64))
            detector.reset.assert_called_once()
