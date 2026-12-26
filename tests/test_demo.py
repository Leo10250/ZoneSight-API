import asyncio
import gzip
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import av
import cv2

from app.server import ZoneSightServer
from models.metrics import Metrics
from services.zones_store import ZoneStore
from tools.benchmark import sha256
from tools.demo import EXAMPLE, demo_settings, main


def read(name):
    return json.loads((EXAMPLE / name).read_bytes())


class DemoTests(unittest.TestCase):
    @patch.dict(
        os.environ,
        CAMERAS="invalid",
        SOURCE="0",
        API_PASSWORD="unused",
        CONF="invalid",
        DATA_DIR="existing",
        ZONES_PATH="existing/zones.json",
    )
    def test_cli_uses_a_disposable_layout_and_ignores_host_configuration(self):
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / "model.pt"
            weights.touch()
            with (
                patch("sys.argv", ["demo", "--weights", str(weights)]),
                patch("tools.demo.create_app") as create,
                patch("app.server.ZoneSightServer") as server,
                patch("builtins.print"),
            ):

                def check_settings(settings):
                    self.assertEqual(len(settings.camera_settings()), 1)
                    self.assertEqual(settings.SOURCE, str(EXAMPLE / "input.mp4"))
                    self.assertIsNone(settings.API_PASSWORD)
                    self.assertEqual(settings.YOLO_WEIGHTS, str(weights.resolve()))
                    self.assertEqual(settings.CONF, read("health.json")["conf"])
                    self.assertEqual(settings.ZONES_PATH.parent, settings.DATA_DIR)
                    self.assertNotEqual(settings.ZONES_PATH, EXAMPLE / "zones.json")
                    self.assertEqual(
                        settings.ZONES_PATH.read_bytes(),
                        (EXAMPLE / "zones.json").read_bytes(),
                    )

                create.side_effect = check_settings
                main()
            config = server.call_args.args[0]
            self.assertEqual((config.host, config.port), ("127.0.0.1", 8000))
            self.assertEqual(config.timeout_graceful_shutdown, 3)
            server.return_value.run.assert_called_once()
            self.assertFalse(create.call_args.args[0].DATA_DIR.exists())

    def test_shutdown_stops_the_stream_before_waiting_for_http(self):
        config = Mock()
        cameras = {"hall": Mock(), "gate": Mock()}
        config.app.state.cameras = cameras
        server = ZoneSightServer(config)

        async def drain(sockets=None):
            for camera in cameras.values():
                camera.stop.set.assert_called_once()

        with patch("uvicorn.Server.shutdown", side_effect=drain) as shutdown:
            asyncio.run(server.shutdown())
            shutdown.assert_awaited_once()

    def test_missing_files_never_fall_back_to_a_device_or_model_download(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            sample = EXAMPLE / "input.mp4"
            for video, weights in [
                (work / "missing", sample),
                (sample, work / "absent.pt"),
            ]:
                with self.assertRaisesRegex(ValueError, "Missing local file"):
                    demo_settings(work, video, weights)
            self.assertEqual(list(work.iterdir()), [])


class PublishedExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(EXAMPLE / "frames.jsonl.gz") as stream:
            cls.frames = [json.loads(line) for line in stream]
        cls.version = ZoneStore(EXAMPLE / "zones.json").snapshot()[1]

    def test_websocket_frame_and_http_examples_are_from_the_same_observation(self):
        packet = read("metrics.json")
        self.assertEqual(packet, self.frames[137])
        metrics = Metrics.model_validate(packet)
        health = read("health.json")
        (camera,) = read("cameras.json")
        self.assertEqual(metrics.layout_version, self.version)
        self.assertEqual(metrics.ts, health["last_frame_ts"])
        self.assertEqual(metrics.ts, camera["ts"])
        self.assertEqual(camera["id"], metrics.camera_id)
        self.assertEqual(camera["occupancy"], metrics.occupancy["concourse"])
        self.assertEqual(
            metrics.img_shape, cv2.imread(str(EXAMPLE / "frame.jpg")).shape[:2]
        )
        self.assertEqual(metrics.counts, {"person": 8})
        self.assertEqual(
            [d.tracking_id for d in metrics.detections if d.zone], [9, 11, 15]
        )

    def test_video_preserves_all_publication_times_and_events(self):
        self.assertEqual(len(self.frames), 300)
        first = self.frames[0]["ts"]
        with av.open(str(EXAMPLE / "tracked.mp4")) as video:
            self.assertEqual(len(video.streams.audio), 0)
            for frame, observation in zip(
                video.decode(video=0), self.frames, strict=True
            ):
                self.assertAlmostEqual(
                    frame.time, observation["ts"] - first, delta=0.001
                )
                self.assertEqual(observation["status"], "live")
                self.assertEqual(observation["layout_version"], self.version)
        recorded = {e["id"]: e for m in self.frames for e in m["recent_events"]}
        self.assertEqual(
            read("events.json"), [recorded[i] for i in sorted(recorded, reverse=True)]
        )

    def test_benchmarks_reference_the_bundled_clip_and_layout(self):
        digest = sha256(EXAMPLE / "input.mp4")
        totals = Counter(e["type"] for e in read("events.json"))
        for device in ("cpu", "cuda"):
            report = read(f"benchmark-{device}.json")
            self.assertEqual([r["image_size"] for r in report], [416, 640])
            for run in report:
                self.assertEqual(run["source_sha256"], digest)
                self.assertEqual(run["layout_version"], self.version)
                self.assertEqual(run["tracker"], "bytetrack.yaml")
                self.assertEqual(run["weights"], "yolov8n.pt")
                self.assertEqual(run["confidence"], read("health.json")["conf"])
                self.assertEqual(len(run["passes"]), 3)
                self.assertEqual(run["iterations"], 3 * len(self.frames))
                for replay in run["passes"]:
                    self.assertEqual(replay["frames_with_tracks"], len(self.frames))
                    self.assertEqual(replay["events"], totals)
