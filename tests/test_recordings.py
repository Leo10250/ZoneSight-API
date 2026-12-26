import unittest
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
from fastapi.testclient import TestClient
import numpy as np

from core.config import Settings
from app.main import create_app
from models.metrics import Metrics


class RecordingTests(unittest.TestCase):
    def test_record_play_seek_delete(self):
        with TemporaryDirectory() as d:
            s = Settings(
                _env_file=None, DATA_DIR=Path(d), ZONES_PATH=Path(d) / "zones.json"
            )
            app = create_app(s, worker=lambda cam: None)
            with TestClient(
                app, base_url="http://localhost", client=("127.0.0.1", 50000)
            ) as client:
                self.assertEqual(client.post("/recordings/start").status_code, 409)
                cam = app.state.camera
                m = Metrics(camera_id=s.CAMERA_ID, status="live", ts=time.time())
                image = np.zeros((65, 97, 3), np.uint8)
                frame = cv2.imencode(".jpg", image)[1].tobytes()
                cam.publish(frame, m, [], time.monotonic())
                self.assertEqual(client.post("/recordings/start").status_code, 202)
                self.assertEqual(client.post("/recordings/start").status_code, 409)
                self.assertIsNotNone(cam.snapshot().recording_since)
                start = time.monotonic()
                for i in range(1, 10):
                    image.fill(i * 20)
                    cam.publish(
                        cv2.imencode(".jpg", image)[1].tobytes(), m, [], start + i / 10
                    )
                response = client.post("/recordings/stop")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIsNone(cam.snapshot().recording_since)
                info = client.get("/recordings").json()[0]
                self.assertEqual(info["frames"], 10)
                url = "/recordings/" + info["id"]
                with av.open(str(cam.recorder.path(info["id"]))) as clip:
                    frames = list(clip.decode(video=0))
                    self.assertEqual(len(frames), 10)
                    self.assertAlmostEqual(frames[-1].time, 0.9, delta=0.2)
                seek = client.get(url, headers={"Range": "bytes=1-12"})
                self.assertEqual(seek.status_code, 206)
                self.assertEqual(len(seek.content), 12)
                self.assertNotIn("content-disposition", seek.headers)
                attachment = client.get(url + "?download=true")
                self.assertIn("attachment", attachment.headers["content-disposition"])
                self.assertEqual(len(attachment.content), info["size"])
                self.assertEqual(client.get("/recordings/bad").status_code, 422)
                self.assertEqual(client.delete(url).status_code, 204)
                self.assertEqual(client.get(url).status_code, 404)
                self.assertEqual(client.get("/recordings").json(), [])
                cam.recorder.budget = 1
                cam.recorder.start(frame)
                cam.recorder.stop(wait=True)
                self.assertIn("too large", cam.recorder.status()[1])
                self.assertEqual(cam.recorder.clips(), [])
