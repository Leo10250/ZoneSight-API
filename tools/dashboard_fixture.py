"""Run real API routes against a synthetic camera for the UI contract check."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import uvicorn

from app.main import create_app
from core.config import Settings
from core.state import Camera
from models.metrics import Detection, Event, Metrics
from models.zone import Zones


def synthetic_camera(cam: Camera):
    zones = Zones.model_validate(
        [
            {
                "id": "entry",
                "name": "Entrance",
                "points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            }
        ]
    )
    cam.zones.replace(zones)
    frame = cv2.imencode(".jpg", np.full((240, 320, 3), 60, dtype=np.uint8))[
        1
    ].tobytes()
    events = [Event(ts=time.time(), type="entry", zone="entry", track_id=7)]
    while not cam.stop.is_set():
        cam.publish(
            frame,
            Metrics(
                camera_id=cam.settings.CAMERA_ID,
                status="live",
                ts=time.time(),
                fps=10,
                img_shape=(240, 320),
                counts={"person": 1},
                occupancy={"entry": 1},
                detections=[
                    Detection(
                        tracking_id=7,
                        cls="person",
                        conf=0.95,
                        xyxy=(100, 40, 200, 180),
                        zone="entry",
                        dwell_s=1,
                    )
                ],
            ),
            events,
            time.monotonic(),
        )
        events = []
        cam.stop.wait(0.1)


if __name__ == "__main__":
    with TemporaryDirectory() as path:
        settings = Settings(
            _env_file=None,
            DATA_DIR=Path(path),
            ZONES_PATH=Path(path) / "zones.json",
            ALLOW_ORIGINS="http://127.0.0.1:15519",
            API_PASSWORD="test-only",
            SECURE_COOKIES=False,
            PAIRING_ORIGIN="",
            CAMERAS=[],
        )
        uvicorn.run(
            create_app(settings, worker=synthetic_camera),
            host="127.0.0.1",
            port=18588,
            log_level="warning",
        )
