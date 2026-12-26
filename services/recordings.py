"""Manual, camera-local clips. A bounded encoder queue never blocks inference."""

import logging
from fractions import Fraction
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time
from uuid import uuid4

import av
import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from core.config import Settings
from services.zones_store import write_atomic

log = logging.getLogger(__name__)


class Clip(BaseModel):
    id: str
    started: float
    seconds: float
    size: int
    frames: int


class RecordingError(Exception):
    pass


class Recorder:
    def __init__(self, settings: Settings):
        self.directory = settings.DATA_DIR / "recordings" / settings.CAMERA_ID
        self.limit = settings.RECORD_LIMIT_SECONDS
        self.budget = settings.RECORD_LIMIT_MB * 1024 * 1024
        self.fps = min(20, max(1, round(settings.STREAM_FPS)))
        self.timeout = settings.FRAME_TIMEOUT
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()
        self.worker: threading.Thread | None = None
        self.started: float | None = None
        self.error: str | None = None
        self.stop_flag = threading.Event()
        self.queue: Queue[tuple[float, bytes]] = Queue(maxsize=12)
        self.next_frame = 0.0

    def status(self):
        with self.lock:
            return self.started, self.error

    def start(self, jpg: bytes):
        with self.start_lock:
            if self.status()[0] is not None:
                raise RecordingError("Recording already in progress")
            self.directory.mkdir(parents=True, exist_ok=True)
            remaining = self.budget - sum(
                p.stat().st_size for p in self.directory.glob("*.mp4")
            )
            if remaining <= 0:
                raise RecordingError(
                    "Storage limit reached. Delete a clip before recording."
                )
            self._begin(jpg, remaining)

    def _begin(self, jpg: bytes, remaining: int):
        with self.lock:
            self.started = time.time()
            self.error = None
            self.stop_flag.clear()
            self.queue = Queue(maxsize=12)
            begin = time.monotonic()
            self.queue.put_nowait((begin, jpg))
            self.next_frame = begin + 1 / self.fps
            self.worker = threading.Thread(
                target=self._encode, args=(begin, self.started, remaining), daemon=True
            )
            self.worker.start()

    def offer(self, jpg: bytes, captured: float):
        with self.lock:
            if (
                self.started is None
                or self.stop_flag.is_set()
                or captured < self.next_frame
            ):
                return
            try:
                self.queue.put_nowait((captured, jpg))
                self.next_frame = captured + 1 / self.fps
            except Full:
                # Preserve the original timestamps when the encoder falls behind.
                pass

    def stop(self, wait: bool = False):
        with self.lock:
            self.stop_flag.set()
            worker = self.worker
        if wait and worker:
            worker.join(timeout=5)

    def _encode(self, begin: float, started: float, remaining: int):
        key = uuid4().hex
        tmp = self.directory / (key + ".partial")
        path = self.directory / (key + ".mp4")
        problem = None
        try:
            stream = None
            frames = 0
            last = begin
            with av.open(
                str(tmp), "w", format="mp4", options={"movflags": "+faststart"}
            ) as container:
                while not self.stop_flag.is_set() or not self.queue.empty():
                    try:
                        stamp, jpg = self.queue.get(timeout=0.1)
                    except Empty:
                        if (
                            time.monotonic() - last > self.timeout
                            or time.monotonic() - begin >= self.limit
                        ):
                            break
                        continue
                    if stamp - begin > self.limit:
                        break
                    image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise RecordingError("Cannot decode the camera image")
                    h, w = image.shape[:2]
                    if stream is None:
                        stream = container.add_stream("libx264", rate=self.fps)
                        stream.width = w - w % 2
                        stream.height = h - h % 2
                        stream.pix_fmt = "yuv420p"
                        stream.time_base = stream.codec_context.time_base = Fraction(
                            1, 1000
                        )
                        stream.options = {
                            "crf": "23",
                            "preset": "veryfast",
                            "tune": "zerolatency",
                        }
                    if (stream.width, stream.height) != (w - w % 2, h - h % 2):
                        problem = (
                            "Recording stopped because the camera resolution changed."
                        )
                        break
                    frame = av.VideoFrame.from_ndarray(
                        image[: stream.height, : stream.width], format="bgr24"
                    )
                    frame.time_base = Fraction(1, 1000)
                    frame.pts = round((stamp - begin) * 1000)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    frames += 1
                    last = stamp
                    if tmp.stat().st_size >= remaining:
                        problem = "Recording stopped at the storage limit."
                        break
                if stream is None:
                    raise RecordingError("No frames received")
                for packet in stream.encode():
                    container.mux(packet)
            clip = Clip(
                id=key,
                started=started,
                seconds=round(last - begin + 1 / self.fps, 3),
                frames=frames,
                size=tmp.stat().st_size,
            )
            if clip.size > remaining:
                problem = "Clip too large to save. Delete an older recording or increase the storage limit."
                return
            tmp.replace(path)
            write_atomic(path.with_suffix(".json"), clip.model_dump_json())
        except Exception:
            log.exception("Clip encoding failed")
            problem = "Could not save recording. Check storage and video codec support."
            path.unlink(missing_ok=True)
        finally:
            with self.lock:
                self.error = problem
                self.started = None
            tmp.unlink(missing_ok=True)

    def clips(self) -> list[Clip]:
        result = []
        for file in self.directory.glob("*.json"):
            try:
                clip = Clip.model_validate_json(file.read_bytes())
                if file.stem == clip.id and file.with_suffix(".mp4").is_file():
                    result.append(clip)
            except (ValidationError, OSError):
                log.warning("A recording is unavailable")
        return sorted(result, key=lambda c: c.started, reverse=True)

    def path(self, key: str) -> Path:
        return self.directory / (key + ".mp4")
