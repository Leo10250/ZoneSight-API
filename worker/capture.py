"""One YOLO and ByteTrack instance per process. ByteTrack resets global IDs."""

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from core.config import Settings
from models.metrics import Detection
from services.detector import Detector

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: bytes
    detections: list[Detection]
    counts: dict[str, int]
    shape: tuple[int, int]
    timestamp: float
    captured: float
    inference_ms: float
    device: str
    half: bool


def _open_capture(settings: Settings):
    if settings.source_is_index:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        return cv2.VideoCapture(int(settings.SOURCE), backend)
    if settings.SOURCE.lower().startswith(
        ("rtsp://", "rtsps://", "https://", "http://")
    ):
        timeout = max(1000, int(settings.FRAME_TIMEOUT * 1000))
        return cv2.VideoCapture(
            settings.SOURCE,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                timeout,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                timeout,
            ],
        )
    return cv2.VideoCapture(settings.SOURCE)


def stream(
    settings: Settings, detector: Detector, emit: Callable[[Frame | str], None], stop
) -> None:
    capture = _open_capture(settings)
    last_frame = None
    try:
        local_file = (
            not settings.source_is_index
            and "://" not in settings.SOURCE
            and Path(settings.SOURCE).is_file()
        )
        rate = capture.get(cv2.CAP_PROP_FPS) if local_file else 0
        while not stop.is_set() and capture.isOpened():
            ok, frame = capture.read()
            if not ok or frame is None:
                return
            now, ts = time.monotonic(), time.time()
            if last_frame is not None and now - last_frame > settings.FRAME_TIMEOUT:
                detector.reset()
            start = time.perf_counter()
            detections, counts, annotated = detector.track(frame)
            latency = (time.perf_counter() - start) * 1000
            encoded, image = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY]
            )
            if not encoded:
                raise RuntimeError("JPEG encoding failed")
            emit(
                Frame(
                    image.tobytes(),
                    detections,
                    counts,
                    frame.shape[:2],
                    ts,
                    now,
                    round(latency, 2),
                    str(detector.device),
                    detector.half,
                )
            )
            last_frame = now
            if rate > 0:
                stop.wait(max(0, now + 1 / rate - time.monotonic()))
    finally:
        capture.release()


def capture_loop(settings: Settings, emit, stop):
    detector = None
    while not stop.is_set():
        try:
            if detector is None:
                detector = Detector(settings)
            else:
                detector.reset()
            stream(settings, detector, emit, stop)
            if not stop.is_set():
                emit("offline")
        except (BrokenPipeError, EOFError):
            break
        except Exception as exc:
            log.error(
                "Camera %s failed (%s), retrying",
                settings.CAMERA_ID,
                type(exc).__name__,
            )
            detector = None
            emit("error")
        stop.wait(1 if detector is not None else 5)


def capture_process(settings: Settings, output, stop):
    # Avoid diagnostics from camera libraries that can contain source credentials.
    cv2.setLogLevel(0)
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    with output:
        capture_loop(settings, output.send, stop)
