"""Supervise one isolated capture process and publish complete frames to the API."""

import logging
from collections import deque
import multiprocessing
import time

from core.state import Camera
from models.metrics import Metrics
from services.tracker import Tracker
from worker.capture import Frame, capture_process

log = logging.getLogger(__name__)


class FrameRate:
    """Measure completed frame intervals over the last second, including slow frames."""

    def __init__(self):
        self.times: deque[float] = deque(maxlen=512)

    def measure(self, stamp: float) -> float:
        self.times.append(stamp)
        while len(self.times) > 2 and stamp - self.times[1] >= 1:
            self.times.popleft()
        elapsed = stamp - self.times[0]
        return (len(self.times) - 1) / elapsed if elapsed >= 0.1 else 0.0


def monitor(camera: Camera, channel, tracker: Tracker) -> None:
    settings = camera.settings
    rate = FrameRate()
    last_frame = None
    activity = time.monotonic()
    while not (camera.stop.is_set() or camera.restart.is_set()):
        if not channel.poll(0.2):
            now = time.monotonic()
            if last_frame is not None and now - last_frame > settings.FRAME_TIMEOUT:
                camera.unavailable("stale", tracker.expire(time.time()))
                last_frame = None
                rate = FrameRate()
            # Native camera drivers can hang even with OpenCV timeouts.
            if now - activity > max(60, settings.FRAME_TIMEOUT * 2):
                raise TimeoutError
            continue
        item = channel.recv()
        # Pause uses this same lock. Never hold it while waiting on the pipe.
        with camera.controls:
            if camera.restart.is_set() or camera.stop.is_set():
                return
            activity = time.monotonic()
            if (
                not isinstance(item, Frame)
                or activity - item.captured > settings.FRAME_TIMEOUT
            ):
                status = item if isinstance(item, str) else "stale"
                camera.unavailable(status, tracker.expire(time.time()))
                last_frame = None
                rate = FrameRate()
                continue
            camera.device, camera.half = item.device, item.half
            now, ts = item.captured, item.timestamp
            events = []
            if last_frame is not None and now - last_frame > settings.FRAME_TIMEOUT:
                events = tracker.expire(ts)
                rate = FrameRate()
            fps = rate.measure(now)
            layout = camera.zones.snapshot()
            height, width = item.shape
            occupancy, updates = tracker.process_detections(
                item.detections, layout[0].root, (width, height), now=now, ts=ts
            )
            events.extend(updates)
            last_frame = now
            camera.publish(
                item.image,
                Metrics(
                    camera_id=settings.CAMERA_ID,
                    status="live",
                    ts=ts,
                    fps=round(fps, 2),
                    inference_ms=item.inference_ms,
                    img_shape=item.shape,
                    counts=item.counts,
                    detections=item.detections,
                    occupancy=occupancy,
                ),
                events,
                now,
                layout,
            )


def run_process(camera: Camera, tracker: Tracker):
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    receiver, sender = ctx.Pipe(duplex=False)
    settings = camera.settings.model_copy(update={"API_PASSWORD": None})
    child = ctx.Process(
        target=capture_process,
        args=(settings, sender, stop),
        name=f"capture-{settings.CAMERA_ID}",
        daemon=True,
    )
    with receiver, sender:
        child.start()
        sender.close()
        try:
            monitor(camera, receiver, tracker)
        finally:
            stop.set()
            receiver.close()
            child.join(timeout=1.5)
            if child.is_alive():
                child.terminate()
                child.join(timeout=1)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def run_inference(camera: Camera):
    tracker = Tracker(camera.settings)
    next_maintenance = 0.0
    while not camera.stop.is_set():
        if camera.paused.is_set():
            # Keep retention and transient write retries active with no capture.
            if time.monotonic() >= next_maintenance:
                camera.history.record([], camera.zones.snapshot()[0])
                next_maintenance = time.monotonic() + 3
            camera.stop.wait(0.2)
            continue
        with camera.controls:
            if camera.paused.is_set():
                continue
            camera.restart.clear()
        try:
            run_process(camera, tracker)
            camera.unavailable("starting", tracker.expire(time.time()))
        except Exception as exc:
            log.error(
                "Camera %s worker failed (%s), retrying",
                camera.settings.CAMERA_ID,
                type(exc).__name__,
            )
            camera.unavailable("error", tracker.expire(time.time()))
            camera.stop.wait(3)
