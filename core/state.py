import threading
import time
from collections import deque

from fastapi import Request, HTTPException

from core.config import Settings
from models.metrics import Event, Metrics, Status
from services.history import History
from services.recordings import Recorder
from services.zones_store import ZoneStore
from models.zone import Zones


class Camera:
    """One writer publishes complete snapshots. Readers never hold the lock for I/O."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.zones = ZoneStore(settings.ZONES_PATH)
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.controls = threading.Lock()
        self.restart = threading.Event()
        self.lock = threading.Lock()
        self.history = History(settings)
        self.recorder = Recorder(settings)
        self.events: deque[Event] = deque(
            self.history.events(settings.EVENTS_MAX), maxlen=settings.EVENTS_MAX
        )
        self.device: str | None = None
        self.half = False
        self._frame: bytes | None = None
        self._seq = 0
        self._last_seen: float | None = None
        self._metrics = Metrics(camera_id=settings.CAMERA_ID, status="starting")

    def publish(
        self,
        frame: bytes,
        metrics: Metrics,
        events: list[Event],
        captured_at: float,
        layout: tuple[Zones, str] | None = None,
    ):
        self.recorder.offer(frame, captured_at)
        zones, version = layout or self.zones.snapshot()
        metrics.layout_version = version
        events = self.history.record(events, zones, metrics)
        with self.lock:
            self._seq += 1
            self._last_seen = captured_at
            self._frame = frame
            self.events.extendleft(events)
            self._metrics = metrics

    def unavailable(self, status: Status, events: list[Event]):
        self.recorder.stop()
        events = self.history.record(events, self.zones.snapshot()[0])
        with self.lock:
            self.events.extendleft(events)
            self._frame = None
            self._metrics = Metrics(
                camera_id=self.settings.CAMERA_ID,
                status=status,
                ts=self._metrics.ts,
                img_shape=self._metrics.img_shape,
            )

    def _stale(self) -> bool:
        return (
            self._last_seen is not None
            and time.monotonic() - self._last_seen > self.settings.FRAME_TIMEOUT
        )

    def frame(self) -> tuple[int, bytes | None]:
        with self.lock:
            return (
                self._seq,
                None
                if self.paused.is_set() or self.restart.is_set() or self._stale()
                else self._frame,
            )

    def snapshot(self) -> Metrics:
        started, problem = self.recorder.status()
        version = self.zones.etag
        cutoff = time.time() - self.history.retention
        with self.lock:
            while self.events and self.events[-1].ts < cutoff:
                self.events.pop()
            m = self._metrics
            if self.paused.is_set():
                m = Metrics(
                    camera_id=m.camera_id,
                    status="paused",
                    ts=m.ts,
                    img_shape=m.img_shape,
                )
            elif self.restart.is_set():
                m = Metrics(
                    camera_id=m.camera_id,
                    status="starting",
                    ts=m.ts,
                    img_shape=m.img_shape,
                )
            if m.status == "live" and self._stale():
                m = Metrics(
                    camera_id=m.camera_id,
                    status="stale",
                    ts=m.ts,
                    img_shape=m.img_shape,
                )
            return m.model_copy(
                update={
                    "recent_events": list(self.events)[:10],
                    "storage_ok": self.history.ok,
                    "recording_since": started,
                    "recording_error": problem,
                    "layout_version": m.layout_version or version,
                }
            )


def camera(request: Request) -> Camera:
    key = request.query_params.get(
        "camera", request.app.state.camera.settings.CAMERA_ID
    )
    if key not in request.app.state.cameras:
        raise HTTPException(404, "Unknown camera")
    return request.app.state.cameras[key]
