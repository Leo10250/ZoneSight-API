from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["starting", "live", "stale", "offline", "error", "paused"]
EventType = Literal[
    "entry", "exit", "transfer", "lost", "cross_in", "cross_out", "capacity", "cleared"
]


class Event(BaseModel):
    ts: float
    type: EventType
    id: int | None = None
    zone_name: str | None = None
    from_name: str | None = None
    track_id: int | None = None
    value: int | None = None
    capacity: int | None = None
    zone: str
    from_zone: str | None = Field(default=None, serialization_alias="from")
    dwell_s: float | None = None


class Detection(BaseModel):
    tracking_id: int | None
    cls: str
    conf: float
    xyxy: tuple[float, float, float, float]
    zone: str | None = None
    dwell_s: float | None = None


class Metrics(BaseModel):
    camera_id: str
    storage_ok: bool = True
    layout_version: str = ""
    recording_since: float | None = None
    recording_error: str | None = None
    inference_ms: float = 0
    status: Status
    ts: float = 0
    fps: float = 0
    img_shape: tuple[int, int] = (0, 0)
    counts: dict[str, int] = Field(default_factory=dict)
    detections: list[Detection] = Field(default_factory=list)
    occupancy: dict[str, int] | None = None
    recent_events: list[Event] = Field(default_factory=list)
