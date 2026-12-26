from dataclasses import dataclass, field


@dataclass
class TrackState:
    id: int
    last_seen: float
    position: tuple[float, float]
    sides: dict[str, tuple[float, float]] = field(default_factory=dict)
    zone: str | None = None
    entered_at: float | None = None

    def dwell(self, now: float) -> float:
        if self.entered_at is None:
            return 0
        return round(max(0, now - self.entered_at), 2)
