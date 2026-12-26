from collections import Counter
from math import dist

from core.config import Settings
from models.metrics import Detection, Event
from models.track_state import TrackState
from models.zone import Zone
from services.geometry import Point, point_inside_polygon, side, intersects


def center(box: tuple[float, float, float, float], size: tuple[int, int]) -> Point:
    x1, y1, x2, y2 = box
    return (x1 + x2) / (2 * size[0]), (y1 + y2) / (2 * size[1])


def zone_at(point: Point, zones: tuple[Zone, ...]) -> str | None:
    return next(
        (
            z.id
            for z in zones
            if z.kind == "area" and point_inside_polygon(*point, z.points)
        ),
        None,
    )


class Tracker:
    """One worker owns each tracker. All durations use a monotonic clock."""

    def __init__(self, settings: Settings):
        self.classes = settings.occupancy_classes_set
        self.ttl = settings.TRACK_EXPIRATION_TIME
        self.tracks: dict[int, TrackState] = {}
        self.layout: tuple[Zone, ...] = ()
        self.over_capacity: set[str] = set()

    def expire(
        self,
        ts: float,
        now: float | None = None,
        layout: tuple[Zone, ...] | None = None,
    ) -> list[Event]:
        """An interrupted observation ends at the last sighting, with unknown exit."""
        events = []
        if now is None:
            self.over_capacity.clear()
        for key, track in list(self.tracks.items()):
            moved_boundary = (
                layout is not None and zone_at(track.position, layout) != track.zone
            )
            if (
                not moved_boundary
                and now is not None
                and now - track.last_seen <= self.ttl
            ):
                continue
            if track.zone is not None:
                events.append(
                    Event(
                        ts=ts,
                        type="lost",
                        zone_name=next(
                            (z.name for z in self.layout if z.id == track.zone), None
                        ),
                        track_id=key,
                        zone=track.zone,
                        from_zone=track.zone,
                        dwell_s=track.dwell(track.last_seen),
                    )
                )
            del self.tracks[key]
        return events

    @staticmethod
    def crossing(
        line: Zone, track: TrackState, point: Point, ts: float
    ) -> Event | None:
        """Screen Y grows down, so the right side of A → B is 'in'."""
        a, b = line.points
        distance = side(a, b, point) / dist(a, b)
        # Keep the last stable side while a detection jitters on the line.
        if abs(distance) < 0.005:
            # A track going around an endpoint never crossed the finite segment.
            along = sum((p - x) * (y - x) for x, y, p in zip(a, b, point))
            if not 0 <= along <= dist(a, b) ** 2:
                track.sides.pop(line.id, None)
            return None
        prev = track.sides.get(line.id)
        track.sides[line.id] = point
        if (
            prev is not None
            and distance * side(a, b, prev) < 0
            and intersects(a, b, prev, point)
        ):
            return Event(
                ts=ts,
                type="cross_in" if distance > 0 else "cross_out",
                track_id=track.id,
                zone=line.id,
            )
        return None

    def process_detections(
        self,
        detections: list[Detection],
        zones: tuple[Zone, ...],
        frame_dimensions: tuple[int, int],
        *,
        now: float,
        ts: float,
    ) -> tuple[dict[str, int], list[Event]]:
        # Expire before updating last_seen, even if an ID was reused after an outage.
        events = self.expire(ts, now, zones if self.layout != zones else None)
        lines = [z for z in zones if z.kind == "line"]
        if self.layout != zones:
            unchanged = {
                z.id
                for z in lines
                for old in self.layout
                if z.id == old.id and z.points == old.points
            }
            for track in self.tracks.values():
                track.sides = {k: v for k, v in track.sides.items() if k in unchanged}
        self.layout = zones
        for detection in detections:
            point = center(detection.xyxy, frame_dimensions)
            zone = zone_at(point, zones)
            detection.zone = zone
            key = detection.tracking_id
            if key is None or detection.cls not in self.classes:
                continue

            track = self.tracks.setdefault(key, TrackState(key, now, point))
            track.position = point
            for line in lines:
                if event := self.crossing(line, track, point, ts):
                    events.append(event)
            track.last_seen = now
            prev = track.zone
            if prev != zone:
                if prev is None:
                    assert zone is not None
                    events.append(Event(ts=ts, type="entry", track_id=key, zone=zone))
                else:
                    events.append(
                        Event(
                            ts=ts,
                            type="exit" if zone is None else "transfer",
                            track_id=key,
                            zone=zone or prev,
                            from_zone=prev,
                            dwell_s=track.dwell(now),
                        )
                    )
                track.zone = zone
                track.entered_at = now if zone is not None else None
            detection.dwell_s = track.dwell(now) if zone is not None else None

        counts = Counter(t.zone for t in self.tracks.values() if t.zone is not None)
        areas = [z for z in zones if z.kind == "area"]
        exceeded = set()
        for area in areas:
            if area.capacity is None:
                continue
            over = counts[area.id] > area.capacity
            if over:
                exceeded.add(area.id)
            if over != (area.id in self.over_capacity):
                events.append(
                    Event(
                        ts=ts,
                        type="capacity" if over else "cleared",
                        zone=area.id,
                        value=counts[area.id],
                        capacity=area.capacity,
                    )
                )
        self.over_capacity = exceeded
        return {z.id: counts[z.id] for z in areas}, events
