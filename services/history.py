"""SQLite event journal. A single camera worker writes, API handlers read separately."""

import logging
import sqlite3
import time
from collections import deque
from contextlib import contextmanager, closing

from core.config import Settings
from models.metrics import Event, EventType, Metrics
from services.analytics import SCHEMA, sample
from models.zone import Zones

log = logging.getLogger(__name__)


class History:
    def __init__(self, settings: Settings):
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.path = settings.DATA_DIR / "zonesight.sqlite3"
        self.camera = settings.CAMERA_ID
        self.retention = settings.RETENTION_DAYS * 86400
        self.settings = settings
        self.next_sample = 0.0
        self.pending: deque[Event] = deque(maxlen=max(1000, settings.EVENTS_MAX))
        self.ok = True
        self.retry_at = 0.0
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, camera TEXT NOT NULL,
                    ts REAL NOT NULL, type TEXT NOT NULL, track_id INTEGER,
                    zone TEXT NOT NULL, from_zone TEXT, dwell_s REAL,
                    zone_name TEXT, from_name TEXT, value INTEGER, capacity INTEGER
                );
                CREATE INDEX IF NOT EXISTS camera_events ON events(camera,id);
                CREATE INDEX IF NOT EXISTS events_time ON events(camera,ts);
            """)
            db.executescript(SCHEMA)
            db.executescript("""
                CREATE INDEX IF NOT EXISTS event_retention ON events(ts);
                CREATE INDEX IF NOT EXISTS observation_retention ON observations(ts);
                CREATE INDEX IF NOT EXISTS position_retention ON positions(ts);
            """)
            self.cleanup(db)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=1.0)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def cleanup(self, db: sqlite3.Connection):
        cutoff = time.time() - self.retention
        # The global window also applies to feeds removed from CAMERAS.
        db.execute("DELETE FROM events WHERE ts<?", (cutoff,))
        db.execute("DELETE FROM observations WHERE ts<?", (cutoff,))
        db.execute("DELETE FROM positions WHERE ts<?", (cutoff,))
        self.next_cleanup = time.monotonic() + 3600

    def record(
        self, events: list[Event], zones: Zones, metrics: Metrics | None = None
    ) -> list[Event]:
        """Keep the live feed running during a transient storage failure."""
        if events:
            names = {z.id: z.name for z in zones.root}
            events = [
                e.model_copy(
                    update={
                        "zone_name": e.zone_name or names.get(e.zone),
                        "from_name": names.get(e.from_zone),
                    }
                )
                for e in events
            ]
            if len(self.pending) + len(events) > self.pending.maxlen:
                log.error(
                    "History buffer full for %s, dropping oldest events", self.camera
                )
            self.pending.extend(events)
        now = time.monotonic()
        due = metrics is not None and now >= self.next_sample
        if now < self.retry_at or (
            not self.pending and now < self.next_cleanup and not due
        ):
            return events
        try:
            ids = []
            with self.connect() as db:
                for e in self.pending:
                    ids.append(
                        db.execute(
                            """
                        INSERT INTO events (camera,ts,type,track_id,zone,from_zone,dwell_s,zone_name,from_name,value,capacity)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                self.camera,
                                e.ts,
                                e.type,
                                e.track_id,
                                e.zone,
                                e.from_zone,
                                e.dwell_s,
                                e.zone_name,
                                e.from_name,
                                e.value,
                                e.capacity,
                            ),
                        ).lastrowid
                    )
                if metrics is not None and due:
                    sample(
                        db,
                        metrics,
                        self.settings.occupancy_classes_set,
                        self.settings.STORE_HEATMAP,
                        zones,
                    )
                if now >= self.next_cleanup:
                    self.cleanup(db)
            if due:
                self.next_sample = now + self.settings.SAMPLE_SECONDS
            self.pending.clear()
            self.ok = True
            return [
                e.model_copy(update={"id": key})
                for e, key in zip(events, ids[-len(events) :])
            ]
        except sqlite3.Error:
            if self.ok:
                log.exception("Cannot persist events for %s", self.camera)
            self.ok = False
            self.retry_at = now + 2
            return events

    def zone_options(self) -> dict[str, str]:
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT zone,zone_name,MAX(id) FROM events
                WHERE camera=? AND ts>=? AND zone_name IS NOT NULL GROUP BY zone
            """,
                (self.camera, time.time() - self.retention),
            )
            return {row["zone"]: row["zone_name"] for row in rows}

    def events(
        self,
        limit: int,
        *,
        before_id: int | None = None,
        start: float | None = None,
        end: float | None = None,
        zone: str | None = None,
        kind: EventType | None = None,
    ) -> list[Event]:
        # Keep the sort and cursor aligned, even when events share timestamps.
        clauses = ["camera=?", "ts>=?"]
        params = [self.camera, time.time() - self.retention]
        for sql, value in (
            ("id<?", before_id),
            ("ts>=?", start),
            ("ts<?", end),
            ("type=?", kind),
        ):
            if value is not None:
                clauses.append(sql)
                params.append(value)
        if zone is not None:
            clauses.append("(zone=? OR from_zone=?)")
            params.extend([zone, zone])
        sql = (
            "SELECT * FROM events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY id DESC LIMIT ?"
        )
        with self.connect() as db:
            return [
                Event.model_validate(dict(row))
                for row in db.execute(sql, (*params, limit))
            ]
