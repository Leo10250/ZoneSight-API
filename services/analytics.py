"""Minute-level aggregates. Positions are quantized, without images or tracking IDs."""

import sqlite3
from bisect import bisect_right
from collections import Counter
from datetime import date, datetime, timedelta, time, tzinfo

from pydantic import BaseModel

from models.metrics import Metrics
from models.zone import Zones
from services.tracker import center

WIDTH, HEIGHT = 32, 18

SCHEMA = """
    CREATE TABLE IF NOT EXISTS observations (
        camera TEXT NOT NULL, ts INTEGER NOT NULL, zone TEXT NOT NULL,
        samples INTEGER NOT NULL, total INTEGER NOT NULL, peak INTEGER,
        PRIMARY KEY(camera,zone,ts)
    ) WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS observation_age ON observations(camera,ts);
    CREATE TABLE IF NOT EXISTS positions (
        camera TEXT NOT NULL, ts INTEGER NOT NULL, zone TEXT NOT NULL,
        x INTEGER NOT NULL, y INTEGER NOT NULL, hits INTEGER NOT NULL,
        PRIMARY KEY(camera,ts,zone,x,y)
    ) WITHOUT ROWID;
"""


def sample(
    db: sqlite3.Connection,
    metrics: Metrics,
    classes: set[str],
    heatmap: bool,
    zones: Zones,
) -> None:
    ts = int(metrics.ts) // 60 * 60
    occupancy = metrics.occupancy or {}
    # The empty zone ID is reserved for the camera total.
    db.executemany(
        """
        INSERT INTO observations VALUES (?,?,?,1,?,?)
        ON CONFLICT DO UPDATE SET samples=samples+1, total=total+excluded.total,
                                  peak=MAX(peak,excluded.peak)
    """,
        (
            (metrics.camera_id, ts, k, v, v)
            for k, v in {"": sum(occupancy.values()), **occupancy}.items()
        ),
    )
    db.executemany(
        """
        INSERT INTO observations VALUES (?,?,?,1,0,NULL)
        ON CONFLICT DO UPDATE SET samples=samples+1
    """,
        ((metrics.camera_id, ts, z.id) for z in zones.root if z.kind == "line"),
    )
    if not heatmap:
        return
    h, w = metrics.img_shape
    cells = Counter()
    for d in metrics.detections:
        if d.cls not in classes or d.tracking_id is None or not w or not h:
            continue
        x, y = center(d.xyxy, (w, h))
        col = max(0, min(WIDTH - 1, int(x * WIDTH)))
        row = max(0, min(HEIGHT - 1, int(y * HEIGHT)))
        cells[d.zone or "", col, row] += 1
    db.executemany(
        """
        INSERT INTO positions VALUES (?,?,?,?,?,?)
        ON CONFLICT DO UPDATE SET hits=hits+excluded.hits
    """,
        ((metrics.camera_id, ts, z, x, y, n) for (z, x, y), n in cells.items()),
    )


class Bucket(BaseModel):
    ts: int
    samples: int = 0
    peak: int | None = None
    entries: int = 0
    exits: int = 0
    lost: int = 0
    alerts: int = 0
    cross_in: int = 0
    cross_out: int = 0
    dwell_s: float = 0
    completed: int = 0

    @property
    def mean_dwell(self) -> float | None:
        return round(self.dwell_s / self.completed, 2) if self.completed else None

    def public(self) -> dict:
        return {**self.model_dump(exclude={"dwell_s"}), "mean_dwell": self.mean_dwell}


def boundaries(last: date, days: int, tz: tzinfo) -> list[int]:
    """Use calendar days for daily reports, elapsed hours for 23/25-hour local days."""
    first = last - timedelta(days=days - 1)
    edges = [
        int(datetime.combine(first + timedelta(days=i), time.min, tz).timestamp())
        for i in range(days + 1)
    ]
    if days == 1:
        return [*range(edges[0], edges[1], 3600), edges[1]]
    return edges


def report(
    db: sqlite3.Connection,
    camera: str,
    edges: list[int],
    zone: str | None,
    cutoff: float,
) -> dict:
    buckets = [Bucket(ts=t) for t in edges[:-1]]
    totals = Bucket(ts=edges[0])

    def pair(ts: float):
        return (totals, buckets[bisect_right(edges, ts) - 1])

    window = (camera, max(edges[0], cutoff), edges[-1])
    rows = db.execute(
        """
        SELECT ts,samples,peak FROM observations
        WHERE camera=? AND ts>=? AND ts<? AND zone=?
    """,
        (*window, zone or ""),
    )
    for row in rows:
        for b in pair(row["ts"]):
            b.samples += row["samples"]
            if row["peak"] is not None:
                b.peak = max(b.peak or 0, row["peak"])

    # For transfers, credit the visit to the destination and dwell to the origin.
    rows = db.execute(
        """
        SELECT ts,type,zone,from_zone,dwell_s FROM events
        WHERE camera=? AND ts>=? AND ts<? AND (? IS NULL OR zone=? OR from_zone=?)
    """,
        (*window, zone, zone, zone),
    )
    for row in rows:
        kind = row["type"]
        for b in pair(row["ts"]):
            if zone is None or row["zone"] == zone:
                if kind in ("entry", "transfer"):
                    b.entries += 1
                elif kind == "lost":
                    b.lost += 1
                elif kind == "capacity":
                    b.alerts += 1
                elif kind == "cross_in":
                    b.cross_in += 1
                elif kind == "cross_out":
                    b.cross_out += 1
            if kind in ("exit", "transfer") and (
                zone is None or (row["from_zone"] or row["zone"]) == zone
            ):
                b.exits += 1
                if row["dwell_s"] is not None:
                    b.completed += 1
                    b.dwell_s += row["dwell_s"]

    cells = db.execute(
        """
        SELECT x,y,SUM(hits) FROM positions
        WHERE camera=? AND ts>=? AND ts<? AND (? IS NULL OR zone=?) GROUP BY x,y
    """,
        (*window, zone, zone),
    )
    return {
        "series": [b.public() for b in buckets],
        "total": totals.public(),
        "end": edges[-1],
        "heatmap": {
            "width": WIDTH,
            "height": HEIGHT,
            "cells": [list(r) for r in cells],
        },
    }
