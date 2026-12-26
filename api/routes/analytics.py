from datetime import date
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Query

from core.state import Camera, camera
from services.analytics import boundaries, report

router = APIRouter(tags=["analytics"])


@router.get("/analytics")
def get_analytics(
    day: date,
    days: int = 1,
    tz: str = Query("UTC", max_length=100),
    zone: str | None = Query(None, max_length=100),
    cam: Camera = Depends(camera),
):
    if days not in (1, 7, 30) or not 1970 <= day.year <= 9998:
        raise HTTPException(422, "Select a date from 1970 and a 1, 7 or 30 day window")
    try:
        edges = boundaries(day, days, ZoneInfo(tz))
    except (ZoneInfoNotFoundError, ValueError):
        raise HTTPException(422, "Unknown time zone")
    history = cam.history
    with history.connect() as db:
        db.execute("BEGIN")
        return report(db, history.camera, edges, zone, time.time() - history.retention)
