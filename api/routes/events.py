from fastapi import APIRouter, Depends, Query, HTTPException

from core.state import Camera, camera
from models.metrics import Event, EventType

router = APIRouter(tags=["events"])


@router.get("/events")
def get_events(
    limit: int = Query(50, ge=1, le=1000),
    before_id: int | None = Query(None, gt=0, le=2**63 - 1),
    start: float | None = Query(None, ge=0, allow_inf_nan=False),
    end: float | None = Query(None, ge=0, allow_inf_nan=False),
    zone: str | None = Query(None, max_length=100),
    kind: EventType | None = None,
    cam: Camera = Depends(camera),
) -> list[Event]:
    if start is not None and end is not None and end <= start:
        raise HTTPException(422, "End must be after start")
    return cam.history.events(
        limit, before_id=before_id, start=start, end=end, zone=zone, kind=kind
    )


@router.get("/events/zones")
def historic_zones(cam: Camera = Depends(camera)) -> dict[str, str]:
    return cam.history.zone_options()
