from fastapi import APIRouter, Depends, Header, HTTPException, Response

from core.state import Camera, camera
from models.zone import Zones
from services.zones_store import ConflictError

router = APIRouter(prefix="/zones", tags=["zones"])


@router.get("")
def get_zones(response: Response, cam: Camera = Depends(camera)) -> Zones:
    zones, tag = cam.zones.snapshot()
    response.headers.update({"ETag": tag, "Cache-Control": "no-store"})
    return zones


@router.put("")
def put_zones(
    new_zones: Zones,
    response: Response,
    if_match: str | None = Header(None),
    cam: Camera = Depends(camera),
) -> Zones:
    try:
        response.headers["ETag"] = cam.zones.replace(new_zones, if_match)
    except ConflictError:
        raise HTTPException(
            412, "Zones changed in another session. Reload before editing again."
        )
    except OSError:
        raise HTTPException(503, "Cannot save zones to disk. Check storage and retry.")
    return new_zones
