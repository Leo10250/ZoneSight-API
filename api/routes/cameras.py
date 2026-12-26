from fastapi import APIRouter, Request, HTTPException
from core.state import Camera

router = APIRouter(prefix="/cameras", tags=["cameras"])


def describe(cam: Camera):
    m = cam.snapshot()
    return {
        "id": m.camera_id,
        "name": cam.settings.CAMERA_NAME,
        "status": m.status,
        "ts": m.ts,
        "fps": m.fps,
        "inference_ms": m.inference_ms,
        "device": cam.device,
        "storage_ok": m.storage_ok,
        "recording": m.recording_since is not None,
        "occupancy": sum(m.occupancy.values()) if m.occupancy is not None else None,
        "alerts": [
            z.name
            for z in cam.zones.snapshot()[0].root
            if z.capacity and (m.occupancy or {}).get(z.id, 0) > z.capacity
        ],
    }


@router.get("")
def list_cameras(request: Request):
    return [describe(c) for c in request.app.state.cameras.values()]


@router.post("/{key}/pause")
def pause(key: str, request: Request):
    cam = request.app.state.cameras.get(key)
    if cam is None:
        raise HTTPException(404, "Unknown camera")
    with cam.controls:
        if cam.recorder.status()[0] is not None:
            raise HTTPException(409, "Stop recording before pausing this camera.")
        cam.paused.set()
        cam.restart.set()
    return describe(cam)


@router.post("/{key}/resume")
def resume(key: str, request: Request):
    cam = request.app.state.cameras.get(key)
    if cam is None:
        raise HTTPException(404, "Unknown camera")
    with cam.controls:
        cam.paused.clear()
    return describe(cam)
