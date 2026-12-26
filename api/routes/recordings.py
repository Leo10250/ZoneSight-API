from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Path, Response
from fastapi.responses import FileResponse

from core.state import Camera, camera
from services.recordings import Clip, RecordingError

router = APIRouter(prefix="/recordings", tags=["recordings"])
ClipID = Annotated[str, Path(pattern="^[a-f0-9]{32}$")]


@router.get("")
def recordings(cam: Camera = Depends(camera)) -> list[Clip]:
    return cam.recorder.clips()


@router.post("/start", status_code=202)
def start(cam: Camera = Depends(camera)):
    with cam.controls:
        _, image = cam.frame()
        if image is None:
            raise HTTPException(409, "A live camera is required")
        try:
            cam.recorder.start(image)
        except RecordingError as exc:
            raise HTTPException(409, str(exc))
        except OSError:
            raise HTTPException(503, "Cannot access recording storage")
        return {"started": cam.recorder.status()[0]}


@router.post("/stop")
def stop(cam: Camera = Depends(camera)):
    cam.recorder.stop(wait=True)
    started, error = cam.recorder.status()
    if error:
        raise HTTPException(503, error)
    return {"started": started}


@router.get("/{key}")
def playback(key: ClipID, download: bool = False, cam: Camera = Depends(camera)):
    path = cam.recorder.path(key)
    if not path.is_file():
        raise HTTPException(404, "Recording not found")
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Cache-Control": "private, no-store"},
        filename=f"zonesight-{key}.mp4" if download else None,
    )


@router.delete("/{key}", status_code=204)
def delete(key: ClipID, cam: Camera = Depends(camera)):
    path = cam.recorder.path(key)
    try:
        path.unlink()
        path.with_suffix(".json").unlink(missing_ok=True)
    except FileNotFoundError:
        raise HTTPException(404, "Recording not found")
    except OSError:
        raise HTTPException(409, "Recording is in use. Stop playback and retry.")
    return Response(status_code=204)
