import asyncio

from fastapi import APIRouter, Depends, Response, HTTPException, Request
from fastapi.responses import StreamingResponse

from core.state import Camera, camera

router = APIRouter()


@router.get("/frame")
async def snapshot(cam: Camera = Depends(camera)):
    _, jpg = cam.frame()
    if jpg is None:
        raise HTTPException(503, "No fresh frame available")
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/video")
async def video(request: Request, cam: Camera = Depends(camera)):
    async def frames():
        previous = 0
        while not cam.stop.is_set() and request.app.state.access.active(request):
            seq, jpg = cam.frame()
            if cam.paused.is_set():
                break
            if jpg is not None and seq != previous:
                previous = seq
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            await asyncio.sleep(1.0 / cam.settings.STREAM_FPS)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Accel-Buffering": "no",
        },
    )
