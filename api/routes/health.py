from fastapi import APIRouter, Depends

from core.state import Camera, camera

router = APIRouter(tags=["health"])


@router.get("/health")
def health(cam: Camera = Depends(camera)):
    m = cam.snapshot()
    return {
        "ok": m.status == "live",
        "storage_ok": m.storage_ok,
        "inference_ms": m.inference_ms,
        "fps": m.fps,
        "status": m.status,
        "camera_id": m.camera_id,
        "last_frame_ts": m.ts or None,
        "device": cam.device,
        "half": cam.half,
        "img_size": cam.settings.IMG_SIZE,
        "conf": cam.settings.CONF,
        "streaming_fps": cam.settings.STREAM_FPS,
        "jpeg_quality": cam.settings.JPEG_QUALITY,
    }
