import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.websocket("/ws")
async def ws_metrics(ws: WebSocket):
    key = ws.query_params.get("camera", ws.app.state.camera.settings.CAMERA_ID)
    cam = ws.app.state.cameras.get(key)
    if cam is None:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while not cam.stop.is_set():
            if not ws.app.state.access.active(ws):
                await ws.close(code=1008)
                return
            await ws.send_text(cam.snapshot().model_dump_json(by_alias=True))
            await asyncio.sleep(0.2)
    except (WebSocketDisconnect, OSError):
        return
