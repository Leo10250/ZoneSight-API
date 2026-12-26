from contextlib import asynccontextmanager
import asyncio
import threading

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from api.routes import (
    analytics,
    cameras,
    events,
    health,
    video,
    ws,
    zones,
    recordings,
    session,
)
from core.access import Access, authorize
from core.config import Settings
from core.state import Camera
from worker.infer import run_inference


def create_app(settings: Settings | None = None, *, worker=run_inference) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = {item.CAMERA_ID: Camera(item) for item in settings.camera_settings()}
        app.state.cameras = registry
        app.state.camera = next(iter(registry.values()))
        app.state.access = Access(settings)
        threads = []
        try:
            for key, camera in registry.items():
                thread = threading.Thread(
                    target=worker, args=(camera,), name=f"camera-{key}", daemon=True
                )
                thread.start()
                threads.append(thread)
            yield
        finally:
            for camera in registry.values():
                camera.stop.set()
            await asyncio.gather(
                *(asyncio.to_thread(thread.join, timeout=5) for thread in threads)
            )
            await asyncio.gather(
                *(
                    asyncio.to_thread(camera.recorder.stop, wait=True)
                    for camera in registry.values()
                )
            )

    app = FastAPI(title="ZoneSight API", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/session"):
            return JSONResponse({"detail": "Invalid sign-in request"}, status_code=422)
        return await request_validation_exception_handler(request, exc)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "PUT", "POST", "DELETE"],
        allow_headers=["Content-Type", "If-Match"],
        expose_headers=["ETag"],
    )
    app.include_router(session.router)
    for module in (video, ws, zones, events, health, analytics, recordings, cameras):
        app.include_router(module.router, dependencies=[Depends(authorize)])
    return app


app = create_app()
