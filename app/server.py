"""Run the camera service with a bounded shutdown for long-lived HTTP streams."""

import argparse

from fastapi import FastAPI
import uvicorn

from app.factory import create_app


class ZoneSightServer(uvicorn.Server):
    async def shutdown(self, sockets=None):
        # Uvicorn drains HTTP requests before running FastAPI lifespan cleanup.
        # End MJPEG responses first so a connected viewer cannot block shutdown.
        for camera in self.config.app.state.cameras.values():
            camera.stop.set()
        await super().shutdown(sockets=sockets)


def serve(
    app: FastAPI,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    proxy_headers: bool = True,
) -> None:
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        proxy_headers=proxy_headers,
        timeout_graceful_shutdown=3,
    )
    server = ZoneSightServer(config)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-proxy-headers", action="store_true")
    args = parser.parse_args()
    serve(
        create_app(),
        host=args.host,
        port=args.port,
        proxy_headers=not args.no_proxy_headers,
    )
