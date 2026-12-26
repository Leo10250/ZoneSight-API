"""Run the real ZoneSight API on a local video with a disposable layout and history."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import uvicorn

from app.factory import create_app
from core.config import ExplicitSettings

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "concourse"


class DemoServer(uvicorn.Server):
    async def shutdown(self, sockets=None):
        # End open MJPEG responses before Uvicorn waits for requests to drain.
        self.config.app.state.camera.stop.set()
        await super().shutdown(sockets=sockets)


def demo_settings(work: Path, video: Path, weights: Path) -> ExplicitSettings:
    for source in (video, weights):
        if not source.is_file():
            raise ValueError(f"Missing local file: {source}")
    layout = work / "zones.json"
    copyfile(EXAMPLE / "zones.json", layout)
    return ExplicitSettings(
        SOURCE=str(video.resolve()),
        YOLO_WEIGHTS=str(weights.resolve()),
        CAMERA_ID="concourse",
        CAMERA_NAME="Concourse",
        CONF=0.65,
        DATA_DIR=work,
        ZONES_PATH=layout,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", default=EXAMPLE / "input.mp4")
    parser.add_argument("--weights", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535")
    with TemporaryDirectory(prefix="zonesight-demo-") as folder:
        try:
            settings = demo_settings(Path(folder), args.video, args.weights)
        except ValueError as error:
            parser.error(str(error))
        print(f"Open http://127.0.0.1:{args.port}/video when the model is ready.")
        config = uvicorn.Config(
            create_app(settings),
            host="127.0.0.1",
            port=args.port,
            timeout_graceful_shutdown=3,
        )
        server = DemoServer(config)
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        if not server.started:
            parser.exit(1)


if __name__ == "__main__":
    main()
