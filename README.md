# ZoneSight API

ZoneSight runs YOLO and ByteTrack on your hardware. FastAPI streams annotated video, reports how long people spend in each zone and counts crossings in both directions. Use it directly or with the [ZoneSight dashboard](https://github.com/Leo10250/ZoneSight-UI).

[![YOLOv8n and ByteTrack following pedestrians through the concourse as occupancy rises above four and falls again](examples/concourse/preview.webp)](examples/concourse/tracked.mp4?raw=1)

[Download the 14-second video](examples/concourse/tracked.mp4?raw=1) · [Inspect the API responses](examples/concourse/README.md) · [See CPU and GPU benchmarks](#tracking-benchmarks)

At 6.8 seconds, YOLO detects eight people. Three are inside the blue zone. Follow track **#9** in the [original API frame](examples/concourse/frame.jpg) and the [WebSocket message](examples/concourse/metrics.json). It crosses the dashed line and leaves after four seconds inside. The video adds a timeline and counters from the API's recorded data.

## Run locally

Use Python 3.11 in a virtual environment. For CUDA, install the [appropriate PyTorch build](https://pytorch.org/get-started/locally/) before installing the requirements.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Try the included video

Save the official [YOLOv8n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) as `yolov8n.pt` in the repository root. From that directory, run the API on the [unannotated clip](examples/concourse/input.mp4?raw=1).

```sh
python -m tools.demo
```

Allow a few seconds for the model to start. Paste `http://127.0.0.1:8000/video` into your address bar to see the detector's boxes and IDs. Try `http://127.0.0.1:8000/health` for status or `http://127.0.0.1:8000/events` for history. The API blocks direct requests from other sites, including links followed from GitHub.

To view and edit zones, start the [companion dashboard](https://github.com/Leo10250/ZoneSight-UI/tree/e7b1d1a0d669a0e2c5fb37f4be33bf37bf5b4904#run-the-dashboard) locally.

The demo uses a temporary copy of the [layout](examples/concourse/zones.json), a confidence threshold of 0.65 and a loopback-only server. It ignores your camera configuration. The clip repeats with a short offline interval between passes. Press **Ctrl+C** to stop and discard the session's changes, history and recordings.

To try your own local video, run `python -m tools.demo "path/to/video.mp4"`. Use `--weights path/to/model.pt` for other trusted weights or `--port 8001` if the default port is busy.

### Configure a persistent camera

Copy [.env.example](.env.example) to `.env` if you do not already have one. Set `SOURCE` to a local camera number, an RTSP or HTTP stream URL, or a local video path. Place trusted weights at `YOLO_WEIGHTS` for offline use. Ultralytics may download missing standard weights on first use.

```sh
python -m app.server
```

The server binds to `127.0.0.1:8000` by default. Use `--host` and `--port` to change it. The UI defaults to [localhost on port 5173](http://localhost:5173). Paste `http://localhost:8000/docs` into the address bar for the API reference. Press **Ctrl+C** to close open streams and finish active recordings.

For a custom Uvicorn launch, use `app.main:app` with one worker and `--timeout-graceful-shutdown 3` to bound the wait for open video connections. Extra workers would duplicate camera capture and split login sessions.

### Camera management

Set `CAMERAS` in `.env` to replace single-source capture. Give each feed a stable, unique ID. The first is the default for clients that omit `?camera=`.

```dotenv
CAMERAS=[{"id":"cam-1","name":"Entrance","source":"0"},{"id":"west","name":"West door","source":"rtsp://camera.local/live"}]
```

Restart after editing the list. The dashboard can pause or resume individual cameras. Pausing releases the capture device and stops inference. Stop an active recording first. Camera configuration is private to the server and can contain credentials. Keep `.env` out of source control.

Up to 16 feeds are accepted. Each loads its own weights, so start with one and check CPU, GPU memory, frame rate and latency before adding more. The camera matching `CAMERA_ID` uses `ZONES_PATH`. Other cameras use `DATA_DIR/zones/<id>.json`. Reusing an ID also reuses its history.

### Access and HTTPS

With no password, the API requires a loopback client and a loopback host. Keep the default bind address for local work. Set a long, unique `API_PASSWORD` and explicit `ALLOW_ORIGINS` before exposing the API to other devices. Use a trusted HTTPS reverse proxy, forward the original Host and WebSocket upgrade, and disable proxy buffering on the video route. Set `SECURE_COOKIES=true` when HTTPS terminates at a proxy. Keep the backend private behind it.

All signed-in operators can view and manage all configured cameras, including deleting recordings. Sessions use expiring HttpOnly cookies, are held in memory and end on restart. Sign out on shared devices. The UI verifies the session before it opens feeds.

**Optional connection from the hosted UI**

1. Use an HTTPS API address that the browser can reach. Set `API_PASSWORD`, `SECURE_COOKIES=true` and `PAIRING_ORIGIN=https://leo10250.github.io`. Restart the API. This opts in to trusting the entire origin, including other projects under that host.
2. In the [dashboard](https://github.com/Leo10250/ZoneSight-UI), choose **Connect server**, enter the HTTPS API address including any path prefix, then choose **Get pairing code**.
3. Choose **Open server**, verify your own server address and enter the displayed code and your server password there. Only approve requests you started. Return to the dashboard after approval.

Pairing is disabled by default. The pairing code expires after two minutes and can authorize one session. Some browsers block cross-site cookies or private-network requests. In that case, use the dashboard served from the same origin as your API. Keep RTSP ports private and camera credentials on the server.

## Run both services with Docker

Clone both repositories as siblings named `ZoneSight-API` and `ZoneSight-UI`. Use Docker Compose 2.24 or newer. From this repository, put `yolov8n.pt` or another trusted local weights file at `YOLO_WEIGHTS`. Configure the camera and password in `.env`. The CPU image mounts the weights read-only and keeps layouts, SQLite history and recordings in a named volume.

```sh
docker compose up --build -d
docker compose logs -f api
```

Open [localhost on port 8080](http://localhost:8080). The UI proxies `/api` internally. Only port 8080 on the loopback interface is published. Set `DASHBOARD_ORIGINS` if you add an HTTPS proxy with a different dashboard origin. Clients behind the bundled proxy share login and pairing rate limits because the API sees the proxy address. Run `docker compose down` to stop while preserving data.

Use a network stream reachable from the container. For a Linux webcam, map the actual device into the API service with `devices` and grant its video group through `group_add`. For a local clip, bind-mount it read-only and set `SOURCE` to its container path. Native Python is the simpler option for a Windows USB camera or CUDA.

## Data and measurements

- A tracked box counts in the first area containing its center. At the boundary it is still inside. Occupancy includes only `OCCUPANCY_CLASSES`. Detection counts include all classes.
- A transfer ends a visit and starts another. Mean dwell uses confirmed exits and transfers. A track that disappears or is interrupted is reported as **lost**. A stale feed shows unknown occupancy.
- A line counts a crossing only on its finite segment. The arrow marks **in**. A capacity alert fires when the count exceeds the configured limit and clears when it drops back to the limit or below.
- SQLite stores camera-specific events, minute aggregates and optional 32 × 18 position counts. Peaks are sampled. Reports use local calendar windows and UTC timestamps. Heatmaps do not store images.
- Video is recorded only on request. MP4 files contain annotated video without audio. They are separate from history retention. Delete old clips from Recordings to reclaim space. Use only sources you are authorized to monitor.

| Setting | Default | Purpose |
| --- | --- | --- |
| `SOURCE`, `CAMERA_ID`, `CAMERA_NAME` | `0`, `cam-1`, `Camera 1` | Single feed |
| `IMG_SIZE`, `CONF` | 640, 0.25 | Inference size and confidence threshold (greater than 0, up to 1) |
| `STREAM_FPS`, `JPEG_QUALITY` | 20, 80 | MJPEG delivery cap and image quality |
| `USE_HALF_PRECISION` | true | FP16 on CUDA. Also accepts `HALF` |
| `FRAME_TIMEOUT` | 5 seconds | Freshness cutoff |
| `TRACK_EXPIRATION_TIME` | 1.5 seconds | Missing track tolerance. Also accepts `TRACK_MISS_TTL` |
| `OCCUPANCY_CLASSES` | `person` | Comma-separated class names |
| `ZONES_PATH`, `DATA_DIR` | `zones.json`, `data` | Layout and storage paths |
| `EVENTS_MAX`, `RETENTION_DAYS` | 200, 30 | In-memory event limit and history window |
| `SAMPLE_SECONDS`, `STORE_HEATMAP` | 5, true | Sampling interval and position storage |
| `RECORD_LIMIT_SECONDS`, `RECORD_LIMIT_MB` | 300, 2048 | Maximum length per clip and total MiB per camera |
| `SESSION_HOURS` | 12 | Lifetime of an operator session |

## API overview

| Route | Purpose |
| --- | --- |
| `GET /session`, `POST /session`, `DELETE /session` | Check session, sign in locally, sign out |
| `GET /cameras`, `POST /cameras/{id}/pause`, `POST /cameras/{id}/resume` | Camera overview and controls |
| `GET /health`, `GET /frame`, `GET /video` | Status and performance, fresh JPEG, MJPEG |
| `WS /ws` | Validated [metrics](tests/fixtures/metrics.json) and status updates. Requires an allowed Origin |
| `GET /zones`, `PUT /zones` | Normalized area and line layouts. Pass the ETag as `If-Match` to prevent lost updates |
| `GET /events`, `GET /events/zones` | Newest first with `before_id`, `limit`, `zone`, `kind`, `start`, `end` and retained zone names |
| `GET /analytics` | Pass `day=YYYY-MM-DD`, `days=1`, `7` or `30`, `tz` and optional `zone` |
| `GET /recordings`, `POST /recordings/start`, `POST /recordings/stop` | Saved clips and recording controls |
| `GET /recordings/{id}`, `DELETE /recordings/{id}` | Range playback, download with `download=true`, permanent removal |

Append `?camera=west` to a camera-specific HTTP or WebSocket route to select the corresponding feed. If the camera ID is unknown, the request fails.

## Dashboard compatibility

`GET /session` advertises `api_version: 1` before sign-in. Keep changes within a version backward compatible. Coordinate breaking changes with the dashboard and increment the version. Deploy compatible API additions before a UI that depends on them.

Both repositories run a [browser test](https://github.com/Leo10250/ZoneSight-UI/tree/e7b1d1a0d669a0e2c5fb37f4be33bf37bf5b4904#compatibility-with-the-api) against the other repository's `main`. While it is still at its last pre-v1 commit, checks use the paired v1 change. The test runs the real HTTP and WebSocket routes with a synthetic camera, temporary storage and no model weights. API pushes run tests and build a CPU image. They do not publish a server or change a running installation.

## Tracking benchmarks

Each row covers three passes through the same 300-frame clip with YOLOv8n, ByteTrack and the example zones. The confidence threshold was 0.65. Every pass recorded 12 entries, 10 exits, three crossings in and six out.

| Hardware | Precision | Image size | Median ms/frame | p95 ms/frame | Processing FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Ryzen 7 7800X3D | FP32 | 416 | 20.11 | 35.97 | 43.72 |
| Ryzen 7 7800X3D | FP32 | 640 | 26.39 | 61.76 | 31.22 |
| RTX 4070 SUPER | FP16 | 416 | 15.59 | 23.63 | 61.85 |
| RTX 4070 SUPER | FP16 | 640 | 15.61 | 20.82 | 63.30 |

Timing includes detection, tracking, box drawing, occupancy and event processing. It excludes startup, decoding, JPEG encoding, storage and streaming. The live MJPEG endpoint defaults to 20 FPS. This clip has no ground-truth labels, so the results measure speed only.

[CPU results](examples/concourse/benchmark-cpu.json) · [CUDA results](examples/concourse/benchmark-cuda.json) · [Measurement details](examples/concourse/README.md#benchmark-method)

After the [local setup](#run-locally), run the same workload on CPU. For CUDA, change `--device cpu` to `--device 0` and choose a different output filename.

```sh
python -m tools.benchmark examples/concourse/input.mp4 --models yolov8n.pt --sizes 416 640 --conf 0.65 --zones examples/concourse/zones.json --passes 3 --device cpu --output results.json
```

Use `--runs 50` to limit each pass to the first 50 frames. An image path repeats a still frame for a smoke test. To measure detector precision, recall and mAP separately, supply a trusted labeled YOLO validation set with `--dataset path/to/data.yaml`.

## Tests

In a separate clean environment, the regression suite needs no GPU, weights or camera.

```sh
python -m pip install -r requirements-test.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```
