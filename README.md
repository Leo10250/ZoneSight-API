# ZoneSight API

Run YOLO and ByteTrack on a computer with access to your cameras. Each feed has its own process for detecting people, timing visits and counting crossings. FastAPI serves video, live metrics, history and recordings to the [ZoneSight dashboard](https://github.com/Leo10250/ZoneSight-UI#run-the-dashboard).

To try this API without a camera, set `SOURCE` to the path of a local video file. The detector runs on your machine.

## Run locally

Use Python 3.11 and a virtual environment. Install the [appropriate PyTorch build](https://pytorch.org/get-started/locally/) first if you want to use CUDA. The default model is `yolov8n.pt`. Place trusted weights in this directory for offline use. Ultralytics may download missing standard weights on first use.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy [.env.example](.env.example) to `.env` if you do not already have one. Set `SOURCE` to a local camera number, an RTSP or HTTP stream URL, or a local video path. Start the API and then follow the [UI setup](https://github.com/Leo10250/ZoneSight-UI#run-the-dashboard).

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The default UI origin is [localhost on port 5173](http://localhost:5173). [API reference](http://localhost:8000/docs) and [health](http://localhost:8000/health) are available locally. Use one Uvicorn worker per installation. Extra workers would duplicate camera capture and split login sessions.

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
| `IMG_SIZE`, `CONF` | 640, 0.25 | Inference size and confidence threshold |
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

Both repositories run a [browser test](https://github.com/Leo10250/ZoneSight-UI#compatibility-with-the-api) against the other repository's `main`. While it is still at its last pre-v1 commit, checks use the paired v1 change. The test runs the real HTTP and WebSocket routes with a synthetic camera, temporary storage and no model weights. API pushes run tests and build a CPU image. They do not publish a server or change a running installation.

## Test and benchmark

In a separate clean environment, the regression suite needs no GPU, weights or camera.

```sh
python -m pip install -r requirements-test.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

In the full inference environment, compare trusted local YOLO weights on the same sample.

```sh
python -m tools.benchmark sample.jpg --models yolov8n.pt --sizes 416 640 --runs 50 --output results.json
```

Pass additional weight paths after `--models` and use `--device cpu` or `--device 0`. Three warmups are excluded. The report measures model prediction latency, throughput and peak PyTorch GPU allocation. The live view also includes tracking and annotation time. Add `--dataset path/to/data.yaml` for precision, recall and mAP on a trusted labeled YOLO validation set. Use representative footage for any accuracy comparison.
