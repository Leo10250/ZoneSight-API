# Concourse example

[Run the clip locally](../../README.md#try-the-included-video) · [Input video](input.mp4?raw=1) · [Tracked video](tracked.mp4?raw=1) · [Benchmark results](../../README.md#tracking-benchmarks)

This recording follows 300 frames through the ZoneSight API. The [capture worker](../../worker/capture.py) ran YOLOv8n at image size 640 on an RTX 4070 SUPER in FP16. [ByteTrack](https://docs.ultralytics.com/modes/track/) kept track IDs across frames. The [zone tracker](../../services/tracker.py) used the center of each box to count visits and crossings against the [layout](zones.json).

The example uses a 0.65 confidence threshold because the default of 0.25 picked up a few floor details in this scene. A higher threshold can also miss people. Track IDs apply to this run alone.

## Follow track #9

![Original frame from GET /frame with eight detected people and track 9 near the middle](frame.jpg)

At 6.825 seconds in the tracked video, eight people are visible to the detector. The centers of tracks 9, 11 and 15 are inside the concourse. Here is track 9 from the [WebSocket packet](metrics.json).

```json
{
  "tracking_id": 9,
  "cls": "person",
  "conf": 0.841796875,
  "xyxy": [
    402.6432189941406,
    135.25367736816406,
    476.14556884765625,
    298.66778564453125
  ],
  "zone": "concourse",
  "dwell_s": 1.3
}
```

| Video time | Observation | Event ID |
| --- | --- | ---: |
| 5.52 s | Track 9 enters the concourse. | 10 |
| 6.82 s | The API reports 1.30 seconds of dwell for track 9. | — |
| 7.41 s | Occupancy reaches five, above the limit of four. | 17 |
| 7.80 s | Track 9 crosses the gate downward, counting as `cross_in`. | 19 |
| 8.81 s | Occupancy returns to four and the alert clears. | 22 |
| 9.52 s | Track 9 leaves after 4.00 seconds inside. | 25 |

The [event history](events.json) lists the newest event first. The first pass produced 12 entries and 10 exits. Two tracks remained inside at the last frame. The dashed line counted three downward crossings and six upward crossings independently of area entries and exits.

## Inspect the responses

| Request | Captured output |
| --- | --- |
| `GET /frame` | [JPEG](frame.jpg) with the original detector boxes, IDs and confidence scores |
| `WS /ws` | [Metrics](metrics.json) with detections, dwell times, occupancy and the ten most recent events |
| `GET /health` | [Health](health.json) with model settings and live performance |
| `GET /cameras` | [Camera summary](cameras.json) including the zone count and alert state |
| `GET /events?limit=1000` | [All 33 events](events.json) captured at the end of the first pass, before the source reopened |

The first four responses belong to frame 138, counting from one. The packet, health response and camera summary share the same Unix timestamp. The JPEG matches the bytes published for that frame. The server emits WebSocket updates every 200 ms. A client connecting to `ws://127.0.0.1:8000/ws` needs an allowed Origin, such as `http://localhost:5173`.

## How the video was made

The API ran with its normal [inference process](../../worker/infer.py) and a temporary layout and history. An observer saved the JPEG and metrics after each camera publication. The video preserves all 300 publications, including the initial delay while the model warmed up. The 12-second input took 14.14 seconds to play through the worker on this machine. Dwell is elapsed time in the running service.

The blue area, gate, box centers, counters and chart were added for the video using the layout, timestamps, events and metrics. The API's `/video` stream shows the annotated camera image. Occupancy can briefly include a missing track for up to 1.5 seconds, while the list of dwell times shows visible tracks only.

[All 300 snapshots](frames.jsonl.gz?raw=1) are available as compressed JSON Lines. To inspect the values behind the video, run this from the repository root.

```python
import gzip
import json

with gzip.open("examples/concourse/frames.jsonl.gz", "rt", encoding="utf-8") as stream:
    frames = [json.loads(line) for line in stream]

start = frames[0]["ts"]
for frame in frames:
    elapsed = frame["ts"] - start
    print(f'{elapsed:5.2f}s  {frame["occupancy"]["concourse"]} inside')
```

## Benchmark method

The [benchmark command](../../README.md#tracking-benchmarks) replays the input clip directly through [`Detector.track`](../../services/detector.py) and `Tracker.process_detections`. Each combination of device and size runs three untimed warmup calls, then three complete passes. ByteTrack and the zone tracker start fresh for each pass. The benchmark uses frame index divided by the 25 FPS source rate for dwell and track expiry.

- Timing starts after decoding and ends after processing zones and synchronizing CUDA on GPU runs. It includes YOLO preprocessing and inference, ByteTrack, detection parsing, drawing boxes, occupancy and events.
- It excludes file reads, playback pacing, model initialization, JPEG encoding, communication between processes, history writes, HTTP delivery and the video's extra graphics.
- FPS is 900 divided by total measured seconds per configuration. Median and p95 use the same 900 frame times. The live `/health` response instead reports a rolling rate for one running feed.
- Peak GPU memory measures PyTorch's allocated tensors during the measured runs. Other processes, the CUDA context and unused reserved memory are outside that measurement.

The [CPU](benchmark-cpu.json) and [CUDA](benchmark-cuda.json) reports include timings for each pass, package versions, hashes, track counts and event totals. The same Windows host ran both with a Ryzen 7 7800X3D, eight PyTorch threads and an RTX 4070 SUPER. The environment used Python 3.10.18, PyTorch 2.5.1, CUDA 12.1, Ultralytics 8.3.190, lap 0.5.14 and OpenCV 4.10.0. Model versions, scene density, hardware and background activity can change the results. Matching event totals on one unlabeled clip do not establish detection or tracking accuracy.

## Source and weights

Coverr's [Black and White Video of People](https://www.pexels.com/video/black-and-white-video-of-people-853889/) is listed on Pexels under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The silent input is a 960 × 540 crop of the first 300 frames of the [1920 × 1080 source](https://videos.pexels.com/video-files/853889/853889-hd_1920_1080_25fps.mp4). To recreate the crop from a local copy named `original.mp4`, run the following in a separate folder.

```sh
ffmpeg -i original.mp4 -vf "crop=960:540:500:340,trim=end_frame=300" -an -map_metadata -1 -c:v libx264 -pix_fmt yuv420p -threads 4 -crf 17 -preset medium -movflags +faststart input.mp4
```

Use the bundled input to match the recorded hash. FFmpeg versions can produce different encodings. The [official YOLOv8n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) are downloaded separately.

| File | SHA-256 |
| --- | --- |
| Original HD source | `822671fb20ed13ef9ead91d1f3678863b5aa078dd3b2ed45953fda39a61c979d` |
| `input.mp4` | `4779a9454a6de1758f2c506526db89fec0c3d730233749c6d76d0d288c972309` |
| `yolov8n.pt` | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
