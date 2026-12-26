"""Benchmark ZoneSight tracking on a local clip, or repeat one image for a smoke test."""

import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import statistics
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

from core.config import ExplicitSettings
from models.zone import Zones
from services.detector import Detector
from services.tracker import Tracker
from services.zones_store import ZoneStore

WARMUP = 3


def summarize(latencies: list[float]) -> dict:
    return {
        "iterations": len(latencies),
        "fps": round(1000 / statistics.mean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def sample_frames(source: Path, limit: int | None):
    """Open each pass at frame zero. Decode outside the measured interval."""
    image = cv2.imread(str(source))
    if image is not None:
        yield (image for _ in range(limit or 50)), None
        return

    capture = cv2.VideoCapture(str(source))
    try:
        rate = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Use a readable local video with a known frame rate")
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        length = int(reported) if math.isfinite(reported) and reported > 0 else 0
        expected = min(length, limit) if limit is not None else length

        def read():
            count = 0
            while limit is None or count < limit:
                ok, frame = capture.read()
                if not ok or frame is None:
                    if not count:
                        raise ValueError("No readable frames")
                    if count < expected:
                        raise ValueError(
                            f"Video stopped after {count} of {expected} frames"
                        )
                    return
                count += 1
                yield frame

        yield read(), rate
    finally:
        capture.release()


def process(detector, tracker, zones, frame, stamp):
    detections, _, _ = detector.track(frame)
    height, width = frame.shape[:2]
    occupancy, events = tracker.process_detections(
        detections, zones.root, (width, height), now=stamp, ts=stamp
    )
    return detections, occupancy, events


def measure(detector, zones, frames, rate, synchronize=None):
    """Media time drives dwell and expiry even when inference runs faster than playback."""
    detector.reset()
    tracker = Tracker(detector.settings)
    latencies = []
    ids = set()
    tracked_frames = peak = 0
    events = Counter()
    for index, frame in enumerate(frames):
        stamp = index / rate if rate else 0.0
        start = time.perf_counter()
        detections, occupancy, updates = process(detector, tracker, zones, frame, stamp)
        if synchronize:
            synchronize()
        latencies.append((time.perf_counter() - start) * 1000)
        tracks = {d.tracking_id for d in detections if d.tracking_id is not None}
        ids.update(tracks)
        tracked_frames += bool(tracks)
        peak = max(peak, sum(occupancy.values()))
        events.update(e.type for e in updates)
    if not latencies:
        raise ValueError("No readable frames")
    return latencies, {
        **summarize(latencies),
        "frames_with_tracks": tracked_frames,
        "distinct_track_ids": len(ids),
        "peak_occupancy": peak,
        "events": dict(events),
        "last_frame_detections": len(detections),
    }


def benchmark(
    weights: Path,
    source: Path,
    *,
    size: int,
    runs: int | None,
    device: str,
    dataset: Path | None,
    zones: Zones,
    passes: int,
    conf: float,
) -> dict:
    import torch

    gpu = device != "cpu"
    if gpu:
        torch.cuda.empty_cache()
    settings = ExplicitSettings(
        YOLO_WEIGHTS=str(weights.resolve()),
        IMG_SIZE=size,
        CONF=conf,
        USE_HALF_PRECISION=gpu,
        OCCUPANCY_CLASSES="person",
        TRACK_EXPIRATION_TIME=1.5,
    )
    detector = Detector(settings, device=0 if gpu else "cpu")
    with sample_frames(source, 1) as (frames, fps):
        first = next(frames)
    warmup = Tracker(settings)
    for _ in range(WARMUP):
        process(detector, warmup, zones, first, 0.0)
    if gpu:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    times = []
    results = []
    for _ in range(passes):
        with sample_frames(source, runs) as (frames, rate):
            timing, result = measure(
                detector,
                zones,
                frames,
                rate,
                torch.cuda.synchronize if gpu else None,
            )
        times.extend(timing)
        results.append(result)

    result = {
        "pipeline": "Detector.track + Tracker.process_detections",
        "tracker": "bytetrack.yaml",
        "source": source.name,
        "source_sha256": sha256(source),
        "source_fps": fps,
        "source_shape": list(first.shape[:2]),
        "layout_version": ZoneStore.version(zones),
        "weights": weights.name,
        "weights_sha256": sha256(weights),
        "image_size": size,
        "confidence": conf,
        "device": torch.cuda.get_device_name(0) if gpu else "cpu",
        "precision_mode": "fp16" if detector.half else "fp32",
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 2)
        if gpu
        else None,
        "environment": {
            "os": platform.system(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda if gpu else None,
            "ultralytics": version("ultralytics"),
            "lap": version("lap"),
            "opencv": cv2.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "warmup_frames": WARMUP,
        "sample_detections": results[-1]["last_frame_detections"],
        "passes": results,
        **summarize(times),
    }
    if dataset:
        with TemporaryDirectory() as work:
            metrics = detector.model.val(
                data=str(dataset.resolve()),
                project=work,
                name="validation",
                plots=False,
                batch=1,
                workers=0,
                imgsz=size,
                device=device,
                half=detector.half,
                verbose=False,
            ).box
            result["validation"] = {
                "precision": float(metrics.mp),
                "recall": float(metrics.mr),
                "mAP50": float(metrics.map50),
                "mAP50_95": float(metrics.map),
            }
    return result


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local video file or image")
    parser.add_argument("--models", nargs="+", type=Path, default=[Path("yolov8n.pt")])
    parser.add_argument("--sizes", nargs="+", type=int, default=[640])
    parser.add_argument(
        "--runs",
        type=int,
        help="Frame limit per pass (default: full clip or 50 image repetitions)",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help="Independent replays with fresh track state",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="YOLO confidence threshold"
    )
    parser.add_argument(
        "--zones", type=Path, help="Layout JSON for area and line processing"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "0"],
        default="0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Trusted local YOLO validation YAML for precision, recall and mAP",
    )
    parser.add_argument("--output", type=Path, help="Write a new JSON file")
    args = parser.parse_args()
    if args.passes < 1 or (args.runs is not None and args.runs < 1):
        parser.error("Frame and pass counts must be positive")
    # Ultralytics track() silently substitutes 0.1 when passed zero.
    if not 0 < args.conf <= 1:
        parser.error("Choose a confidence greater than 0 and at most 1")
    if any(not 32 <= n <= 4096 or n % 32 for n in args.sizes):
        parser.error("Choose sizes in multiples of 32 up to 4096")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu")
    for path in [args.source, *args.models, args.dataset, args.zones]:
        if path and not path.is_file():
            parser.error(f"Missing local file: {path}")
    if args.output and args.output.exists():
        parser.error(f"Choose a new output file: {args.output}")
    results = []
    try:
        zones = (
            Zones.model_validate_json(args.zones.read_bytes())
            if args.zones
            else Zones([])
        )
        for model in args.models:
            for size in args.sizes:
                gc.collect()
                results.append(
                    benchmark(
                        model,
                        args.source,
                        size=size,
                        runs=args.runs,
                        device=args.device,
                        dataset=args.dataset,
                        zones=zones,
                        passes=args.passes,
                        conf=args.conf,
                    )
                )
    except ValueError as exc:
        parser.error(str(exc))
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
