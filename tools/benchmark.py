"""Compare local YOLO models using one sample and optional labelled validation data."""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def summarize(latencies: list[float]) -> dict:
    return {
        "iterations": len(latencies),
        "fps": round(1000 / statistics.mean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def benchmark(
    weights: Path, image, size: int, runs: int, device: str, dataset: Path | None
):
    import torch
    from ultralytics import YOLO

    gpu = device != "cpu"
    if gpu:
        torch.cuda.init()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
    model = YOLO(str(weights))
    options = dict(imgsz=size, device=device, half=gpu, verbose=False)
    latencies = []
    for i in range(runs + 3):
        start = time.perf_counter()
        prediction = model.predict(image, **options)[0]
        if gpu:
            torch.cuda.synchronize(0)
        elapsed = (time.perf_counter() - start) * 1000
        if i >= 3:
            latencies.append(elapsed)
    result = {
        "weights": weights.name,
        "image_size": size,
        "device": torch.cuda.get_device_name(0) if gpu else "cpu",
        "precision_mode": "fp16" if gpu else "fp32",
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 2)
        if gpu
        else None,
        "sample_detections": len(prediction.boxes),
        **summarize(latencies),
    }
    if dataset:
        with TemporaryDirectory() as work:
            metrics = model.val(
                data=str(dataset.resolve()),
                project=work,
                name="validation",
                plots=False,
                batch=1,
                workers=0,
                **options,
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
    parser.add_argument("image", type=Path, help="Local sample image")
    parser.add_argument("--models", nargs="+", type=Path, default=[Path("yolov8n.pt")])
    parser.add_argument("--sizes", nargs="+", type=int, default=[640])
    parser.add_argument("--runs", type=int, default=50)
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
    if args.runs < 1 or any(not 32 <= n <= 4096 or n % 32 for n in args.sizes):
        parser.error(
            "Choose at least one run and model sizes in multiples of 32 up to 4096"
        )
    for path in [args.image, *args.models, args.dataset]:
        if path and not path.is_file():
            parser.error(f"Missing local file: {path}")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error("Cannot read sample image")
    results = []
    for model in args.models:
        for size in args.sizes:
            gc.collect()
            results.append(
                benchmark(model, image, size, args.runs, args.device, args.dataset)
            )
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
