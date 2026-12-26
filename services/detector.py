from collections import Counter
from typing import Any

import numpy as np
import cv2
from numpy.typing import NDArray

from core.config import Settings
from models.metrics import Detection

Frame = NDArray[np.uint8]


def parse_boxes(boxes: Any, names: dict[int, str]) -> list[Detection]:
    if boxes is None:
        return []
    boxes = boxes.cpu()
    ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
    return [
        Detection(
            tracking_id=int(key) if key is not None else None,
            cls=names[int(label)],
            conf=score,
            xyxy=box,
        )
        for key, label, score, box in zip(
            ids,
            boxes.cls.tolist(),
            boxes.conf.tolist(),
            boxes.xyxy.tolist(),
            strict=True,
        )
    ]


def annotate(frame: Frame, detections: list[Detection]) -> Frame:
    """Keep the video legible. Color is reserved for operator-defined zones."""
    image = frame.copy()
    h, w = image.shape[:2]
    scale = max(0.42, min(w, h) / 1320)
    stroke = max(1, round(scale * 1.8))
    font = cv2.FONT_HERSHEY_SIMPLEX
    dark = (32, 28, 25)
    light = (251, 248, 247)
    for d in detections:
        x, y, x2, y2 = (round(v) for v in d.xyxy)
        label = (
            (f"#{d.tracking_id} " if d.tracking_id is not None else "")
            + d.cls
            + f" {d.conf:.0%}"
        )
        (width, height), baseline = cv2.getTextSize(label, font, scale, stroke)
        start = max(0, min(x, w - width - 10))
        top = max(0, min(y, h - height - baseline - 7))
        cv2.rectangle(image, (x, y), (x2, y2), dark, stroke + 2, cv2.LINE_AA)
        cv2.rectangle(image, (x, y), (x2, y2), light, stroke, cv2.LINE_AA)
        cv2.rectangle(
            image,
            (start, top),
            (start + width + 10, top + height + baseline + 6),
            dark,
            -1,
        )
        cv2.putText(
            image,
            label,
            (start + 5, top + height + 3),
            font,
            scale,
            light,
            stroke,
            cv2.LINE_AA,
        )
    return image


class Detector:
    """Stateful YOLO and ByteTrack instance for one feed or benchmark."""

    def __init__(self, settings: Settings, *, device: str | int | None = None):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(settings.YOLO_WEIGHTS)
        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"
        self.device = device
        self.half = settings.USE_HALF_PRECISION and self.device != "cpu"
        self.settings = settings

    def reset(self) -> None:
        for tracker in getattr(self.model.predictor, "trackers", []):
            tracker.reset()

    def track(self, frame: Frame) -> tuple[list[Detection], dict[str, int], Frame]:
        result = self.model.track(
            frame,
            imgsz=self.settings.IMG_SIZE,
            conf=self.settings.CONF,
            iou=0.5,
            device=self.device,
            half=self.half,
            persist=True,
            verbose=False,
            tracker="bytetrack.yaml",
        )[0]
        detections = parse_boxes(result.boxes, result.names)
        counts = dict(Counter(d.cls for d in detections))
        return detections, counts, annotate(frame, detections)
