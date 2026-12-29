"""Privacy in exported evidence: blur every face and every plate except what the violation needs.

Kept visible: the offending vehicle's plate (to identify it) and, for no-helmet only, the offending
rider's head (the bare head is the evidence). Everything else (bystanders, other riders, other
vehicles' plates) is pixelated, then blurred, so it can't be sharpened back.
"""
from __future__ import annotations

import cv2
import numpy as np

from .helmet import head_box


def obscure(img: np.ndarray, box, block: int = 10) -> None:
    """Pixelate then blur a box in place; padded a little so edges don't leak."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
    x2, y2 = min(W, int(x2 + pw)), min(H, int(y2 + ph))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    w, h = x2 - x1, y2 - y1
    small = cv2.resize(roi, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    roi[:] = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST), (0, 0), max(2, w / 12))


def inside(box, outer) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def anonymize(frame: np.ndarray, people, plates=(), keep_head_ids=(), keep_plate_in=None) -> np.ndarray:
    """Return a copy of `frame` with heads and plates obscured.

    people:        [(track_id, person_box), ...]
    plates:        [plate_box, ...] from a plate detector (empty if none is configured)
    keep_head_ids: track ids whose head stays visible
    keep_plate_in: the offending vehicle's box; a plate centred inside it stays visible"""
    out = frame.copy()
    for tid, box in people:
        if tid not in keep_head_ids:
            obscure(out, head_box(box))
    for pb in plates:
        if keep_plate_in is None or not inside(pb, keep_plate_in):
            obscure(out, pb, block=6)
    return out


class PersonSweep:
    """A second, more sensitive person search run only on frames being exported as evidence.

    The tracker keeps people above its confidence threshold; for privacy a missed face is a leak,
    so exported frames are searched again at a much lower threshold and a larger size."""

    def __init__(self, weights: str, conf: float = 0.08, imgsz: int = 1280, device: str = "cpu",
                 backend: str = "pytorch"):
        from ultralytics import YOLO

        from .accel import resolve

        self.model = YOLO(resolve(weights, backend, device, imgsz), task="detect")
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, frame) -> list:
        r = self.model.predict(frame, classes=[0], conf=self.conf, imgsz=self.imgsz, device=self.device,
                               verbose=False)[0]
        return [tuple(b) for b in r.boxes.xyxy.tolist()]


def merge_people(tracked, swept, iou_same: float = 0.5):
    """Tracked people keep their ids; swept boxes that match no tracked person are added (id None)."""
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0

    extra = [(None, b) for b in swept if all(iou(b, tb) < iou_same for _, tb in tracked)]
    return list(tracked) + extra
