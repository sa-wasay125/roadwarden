"""Helmet check, stage 2: classify each rider's head crop as helmet / no_helmet.

Why crop-and-classify instead of one whole-frame helmet detector?
- Heads in a 1080p junction view are often 20-40 px. A detector at imgsz 960 sees them
  at roughly that size; the classifier gets the same head upscaled to 128 px.
- Only people already *owned by a motorcycle* (association.py) are checked, so a
  pedestrian without a helmet next to a bike can never trigger a violation.
- The classifier's per-frame output is evidence, not a verdict: NoHelmetRule
  accumulates it per rider with an SPRT, so a few bad frames don't decide anything.
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from .onnx_models import OnnxClassifier, is_onnx
from .tracks import Detection

CLASSES = ("helmet", "no_helmet")


def head_box(person_box, frac: float = 0.30, min_w_frac: float = 0.55):
    """Square box around the head of a rider's person box (top ~30% of its height)."""
    x1, y1, x2, y2 = person_box
    w, h = x2 - x1, y2 - y1
    s = max(frac * h, min_w_frac * w)
    cx = (x1 + x2) / 2
    top = y1 - 0.08 * s  # helmets often stick out above the person box
    return (cx - s / 2, top, cx + s / 2, top + s)


def crop(frame: np.ndarray, box, size: int = 128) -> np.ndarray:
    """Crop `box` (may extend past the frame) and resize to size x size, edge-padded."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    pad = max(0, -x1, -y1, x2 - w, y2 - h)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    patch = frame[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


class HelmetModel(Protocol):
    def __call__(self, frame, riders: Sequence[Detection]) -> list[float | None]:
        """P(no_helmet) per rider, or None where the head is too small to judge."""


class HelmetClassifier:
    """Classifier trained by scripts/train_helmet_onnx.py (`.onnx`), or an Ultralytics one (`.pt`)."""

    def __init__(self, weights: str, imgsz: int = 128, min_head_px: float = 16.0, device: str = "cpu",
                 backend: str = "auto"):
        self.imgsz, self.min_head_px = imgsz, min_head_px
        if is_onnx(weights):
            net = OnnxClassifier(weights, backend)
            self.probs = net
        else:
            from .accel import yolo

            net = yolo(weights, task="classify")
            self.probs = lambda crops: [r.probs.data for r in net.predict(crops, imgsz=imgsz, device=device, verbose=False)]
        self.idx_no = next(i for i, n in net.names.items() if n == "no_helmet")

    def __call__(self, frame, riders):
        out: list[float | None] = [None] * len(riders)
        if frame is None or not riders:
            return out
        crops, where = [], []
        for i, r in enumerate(riders):
            hb = head_box(r.box)
            if hb[2] - hb[0] < self.min_head_px:
                continue
            crops.append(crop(frame, hb, self.imgsz))
            where.append(i)
        if crops:
            for i, p in zip(where, self.probs(crops)):
                out[i] = float(p[self.idx_no])
        return out
