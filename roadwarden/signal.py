"""Traffic-signal state: from a calibrated ROI, auto-detected light, or a controller schedule."""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from .config import SignalCfg

STATES = ("red", "amber", "green")


def classify_light(crop_bgr: np.ndarray, min_frac: float = 0.02) -> tuple[str, float]:
    """Classify a traffic-light crop by its lit (bright, saturated) pixels."""
    import cv2

    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown", 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s > 90) & (v > 140)
    red = lit & ((h <= 10) | (h >= 165))
    amber = lit & (h > 10) & (h <= 35)
    green = lit & (h >= 45) & (h <= 95)
    n = float(h.size)
    fr = {"red": red.sum() / n, "amber": amber.sum() / n, "green": green.sum() / n}
    best = max(fr, key=fr.get)
    total = sum(fr.values())
    if fr[best] < min_frac:
        return "unknown", 0.0
    return best, float(fr[best] / total) if total else 0.0


class SignalReader:
    def __init__(self, cfg: SignalCfg):
        self.cfg = cfg
        self.buf: deque[str] = deque(maxlen=max(1, cfg.smooth_frames))
        self.state = "unknown"
        self.since_t = 0.0

    def _raw(self, frame, t: float, light_boxes) -> str:
        src = self.cfg.source
        if src == "schedule":
            for a, b, st in self.cfg.schedule:
                if a <= t < b:
                    return st
            return "unknown"
        if src == "roi" and self.cfg.roi is not None and frame is not None:
            x, y, w, h = (int(round(v)) for v in self.cfg.roi)
            return classify_light(frame[max(0, y):y + h, max(0, x):x + w])[0]
        if src == "auto" and light_boxes and frame is not None:
            x1, y1, x2, y2 = (int(v) for v in max(light_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
            return classify_light(frame[max(0, y1):y2, max(0, x1):x2])[0]
        return "unknown"

    def update(self, frame, t: float, light_boxes=None) -> str:
        """Majority vote over the last N frames removes LED flicker / compression blips."""
        self.buf.append(self._raw(frame, t, light_boxes))
        (top, n), = Counter(self.buf).most_common(1)
        new = top if n > len(self.buf) // 2 else self.state
        if new != self.state:
            self.state, self.since_t = new, t
        return self.state
