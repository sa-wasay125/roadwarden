"""YOLO + ByteTrack wrapper that returns plain `Detection` objects.

Keeping the rest of the system independent of Ultralytics means rules, tests
and the simulator can run without a model, and the detector can be swapped
(ONNX/OpenVINO export, a different model family) without touching rule code.
"""
from __future__ import annotations

from .tracks import Detection

# COCO ids we care about
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}
VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}


class GroupTracker:
    """ByteTrack, run separately for people and for vehicles.

    ByteTrack ignores classes: a motorcycle that is missed for a few frames can hand its ID to its own rider,
    whose box overlaps it. Two trackers make that impossible. IDs: vehicles even, people odd."""

    NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]

    def __init__(self, cfg: str, split: bool = True):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        self.args = IterableSimpleNamespace(**YAML.load(check_yaml(cfg)))
        self.split, self._make = split, BYTETracker
        self.reset()

    def reset(self):
        self.trackers = [self._make(self.args) for _ in range(2 if self.split else 1)]

    def __call__(self, dets: list[tuple[str, tuple, float]], size) -> list[tuple[int, Detection]]:
        """[(class, box, confidence)], (height, width) -> [(index of the input, tracked Detection)]"""
        import numpy as np
        from ultralytics.engine.results import Boxes

        out = []
        for k, trk in enumerate(self.trackers):
            idx = [i for i, d in enumerate(dets) if not self.split or (d[0] == "person") == (k == 1)]
            rows = [[*dets[i][1], dets[i][2], self.NAMES.index(dets[i][0])] for i in idx]
            for r in trk.update(Boxes(np.array(rows, np.float32).reshape(-1, 6), size)):
                out.append((idx[int(r[7])], Detection(int(r[4]) * 2 + k, self.NAMES[int(r[6])],
                                                      tuple(float(v) for v in r[:4]), float(r[5]))))
        return out


class Detector:
    def __init__(self, model: str, imgsz: int = 960, conf: float = 0.25,
                 tracker: str = "bytetrack.yaml", device: str = "cpu", backend: str = "pytorch"):
        from .accel import resolve, yolo

        self.model = yolo(resolve(model, backend, device, imgsz), task="detect")
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.tracker = GroupTracker(tracker)
        names = self.model.names
        # Map the model's own class ids -> our names (works for any COCO-trained model).
        self.cls_map = {i: n for i, n in names.items() if n in COCO.values()}

    def __call__(self, frame) -> tuple[list[Detection], list[tuple[float, float, float, float]]]:
        """Track one frame. Returns (tracked detections, traffic-light boxes)."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=list(self.cls_map),
                               device=self.device, verbose=False)[0]
        found, lights = [], []
        b = r.boxes
        for box, c, p in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()):
            name, xyxy = self.cls_map[int(c)], tuple(float(v) for v in box)
            if name == "traffic light":
                lights.append(xyxy)
            else:
                found.append((name, xyxy, float(p)))
        return [d for _, d in self.tracker(found, frame.shape[:2])], lights

    def reset(self):
        """Clear tracker state between videos."""
        self.tracker.reset()
