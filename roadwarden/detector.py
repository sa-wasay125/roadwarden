"""Detector + ByteTrack wrapper that returns plain `Detection` objects.

Rules, tests and the simulator run without a model. Two kinds of model work:
  * `.onnx` (default): D-FINE, Apache-2.0, through OpenVINO or ONNX Runtime
  * `.pt`: any Ultralytics detector (AGPL-3.0, optional extra)
"""
from __future__ import annotations

from .bytetrack import ByteTrack
from .onnx_models import OnnxDetector, is_onnx
from .tracks import Detection

# COCO ids we care about
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}
VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}


class GroupTracker:
    """ByteTrack, run separately for people and for vehicles.

    ByteTrack ignores classes: a motorcycle that is missed for a few frames can hand its ID to its own rider,
    whose box overlaps it. Two trackers make that impossible. IDs: vehicles even, people odd."""

    def __init__(self, cfg: str | None = None, split: bool = True):
        import yaml

        self.args = {}
        if cfg:
            with open(cfg) as f:
                self.args = yaml.safe_load(f)
        self.split = split
        self.reset()

    def reset(self):
        self.trackers = [ByteTrack(**self.args) for _ in range(2 if self.split else 1)]

    def __call__(self, dets: list[tuple[str, tuple, float]], size=None) -> list[tuple[int, Detection]]:
        """[(class, box, confidence)] -> [(index of the input, tracked Detection)]"""
        out = []
        for k, trk in enumerate(self.trackers):
            idx = [i for i, d in enumerate(dets) if not self.split or (d[0] == "person") == (k == 1)]
            for t in trk.update([dets[i][1] for i in idx], [dets[i][2] for i in idx], [dets[i][0] for i in idx]):
                out.append((idx[t.idx], Detection(t.id * 2 + k, t.cls, tuple(float(v) for v in t.box), t.score)))
        return out


def finder(model: str, imgsz: int, device: str = "cpu", backend: str = "auto"):
    """`f(frame, conf, classes) -> [(class, box, confidence)]` for either kind of model."""
    if is_onnx(model):
        return OnnxDetector(model, backend)
    from .accel import resolve, yolo

    net = yolo(resolve(model, backend, device, imgsz), task="detect")

    def f(frame, conf, classes):
        ids = [i for i, n in net.names.items() if n in classes]
        b = net.predict(frame, imgsz=imgsz, conf=conf, classes=ids, device=device, verbose=False)[0].boxes
        return [(net.names[int(c)], tuple(x), p) for x, c, p in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())]
    return f


class Detector:
    def __init__(self, model: str, imgsz: int = 960, conf: float = 0.25,
                 tracker: str | None = None, device: str = "cpu", backend: str = "auto"):
        self.find, self.conf = finder(model, imgsz, device, backend), conf
        self.tracker = GroupTracker(tracker)
        self.classes = set(COCO.values())

    def __call__(self, frame) -> tuple[list[Detection], list[tuple[float, float, float, float]]]:
        """Track one frame. Returns (tracked detections, traffic-light boxes)."""
        dets = self.find(frame, self.conf, self.classes)
        lights = [b for n, b, _ in dets if n == "traffic light"]
        return [d for _, d in self.tracker([d for d in dets if d[0] != "traffic light"])], lights

    def reset(self):
        """Clear tracker state between videos."""
        self.tracker.reset()
