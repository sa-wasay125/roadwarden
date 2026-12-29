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


class Detector:
    def __init__(self, model: str, imgsz: int = 960, conf: float = 0.25,
                 tracker: str = "bytetrack.yaml", device: str = "cpu", backend: str = "pytorch"):
        from ultralytics import YOLO

        from .accel import resolve

        self.model = YOLO(resolve(model, backend, device, imgsz), task="detect")
        self.imgsz, self.conf, self.tracker, self.device = imgsz, conf, tracker, device
        names = self.model.names
        # Map the model's own class ids -> our names (works for any COCO-trained model).
        self.cls_map = {i: n for i, n in names.items() if n in COCO.values()}

    def __call__(self, frame) -> tuple[list[Detection], list[tuple[float, float, float, float]]]:
        """Track one frame. Returns (tracked detections, traffic-light boxes)."""
        r = self.model.track(frame, persist=True, tracker=self.tracker, imgsz=self.imgsz,
                             conf=self.conf, classes=list(self.cls_map), device=self.device,
                             verbose=False)[0]
        dets: list[Detection] = []
        lights = []
        b = r.boxes
        if b is None or len(b) == 0:
            return dets, lights
        xyxy = b.xyxy.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else [None] * len(cls)
        for box, c, p, tid in zip(xyxy, cls, conf, ids):
            name = self.cls_map.get(int(c))
            if name == "traffic light":
                lights.append(tuple(float(v) for v in box))
            elif name and tid is not None:  # untracked boxes are not usable as evidence
                dets.append(Detection(int(tid), name, tuple(float(v) for v in box), float(p)))
        return dets, lights

    def reset(self):
        """Clear tracker state between videos."""
        for p in getattr(self.model.predictor, "trackers", []) or []:
            p.reset()
