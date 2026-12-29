"""Runs RoadWarden's `.onnx` models without PyTorch, Ultralytics or a GPU.

Engine: OpenVINO (Apache-2.0) when it is installed, about three times faster on Intel CPUs; otherwise ONNX Runtime (MIT).

The class names, input size, source and licence are stored inside each file, so a model is one file.
"""
from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import numpy as np


def is_onnx(path) -> bool:
    return str(path).endswith(".onnx")


class OnnxModel:
    exact = False  # newer CPUs run OpenVINO in 16 bits: faster, but borderline answers then depend on the batch

    def __init__(self, path: str, backend: str = "auto"):
        if not Path(path).is_file():
            raise SystemExit(f"model not found: {path}")
        self.lock = threading.Lock()  # the frame loop and the evidence worker may share a model
        if backend not in ("auto", "openvino", "onnxruntime"):
            raise SystemExit(f"backend {backend!r} can't run .onnx models: use auto, openvino or onnxruntime")
        has = importlib.util.find_spec
        if backend == "openvino" or backend == "auto" and has("openvino"):
            meta = self._openvino(str(path))
        elif has("onnxruntime"):
            meta = self._onnxruntime(str(path))
        else:
            raise SystemExit('.onnx models need: pip install "roadwarden[onnx]"')
        self.names = {int(k): v for k, v in json.loads(meta["names"]).items()}
        self.imgsz = int(meta["imgsz"])
        self.meta = meta

    def _openvino(self, path):
        from .accel import no_telemetry

        no_telemetry()
        import openvino as ov

        core = ov.Core()
        m = core.read_model(path)
        info = m.get_rt_info()
        fw = info["framework"]
        meta = {k: fw[k].astype(str) for k in ("names", "imgsz", "source", "license", "score_ref") if k in fw}
        opts = {"PERFORMANCE_HINT": "LATENCY"}
        if self.exact:
            opts["INFERENCE_PRECISION_HINT"] = "f32"
        net = core.compile_model(m, "CPU", opts)
        self.engine, outs = "openvino", list(net.outputs)
        self._run = lambda x: (lambda r: [r[o] for o in outs])(net([x]))
        return meta

    def _onnxruntime(self, path):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.log_severity_level = 3
        s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.engine, name = "onnxruntime", s.get_inputs()[0].name
        self._run = lambda x: s.run(None, {name: x})
        return s.get_modelmeta().custom_metadata_map

    def run(self, x: np.ndarray):
        with self.lock:
            return self._run(x)


def _iou(a, b) -> float:
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


class OnnxClassifier(OnnxModel):
    """Square crops in, probabilities out. The file includes its own normalisation."""

    exact = True

    def __call__(self, crops) -> np.ndarray:
        x = np.stack([c[:, :, ::-1] for c in crops]).astype(np.float32) / 255
        return self.run(x.transpose(0, 3, 1, 2))[0]


class OnnxDetector(OnnxModel):
    """D-FINE detector.

    Its raw scores run higher than YOLO's: 0.60 here means what 0.25 means there (measured on development photos).
    Files marked `score_ref` are rescaled so that value reads 0.25, and every threshold in RoadWarden keeps its meaning."""

    def __init__(self, path: str, backend: str = "auto", same: float = 0.85):
        super().__init__(path, backend)
        ref = float(self.meta.get("score_ref") or 0)
        self.power = float(np.log(0.25) / np.log(ref)) if ref else 1.0
        self.same = same  # two boxes of one class overlapping more than this are one object

    def __call__(self, frame, conf: float = 0.25, classes: set[str] | None = None) -> list[tuple[str, tuple, float]]:
        """BGR image -> [(class name, (x1, y1, x2, y2), confidence)], best first."""
        import cv2

        h, w = frame.shape[:2]
        im = cv2.resize(frame, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        logits, boxes = self.run((im.astype(np.float32) / 255).transpose(2, 0, 1)[None])
        p = 1 / (1 + np.exp(-logits[0]))
        if classes is not None:
            for i, n in self.names.items():
                if n not in classes:
                    p[:, i] = 0
        cls, score = p.argmax(1), p.max(1) ** self.power  # one class per object
        out = []
        for i in np.argsort(-score):
            if score[i] < conf:
                break
            cx, cy, bw, bh = boxes[0][i]
            b = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            b = (max(0.0, float(b[0])), max(0.0, float(b[1])), min(float(w), float(b[2])), min(float(h), float(b[3])))
            n = self.names[int(cls[i])]
            if b[2] > b[0] and b[3] > b[1] and not any(o[0] == n and _iou(o[1], b) > self.same for o in out):
                out.append((n, b, float(score[i])))
        return out
