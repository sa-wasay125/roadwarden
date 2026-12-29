"""Faster CPU inference: run Ultralytics detectors through OpenVINO (Apache-2.0) when it is installed.

Same weights, different engine: about twice as fast on Intel CPUs, with near-identical boxes. The
export is made once, next to the weights, and redone if the weights change."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

BACKENDS = ("auto", "openvino", "pytorch")  # for .pt files; .onnx files: onnx_models.py


def no_telemetry() -> None:
    """OpenVINO reports usage to Google Analytics through a separate package. Blocking its import (for this
    process only) makes OpenVINO use its built-in do-nothing stub. Call before OpenVINO is imported."""
    sys.modules["openvino_telemetry"] = None


def yolo(weights, task: str):
    """Load an Ultralytics model with its usage reporting off: nothing about a run leaves this computer."""
    no_telemetry()
    from ultralytics import YOLO
    from ultralytics.utils.events import events

    events.enabled = False
    return YOLO(weights, task=task)


def resolve(weights: str, backend: str = "auto", device: str = "cpu", imgsz: int = 640) -> str:
    """Path to load: the OpenVINO export if wanted and possible, otherwise the original weights."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    w = Path(weights)
    if backend == "pytorch" or w.suffix != ".pt" or (backend == "auto" and device != "cpu"):
        return weights
    if importlib.util.find_spec("openvino") is None:
        if backend == "openvino":
            raise SystemExit('backend: openvino needs the package: pip install "roadwarden[fast]"')
        return weights
    out = w.with_name(f"{w.stem}_openvino_model")
    xml = out / f"{w.stem}.xml"
    if not xml.exists() or (w.exists() and xml.stat().st_mtime < w.stat().st_mtime):
        out = Path(yolo(weights, "detect").export(format="openvino", imgsz=imgsz, dynamic=True, verbose=False))
    return str(out)
