"""Scene + runtime configuration.

All image coordinates in scene files are *normalized* (0..1) so one calibration
works at any resolution (720p preview, 4K source, etc.). They are converted to
pixels once the first frame's size is known (`Scene.to_pixels`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

Point = tuple[float, float]


@dataclass
class Lane:
    name: str
    polygon: list[Point]
    direction: Point  # expected travel vector in image coords, e.g. (0, -1) = moving up


@dataclass
class StopLine:
    p1: Point
    p2: Point
    # Which side traffic approaches from, given as any point on that side.
    approach_point: Point
    margin_px: float = 6.0  # hysteresis band each side of the line


@dataclass
class SpeedCalib:
    image_points: list[Point]  # 4 points on the road surface
    world_points: list[Point]  # the same 4 points in metres
    limit_kmh: float = 50.0
    tolerance_kmh: float = 5.0  # enforcement tolerance, as used by real speed cameras


@dataclass
class ParkingZone:
    name: str
    polygon: list[Point]
    max_dwell_s: float = 60.0


@dataclass
class SignalCfg:
    source: str = "roi"  # roi | auto | schedule | none
    roi: tuple[float, float, float, float] | None = None  # x, y, w, h (normalized)
    # schedule: list of [start_s, end_s, "red"|"green"|"amber"]
    schedule: list[tuple[float, float, str]] = field(default_factory=list)
    smooth_frames: int = 5


@dataclass
class Scene:
    name: str = "camera-1"
    stop_line: StopLine | None = None
    lanes: list[Lane] = field(default_factory=list)
    speed: SpeedCalib | None = None
    parking_zones: list[ParkingZone] = field(default_factory=list)
    signal: SignalCfg = field(default_factory=SignalCfg)
    normalized: bool = True

    def to_pixels(self, w: int, h: int) -> "Scene":
        """Return a copy with every image coordinate scaled to pixels."""
        if not self.normalized:
            return self

        def P(p: Point) -> Point:
            return (float(p[0]) * w, float(p[1]) * h)

        def poly(ps: list[Point]) -> list[Point]:
            return [P(p) for p in ps]

        sl = None
        if self.stop_line:
            s = self.stop_line
            sl = StopLine(P(s.p1), P(s.p2), P(s.approach_point), s.margin_px)
        lanes = [Lane(l.name, poly(l.polygon), l.direction) for l in self.lanes]
        sp = None
        if self.speed:
            sp = SpeedCalib(poly(self.speed.image_points), self.speed.world_points,
                            self.speed.limit_kmh, self.speed.tolerance_kmh)
        zones = [ParkingZone(z.name, poly(z.polygon), z.max_dwell_s) for z in self.parking_zones]
        sig = SignalCfg(self.signal.source, None, list(self.signal.schedule), self.signal.smooth_frames)
        if self.signal.roi:
            x, y, rw, rh = self.signal.roi
            sig.roi = (x * w, y * h, rw * w, rh * h)
        return Scene(self.name, sl, lanes, sp, zones, sig, normalized=False)


@dataclass
class RuntimeCfg:
    model: str = "weights/dfine_s.onnx"  # .onnx (D-FINE, Apache-2.0) or any Ultralytics .pt (AGPL-3.0)
    imgsz: int = 960  # for .pt models; an .onnx file knows its own size
    conf: float = 0.25
    tracker: str | None = None  # ByteTrack settings (YAML); None = the paper's defaults
    device: str = "cpu"
    backend: str = "auto"  # auto | openvino | onnxruntime (.onnx) | pytorch (.pt); auto = OpenVINO when installed
    helmet_model: str | None = None  # custom 2-class model: helmet / no_helmet
    plate_model: str | None = None  # custom 1-class licence-plate detector
    ocr_backend: str = "platenet"  # platenet (weights/plate_ocr.onnx, trained on plates) | easyocr | none
    ocr_model: str = "weights/plate_ocr.onnx"
    plate_region: str = "IN"
    # Sequential evidence test (SPRT) error budget
    sprt_alpha: float = 0.01  # tolerated false-alarm rate per decision
    sprt_beta: float = 0.05  # tolerated miss rate per decision
    preroll_s: float = 3.0
    postroll_s: float = 3.0
    privacy_blur: bool = True
    privacy_sweep: bool = True  # re-search exported frames for people at low confidence, so no face is missed
    second_opinion: bool = False  # ask a local vision-language model about candidates after the run (slow)
    output_dir: str = "runs"
    frame_stride: int = 1  # process every Nth frame (speed/accuracy trade-off)


def _pt(v: Any) -> Point:
    return (float(v[0]), float(v[1]))


def load_scene(path: str | Path) -> Scene:
    d = yaml.safe_load(Path(path).read_text()) or {}
    s = Scene(name=d.get("name", "camera-1"), normalized=d.get("normalized", True))
    if sl := d.get("stop_line"):
        s.stop_line = StopLine(_pt(sl["p1"]), _pt(sl["p2"]), _pt(sl["approach_point"]),
                               float(sl.get("margin_px", 6.0)))
    for l in d.get("lanes", []) or []:
        s.lanes.append(Lane(l["name"], [_pt(p) for p in l["polygon"]], _pt(l["direction"])))
    if sp := d.get("speed"):
        s.speed = SpeedCalib([_pt(p) for p in sp["image_points"]], [_pt(p) for p in sp["world_points"]],
                             float(sp.get("limit_kmh", 50)), float(sp.get("tolerance_kmh", 5)))
    for z in d.get("parking_zones", []) or []:
        s.parking_zones.append(ParkingZone(z["name"], [_pt(p) for p in z["polygon"]],
                                           float(z.get("max_dwell_s", 60))))
    if sg := d.get("signal"):
        s.signal = SignalCfg(sg.get("source", "roi"),
                             tuple(sg["roi"]) if sg.get("roi") else None,
                             [tuple(x) for x in sg.get("schedule", []) or []],
                             int(sg.get("smooth_frames", 5)))
    return s


def load_runtime(path: str | Path | None) -> RuntimeCfg:
    if not path:
        return RuntimeCfg()
    d = yaml.safe_load(Path(path).read_text()) or {}
    known = RuntimeCfg.__dataclass_fields__
    return RuntimeCfg(**{k: v for k, v in d.items() if k in known})


def homography(calib: SpeedCalib) -> np.ndarray:
    import cv2

    src = np.asarray(calib.image_points, dtype=np.float32)
    dst = np.asarray(calib.world_points, dtype=np.float32)
    H, _ = cv2.findHomography(src, dst)
    if H is None:
        raise ValueError("speed calibration points are degenerate")
    return H
