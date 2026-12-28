"""Frame loop: detect -> track -> smooth -> signal -> rules -> overlay -> outputs.

Day 1 wires detection, tracking, smoothing, signal state and overlays. Violation
rules plug in through the `rules` list (Day 2+): each rule has
`update(ctx) -> list[Violation]`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import RuntimeCfg, Scene, homography
from .overlay import draw_hud, draw_scene, draw_tracks, draw_violations
from .signal import SignalReader
from .tracks import Detection, Track, TrackStore
from .video import H264Writer, VideoSource


@dataclass
class FrameContext:
    idx: int
    t: float
    frame: object
    size: tuple[int, int]
    dets: list[Detection]
    tracks: list[Track]
    signal: str
    signal_since: float
    scene: Scene
    H: object = None
    extras: dict = field(default_factory=dict)


@dataclass
class RunStats:
    frames: int = 0
    seconds: float = 0.0
    unique_tracks: set = field(default_factory=set)
    violations: list = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0

    def as_dict(self) -> dict:
        return {"frames": self.frames, "processing_s": round(self.seconds, 2),
                "fps": round(self.fps, 2), "unique_tracks": len(self.unique_tracks),
                "violations": len(self.violations)}


class Engine:
    """Per-frame core shared by the video pipeline and the simulator:
    tracks -> smoothing -> signal -> rules. `scene` must already be in pixels."""

    def __init__(self, scene: Scene, rules: list | None = None, size=(0, 0)):
        self.scene = scene
        self.H = homography(scene.speed) if scene.speed else None
        self.store = TrackStore()
        self.signal = SignalReader(scene.signal)
        self.rules = rules or []
        self.size = size

    def step(self, idx: int, t: float, frame, dets: list[Detection], lights=None):
        live = self.store.update(dets, t)
        sig = self.signal.update(frame, t, lights)
        ctx = FrameContext(idx, t, frame, self.size, dets, live, sig, self.signal.since_t,
                           self.scene, self.H)
        found = []
        for rule in self.rules:
            found.extend(rule.update(ctx))
        return ctx, found


def run(source: str, scene: Scene, cfg: RuntimeCfg, out_dir: str | Path,
        rules: list | None = None, detector=None, write_video: bool = True,
        max_frames: int | None = None, plate_reader=None) -> RunStats:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vs = VideoSource(source, stride=cfg.frame_stride)
    sc = scene.to_pixels(vs.w, vs.h)
    if detector is None:
        from .detector import Detector

        detector = Detector(cfg.model, cfg.imgsz, cfg.conf, cfg.tracker, cfg.device)
    engine = Engine(sc, rules, (vs.w, vs.h))
    vlog = (out / "violations.jsonl").open("w")
    writer = H264Writer(out / "annotated.mp4", vs.fps / vs.stride, (vs.w, vs.h)) if write_video else None
    stats = RunStats()
    tlog = (out / "tracks.jsonl").open("w")
    flagged: set[int] = set()  # tracks stay highlighted for the rest of the clip
    t0 = time.perf_counter()
    try:
        for idx, t, frame in vs:
            dets, lights = detector(frame)
            ctx, found = engine.step(idx, t, frame, dets, lights)
            live, sig = ctx.tracks, ctx.signal
            if plate_reader is not None:
                plate_reader.update(idx, frame, live)
            for v in found:
                stats.violations.append(v)
                vlog.write(json.dumps(v.to_dict()) + "\n")
            flagged |= {v.track_id for v in found}
            stats.frames += 1
            stats.unique_tracks.update(tr.id for tr in live)
            tlog.write(json.dumps({"f": idx, "t": round(t, 3), "signal": sig, "tracks": [
                {"id": tr.id, "cls": tr.stable_cls, "box": [round(v, 1) for v in tr.box],
                 "pos": [round(v, 1) for v in tr.pos], "vel": [round(v, 1) for v in tr.vel]}
                for tr in live]}) + "\n")
            if writer:
                vis = frame.copy()
                draw_scene(vis, sc, sig)
                draw_tracks(vis, live, flagged)
                draw_violations(vis, stats.violations, live)
                draw_hud(vis, stats.frames / max(time.perf_counter() - t0, 1e-6), len(live), idx)
                writer.write(vis)
            if max_frames and stats.frames >= max_frames:
                break
    finally:
        stats.seconds = time.perf_counter() - t0
        tlog.close()
        vlog.close()
        if writer:
            writer.close()
    if plate_reader is not None:  # plates are decided once all frames of a vehicle are in
        for v in stats.violations:
            pv = plate_reader.verdict(v.details.get("bike_track_id", v.track_id))
            v.details.update(plate=pv.plate, plate_status=pv.status, plate_reads=pv.n_reads,
                             plate_agreement=round(pv.agreement, 3), plate_reason=pv.reason)
        with (out / "violations.jsonl").open("w") as f:
            f.writelines(json.dumps(v.to_dict()) + "\n" for v in stats.violations)
    (out / "stats.json").write_text(json.dumps(stats.as_dict(), indent=2))
    return stats
