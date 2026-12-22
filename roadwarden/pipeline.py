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
from .overlay import draw_hud, draw_scene, draw_tracks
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


def run(source: str, scene: Scene, cfg: RuntimeCfg, out_dir: str | Path,
        rules: list | None = None, detector=None, write_video: bool = True,
        max_frames: int | None = None) -> RunStats:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vs = VideoSource(source, stride=cfg.frame_stride)
    sc = scene.to_pixels(vs.w, vs.h)
    H = homography(sc.speed) if sc.speed else None
    if detector is None:
        from .detector import Detector

        detector = Detector(cfg.model, cfg.imgsz, cfg.conf, cfg.tracker, cfg.device)
    store = TrackStore()
    signal = SignalReader(sc.signal)
    rules = rules or []
    writer = H264Writer(out / "annotated.mp4", vs.fps / vs.stride, (vs.w, vs.h)) if write_video else None
    stats = RunStats()
    tlog = (out / "tracks.jsonl").open("w")
    t0 = time.perf_counter()
    try:
        for idx, t, frame in vs:
            dets, lights = detector(frame)
            live = store.update(dets, t)
            sig = signal.update(frame, t, lights)
            ctx = FrameContext(idx, t, frame, (vs.w, vs.h), dets, live, sig, signal.since_t, sc, H)
            flagged = set()
            for rule in rules:
                for v in rule.update(ctx):
                    stats.violations.append(v)
                    flagged.add(v.track_id)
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
                draw_hud(vis, stats.frames / max(time.perf_counter() - t0, 1e-6), len(live), idx)
                writer.write(vis)
            if max_frames and stats.frames >= max_frames:
                break
    finally:
        stats.seconds = time.perf_counter() - t0
        tlog.close()
        if writer:
            writer.close()
    (out / "stats.json").write_text(json.dumps(stats.as_dict(), indent=2))
    return stats
