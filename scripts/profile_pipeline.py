"""Where does CPU time go? Times each pipeline stage on a clip.

    python scripts/profile_pipeline.py --source data/samples/car-detection.mp4 --frames 300

Stages are timed by wrapping the real objects, so the numbers are the pipeline's own. Run twice
and use the second numbers if the first included model downloads.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T: dict[str, float] = defaultdict(float)
N: dict[str, int] = defaultdict(int)


def timed(name, fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] += time.perf_counter() - t0
            N[name] += 1
    return wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "data/samples/car-detection.mp4"))
    ap.add_argument("--scene", default=str(ROOT / "configs/scene_sample.yaml"))
    ap.add_argument("--config", default=str(ROOT / "configs/runtime.yaml"))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--video", action="store_true", help="also write annotated.mp4")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. imgsz=640 frame_stride=2")
    a = ap.parse_args()

    import yaml

    from roadwarden import pipeline
    from roadwarden.config import load_runtime, load_scene
    from roadwarden.detector import Detector
    from roadwarden.evidence import EvidenceRecorder
    from roadwarden.helmet import HelmetClassifier
    from roadwarden.rules import default_rules

    cfg = load_runtime(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(cfg, k, yaml.safe_load(v))
    Detector.__call__ = timed("detect + track", Detector.__call__)
    HelmetClassifier.__call__ = timed("helmet classifier", HelmetClassifier.__call__)
    EvidenceRecorder.push = timed("evidence buffer", EvidenceRecorder.push)
    pipeline.Engine.step = timed("engine (rules incl. helmet)", pipeline.Engine.step)
    for n in ("draw_scene", "draw_tracks", "draw_violations", "draw_hud"):
        setattr(pipeline, n, timed("overlay", getattr(pipeline, n)))
    pipeline.H264Writer.write = timed("video encode", pipeline.H264Writer.write)
    helmet = HelmetClassifier(cfg.helmet_model, device=cfg.device, backend=cfg.backend) if cfg.helmet_model else None
    plates = None
    if cfg.plate_model:
        from roadwarden.plates import PlateDetector, PlateNet, PlateReader

        PlateReader.update = timed("plate read (detect + OCR)", PlateReader.update)
        plates = PlateReader(PlateDetector(cfg.plate_model, device=cfg.device, backend=cfg.backend), PlateNet(cfg.ocr_model, cfg.backend))
    scene = load_scene(a.scene)
    t0 = time.perf_counter()
    st = pipeline.run(a.source, scene, cfg, ROOT / "runs/profile", plate_reader=plates, write_video=a.video,
                      max_frames=a.frames, rules=default_rules(scene, cfg.sprt_alpha, cfg.sprt_beta, helmet))
    wall = time.perf_counter() - t0
    frames = st.frames
    rows = sorted(T.items(), key=lambda kv: -kv[1])
    print(f"{frames} frames, loop {st.seconds:.1f}s = {st.fps:.1f} fps (wall incl. evidence finish {wall:.1f}s)")
    for k, v in rows:
        print(f"  {k:30s} {1000 * v / frames:7.1f} ms/frame   ({N[k]} calls)")
    out = {"frames": frames, "fps": round(st.fps, 2), "ms_per_frame": {k: round(1000 * v / frames, 2) for k, v in rows},
           "overrides": a.set}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
