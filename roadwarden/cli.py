"""Command-line entry point: `roadwarden <command> ...`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def cmd_calibrate(a):
    """Draw the scene calibration over the first frame so it can be checked by eye."""
    import cv2

    from .config import load_scene
    from .overlay import draw_scene
    from .video import first_frame

    frame = first_frame(a.source)
    h, w = frame.shape[:2]
    scene = load_scene(a.scene).to_pixels(w, h)
    draw_scene(frame, scene)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"calibration preview ({w}x{h}) -> {out}")


def cmd_track(a):
    from .config import load_runtime, load_scene
    from .pipeline import run

    cfg = load_runtime(a.config)
    if a.model:
        cfg.model = a.model
    if a.stride:
        cfg.frame_stride = a.stride
    stats = run(a.source, load_scene(a.scene), cfg, a.out, write_video=not a.no_video,
                max_frames=a.max_frames)
    print(json.dumps(stats.as_dict(), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="roadwarden")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="render scene calibration on the first frame")
    c.add_argument("--source", required=True)
    c.add_argument("--scene", required=True)
    c.add_argument("--out", default="runs/calibration.jpg")
    c.set_defaults(fn=cmd_calibrate)

    t = sub.add_parser("track", help="detect + track a video and write an annotated copy")
    t.add_argument("--source", required=True)
    t.add_argument("--scene", required=True)
    t.add_argument("--config", default="configs/runtime.yaml")
    t.add_argument("--out", default="runs/track")
    t.add_argument("--model")
    t.add_argument("--stride", type=int)
    t.add_argument("--max-frames", type=int)
    t.add_argument("--no-video", action="store_true")
    t.set_defaults(fn=cmd_track)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
