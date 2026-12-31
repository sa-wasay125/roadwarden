"""Fill runs/demo with simulated cases, to try the control room without any footage.

    python scripts/make_demo_run.py && roadwarden review --runs runs/demo

Drawn vehicles go through the real tracking, rules, evidence and ledger code. The plates are made up
and attached by a stand-in reader: nothing here measures accuracy.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import render_demo_gif as demo

from roadwarden.config import RuntimeCfg
from roadwarden.pipeline import run
from roadwarden.plates import PlateVerdict
from roadwarden.rules import RedLightRule, TripleRidingRule
from roadwarden.sim import H, W, detections
from roadwarden.video import H264Writer

PLATES = {2: ["TS09EA1234", None, "MH12AB4821", "KA05MN7306"], 3: [None, "DL3CAF1207", None, "GJ01KP5519"]}


class DemoPlates:
    """Hands out invented plates, some unread, so both kinds of case show up in the queue."""

    def __init__(self, k: int):
        self.k = k
        self.detector = lambda frame, boxes=None: []

    def update(self, idx, frame, tracks):
        pass

    def verdict(self, tid):
        p = PLATES.get(tid, [None])[self.k % 4]
        return PlateVerdict(p, "read", 9, 8, 0.93) if p else PlateVerdict(None, "unread", 9, 2, 0.41, "frames disagree (0.41)")


def make(out: Path, k: int) -> None:
    ep, rng, bg = demo.episode(None), random.Random(k + 4), demo.background()
    out.mkdir(parents=True, exist_ok=True)
    src = out / f"simulated_junction_{k + 1}.mp4"
    vw = H264Writer(src, demo.FPS, (W, H))
    n = int(demo.DUR * demo.FPS)
    for i in range(n):
        t, img = i / demo.FPS, bg.copy()
        state, since = next((s, t - a) for a, b, s in demo.SIGNAL if a <= t < b)
        demo.cv2.line(img, (416, int(demo.LINE)), (1080, int(demo.LINE)), demo.BGR[state], 5)
        for j, a in enumerate(ep.agents):
            g = a.path(t)
            if g is not None:
                demo.draw_vehicle(img, a, g, demo.CAR_COLORS[(j + k) % 2])
        demo.signal_head(img, state, since)
        demo.cv2.putText(img, "SIMULATED", (24, H - 24), demo.cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 1,
                         demo.cv2.LINE_AA)
        vw.write(img)
    vw.close()
    frame = iter(range(n))
    st = run(str(src), demo.scene(), RuntimeCfg(preroll_s=2, postroll_s=1.5), out, write_video=False,
             rules=[RedLightRule(), TripleRidingRule()], plate_reader=DemoPlates(k),
             detector=lambda img: (detections(ep, next(frame) / demo.FPS, rng), None))
    print(f"{out}: {[(v.type, v.track_id) for v in st.violations]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    for k in range(a.runs):
        d = Path(a.out) / f"junction_{k + 1}"
        if (d / "ledger.jsonl").exists():
            print(f"{d}: already there, skipped")
        else:
            make(d, k)
