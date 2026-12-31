"""Build dataset/: the RoadWarden Junction Benchmark (simulated detections with exact ground truth).

    python scripts/build_dataset.py      # about 2 minutes on 4 cores; the same files every time

Also writes RoadWarden's and the naive baseline's answers, so dataset/score.py reproduces the published numbers.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from ablation import variant  # noqa: E402
from roadwarden.traffic import (CYCLE, FPS, GRACE_S, H, LINE_Y, PARK_LIMIT_S, PERIOD, W, junction_scene,  # noqa: E402
                                make_clip, run_clip, track_clip)

SPLITS = {"dev": range(100, 112), "test": range(2026, 2050)}  # the rules were tuned on seeds 100-123 only
DURATION = 90.0
OUT = ROOT / "dataset"
ANSWERS = {"roadwarden": {}, "naive": {"naive": True}}


def one(job):
    split, seed = job
    clip = make_clip(seed, DURATION)
    name = f"{split}_{seed}"
    dets, ids, last = [], [], {}
    for f, frame in enumerate(clip.frames):
        for d, (agent, cls, box, conf) in enumerate(frame):
            dets.append([name, f, d, cls, *(round(v) for v in box), f"{conf:.2f}"])
            ids.append([name, f, d, agent])
            last.setdefault(agent, []).append((f, d))
    events = [[name, g.type, g.agent, f"{g.t:.2f}", g.vehicle, int(not g.ignore)] for g in clip.truth]
    answers = {}
    if split == "test":
        tracked = track_clip(clip)
        for who, o in ANSWERS.items():
            with variant(o) as (rules, margin):
                found = run_clip(clip, tracked, rules, junction_scene(DURATION, margin))
            rows = []
            for v, agent in found:  # point at the newest box of that vehicle when the decision was made
                f, d = max((x for x in last[agent] if x[0] <= v.frame_idx), default=last[agent][0])
                rows.append([name, v.type, f, d])
            answers[who] = rows
    return split, clip.vehicles, dets, ids, events, answers


def write(path: Path, head, rows):
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    data = text.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, 9, mtime=0) if path.suffix == ".gz" else data)


def main():
    with Pool(4) as p:
        res = p.map(one, [(s, k) for s, r in SPLITS.items() for k in r], chunksize=1)
    info = {}
    for s in SPLITS:
        mine = [r for r in res if r[0] == s]
        cat = lambda i: [x for r in mine for x in r[i]]  # noqa: E731
        write(OUT / s / "detections.csv.gz", ["clip", "frame", "det", "class", "x1", "y1", "x2", "y2", "conf"], cat(2))
        write(OUT / s / "identities.csv.gz", ["clip", "frame", "det", "object"], cat(3))
        write(OUT / s / "events.csv", ["clip", "type", "object", "t", "vehicle", "scored"], cat(4))
        info[s] = {"clips": len(mine), "minutes": len(mine) * DURATION / 60, "vehicles": sum(r[1] for r in mine),
                   "boxes": len(cat(2)), "scored_offences": sum(e[-1] for e in cat(4))}
        if s == "test":
            for who in ANSWERS:
                write(OUT / "answers" / f"{who}.csv", ["clip", "type", "frame", "det"],
                      [x for r in mine for x in r[5][who]])
    sc = junction_scene(DURATION)
    (OUT / "scene.json").write_text(json.dumps({
        "width": W, "height": H, "fps": FPS, "clip_seconds": DURATION,
        "stop_line_y": LINE_Y, "stop_line_x": [sc.stop_line.p1[0], sc.stop_line.p2[0]],
        "traffic_direction": "up the frame (decreasing y)",
        "lane_polygon": sc.lanes[0].polygon, "no_parking_polygon": sc.parking_zones[0].polygon,
        "parking_limit_s": PARK_LIMIT_S, "red_light_grace_s": GRACE_S,
        "signal": {"period_s": PERIOD, "phases": [{"from": a, "to": b, "state": s} for a, b, s in CYCLE]},
        "splits": info}, indent=1) + "\n")
    shutil.copy(ROOT / "scripts/data/edgevision_riders.csv", OUT / "rider_counts.csv")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
