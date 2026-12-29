"""Ablation and error analysis on simulated busy-junction traffic, tracked by the real ByteTrack.

    python scripts/ablation.py          # ~5 min on 4 cores; writes docs/results/ablation.{md,json} + chart

Every variant switches off ONE part of RoadWarden and replays the same clips. The rules were tuned on seeds
100-123; these are seeds 2026 and up. Boxes are simulated, so this measures tracking + decision logic, not
how well the detector sees. Real video is scored by `roadwarden benchmark`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, deque
from contextlib import contextmanager
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import roadwarden.pipeline as pipeline  # noqa: E402
import roadwarden.tracks as tracks  # noqa: E402
from roadwarden.annotations import ClipLabels, Event  # noqa: E402
from roadwarden.evaluate import ClipRun, prf, score_run  # noqa: E402
from roadwarden.geometry import intersection_over_first  # noqa: E402
from roadwarden.rules import ParkingRule, RedLightRule, TripleRidingRule, WrongWayRule  # noqa: E402
from roadwarden.rules import red_light, triple_riding, wrong_way  # noqa: E402
from roadwarden.rules.baseline import baseline_rules  # noqa: E402
from roadwarden.sprt import SPRT  # noqa: E402
from roadwarden.traffic import (FPS, H, W, junction_scene, make_clip, run_clip, score_clip, track_clip,  # noqa: E402
                                tracker_for_sim)

SEED0, DURATION = 2026, 90.0
TYPES = ["red_light", "wrong_way", "triple_riding", "illegal_parking"]


class Vote3of5(SPRT):
    """The usual shortcut: confirmed when 3 of the last 5 frames agree."""

    def update(self, positive, weight=1.0):
        buf = self.__dict__.setdefault("buf", deque(maxlen=5))
        buf.append(positive)
        self.n_obs += 1
        if sum(buf) >= 3:
            self.decided = "confirmed"
        return self.decided


class Unweighted(SPRT):
    def update(self, positive, weight=1.0):
        return super().update(positive, 1.0)


class RawMotion:
    """No filter: position is the last box, speed is the last frame-to-frame step."""

    def __init__(self, x, y, q=0, r=0):
        self.s = np.array([x, y, 0.0, 0.0])

    def step(self, z, dt):
        dt = max(dt, 1e-3)
        self.s = np.array([z[0], z[1], (z[0] - self.s[0]) / dt, (z[1] - self.s[1]) / dt])
        return self.s


def nearby_people(dets):
    """No ownership: everyone overlapping a bike counts as riding it."""
    out = {}
    for b in (d for d in dets if d.cls == "motorcycle"):
        x1, y1, x2, y2 = b.box
        region = (x1 - 0.25 * (x2 - x1), y1 - 1.2 * (y2 - y1), x2 + 0.25 * (x2 - x1), y2)
        out[b.track_id] = [p for p in dets if p.cls == "person" and intersection_over_first(p.box, region) > 0.3]
    return out


# name -> what to switch off
VARIANTS = {
    "Full RoadWarden": {},
    "3-of-5 votes instead of SPRT": {"sprt": Vote3of5},
    "SPRT without confidence weights": {"sprt": Unweighted},
    "No Kalman smoothing": {"kalman": RawMotion},
    "No stop-line margin or depth check": {"margin": 0.0},
    "No red-light grace period": {"grace": 0.0},
    "No median-motion check": {"robust": False},
    "No filter restart after gaps": {"gap_s": None},
    "No filter restart, no median check": {"gap_s": None, "robust": False},
    "No re-linking of new track IDs": {"relink_s": None},
    "One tracker for people and vehicles": {"split": False},
    "No rider ownership": {"riders": nearby_people},
    "No parking hand-over": {"handover": False},
    "RoadWarden before this analysis": {"gap_s": None, "robust": False, "relink_s": None, "split": False},
    "Naive baseline": {"naive": True},
}


@contextmanager
def variant(o):
    """Yield (rules, stop-line margin) with one part replaced."""
    store = lambda: tracks.TrackStore(gap_s=o.get("gap_s", 0.25), relink_s=o.get("relink_s", 2.0))  # noqa: E731
    ps = [mock.patch.object(pipeline, "TrackStore", store)]
    if "kalman" in o:
        ps.append(mock.patch.object(tracks, "Kalman2D", o["kalman"]))
    if "sprt" in o:
        ps += [mock.patch.object(m, "SPRT", o["sprt"]) for m in (red_light, triple_riding, wrong_way)]
    if "riders" in o:
        ps.append(mock.patch.object(triple_riding, "assign_riders", o["riders"]))
    for p in ps:
        p.start()
    try:
        red = {"red_grace_s": o.get("grace", 0.5)}
        if "margin" in o:
            red.update(depth_frac=0.0, stop_rel_speed=0.0)
        park = ParkingRule()
        if not o.get("handover", True):
            park._inherit = lambda *a: None
        rules = baseline_rules() if o.get("naive") else [
            TripleRidingRule(), RedLightRule(**red), WrongWayRule(robust=o.get("robust", True)), park]
        yield rules, o.get("margin", 6.0)
    finally:
        for p in ps:
            p.stop()


def hidden_for(tracked, agent, t):
    """Longest time this vehicle was untracked before t (seconds)."""
    seen = [i for i, f in enumerate(tracked) if i / FPS <= t + 0.1 and any(a == agent for a, _ in f)]
    return max((b - a for a, b in zip(seen, seen[1:])), default=0) / FPS


def cause(err, clip, tracked) -> str:
    kind, typ, agent, t, x = err
    if kind == "duplicate":
        gap = hidden_for(tracked, agent, x.frame_idx / FPS)
        return "same vehicle, new track ID after being hidden for " + ("over 2 s" if gap > 2 else "2 s or less")
    if kind == "false alarm":
        if x.details.get("id_handover"):
            return "a different vehicle parked on the same spot within 15 s"
        if agent <= 0:
            return "phantom box or person track"
        if typ == "triple_riding":
            return "people from a neighbouring vehicle counted as riders"
        return "legal vehicle flagged"
    n = len({d.track_id for f in tracked for a, d in f if a == agent})
    return "vehicle never tracked" if not n else f"tracked under {'several IDs' if n > 1 else 'one ID'}, not confirmed"


def as_labels(clip, tracked, found, roots):
    """The same clip as a person would label it, to check that evaluate.py agrees with the true identities."""
    skip = {(g.type, g.agent) for g in clip.truth if g.ignore}
    ev = [Event(g.type, g.t, (min(1, max(0, g.where[0] / W)), min(1, max(0, g.where[1] / H))), g.vehicle)
          for g in clip.truth if not g.ignore]
    frames = [{"t": i / FPS, "signal": "", "tracks": [{"id": d.track_id, "root": roots.get(d.track_id, d.track_id), "cls": d.cls, "box": d.box} for _, d in f]}
              for i, f in enumerate(tracked)]
    preds = [v.to_dict() for v, a in found if (v.type, a) not in skip]
    lab = ClipLabels(Path("sim"), f"sim{clip.seed}", clip.duration, True, ev)
    return score_run(ClipRun(lab, preds, (W, H), [f["t"] for f in frames], frames))


def one(seed):
    clip = make_clip(seed, DURATION)
    cache, res, errors, agree = {}, {}, [], None
    for name, o in VARIANTS.items():
        sp = o.get("split", True)
        if sp not in cache:
            cache[sp] = track_clip(clip, tracker_for_sim(sp, str(ROOT / "configs/bytetrack_rw.yaml")))
        roots = {}
        with variant(o) as (rules, margin):
            found = run_clip(clip, cache[sp], rules, junction_scene(DURATION, margin), roots)
        sc = score_clip(clip, found)
        res[name] = sc["stats"]
        if not o:
            errors = [(k, typ, cause((k, typ, a, t, x), clip, cache[sp])) for k, typ, a, t, x in sc["errors"]]
            ev = as_labels(clip, cache[sp], found, roots)["stats"]
            agree = [{q: ev.get(t, {}).get(q, 0) for q in ("tp", "fp", "fn")} for t in TYPES], \
                    [{q: sc["stats"].get(t, {}).get(q, 0) for q in ("tp", "fp", "fn")} for t in TYPES]
    return {"seed": seed, "vehicles": clip.vehicles, "res": res, "errors": errors, "agree": agree}


def total(rows, name, typ=None):
    c = Counter({"tp": 0, "fp": 0, "fn": 0})
    for r in rows:
        for t, k in r["res"][name].items():
            if typ in (None, t):
                c.update(k)
    return c


def delta_ci(rows, name, n=2000):
    """95% interval for (variant F1 - full F1), resampling clips; the pairing removes clip-to-clip luck."""
    rng, d = random.Random(0), []
    a = [total([r], name) for r in rows]
    b = [total([r], "Full RoadWarden") for r in rows]
    for _ in range(n):
        idx = rng.choices(range(len(rows)), k=len(rows))
        d.append(prf(sum((a[i] for i in idx), Counter()))["f1"] - prf(sum((b[i] for i in idx), Counter()))["f1"])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=24)
    ap.add_argument("--seed", type=int, default=SEED0)
    ap.add_argument("--dry", action="store_true", help="print only, write nothing")
    a = ap.parse_args()
    t0 = time.time()
    with Pool(4) as pool:
        rows = pool.map(one, range(a.seed, a.seed + a.clips), chunksize=1)
    hours = a.clips * DURATION / 3600
    table = []
    for name in VARIANTS:
        c = total(rows, name)
        table.append({"variant": name, **{k: c[k] for k in ("tp", "fp", "fn")}, **prf(c), "fa_per_hour": c["fp"] / hours,
                      "delta_ci": None if name == "Full RoadWarden" else delta_ci(rows, name),
                      "by_type": {t: dict(total(rows, name, t)) for t in TYPES}})
        r = table[-1]
        print(f"{name:38s} F1 {r['f1']:.3f}  tp {c['tp']:3d} fp {c['fp']:3d} fn {c['fn']:3d}  {r['delta_ci']}")
    errors = Counter(tuple(e) for r in rows for e in r["errors"])
    same = sum(x == y for r in rows for x, y in zip(*r["agree"]))
    out = {"seeds": [a.seed, a.seed + a.clips - 1], "simulated_hours": hours, "vehicles": sum(r["vehicles"] for r in rows),
           "variants": table, "errors": [[*k, n] for k, n in errors.most_common()],
           "scorer_agreement": [same, len(rows) * len(TYPES)]}
    for e in out["errors"]:
        print(e)
    print("scorer agrees with true identities on", out["scorer_agreement"], f"{time.time() - t0:.0f}s")
    if not a.dry:
        d = ROOT / "docs" / "results"
        (d / "ablation.json").write_text(json.dumps(out, indent=1))
        write_md(d / "ablation.md", out)
        plot(ROOT / "docs" / "assets" / "ablation.png", out)


def write_md(path, o):
    full = o["variants"][0]
    n = full["tp"] + full["fn"]
    L = ["# Ablation and error analysis: busy simulated junction\n",
         f"Held-out seeds {o['seeds'][0]}–{o['seeds'][1]} · {o['simulated_hours'] * 60:.0f} minutes · {o['vehicles']:,} "
         f"vehicles · {n} offences. Vehicles queue, follow and hide each other; the real ByteTrack assigns the IDs. "
         "Boxes are simulated, so this measures tracking and decision logic, **not** the detector or real-world "
         "accuracy. It covers four of the six rules; helmets and speed have their own benchmarks.\n",
         "## What each part contributes\n", "One part is switched off at a time; the clips stay the same.\n",
         "| Variant | F1 | Change in F1 (95% CI) | Found | Missed | False alarms |", "|---|---|---|---|---|---|"]
    for r in o["variants"]:
        ch = "–" if r["delta_ci"] is None else \
            f"{r['f1'] - full['f1']:+.3f} ({r['delta_ci'][0]:+.3f} to {r['delta_ci'][1]:+.3f})"
        b = "**" if r is full else ""
        L.append(f"| {b}{r['variant']}{b} | {b}{r['f1']:.3f}{b} | {ch} | {r['tp']} | {r['fn']} | {r['fp']} |")
    L += ["", "If an interval includes 0, this test shows no reliable effect for that part.\n",
          "## Full system by violation\n", "| Violation | Precision | Recall | F1 | Missed | False alarms |", "|---|---|---|---|---|---|"]
    for t in TYPES:
        c = full["by_type"][t]
        m = prf(Counter(c))
        L.append(f"| {t} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {c['fn']} | {c['fp']} |")
    L += ["", "## Every remaining error\n", "| Kind | Violation | Cause | Count |", "|---|---|---|---|"]
    L += [f"| {k} | {t} | {w} | {c} |" for k, t, w, c in o["errors"]] or ["| none | | | |"]
    s = o["scorer_agreement"]
    L += ["", "## Is the scorer itself right?\n",
          f"The real-video scorer (`evaluate.py`) sees only times and positions, never true identities. On these clips it "
          f"gave exactly the same counts as identity-based scoring in **{s[0]} of {s[1]}** clip × violation cells.\n",
          "Reproduce: `python scripts/ablation.py`"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(path, o):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(o["variants"], key=lambda r: r["f1"])
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=160)
    ys = range(len(rows))
    ax.barh(ys, [r["f1"] for r in rows], height=0.55,
            color=["#257de0" if r["variant"] == "Full RoadWarden" else "#b9bec6" for r in rows])
    for y, r in zip(ys, rows):
        ax.text(r["f1"] + 0.008, y, f"{r['f1']:.3f}", va="center", fontsize=9, color="#191919")
    ax.set_yticks(list(ys), [r["variant"] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1, all four violation types", color="#666666")
    ax.set_title("What happens when one part is switched off", loc="left", fontsize=12, fontweight="bold")
    ax.xaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.01, 0.005, f"Simulated busy junction, real tracker, {o['simulated_hours'] * 60:.0f} held-out minutes. "
             "Not real-world accuracy.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    main()
