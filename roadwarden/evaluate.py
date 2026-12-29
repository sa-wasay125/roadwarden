"""Event-level scoring of pipeline runs against hand-labelled clips.

One label = one offence by one vehicle. A prediction counts only if it has the right type, at the right time,
on the right vehicle: the predicted track must be at the labelled point at the labelled moment. Each label can
be matched once, so flagging the same vehicle twice costs a false alarm.

Clips marked `complete: false` count for recall only: an unmatched prediction there may be a real offence that
nobody labelled. Confidence intervals resample whole clips, because events in one clip are not independent.
"""
from __future__ import annotations

import json
import math
import random
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .annotations import ClipLabels, Event

# Allowed (prediction time - label time) in seconds. A crossing is a moment. The other offences last a while and
# may be confirmed long after they start, which is fine as long as it is the labelled vehicle.
# Parking is matched on the whole parked period, see _cost.
WINDOW = {"red_light": (-2.0, 2.0), "illegal_parking": (-15.0, 15.0)}
LASTING = (-3.0, 30.0)
NO_POINT = (-3.0, 5.0)  # label without `where`: only time can tell vehicles apart, so be strict
MAX_DIST = 0.5  # labelled point may be this far outside the vehicle's box (in box diagonals)


@dataclass
class ClipRun:
    """What the system produced for one clip."""
    labels: ClipLabels
    preds: list[dict]
    size: tuple[int, int]
    times: list[float] = field(default_factory=list)
    frames: list[dict] = field(default_factory=list)  # tracks.jsonl rows
    rules: list[str] | None = None
    speeds: dict[int, dict] = field(default_factory=dict)

    def __post_init__(self):
        # a vehicle whose track ID changed is still the same vehicle (see TrackStore)
        self.roots = {tr["id"]: tr["root"] for f in self.frames for tr in f["tracks"] if "root" in tr}

    def near(self, t: float, tol: float = 0.5) -> list[dict]:
        """Frames within `tol` of t, closest first."""
        i, j = bisect_left(self.times, t - tol), bisect_left(self.times, t + tol + 1e-9)
        return sorted(self.frames[i:j], key=lambda f: abs(f["t"] - t))


def load_run(labels: ClipLabels, run_dir: str | Path) -> ClipRun:
    d = Path(run_dir)
    rows = [json.loads(x) for x in (d / "tracks.jsonl").read_text().splitlines() if x]
    stats = json.loads((d / "stats.json").read_text())
    preds = [json.loads(x) for x in (d / "violations.jsonl").read_text().splitlines() if x]
    speeds = {int(k): v for k, v in stats.get("speeds", {}).items()}
    return ClipRun(labels, preds, tuple(stats["size"]), [r["t"] for r in rows], rows, stats.get("rules"), speeds)


def _dist(p, box) -> float:
    """Distance from a point to a box, in box diagonals (0 = inside)."""
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - p[0], 0, p[0] - x2), max(y1 - p[1], 0, p[1] - y2)) / max(math.hypot(x2 - x1, y2 - y1), 1)


def _cost(run: ClipRun, e: Event, p: dict) -> float | None:
    """How badly a prediction fits a label; None = not the same event."""
    if p["type"] != e.type:
        return None
    lo, hi = WINDOW.get(e.type, LASTING) if e.where else NO_POINT if e.type != "red_light" else WINDOW["red_light"]
    a, b = e.window or (e.t, e.t)
    if e.type == "illegal_parking" and e.where:
        a -= p.get("details", {}).get("dwell_s", 0.0)
    if not a + lo <= p["t"] <= b + hi:
        return None
    late = abs(p["t"] - e.t) / 100
    if not e.where:
        return 1 + late
    pt = (e.where[0] * run.size[0], e.where[1] * run.size[1])
    if e.type == "illegal_parking":  # it doesn't move, so its box is valid at any time (even after an ID switch)
        d = _dist(pt, p["box"])
        return d + late if d <= MAX_DIST else None
    ids = {run.roots.get(i, i) for i in (p["track_id"], p.get("details", {}).get("bike_track_id")) if i is not None}
    for f in run.near(e.t):
        ds = [_dist(pt, tr["box"]) for tr in f["tracks"] if tr.get("root", tr["id"]) in ids]
        if ds:
            return min(ds) + late if min(ds) <= MAX_DIST else None
    # the track did not exist yet at the labelled moment: trust its box only if it was flagged right then
    d = _dist(pt, p["box"])
    return 0.5 + d + late if abs(p["t"] - e.t) <= 1.5 and d <= MAX_DIST else None


def _why_missed(run: ClipRun, e: Event) -> str:
    if run.rules is not None and e.type not in run.rules:
        return "rule off: the scene file has no calibration for it, or its model is missing"
    if not e.where:
        return "no `where` in the label: cannot diagnose"
    pt = (e.where[0] * run.size[0], e.where[1] * run.size[1])
    here = [(f, tr) for f in run.near(e.t) for tr in f["tracks"] if _dist(pt, tr["box"]) <= 0.25]
    two = e.type in ("triple_riding", "no_helmet")
    want = [(f, tr) for f, tr in here if (tr["cls"] == "motorcycle" if two else tr["cls"] not in ("person", "bicycle"))]
    if not here:
        return "vehicle not detected"
    if not want:
        return "vehicle seen as " + Counter(tr["cls"] for _, tr in here).most_common(1)[0][0]
    if e.type == "red_light" and want[0][0]["signal"] != "red":
        return f"signal read as {want[0][0]['signal']}"
    tid = want[0][1]["id"]
    ts = [f["t"] for f in run.frames if any(tr["id"] == tid for tr in f["tracks"])]
    if ts[-1] - ts[0] < 1.0:
        return "track too short (lost or re-numbered)"
    return "vehicle tracked, but the rule did not confirm"


def score_run(run: ClipRun) -> dict:
    """Match one clip. Returns per-type counts, plate and speed results, and every individual error."""
    from scipy.optimize import linear_sum_assignment

    evs = [e for e in run.labels.events if e.type != "speed_reference"]
    C = np.full((len(evs), len(run.preds)), 1e6)
    for i, e in enumerate(evs):
        for j, p in enumerate(run.preds):
            c = _cost(run, e, p)
            if c is not None:
                C[i, j] = c
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(C)) if C[i, j] < 1e5] if C.size else []
    hit_e, hit_p = {i for i, _ in pairs}, {j for _, j in pairs}
    st: dict[str, Counter] = {}
    errors, plates = [], Counter()
    for i, j in pairs:
        st.setdefault(evs[i].type, Counter())["tp"] += 1
        if evs[i].plate:
            got = run.preds[j].get("details", {}).get("plate")
            plates["unread" if not got else "correct" if got == evs[i].plate else "wrong"] += 1
    for i, e in enumerate(evs):
        if i not in hit_e:
            st.setdefault(e.type, Counter())["fn"] += 1
            errors.append({"clip": run.labels.clip, "kind": "missed", "type": e.type, "t": e.t,
                           "why": _why_missed(run, e)})
    for j, p in enumerate(run.preds):
        if j in hit_p:
            continue
        dup = any(C[i, j] < 1e5 for i in hit_e)
        why = "same offence flagged twice" if dup else "no such offence labelled there"
        other = [e.type for e in evs if e.type != p["type"] and _cost(run, Event(p["type"], e.t, e.where), p) is not None]
        if not dup and other:
            why = f"that vehicle is labelled {other[0]}"
        if run.labels.complete:
            st.setdefault(p["type"], Counter())["fp"] += 1
        else:
            st.setdefault(p["type"], Counter())["unknown"] += 1
            why = "not labelled, but the clip is marked incomplete"
        errors.append({"clip": run.labels.clip, "kind": "false alarm" if run.labels.complete else "unknown",
                       "type": p["type"], "t": p["t"], "why": why})
    # precision may only use matches from complete clips, or it would be flattered
    for c in st.values():
        c["tp_complete"] = c["tp"] if run.labels.complete else 0
    return {"clip": run.labels.clip, "stats": st, "errors": errors, "plates": plates, "speed": _speed(run),
            "hours": run.labels.duration_s / 3600 if run.labels.complete else 0.0,
            "conditions": run.labels.conditions}


def _speed(run: ClipRun) -> list[dict]:
    out = []
    for e in run.labels.events:
        if e.type != "speed_reference":
            continue
        row = {"clip": run.labels.clip, "t": e.t, "true": e.speed_gps_kmh, "kmh": None, "ci95": None}
        if e.where:
            pt = (e.where[0] * run.size[0], e.where[1] * run.size[1])
            for f in run.near(e.t):
                c = [(d, tr["id"]) for tr in f["tracks"] if tr["id"] in run.speeds
                     and (d := _dist(pt, tr["box"])) <= MAX_DIST]
                if c:
                    row.update({k: run.speeds[min(c)[1]][k] for k in ("kmh", "ci95")})
                    break
        out.append(row)
    return out


def prf(c) -> dict:
    """Precision, recall, F1. None = undefined (nothing to divide by), never a flattering 1.0."""
    tp, fp, fn, tpc = c["tp"], c["fp"], c["fn"], c.get("tp_complete", c["tp"])
    p = tpc / (tpc + fp) if tpc + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = None if p is None or r is None else 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def _pool(scored, typ=None) -> Counter:
    c = Counter()
    for s in scored:
        for t, k in s["stats"].items():
            if typ in (None, t):
                c.update(k)
    return c


def bootstrap(scored: list[dict], typ=None, n: int = 1000, seed: int = 0) -> dict:
    """95% intervals from resampling clips; None with fewer than 5 clips, where they would mean nothing."""
    if len(scored) < 5:
        return {k: None for k in ("precision", "recall", "f1")}
    rng, vals = random.Random(seed), {"precision": [], "recall": [], "f1": []}
    per = [_pool([s], typ) for s in scored]
    for _ in range(n):
        c = Counter()
        for x in rng.choices(per, k=len(per)):
            c.update(x)
        for k, v in prf(c).items():
            if v is not None:
                vals[k].append(v)
    return {k: [float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) >= n / 2 else None
            for k, v in vals.items()}


def summarize(scored: list[dict]) -> dict:
    hours = sum(s["hours"] for s in scored)

    def row(sub, typ=None):
        c = _pool(sub, typ)
        return {**{k: c[k] for k in ("tp", "fp", "fn", "unknown")}, **prf(c), "ci": bootstrap(sub, typ)}

    types = sorted({t for s in scored for t in s["stats"]})
    cond = {}
    for key in ("time_of_day", "weather", "crowd"):
        for val in sorted({s["conditions"].get(key) for s in scored} - {None}):
            sub = [s for s in scored if s["conditions"].get(key) == val]
            cond[f"{key}: {val}"] = {**row(sub), "clips": len(sub)}
    plates = sum((s["plates"] for s in scored), Counter())
    sp = [x for s in scored for x in s["speed"]]
    got = [x for x in sp if x["kmh"] is not None]
    err = [x["kmh"] - x["true"] for x in got]
    all_row = row(scored)
    return {"clips": len(scored), "complete_hours": hours, "all": all_row,
            "false_alarms_per_hour": all_row["fp"] / hours if hours else None,
            "by_type": {t: row(scored, t) for t in types}, "by_condition": cond,
            "plates": {k: plates[k] for k in ("correct", "wrong", "unread")},
            "speed": {"passes": len(sp), "measured": len(got),
                      "mae_kmh": float(np.mean(np.abs(err))) if err else None,
                      "bias_kmh": float(np.mean(err)) if err else None,
                      "ci_covers": sum(x["ci95"][0] <= x["true"] <= x["ci95"][1] for x in got)},
            "errors": [e for s in scored for e in s["errors"]]}


def _f(v) -> str:
    return "–" if v is None else f"{v:.3f}"


def _ci(v) -> str:
    return "–" if v is None else f"{v[0]:.2f}–{v[1]:.2f}"


def report(s: dict, title: str = "Real-video benchmark") -> str:
    head = "| {} | Labelled | Found | Missed | False alarms | Precision | Recall | F1 | F1 95% CI |\n|---|---|---|---|---|---|---|---|---|"

    def line(name, r):
        return (f"| {name} | {r['tp'] + r['fn']} | {r['tp']} | {r['fn']} | {r['fp']} | {_f(r['precision'])} | "
                f"{_f(r['recall'])} | {_f(r['f1'])} | {_ci(r['ci']['f1'])} |")

    fa = "–" if s["false_alarms_per_hour"] is None else f"{s['false_alarms_per_hour']:.1f}"
    L = [f"# {title}\n", f"{s['clips']} clips · {s['complete_hours']:.2f} hours fully labelled · "
         f"**{fa} false alarms per hour**\n"]
    if s["clips"] < 5:
        L.append("> Too few clips for confidence intervals. Treat these numbers as a first look.\n")
    L += [head.format("Violation")] + [line(t, r) for t, r in s["by_type"].items()] + [line("**all**", s["all"]), ""]
    if s["by_condition"]:
        L += ["## By condition\n", head.format("Condition")]
        L += [line(f"{k} ({r['clips']} clips)", r) for k, r in s["by_condition"].items()] + [""]
    if n := sum(s["plates"].values()):
        p = s["plates"]
        L += [f"## Plates\n\nOn {n} found offences with a labelled plate: **{p['correct']} correct, {p['wrong']} wrong, "
              f"{p['unread']} left unread**.\n"]
    if s["speed"]["passes"]:
        v = s["speed"]
        L += ["## Speed against GPS\n"]
        L += [f"{v['measured']} of {v['passes']} passes measured. Mean absolute error **{v['mae_kmh']:.1f} km/h**, bias "
              f"{v['bias_kmh']:+.1f} km/h. The 95% interval contained the GPS speed in {v['ci_covers']} of "
              f"{v['measured']}.\n" if v["measured"] else f"None of the {v['passes']} passes could be measured.\n"]
    if s["errors"]:
        L += ["## Errors by cause\n", "| Kind | Violation | Cause | Count |", "|---|---|---|---|"]
        for (k, t, w), n in Counter((e["kind"], e["type"], e["why"]) for e in s["errors"]).most_common():
            L.append(f"| {k} | {t} | {w} | {n} |")
        L += ["", "## Every error\n", "| Clip | Time (s) | Kind | Violation | Cause |", "|---|---|---|---|---|"]
        L += [f"| {e['clip']} | {e['t']:.1f} | {e['kind']} | {e['type']} | {e['why']} |" for e in s["errors"]]
    return "\n".join(L) + "\n"
