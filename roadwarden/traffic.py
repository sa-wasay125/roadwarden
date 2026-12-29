"""Busy-junction simulator: minutes of dense, interacting traffic with ground truth.

`sim.py` tests one situation at a time with perfect track IDs. Here vehicles queue, follow each other and
hide each other, and detections carry NO identity: a real tracker has to assign it, so ID switches, class
flips and missed riders happen for the same reasons they do on video. Still simulated: it says nothing about
how well the detector sees real vehicles.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .config import Lane, ParkingZone, Scene, SignalCfg, StopLine
from .tracks import Detection

W, H, FPS = 1280, 720, 25
LINE_Y = 400.0
LANES_X = (330.0, 470.0, 610.0, 750.0, 890.0)
WRONG_X = 235.0  # wrong-way riders hug the edge of the road
CYCLE = ((0, 18, "green"), (18, 21, "amber"), (21, 45, "red"))  # repeats every 45 s
PERIOD = 45.0
SIZE = {"car": (92, 72), "motorcycle": (44, 64), "bus": (118, 190), "truck": (108, 150)}
CONFUSED = {"car": "truck", "truck": "bus", "bus": "truck", "motorcycle": "bicycle"}
GRACE_S, PARK_LIMIT_S = 0.5, 20.0


def signal_at(t: float) -> tuple[str, float]:
    p = t % PERIOD
    a, _, s = next(c for c in CYCLE if c[0] <= p < c[1])
    return s, p - a


def junction_scene(duration: float, margin_px: float = 6.0) -> Scene:
    sched = [(k * PERIOD + a, k * PERIOD + b, s) for k in range(int(duration // PERIOD) + 2) for a, b, s in CYCLE]
    return Scene(name="busy-junction",
                 stop_line=StopLine((180, LINE_Y), (990, LINE_Y), (600, 650), margin_px),
                 lanes=[Lane("northbound", [(180, 0), (990, 0), (990, H), (180, H)], (0, -1))],
                 parking_zones=[ParkingZone("kerb", [(1060, 60), (1275, 60), (1275, 715), (1060, 715)], PARK_LIMIT_S)],
                 signal=SignalCfg(source="schedule", schedule=sched, smooth_frames=1), normalized=False)


@dataclass
class Truth:
    type: str
    agent: int
    t: float
    where: tuple[float, float]
    vehicle: str
    ignore: bool = False  # borderline by law or by definition: counts neither for nor against


@dataclass
class TrafficClip:
    seed: int
    duration: float
    frames: list[list[tuple[int, str, tuple, float]]]  # per frame: (agent, detected class, box, confidence)
    truth: list[Truth] = field(default_factory=list)
    vehicles: int = 0


@dataclass
class _Veh:
    id: int
    cls: str
    x: float
    y: float
    v: float
    vmax: float
    riders: int = 0
    jumper: bool = False
    stop_off: float = 0.0  # where this driver halts relative to the line (+ = before it)
    creep: bool = False
    dir: int = -1  # -1 = with traffic (up the frame), +1 = against it
    until: float | None = None  # parked until
    born: float = 0.0
    crossed: bool = False
    line: tuple[float, str, float] | None = None  # (time, signal, seconds since it changed) at the stop line
    base_conf: float = 0.8
    hidden: float = 0.0  # correlated missed detections: remaining seconds


def _spawn(rng: random.Random, vid: int, x: float, t: float) -> _Veh:
    cls = rng.choices(["car", "motorcycle", "bus", "truck"], [0.42, 0.42, 0.08, 0.08])[0]
    v = rng.uniform(110, 210)
    ve = _Veh(vid, cls, x + rng.uniform(-10, 10), H + SIZE[cls][1], v, v, born=t, base_conf=rng.uniform(0.6, 0.9))
    if cls == "motorcycle":
        ve.riders = rng.choices([1, 2, 3], [0.55, 0.33, 0.12])[0]
    ve.jumper, ve.creep = rng.random() < 0.15, rng.random() < 0.10
    ve.stop_off = rng.uniform(-2, 14)
    return ve


def make_clip(seed: int, duration: float = 90.0, sigma: float = 3.0, miss: float = 0.05) -> TrafficClip:
    rng = random.Random(seed)
    clip = TrafficClip(seed, duration, [])
    dt, nid, live = 1 / FPS, 1, []
    next_spawn = {x: rng.uniform(0, 3) for x in LANES_X}
    next_wrong, next_park = rng.uniform(5, 40), rng.uniform(1, 6)
    for i in range(int(duration * FPS)):
        t = i * dt
        sig, since = signal_at(t)
        for x in LANES_X:
            last_y = max((v.y for v in live if v.dir < 0 and v.until is None and abs(v.x - x) < 40), default=0)
            if t >= next_spawn[x] and last_y < H - 20:
                live.append(_spawn(rng, nid, x, t))
                nid += 1
                next_spawn[x] = t + rng.uniform(2.5, 8)
        if t >= next_wrong:
            v = _spawn(rng, nid, WRONG_X, t)
            v.cls, v.riders, v.dir, v.y = rng.choice(["motorcycle", "motorcycle", "car"]), 0, 1, -5.0
            v.riders = rng.choice([1, 2]) if v.cls == "motorcycle" else 0
            live.append(v)
            clip.truth.append(Truth("wrong_way", v.id, t + 1.0, (v.x, v.y + v.v - 30), v.cls))
            nid += 1
            next_wrong = t + rng.uniform(25, 60)
        if t >= next_park:
            y = rng.uniform(200, 690)
            cls = rng.choice(["car", "car", "truck"])
            if all(abs(v.y - y) > 110 for v in live if v.until is not None):
                stay = rng.choice([rng.uniform(4, 15), rng.uniform(24, 45)])
                live.append(_Veh(nid, cls, rng.uniform(1130, 1200), y, 0, 0, until=t + stay, born=t,
                                 base_conf=rng.uniform(0.6, 0.9)))
                seen = min(t + stay, duration) - t
                if seen > PARK_LIMIT_S - 1:
                    clip.truth.append(Truth("illegal_parking", nid, t, (live[-1].x, y - 30), cls,
                                            ignore=seen < PARK_LIMIT_S + 2))
                nid += 1
            next_park = t + rng.uniform(6, 16)
        _drive(live, sig, since, t, dt, clip)
        live = [v for v in live if (v.y > -40 if v.dir < 0 else v.y < H + 200)
                and (v.until is None or t < v.until)]
        clip.frames.append(_observe(live, rng, sigma, miss, dt))
    clip.vehicles = nid - 1
    for g in clip.truth:  # an offence in the last moments of a clip is not visible long enough to judge
        g.ignore |= g.t > duration - 3
    return clip


def _drive(live, sig, since, t, dt, clip):
    """Follow the vehicle ahead, stop for red unless a jumper, and note every offence as it happens."""
    for v in sorted((v for v in live if v.until is None), key=lambda v: v.y):
        if v.dir > 0:
            v.y += v.v * dt
            continue
        ahead = [o for o in live if o is not v and o.until is None and o.dir < 0 and o.y < v.y and abs(o.x - v.x) < 60]
        gap = min((v.y - SIZE[o.cls][1] * 0.45 - 30 - o.y for o in ahead), default=1e9)
        stop_gap = 1e9
        dist = v.y - (LINE_Y + v.stop_off)
        halt = sig == "red" and not v.jumper or sig == "amber" and dist > v.v ** 2 / (2 * 160)
        if halt and not v.crossed:
            stop_gap = dist + (16 if v.creep and sig == "red" and since > 8 else 0)
        room = max(0.0, min(gap, stop_gap))
        want = min(v.vmax, (2 * 150 * room) ** 0.5)
        v.v += max(-260 * dt, min(90 * dt, want - v.v))
        if room <= 0.5:
            v.v = 0.0
        y0, v.y = v.y, v.y - v.v * dt
        # a creeping car noses over the line but never enters the junction: crossed = clearly past it
        if y0 >= LINE_Y > v.y:
            v.line = (t, sig, since)
        if not v.crossed and v.y < LINE_Y - 0.3 * SIZE[v.cls][1]:
            v.crossed = True
            tl, s, on = v.line or (t, sig, since)
            # inside the grace period is legal; within 0.2 s of its end is a coin toss, so it isn't scored.
            # Neither is a driver who waited over the line on red and then drove on.
            if s == "red" and on > GRACE_S - 0.2:
                clip.truth.append(Truth("red_light", v.id, tl, (v.x, LINE_Y - 20), v.cls,
                                        ignore=on < GRACE_S + 0.2 or t - tl > 2))
        if v.riders == 3 and y0 >= H + 40 > v.y:
            clip.truth.append(Truth("triple_riding", v.id, t, (v.x, min(H - 5, v.y - 30)), v.cls))


def _observe(live, rng, sigma, miss, dt):
    """What a detector would report: noisy boxes, hidden vehicles missing, some wrong classes, no identities."""
    objs = []  # (agent, class, box, confidence, depth)
    for v in live:
        w, h = SIZE[v.cls]
        objs.append((v.id, v.cls, (v.x - w / 2, v.y - h, v.x + w / 2, v.y), v.base_conf, v.y, v))
        for k, dx in enumerate({0: (), 1: (0,), 2: (-5, 6), 3: (-11, 0, 11)}[v.riders]):
            objs.append((-(v.id * 10 + k), "person", (v.x + dx - 14, v.y - 94, v.x + dx + 14, v.y - 12),
                         v.base_conf - 0.05, v.y, v))
    out = []
    for aid, cls, (x1, y1, x2, y2), conf, depth, v in objs:
        if y2 < 4 or y1 > H - 8:
            continue
        cover = 0.0  # largest share hidden by one vehicle nearer the camera
        for _, c2, b, _, d2, v2 in objs:
            if v2 is not v and d2 > depth and c2 != "person":
                iw, ih = min(x2, b[2]) - max(x1, b[0]), min(y2, b[3]) - max(y1, b[1])
                if iw > 0 and ih > 0:
                    cover = max(cover, iw * ih / ((x2 - x1) * (y2 - y1)))
        if aid == v.id:  # bursts of missed detections, 0.2-0.8 s
            v.hidden = v.hidden - dt if v.hidden > 0 else rng.uniform(0.2, 0.8) if rng.random() < miss * 0.08 else 0.0
        if cover > 0.7 or v.hidden > 0 or rng.random() < miss * (2.5 if cls == "person" else 1):
            continue
        s = sigma * (4 if rng.random() < 0.03 else 1) * (1 + cover)
        name = CONFUSED.get(cls, cls) if rng.random() < 0.04 else cls
        box = (x1 + rng.gauss(0, s), y1 + rng.gauss(0, s), x2 + rng.gauss(0, s), min(H, y2 + rng.gauss(0, s)))
        out.append((aid, name, box, min(0.97, max(0.12, conf * (1 - 0.6 * cover) + rng.gauss(0, 0.08)))))
    if rng.random() < 0.01:  # phantom detection
        x, y = rng.uniform(100, 1180), rng.uniform(100, 700)
        out.append((0, rng.choice(["car", "person", "motorcycle"]), (x, y - 60, x + 50, y), rng.uniform(0.25, 0.5)))
    return out


def tracker_for_sim(split: bool = True, cfg_path: str = "configs/bytetrack_rw.yaml"):
    """The tracker used on video, fed with simulated boxes. Needs the `vision` extra."""
    from .detector import GroupTracker

    trk = GroupTracker(cfg_path, split)

    def step(dets):
        """[(agent, class, box, conf)] -> [(agent, Detection with a tracker ID)]"""
        return [(dets[i][0], d) for i, d in trk([(n, b, c) for _, n, b, c in dets], (H, W))]
    return step


def track_clip(clip: TrafficClip, tracker=None) -> list[list[tuple[int, Detection]]]:
    tracker = tracker or tracker_for_sim()
    return [tracker(f) for f in clip.frames]


def run_clip(clip: TrafficClip, tracked, rules, scene: Scene | None = None, roots: dict | None = None):
    """Run the real rules. Returns [(violation, agent)], agent = who that track really was at that moment.
    `roots`, if given, is filled with {track ID: first ID of the same vehicle}."""
    from .pipeline import Engine

    eng = Engine(scene or junction_scene(clip.duration), rules, (W, H))
    found = []
    last: dict[int, int] = {}
    for i, fr in enumerate(tracked):
        last.update({d.track_id: a for a, d in fr})
        ctx, new = eng.step(i, i / FPS, None, [d for _, d in fr])
        if roots is not None:
            roots.update({tr.id: tr.root for tr in ctx.tracks})
        for v in new:
            found.append((v, last.get(v.track_id, 0)))
    return found


def score_clip(clip: TrafficClip, found) -> dict:
    """Exact scoring by true identity. {type: {tp, fp, fn}} plus the individual errors."""
    st: dict[str, dict[str, int]] = {}
    errors, hit = [], set()
    truth = {(g.type, g.agent): g for g in clip.truth}
    for v, agent in found:
        g = truth.get((v.type, agent))
        s = st.setdefault(v.type, {"tp": 0, "fp": 0, "fn": 0})
        if g is None or (v.type, agent) in hit and not g.ignore:
            s["fp"] += 1
            errors.append(("false alarm" if g is None else "duplicate", v.type, agent, v.t, v))
        elif not g.ignore:
            s["tp"] += 1
        hit.add((v.type, agent))
    for k, g in truth.items():
        if not g.ignore and k not in hit:
            st.setdefault(g.type, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1
            errors.append(("missed", g.type, g.agent, g.t, g))
    return {"stats": st, "errors": errors}
