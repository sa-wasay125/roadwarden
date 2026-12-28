"""Synthetic traffic simulator with ground truth.

Purpose: test rule *logic* under realistic detector noise before real labelled
footage exists, and run controlled ablations (ours vs. naive baseline) where the
only difference is the decision logic. It produces detections, not pixels, so
it says nothing about detector accuracy. That is measured on real video.

Noise model (per frame, per object):
  * Gaussian box-corner jitter (sigma px; default 3 px @ 1280x720)
  * occasional large jitter bursts (partial occlusion), 3% of frames, 4x sigma
  * missed detections (dropout), default 5%
  * confidence jitter around a per-object base
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .config import Lane, ParkingZone, Scene, SignalCfg, StopLine
from .pipeline import Engine
from .tracks import Detection

W, H = 1280, 720
LINE_Y = 400.0
SIGNAL = [(0, 10, "green"), (10, 13, "amber"), (13, 40, "red"), (40, 200, "green")]
RED_ON, RED_OFF = 13.0, 40.0


def sim_scene(margin_px: float = 6.0) -> Scene:
    return Scene(
        name="sim-junction",
        stop_line=StopLine((200, LINE_Y), (1080, LINE_Y), (640, 650), margin_px),
        lanes=[Lane("northbound", [(200, 0), (1080, 0), (1080, H), (200, H)], (0, -1))],
        parking_zones=[ParkingZone("kerb-east", [(1100, 80), (1275, 80), (1275, 700), (1100, 700)], 20.0)],
        signal=SignalCfg(source="schedule", schedule=SIGNAL, smooth_frames=1),
        normalized=False,
    )


def path(*wps: tuple[float, float, float]) -> Callable[[float], tuple[float, float] | None]:
    """Piecewise-linear ground-point path through (t, x, y) waypoints; None outside."""
    wps = sorted(wps)

    def f(t):
        if t < wps[0][0] or t > wps[-1][0]:
            return None
        for (t0, x0, y0), (t1, x1, y1) in zip(wps, wps[1:]):
            if t0 <= t <= t1:
                a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                return (x0 + a * (x1 - x0), y0 + a * (y1 - y0))
        return wps[-1][1:]

    return f


@dataclass
class Agent:
    id: int
    cls: str
    w: float
    h: float
    path: Callable
    conf: float = 0.8
    offset: tuple[float, float] = (0.0, 0.0)  # for riders: offset from a parent path
    size_fn: Callable | None = None  # t -> (w, h) for perspective scaling


@dataclass
class Episode:
    name: str
    agents: list[Agent]
    duration: float
    gt: list[tuple[str, set[int]]] = field(default_factory=list)  # (type, acceptable track ids)
    meta: dict = field(default_factory=dict)  # e.g. {"no_helmet": {ids}} for the simulated classifier


# ---------------- scenario generators ----------------
def _drive_up(rng, t_cross, x=None, speed=None):
    """Car driving up the frame that crosses the stop line at t_cross."""
    v = speed or rng.uniform(120, 260)
    x = x or rng.uniform(320, 960)
    y0, y1 = H + 10, -40
    return path((t_cross - (y0 - LINE_Y) / v, x, y0), (t_cross + (LINE_Y - y1) / v, x, y1))


def ep_red_jump(rng, i):
    t = rng.uniform(RED_ON + 1.0, RED_OFF - 2.0)
    return Episode("red_jump", [Agent(1, "car", 90, 70, _drive_up(rng, t))], t + 6,
                   [("red_light", {1})])


def ep_stop_at_red(rng, i):
    # stops with its bumper AT the line: between 2 px past and 12 px before (inside the noise band)
    v, x = rng.uniform(120, 220), rng.uniform(320, 960)
    stop_y = LINE_Y + rng.uniform(-2, 12)
    t_stop = rng.uniform(RED_ON + 2, RED_ON + 8)
    brake = rng.uniform(1.0, 2.5)  # seconds of braking (realistic, not an instant stop)
    d_brake = v * brake / 2  # distance covered while decelerating linearly to 0
    y_brake = stop_y + d_brake
    t_brake = t_stop - brake
    t0 = t_brake - (H + 10 - y_brake) / v
    go = RED_OFF + rng.uniform(0.5, 2.0)
    wps = [(t0, x, H + 10), (t_brake, x, y_brake)]
    for k in range(1, 6):  # piecewise approximation of constant deceleration
        tau = brake * k / 5
        wps.append((t_brake + tau, x, y_brake - (v * tau - v * tau * tau / (2 * brake))))
    wps += [(go, x, stop_y), (go + 1.5, x, stop_y - v * 0.75), (go + 1.5 + (stop_y - v * 0.75 + 40) / v, x, -40)]
    p = path(*wps)
    return Episode("stop_at_red", [Agent(1, "car", 90, 70, p)], go + 4)


def ep_green_cross(rng, i):
    t = rng.uniform(2, 9.5)
    return Episode("green_cross", [Agent(1, "car", 90, 70, _drive_up(rng, t))], t + 6)


def ep_dilemma(rng, i):
    # crosses on amber or within 0.3 s of red onset: legally not a jump
    t = rng.uniform(10.5, RED_ON + 0.3)
    return Episode("dilemma_zone", [Agent(1, "car", 90, 70, _drive_up(rng, t, speed=rng.uniform(200, 280)))],
                   t + 6)


def ep_wrong_way(rng, i):
    v, x = rng.uniform(100, 220), rng.uniform(320, 960)
    t0 = rng.uniform(1, 5)
    p = path((t0, x, -10), (t0 + (H + 50) / v, x, H + 40))
    return Episode("wrong_way", [Agent(1, "car", 90, 70, p)], t0 + (H + 50) / v + 1, [("wrong_way", {1})])


def ep_cross_traffic(rng, i):
    v, y = rng.uniform(150, 300), rng.uniform(150, 380)
    t0 = rng.uniform(1, 30)
    p = path((t0, -60, y), (t0 + (W + 120) / v, W + 60, y))
    return Episode("cross_traffic", [Agent(1, "car", 90, 70, p)], t0 + (W + 120) / v + 1)


def _bike_with_riders(rng, n_riders, t_cross, start_id=1):
    bp = _drive_up(rng, t_cross, speed=rng.uniform(100, 200))
    bike = Agent(start_id, "motorcycle", 44, 64, bp, conf=rng.uniform(0.6, 0.9))
    agents = [bike]
    offsets = [-11, 0, 11][:n_riders] if n_riders == 3 else [-5, 6][:n_riders]
    for k, dx in enumerate(offsets):
        def rp(t, dx=dx):
            g = bp(t)
            return None if g is None else (g[0] + dx, g[1] - 12)
        agents.append(Agent(start_id + 10 + k, "person", 28, 82, rp, conf=rng.uniform(0.55, 0.9)))
    return agents


def ep_triple(rng, i):
    t = rng.uniform(2, 9)  # on green: only triple riding is at stake
    return Episode("triple_riding", _bike_with_riders(rng, 3, t), t + 6, [("triple_riding", {1})])


def ep_double_with_pedestrian(rng, i):
    t = rng.uniform(2, 9)
    agents = _bike_with_riders(rng, 2, t)
    bp = agents[0].path
    side = rng.choice([-1, 1])

    def walker(tt):  # walks alongside, just outside the bike's width
        g = bp(tt)
        return None if g is None else (g[0] + side * 48, g[1] + rng.uniform(-3, 3))
    agents.append(Agent(30, "person", 30, 120, walker, conf=0.8))
    return Episode("double_plus_pedestrian", agents, t + 6)


def ep_parked(rng, i):
    x, y = rng.uniform(1150, 1230), rng.uniform(250, 650)
    dwell = rng.uniform(26, 40)
    t0 = rng.uniform(1, 3)
    switch = rng.random() < 0.5  # half the cases: tracker ID switch mid-dwell (occlusion)
    if switch:
        ts = t0 + rng.uniform(6, 12)
        a1 = Agent(1, "car", 70, 90, path((t0, x, y), (ts, x, y)))
        a2 = Agent(2, "car", 70, 90, path((ts + 1.0, x, y), (t0 + dwell, x, y)))
        return Episode("parked_id_switch", [a1, a2], t0 + dwell + 1, [("illegal_parking", {1, 2})])
    return Episode("parked", [Agent(1, "car", 70, 90, path((t0, x, y), (t0 + dwell, x, y)))],
                   t0 + dwell + 1, [("illegal_parking", {1})])


def ep_brief_stop(rng, i):
    x, y = rng.uniform(1150, 1230), rng.uniform(250, 650)
    t0, d = rng.uniform(1, 3), rng.uniform(5, 15)
    return Episode("brief_stop", [Agent(1, "car", 70, 90, path((t0, x, y), (t0 + d, x, y)))], t0 + d + 1)


SCENARIOS = {
    "red_jump": ep_red_jump, "stop_at_red": ep_stop_at_red, "green_cross": ep_green_cross,
    "dilemma_zone": ep_dilemma, "wrong_way": ep_wrong_way, "cross_traffic": ep_cross_traffic,
    "triple_riding": ep_triple, "double_plus_pedestrian": ep_double_with_pedestrian,
    "parked": ep_parked, "brief_stop": ep_brief_stop,
}


# ---------------- rendering & running ----------------
def detections(ep: Episode, t: float, rng: random.Random, sigma=3.0, dropout=0.05) -> list[Detection]:
    out = []
    for a in ep.agents:
        g = a.path(t)
        if g is None or rng.random() < dropout:
            continue
        s = sigma * (4.0 if rng.random() < 0.03 else 1.0)
        gx, gy = g
        w, h = a.size_fn(t) if a.size_fn else (a.w, a.h)
        box = (gx - w / 2 + rng.gauss(0, s), gy - h + rng.gauss(0, s),
               gx + w / 2 + rng.gauss(0, s), gy + rng.gauss(0, s))
        if box[2] < 0 or box[0] > W or box[3] < 0 or box[1] > H:
            continue
        conf = min(0.99, max(0.26, a.conf + rng.gauss(0, 0.08)))
        out.append(Detection(a.id, a.cls, box, conf))
    return out


def run_episode(ep: Episode, rules: list, fps=25.0, seed=0, sigma=3.0, dropout=0.05, scene=None):
    rng = random.Random(seed)
    for r in rules:  # simulated models need the episode's ground truth
        if hasattr(getattr(r, "classifier", None), "set_episode"):
            r.classifier.set_episode(ep, seed)
    eng = Engine(scene or sim_scene(), rules, (W, H))
    found = []
    n = int(ep.duration * fps)
    for i in range(n):
        t = i / fps
        _, v = eng.step(i, t, None, detections(ep, t, rng, sigma, dropout))
        found.extend(v)
    return found


def score(episodes_and_preds) -> dict:
    """Per-type TP/FP/FN. A prediction is a TP if its type matches a GT event and its
    track id is one of that event's acceptable ids (each GT matched at most once)."""
    stats: dict[str, dict[str, int]] = {}

    def S(k):
        return stats.setdefault(k, {"tp": 0, "fp": 0, "fn": 0})

    for ep, preds in episodes_and_preds:
        unmatched = list(ep.gt)
        for p in preds:
            hit = next((g for g in unmatched if g[0] == p.type and p.track_id in g[1]), None)
            if hit:
                unmatched.remove(hit)
                S(p.type)["tp"] += 1
            else:
                S(p.type)["fp"] += 1
        for g in unmatched:
            S(g[0])["fn"] += 1
    for k, s in stats.items():
        p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 1.0
        r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 1.0
        s.update(precision=round(p, 4), recall=round(r, 4),
                 f1=round(2 * p * r / (p + r), 4) if p + r else 0.0)
    return stats


def make_episodes(n_per: int = 30, seed: int = 0, only: list[str] | None = None) -> list[tuple[Episode, int]]:
    rng = random.Random(seed)
    eps = []
    for name, gen in SCENARIOS.items():
        if only and name not in only:
            continue
        for i in range(n_per):
            eps.append((gen(rng, i), rng.randrange(1 << 30)))
    return eps


# ---------------- helmets ----------------
def _riders(rng, n, no_helmet: list[bool], kind="motorcycle", start_id=1):
    t = rng.uniform(2, 9)  # crosses on green: only the helmet rule is at stake
    agents = _bike_with_riders(rng, n, t, start_id)
    agents[0].cls = kind
    scale = rng.uniform(0.75, 1.35)  # rider size varies with distance (head ~18-33 px)
    for a in agents[1:]:
        a.w, a.h = a.w * scale, a.h * scale
    lacking = {agents[1 + k].id for k, nh in enumerate(no_helmet) if nh}
    return t, agents, lacking


def ep_no_helmet_driver(rng, i):
    t, ag, lack = _riders(rng, 1, [True])
    return Episode("no_helmet_driver", ag, t + 6, [("no_helmet", {x}) for x in lack], {"no_helmet": lack})


def ep_no_helmet_pillion(rng, i):
    t, ag, lack = _riders(rng, 2, [False, True])
    return Episode("no_helmet_pillion", ag, t + 6, [("no_helmet", {x}) for x in lack], {"no_helmet": lack})


def ep_no_helmet_both(rng, i):
    t, ag, lack = _riders(rng, 2, [True, True])
    return Episode("no_helmet_both", ag, t + 6, [("no_helmet", {x}) for x in lack], {"no_helmet": lack})


def ep_helmets_on(rng, i):
    t, ag, lack = _riders(rng, 2, [False, False])
    return Episode("helmets_on", ag, t + 6, [], {"no_helmet": lack})


def ep_pedestrian_no_helmet(rng, i):
    t, ag, lack = _riders(rng, 1, [False])
    bp, side = ag[0].path, rng.choice([-1, 1])

    def walker(tt):
        g = bp(tt)
        return None if g is None else (g[0] + side * 48, g[1] + rng.uniform(-3, 3))
    ag.append(Agent(30, "person", 30, 120, walker, conf=0.8))
    return Episode("pedestrian_no_helmet", ag, t + 6, [], {"no_helmet": lack | {30}})


def ep_bicycle_no_helmet(rng, i):  # no helmet law for bicycles
    t, ag, lack = _riders(rng, 1, [True], kind="bicycle")
    return Episode("bicycle_no_helmet", ag, t + 6, [], {"no_helmet": lack})


HELMET_SCENARIOS = {
    "no_helmet_driver": ep_no_helmet_driver, "no_helmet_pillion": ep_no_helmet_pillion,
    "no_helmet_both": ep_no_helmet_both, "helmets_on": ep_helmets_on,
    "pedestrian_no_helmet": ep_pedestrian_no_helmet, "bicycle_no_helmet": ep_bicycle_no_helmet,
}


def make_helmet_episodes(n_per: int = 30, seed: int = 0) -> list[tuple[Episode, int]]:
    rng = random.Random(seed)
    return [(gen(rng, i), rng.randrange(1 << 30)) for gen in HELMET_SCENARIOS.values() for i in range(n_per)]


class SimHelmetClassifier:
    """Stand-in for the helmet classifier with realistic, *correlated* errors.

    logit(P(no_helmet)) = truth_sign * m_rider + e_t
      m_rider ~ N(mu, 0.9) per rider: some riders are consistently hard (a dark cap,
                a scarf), which a per-frame-independent noise model would hide
      e_t     AR(1), rho 0.7, sd 1.2: motion blur / occlusion lasts several frames
    mu is set so the per-frame accuracy equals `acc`. Small heads get weaker evidence;
    heads under min_head_px return None (not judged), like the real classifier.
    """

    def __init__(self, acc: float = 0.85, min_head_px: float = 16.0):
        self.acc, self.min_head_px = acc, min_head_px
        self.mu = self._mu_for(acc)
        self.truth: set[int] = set()

    @staticmethod
    def _mu_for(acc: float) -> float:
        from statistics import NormalDist

        # P(correct) = P(m + e > 0), m ~ N(mu, .9), e ~ N(0, 1.2)  =>  mu = z_acc * sqrt(.81 + 1.44)
        return NormalDist().inv_cdf(acc) * (0.81 + 1.44) ** 0.5

    def set_episode(self, ep: Episode, seed: int):
        self.truth = set(ep.meta.get("no_helmet", set()))
        self.rng = random.Random(seed ^ 0x5EED)
        self.m: dict[int, float] = {}
        self.e: dict[int, float] = {}

    def __call__(self, frame, riders):
        import math

        from .helmet import head_box

        out = []
        for r in riders:
            hb = head_box(r.box)
            size = hb[2] - hb[0]
            if size < self.min_head_px:
                out.append(None)
                continue
            m = self.m.setdefault(r.track_id, self.rng.gauss(self.mu, 0.9))
            e = 0.7 * self.e.get(r.track_id, self.rng.gauss(0, 1.2)) + self.rng.gauss(0, 1.2 * (1 - 0.49) ** 0.5)
            self.e[r.track_id] = e
            sharp = min(1.0, 0.6 + 0.4 * (size - self.min_head_px) / 14)  # small heads: weaker signal
            z = (1 if r.track_id in self.truth else -1) * m * sharp + e
            out.append(1 / (1 + math.exp(-z)))
        return out


# ---------------- perspective road for speed tests ----------------
# World: x across the road (0..14 m), y along it (0 m = nearest calibration line).
SPEED_WORLD = [(0.0, 0.0), (14.0, 0.0), (14.0, 60.0), (0.0, 60.0)]
SPEED_IMAGE = [(260.0, 700.0), (1020.0, 700.0), (700.0, 230.0), (580.0, 230.0)]
SPEED_LIMIT, SPEED_TOL = 50.0, 5.0


def _H(img_pts, world_pts):
    import cv2
    import numpy as np

    return cv2.findHomography(np.float32(img_pts), np.float32(world_pts))[0]


def speed_scene(click_err_px: float = 0.0, rng: random.Random | None = None) -> Scene:
    """Scene whose calibration is what an operator clicked: true points + click error."""
    from .config import SpeedCalib

    rng = rng or random.Random(0)
    clicked = [(x + rng.gauss(0, click_err_px), y + rng.gauss(0, click_err_px)) for x, y in SPEED_IMAGE]
    return Scene(name="sim-highway", speed=SpeedCalib(clicked, SPEED_WORLD, SPEED_LIMIT, SPEED_TOL),
                 signal=SignalCfg(source="none"), normalized=False)


def speed_episode(rng: random.Random, true_kmh: float) -> Episode:
    """A car driving away from the camera at a constant true speed in a random lane."""
    import numpy as np

    from .geometry import apply_homography

    Hinv = np.linalg.inv(_H(SPEED_IMAGE, SPEED_WORLD))
    lane_x = rng.choice([1.75, 5.25, 8.75, 12.25])
    v = true_kmh / 3.6
    y0, y1 = -3.0, 75.0
    t0 = rng.uniform(0.2, 1.0)
    T = (y1 - y0) / v

    def world(t):
        return None if not (t0 <= t <= t0 + T) else (lane_x + rng.gauss(0, 0.0), y0 + v * (t - t0))

    def img(t):
        w = world(t)
        return None if w is None else apply_homography(Hinv, w)

    def size(t):
        w = world(t)
        a = apply_homography(Hinv, (w[0] - 0.9, w[1]))
        b = apply_homography(Hinv, (w[0] + 0.9, w[1]))
        width = abs(b[0] - a[0])
        return width, 0.85 * width

    gt = [("overspeed", {1})] if true_kmh >= SPEED_LIMIT + SPEED_TOL + 10 else []
    name = "speeding" if gt else ("legal" if true_kmh <= SPEED_LIMIT else "grey_zone")
    return Episode(name, [Agent(1, "car", 0, 0, img, conf=rng.uniform(0.6, 0.9), size_fn=size)], t0 + T + 0.5, gt)
