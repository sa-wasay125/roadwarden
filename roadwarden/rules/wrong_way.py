"""Wrong-way driving: smoothed motion opposite to the lane's expected direction.

Observations are only taken while the vehicle is clearly moving (relative to its
own size, so it works near and far from the camera) and the track has existed
long enough for the Kalman velocity to converge. Evidence against the driver also needs the
median motion over many short time steps to agree, so a box that jumps once (ID swap in a
queue, re-detection after occlusion) is not "movement". A stationary or turning vehicle
contributes no evidence or negative evidence; it is never flagged on noise.
"""
from __future__ import annotations

import math

from ..geometry import cosine, point_in_polygon
from ..sprt import SPRT
from .base import VEHICLES, Rule, Violation


class WrongWayRule(Rule):
    name = "wrong_way"

    def __init__(self, alpha=0.01, beta=0.05, cos_thresh: float = -0.5,
                 min_rel_speed: float = 0.6, min_age_s: float = 0.4, classes=VEHICLES,
                 robust: bool = True):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.cos_thresh = cos_thresh  # cos < -0.5  <=> more than 120 deg against traffic
        self.min_rel_speed = min_rel_speed  # box-heights per second
        self.min_age_s = min_age_s
        self.classes = set(classes)
        self.robust = robust  # the median motion must agree with the Kalman velocity (see Track.motion)

    def update(self, ctx) -> list[Violation]:
        if not ctx.scene.lanes:
            return []
        out = []
        for tr in ctx.tracks:
            if tr.stable_cls not in self.classes or tr.id in self.fired:
                continue
            st = self.state.setdefault(tr.id, {"sprt": SPRT(self.alpha, self.beta, 0.9, 0.1),
                                               "min_cos": 1.0})
            st["last_t"] = ctx.t
            if tr.age_s < self.min_age_s:
                continue
            lane = next((l for l in ctx.scene.lanes if point_in_polygon(tr.pos, l.polygon)), None)
            if lane is None:
                continue
            x1, y1, x2, y2 = tr.box
            speed = math.hypot(*tr.vel)
            if speed < self.min_rel_speed * max(y2 - y1, 1.0):
                continue
            c = cosine(tr.vel, lane.direction)
            if self.robust and c < self.cos_thresh:  # about to count against the driver: double-check
                mv = tr.motion()
                if mv is None or cosine(mv, lane.direction) >= self.cos_thresh \
                        or math.hypot(*mv) < 0.5 * self.min_rel_speed * max(y2 - y1, 1.0):
                    continue
            st["min_cos"] = min(st["min_cos"], c)
            s = st["sprt"]
            s.update(c < self.cos_thresh, tr.history[-1][4])
            if s.decided == "confirmed":
                self.fired.add(tr.id)
                out.append(Violation("wrong_way", tr.id, ctx.t, ctx.idx, s.confidence, tr.stable_cls,
                                     tr.box, {"lane": lane.name, "cos": round(c, 3),
                                              "speed_px_s": round(speed, 1),
                                              "frames_to_confirm": s.n_obs}))
        self._gc(ctx.t)
        return out
