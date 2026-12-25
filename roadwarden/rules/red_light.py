"""Red-light / stop-line jump.

A violation needs ALL of:
  1. the track was seen on the approach side, beyond a hysteresis margin
     (vehicles already inside the junction when the light turned red are ignored);
  2. its smoothed ground point then moved past the line, beyond the margin,
     within the stop line's extent (not in a neighbouring free-left lane);
  3. the signal was red at the crossing moment, for longer than a grace period
     (the "dilemma zone": no one can stop instantly when amber turns red);
  4. it keeps moving (a vehicle that halts at the line is not a jumper), and
  5. SPRT confirms the vehicle goes clearly past the line, at least
     `depth_frac` of its own height, so a car that creeps over the line, the
     filter overshoot of a car braking hard at the line, or box jitter never fires.
"""
from __future__ import annotations

from ..geometry import projects_onto_segment, signed_distance
from ..sprt import SPRT
from .base import VEHICLES, Rule, Violation


class RedLightRule(Rule):
    name = "red_light"

    def __init__(self, alpha=0.01, beta=0.05, red_grace_s: float = 0.5,
                 amber_is_violation: bool = False, depth_frac: float = 0.3,
                 stop_rel_speed: float = 0.25, max_confirm_s: float = 3.0, classes=VEHICLES):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.red_grace_s = red_grace_s
        self.amber_is_violation = amber_is_violation
        self.depth_frac = depth_frac
        self.stop_rel_speed = stop_rel_speed  # box-heights/s below which a vehicle counts as halted
        self.max_confirm_s = max_confirm_s
        self.classes = set(classes)

    def _approach_dist(self, sl, p) -> float:
        """Positive on the approach side, negative past the line."""
        sgn = 1.0 if signed_distance(sl.p1, sl.p2, sl.approach_point) >= 0 else -1.0
        return sgn * signed_distance(sl.p1, sl.p2, p)

    def update(self, ctx) -> list[Violation]:
        sl = ctx.scene.stop_line
        if sl is None:
            return []
        out = []
        m = sl.margin_px
        for tr in ctx.tracks:
            if tr.stable_cls not in self.classes or tr.id in self.fired:
                continue
            st = self.state.setdefault(tr.id, {"side": None, "sprt": None})
            st["last_t"] = ctx.t
            a = self._approach_dist(sl, tr.pos)
            prev = st["side"]
            side = "approach" if a > m else "past" if a < -m else prev
            on_segment = projects_onto_segment(sl.p1, sl.p2, tr.pos, slack=4 * m)
            if prev == "approach" and side == "past" and on_segment:
                sig = ctx.signal
                red_for = ctx.t - ctx.signal_since
                is_red = sig == "red" and red_for >= self.red_grace_s
                if is_red or (self.amber_is_violation and sig == "amber"):
                    st["sprt"] = SPRT(self.alpha, self.beta)
                    st["cross"] = {"t": ctx.t, "signal": sig, "red_for_s": round(red_for, 2),
                                   "frame": ctx.idx}
            st["side"] = side
            s = st["sprt"]
            if s is not None and s.decided != "confirmed":
                conf = tr.history[-1][4]
                bh = tr.box[3] - tr.box[1]
                # Evidence FOR: clearly past the line. Evidence AGAINST: back behind it.
                # In between (still entering the junction): no evidence either way.
                deep = a < -max(m, self.depth_frac * bh)
                if deep:
                    s.update(True, conf)
                elif a > m:
                    s.update(False, conf)
                # A jumper keeps going. A vehicle that halts at the line (or whose filtered
                # position overshot while braking) and only moves on later, on green, is
                # not a jump: drop the pending crossing.
                moving = (tr.vel[0] ** 2 + tr.vel[1] ** 2) ** 0.5 >= self.stop_rel_speed * bh
                stale = ctx.t - st["cross"]["t"] > self.max_confirm_s
                if s.decided != "confirmed" and ((not deep and not moving) or stale):
                    st["sprt"] = None
                    continue
                if s.decided == "confirmed":
                    self.fired.add(tr.id)
                    c = st["cross"]
                    out.append(Violation("red_light", tr.id, c["t"], ctx.idx, s.confidence,
                                         tr.stable_cls, tr.box,
                                         {"signal": c["signal"], "red_for_s": c["red_for_s"],
                                          "crossing_frame": c["frame"], "frames_to_confirm": s.n_obs,
                                          "depth_past_line_px": round(-a, 1)}))
                elif s.llr <= s.lower:
                    st["sprt"] = None  # rolled back behind the line: discard
        self._gc(ctx.t)
        return out
