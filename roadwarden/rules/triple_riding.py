"""Triple riding: more than `max_riders` people owned by one motorcycle.

Riders are assigned with one-owner association (see association.py), so a
pedestrian beside the bike or a rider of an adjacent bike is not counted. Tiny,
distant bikes give no evidence at all (rider counts there are unreliable);
the decision waits until the bike is close enough.
"""
from __future__ import annotations

from ..association import assign_riders
from ..sprt import SPRT
from .base import Rule, Violation


class TripleRidingRule(Rule):
    name = "triple_riding"

    def __init__(self, alpha=0.01, beta=0.05, max_riders: int = 2, min_bike_h_px: float = 40.0):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.max_riders = max_riders
        self.min_bike_h_px = min_bike_h_px

    def update(self, ctx) -> list[Violation]:
        out = []
        riders = assign_riders(ctx.dets)
        tracks = {tr.id: tr for tr in ctx.tracks}
        for d in ctx.dets:
            if d.cls != "motorcycle" or d.track_id in self.fired:
                continue
            tr = tracks.get(d.track_id)
            if tr is None or tr.stable_cls != "motorcycle":
                continue
            st = self.state.setdefault(d.track_id, {"sprt": SPRT(self.alpha, self.beta, 0.8, 0.1),
                                                    "max_n": 0, "rider_ids": set()})
            st["last_t"] = ctx.t
            if d.box[3] - d.box[1] < self.min_bike_h_px:
                continue
            rs = riders.get(d.track_id, [])
            n = len(rs)
            st["max_n"] = max(st["max_n"], n)
            st["rider_ids"].update(r.track_id for r in rs)
            w = min([d.conf] + [r.conf for r in rs]) if rs else d.conf
            s = st["sprt"]
            s.update(n > self.max_riders, w)
            if s.decided == "confirmed":
                self.fired.add(d.track_id)
                out.append(Violation("triple_riding", d.track_id, ctx.t, ctx.idx, s.confidence,
                                     "motorcycle", d.box,
                                     {"riders": n, "max_riders_seen": st["max_n"],
                                      "rider_track_ids": sorted(st["rider_ids"]),
                                      "frames_to_confirm": s.n_obs}))
        self._gc(ctx.t)
        return out
