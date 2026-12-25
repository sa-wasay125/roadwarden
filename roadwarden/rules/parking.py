"""Illegal parking: a vehicle stationary inside a no-parking zone longer than allowed.

Two real-world problems handled here:
  * Brief movement (a parked car shuffling forward, box jitter) shouldn't reset
    the dwell clock: gaps shorter than `gap_tolerance_s` are bridged.
  * Long dwells often outlive a track ID (a bus passes in front and the tracker
    assigns a new ID). A new track that appears stationary on the same spot
    (ground points within 30% of box height, similar size) within
    `reid_window_s` inherits the previous dwell. Positions are averaged over
    recent frames: one jittered box must not decide the hand-over.
  * Confidence = mean detector confidence x stationary coverage (share of the
    dwell window in which the vehicle was actually observed parked).
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import point_in_polygon
from .base import VEHICLES, Rule, Violation


class ParkingRule(Rule):
    name = "illegal_parking"

    def __init__(self, stationary_rel_speed: float = 0.08, gap_tolerance_s: float = 2.0,
                 reid_window_s: float = 15.0, classes=VEHICLES):
        super().__init__(state_ttl_s=reid_window_s)
        self.stationary_rel_speed = stationary_rel_speed  # box-heights per second
        self.gap_tolerance_s = gap_tolerance_s
        self.reid_window_s = reid_window_s
        self.classes = set(classes)
        self.lost: list[dict] = []  # recently-ended parked tracks for ID hand-over

    @staticmethod
    def _same_spot(box_a, box_b) -> bool:
        ha, hb = box_a[3] - box_a[1], box_b[3] - box_b[1]
        if not (0.75 <= ha / max(hb, 1e-6) <= 1.33):
            return False
        ga = ((box_a[0] + box_a[2]) / 2, box_a[3])
        gb = ((box_b[0] + box_b[2]) / 2, box_b[3])
        return math.dist(ga, gb) <= 0.3 * max(ha, hb)

    @staticmethod
    def _mean_box(tr, n=10):
        return tuple(np.mean([h[3] for h in list(tr.history)[-n:]], axis=0))

    def _inherit(self, tr, t, seen_ids):
        # candidates: parked tracks that ended recently, or vanished this moment
        fresh = [dict(st, _tid=tid) for tid, st in self.state.items()
                 if tid not in seen_ids and tid not in self.fired and st.get("start") is not None]
        best = None
        for L in self.lost + fresh:
            if t - L["last_t"] <= self.reid_window_s and self._same_spot(L["box"], self._mean_box(tr)):
                best = L if best is None or L["start"] < best["start"] else best
        if best:
            if "_tid" in best:
                self.state[best["_tid"]]["start"] = None  # hand over: old track no longer owns it
            else:
                self.lost.remove(best)
            return best["start"], best["zone"]
        return None

    def update(self, ctx) -> list[Violation]:
        zones = ctx.scene.parking_zones
        if not zones:
            return []
        out = []
        seen = set()
        seen_ids = {tr.id for tr in ctx.tracks}
        for tr in ctx.tracks:
            if tr.stable_cls not in self.classes or tr.id in self.fired:
                continue
            seen.add(tr.id)
            zone = next((z for z in zones if point_in_polygon(tr.pos, z.polygon)), None)
            x1, y1, x2, y2 = tr.box
            stationary = math.hypot(*tr.vel) < self.stationary_rel_speed * max(y2 - y1, 1.0)
            st = self.state.get(tr.id)
            if st is None:
                st = {"start": None, "zone": None, "last_ok": None, "confs": []}
                self.state[tr.id] = st
            # try a hand-over during the new track's first second (not just its first frame)
            if zone and stationary and tr.age_s <= 1.0 and not st.get("inherited") \
                    and (inh := self._inherit(tr, ctx.t, seen_ids)) \
                    and (st["start"] is None or inh[0] < st["start"]):
                st["start"], st["zone"] = inh
                st["inherited"] = True
                st["last_ok"] = ctx.t
            st["last_t"] = ctx.t
            st["box"] = self._mean_box(tr)
            if zone and stationary:
                if st["start"] is None or st["zone"] != zone.name:
                    st["start"], st["zone"] = ctx.t, zone.name
                st["last_ok"] = ctx.t
                st["confs"].append(tr.history[-1][4])
            elif st["last_ok"] is not None and ctx.t - st["last_ok"] > self.gap_tolerance_s:
                st["start"] = st["zone"] = st["last_ok"] = None
                st["confs"] = []
            if st["start"] is not None:
                z = next(z for z in zones if z.name == st["zone"])
                dwell = ctx.t - st["start"]
                if dwell >= z.max_dwell_s:
                    self.fired.add(tr.id)
                    confs = st["confs"]
                    fps = len(tr.history) / max(tr.age_s, 1e-6) if tr.age_s > 0 else 25.0
                    observed = len(confs) / max(fps * (ctx.t - st["start"]), 1)
                    coverage = min(1.0, observed) if not st.get("inherited") else 1.0
                    conf = float(np.mean(confs[-250:])) * (0.5 + 0.5 * coverage) if confs else 0.5
                    out.append(Violation("illegal_parking", tr.id, st["start"], ctx.idx,
                                         conf, tr.stable_cls, tr.box,
                                         {"zone": z.name, "dwell_s": round(dwell, 1),
                                          "limit_s": z.max_dwell_s,
                                          "id_handover": bool(st.get("inherited"))}))
        # remember parked tracks that just disappeared, for ID hand-over
        for tid, st in list(self.state.items()):
            # only after a real absence: a single missed detection must not reset the clock
            if tid not in seen and st.get("start") is not None and tid not in self.fired \
                    and ctx.t - st["last_t"] > self.gap_tolerance_s:
                self.lost.append({"start": st["start"], "zone": st["zone"], "box": st["box"],
                                  "last_t": st["last_t"]})
                st["start"] = None
        self.lost = [L for L in self.lost if ctx.t - L["last_t"] <= self.reid_window_s]
        self._gc(ctx.t)
        return out
