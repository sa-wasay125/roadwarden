"""Naive baseline rules, for ablation only.

These mirror the common approach in student/hackathon systems: raw detector
boxes (no smoothing), no hysteresis, "3 of the last 5 frames" voting, no grace
period, no rider ownership, no ID hand-over. Same thresholds as ours where they
exist, so a comparison isolates the decision logic.
"""
from __future__ import annotations

from collections import deque

from ..geometry import cosine, intersection_over_first, point_in_polygon, signed_distance
from .base import VEHICLES, Rule, Violation


def _vote(buf: deque, k=3) -> bool:
    return sum(buf) >= k


class NaiveRedLight(Rule):
    name = "red_light"

    def update(self, ctx):
        sl = ctx.scene.stop_line
        out = []
        sgn = 1.0 if signed_distance(sl.p1, sl.p2, sl.approach_point) >= 0 else -1.0
        for d in ctx.dets:
            if d.cls not in VEHICLES or d.track_id in self.fired:
                continue
            st = self.state.setdefault(d.track_id, {"prev": None, "buf": None, "t": None})
            st["last_t"] = ctx.t
            a = sgn * signed_distance(sl.p1, sl.p2, d.ground)
            if st["prev"] is not None and st["prev"] > 0 >= a and ctx.signal == "red":
                st["buf"], st["t"] = deque(maxlen=5), ctx.t
            st["prev"] = a
            if st["buf"] is not None:
                st["buf"].append(a <= 0)
                if _vote(st["buf"]):
                    self.fired.add(d.track_id)
                    out.append(Violation("red_light", d.track_id, st["t"], ctx.idx, d.conf, d.cls, d.box))
        self._gc(ctx.t)
        return out


class NaiveWrongWay(Rule):
    name = "wrong_way"

    def update(self, ctx):
        out = []
        for d in ctx.dets:
            if d.cls not in VEHICLES or d.track_id in self.fired:
                continue
            st = self.state.setdefault(d.track_id, {"prev": None, "pt": None, "buf": deque(maxlen=5)})
            g = d.ground
            lane = next((l for l in ctx.scene.lanes if point_in_polygon(g, l.polygon)), None)
            if st["prev"] is not None and lane:
                mv = (g[0] - st["prev"][0], g[1] - st["prev"][1])
                dt = max(ctx.t - st["pt"], 1e-3)
                # same moving threshold as ours: 0.6 box-heights per second
                if (mv[0] ** 2 + mv[1] ** 2) ** 0.5 / dt >= 0.6 * (d.box[3] - d.box[1]):
                    st["buf"].append(cosine(mv, lane.direction) < -0.5)
                    if _vote(st["buf"]):
                        self.fired.add(d.track_id)
                        out.append(Violation("wrong_way", d.track_id, ctx.t, ctx.idx, d.conf, d.cls, d.box))
            st["prev"], st["pt"], st["last_t"] = g, ctx.t, ctx.t
        self._gc(ctx.t)
        return out


class NaiveTripleRiding(Rule):
    name = "triple_riding"

    def update(self, ctx):
        out = []
        people = [d for d in ctx.dets if d.cls == "person"]
        for b in ctx.dets:
            if b.cls != "motorcycle" or b.track_id in self.fired:
                continue
            st = self.state.setdefault(b.track_id, {"buf": deque(maxlen=5)})
            st["last_t"] = ctx.t
            x1, y1, x2, y2 = b.box
            region = (x1 - 0.25 * (x2 - x1), y1 - 1.2 * (y2 - y1), x2 + 0.25 * (x2 - x1), y2)
            n = sum(intersection_over_first(p.box, region) > 0.3 for p in people)
            st["buf"].append(n > 2)
            if _vote(st["buf"]):
                self.fired.add(b.track_id)
                out.append(Violation("triple_riding", b.track_id, ctx.t, ctx.idx, b.conf, b.cls, b.box))
        self._gc(ctx.t)
        return out


class NaiveParking(Rule):
    name = "illegal_parking"

    def update(self, ctx):
        out = []
        for d in ctx.dets:
            if d.cls not in VEHICLES or d.track_id in self.fired:
                continue
            st = self.state.setdefault(d.track_id, {"prev": None, "start": None})
            st["last_t"] = ctx.t
            g = d.ground
            zone = next((z for z in ctx.scene.parking_zones if point_in_polygon(g, z.polygon)), None)
            # "moved" = more than 10% of box height between frames (tolerates ordinary jitter)
            moved = st["prev"] is not None and \
                abs(g[0] - st["prev"][0]) + abs(g[1] - st["prev"][1]) > 0.1 * (d.box[3] - d.box[1])
            if zone and not moved:
                st["start"] = ctx.t if st["start"] is None else st["start"]
                if ctx.t - st["start"] >= zone.max_dwell_s:
                    self.fired.add(d.track_id)
                    out.append(Violation("illegal_parking", d.track_id, st["start"], ctx.idx, d.conf,
                                         d.cls, d.box))
            else:
                st["start"] = None
            st["prev"] = g
        self._gc(ctx.t)
        return out


class NaiveNoHelmet(Rule):
    """Any person overlapping any two-wheeler; fires on 3 of the last 5 frames with P(no_helmet) > 0.5."""
    name = "no_helmet"

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def update(self, ctx):
        bikes = [d for d in ctx.dets if d.cls in ("motorcycle", "bicycle")]
        people = [d for d in ctx.dets if d.cls == "person" and d.track_id not in self.fired
                  and any(intersection_over_first(d.box, b.box) > 0.1 for b in bikes)]
        out = []
        for d, p in zip(people, self.classifier(ctx.frame, people) if people else []):
            if p is None:
                continue
            st = self.state.setdefault(d.track_id, {"buf": deque(maxlen=5)})
            st["last_t"] = ctx.t
            st["buf"].append(p > 0.5)
            if _vote(st["buf"]):
                self.fired.add(d.track_id)
                out.append(Violation("no_helmet", d.track_id, ctx.t, ctx.idx, p, "person", d.box))
        self._gc(ctx.t)
        return out


def baseline_rules():
    return [NaiveRedLight(), NaiveWrongWay(), NaiveTripleRiding(), NaiveParking()]
