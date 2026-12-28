"""Overspeeding: lower 95% bound of measured speed above (limit + tolerance).

Speed is measured only while the vehicle is inside the calibrated road area
(the 4 calibration points), over a growing window of raw ground points; see
speed.py. The rule waits for at least `min_window_s` of motion so that a short,
noisy track cannot produce a ticket, and fires at most once per track.
Every track's final speed estimate is kept in `self.speeds` for analytics.
"""
from __future__ import annotations

from ..geometry import point_in_polygon
from ..speed import calibration_samples, estimate_speed
from .base import VEHICLES, Rule, Violation


class OverspeedRule(Rule):
    name = "overspeed"

    def __init__(self, min_window_s: float = 0.8, max_window_s: float = 3.0,
                 calib_rel_err: float = 0.01, click_sigma_px: float = 2.0, classes=VEHICLES):
        super().__init__()
        self.min_window_s = min_window_s
        self.max_window_s = max_window_s
        self.calib_rel_err = calib_rel_err
        self.click_sigma_px = click_sigma_px
        self._H_samples = None
        self.classes = set(classes)
        self.speeds: dict[int, dict] = {}

    def update(self, ctx) -> list[Violation]:
        sp = ctx.scene.speed
        if sp is None or ctx.H is None:
            return []
        threshold = sp.limit_kmh + sp.tolerance_kmh
        if self._H_samples is None:
            self._H_samples = calibration_samples(sp.image_points, sp.world_points, self.click_sigma_px)
        out = []
        for tr in ctx.tracks:
            if tr.stable_cls not in self.classes:
                continue
            st = self.state.setdefault(tr.id, {"pts": []})
            st["last_t"] = ctx.t
            t, _, _, box, _ = tr.history[-1]
            g = ((box[0] + box[2]) / 2.0, box[3])  # raw ground point (see speed.py)
            if not point_in_polygon(tr.pos, sp.image_points):  # decide in/out on the smoothed point
                continue
            pts = st["pts"]
            pts.append((t, g[0], g[1]))
            while pts and pts[-1][0] - pts[0][0] > self.max_window_s:
                pts.pop(0)
            if pts[-1][0] - pts[0][0] < self.min_window_s:
                continue
            est = estimate_speed(pts, ctx.H, self.calib_rel_err, H_samples=self._H_samples)
            if est is None:
                continue
            self.speeds[tr.id] = {"kmh": round(est.kmh, 1), "ci95": [round(est.lo95, 1), round(est.hi95, 1)],
                                  "cls": tr.stable_cls, "t": round(t, 2)}
            if tr.id not in self.fired and est.lo95 > threshold:
                self.fired.add(tr.id)
                out.append(Violation("overspeed", tr.id, t, ctx.idx, est.p_above(threshold), tr.stable_cls,
                                     tr.box, {"speed_kmh": round(est.kmh, 1),
                                              "ci95_kmh": [round(est.lo95, 1), round(est.hi95, 1)],
                                              "limit_kmh": sp.limit_kmh, "tolerance_kmh": sp.tolerance_kmh,
                                              "window_s": round(est.window_s, 2), "n_points": est.n}))
        self._gc(ctx.t)
        return out
