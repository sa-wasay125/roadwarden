"""No helmet: a rider (driver or pillion) of a motorcycle without a helmet.

Per-frame helmet classifications are noisy (motion blur, a hand in front of the
face, a cap that looks like a helmet at 20 px). Each rider track accumulates
evidence with an SPRT weighted by the classifier's confidence |2p - 1|:
a 0.51 guess counts almost nothing, a 0.98 call counts fully. Heads too small to
judge give no evidence at all instead of a guess.
"""
from __future__ import annotations

from ..association import assign_riders
from ..sprt import SPRT
from .base import Rule, Violation


class NoHelmetRule(Rule):
    name = "no_helmet"

    # Stricter than the other rules: helmet errors are correlated within a rider (a dark cap looks
    # like a helmet in every frame), so frames are not independent evidence. Tuned on dev seed 1.
    def __init__(self, classifier, alpha=0.001, beta=0.05, p_hit=0.75, p_fa=0.25):
        super().__init__()
        self.classifier = classifier
        self.alpha, self.beta, self.p_hit, self.p_fa = alpha, beta, p_hit, p_fa
        self.borderline: set[int] = set()  # riders worth a second opinion: some evidence, but not enough

    def update(self, ctx) -> list[Violation]:
        out = []
        tracks = {tr.id: tr for tr in ctx.tracks}
        owned = assign_riders(ctx.dets)
        riders, bike_of = [], {}
        for bike_id, rs in owned.items():
            tr = tracks.get(bike_id)
            if tr is None or tr.stable_cls != "motorcycle":  # helmet law: motorcycles only
                continue
            for r in rs:
                if r.track_id not in self.fired:
                    riders.append(r)
                    bike_of[r.track_id] = bike_id
        if not riders:
            self._gc(ctx.t)
            return out
        probs = self.classifier(ctx.frame, riders)
        for r, p in zip(riders, probs):
            st = self.state.setdefault(r.track_id, {"sprt": SPRT(self.alpha, self.beta, self.p_hit, self.p_fa),
                                                    "ps": [], "bikes": set()})
            st["last_t"] = ctx.t
            st["bikes"].add(bike_of[r.track_id])
            if p is None:
                continue
            st["ps"].append(p)
            s = st["sprt"]
            s.update(p >= 0.5, abs(2 * p - 1) * r.conf ** 0.5)
            if s.llr >= 0.4 * s.upper or len(st["ps"]) >= 10 and 0.35 < sum(st["ps"]) / len(st["ps"]) < 0.65:
                self.borderline.add(r.track_id)
            if s.decided == "confirmed":
                self.borderline.discard(r.track_id)
                self.fired.add(r.track_id)
                ps = st["ps"]
                out.append(Violation("no_helmet", r.track_id, ctx.t, ctx.idx, s.confidence, "person", r.box,
                                     {"bike_track_id": bike_of[r.track_id],
                                      "mean_p_no_helmet": round(sum(ps) / len(ps), 3),
                                      "frames_judged": len(ps), "frames_to_confirm": s.n_obs}))
        self._gc(ctx.t)
        return out
