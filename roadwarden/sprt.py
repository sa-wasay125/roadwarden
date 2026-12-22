"""Sequential Probability Ratio Test (Wald) for per-track violation decisions.

Why not "3 of 5 frames"? A fixed window is a crude, hand-tuned threshold: it
fires on 3 flickery frames and can never be stricter for weak detections or
faster for strong ones. SPRT accumulates confidence-weighted log-likelihood and
decides as soon as the evidence supports the configured error rates (alpha =
false alarm, beta = miss). Strong, consistent evidence confirms in a few frames;
ambiguous evidence keeps waiting instead of guessing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class SPRT:
    alpha: float = 0.01
    beta: float = 0.05
    p_hit: float = 0.85  # P(positive observation | violation)
    p_fa: float = 0.15  # P(positive observation | no violation)
    llr: float = 0.0
    decided: str = "pending"  # pending | confirmed
    n_obs: int = 0
    n_pos: int = 0
    trace: list[float] = field(default_factory=list)

    @property
    def upper(self) -> float:
        return math.log((1 - self.beta) / self.alpha)

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1 - self.alpha))

    def update(self, positive: bool, weight: float = 1.0) -> str:
        """Add one observation. `weight` in [0, 1] scales by detector confidence."""
        if self.decided == "confirmed":
            return self.decided
        w = max(0.0, min(1.0, weight))
        if positive:
            self.llr += w * math.log(self.p_hit / self.p_fa)
            self.n_pos += 1
        else:
            self.llr += w * math.log((1 - self.p_hit) / (1 - self.p_fa))
        self.n_obs += 1
        # Lower boundary = "accept H0 for now": clamp instead of terminating so a
        # persistent condition (e.g. helmet removed later) can still be caught.
        self.llr = max(self.llr, self.lower)
        self.trace.append(self.llr)
        if self.llr >= self.upper:
            self.decided = "confirmed"
        return self.decided

    @property
    def confidence(self) -> float:
        """Posterior P(violation) under a 50/50 prior, from the accumulated LLR."""
        return 1.0 / (1.0 + math.exp(-self.llr))
