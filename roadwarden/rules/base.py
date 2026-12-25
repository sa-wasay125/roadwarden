"""Shared types for violation rules."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

VEHICLES = {"car", "motorcycle", "bus", "truck"}


@dataclass
class Violation:
    type: str  # red_light | wrong_way | triple_riding | illegal_parking | overspeed | no_helmet
    track_id: int
    t: float  # time the violation happened (e.g. the crossing moment), not when it was confirmed
    frame_idx: int  # frame on which it was confirmed
    confidence: float
    cls: str
    box: tuple[float, float, float, float]
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box]
        d["t"] = round(self.t, 3)
        d["confidence"] = round(self.confidence, 4)
        return d


class Rule:
    """A rule keeps its own per-track state and returns newly confirmed violations.

    Each (rule, track) pair fires at most once: one offence = one event."""

    name = "rule"

    def __init__(self, state_ttl_s: float = 5.0):
        self.state: dict[int, dict] = {}
        self.fired: set[int] = set()
        self.state_ttl_s = state_ttl_s

    def update(self, ctx) -> list[Violation]:  # pragma: no cover - interface
        raise NotImplementedError

    def _gc(self, t: float):
        """Drop state for tracks not seen recently (bounded memory on long streams)."""
        dead = [k for k, s in self.state.items() if t - s.get("last_t", t) > self.state_ttl_s]
        for k in dead:
            del self.state[k]
