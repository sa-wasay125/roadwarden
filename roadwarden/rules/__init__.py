"""Violation rules. Each rule: `update(ctx) -> list[Violation]`, fires once per track."""
from .base import Violation
from .no_helmet import NoHelmetRule
from .overspeed import OverspeedRule
from .parking import ParkingRule
from .red_light import RedLightRule
from .triple_riding import TripleRidingRule
from .wrong_way import WrongWayRule


def default_rules(scene, alpha: float = 0.01, beta: float = 0.05, helmet_model=None) -> list:
    """Enable each rule only if the scene has the calibration (or model) it needs."""
    rules = [TripleRidingRule(alpha, beta)]
    if helmet_model is not None:
        rules.append(NoHelmetRule(helmet_model))  # own, stricter error rates
    if scene.stop_line:
        rules.append(RedLightRule(alpha, beta))
    if scene.lanes:
        rules.append(WrongWayRule(alpha, beta))
    if scene.parking_zones:
        rules.append(ParkingRule())
    if scene.speed:
        rules.append(OverspeedRule())
    return rules


__all__ = ["Violation", "RedLightRule", "WrongWayRule", "TripleRidingRule", "ParkingRule", "OverspeedRule", "NoHelmetRule", "default_rules"]
