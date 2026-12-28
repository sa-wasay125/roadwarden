"""Violation rules. Each rule: `update(ctx) -> list[Violation]`, fires once per track."""
from .base import Violation
from .overspeed import OverspeedRule
from .parking import ParkingRule
from .red_light import RedLightRule
from .triple_riding import TripleRidingRule
from .wrong_way import WrongWayRule


def default_rules(scene, alpha: float = 0.01, beta: float = 0.05) -> list:
    """Enable each rule only if the scene has the calibration it needs."""
    rules = [TripleRidingRule(alpha, beta)]
    if scene.stop_line:
        rules.append(RedLightRule(alpha, beta))
    if scene.lanes:
        rules.append(WrongWayRule(alpha, beta))
    if scene.parking_zones:
        rules.append(ParkingRule())
    if scene.speed:
        rules.append(OverspeedRule())
    return rules


__all__ = ["Violation", "RedLightRule", "WrongWayRule", "TripleRidingRule", "ParkingRule", "OverspeedRule", "default_rules"]
