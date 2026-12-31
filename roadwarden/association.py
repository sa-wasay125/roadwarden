"""Rider <-> two-wheeler ownership.

Each person is owned by at most one motorcycle (the best-scoring one above a
threshold), which prevents a pillion rider or a pedestrian standing between
two bikes from being double-counted (a classic triple-riding false positive).
"""
from __future__ import annotations

from .geometry import intersection_over_first
from .tracks import Detection

TWO_WHEELERS = {"motorcycle", "bicycle"}


def rider_score(person: Detection, bike: Detection) -> float:
    px1, py1, px2, py2 = person.box
    bx1, by1, bx2, by2 = bike.box
    bh = by2 - by1
    # Riders sit on top of the bike: extend the bike box upwards by ~1.2 bike heights.
    region = (bx1 - 0.1 * (bx2 - bx1), by1 - 1.2 * bh, bx2 + 0.1 * (bx2 - bx1), by2)
    overlap = intersection_over_first(person.box, region)
    # A rider's feet/hips are inside the bike's vertical span, not below it.
    feet_y = py2
    if feet_y > by2 + 0.15 * bh or feet_y < by1 - 0.2 * bh:
        return 0.0
    # Horizontal alignment: person centre must lie over the bike.
    pcx = (px1 + px2) / 2
    if not (bx1 - 0.05 * (bx2 - bx1) <= pcx <= bx2 + 0.05 * (bx2 - bx1)):
        return 0.0
    # A pedestrian next to a bike is much taller than the bike region they overlap.
    if (py2 - py1) > 2.6 * bh:
        return 0.0
    return overlap


def assign_riders(dets: list[Detection], min_score: float = 0.45) -> dict[int, list[Detection]]:
    """Return {bike_track_id: [rider detections]}."""
    bikes = [d for d in dets if d.cls in TWO_WHEELERS]
    people = [d for d in dets if d.cls == "person"]
    out: dict[int, list[Detection]] = {b.track_id: [] for b in bikes}
    for p in people:
        best, best_s = None, min_score
        for b in bikes:
            s = rider_score(p, b)
            if s > best_s:
                best, best_s = b, s
        if best is not None:
            out[best.track_id].append(p)
    return {k: drop_background(v) for k, v in out.items()}


def drop_background(riders: list[Detection], small: float = 0.5, tiny: float = 0.25, touch: float = 0.1) -> list[Detection]:
    """Leave out people who are only behind the bike in the picture.

    Everyone on one bike is about equally far from the camera. Somebody under half the height of the tallest rider is
    a child or a half-hidden pillion if they overlap a full-size rider, and otherwise a passer-by further away.
    Limits chosen on the development photos: scripts/detector_benchmark.py --split dev."""
    if len(riders) < 2:
        return riders
    height = lambda d: d.box[3] - d.box[1]  # noqa: E731
    top = max(map(height, riders))
    big = [d for d in riders if height(d) >= small * top]
    return [d for d in riders if height(d) >= small * top or height(d) >= tiny * top
            and any(intersection_over_first(d.box, o.box) >= touch for o in big)]
