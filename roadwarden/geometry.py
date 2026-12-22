"""Small, dependency-free geometry helpers (pure numpy, unit-tested)."""
from __future__ import annotations

import numpy as np

Point = tuple[float, float]


def signed_distance(p1: Point, p2: Point, p: Point) -> float:
    """Signed perpendicular distance (px) of p from the infinite line p1->p2."""
    (x1, y1), (x2, y2), (x, y) = p1, p2, p
    dx, dy = x2 - x1, y2 - y1
    n = float(np.hypot(dx, dy)) or 1.0
    return ((x - x1) * dy - (y - y1) * dx) / n


def projects_onto_segment(p1: Point, p2: Point, p: Point, slack: float = 0.0) -> bool:
    """True if p's projection falls within the segment (± slack px)."""
    a, b, q = np.asarray(p1, float), np.asarray(p2, float), np.asarray(p, float)
    ab = b - a
    L = float(np.linalg.norm(ab)) or 1.0
    t = float(np.dot(q - a, ab)) / L
    return -slack <= t <= L + slack


def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    """Ray casting; boundary points count as inside."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x <= xi:
                inside = not inside
    return inside


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / u if u > 0 else 0.0


def intersection_over_first(a, b) -> float:
    """Fraction of box a covered by box b."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    area = (ax2 - ax1) * (ay2 - ay1)
    return iw * ih / area if area > 0 else 0.0


def apply_homography(H: np.ndarray, p: Point) -> Point:
    v = H @ np.array([p[0], p[1], 1.0])
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def cosine(u, v) -> float:
    u, v = np.asarray(u, float), np.asarray(v, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))
