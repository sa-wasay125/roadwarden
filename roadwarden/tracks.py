"""Per-track state with a constant-velocity Kalman filter on the ground point.

Raw YOLO box bottoms jitter by several pixels frame-to-frame; line-crossing and
direction tests on raw points are the main source of false positives in naive
systems. We filter the ground contact point (bottom-centre of the box).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    track_id: int
    cls: str  # car | motorcycle | bus | truck | bicycle | person | traffic light
    box: tuple[float, float, float, float]
    conf: float

    @property
    def ground(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class Kalman2D:
    """State [x, y, vx, vy]; velocity in px/s."""

    # q tuned on braking profiles: q=50 lagged 46 px behind a braking car (phantom
    # stop-line crossings); q=2000 keeps lag ~10 px while still removing ~60% of jitter.
    def __init__(self, x: float, y: float, q: float = 2000.0, r: float = 9.0):
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([r, r, 400.0, 400.0])
        self.q, self.r = q, r

    def step(self, z: tuple[float, float], dt: float) -> np.ndarray:
        dt = max(dt, 1e-3)
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * self.q
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q
        Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        y = np.asarray(z, float) - Hm @ self.s
        S = Hm @ self.P @ Hm.T + np.eye(2) * self.r
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(4) - K @ Hm) @ self.P
        return self.s.copy()


@dataclass
class Track:
    id: int
    cls: str
    first_t: float
    last_t: float
    kf: Kalman2D
    history: deque = field(default_factory=lambda: deque(maxlen=120))  # (t, x, y, box, conf)
    cls_votes: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)  # rule-private state

    @property
    def pos(self) -> tuple[float, float]:
        return (float(self.kf.s[0]), float(self.kf.s[1]))

    @property
    def vel(self) -> tuple[float, float]:
        return (float(self.kf.s[2]), float(self.kf.s[3]))

    @property
    def box(self):
        return self.history[-1][3]

    @property
    def stable_cls(self) -> str:
        """Majority class over the track life (YOLO flips car/truck on occlusion)."""
        return max(self.cls_votes, key=self.cls_votes.get) if self.cls_votes else self.cls

    @property
    def age_s(self) -> float:
        return self.last_t - self.first_t


class TrackStore:
    def __init__(self, ttl_s: float = 2.0):
        self.tracks: dict[int, Track] = {}
        self.ttl_s = ttl_s

    def update(self, dets: list[Detection], t: float) -> list[Track]:
        live = []
        for d in dets:
            tr = self.tracks.get(d.track_id)
            gx, gy = d.ground
            if tr is None:
                tr = Track(d.track_id, d.cls, t, t, Kalman2D(gx, gy))
                self.tracks[d.track_id] = tr
                tr.kf.s[:2] = (gx, gy)
            else:
                tr.kf.step((gx, gy), t - tr.last_t)
                tr.last_t = t
            tr.cls_votes[d.cls] = tr.cls_votes.get(d.cls, 0.0) + d.conf
            tr.history.append((t, tr.pos[0], tr.pos[1], d.box, d.conf))
            live.append(tr)
        for tid in [k for k, v in self.tracks.items() if t - v.last_t > self.ttl_s]:
            del self.tracks[tid]
        return live
