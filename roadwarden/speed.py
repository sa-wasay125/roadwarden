"""Ground-plane speed estimation with an honest confidence interval.

Pipeline for one track:
  1. take the RAW detection ground points (bottom-centre of each box), not the
     Kalman-smoothed ones: smoothed points are autocorrelated, which would make
     the regression's error bars falsely narrow;
  2. keep only points inside the calibrated road area (a homography is only
     trustworthy on the plane region it was fitted on). The in/out decision
     uses the SMOOTHED position: deciding on the noisy point itself drops
     outward-jittered points at the edges and keeps inward ones, which biases
     every speed low ("truncation bias", measured at -3.4 km/h at 30 km/h);
  3. map them to metres with the homography;
  4. fit x(t) and y(t) by least squares over the window: the slopes are the
     velocity, and their standard errors give a statistical uncertainty;
  5. add calibration uncertainty, propagated by Monte Carlo: the homography is
     re-fitted with the operator's click error (default 2 px) applied to the
     4 calibration points, and the spread of the measured distance across
     those fits is the calibration error for THIS measurement. It is lowest in
     the middle of the calibrated area and highest at its far end (measured:
     1.8% vs 3.4% for 2 px clicks), so intervals widen where they should.
     Report a 95% CI.

An enforcement decision uses the LOWER bound of that interval: the driver gets
the benefit of the doubt, as with type-approved speed cameras.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import apply_homography

MS_TO_KMH = 3.6
Z95 = 1.959964


@dataclass
class SpeedEstimate:
    kmh: float
    se_kmh: float  # total standard error (statistical + calibration)
    window_s: float
    n: int

    @property
    def lo95(self) -> float:
        return max(0.0, self.kmh - Z95 * self.se_kmh)

    @property
    def hi95(self) -> float:
        return self.kmh + Z95 * self.se_kmh

    def p_above(self, threshold_kmh: float) -> float:
        """P(true speed > threshold) under a normal approximation."""
        if self.se_kmh <= 0:
            return 1.0 if self.kmh > threshold_kmh else 0.0
        z = (self.kmh - threshold_kmh) / self.se_kmh
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def calibration_samples(image_points, world_points, click_sigma_px: float = 2.0, n: int = 64,
                        seed: int = 0) -> list[np.ndarray]:
    """Homographies re-fitted with simulated click error on the image points."""
    import cv2

    rng = np.random.default_rng(seed)
    src = np.asarray(image_points, np.float64)
    dst = np.asarray(world_points, np.float32)
    out = []
    for _ in range(n):
        Hk, _ = cv2.findHomography((src + rng.normal(0, click_sigma_px, src.shape)).astype(np.float32), dst)
        if Hk is not None:
            out.append(Hk)
    return out


def _calib_rel_err(H, H_samples, a_img, b_img, floor: float) -> float:
    d0 = math.dist(apply_homography(H, a_img), apply_homography(H, b_img))
    if not H_samples or d0 <= 1e-6:
        return floor
    ds = [math.dist(apply_homography(Hk, a_img), apply_homography(Hk, b_img)) for Hk in H_samples]
    return max(floor, float(np.std(ds)) / d0)


def estimate_speed(samples: list[tuple[float, float, float]], H: np.ndarray,
                   calib_rel_err: float = 0.01, min_points: int = 6,
                   H_samples: list[np.ndarray] | None = None) -> SpeedEstimate | None:
    """samples: [(t, x_img, y_img), ...] raw ground points. Returns None if too few.
    `calib_rel_err` is a floor for systematic error (e.g. box bottom != tyre contact)."""
    if len(samples) < min_points:
        return None
    t = np.array([s[0] for s in samples], float)
    if t[-1] - t[0] <= 0:
        return None
    w = np.array([apply_homography(H, (s[1], s[2])) for s in samples], float)
    tc = t - t.mean()
    sxx = float(np.dot(tc, tc))
    v, var = [], []
    for k in range(2):
        y = w[:, k]
        slope = float(np.dot(tc, y - y.mean()) / sxx)
        resid = y - (y.mean() + slope * tc)
        dof = max(len(t) - 2, 1)
        s2 = float(np.dot(resid, resid)) / dof
        v.append(slope)
        var.append(s2 / sxx)
    speed = math.hypot(*v)
    if speed > 1e-9:
        se_stat = math.sqrt(v[0] ** 2 * var[0] + v[1] ** 2 * var[1]) / speed
    else:
        se_stat = math.sqrt(var[0] + var[1])
    kmh = speed * MS_TO_KMH
    k = max(1, len(samples) // 5)
    a = tuple(np.mean([(s[1], s[2]) for s in samples[:k]], axis=0))
    b = tuple(np.mean([(s[1], s[2]) for s in samples[-k:]], axis=0))
    rel = _calib_rel_err(H, H_samples, a, b, calib_rel_err)
    se = math.hypot(se_stat * MS_TO_KMH, rel * kmh)
    return SpeedEstimate(kmh, se, float(t[-1] - t[0]), len(t))


def metric_grid_lines(H: np.ndarray, x_range, y_range, step: float = 5.0, step_x: float | None = None):
    """Image-space polylines of a metric grid on the road (for calibration checks).
    `step_x` (across the road) defaults to `step`; set it to the lane width so
    grid lines should sit exactly on lane markings."""
    Hinv = np.linalg.inv(H)
    lines = []
    xs = np.arange(x_range[0], x_range[1] + 1e-6, step_x or step)
    ys = np.arange(y_range[0], y_range[1] + 1e-6, step)
    for x in xs:
        lines.append([apply_homography(Hinv, (x, y)) for y in np.linspace(y_range[0], y_range[1], 20)])
    for y in ys:
        lines.append([apply_homography(Hinv, (x, y)) for x in np.linspace(x_range[0], x_range[1], 20)])
    return lines


def reprojection_error_m(H: np.ndarray, image_points, world_points) -> float:
    """Mean distance (metres) between mapped image points and their surveyed world positions."""
    errs = [math.dist(apply_homography(H, p), q) for p, q in zip(image_points, world_points)]
    return float(np.mean(errs))
