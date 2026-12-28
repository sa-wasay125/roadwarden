"""Render docs/assets/calibration_grid.jpg: a synthetic road (drawn from the TRUE
geometry) with RoadWarden's metric grid projected from an operator-clicked
calibration (2 px error). Good calibration = grid lines sit on lane markings.

    python scripts/render_calibration_demo.py
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadwarden.config import homography  # noqa: E402
from roadwarden.geometry import apply_homography  # noqa: E402
from roadwarden.overlay import draw_metric_grid  # noqa: E402
from roadwarden.sim import SPEED_IMAGE, SPEED_WORLD, speed_scene  # noqa: E402
from roadwarden.speed import reprojection_error_m  # noqa: E402


def main():
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = (70, 92, 60)  # verge
    img[:225] = (205, 170, 135)  # sky
    true_H = cv2.findHomography(np.float32(SPEED_IMAGE), np.float32(SPEED_WORLD))[0]
    inv = np.linalg.inv(true_H)

    def P(x, y):
        return tuple(int(round(v)) for v in apply_homography(inv, (x, y)))

    road = np.array([P(-0.5, -2), P(14.5, -2), P(14.5, 75), P(-0.5, 75)], np.int32)
    cv2.fillPoly(img, [road], (62, 62, 66))
    for x in (0.0, 14.0):  # solid edge lines
        cv2.line(img, P(x, -2), P(x, 75), (235, 235, 235), 3, cv2.LINE_AA)
    for x in (3.5, 7.0, 10.5):  # dashed lane lines, 3 m dash / 6 m gap
        for y in np.arange(-2, 75, 9.0):
            cv2.line(img, P(x, y), P(x, y + 3), (235, 235, 235), 2, cv2.LINE_AA)
    for y in (0.0, 30.0, 60.0):  # transverse reference marks (surveyed)
        cv2.line(img, P(0, y), P(14, y), (60, 200, 255), 2, cv2.LINE_AA)

    scene = speed_scene(click_err_px=2.0, rng=random.Random(11))
    draw_metric_grid(img, scene, step_m=5.0, step_x_m=3.5)
    H = homography(scene.speed)
    err = reprojection_error_m(H, scene.speed.image_points, scene.speed.world_points)
    # how far the clicked calibration puts a true 60 m mark
    far_err = abs(apply_homography(H, apply_homography(inv, (7.0, 60.0)))[1] - 60.0)
    cv2.rectangle(img, (0, 0), (1280, 40), (20, 20, 20), -1)
    cv2.putText(img, f"Calibration check: grid (3.5 m lanes x 5 m) from operator clicks with 2 px error  |  "
                f"60 m mark off by {far_err * 100:.0f} cm", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    out = ROOT / "docs" / "assets" / "calibration_grid.jpg"
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out}  reprojection {err:.4f} m  far-mark error {far_err:.3f} m")


if __name__ == "__main__":
    main()
