import random
import statistics

import numpy as np
import pytest

from roadwarden.config import Scene, SpeedCalib, homography
from roadwarden.rules import OverspeedRule, default_rules
from roadwarden.sim import SPEED_IMAGE, SPEED_WORLD, run_episode, speed_episode, speed_scene
from roadwarden.speed import calibration_samples, estimate_speed, reprojection_error_m

# 10 px = 1 m, axis-aligned: an easy homography to reason about
SCALE_H = np.diag([0.1, 0.1, 1.0])


def test_exact_speed_on_noise_free_motion():
    v = 20.0  # m/s = 72 km/h, moving along +y
    samples = [(i / 25, 100.0, 100.0 + v * 10 * i / 25) for i in range(30)]
    est = estimate_speed(samples, SCALE_H, calib_rel_err=0.0)
    assert est.kmh == pytest.approx(72.0, abs=1e-6)
    assert est.se_kmh == pytest.approx(0.0, abs=1e-6)


def test_confidence_interval_coverage_is_honest():
    rng = np.random.default_rng(0)
    hits, n = 0, 400
    for _ in range(n):
        v = rng.uniform(5, 30)
        samples = [(i / 25, 100 + rng.normal(0, 3), 100 + v * 10 * i / 25 + rng.normal(0, 3)) for i in range(25)]
        est = estimate_speed(samples, SCALE_H, calib_rel_err=0.0)
        hits += est.lo95 <= v * 3.6 <= est.hi95
    assert 0.92 <= hits / n <= 0.98


def test_too_few_points_returns_none():
    assert estimate_speed([(0, 0, 0), (0.1, 0, 5)], SCALE_H) is None


def test_calibration_uncertainty_is_lowest_mid_area_and_highest_far():
    H = homography(SpeedCalib(SPEED_IMAGE, SPEED_WORLD))
    Hs = calibration_samples(SPEED_IMAGE, SPEED_WORLD, click_sigma_px=2.0)
    from roadwarden.speed import _calib_rel_err

    near = _calib_rel_err(H, Hs, (640, 690), (640, 640), 0.0)  # near edge of calibrated area
    mid = _calib_rel_err(H, Hs, (640, 450), (640, 400), 0.0)  # middle: best constrained
    far = _calib_rel_err(H, Hs, (640, 260), (640, 240), 0.0)  # far end, each px covers more road
    assert mid < near < far
    assert far < 0.05  # 2 px clicking keeps calibration error under 5% everywhere


def test_reprojection_error_zero_for_exact_points():
    H = homography(SpeedCalib(SPEED_IMAGE, SPEED_WORLD))
    assert reprojection_error_m(H, SPEED_IMAGE, SPEED_WORLD) < 1e-3


def _drive(true_kmh, n=8, seed=4, click=2.0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        ep = speed_episode(rng, true_kmh)
        rule = OverspeedRule()
        preds = run_episode(ep, [rule], seed=rng.randrange(1 << 30), scene=speed_scene(click, rng))
        out.append((preds, rule.speeds[1]))
    return out


def test_clear_speeder_is_flagged_with_evidence():
    for preds, sp in _drive(95):
        assert len(preds) == 1
        d = preds[0].details
        assert d["ci95_kmh"][0] > 55 and abs(d["speed_kmh"] - 95) < 6
        assert d["window_s"] >= 0.8 and preds[0].confidence > 0.99


@pytest.mark.parametrize("kmh", [25, 40, 50, 54])
def test_legal_or_within_tolerance_never_flagged(kmh):
    for preds, _ in _drive(kmh):
        assert preds == []


def test_no_truncation_bias_at_low_speed():
    errs = [sp["kmh"] - 30 for _, sp in _drive(30, n=30, click=0.0)]
    assert abs(statistics.mean(errs)) < 1.0


def test_overspeed_enabled_only_with_calibration():
    assert any(isinstance(r, OverspeedRule) for r in default_rules(speed_scene()))
    assert not any(isinstance(r, OverspeedRule) for r in default_rules(Scene()))


def test_calibrate_cli_draws_grid(tmp_path, capsys):
    import cv2

    from roadwarden.cli import main

    vid = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for _ in range(3):
        vw.write(np.full((720, 1280, 3), 80, np.uint8))
    vw.release()
    scene = tmp_path / "s.yaml"
    pts = "[" + ", ".join(f"[{x / 1280:.6f}, {y / 720:.6f}]" for x, y in SPEED_IMAGE) + "]"
    scene.write_text(f"speed:\n  image_points: {pts}\n  world_points: {[list(p) for p in SPEED_WORLD]}\n")
    out = tmp_path / "c.jpg"
    main(["calibrate", "--source", str(vid), "--scene", str(scene), "--out", str(out)])
    assert "reprojection error 0.0" in capsys.readouterr().out
    img = cv2.imread(str(out))
    assert (np.abs(img.astype(int) - 80).sum(axis=2) > 60).mean() > 0.002  # grid pixels drawn
