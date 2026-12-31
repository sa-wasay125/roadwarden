import math
import random

import numpy as np
import pytest

from roadwarden.association import assign_riders
from roadwarden.config import Lane, Scene, SignalCfg, SpeedCalib, StopLine, homography, load_scene
from roadwarden.geometry import (apply_homography, cosine, iou, point_in_polygon, projects_onto_segment,
                                 signed_distance)
from roadwarden.signal import SignalReader, classify_light
from roadwarden.sprt import SPRT
from roadwarden.tracks import Detection, Kalman2D, TrackStore


# ---------- geometry ----------
def test_signed_distance_sides_and_magnitude():
    assert signed_distance((0, 0), (10, 0), (5, 3)) == pytest.approx(-3)
    assert signed_distance((0, 0), (10, 0), (5, -3)) == pytest.approx(3)
    assert signed_distance((0, 0), (10, 0), (5, 0)) == 0


def test_projects_onto_segment():
    assert projects_onto_segment((0, 0), (10, 0), (5, 50))
    assert not projects_onto_segment((0, 0), (10, 0), (15, 0))
    assert projects_onto_segment((0, 0), (10, 0), (12, 0), slack=3)


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)
    concave = [(0, 0), (10, 0), (10, 10), (5, 4), (0, 10)]
    assert not point_in_polygon((5, 8), concave)


def test_iou_and_cosine():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert cosine((0, 1), (0, -1)) == pytest.approx(-1)
    assert cosine((0, 0), (1, 0)) == 0


def test_homography_recovers_metres():
    calib = SpeedCalib([(100, 400), (500, 400), (400, 100), (200, 100)],
                       [(0, 0), (8, 0), (8, 30), (0, 30)])
    H = homography(calib)
    for img, world in zip(calib.image_points, calib.world_points):
        assert apply_homography(H, img) == pytest.approx(world, abs=1e-3)


# ---------- SPRT ----------
def test_sprt_confirms_consistent_evidence_quickly():
    s = SPRT(alpha=0.01, beta=0.05)
    n = 0
    while s.decided != "confirmed":
        s.update(True, 0.9)
        n += 1
    assert n <= 4 and s.confidence > 0.95


def test_sprt_rejects_flicker_that_3_of_5_would_accept():
    # Pattern T,F,T,F,T... is "3 of 5" positive, but it's what a noisy detector
    # produces on a non-violation; SPRT stays pending at these error rates.
    s = SPRT(alpha=0.01, beta=0.05)
    for i in range(30):
        s.update(i % 2 == 0, 0.6)
    assert s.decided == "pending"


def test_sprt_weak_evidence_needs_more_frames():
    strong, weak = SPRT(), SPRT()
    ns = nw = 0
    while strong.decided != "confirmed":
        strong.update(True, 1.0); ns += 1
    while weak.decided != "confirmed":
        weak.update(True, 0.4); nw += 1
    assert nw > ns


def test_sprt_lower_bound_clamps_and_recovers():
    s = SPRT()
    for _ in range(100):
        s.update(False)
    assert s.llr == pytest.approx(s.lower)
    for _ in range(10):
        s.update(True)
    assert s.decided == "confirmed"


def test_sprt_false_alarm_rate_on_simulated_noise():
    """Empirical false-confirm rate on non-violations (p_pos=0.15) stays small."""
    rng = random.Random(0)
    confirms = 0
    trials = 2000
    for _ in range(trials):
        s = SPRT(alpha=0.01, beta=0.05)
        for _ in range(25):  # ~1 s of observations at 25 fps
            s.update(rng.random() < 0.15, 1.0)
        confirms += s.decided == "confirmed"
    assert confirms / trials < 0.02


# ---------- tracking ----------
def test_kalman_reduces_jitter_and_estimates_velocity():
    rng = np.random.default_rng(1)
    kf = Kalman2D(0, 0)
    dt, v = 1 / 25, (0.0, 100.0)  # 100 px/s downward
    raw_err, kf_err = [], []
    for i in range(1, 100):
        true = (0.0, v[1] * i * dt)
        z = (true[0] + rng.normal(0, 3), true[1] + rng.normal(0, 3))
        s = kf.step(z, dt)
        if i > 20:
            raw_err.append(math.dist(z, true))
            kf_err.append(math.dist(s[:2], true))
    assert np.mean(kf_err) < 0.7 * np.mean(raw_err)
    assert kf.s[3] == pytest.approx(100, abs=10)


def test_trackstore_stable_class_and_expiry():
    st = TrackStore(ttl_s=1.0)
    for i, cls in enumerate(["car", "truck", "car", "car"]):
        st.update([Detection(7, cls, (0, i, 10, 10 + i), 0.8)], i * 0.1)
    assert st.tracks[7].stable_cls == "car"
    st.update([], 5.0)
    assert 7 not in st.tracks


# ---------- rider association ----------
def test_rider_ownership_and_pedestrian_rejection():
    bike = Detection(1, "motorcycle", (100, 200, 160, 260), 0.9)
    r1 = Detection(10, "person", (105, 140, 135, 240), 0.9)
    r2 = Detection(11, "person", (125, 145, 155, 245), 0.9)
    walker = Detection(12, "person", (170, 120, 200, 300), 0.9)  # beside the bike, feet below
    out = assign_riders([bike, r1, r2, walker])
    assert {p.track_id for p in out[1]} == {10, 11}


def test_rider_owned_by_only_one_bike():
    b1 = Detection(1, "motorcycle", (100, 200, 160, 260), 0.9)
    b2 = Detection(2, "motorcycle", (150, 200, 210, 260), 0.9)
    rider = Detection(10, "person", (110, 140, 150, 240), 0.9)
    out = assign_riders([b1, b2, rider])
    assert len(out[1]) + len(out[2]) == 1 and len(out[1]) == 1


# ---------- signal ----------
def _light(color_bgr):
    img = np.zeros((60, 20, 3), np.uint8)
    img[20:40, 5:15] = color_bgr
    return img


def test_classify_light_colours():
    assert classify_light(_light((0, 0, 255)))[0] == "red"
    assert classify_light(_light((0, 255, 0)))[0] == "green"
    assert classify_light(_light((0, 170, 255)))[0] == "amber"
    assert classify_light(np.zeros((60, 20, 3), np.uint8))[0] == "unknown"


def test_signal_smoothing_ignores_single_frame_blip():
    rd = SignalReader(SignalCfg(source="roi", roi=(0, 0, 20, 60), smooth_frames=5))
    red, green = _light((0, 0, 255)), _light((0, 255, 0))
    for i in range(5):
        rd.update(red, i)
    assert rd.update(green, 5) == "red"  # one green blip doesn't flip state
    for i in range(6, 10):
        rd.update(green, i)
    assert rd.state == "green" and rd.since_t >= 6


def test_signal_schedule():
    rd = SignalReader(SignalCfg(source="schedule", schedule=[(0, 10, "green"), (10, 20, "red")], smooth_frames=1))
    assert rd.update(None, 5) == "green"
    assert rd.update(None, 15) == "red"


# ---------- config ----------
def test_scene_yaml_roundtrip_and_pixels(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("""
name: t
stop_line: {p1: [0, 0.5], p2: [1, 0.5], approach_point: [0.5, 0.1]}
lanes: [{name: a, polygon: [[0,0],[1,0],[1,1],[0,1]], direction: [0, 1]}]
signal: {source: roi, roi: [0.1, 0.1, 0.05, 0.1]}
""")
    s = load_scene(p).to_pixels(1920, 1080)
    assert s.stop_line.p2 == (1920, 540)
    assert s.lanes[0].polygon[2] == (1920, 1080)
    assert s.signal.roi == pytest.approx((192, 108, 96, 108))
    assert s.to_pixels(10, 10) is s  # idempotent once in pixels


def test_people_further_away_are_not_riders():
    bike = Detection(1, "motorcycle", (100, 200, 300, 330), 0.9)
    rider = Detection(2, "person", (150, 100, 230, 300), 0.9)
    child = Detection(3, "person", (215, 160, 260, 240), 0.6)  # small, but pressed against the rider
    far = Detection(4, "person", (262, 170, 300, 250), 0.6)  # the same size, standing apart
    speck = Detection(5, "person", (160, 185, 175, 205), 0.4)  # behind the rider, much too small
    assert {d.track_id for d in assign_riders([bike, rider, child, far, speck])[1]} == {2, 3}
