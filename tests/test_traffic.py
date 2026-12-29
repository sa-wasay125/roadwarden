"""Tracking weaknesses found on the busy-junction simulator, pinned as tests (no tracker or model needed)."""
import random

import pytest

from roadwarden.pipeline import Engine
from roadwarden.rules import TripleRidingRule, WrongWayRule
from roadwarden.sim import H, W, sim_scene
from roadwarden.tracks import Detection, TrackStore
from roadwarden.traffic import make_clip, signal_at


def car(tid, y, x=600, h=70, cls="car"):
    return Detection(tid, cls, (x - 45, y - h, x + 45, y), 0.85)


def drive(path, rule, fps=25, sigma=2.0):
    """path(t) -> (track id, y) or None. Returns the violations."""
    rng, eng, out = random.Random(0), Engine(sim_scene(), [rule], (W, H)), []
    for i in range(int(6 * fps)):
        p = path(i / fps)
        dets = [] if p is None else [car(p[0], p[1] + rng.gauss(0, sigma))]
        out += eng.step(i, i / fps, None, dets)[1]
    return out


def braking(t):  # 150 px/s, brakes to a stop in 0.6 s, and the detector misses it for 1.2 s meanwhile
    s = min(max(t - 1, 0), 0.6)
    return None if 1.1 < t < 2.3 else (1, 700 - 150 * min(t, 1) - 150 * s + 125 * s * s)


def test_braking_car_missed_for_a_moment_is_not_wrong_way():
    assert drive(braking, WrongWayRule()) == []


def test_id_jumping_to_the_car_behind_is_not_wrong_way():
    assert drive(lambda t: (1, 420 if t < 3 else 505), WrongWayRule()) == []


def test_real_wrong_way_is_still_caught():
    assert len(drive(lambda t: (1, 50 + 110 * t), WrongWayRule())) == 1


def test_vehicle_with_a_new_id_is_not_flagged_twice():
    eng, out = Engine(sim_scene(), [TripleRidingRule()], (W, H)), []
    for i in range(100):
        t, y = i / 25, 650 - 3 * i
        if 45 <= i < 60:
            continue  # hidden for 0.6 s, then the tracker gives it a new ID
        tid = 1 if i < 45 else 2
        dets = [Detection(tid, "motorcycle", (578, y - 64, 622, y), 0.8)]
        dets += [Detection(10 + k, "person", (586 + dx, y - 94, 614 + dx, y - 12), 0.8)
                 for k, dx in enumerate((-11, 0, 11))]
        out += eng.step(i, t, None, dets)[1]
    assert [v.track_id for v in out] == [1]


def test_relinking_needs_same_place_and_kind():
    st = TrackStore()
    st.update([car(1, 400)], 0.0)
    assert st.update([car(2, 405)], 0.5)[0].root == 1
    assert st.update([car(3, 405, x=800)], 1.0)[0].root == 3  # elsewhere
    st = TrackStore()
    st.update([car(1, 400)], 0.0)
    assert st.update([car(2, 400, cls="person")], 0.5)[0].root == 2
    st = TrackStore()
    st.update([car(1, 400)], 0.0)
    assert st.update([car(2, 400)], 5.0)[0].root == 2  # too long ago


def test_simulated_traffic_is_repeatable_and_labelled():
    a, b = make_clip(7, 40), make_clip(7, 40)
    assert a.frames == b.frames and a.truth == b.truth and a.vehicles > 10
    assert signal_at(30)[0] == "red"
    for g in a.truth:
        assert 0 <= g.t <= 40 and (g.type != "red_light" or signal_at(g.t)[0] == "red")


def test_people_and_vehicles_never_share_an_id():
    pytest.importorskip("ultralytics")
    from roadwarden.detector import GroupTracker

    trk, ids = GroupTracker("configs/bytetrack_rw.yaml"), {"person": set(), "motorcycle": set()}
    for i in range(40):
        y = 600 - 4 * i
        dets = [("person", (586, y - 94, 614, y - 12), 0.8)]
        if i % 10 < 6:  # the bike keeps vanishing while its rider stays visible
            dets.append(("motorcycle", (578, y - 64, 622, y), 0.8))
        for _, d in trk(dets, (720, 1280)):
            ids[d.cls].add(d.track_id)
    assert ids["person"] and ids["motorcycle"] and not ids["person"] & ids["motorcycle"]
