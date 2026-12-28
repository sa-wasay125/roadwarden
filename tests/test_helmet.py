import random

import numpy as np

from roadwarden.helmet import crop, head_box
from roadwarden.rules import NoHelmetRule
from roadwarden.rules.baseline import NaiveNoHelmet
from roadwarden.sim import (HELMET_SCENARIOS, SimHelmetClassifier, make_helmet_episodes, run_episode,
                            score)
from roadwarden.tracks import Detection


def test_head_box_is_square_at_top_of_person():
    x1, y1, x2, y2 = head_box((100, 200, 130, 290))  # 30 x 90 rider
    assert abs((x2 - x1) - (y2 - y1)) < 1e-6
    assert y1 < 200 < y2 < 200 + 0.4 * 90 and x1 < 115 < x2


def test_crop_pads_outside_frame():
    frame = np.full((100, 100, 3), 7, np.uint8)
    c = crop(frame, (-20, -20, 30, 30), size=64)
    assert c.shape == (64, 64, 3) and (c == 7).all()


def test_sim_classifier_matches_requested_accuracy():
    clf = SimHelmetClassifier(acc=0.85)
    ep = make_helmet_episodes(1, seed=3)[0][0]
    clf.set_episode(ep, 1)
    rng, right, n = random.Random(0), 0, 0
    for k in range(400):  # many riders, 25 frames each
        tid, truth = 1000 + k, rng.random() < 0.5
        if truth:
            clf.truth.add(tid)
        for _ in range(25):
            p = clf(None, [Detection(tid, "person", (0, 0, 40, 120), 0.9)])[0]
            right += (p >= 0.5) == truth
            n += 1
    assert abs(right / n - 0.85) < 0.03


def test_tiny_heads_are_not_judged():
    clf = SimHelmetClassifier()
    clf.set_episode(make_helmet_episodes(1, seed=3)[0][0], 1)
    assert clf(None, [Detection(1, "person", (0, 0, 10, 30), 0.9)]) == [None]


def _run(name, rule_fn, n=12, acc=0.95, seed=5):
    eps = [(e, s) for e, s in make_helmet_episodes(n, seed=seed) if e.name == name]
    return score([(e, run_episode(e, [rule_fn(acc)], seed=s)) for e, s in eps]).get("no_helmet", {})


def test_fires_on_riders_without_helmets():
    for name in ("no_helmet_driver", "no_helmet_pillion", "no_helmet_both"):
        sc = _run(name, lambda a: NoHelmetRule(SimHelmetClassifier(a)))
        assert sc["recall"] >= 0.9 and sc["fp"] == 0, (name, sc)


def test_never_fires_on_pedestrians_or_bicycles():
    for name in ("pedestrian_no_helmet", "bicycle_no_helmet"):
        assert _run(name, lambda a: NoHelmetRule(SimHelmetClassifier(a))).get("fp", 0) == 0, name


def test_naive_baseline_flags_pedestrians_and_cyclists():
    fp = sum(_run(n, lambda a: NaiveNoHelmet(SimHelmetClassifier(a))).get("fp", 0)
             for n in ("pedestrian_no_helmet", "bicycle_no_helmet"))
    assert fp > 0


def test_all_scenarios_registered():
    assert len(HELMET_SCENARIOS) == 6
