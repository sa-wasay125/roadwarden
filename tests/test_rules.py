"""Rule regression tests on simulated traffic (fixed seeds, no model needed).

Each scenario type runs several randomized episodes; positives must fire with the
right type and track, negatives must not fire at all.
"""
import pytest

from roadwarden.rules import ParkingRule, RedLightRule, TripleRidingRule, WrongWayRule, default_rules
from roadwarden.sim import SCENARIOS, make_episodes, run_episode, sim_scene

POSITIVE = {"red_jump": "red_light", "wrong_way": "wrong_way", "triple_riding": "triple_riding",
            "parked": "illegal_parking"}
NEGATIVE = ["stop_at_red", "green_cross", "dilemma_zone", "cross_traffic", "double_plus_pedestrian",
            "brief_stop"]


def _run(name, n=6, seed=123, **kw):
    out = []
    for ep, s in make_episodes(n, seed=seed, only=[name]):
        out.append((ep, run_episode(ep, default_rules(sim_scene()), seed=s, **kw)))
    return out


@pytest.mark.parametrize("scenario,vtype", POSITIVE.items())
def test_positive_scenarios_fire_once_on_the_right_track(scenario, vtype):
    for ep, preds in _run(scenario):
        hits = [p for p in preds if p.type == vtype]
        assert len(hits) == 1, (ep.name, preds)
        assert hits[0].track_id in ep.gt[0][1]
        # SPRT rules report a posterior; parking reports detection quality x coverage
        assert (0.5 if vtype == "illegal_parking" else 0.9) < hits[0].confidence <= 1.0
        assert not [p for p in preds if p.type != vtype], preds


@pytest.mark.parametrize("scenario", NEGATIVE)
def test_negative_scenarios_never_fire(scenario):
    for ep, preds in _run(scenario):
        assert preds == [], (ep.name, [(p.type, p.details) for p in preds])


def test_every_scenario_is_covered_by_a_test():
    assert set(SCENARIOS) == set(POSITIVE) | set(NEGATIVE)


def test_negatives_hold_under_heavy_noise():
    for name in NEGATIVE:
        for ep, preds in _run(name, n=4, seed=99, sigma=8.0, dropout=0.15):
            assert preds == [], (ep.name, preds)


def test_red_light_records_crossing_time_not_confirmation_time():
    (ep, preds), = _run("red_jump", n=1)
    v = preds[0]
    assert v.details["signal"] == "red" and v.details["red_for_s"] >= 0.5
    assert v.frame_idx / 25 > v.t  # confirmed after the crossing moment it reports


def test_parking_handover_reports_original_start_time():
    for ep, preds in _run("parked", n=10, seed=123):
        if ep.name == "parked_id_switch":
            assert preds[0].details["id_handover"], preds
            first_seen = min(i / 25 for i in range(int(ep.duration * 25)) if ep.agents[0].path(i / 25))
            assert abs(preds[0].t - first_seen) < 1.0


def test_parking_survives_tracker_id_switch():
    from roadwarden.sim import ep_parked
    import random

    rng = random.Random(5)
    switched = []
    while len(switched) < 4:
        ep = ep_parked(rng, 0)
        if ep.name == "parked_id_switch":
            switched.append(ep)
    for ep in switched:
        preds = run_episode(ep, [ParkingRule()], seed=1)
        assert len(preds) == 1 and preds[0].details["id_handover"], preds


def test_default_rules_respect_scene_calibration():
    from roadwarden.config import Scene

    assert [type(r) for r in default_rules(Scene())] == [TripleRidingRule]
    full = {type(r) for r in default_rules(sim_scene())}
    assert full == {TripleRidingRule, RedLightRule, WrongWayRule, ParkingRule}
