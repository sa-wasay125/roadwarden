"""The browser version of the tracker, rules and plate vote must decide exactly like the Python one."""
import json
import random
import shutil
import subprocess

import numpy as np
import pytest

from roadwarden import sim, traffic
from roadwarden.pipeline import Engine
from roadwarden.plates import PlateRead, PlateVoter
from roadwarden.rules import NoHelmetRule, OverspeedRule, ParkingRule, RedLightRule, TripleRidingRule, WrongWayRule
from roadwarden.signal import classify_light

node = shutil.which("node")
pytestmark = pytest.mark.skipif(not node, reason="Node.js not installed")


def browser(job, data):
    r = subprocess.run([node, "tests/web_engine.js"], input=json.dumps({"job": job, "data": data}), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def near(x, tol=1e-6):
    return pytest.approx(x, abs=tol)


def test_same_tracks_and_same_violations():
    pytest.importorskip("scipy")
    dur, step, jobs, want, kinds = 70.0, 3, [], [], set()  # every third frame: about 8 a second, like the web page
    for seed in (2026, 2027, 2028, 2030, 2031, 2033):
        clip, scene = traffic.make_clip(seed, dur), traffic.junction_scene(dur)
        tracker = traffic.tracker_for_sim()
        eng = Engine(scene, [RedLightRule(), WrongWayRule(), TripleRidingRule(), ParkingRule()], (traffic.W, traffic.H))
        frames, ids, out = [], [], []
        for i in range(0, len(clip.frames), step):
            t, dets = i / traffic.FPS, clip.frames[i]
            frames.append({"t": t, "dets": [[c, list(b), p] for _, c, b, p in dets]})
            seen = [d for _, d in tracker(dets)]
            ids.append(sorted(d.track_id for d in seen))
            for v in eng.step(i, t, None, seen)[1]:
                out.append([v.type, v.track_id, v.cls, round(v.t, 3), round(t, 3), near(v.confidence)])
                kinds.add(v.type)
        sl = scene.stop_line
        jobs.append({"frames": frames, "schedule": scene.signal.schedule, "line": {"p1": sl.p1, "p2": sl.p2, "from": sl.approach_point},
                     "lanes": [{"polygon": la.polygon, "direction": la.direction} for la in scene.lanes],
                     "zones": [{"polygon": z.polygon, "limit": z.max_dwell_s} for z in scene.parking_zones]})
        want.append({"ids": ids, "out": out})
    assert kinds == {"red_light", "wrong_way", "triple_riding", "illegal_parking"}  # the comparison is not empty
    for got, w in zip(browser("junction", jobs), want):
        assert got["ids"] == w["ids"]
        assert got["out"] == w["out"]


def _dets(dets):
    return [{"id": d.track_id, "cls": d.cls, "box": list(d.box), "conf": d.conf} for d in dets]


def test_same_helmet_decisions():
    jobs, want = [], []
    for ep, seed in sim.make_helmet_episodes(3, 2026):
        asked = {}
        clf = sim.SimHelmetClassifier(0.85)
        clf.set_episode(ep, seed)

        def spy(frame, riders, clf=clf, asked=asked):
            ps = clf(frame, riders)
            asked.update({r.track_id: p for r, p in zip(riders, ps)})
            return ps
        rng, eng, frames, out = random.Random(seed), Engine(sim.sim_scene(), [NoHelmetRule(spy)], (sim.W, sim.H)), [], []
        for i in range(int(ep.duration * 25)):
            t, dets = i / 25, sim.detections(ep, i / 25, rng)
            asked.clear()
            out += [[v.track_id, round(t, 3), near(v.confidence)] for v in eng.step(i, t, None, dets)[1]]
            frames.append({"t": t, "dets": _dets(dets), "bare": {str(k): p for k, p in asked.items()}})
        jobs.append({"frames": frames})
        want.append(out)
    assert sum(map(len, want)) >= 10
    assert browser("helmet", jobs) == want


def test_same_speeds():
    pytest.importorskip("cv2")
    r, jobs, want = random.Random(5), [], []
    noise = np.random.default_rng(0).normal(0, 2.0, (64, 4, 2)).tolist()  # the click errors speed.py draws
    for kmh in (30, 48, 52, 63, 75, 90, 105):
        ep, scene = sim.speed_episode(r, kmh), sim.speed_scene(2, r)
        rule, eng_rng = OverspeedRule(), random.Random(kmh)
        eng, frames, out = Engine(scene, [rule], (sim.W, sim.H)), [], []
        for i in range(int(ep.duration * 25)):
            dets = sim.detections(ep, i / 25, eng_rng)
            frames.append({"t": i / 25, "dets": _dets(dets)})
            for v in eng.step(i, i / 25, None, dets)[1]:
                d = v.details
                out.append([v.track_id, round(i / 25, 3), near(d["speed_kmh"], .1), near(d["ci95_kmh"][0], .15), near(d["ci95_kmh"][1], .15), near(v.confidence, 1e-3)])
        sp = scene.speed
        jobs.append({"frames": frames, "noise": noise, "road": {"image": sp.image_points, "world": sp.world_points, "limit": sp.limit_kmh, "tolerance": sp.tolerance_kmh}})
        want.append({"out": out, "speeds": [[k, near(s["kmh"], .1), near(s["ci95"][0], .15), near(s["ci95"][1], .15)] for k, s in rule.speeds.items()]})
    assert 2 <= sum(len(w["out"]) for w in want) <= 5
    assert browser("speed", jobs) == want


def test_same_plate_votes():
    r, vehicles = random.Random(1), []
    swaps = ["0O", "1I", "2Z", "5S", "8B", "6G", "4A"]
    for k in range(400):
        st, d, n = r.choice(["MH", "DL", "KA", "XX", "GJ"]), r.randint(0, 99), r.randint(1, 9999)
        plate = f"{st}{d:02d}{''.join(r.choices('ABCXZ', k=r.randint(0, 3)))}{n:04d}" if k % 9 else f"22BH{n:04d}AB"
        plate = plate[:2] + plate[3:] if k % 7 == 0 else plate  # one-digit district
        reads = []
        for _ in range(r.randint(1, 8)):
            t = "".join(next((s[1 - s.index(c)] for s in swaps if c in s), c) if r.random() < 0.08 else c for c in plate)
            reads.append([t[:-1] if r.random() < 0.1 else t, r.uniform(0.3, 1)])
        vehicles.append(reads)
    want = []
    for reads in vehicles:
        v = PlateVoter(edit_decay=0.5)
        for t, c in reads:
            v.add(PlateRead(t, c))
        want.append(v.verdict().plate)
    assert 100 < sum(p is not None for p in want) < 350
    assert browser("plates", [{"vehicles": vehicles}]) == [want]


def test_same_light_colours():
    rng, rows = np.random.default_rng(0), []
    for rgb in ((255, 40, 30), (255, 180, 20), (30, 230, 120), (90, 90, 90), (200, 30, 60)):
        im = rng.integers(0, 60, (30, 12, 3))
        im[5:13, 2:10] = np.clip(np.array(rgb) + rng.integers(-15, 15, (8, 8, 3)), 0, 255)
        rows.append(im.astype(np.uint8))
    js = "const {lightColour}=require('./docs/engine.js');console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8')).map(lightColour)))"
    data = json.dumps([np.dstack([r, np.full(r.shape[:2], 255)]).ravel().tolist() for r in rows])
    got = json.loads(subprocess.run([node, "-e", js], input=data, capture_output=True, text=True, check=True).stdout)
    assert got == [classify_light(r[:, :, ::-1].copy())[0] for r in rows] and got[0] == "red" and got[2] == "green"


def test_full_test_catches_everything():
    r = subprocess.run([node, "tests/web_full_test.js", "40"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = json.loads(r.stdout)
    assert s["of"] == 280 and s["caught"] >= 278 and s["wrong"] <= 2
