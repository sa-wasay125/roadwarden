"""The browser version of the tracker and red-light rule must decide exactly like the Python one."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from roadwarden import traffic
from roadwarden.pipeline import Engine
from roadwarden.rules import RedLightRule
from roadwarden.signal import classify_light

node = shutil.which("node")
pytestmark = pytest.mark.skipif(not node, reason="Node.js not installed")
VEHICLES = {"car", "motorcycle", "bus", "truck"}


@pytest.mark.parametrize("seed", [2026, 2027, 2028, 2030])
def test_same_tracks_and_same_violations(seed):
    pytest.importorskip("scipy")
    dur, step = 50.0, 3  # about 8 frames a second, like the web page
    clip, scene = traffic.make_clip(seed, dur), traffic.junction_scene(dur)
    tracker, eng = traffic.tracker_for_sim(), Engine(scene, [RedLightRule()], (traffic.W, traffic.H))
    frames, ids, want = [], [], []
    for i in range(0, len(clip.frames), step):
        t, dets = i / traffic.FPS, [d for d in clip.frames[i] if d[1] in VEHICLES]
        frames.append({"t": t, "dets": [[c, list(b), p] for _, c, b, p in dets]})
        seen = [d for _, d in tracker(dets)]
        ids.append(sorted(d.track_id // 2 for d in seen))  # the Python tracker gives vehicles even numbers
        for v in eng.step(i, t, None, seen)[1]:
            want.append([v.track_id // 2, v.cls, round(v.t, 3), round(t, 3), pytest.approx(v.confidence, abs=1e-6)])
    sl = scene.stop_line
    data = {"frames": frames, "schedule": scene.signal.schedule, "line": {"p1": sl.p1, "p2": sl.p2, "from": sl.approach_point}}
    got = json.loads(subprocess.run([node, "tests/web_engine.js"], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)
    assert got["ids"] == ids
    assert got["out"] == want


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
