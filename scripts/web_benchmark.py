"""What the web demo gives up by reading 8 frames a second instead of 25, and how reliable its full test is.

    python scripts/web_benchmark.py        (about 3 minutes, needs Node.js for the full test)

The browser decides exactly like the Python rules (tests/test_web_engine.py), so the Python rules are measured here."""
import json
import os
import random
import subprocess
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
from roadwarden import sim, traffic as T  # noqa: E402
from roadwarden.pipeline import Engine  # noqa: E402
from roadwarden.rules import NoHelmetRule, OverspeedRule, ParkingRule, RedLightRule, TripleRidingRule, WrongWayRule  # noqa: E402

OUT = Path("docs/results")
NAMES = {"red_light": "Red light", "wrong_way": "Wrong way", "illegal_parking": "Illegal parking", "triple_riding": "More than two riders",
         "no_helmet": "No helmet (classifier right 85% of the time)", "overspeed": "Speeding (over 55 km/h in a 50 zone)"}


def junction(step, seed):
    clip, tracker, found, last = T.make_clip(seed, 90), T.tracker_for_sim(), [], {}
    eng = Engine(T.junction_scene(90), [RedLightRule(), WrongWayRule(), TripleRidingRule(), ParkingRule()], (T.W, T.H))
    for i in range(0, len(clip.frames), step):
        seen = tracker(clip.frames[i])
        last.update({d.track_id: a for a, d in seen})
        found += [(v, last.get(v.track_id, 0)) for v in eng.step(i, i / T.FPS, None, [d for _, d in seen])[1]]
    return T.score_clip(clip, found)["stats"]


def helmet(step, k):
    c = Counter()
    for ep, seed in sim.make_helmet_episodes(10, 2026 + k):
        got = {v.track_id for v in sim.run_episode(ep, [NoHelmetRule(sim.SimHelmetClassifier(.85))], fps=25 / step, seed=seed)}
        true = set().union(*[g[1] for g in ep.gt]) if ep.gt else set()
        c.update(tp=len(true & got), fp=len(got - true), fn=len(true - got))
    return {"no_helmet": c}


def speed(step, k):
    c = Counter()
    for i in range(25):
        r = random.Random(2026 + 100 * k + i)  # its own, because playing a car draws from it: both rates must see the same cars
        kmh, rule = r.uniform(25, 110), OverspeedRule()
        ep = sim.speed_episode(r, kmh)
        v = sim.run_episode(ep, [rule], fps=25 / step, seed=r.randrange(1 << 30), scene=sim.speed_scene(2, r))
        s = rule.speeds.get(1)
        if s:
            c.update(n=1, err=abs(s["kmh"] - kmh), covered=s["ci95"][0] <= kmh <= s["ci95"][1])
        if not v and kmh > 55:
            c["missed_max"] = max(c["missed_max"], round(kmh, 1))
        c.update(tp=bool(v and kmh > 55), fp=bool(v and kmh <= 55), fn=bool(not v and kmh > 55))
    return {"overspeed": c}


def run(job):
    return job[1], job[0](*job[1:])


if __name__ == "__main__":
    jobs = [(junction, st, 2026 + s) for st in (1, 3) for s in range(24)] + [(helmet, st, k) for st in (1, 3) for k in range(4)] + \
           [(speed, st, k) for st in (1, 3) for k in range(6)]
    tot = {}
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for step, d in pool.imap_unordered(run, jobs):
            for rule, c in d.items():
                k, top = tot.setdefault(rule, {}).setdefault(step, Counter()), c.pop("missed_max", 0)
                k.update(c)
                if rule == "overspeed":
                    k["missed_max"] = max(k["missed_max"], top)
    full = json.loads(subprocess.run(["node", "tests/web_full_test.js", "600", "1000"], capture_output=True, text=True, check=True).stdout)
    rows = "\n".join(f"| {n} | " + " | ".join(f"{tot[r][s]['tp']} of {tot[r][s]['tp'] + tot[r][s]['fn']}, {tot[r][s]['fp']} false" for s in (1, 3)) + " |" for r, n in NAMES.items())
    a, b = (tot["overspeed"][s] for s in (1, 3))
    assert a["n"] == b["n"] == 150 and a["tp"] + a["fn"] == b["tp"] + b["fn"]
    (OUT / "web_demo.json").write_text(json.dumps({"rules": {r: {("25 fps" if s == 1 else "8.3 fps"): dict(c) for s, c in sorted(v.items())} for r, v in tot.items()}, "full_test": full}, indent=1) + "\n")
    (OUT / "web_demo.md").write_text(f"""# The web demo: what it can and can't do

The [demo page](https://sa-wasay125.github.io/roadwarden/) runs the same models and the same rules as the Python version.
[A test](../../tests/test_web_engine.py) feeds both the same traffic and checks that every decision, time and speed agrees.

## Eight frames a second

To finish in reasonable time, the page reads 8 frames a second of a video, not 25. On simulated traffic with detector-like errors,
fewer frames mean less evidence:

| Check | 25 frames a second | 8.3 frames a second |
|---|---|---|
{rows}

The speed error is {a['err'] / a['n']:.1f} km/h on average at 25 frames and {b['err'] / b['n']:.1f} km/h at 8.3. The 95% range held the true speed for
{a['covered']} of {a['n']} vehicles and {b['covered']} of {b['n']}. So at 8 frames
the range is a little too narrow. A car is flagged only when the whole range is above 55, so slight speeding is missed: up to {a['missed_max']} km/h at 25 frames and {b['missed_max']} at 8.3. The road points are assumed to be marked within about 2 pixels.

**These are simulated vehicles, not real junction video.** The simulator was written for this project, so real results will be lower.

## The full test

The button "Run the full test" plays {T.FPS} frames a second of drawn traffic with seven violations and several look-alikes. Boxes are
jittered, 5% are missed and some have the wrong class. The helmet answers are simulated too. Over {full['runs']} random runs it caught
**{full['caught']} of {full['of']}** violations with **{full['wrong']}** false alarm{'' if full['wrong'] == 1 else 's'}. The scene is deliberately clear, so this shows that all six
checks work, not how accurate they are on a road.

## Limits

- The camera must stay still, and at most one minute of video is checked at a time.
- Plates: only the Indian format is accepted. In a photo one reading is enough; in a video at least two must agree.
- Real-photo results: [helmets](helmet_photo.md), [plates](plate_real.md), [vehicle detector](detectors.md).

Reproduce: `python scripts/web_benchmark.py`
""")
    print((OUT / "web_demo.md").read_text())
