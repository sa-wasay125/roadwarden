import json
from collections import Counter
from pathlib import Path

import pytest

from roadwarden.annotations import ClipLabels, Event
from roadwarden.benchmark import benchmark
from roadwarden.config import RuntimeCfg
from roadwarden.evaluate import ClipRun, bootstrap, prf, report, score_run, summarize

BOX = [100, 100, 200, 200]  # in a 1000 x 1000 frame


def clip(events, preds, tracks=((1, "car", BOX),), complete=True, dur=60.0, **kw):
    frames = [{"t": i / 10, "signal": "red", "tracks": [{"id": i_, "cls": c, "box": b} for i_, c, b in tracks]}
              for i in range(int(dur * 10))]
    lab = ClipLabels(Path("x.yaml"), "x.mp4", dur, complete, events)
    return ClipRun(lab, preds, (1000, 1000), [f["t"] for f in frames], frames, **kw)


def pred(typ="red_light", tid=1, t=10.0, box=BOX, **details):
    return {"type": typ, "track_id": tid, "t": t, "box": box, "details": details}


def counts(run, typ="red_light"):
    c = score_run(run)["stats"].get(typ, Counter())
    return c["tp"], c["fp"], c["fn"]


HERE, ELSEWHERE = (0.15, 0.15), (0.8, 0.8)


def test_match_needs_type_time_and_vehicle():
    ev = [Event("red_light", 10.5, HERE)]
    assert counts(clip(ev, [pred()])) == (1, 0, 0)
    assert counts(clip(ev, [pred(t=15.0)])) == (0, 1, 1)  # too late
    assert counts(clip([Event("red_light", 10.5, ELSEWHERE)], [pred()])) == (0, 1, 1)  # another vehicle
    assert counts(clip(ev, [pred("wrong_way")])) == (0, 0, 1)


def test_flagging_the_same_offence_twice_costs_a_false_alarm():
    r = score_run(clip([Event("red_light", 10, HERE)], [pred(), pred(t=10.4)]))
    assert r["stats"]["red_light"]["tp"] == 1 and r["stats"]["red_light"]["fp"] == 1
    assert "twice" in r["errors"][0]["why"]


def test_two_vehicles_are_assigned_the_best_way_round():
    b2 = [300, 100, 400, 200]
    run = clip([Event("red_light", 10, HERE), Event("red_light", 10, (0.35, 0.15))],
               [pred(tid=2, box=b2), pred(tid=1)], tracks=((1, "car", BOX), (2, "car", b2)))
    assert counts(run) == (2, 0, 0)


def test_changed_track_id_is_followed_through_its_root():
    run = clip([Event("triple_riding", 5, HERE)], [pred("triple_riding", tid=9, t=12)])
    run.roots = {9: 1, 1: 1}
    assert counts(run, "triple_riding") == (1, 0, 0)


def test_parking_matches_on_the_parked_period():
    ev = [Event("illegal_parking", 40, HERE)]
    assert counts(clip(ev, [pred("illegal_parking", t=15, dwell_s=30)]), "illegal_parking") == (1, 0, 0)
    assert counts(clip(ev, [pred("illegal_parking", t=2, dwell_s=5)]), "illegal_parking") == (0, 1, 1)


def test_incomplete_clips_never_affect_precision():
    a = score_run(clip([Event("red_light", 10, HERE)], [pred(), pred(tid=5, t=40)], complete=False))
    b = score_run(clip([], [pred()]))  # complete, one false alarm
    s = summarize([a, b])
    assert s["all"]["unknown"] == 1 and s["all"]["fp"] == 1
    assert s["all"]["precision"] == 0.0 and s["all"]["recall"] == 1.0
    assert s["false_alarms_per_hour"] == pytest.approx(60)  # only the complete minute counts


def test_misses_are_explained():
    why = lambda run: score_run(run)["errors"][0]["why"]
    ev = [Event("red_light", 10, HERE)]
    assert why(clip(ev, [], tracks=())) == "vehicle not detected"
    assert why(clip(ev, [], tracks=((1, "person", BOX),))) == "vehicle seen as person"
    assert why(clip(ev, [], rules=["wrong_way"])).startswith("rule off")
    assert "did not confirm" in why(clip(ev, []))
    green = clip(ev, [])
    [f.update(signal="green") for f in green.frames]
    assert why(green) == "signal read as green"


def test_plates_and_gps_speed():
    ev = [Event("red_light", 10, HERE, plate="TS09EA1234"),
          Event("speed_reference", 20, HERE, speed_gps_kmh=30)]
    run = clip(ev, [pred(plate="TS09EA1235")], speeds={1: {"kmh": 31.0, "ci95": [29.0, 33.0]}})
    s = summarize([score_run(run)])
    assert s["plates"] == {"correct": 0, "wrong": 1, "unread": 0}
    assert s["speed"]["mae_kmh"] == 1.0 and s["speed"]["ci_covers"] == 1
    assert "1 wrong" in report(s) and "fn" not in s["by_type"].get("speed_reference", {})


def test_undefined_scores_are_not_reported_as_perfect():
    assert prf(Counter()) == {"precision": None, "recall": None, "f1": None}
    s = summarize([score_run(clip([], []))])
    assert "–" in report(s) and "1.000" not in report(s)


def test_intervals_need_enough_clips():
    one = score_run(clip([Event("red_light", 10, HERE)], [pred()]))
    miss = score_run(clip([Event("red_light", 10, HERE)], []))
    assert bootstrap([one] * 4)["recall"] is None
    lo, hi = bootstrap([one, miss] * 5)["recall"]
    assert lo < 0.5 < hi


def test_benchmark_runs_scores_and_reuses(tmp_path):
    clips, out, ran = tmp_path / "clips", tmp_path / "out", []
    clips.mkdir()
    (clips / "a.mp4").write_bytes(b"video")
    (clips / "scene_a.yaml").write_text("name: a\n")
    (clips / "a.yaml").write_text("clip: a.mp4\nscene: scene_a.yaml\nduration_s: 60\ncomplete: true\n"
                                  "events:\n  - {type: red_light, t: 10, where: [0.15, 0.15]}\n")

    def run_clip(video, scene, d):
        ran.append(video)
        d.mkdir(parents=True)
        (d / "tracks.jsonl").write_text(json.dumps(
            {"t": 10.0, "signal": "red", "tracks": [{"id": 1, "root": 1, "cls": "car", "box": BOX}]}) + "\n")
        (d / "violations.jsonl").write_text(json.dumps(pred()) + "\n")
        (d / "stats.json").write_text(json.dumps({"size": [1000, 1000], "rules": ["red_light"]}))

    quiet = lambda *_: None
    assert benchmark(clips, out, RuntimeCfg(), run_clip, log=quiet)["all"]["tp"] == 1
    benchmark(clips, out, RuntimeCfg(), run_clip, log=quiet)
    assert len(ran) == 1 and (out / "report.md").is_file()  # nothing changed: reused
    (clips / "a.mp4").unlink()
    with pytest.raises(SystemExit, match="not next to"):
        benchmark(clips, out, RuntimeCfg(), run_clip, log=quiet)
