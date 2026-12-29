import json
import sys

import numpy as np
import pytest

from roadwarden import second_opinion as so
from roadwarden.config import RuntimeCfg
from roadwarden.ledger import verify
from roadwarden.pipeline import run
from roadwarden.review import load_cases
from roadwarden.rules import TripleRidingRule, Violation
from roadwarden.sim import sim_scene
from roadwarden.tracks import Detection
from roadwarden.video import H264Writer


class FakeVLM:
    def __init__(self, z):
        self.z, self.calls = z, []

    def log_odds(self, image, question):
        self.calls.append((image.shape, question))
        return self.z


def bike(i, riders=2):
    y = 600 - 4 * i
    return [Detection(1, "motorcycle", (560, y - 90, 640, y), 0.8)] + \
        [Detection(10 + k, "person", (572 + 14 * k, y - 140, 612 + 14 * k, y - 20), 0.8) for k in range(riders)]


def go(tmp_path, z, riders=2, evidence=True, n=75):
    src = tmp_path / "v.mp4"
    w = H264Writer(src, 25, (1280, 720))
    for _ in range(n):
        w.write(np.full((720, 1280, 3), 90, np.uint8))
    w.close()
    it, vlm = iter(range(n)), FakeVLM(z)
    st = run(str(src), sim_scene(), RuntimeCfg(preroll_s=0.4, postroll_s=0.4), tmp_path / "out", write_video=False,
             rules=[TripleRidingRule()], detector=lambda f: (bike(next(it), riders), None), evidence=evidence,
             second_opinion=so.SecondOpinion(vlm))
    return st, vlm, tmp_path / "out"


def test_missed_case_is_suggested_with_evidence_and_marked(tmp_path):
    st, vlm, out = go(tmp_path, z=50)  # the counter sees two riders; the model is sure there are three
    assert len(vlm.calls) == 3 and st.suggested == 1
    c, = load_cases(out)
    assert c.suggested and c.type == "triple_riding" and c.status == "pending"
    assert c.file("clip.mp4") and c.file("snapshot.jpg") and verify(out)["ok"]
    assert json.loads((out / "violations.jsonl").read_text())["details"]["source"] == "second_opinion"


def test_no_suggestion_when_the_model_says_no(tmp_path):
    st, _, _ = go(tmp_path, z=-50)
    assert st.violations == []


def test_disagreement_is_noted_but_never_removes_a_case(tmp_path):
    st, _, _ = go(tmp_path, z=-50, riders=3)
    v, = st.violations
    assert v.details["second_opinion"]["verdict"] == "no violation" and "source" not in v.details


def test_works_without_evidence(tmp_path):
    st, _, out = go(tmp_path, z=50, evidence=False)
    assert st.suggested == 1 and not (out / "ledger.jsonl").exists()
    assert (out / "violations.jsonl").read_text().count("\n") == 1


def test_budget_and_borderline_limits():
    s = so.SecondOpinion(FakeVLM(-50), max_questions=2, types=("triple_riding", "no_helmet"))
    shot = {"score": 1, "t": 0, "idx": 0, "box": (0, 0, 9, 9), "cls": "person", "id": 5, "bike": 1, "img": np.zeros((9, 9, 3))}
    s.seen = {("no_helmet", 5): {"shots": [shot]}, ("no_helmet", 6): {"shots": [shot]}}
    new = s.finish([], {}, {"no_helmet": {5}})  # rider 6 was never in doubt, so nobody asks
    assert len(s.vlm.calls) == 1 and new[0].details["bike_track_id"] == 1
    v = Violation("triple_riding", 1, 0, 0, 0.9, "motorcycle", (0, 0, 1, 1))
    s.seen[("triple_riding", 1)] = {"shots": [shot] * 3}
    s.finish([v], {}, {})
    assert v.details["second_opinion"]["verdict"] == "not asked"  # over budget


def test_best_pictures_are_kept_apart_in_time():
    s = so.SecondOpinion(FakeVLM(0), shots=2)
    f = np.zeros((100, 100, 3), np.uint8)
    for i in range(50):
        s._keep(("t", 1), i, i / 25, i, (0, 0, 50, 50), f, (0, 0, 50, 50), "x", 1)
    t = [q["t"] for q in s.seen["t", 1]["shots"]]
    assert len(t) == 2 and max(t) == pytest.approx(49 / 25)


def test_verdicts_and_directions():
    t, h = so.QUESTIONS["triple_riding"], so.QUESTIONS["no_helmet"]
    assert t.verdict(t.p(50)) == "violation" and t.verdict(t.p(-50)) == "no violation"
    assert h.verdict(h.p(50)) == "no violation" and h.verdict(h.p(-50)) == "violation"  # "yes, wears one"


def test_openvino_usage_reporting_is_blocked():
    from roadwarden.accel import no_telemetry

    old = sys.modules.get("openvino_telemetry")
    try:
        no_telemetry()
        with pytest.raises(ImportError):
            import openvino_telemetry  # noqa: F401
    finally:
        sys.modules.pop("openvino_telemetry", None)
        if old:
            sys.modules["openvino_telemetry"] = old
