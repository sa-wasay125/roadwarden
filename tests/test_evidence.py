import json

import cv2
import numpy as np
import pytest

from roadwarden.ledger import Ledger, verify
from roadwarden.privacy import anonymize


# ------------------------------------------------------------------ ledger
def _ledger(tmp_path, n=3, key=None):
    led = Ledger(tmp_path, key=key)
    for i in range(n):
        f = tmp_path / f"ev{i}.bin"
        f.write_bytes(bytes([i]) * 100)
        led.append({"type": "red_light", "track_id": i}, [f])
    return led


def test_ledger_verifies_and_continues_chain(tmp_path):
    _ledger(tmp_path)
    r = verify(tmp_path)
    assert r["ok"] and r["entries"] == 3
    led = Ledger(tmp_path)  # reopen: continues, not restarts
    (tmp_path / "x.bin").write_bytes(b"x")
    led.append({"type": "overspeed"}, ["x.bin"])
    assert verify(tmp_path)["ok"] and verify(tmp_path)["entries"] == 4


def _lines(tmp_path):
    return (tmp_path / "ledger.jsonl").read_text().splitlines()


@pytest.mark.parametrize("attack,expect", [
    ("edit", "changed after it was written"),
    ("delete", "chain broken"),
    ("reorder", "chain broken"),
    ("file", "was modified"),
    ("missing", "is missing"),
])
def test_ledger_detects_tampering(tmp_path, attack, expect):
    _ledger(tmp_path)
    lines = _lines(tmp_path)
    if attack == "edit":
        e = json.loads(lines[1])
        e["record"]["type"] = "overspeed"
        lines[1] = json.dumps(e)
    elif attack == "delete":
        del lines[1]
    elif attack == "reorder":
        lines[1], lines[2] = lines[2], lines[1]
    elif attack == "file":
        (tmp_path / "ev1.bin").write_bytes(b"edited")
    elif attack == "missing":
        (tmp_path / "ev2.bin").unlink()
    (tmp_path / "ledger.jsonl").write_text("\n".join(lines) + "\n")
    r = verify(tmp_path)
    assert not r["ok"] and any(expect in p for p in r["problems"]), r["problems"]


def test_rebuilt_chain_fails_hmac_without_the_key(tmp_path):
    _ledger(tmp_path, key="secret")
    assert verify(tmp_path, key="secret")["ok"]
    # an attacker rewrites everything consistently but doesn't have the key
    (tmp_path / "ledger.jsonl").unlink()
    _ledger(tmp_path, key="guess")
    r = verify(tmp_path, key="secret")
    assert not r["ok"] and any("HMAC" in p for p in r["problems"])


def test_ledger_with_relative_run_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs" / "x" / "evidence").mkdir(parents=True)
    f = tmp_path / "runs" / "x" / "evidence" / "clip.mp4"
    f.write_bytes(b"clip")
    led = Ledger("runs/x")
    e = led.append({"type": "red_light"}, ["runs/x/evidence/clip.mp4"])
    assert list(e["files"]) == ["evidence/clip.mp4"]
    assert verify("runs/x")["ok"]


# ------------------------------------------------------------------ privacy
def _textured(h=240, w=320):
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_anonymize_blurs_heads_and_plates_except_kept():
    img = _textured()
    people = [(1, (20, 20, 80, 200)), (2, (200, 20, 260, 200))]
    plates = [(30, 210, 70, 225), (210, 210, 250, 225)]
    out = anonymize(img, people, plates, keep_head_ids={2}, keep_plate_in=(190, 0, 320, 240))
    changed = lambda b: np.abs(out[b[1]:b[3], b[0]:b[2]].astype(int) - img[b[1]:b[3], b[0]:b[2]]).mean() > 20
    assert changed((35, 25, 65, 50))  # person 1 head blurred
    assert not changed((215, 25, 245, 50))  # person 2 head kept
    assert changed((32, 212, 68, 223))  # other plate blurred
    assert not changed((212, 212, 248, 223))  # offender's plate kept
    assert not changed((100, 100, 180, 180))  # the rest untouched
    assert np.array_equal(img, _textured())  # input not modified


# ------------------------------------------------------------------ end to end
def test_run_writes_blurred_evidence_and_a_verifiable_ledger(tmp_path):
    from roadwarden.cli import main
    from roadwarden.config import RuntimeCfg
    from roadwarden.pipeline import run
    from roadwarden.rules.base import Rule, Violation
    from roadwarden.tracks import Detection

    fps, n = 10, 80
    src = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(n):
        vw.write(_textured())
    vw.release()

    def detector(frame):
        x = 40 + 2 * detector.i
        detector.i += 1
        return [Detection(1, "car", (x, 120, x + 80, 200), 0.9),
                Detection(2, "person", (250, 40, 290, 200), 0.9)], None
    detector.i = 0

    class FireAt(Rule):
        name = "test"

        def update(self, ctx):
            if ctx.idx == 40 and 1 in {tr.id for tr in ctx.tracks}:
                return [Violation("red_light", 1, 3.5, ctx.idx, 0.99, "car", (0, 0, 1, 1))]
            return []

    cfg = RuntimeCfg(preroll_s=1.0, postroll_s=1.0)
    stats = run(str(src), _scene(), cfg, tmp_path / "out", rules=[FireAt()],
                detector=detector, write_video=False)
    assert len(stats.violations) == 1
    ev = list((tmp_path / "out" / "evidence").iterdir())
    assert len(ev) == 1 and {p.name for p in ev[0].iterdir()} == {"clip.mp4", "snapshot.jpg"}
    entry = json.loads((tmp_path / "out" / "ledger.jsonl").read_text())
    # clip: 1 s before the violation moment (t=3.5 -> frame 25) to 1 s after confirmation (frame 40 -> 50)
    assert entry["record"]["source"]["frames"] == [25, 50]
    assert entry["record"]["privacy"]["faces_blurred"] is True
    cap = cv2.VideoCapture(str(ev[0] / "clip.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 26
    with pytest.raises(SystemExit) as e:
        main(["verify", str(tmp_path / "out")])
    assert e.value.code == 0
    (ev[0] / "snapshot.jpg").write_bytes(b"tampered")
    with pytest.raises(SystemExit) as e:
        main(["verify", str(tmp_path / "out")])
    assert e.value.code == 1


def _scene():
    from roadwarden.config import load_scene
    from pathlib import Path

    return load_scene(Path(__file__).resolve().parents[1] / "configs" / "scene_sample.yaml")


def _capture(people_per_frame):
    from roadwarden.evidence import BufFrame, Capture
    from roadwarden.rules.base import Violation

    ok, enc = cv2.imencode(".png", _textured())
    v = Violation("no_helmet", 7, 0.0, 0, 0.99, "person", (0, 0, 1, 1))
    return Capture(v, "k", 0, [BufFrame(i, i / 10, enc.tobytes(), p, dict(p))
                               for i, p in enumerate(people_per_frame)])


def test_sweep_covers_every_frame_and_brief_tracking_gaps(tmp_path):
    from roadwarden.evidence import EvidenceRecorder

    calls = []

    def sweep(img):
        calls.append(1)
        return [(200, 20, 240, 120)]  # someone the tracker never found

    person = (3, (20, 20, 60, 120))
    rec = EvidenceRecorder(tmp_path, 10, person_sweep=sweep)
    out = rec._people(_capture([[] if i == 4 else [person] for i in range(10)]))  # track 3 lost on frame 4
    assert len(calls) == 4  # frames 0, 3, 6 and 9; the 6 in between reuse them
    assert all(None in {t for t, _ in p} for p in out)
    assert 3 in {t for t, _ in out[4]}


def test_offender_head_stays_visible_even_when_moving_fast(tmp_path):
    from roadwarden.evidence import EvidenceRecorder

    pos = [(10 + 25 * i, 40, 50 + 25 * i, 180) for i in range(7)]  # over half a body width per frame
    c = _capture([[(7, b)] for b in pos])
    it = iter([0, 3, 6])
    # the sweep sees the rider too, plus a partial box around just their upper body
    rec = EvidenceRecorder(tmp_path, 10, person_sweep=lambda im: [
        (b := pos[next(it)]), (b[0], b[1], b[2], b[1] + 60)])
    for f, people in zip(c.frames, rec._people(c)):
        img = rec._render(c, f, people=people)[28:]
        x1, y1, x2, _ = map(int, f.people[0][1])
        head = (slice(y1 + 4, y1 + 30), slice(x1 + 4, x2 - 4))
        assert np.abs(img[head].astype(int) - f.image()[head]).mean() < 5, f.idx


def test_backend_falls_back_and_rejects_typos(monkeypatch):
    from roadwarden import accel

    monkeypatch.setattr(accel.importlib.util, "find_spec", lambda name: None)
    assert accel.resolve("w/x.pt", "auto") == "w/x.pt"  # OpenVINO not installed
    assert accel.resolve("w/x.pt", "pytorch") == "w/x.pt"
    with pytest.raises(ValueError):
        accel.resolve("w/x.pt", "openvno")
