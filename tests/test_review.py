import csv
import io
import json
import threading

import pytest

from roadwarden.ledger import Ledger, verify
from roadwarden.review import ReviewError, decide, find_runs, load_cases, summary, to_csv, wilson


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "runs" / "cam1"
    root.mkdir(parents=True)
    led = Ledger(root)
    for i, plate in enumerate(["TS09EA1234", None]):
        d = root / "evidence" / str(i)
        d.mkdir(parents=True)
        (d / "snapshot.jpg").write_bytes(b"img%d" % i)
        led.append({"type": "red_light", "track_id": i, "t": 1.0, "confidence": 0.9, "source": {"name": "a.mp4"},
                    "details": {"plate": plate}}, [d / "snapshot.jpg"])
    return root


def test_decisions_are_appended_and_the_ledger_still_verifies(run):
    assert find_runs(run.parent) == [run]
    a, b = load_cases(run)
    decide(a, "approved", "Asha", plate="ts09 ea 1234")
    decide(b, "rejected", "Asha", reason="Evidence unclear")
    a, b = load_cases(run)
    assert (a.status, a.plate, b.status) == ("approved", "TS09EA1234", "rejected")
    decide(a, "reopened", "Ravi")
    a = load_cases(run)[0]
    assert a.status == "pending" and len(a.history) == 2  # the first decision stays on record
    assert verify(run)["ok"] and verify(run)["entries"] == 5


@pytest.mark.parametrize("kw,msg", [
    (dict(decision="approved", reviewer=" ", plate="TS09EA1234"), "name"),
    (dict(decision="approved", reviewer="A"), "Enter the plate"),
    (dict(decision="approved", reviewer="A", plate="XX12AB1234"), "state"),
    (dict(decision="approved", reviewer="A", plate="TS09EA1234", no_plate=True), "not both"),
    (dict(decision="rejected", reviewer="A"), "reason"),
    (dict(decision="rejected", reviewer="A", reason="Other (see note)"), "note"),
])
def test_incomplete_decisions_are_refused(run, kw, msg):
    with pytest.raises(ReviewError, match=msg):
        decide(load_cases(run)[1], **kw)
    assert verify(run)["entries"] == 2  # nothing written


def test_altered_evidence_cannot_be_approved(run):
    (run / "evidence" / "0" / "snapshot.jpg").write_bytes(b"edited")
    with pytest.raises(ReviewError, match="altered"):
        decide(load_cases(run)[0], "approved", "A", plate="TS09EA1234")


def test_second_reviewer_with_an_old_view_is_stopped(run):
    mine, theirs = load_cases(run)[0], load_cases(run)[0]
    decide(theirs, "rejected", "Ravi", reason="Evidence unclear")
    with pytest.raises(ReviewError, match="Someone else"):
        decide(mine, "approved", "Asha", plate="TS09EA1234")


def test_file_paths_cannot_leave_the_run_folder(run):
    (run.parent / "clip.mp4").write_bytes(b"secret")
    line = json.loads((run / "ledger.jsonl").read_text().splitlines()[0])
    line["files"] = {"../clip.mp4": "0" * 64}
    (run / "ledger.jsonl").write_text(json.dumps(line) + "\n")
    c = load_cases(run)[0]
    assert c.file("clip.mp4") is None and c.altered_files() == ["../clip.mp4"]


def test_parallel_writers_keep_one_chain(tmp_path):
    ts = [threading.Thread(target=lambda: [Ledger(tmp_path).append({"type": "x"}) for _ in range(5)]) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    r = verify(tmp_path)
    assert r["ok"] and r["entries"] == 20


def test_signed_ledger_refuses_unsigned_decisions(tmp_path, monkeypatch):
    monkeypatch.delenv("ROADWARDEN_LEDGER_KEY", raising=False)
    Ledger(tmp_path, key="k").append({"type": "x"})
    with pytest.raises(PermissionError):
        Ledger(tmp_path).append({"type": "y"})


def test_summary_and_csv(run):
    a, b = load_cases(run)
    decide(a, "approved", "A", plate="TS09EA1235", note="=HYPERLINK(1)")
    s = summary(load_cases(run))
    assert s["by_type"]["red_light"]["precision"] == 1.0 and s["pending"] == 1
    assert (s["auto_plates_checked"], s["auto_plates_kept"]) == (1, 0)  # the reviewer corrected it
    rows = list(csv.DictReader(io.StringIO(to_csv(load_cases(run)))))
    assert rows[0]["note"] == "'=HYPERLINK(1)" and rows[0]["automatic_plate"] == "TS09EA1234"
    assert rows[1]["plate"] == ""
    lo, hi = wilson(1, 1)
    assert lo < 0.3 and hi == pytest.approx(1.0)


def test_app_review_flow(run, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import roadwarden

    monkeypatch.setattr("sys.argv", ["app.py", "--runs", str(run.parent)])
    at = AppTest.from_file(str(Path(roadwarden.__file__).parent / "app.py"), default_timeout=30).run()
    assert not at.exception
    button = lambda label: next(b for b in at.button if b.label == label)
    button("Approve violation").click().run()
    assert "name" in at.error[0].value and verify(run)["entries"] == 2
    at.sidebar.text_input[0].input("Asha").run()
    button("Approve violation").click().run()
    assert not at.exception and load_cases(run)[0].status == "approved"
    assert load_cases(run)[1].status == "pending"
    for page in ("Analytics", "Audit"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    button("Check all evidence").click().run()
    assert "intact" in at.success[0].value
