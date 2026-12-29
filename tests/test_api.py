import json
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("python_multipart")
from fastapi.testclient import TestClient  # noqa: E402

from roadwarden.api import Jobs, create_app  # noqa: E402
from roadwarden.ledger import Ledger  # noqa: E402

KEY = "k" * 24
MP4 = b"\0\0\0\x18ftypisom" + b"\0" * 100
SCENE = open("configs/scene_sample.yaml", "rb").read()


def fake(video, scene, out):
    """Stands in for the real pipeline: one case with two evidence files."""
    assert video.read_bytes()[4:8] == b"ftyp" and scene.exists()
    if b"BAD" in video.read_bytes():
        raise SystemExit("model exploded")
    if b"QUIET" in video.read_bytes():
        return {"frames": 5, "violations": 0}
    ev = out / "evidence"
    ev.mkdir(parents=True)
    (ev / "clip.mp4").write_bytes(b"clip")
    cv2.imwrite(str(ev / "snapshot.jpg"), np.zeros((8, 8, 3), np.uint8))
    Ledger(out).append({"type": "red_light", "t": 3.2, "confidence": 0.99, "cls": "car", "details": {"plate": "MH12AB1234"},
                        "source": {"name": video.name}}, [ev / "clip.mp4", ev / "snapshot.jpg"])
    return {"frames": 5, "violations": 1}


@pytest.fixture
def api(tmp_path):
    with TestClient(create_app(tmp_path, KEY, fake, max_mb=1)) as c:
        c.headers["Authorization"] = f"Bearer {KEY}"
        c.root = tmp_path
        yield c


def send(c, video=MP4, scene=SCENE, name="v.mp4"):
    return c.post("/v1/jobs", files={"video": (name, video), "scene": ("s.yaml", scene)})


def wait(c, jid):
    for _ in range(200):
        j = c.get(f"/v1/jobs/{jid}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_video_to_case_and_the_upload_is_deleted(api):
    r = send(api, name="../../evil name.mp4")
    assert r.status_code == 202
    j = wait(api, r.json()["id"])
    assert j["status"] == "done" and j["cases"][0]["plate"] == "MH12AB1234" and not j["cases"][0]["plate_checked_by_person"]
    deadline = time.time() + 2
    while (d := api.root / "api" / j["id"] / "upload").exists() and time.time() < deadline:
        time.sleep(0.02)
    assert not d.exists() and not list(api.root.parent.glob("evil*"))
    cid = j["cases"][0]["id"]
    assert api.get(f"/v1/cases/{cid}/clip.mp4").content == b"clip"
    assert api.get(f"/v1/cases/{cid}/job.json").status_code == 404
    assert api.get("/v1/cases", params={"status": "approved"}).json()["total"] == 0
    assert api.get("/v1/cases", params={"type": "red_light"}).json()["total"] == 1
    assert api.get(f"/v1/jobs/{j['id']}/verify").json()["ok"]
    next((api.root / "api" / j["id"]).rglob("clip.mp4")).write_bytes(b"edited")
    assert not api.get(f"/v1/jobs/{j['id']}/verify").json()["ok"]
    assert api.get(f"/v1/cases/{cid}").json()["altered_files"]


def test_every_route_needs_the_key(api):
    paths = [r for r in api.get("/openapi.json").json()["paths"] if r != "/health"]
    assert len(paths) >= 6
    for h in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {KEY}"}):
        api.headers.pop("Authorization", None)
        for p in paths:
            assert api.get(p, headers=h).status_code == 401
        assert api.post("/v1/jobs", headers=h, content=b"x").status_code == 401
    assert api.get("/health").json() == {"ok": True}


def test_bad_uploads_are_refused_and_leave_nothing(api):
    assert send(api, video=b"#EXTM3U\nfile:///etc/passwd\n").status_code == 415
    assert send(api, scene=b"name: x").status_code == 422
    assert send(api, scene=b"lanes: 5").status_code == 422
    assert send(api, scene=b"stop_line: {p1: [.nan, 0], p2: [1, 1], approach_point: [0, 1]}").status_code == 422
    assert send(api, scene=b"a: [" * 9).status_code == 422
    assert send(api, video=MP4 + b"0" * 2_000_000).status_code == 413
    assert api.post("/v1/jobs", content=(b"x" for _ in range(3))).status_code == 411
    assert not list((api.root / "api").iterdir()) and api.get("/v1/jobs/..%2f..").status_code == 404


def test_one_bad_video_does_not_stop_the_queue(api):
    a, b = send(api, video=MP4 + b"BAD").json()["id"], send(api).json()["id"]
    assert "exploded" in wait(api, a)["error"] and wait(api, b)["status"] == "done"


def test_verify_without_cases_and_with_a_deleted_ledger(api):
    q, b, n = (wait(api, send(api, video=MP4 + x).json()["id"])["id"] for x in (b"QUIET", b"BAD", b""))
    assert api.get(f"/v1/jobs/{q}/verify").json()["ok"]
    assert api.get(f"/v1/jobs/{b}/verify").status_code == 409
    next((api.root / "api" / n).rglob("ledger.jsonl")).unlink()
    assert not api.get(f"/v1/jobs/{n}/verify").json()["ok"]


def test_interrupted_jobs_are_reported_and_cleaned(tmp_path):
    d = tmp_path / "api" / ("a" * 16)
    (d / "upload").mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"id": "a" * 16, "status": "running", "created_utc": "x"}))
    j = Jobs(tmp_path, fake).get("a" * 16)
    assert j["status"] == "failed" and not (d / "upload").exists()


def test_short_keys_are_refused(tmp_path):
    with pytest.raises(ValueError):
        create_app(tmp_path, "abc", fake)
