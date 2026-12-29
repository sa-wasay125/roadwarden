"""Web API: send a video, get back cases with evidence. Start it with `roadwarden serve`.

  * Every request needs a key (`Authorization: Bearer ...`), checked before the upload is read.
  * Videos are processed one at a time, on this computer. An uploaded video is unblurred footage, so it is
    deleted as soon as its run ends; only the blurred evidence stays.
  * There is no way to approve a case here, on purpose: a person does that in the control room.
"""
from __future__ import annotations

import hmac
import json
import math
import os
import queue
import re
import secrets
import shutil
import threading
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer

from .review import Case, find_runs, load_cases

KEY_ENV = "ROADWARDEN_API_KEY"
OPEN = {"/health", "/docs", "/openapi.json"}
MB = 1024 * 1024


def is_video(head: bytes) -> bool:
    """MP4/MOV, MKV/WebM or AVI by content. Playlists and other text formats can make FFmpeg open other files."""
    return head[4:8] == b"ftyp" or head[:4] == b"\x1aE\xdf\xa3" or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")


def check_scene(path: Path) -> None:
    """Raise ValueError with a readable reason if the scene file can't be used."""
    from .config import homography, load_scene

    try:
        s = load_scene(path).to_pixels(1280, 720)
        if s.speed:
            homography(s.speed)
        nums = json.dumps(asdict(s))
    except Exception as e:
        raise ValueError(f"scene file not usable: {type(e).__name__}: {e}") from None
    if "NaN" in nums or "Infinity" in nums:
        raise ValueError("scene file not usable: a coordinate is not a number")
    if not (s.stop_line or s.lanes or s.speed or s.parking_zones):
        raise ValueError("scene file has no stop line, lanes, speed area or parking zone: nothing to check")


class Jobs:
    """A queue on disk (`<runs>/api/<id>/job.json`) and one worker thread."""

    def __init__(self, runs: Path, process, max_waiting: int = 20):
        self.dir, self.process, self.max_waiting = runs / "api", process, max_waiting
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        for f in self.dir.glob("*/job.json"):  # left over from a server that stopped mid-run
            if json.loads(f.read_text())["status"] in ("queued", "running"):
                self._set(f.parent, status="failed", error="the server stopped before this finished: send it again")
            shutil.rmtree(f.parent / "upload", ignore_errors=True)
        threading.Thread(target=self._work, daemon=True, name="jobs").start()

    def _set(self, d: Path, **kw) -> dict:
        with self.lock:
            f = d / "job.json"
            job = {**(json.loads(f.read_text()) if f.exists() else {}), **kw}
            tmp = d / "job.tmp"
            tmp.write_text(json.dumps(job, indent=1))
            tmp.replace(f)  # never a half-written file
            return job

    def get(self, jid: str) -> dict | None:
        f = self.dir / jid / "job.json"
        return json.loads(f.read_text()) if re.fullmatch(r"[0-9a-f]{16}", jid) and f.exists() else None

    def all(self) -> list[dict]:
        return sorted((json.loads(f.read_text()) for f in self.dir.glob("*/job.json")), key=lambda j: j["created_utc"])

    def add(self, name: str, video, scene: bytes) -> dict:
        if self.q.qsize() >= self.max_waiting:
            raise HTTPException(429, "too many videos waiting: try again later")
        jid = secrets.token_hex(8)
        d = self.dir / jid
        (d / "upload").mkdir(parents=True)
        try:
            (d / "upload/scene.yaml").write_bytes(scene)
            try:
                check_scene(d / "upload/scene.yaml")
            except ValueError as e:
                raise HTTPException(422, str(e)) from None
            safe = re.sub(r"[^\w.-]+", "_", Path(name or "video").name)[-80:].lstrip(".") or "video"
            with (d / "upload" / f"v_{safe}").open("wb") as out:
                shutil.copyfileobj(video, out, MB)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        job = self._set(d, id=jid, status="queued", video=safe, created_utc=_now(), error=None, result=None)
        self.q.put((d, f"v_{safe}"))
        return job

    def _work(self):
        while True:
            d, name = self.q.get()
            try:
                self._set(d, status="running", started_utc=_now())
                res = self.process(d / "upload" / name, d / "upload/scene.yaml", d / "run")
                self._set(d, status="done", result=res, finished_utc=_now())
            except (Exception, SystemExit) as e:  # one bad video must not stop the queue
                traceback.print_exc()
                self._set(d, status="failed", finished_utc=_now(),
                          error="the video can't be read" if isinstance(e, FileNotFoundError) else f"{type(e).__name__}: {e}")
            finally:
                shutil.rmtree(d / "upload", ignore_errors=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Pipeline:
    """The real thing: models are loaded on the first video, then reused."""

    def __init__(self, cfg):
        self.cfg, self.models = cfg, None

    def __call__(self, video: Path, scene: Path, out: Path) -> dict:
        from .cli import _models, _second_opinion
        from .config import load_scene
        from .pipeline import run
        from .rules import default_rules

        if self.models is None:
            self.models = (*_models(self.cfg), _second_opinion(self.cfg))
        helmet, plates, opinion = self.models
        for m in (plates, opinion):
            if m is not None:
                m.reset()
        sc = load_scene(scene)
        return run(str(video), sc, self.cfg, out, plate_reader=plates, second_opinion=opinion, write_video=False,
                   rules=default_rules(sc, self.cfg.sprt_alpha, self.cfg.sprt_beta, helmet_model=helmet)).as_dict()


class Gate:
    """Key and size checks on the raw request, before any of the body is read or stored."""

    def __init__(self, app, key: str, max_bytes: int):
        self.app, self.key, self.max = app, key.encode(), max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] not in OPEN:
            h = {k.lower(): v for k, v in scope["headers"]}
            kind, _, given = h.get(b"authorization", b"").partition(b" ")
            problem = None
            if kind.lower() != b"bearer" or not hmac.compare_digest(given.strip(), self.key):
                problem = (401, "missing or wrong key: send 'Authorization: Bearer <key>'")
            elif scope["method"] == "POST" and not h.get(b"content-length", b"").isdigit():
                problem = (411, "Content-Length is required")
            elif int(h.get(b"content-length") or 0) > self.max:
                problem = (413, f"upload is larger than {self.max // MB} MB")
            if problem:
                return await JSONResponse({"detail": problem[1]}, problem[0])(scope, receive, send)
        await self.app(scope, receive, send)


def describe(c: Case) -> dict:
    r = c.rec
    return {"id": c.id, "run": c.run.name if c.run.name != "run" else c.run.parent.name, "type": c.type, "status": c.status,
            "time_s": r["t"], "confidence": r["confidence"], "vehicle": r.get("cls"), "video": r.get("source", {}).get("name"),
            "plate": c.plate, "plate_checked_by_person": c.status == "approved", "details": r.get("details", {}),
            "files": [n for n in ("clip.mp4", "snapshot.jpg") if c.file(n)]}


def create_app(runs: str | Path, key: str, process, max_mb: int = 2048) -> FastAPI:
    if len(key) < 16:
        raise ValueError(f"{KEY_ENV} must have at least 16 characters")
    runs = Path(runs).resolve()
    jobs = Jobs(runs, process)
    app = FastAPI(title="RoadWarden", version="0.1.0", redoc_url=None, dependencies=[Depends(HTTPBearer(auto_error=False))],
                  description="Send a traffic video, get back possible violations with evidence. A person decides every case.")
    app.add_middleware(Gate, key=key, max_bytes=max_mb * MB)

    def cases() -> list[Case]:
        return [c for r in find_runs(runs) for c in load_cases(r)]

    def case(cid: str) -> Case:
        c = next((c for c in cases() if c.id == cid), None)
        if c is None:
            raise HTTPException(404, "no such case")
        return c

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/v1/jobs", status_code=202, summary="Send a video and its scene file")
    def add_job(video: Annotated[UploadFile, File()], scene: Annotated[UploadFile, File()]):
        head = video.file.read(16)
        video.file.seek(0)
        if not is_video(head):
            raise HTTPException(415, "send an MP4, MOV, MKV, WebM or AVI video")
        text = scene.file.read(64 * 1024 + 1)
        if len(text) > 64 * 1024:
            raise HTTPException(413, "scene file is larger than 64 KB")
        return jobs.add(video.filename, video.file, text)

    @app.get("/v1/jobs")
    def list_jobs():
        return jobs.all()

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        run = jobs.dir / job_id / "run"
        found = load_cases(run) if job["status"] == "done" and (run / "ledger.jsonl").exists() else []
        return {**job, "cases": [describe(c) for c in found]}

    @app.get("/v1/jobs/{job_id}/verify", summary="Check that no evidence was altered")
    def verify_job(job_id: str):
        from .ledger import verify

        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        if job["status"] != "done":
            raise HTTPException(409, f"this job is {job['status']}: there is nothing to check")
        if not job["result"]["violations"] and not (jobs.dir / job_id / "run/ledger.jsonl").exists():
            return {"ok": True, "entries": 0, "problems": [], "signed": False, "head": None}  # no cases, so no ledger
        rep = verify(jobs.dir / job_id / "run")
        return {"ok": rep["ok"], "entries": rep.get("entries", 0), "problems": rep.get("problems", []),
                "signed": bool(rep.get("signed")), "head": rep.get("head")}

    @app.get("/v1/cases")
    def list_cases(status: Annotated[str | None, Query(pattern="^(pending|approved|rejected)$")] = None,
                   type: str | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                   offset: Annotated[int, Query(ge=0)] = 0):
        hit = [c for c in cases() if status in (None, c.status) and type in (None, c.type)]
        return {"total": len(hit), "cases": [describe(c) for c in hit[offset:offset + limit]]}

    @app.get("/v1/cases/{case_id}")
    def get_case(case_id: str):
        c = case(case_id)
        return {**describe(c), "altered_files": c.altered_files(),
                "history": [{"time_utc": h["time_utc"], **{k: h["record"].get(k) for k in ("decision", "reviewer", "reason", "note")}}
                            for h in c.history]}

    @app.get("/v1/cases/{case_id}/{name}", response_class=FileResponse, summary="clip.mp4 or snapshot.jpg")
    def get_file(case_id: str, name: str):
        f = case(case_id).file(name) if name in ("clip.mp4", "snapshot.jpg") else None
        if f is None:
            raise HTTPException(404, "no such file")
        return FileResponse(f, headers={"Cache-Control": "no-store"})

    return app


def serve(runs: str, cfg, host: str, port: int, max_mb: int) -> None:
    import uvicorn

    key = os.environ.get(KEY_ENV)
    if not key:
        key = secrets.token_urlsafe(24)
        print(f"No {KEY_ENV} set. Key for this session: {key}", flush=True)
    uvicorn.run(create_app(runs, key, Pipeline(cfg), max_mb), host=host, port=port, server_header=False)
