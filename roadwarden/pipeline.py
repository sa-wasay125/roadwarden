"""Frame loop: detect -> track -> smooth -> signal -> rules -> overlay -> outputs.

Day 1 wires detection, tracking, smoothing, signal state and overlays. Violation
rules plug in through the `rules` list (Day 2+): each rule has
`update(ctx) -> list[Violation]`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import RuntimeCfg, Scene, homography
from .overlay import draw_hud, draw_scene, draw_tracks, draw_violations
from .signal import SignalReader
from .tracks import Detection, Track, TrackStore
from .video import H264Writer, VideoSource


@dataclass
class FrameContext:
    idx: int
    t: float
    frame: object
    size: tuple[int, int]
    dets: list[Detection]
    tracks: list[Track]
    signal: str
    signal_since: float
    scene: Scene
    H: object = None
    extras: dict = field(default_factory=dict)


@dataclass
class RunStats:
    frames: int = 0
    seconds: float = 0.0
    unique_tracks: set = field(default_factory=set)
    violations: list = field(default_factory=list)
    suggested: int = 0  # how many of them came from the second opinion

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0

    def as_dict(self) -> dict:
        return {"frames": self.frames, "processing_s": round(self.seconds, 2),
                "fps": round(self.fps, 2), "unique_tracks": len(self.unique_tracks),
                "violations": len(self.violations), "suggested_by_second_opinion": self.suggested}


class Engine:
    """Per-frame core shared by the video pipeline and the simulator:
    tracks -> smoothing -> signal -> rules. `scene` must already be in pixels."""

    def __init__(self, scene: Scene, rules: list | None = None, size=(0, 0)):
        self.scene = scene
        self.H = homography(scene.speed) if scene.speed else None
        self.store = TrackStore()
        self.signal = SignalReader(scene.signal)
        self.rules = rules or []
        self.size = size
        self.flagged: dict[tuple[str, int], int] = {}  # (violation, physical vehicle) -> track that was flagged

    def step(self, idx: int, t: float, frame, dets: list[Detection], lights=None):
        live = self.store.update(dets, t)
        sig = self.signal.update(frame, t, lights)
        ctx = FrameContext(idx, t, frame, self.size, dets, live, sig, self.signal.since_t,
                           self.scene, self.H)
        found = []
        for rule in self.rules:
            for v in rule.update(ctx):
                tr = self.store.tracks.get(v.track_id)
                # one offence, one case: the same vehicle under a new track ID is not flagged again
                if self.flagged.setdefault((v.type, tr.root if tr else v.track_id), v.track_id) == v.track_id:
                    found.append(v)
        return ctx, found


def run(source: str, scene: Scene, cfg: RuntimeCfg, out_dir: str | Path,
        rules: list | None = None, detector=None, write_video: bool = True,
        max_frames: int | None = None, plate_reader=None, evidence: bool = True,
        second_opinion=None) -> RunStats:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vs = VideoSource(source, stride=cfg.frame_stride)
    sc = scene.to_pixels(vs.w, vs.h)
    sweep = None
    if detector is None:
        from .detector import Detector

        detector = Detector(cfg.model, cfg.imgsz, cfg.conf, cfg.tracker, cfg.device, cfg.backend)
        if evidence and cfg.privacy_blur and cfg.privacy_sweep:
            from .privacy import PersonSweep

            sweep = PersonSweep(cfg.model, device=cfg.device, backend=cfg.backend)
    engine = Engine(sc, rules, (vs.w, vs.h))
    vlog = (out / "violations.jsonl").open("w")
    writer = H264Writer(out / "annotated.mp4", vs.fps / vs.stride, (vs.w, vs.h)) if write_video else None
    stats = RunStats()
    tlog = (out / "tracks.jsonl").open("w")
    roots: dict[int, int] = {}  # track ID -> first ID of the same vehicle
    flagged: set[int] = set()  # tracks stay highlighted for the rest of the clip
    recorder = None
    if evidence:
        from .evidence import EvidenceRecorder

        recorder = EvidenceRecorder(out, vs.fps / vs.stride, cfg.preroll_s, cfg.postroll_s,
                                    privacy=cfg.privacy_blur,
                                    plate_detector=plate_reader.detector if plate_reader is not None else None,
                                    person_sweep=sweep)
    t0 = time.perf_counter()
    try:
        for idx, t, frame in vs:
            dets, lights = detector(frame)
            ctx, found = engine.step(idx, t, frame, dets, lights)
            live, sig = ctx.tracks, ctx.signal
            if plate_reader is not None:
                plate_reader.update(idx, frame, live)
            if second_opinion is not None:
                second_opinion.update(ctx)
                roots.update({tr.id: tr.root for tr in live})
            if recorder is not None:
                recorder.push(idx, t, frame, dets, live, found)
            for v in found:
                stats.violations.append(v)
                vlog.write(json.dumps(v.to_dict()) + "\n")
            flagged |= {v.track_id for v in found}
            stats.frames += 1
            stats.unique_tracks.update(tr.id for tr in live)
            tlog.write(json.dumps({"f": idx, "t": round(t, 3), "signal": sig, "tracks": [
                {"id": tr.id, "root": tr.root, "cls": tr.stable_cls, "box": [round(v, 1) for v in tr.box],
                 "pos": [round(v, 1) for v in tr.pos], "vel": [round(v, 1) for v in tr.vel]}
                for tr in live]}) + "\n")
            if writer:
                vis = frame.copy()
                draw_scene(vis, sc, sig)
                draw_tracks(vis, live, flagged)
                draw_violations(vis, stats.violations, live)
                draw_hud(vis, stats.frames / max(time.perf_counter() - t0, 1e-6), len(live), idx)
                writer.write(vis)
            if max_frames and stats.frames >= max_frames:
                break
    except KeyboardInterrupt:  # the normal way to stop a live camera: still finish evidence and ledger
        print("stopped: finishing evidence and ledger")
    finally:
        stats.seconds = time.perf_counter() - t0
        tlog.close()
        vlog.close()
        if writer:
            writer.close()
    captures = recorder.close() if recorder is not None else []
    if second_opinion is not None:
        unsure: dict[str, set[int]] = {}
        for r in engine.rules:
            unsure.setdefault(r.name, set()).update(getattr(r, "borderline", ()))
        extra = second_opinion.finish(stats.violations, roots, unsure)
        if extra and recorder is not None:
            captures += _capture_later(out, source, cfg, extra, plate_reader, sweep, len(stats.violations))
        stats.violations += extra
        stats.suggested = len(extra)
        if plate_reader is None:
            _write_violations(out, stats.violations)
    if plate_reader is not None:  # plates are decided once all frames of a vehicle are in
        for v in stats.violations:
            pv = plate_reader.verdict(v.details.get("bike_track_id", v.track_id))
            v.details.update(plate=pv.plate, plate_status=pv.status, plate_reads=pv.n_reads,
                             plate_agreement=round(pv.agreement, 3), plate_reason=pv.reason)
        _write_violations(out, stats.violations)
    if recorder is not None:
        _ledger(out, source, captures, cfg)
    speeds = {tid: s for r in engine.rules for tid, s in getattr(r, "speeds", {}).items()}
    (out / "stats.json").write_text(json.dumps(
        {**stats.as_dict(), "size": [vs.w, vs.h], "rules": [r.name for r in engine.rules], "speeds": speeds}, indent=2))
    return stats


def _write_violations(out: Path, violations) -> None:
    with (out / "violations.jsonl").open("w") as f:
        f.writelines(json.dumps(v.to_dict()) + "\n" for v in violations)


def _capture_later(out: Path, source, cfg: RuntimeCfg, violations, plate_reader, sweep, n0: int) -> list:
    """Evidence for cases suggested after the run: read the video again, only around those moments."""
    from .evidence import EvidenceRecorder

    if not Path(str(source)).is_file():
        print("live source: suggested cases have no evidence clip, so they are only in violations.jsonl")
        return []
    vs = VideoSource(source, stride=cfg.frame_stride)
    rec = EvidenceRecorder(out, vs.fps / vs.stride, cfg.preroll_s, cfg.postroll_s, privacy=cfg.privacy_blur,
                           plate_detector=plate_reader.detector if plate_reader is not None else None,
                           person_sweep=sweep)
    rec.n = n0
    todo = {}
    for v in violations:
        todo.setdefault(v.frame_idx, []).append(v)
    with (out / "tracks.jsonl").open() as rows:
        for (idx, t, frame), row in zip(vs, rows):
            if any(v.t - cfg.preroll_s - 0.5 <= t <= v.t + cfg.postroll_s + 0.5 for v in violations):
                dets = [Detection(x["id"], x["cls"], tuple(x["box"]), 1.0) for x in json.loads(row)["tracks"]]
                rec.push(idx, t, frame, dets, [], todo.get(idx, []))
    return rec.close()


def _ledger(out: Path, source, captures, cfg: RuntimeCfg) -> None:
    """One hash-chained ledger entry per violation, with its evidence files and the source video."""
    from .ledger import Ledger, sha256_file

    if not captures:
        return
    src = Path(str(source))
    src_info = {"name": src.name}
    if src.is_file():
        src_info["sha256"] = sha256_file(src)
    ledger = Ledger(out)
    for c in captures:
        rec = c.violation.to_dict()
        rec["source"] = dict(src_info, frames=list(c.frame_range))
        rec["privacy"] = {"faces_blurred": bool(cfg.privacy_blur),
                          "plates_blurred": bool(cfg.privacy_blur and c.plates_blurred),
                          "kept_visible": ["offending vehicle plate"] +
                          (["offending rider head"] if c.violation.type == "no_helmet" else [])}
        ledger.append(rec, c.files)
