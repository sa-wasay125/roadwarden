"""Run the pipeline on every labelled clip in a folder, then score it (`roadwarden benchmark data/clips`)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .annotations import check_dir, load
from .config import RuntimeCfg, load_scene
from .evaluate import load_run, report, score_run, summarize

VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else "none"


def signature(video: Path, scene: Path, cfg: RuntimeCfg) -> str:
    """Changes whenever the result could: video, scene, settings, model files or RoadWarden's own code."""
    code = hashlib.sha256()
    for p in sorted(Path(__file__).parent.rglob("*.py")):
        if p.name not in ("evaluate.py", "benchmark.py", "app.py", "review.py", "cli.py", "sim.py", "traffic.py"):
            code.update(p.read_bytes())
    st = video.stat()
    parts = [st.st_size, st.st_mtime_ns, _sha(scene), asdict(cfg), code.hexdigest(),
             [_sha(Path(m)) for m in (cfg.model, cfg.helmet_model, cfg.plate_model, cfg.tracker) if m]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _find(name: str, folder: Path) -> Path:
    """Scene paths are written relative to the project or to the label file."""
    return next((p for p in (Path(name), folder / name) if p.is_file()), Path(name))


def benchmark(clips: str | Path, out: str | Path, cfg: RuntimeCfg, run_clip, force: bool = False,
              log=print) -> dict:
    """`run_clip(video, scene, out_dir)` runs the pipeline. Unchanged clips reuse their previous result."""
    clips, out = Path(clips), Path(out)
    n, problems = check_dir(clips)
    if problems:
        raise SystemExit(f"{len(problems)} label file(s) have mistakes. Run: roadwarden check-labels {clips}")
    if not n:
        raise SystemExit(f"no label files (*.yaml) in {clips}. See docs/RECORDING_GUIDE.md, section 5.")
    scored, seen = [], {}
    for path in sorted(p for p in clips.rglob("*.yaml") if not p.name.startswith("scene")):
        lab = load(path)
        video = path.parent / lab.clip
        if not video.is_file() or video.suffix.lower() not in VIDEO:
            raise SystemExit(f"{path}: video {lab.clip!r} is not next to the label file")
        if not lab.scene or not _find(lab.scene, path.parent).is_file():
            raise SystemExit(f"{path}: scene file {lab.scene!r} not found; every clip needs its site's calibration")
        scene = _find(lab.scene, path.parent)
        d = out / path.relative_to(clips).with_suffix("")
        if d in seen:
            raise SystemExit(f"{path} and {seen[d]} would share one result folder")
        seen[d] = path
        sig, mark = signature(video, scene, cfg), d / "benchmark.json"
        if force or not mark.is_file() or json.loads(mark.read_text())["signature"] != sig:
            log(f"running {lab.clip}")
            mark.unlink(missing_ok=True)
            run_clip(str(video), load_scene(scene), d)
            mark.write_text(json.dumps({"signature": sig}))  # last: an interrupted run is never reused
        else:
            log(f"unchanged, reusing {lab.clip}")
        scored.append(score_run(load_run(lab, d)))
    s = summarize(scored)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(s, indent=1))
    (out / "report.md").write_text(report(s), encoding="utf-8")
    return s
