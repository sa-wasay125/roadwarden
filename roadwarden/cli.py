"""Command-line entry point: `roadwarden <command> ...`."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def cmd_calibrate(a):
    """Draw the scene calibration over the first frame so it can be checked by eye."""
    import cv2

    from .config import load_scene
    from .overlay import draw_metric_grid, draw_scene
    from .video import first_frame

    frame = first_frame(a.source)
    h, w = frame.shape[:2]
    scene = load_scene(a.scene).to_pixels(w, h)
    draw_scene(frame, scene)
    if scene.speed:
        from .config import homography
        from .speed import reprojection_error_m

        draw_metric_grid(frame, scene)
        err = reprojection_error_m(homography(scene.speed), scene.speed.image_points, scene.speed.world_points)
        print(f"speed calibration: mean reprojection error {err:.3f} m "
              f"({'OK' if err < 0.1 else 'CHECK POINTS: should be < 0.1 m'})")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"calibration preview ({w}x{h}) -> {out}")


def cmd_track(a):
    from .config import load_runtime, load_scene
    from .pipeline import run

    cfg = load_runtime(a.config)
    if a.model:
        cfg.model = a.model
    if a.stride:
        cfg.frame_stride = a.stride
    stats = run(a.source, load_scene(a.scene), cfg, a.out, evidence=False, write_video=not a.no_video,
                max_frames=a.max_frames)
    print(json.dumps(stats.as_dict(), indent=2))


def _cfg(a):
    """Runtime settings with the command line's overrides."""
    from .config import load_runtime

    cfg = load_runtime(a.config)
    for k in ("model", "helmet_model", "plate_model"):
        if getattr(a, k, None):
            setattr(cfg, k, getattr(a, k))
    if getattr(a, "stride", None):
        cfg.frame_stride = a.stride
    if getattr(a, "second_opinion", False):
        cfg.second_opinion = True
    return cfg


def _second_opinion(cfg):
    if not cfg.second_opinion:
        return None
    from .second_opinion import SecondOpinion

    return SecondOpinion()


def _models(cfg):
    """(helmet classifier, plate reader); None for what is switched off or missing."""
    helmet = None
    if cfg.helmet_model:
        from .helmet import HelmetClassifier

        if not Path(cfg.helmet_model).exists():
            raise SystemExit(f"helmet model not found: {cfg.helmet_model}")
        helmet = HelmetClassifier(cfg.helmet_model, device=cfg.device, backend=cfg.backend)
    plates = None
    if cfg.plate_model and Path(cfg.plate_model).exists():
        from .plates import PlateDetector, PlateNet, PlateOCR, PlateReader

        ocr = None
        if cfg.ocr_backend == "platenet" and Path(cfg.ocr_model).exists():
            ocr = PlateNet(cfg.ocr_model, cfg.backend if cfg.backend != "pytorch" else "auto")
        elif cfg.ocr_backend == "easyocr" and importlib.util.find_spec("easyocr"):
            ocr = PlateOCR()
        else:
            print("plate reading off: plates are only blurred (to read them: ocr_backend: platenet, with weights/plate_ocr.onnx)")
        plates = PlateReader(PlateDetector(cfg.plate_model, device=cfg.device, backend=cfg.backend), ocr)
    elif cfg.plate_model:
        print(f"plate reading and plate blurring off: model not found: {cfg.plate_model}")
    return helmet, plates


def cmd_run(a):
    """Full pipeline: detect, track, apply every violation rule the scene supports."""
    from .config import load_scene
    from .pipeline import run
    from .rules import default_rules

    cfg = _cfg(a)
    scene = load_scene(a.scene)
    helmet, plates = _models(cfg)
    stats = run(a.source, scene, cfg, a.out, plate_reader=plates, evidence=not a.no_evidence,
                second_opinion=_second_opinion(cfg),
                rules=default_rules(scene, cfg.sprt_alpha, cfg.sprt_beta, helmet_model=helmet),
                write_video=not a.no_video, max_frames=a.max_frames)
    print(json.dumps(stats.as_dict(), indent=2))
    for v in stats.violations:
        print(f"  [{v.t:7.2f}s] {v.type:16s} track #{v.track_id:<4d} {v.cls:10s} conf {v.confidence:.3f}")


def cmd_benchmark(a):
    """Run every labelled clip and score the result against the labels."""
    from .benchmark import benchmark
    from .evaluate import report
    from .pipeline import run
    from .rules import default_rules

    cfg = _cfg(a)
    models = []

    def run_clip(video, scene, out):
        if not models:  # load once, and only if some clip needs running
            models.extend([*_models(cfg), _second_opinion(cfg)])
        helmet, plates, opinion = models
        if plates is not None:
            plates.reset()  # track IDs start again in every clip
        if opinion is not None:
            opinion.reset()
        run(video, scene, cfg, out, plate_reader=plates, evidence=False, write_video=False, second_opinion=opinion,
            rules=default_rules(scene, cfg.sprt_alpha, cfg.sprt_beta, helmet_model=helmet))

    print(report(benchmark(a.clips, a.out, cfg, run_clip, a.force)))
    print(f"saved: {a.out}/report.md and report.json")


def cmd_simulate(a):
    """Run the rule engine on simulated traffic and print per-violation scores."""
    from .rules import default_rules
    from .sim import make_episodes, run_episode, score, sim_scene

    eps = make_episodes(a.n, seed=a.seed)
    res = [(ep, run_episode(ep, default_rules(sim_scene()), seed=s, sigma=a.sigma, dropout=a.dropout))
           for ep, s in eps]
    print(json.dumps(score(res), indent=2))


def cmd_check_labels(a):
    """Validate ground-truth label files (one YAML per clip)."""
    import sys

    from .annotations import check_dir

    n, problems = check_dir(a.path)
    for path, errs in problems.items():
        print(f"✗ {path}")
        for e in errs:
            print(f"    - {e}")
    print(f"{n - len(problems)}/{n} label files OK")
    if problems:
        sys.exit(1)


def cmd_label(a):
    """Open the offline labelling tool (a single HTML page) in the browser."""
    import webbrowser
    from pathlib import Path

    page = Path(__file__).resolve().parent / "tools" / "label_tool.html"
    print(f"Labelling tool: {page.as_uri()}")
    print("Open a clip, pick an event type (1-7), click the vehicle, then Save labels next to the video.")
    if not a.no_browser:
        webbrowser.open(page.as_uri())


def cmd_review(a):
    """Open the control room (Streamlit), by default on this computer only."""
    import sys
    from pathlib import Path

    if importlib.util.find_spec("streamlit") is None:
        raise SystemExit('the control room needs: pip install "roadwarden[ui]"')
    app = Path(__file__).resolve().parent / "app.py"
    # cases hold people's plates: local connections only unless asked otherwise, and no usage statistics
    if a.host not in ("127.0.0.1", "localhost"):
        print(f"WARNING: the control room has no login, and {a.host} lets other computers open it")
    sys.argv = ["streamlit", "run", str(app), "--server.address", a.host, "--server.port", str(a.port),
                "--browser.serverAddress", "localhost",  # otherwise Streamlit asks a website for this computer's public IP
                "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal",
                "--server.headless", str(a.no_browser).lower(), "--", "--runs", str(Path(a.runs).resolve())]
    from streamlit.web.cli import main as streamlit_main  # same process, so stopping one stops both

    streamlit_main()


def cmd_serve(a):
    """Start the web API."""
    if any(importlib.util.find_spec(m) is None for m in ("fastapi", "uvicorn", "python_multipart")):
        raise SystemExit('the web API needs: pip install "roadwarden[api]"')
    from .api import serve

    serve(a.runs, _cfg(a), a.host, a.port, a.max_upload_mb)


def cmd_verify(a):
    """Re-hash the ledger chain and every evidence file; exit 1 if anything was altered."""
    from .ledger import KEY_ENV, verify

    rep = verify(a.dir)
    if rep.get("missing"):
        print(f"No ledger in {a.dir}: runs write one only when a violation is recorded.")
    elif rep["ok"]:
        print(f"OK: {rep['entries']} entries, chain intact, every evidence file matches"
              + (" (HMAC signatures checked)" if rep["signed"] else f" (unsigned: set {KEY_ENV} to sign)"))
        print(f"head hash: {rep['head']}")
    else:
        print(f"TAMPERED or incomplete: {len(rep['problems'])} problem(s) in {rep['entries']} entries")
        for p in rep["problems"]:
            print("  -", p)
    raise SystemExit(0 if rep["ok"] else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="roadwarden")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="render scene calibration on the first frame")
    c.add_argument("--source", required=True)
    c.add_argument("--scene", required=True)
    c.add_argument("--out", default="runs/calibration.jpg")
    c.set_defaults(fn=cmd_calibrate)

    t = sub.add_parser("track", help="detect + track a video and write an annotated copy")
    t.add_argument("--source", required=True)
    t.add_argument("--scene", required=True)
    t.add_argument("--config", default="configs/runtime.yaml")
    t.add_argument("--out", default="runs/track")
    t.add_argument("--model")
    t.add_argument("--stride", type=int)
    t.add_argument("--max-frames", type=int)
    t.add_argument("--no-video", action="store_true")
    t.set_defaults(fn=cmd_track)

    r = sub.add_parser("run", help="detect, track and flag violations")
    r.add_argument("--helmet-model", help="helmet classifier weights (enables the no-helmet rule)")
    r.add_argument("--no-evidence", action="store_true", help="skip evidence clips and the ledger")
    r.add_argument("--plate-model", help="plate detector weights (enables plate reading)")
    r.add_argument("--second-opinion", action="store_true",
                   help="ask a local vision-language model about candidates after the run (4 GB download, slow on CPU)")
    r.add_argument("--source", required=True)
    r.add_argument("--scene", required=True)
    r.add_argument("--config", default="configs/runtime.yaml")
    r.add_argument("--out", default="runs/run")
    r.add_argument("--model")
    r.add_argument("--stride", type=int)
    r.add_argument("--max-frames", type=int)
    r.add_argument("--no-video", action="store_true")
    r.set_defaults(fn=cmd_run)

    bm = sub.add_parser("benchmark", help="score the system on your labelled clips")
    bm.add_argument("clips", help="folder with videos and their <clip>.yaml labels")
    bm.add_argument("--out", default="runs/benchmark")
    bm.add_argument("--config", default="configs/runtime.yaml")
    bm.add_argument("--model")
    bm.add_argument("--helmet-model")
    bm.add_argument("--plate-model")
    bm.add_argument("--second-opinion", action="store_true", help="include the vision-language model's second opinion")
    bm.add_argument("--force", action="store_true", help="run every clip again, even if nothing changed")
    bm.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("simulate", help="score the rule engine on simulated traffic")
    s.add_argument("--n", type=int, default=10, help="episodes per scenario type")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--sigma", type=float, default=3.0, help="box jitter (px)")
    s.add_argument("--dropout", type=float, default=0.05, help="missed-detection rate")
    s.set_defaults(fn=cmd_simulate)

    k = sub.add_parser("check-labels", help="validate clip label files (YAML)")
    k.add_argument("path", help="folder with <clip>.yaml label files")
    k.set_defaults(fn=cmd_check_labels)

    rv = sub.add_parser("review", help="open the control room: review cases, analytics, audit")
    rv.add_argument("--runs", default="runs", help="folder searched for run outputs")
    rv.add_argument("--host", default="127.0.0.1", help="only change this inside a container")
    rv.add_argument("--port", type=int, default=8501)
    rv.add_argument("--no-browser", action="store_true")
    rv.set_defaults(fn=cmd_review)

    sv = sub.add_parser("serve", help="start the web API: send videos, read cases")
    sv.add_argument("--runs", default="runs")
    sv.add_argument("--config", default="configs/runtime.yaml")
    sv.add_argument("--host", default="127.0.0.1", help="0.0.0.0 accepts other computers; put HTTPS in front of it")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--max-upload-mb", type=int, default=2048)
    sv.add_argument("--second-opinion", action="store_true")
    sv.set_defaults(fn=cmd_serve)

    vf = sub.add_parser("verify", help="prove a run's evidence and ledger were not altered")
    vf.add_argument("dir", help="run output folder containing ledger.jsonl")
    vf.set_defaults(fn=cmd_verify)

    lb = sub.add_parser("label", help="open the offline video labelling tool in your browser")
    lb.add_argument("--no-browser", action="store_true", help="just print the page's location")
    lb.set_defaults(fn=cmd_label)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
