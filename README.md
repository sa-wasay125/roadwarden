# RoadWarden

Local, CPU-first traffic violation detection with tamper-evident evidence capture and
mandatory human review. See [SCOPE.md](SCOPE.md) for the full project scope and plan.

> Status: **Day 1 of 19.** Core engine is done: detection, tracking, smoothing, evidence test, signal state, calibration.
> Violation rules begin Day 2.

## Pipeline
```
video ─► YOLO (yolo26n) ─► ByteTrack ─► Kalman smoothing ─► signal state ─► rules (SPRT) ─► evidence ─► human review
```

## What's built (Day 1)
| Module | Purpose |
|---|---|
| `detector.py` | YOLO + ByteTrack wrapper → plain `Detection` objects (rules never depend on Ultralytics) |
| `tracks.py` | Constant-velocity Kalman filter on each vehicle's ground point + majority-vote class |
| `sprt.py` | Wald's Sequential Probability Ratio Test (replaces fixed "3-of-5 frames" voting) |
| `signal.py` | Signal state from ROI colour, auto-detected light, or controller schedule, with flicker smoothing |
| `association.py` | Rider ↔ two-wheeler ownership with pedestrian rejection |
| `geometry.py` | Line side/crossing, polygons, IoU, homography |
| `config.py` | Resolution-independent (normalized) scene calibration in YAML |
| `pipeline.py`, `video.py`, `overlay.py`, `cli.py` | Frame loop, H.264 output, overlays, CLI |
| `configs/bytetrack_rw.yaml` | ByteTrack tuned for fixed cameras (fewer phantom tracks, survives 2 s occlusions) |

## Quick start
```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[vision,ui,dev]"
# weights: put yolo26n.pt (or yolo11n.pt) in weights/
roadwarden calibrate --source video.mp4 --scene configs/scene_sample.yaml --out runs/calibration.jpg
roadwarden track     --source video.mp4 --scene configs/scene_sample.yaml --out runs/demo
pytest -q
```
Outputs: `annotated.mp4` (H.264), `tracks.jsonl` (per-frame smoothed tracks), `stats.json`.

## Day 1 findings
- **Throughput:** 9.7 FPS end-to-end (detect + track + H.264 encode) at imgsz 960 on a 4-core
  cloud CPU, 768×432 input. Target is ≥ 15 FPS, to be reached on Day 9 (ONNX/OpenVINO, stride, ROI-only second pass).
- **Domain gap:** on a top-down parking-lot clip, off-the-shelf COCO models found vehicles in
  only 19/95 sampled frames (yolo26n @ 960, conf 0.10; yolo11n was worse). COCO rarely shows cars from
  directly above. This is the evidence for fine-tuning on our own footage (Days 4–7).
- **SPRT vs 3-of-5:** alternating positive/negative "flicker" (which 3-of-5 accepts) never
  confirms under SPRT. Simulated false-confirm rate on noise stays < 2% (see `tests/test_core.py`).
