<p align="center">
  <img src="docs/assets/banner.svg" alt="RoadWarden: local AI traffic-violation detection" width="100%">
</p>

<p align="center">
  <a href="../../actions/workflows/ci.yml"><img alt="CI" src="../../actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="YOLO" src="https://img.shields.io/badge/YOLO-yolo26n-111F68">
  <img alt="Runs on CPU" src="https://img.shields.io/badge/runs%20on-CPU-22c55e">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="Status" src="https://img.shields.io/badge/status-day%201%20of%2019-orange">
</p>

<p align="center">
  <b>Detects six traffic violations from ordinary CCTV video, reads number plates without guessing,<br>
  and produces tamper-evident evidence that a human approves before anything is final.</b>
</p>

<p align="center">
  <a href="#-why-roadwarden">Why</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-results">Results</a> ·
  <a href="#%EF%B8%8F-roadmap">Roadmap</a> ·
  <a href="SCOPE.md">Full scope</a>
</p>

---

## 💡 Why RoadWarden

Most student and hackathon violation detectors share three weaknesses. RoadWarden is designed around fixing them:

| Common weakness | What RoadWarden does instead |
|---|---|
| **False alarms** from jittery boxes, pedestrians counted as riders, guessed plates | Kalman-smoothed trajectories, hysteresis line crossing, one-owner rider assignment, and a **sequential statistical test** before anything is flagged |
| **Weak evidence**: a screenshot that anyone can edit | Pre/post-roll H.264 clips + a **SHA-256 hash-chained ledger**; one command proves nothing was altered |
| **Unproven accuracy**: F1 on a few dozen images | **Event-level benchmark** on real video, per-violation scores, **95% confidence intervals**, and false alarms per camera-hour |

## 🚦 Violations detected

| | Violation | How |
|---|---|---|
| 🔴 | **Red-light / stop-line jump** | Signal state (light colour, auto-detected light, or controller schedule) + hysteresis crossing |
| ↩️ | **Wrong-way driving** | Lane polygons with expected direction vs. smoothed velocity |
| 🏎️ | **Overspeeding** | Ground-plane homography → real km/h, windowed regression, enforcement tolerance |
| 👥 | **Triple riding** | One-owner rider ↔ bike assignment with pedestrian rejection |
| ⛑️ | **No helmet** | Custom-trained helmet classifier on zoomed head crops |
| 🅿️ | **Illegal parking** | Stationary dwell time inside no-parking zones |

## 🧠 How it works

```mermaid
flowchart LR
    A[🎥 Video] --> B[YOLO26n<br/>detection]
    B --> C[ByteTrack<br/>tracking]
    C --> D[Kalman<br/>smoothing]
    D --> E{Violation rules}
    S[🚦 Signal state] --> E
    K[📐 Scene calibration] --> E
    E -->|per-frame evidence| F[SPRT<br/>decision]
    F -->|borderline| V[VLM<br/>second opinion]
    F -->|confident| G[Evidence capture]
    V --> G
    G --> P[🔤 Plate OCR<br/>vote + abstain]
    G --> L[(🔗 Hash-chained<br/>ledger)]
    L --> R[👤 Human review<br/>control room]
```

### Decisions by sequential test, not fixed voting

A fixed "3 of 5 frames" rule fires on detector flicker and treats a 0.4-confidence box the same as a 0.95 one.
RoadWarden uses **Wald's Sequential Probability Ratio Test**: each frame adds confidence-weighted evidence, and a
violation is confirmed only when the evidence meets a configured false-alarm rate (default α = 1%).

<p align="center"><img src="docs/assets/sprt.png" alt="SPRT evidence over frames" width="85%"></p>

### Plates are read, never guessed

Multi-frame, per-character confidence voting → Indian plate grammar (standard + BH series) → state-code check →
position-aware fixes (`O↔0`, `I↔1`, …). If the result isn't confident, the plate is recorded as **`UNREADABLE`**.
A wrong plate is worse than no plate.

## ⚡ Quick start

```bash
git clone <this-repo> && cd roadwarden
python -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,ui,dev]"

# put yolo26n.pt (or yolo11n.pt) in weights/
roadwarden calibrate --source video.mp4 --scene configs/scene_sample.yaml --out runs/calibration.jpg
roadwarden track     --source video.mp4 --scene configs/scene_sample.yaml --out runs/demo
pytest -q
```

**Outputs:** `annotated.mp4` (H.264) · `tracks.jsonl` (per-frame smoothed tracks) · `stats.json`

<details>
<summary><b>Scene calibration format</b> (normalized coordinates, so one file works at any resolution)</summary>

```yaml
name: junction-01
stop_line:
  p1: [0.02, 0.62]
  p2: [0.98, 0.62]
  approach_point: [0.5, 0.2]   # any point on the side traffic comes from
lanes:
  - name: northbound
    polygon: [[0.1, 0.3], [0.5, 0.3], [0.5, 1.0], [0.1, 1.0]]
    direction: [0, -1]         # expected travel direction in the image
speed:                         # 4 road points in image + the same points in metres
  image_points: [[0.2, 0.9], [0.8, 0.9], [0.7, 0.4], [0.3, 0.4]]
  world_points: [[0, 0], [7, 0], [7, 25], [0, 25]]
  limit_kmh: 50
signal:
  source: roi                  # roi | auto | schedule
  roi: [0.45, 0.05, 0.03, 0.08]
```
</details>

## 📊 Results

> Full benchmark (≥ 40 real videos, per-violation F1 with 95% CI) lands on **Day 12**. These are honest Day 1 numbers.

| Metric | Day 1 | Target |
|---|---|---|
| Unit tests | **19 / 19 passing** | all green |
| End-to-end throughput (4-core CPU, imgsz 960, incl. H.264 encode) | **9.7 FPS** | ≥ 15 FPS |
| SPRT false-confirm rate on simulated noise | **< 2%** | ≤ 1% |
| Event-level F1 | coming soon | ≥ 0.92 |
| False alarms per camera-hour | coming soon | ≤ 0.5 |

### Finding: off-the-shelf models don't transfer to every camera angle

<img src="docs/assets/day1_tracking.gif" alt="Day 1 tracking output" width="48%" align="right">

On a top-down parking-lot clip, COCO-pretrained YOLO found vehicles in only **19 / 95** sampled frames
(yolo26n @ 960 px, conf 0.10; yolo11n was worse), and labelled this red car a *bus*.
COCO contains very few overhead views of cars.

This is why RoadWarden **fine-tunes on its own labelled footage** instead of relying on pretrained weights, and why
the benchmark reports results by camera angle, time of day, and weather.

<br clear="right"/>

## 🗂️ Project structure

```
roadwarden/
├── detector.py      YOLO + ByteTrack → plain Detection objects (rules never import Ultralytics)
├── tracks.py        Kalman filter on ground point · majority-vote class · track lifecycle
├── sprt.py          Sequential Probability Ratio Test
├── signal.py        Signal state from ROI / auto-detected light / schedule, flicker-smoothed
├── association.py   Rider ↔ two-wheeler ownership
├── geometry.py      Line side & crossing · polygons · IoU · homography
├── config.py        Scene + runtime config (YAML)
├── pipeline.py      Frame loop
├── video.py         Timestamped reader · H.264 writer
├── overlay.py       Visualisation
├── cli.py           `roadwarden` command
└── rules/           Violation rules (Day 2+)
configs/             Scene, runtime and tuned ByteTrack configs
tests/               Unit + end-to-end tests (no model needed)
scripts/             Reproducible figures
```

## 🗺️ Roadmap

- [x] **Day 1:** Core engine: detection, tracking, Kalman smoothing, SPRT, signal state, calibration
- [ ] **Days 2–3:** All six violation rules + speed calibration
- [ ] **Days 4–5:** Data collection & labelling (Indian junctions: day / night / rain)
- [ ] **Days 6–7:** Train helmet + plate models, plate OCR with abstain
- [ ] **Days 8–9:** Evidence clips, hash-chained ledger, privacy blur, CPU speed-ups
- [ ] **Day 10:** Streamlit control room (review queue, evidence, analytics, audit)
- [ ] **Days 11–13:** Event-level benchmark, ablations, error analysis
- [ ] **Days 14–15:** VLM second-opinion layer
- [ ] **Day 16:** ONNX / OpenVINO · FastAPI · Docker
- [ ] **Days 17–19:** Open dataset release · blog post · demo video

## ⚖️ Responsible use

RoadWarden is a research and portfolio project. It does **not** issue fines or connect to government systems.
Every flagged event requires **human verification**, bystander faces and plates are blurred in exports, and
footage used for the dataset is recorded with permission and anonymised.

## 📄 License

[MIT](LICENSE)
