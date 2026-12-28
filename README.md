<p align="center">
  <img src="docs/assets/banner.svg" alt="RoadWarden: local AI traffic-violation detection" width="100%">
</p>

<p align="center">
  <a href="https://github.com/sa-wasay125/roadwarden/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sa-wasay125/roadwarden/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="YOLO" src="https://img.shields.io/badge/YOLO-yolo26n-111F68">
  <img alt="Runs on CPU" src="https://img.shields.io/badge/runs%20on-CPU-22c55e">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="Tests" src="https://img.shields.io/badge/tests-65%20passing-brightgreen">
  <img alt="Status" src="https://img.shields.io/badge/status-day%203%20of%2019-orange">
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
| 🏎️ | **Overspeeding** | Ground-plane homography → real km/h with a **95% confidence interval**; flagged only if the *lower bound* exceeds limit + tolerance |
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
roadwarden run       --source video.mp4 --scene configs/scene_sample.yaml --out runs/demo
roadwarden simulate  --n 10 --sigma 5        # score the rules on simulated traffic
roadwarden label                             # offline video labelling tool (opens in browser)
roadwarden check-labels data/clips/          # validate your clip labels
pytest -q
```

**Outputs:** `annotated.mp4` (H.264, violations highlighted) · `violations.jsonl` · `tracks.jsonl` (per-frame smoothed tracks) · `stats.json`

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

| Metric | Now | Target |
|---|---|---|
| Unit + regression tests | **65 / 65 passing** | all green |
| Decision-logic F1, held-out simulated benchmark (σ = 3 px, 5% missed) | **1.000** (baseline 0.627) | ≥ 0.95 |
| Simulated false alarms per hour | **0.0** (baseline 43.4) | ≤ 0.5 |
| Speed error, simulated highway (400 cars, 2 px calibration error) | **1.5 km/h MAE**, 95% CI coverage **96%** | ≤ 3 km/h |
| Legal-speed cars flagged (simulated) | **0 / 122** | 0 |
| End-to-end throughput (shared 4-core cloud CPU, imgsz 960, incl. H.264) | **9.7–18 FPS** (varies with host load) | ≥ 15 FPS, measured on Day 9 |
| Real-video event-level F1 (detector + logic) | Day 12 | ≥ 0.92 |

### Simulated benchmark: decision logic vs. a naive baseline

<p align="center"><img src="docs/assets/sim_benchmark.png" alt="F1 under increasing detector noise" width="92%"></p>

A traffic simulator ([`roadwarden/sim.py`](roadwarden/sim.py)) generates **10 scenario types with ground truth**,
including 6 that must **not** fire: a car stopping with its bumper at the line, crossing on amber, cross traffic,
two riders with a pedestrian alongside, a brief stop in a no-parking zone. Detections get realistic noise: box
jitter, occlusion bursts, missed frames, and tracker ID switches.

| Violation (σ = 3 px, 5% missed) | RoadWarden F1 | Naive baseline F1 | RoadWarden false alarms | Baseline false alarms |
|---|---|---|---|---|
| Red-light jump | **1.000** | 0.612 | **0** | 38 |
| Wrong-way | **1.000** | 0.606 | **0** | 39 |
| Triple riding | **1.000** | 1.000 | **0** | 0 |
| Illegal parking | **1.000** | 0.000 | **0** | 0 |

Held-out seed (rules tuned on different seeds) · 300 episodes per setting · full sweep in
[`docs/results/sim_benchmark.md`](docs/results/sim_benchmark.md) · reproduce with `python scripts/sim_benchmark.py`.

> ⚠️ **Read this honestly:** the simulator and rules were written by the same team, so near-perfect simulated scores are
> expected. This proves the *decision logic* holds up against noise. It does **not** measure the detector or real-world
> accuracy. That is the Day 12 real-video benchmark.

### Speed: real km/h with honest error bars

<p align="center"><img src="docs/assets/speed_benchmark.png" alt="Measured vs true speed, and share of cars flagged" width="92%"></p>

| 400 simulated cars, 20–120 km/h, fresh calibration per car (2 px click error) | Result |
|---|---|
| Mean absolute error / bias | **1.50 km/h** / −0.14 km/h |
| Within ±3 km/h (≤ 100) or ±3% (> 100) | **89.8%** |
| 95% confidence interval contains the true speed | **96.0%** |
| Cars at or below the limit flagged | **0 / 122** |
| Clear speeders (≥ 65 km/h) flagged | **226 / 226** |

How it works ([`speed.py`](roadwarden/speed.py)): raw ground points → homography to metres → least-squares
velocity over a ≤ 3 s window → statistical error **plus calibration error propagated by Monte Carlo** (the homography
is re-fitted 64× with simulated click error, so each measurement gets its own calibration uncertainty) → flag only
if the **95% lower bound** exceeds limit + tolerance. The driver gets the benefit of the doubt.

<img src="docs/assets/calibration_grid.jpg" alt="Calibration check: metric grid over lane markings" width="100%">

`roadwarden calibrate` projects a metric grid (lane width × 5 m) from your calibration back onto the frame and reports
the reprojection error. If the grid doesn't sit on the lane markings, the calibration is wrong, and you find out
*before* it produces a single speed. *(Synthetic road shown; 2 px click error moves the 60 m mark by 86 cm.)*

### What the simulator caught (and how it was fixed)

| Bug found | Root cause | Fix |
|---|---|---|
| Cars stopping at the line flagged as red-light jumps | Kalman filter tuned for smoothness (q = 50) lagged **46 px** behind a braking car | Measured lag vs. jitter across q; chose **q = 2000** (10 px lag, still 60% less jitter) |
| Slow red-light jumpers missed | Frames between the line and "clearly past" counted as evidence *against* | Only rolling back behind the line counts against; in-between is neutral |
| Parked car lost after tracker ID switch | Hand-over compared single jittered boxes (overlap 0.578 vs 0.6 cutoff) | Compare averaged positions; retry during the new track's first second |
| All speeds read ~3 km/h low, even with perfect calibration | **Truncation bias**: in/out of the calibrated area was decided on noisy points, so edge points jittered outward were dropped | Decide in/out on the smoothed position, fit on raw points |
| 95% speed intervals covered the truth only 80% of the time | Flat 3% calibration margin underestimated far-field click error | Monte Carlo propagation of click error per measurement → 96% coverage |
| Sample clip flagged "wrong-way" | The **sample calibration** had the lane direction backwards | Verified direction from real tracks; calibration preview + track log make this checkable |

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
├── tools/label_tool.html   Offline labelling tool (click the vehicle, save YAML)
├── annotations.py   Ground-truth label format (YAML per clip) + validator
├── speed.py         Speed + 95% CI · Monte Carlo calibration uncertainty · metric grid
├── config.py        Scene + runtime config (YAML)
├── pipeline.py      Frame loop
├── video.py         Timestamped reader · H.264 writer
├── overlay.py       Visualisation
├── cli.py           `roadwarden` command: calibrate · track · run · simulate
├── sim.py           Traffic simulator with ground truth (10 scenarios, realistic detector noise)
└── rules/
    ├── red_light.py     hysteresis crossing + grace period + depth check + SPRT
    ├── wrong_way.py     smoothed velocity vs. lane direction + SPRT
    ├── triple_riding.py one-owner rider association + SPRT
    ├── parking.py       dwell with gap bridging + ID hand-over
    ├── overspeed.py     lower 95% bound > limit + tolerance
    └── baseline.py      naive rules (raw boxes, 3-of-5 voting) for ablation
configs/             Scene, runtime and tuned ByteTrack configs
tests/               Unit + end-to-end tests (no model needed)
scripts/             Reproducible figures
```

## 🗺️ Roadmap

- [x] **Day 1:** Core engine: detection, tracking, Kalman smoothing, SPRT, signal state, calibration
- [x] **Day 2:** Red-light, wrong-way, triple-riding, illegal-parking rules · traffic simulator · baseline ablation
- [x] **Day 3:** Overspeed: homography → km/h with 95% CI, Monte Carlo calibration error, metric-grid calibration check
- [ ] **Days 4–5:** Data collection & labelling (Indian junctions: day / night / rain): [recording guide](docs/RECORDING_GUIDE.md), [label format](docs/templates/annotation_example.yaml), offline labelling tool (`roadwarden label`) and `roadwarden check-labels` ready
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
