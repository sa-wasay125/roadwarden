<p align="center">
  <img src="docs/assets/banner.svg" alt="RoadWarden: local AI traffic-violation detection" width="100%">
</p>

<p align="center">
  <a href="https://github.com/sa-wasay125/roadwarden/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sa-wasay125/roadwarden/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Runs on CPU" src="https://img.shields.io/badge/runs%20on-CPU-22c55e">
  <img alt="Tests" src="https://img.shields.io/badge/tests-180%20passing-brightgreen">
  <img alt="License" src="https://img.shields.io/badge/code-MIT-blue">
  <img alt="Status" src="https://img.shields.io/badge/status-working%20prototype-orange">
</p>

<h3 align="center">Traffic-violation detection that would rather stay silent than be wrong.</h3>

<p align="center">
  Runs on an ordinary CPU · confirms violations with a statistical test, not a frame count ·<br>
  measures speed with honest error bars · built to read plates or say <code>UNREADABLE</code>, never guess
</p>

<p align="center">
  <a href="https://sa-wasay125.github.io/roadwarden/"><b>▶ Try it in your browser</b></a> ·
  <a href="#-see-it-work">Demo</a> ·
  <a href="#-at-a-glance">Results</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#%EF%B8%8F-roadmap">Roadmap</a> ·
  <a href="SCOPE.md">Full scope</a>
</p>

<br>

## 🎬 See it work

<p align="center">
  <img src="docs/assets/demo.gif" alt="Simulator: a bike with three riders is flagged, a car stopping at the red light is left alone, and a car jumping the red light is confirmed" width="88%">
</p>

<p align="center"><sub>
The real engine on simulated traffic with noisy detections. A bike carrying <b>three riders</b> is confirmed on green.
A car that <b>stops at the line</b> raises no alarm. A car <b>2.1 s into the red</b> is confirmed at 0.99.
The evidence meter is the sequential test that makes each decision. Reproduce with <code>python scripts/render_demo_gif.py</code>.
</sub></p>

### [▶ Test every feature in your browser](https://sa-wasay125.github.io/roadwarden/)

- **Full test, one click:** drawn traffic with seven violations; watch all six checks catch them live.
- **Your photo:** helmets, more than two riders, and number plates.
- **Your video:** signal jumps, wrong way, speeding, illegal parking, helmets, riders and number plates.

The models run on your own device, so nothing is uploaded. [What the demo can and can't do](docs/results/web_demo.md).

**[🎥 Watch the one-minute video and read how it was built](https://sa-wasay125.github.io/roadwarden/blog/)** · **[📦 Test your own rules on the open dataset](dataset/README.md)**

## 📊 At a glance

<table align="center">
  <tr>
    <td align="center" width="25%"><h2>0.998</h2><sub><b>decision F1, busy junction</b><br>naive baseline: 0.213</sub></td>
    <td align="center" width="25%"><h2>1 vs 1,334</h2><sub><b>false alarms in 36 minutes</b><br>RoadWarden vs naive baseline</sub></td>
    <td align="center" width="25%"><h2>1.5 km/h</h2><sub><b>speed error (MAE)</b><br>with a 95% interval</sub></td>
    <td align="center" width="25%"><h2>96.2%</h2><sub><b>helmet classifier</b><br>on held-out photos</sub></td>
  </tr>
</table>

<p align="center"><sub>
First three: held-out simulated benchmarks of the <b>decision logic</b> (rules tuned on different seeds). Helmet: a trained model on real photos it never saw.
<b>None of these is real-road accuracy.</b> The tool that measures it (<code>roadwarden benchmark</code>) is ready and waits for labelled clips. <a href="#-results-in-depth">Details and caveats ↓</a>
</sub></p>

## 💡 Why RoadWarden

Most student and hackathon violation detectors share three weaknesses. RoadWarden is built around fixing them.

| Common weakness | What RoadWarden does instead | Status |
|---|---|---|
| **False alarms** from jittery boxes, pedestrians counted as riders | Kalman-smoothed trajectories, hysteresis line crossing, one-owner rider assignment, and a **sequential statistical test** before anything is flagged | ✅ built |
| **Unproven accuracy**: F1 on a few dozen images | Held-out simulated benchmarks with a baseline ablation now; **event-level benchmark on real video** with per-violation 95% confidence intervals and false alarms per camera-hour | ✅ simulated<br>🔨 real video: needs clips |
| **Weak evidence**: a screenshot anyone can edit | Pre/post-roll H.264 clips + a **SHA-256 hash-chained ledger**: one command shows whether anything was altered | ✅ built |
| **Guessed plates** | Plate detector + OCR + Indian plate grammar, voted across frames; abstains as unread when frames disagree: **0 of 300 wrong plates vs 65** for best-frame OCR (simulated) | ✅ built |

## 🚦 Six violations

<table>
  <tr>
    <td width="33%" valign="top"><h4>🔴 Red-light jump</h4>Signal state from the light, an auto-found light, or the controller schedule. Hysteresis crossing, amber grace period, depth check.<br><br><sub>✅ working</sub></td>
    <td width="33%" valign="top"><h4>↩️ Wrong-way</h4>Lane polygons with an expected direction vs. the smoothed velocity, confirmed sequentially.<br><br><sub>✅ working</sub></td>
    <td width="33%" valign="top"><h4>🏎️ Overspeed</h4>Ground-plane homography → real km/h with a 95% interval. Flagged only if the <i>lower bound</i> beats limit + tolerance.<br><br><sub>✅ working</sub></td>
  </tr>
  <tr>
    <td valign="top"><h4>👥 Triple riding</h4>One-owner rider ↔ bike assignment, so a pedestrian next to a bike is never counted.<br><br><sub>✅ working</sub></td>
    <td valign="top"><h4>🅿️ Illegal parking</h4>Dwell time in no-parking zones that survives missed frames and tracker ID switches.<br><br><sub>✅ working</sub></td>
    <td valign="top"><h4>⛑️ No helmet</h4>Head crop of each rider on a motorcycle → custom-trained classifier (96.2% held-out) → per-rider sequential test.<br><br><sub>✅ working · real-video check pending</sub></td>
  </tr>
</table>

## 🧠 How it works

<p align="center"><img src="docs/assets/how_it_works.svg" alt="Video goes through detection, tracking, smoothing, six rules and a sequential test. Confirmed cases become blurred evidence with a plate reading and a hash-chained ledger entry, and a person reviews each one." width="100%"></p>

<p align="center"><sub>The dashed box is optional: turn it on with <code>--second-opinion</code>.</sub></p>

**Decisions by sequential test, not fixed voting.** A "3 of 5 frames" rule fires on detector flicker and treats a
0.4-confidence box like a 0.95 one. RoadWarden uses **Wald's Sequential Probability Ratio Test**: every frame adds
confidence-weighted evidence, and a violation is confirmed only once it meets a set false-alarm rate (α = 1%).
Strong evidence decides in a few frames; ambiguous evidence waits instead of guessing.

<p align="center"><img src="docs/assets/sprt.png" alt="SPRT evidence over frames" width="80%"></p>

**Plates are read, never guessed.** A wrong plate fines an innocent owner, so it is worse than no plate.
For every vehicle, RoadWarden finds the plate (a detector trained on Indian plates, AP@0.5 **0.942**), reads it in
many frames, and fits each reading to the Indian plate grammar: state code, district, series (which never uses I or O) and
number, plus the BH series. Look-alike glyphs (`O↔0`, `Z↔2`, `B↔8`) are swapped only where the grammar requires it.
The layout is then chosen jointly across frames, and every character is voted by confidence. Frames that disagree
make the plate **unread**, and it goes to a human.

<p align="center"><img src="docs/assets/plate_ocr.png" alt="Plate reading: correct, wrong and unread per method" width="90%"></p>

On a held-out synthetic benchmark (300 vehicles × 8 frames, real OCR), **no vehicle got a wrong plate,
vs. 21.7%** with the usual "most confident frame" approach. The price is more unread plates: it read 71.3% correctly, against 76.3%.
Thresholds were tuned on a separate seed ([report](docs/results/plate_ocr.md)). These plates are rendered. On **110 real Indian
plates**, from one photo each, it read 84 right and 1 wrong, and left 25 unread ([report](docs/results/plate_real.md)).

**A second pair of eyes for triple riding (optional).** Detectors often miss a child or a third person squeezed onto a bike.
With `--second-opinion`, a small vision-language model (Qwen3-VL-2B) looks at the best pictures of each motorcycle after the
run. It can **suggest** a case the rules missed or **disagree** with one they found, but it never approves or removes anything. It
runs on your own computer, so no picture is sent anywhere. On 70 held-out photos it raised triple riding found
**from 7 to 16 of 20**, while false alarms went from 6 to 12 of 50, so reviewers also have more to reject. It did not help
with helmets, so it is off there ([report](docs/results/second_opinion.md)).

**Evidence that shows tampering.** Each violation gets an H.264 clip (3 s before to 3 s after) and a snapshot. Their
SHA-256 hashes, the source video's hash and the frame range go into a ledger where every entry is chained to the one
before. `roadwarden verify <run>` names any entry or file that was edited, deleted or reordered. A chain on its own can be
rebuilt by someone who rewrites *all* of it, so set `ROADWARDEN_LEDGER_KEY` to sign entries (HMAC), or keep a copy of the
head hash elsewhere.

**Privacy by default.** Saved evidence has heads and other vehicles' plates pixelated. Only the offending vehicle's plate,
and the bare head in a no-helmet case, stay visible. Exported frames get a second, more sensitive person search, because a
missed face is a leak. No detector finds everyone, so review clips before sharing them. `annotated.mp4` is a debug
view and is **not** blurred: turn it off with `--no-video`.

**A person decides.** The control room (`roadwarden review`) plays each case's clip next to its snapshot, plate and
confidence. A reviewer approves it, rejects it with a reason, or reopens it.

<p align="center"><img src="docs/assets/control_room.png" alt="Control room: review queue with a red-light case" width="90%"><br>
<sub>Simulated cases from <code>scripts/make_demo_run.py</code>: drawn vehicles and invented plates, processed by the real rules, evidence and ledger code.</sub></p>

- Every decision is **added to the same hash-chained ledger**, so changes of mind stay on record.
- Approval is refused if an evidence file was altered, or if the plate is missing or invalid (unless marked "not readable").
- If two people open the same case, the second one is told it has already been decided.
- Analytics show how often reviewers agree, with 95% intervals, and the audit page re-checks every hash.
- It accepts connections from your own computer only. Reviewer names are typed in, **not a login**: add real sign-in before sharing it.

## ⚡ Quick start

```bash
git clone https://github.com/sa-wasay125/roadwarden && cd roadwarden
python -m venv .venv && source .venv/bin/activate
pip install -e ".[onnx,fast,api,ui,dev]"
pytest -q                                    # 180 tests
```

| Command | What it does |
|---|---|
| `roadwarden calibrate --source v.mp4 --scene s.yaml` | Draws your stop line, lanes and a metric grid on the first frame, and reports reprojection error |
| `roadwarden run --source v.mp4 --scene s.yaml --out runs/x` | Detect → track → rules → `annotated.mp4`, `violations.jsonl`, `tracks.jsonl`, `stats.json` (helmet check uses `weights/helmet_cls.onnx`), plus `evidence/` and `ledger.jsonl` when a violation is found |
| `roadwarden run … --second-opinion` | Adds the vision-language model's check: `pip install -e ".[vlm]"`, 4 GB download once, about 3.5 s per picture on a CPU |
| `roadwarden review --runs runs` | Opens the **control room** in your browser: review cases, analytics, audit |
| `python scripts/make_demo_run.py` | Creates simulated cases in `runs/demo`, to try the control room without footage |
| `roadwarden verify runs/x` | Re-hash the ledger and every evidence file; says exactly what was altered |
| `pip install -e ".[fast]"` | OpenVINO engine, used automatically: **6 → 17 fps** on a 4-core CPU ([details](docs/results/cpu_speed.md)) |
| `roadwarden simulate --n 10 --sigma 5` | Scores the rules on simulated traffic with ground truth |
| `roadwarden label` | Opens the **offline labelling tool**: play a clip, press 1–7, click the vehicle, save YAML |
| `roadwarden benchmark data/clips` | Runs all labelled clips and writes the **accuracy report**; unchanged clips are reused |
| `python scripts/ablation.py` | Reproduces the ablation and error analysis (about 4 minutes) |
| `roadwarden check-labels data/clips/` | Validates label files before they reach the benchmark |

All four models come with the repo in `weights/` (40 MB), so there is nothing else to download.

### 🐳 Web API and Docker

```bash
ROADWARDEN_API_KEY=$(openssl rand -hex 24) docker compose up --build
```

This starts the API at `http://127.0.0.1:8000/docs` and the control room at `http://127.0.0.1:8501`.

| Request | What it does |
|---|---|
| `POST /v1/jobs` | Send a video and its scene file; returns a job ID |
| `GET /v1/jobs/{id}` | Progress and result |
| `GET /v1/cases` | Every case found, with its confidence, plate and review state |
| `GET /v1/cases/{id}/clip.mp4`, `/snapshot.jpg` | The blurred evidence |
| `GET /v1/jobs/{id}/verify` | Re-checks every hash in the ledger |

- **Every request needs the key**, and it is checked before the upload is read.
- **An uploaded video is deleted when its run ends.** Only blurred evidence stays.
- **The API cannot approve a case**, on purpose: a person does that in the control room.
- The container has a read-only file system, no root and no extra Linux privileges, and only your own computer can reach it.

Without Docker: `ROADWARDEN_API_KEY=... roadwarden serve`.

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

## 🔬 Results in depth

### Decision logic vs. a naive baseline (simulated)

<p align="center"><img src="docs/assets/sim_benchmark.png" alt="F1 under increasing detector noise" width="90%"></p>

The simulator ([`sim.py`](roadwarden/sim.py)) generates **10 scenario types with ground truth**, 6 of which must **not**
fire: a car stopping with its bumper at the line, crossing on amber, cross traffic, two riders with a pedestrian
alongside, a brief stop in a no-parking zone. Detections get box jitter, occlusion bursts, missed frames and tracker
ID switches.

| Violation (σ = 3 px, 5% missed) | RoadWarden F1 | Naive F1 | RoadWarden false alarms | Naive false alarms |
|---|---|---|---|---|
| Red-light jump | **1.000** | 0.612 | **0** | 38 |
| Wrong-way | **1.000** | 0.606 | **0** | 39 |
| Triple riding | **1.000** | 1.000 | **0** | 0 |
| Illegal parking | **1.000** | 0.000 | **0** | 0 |

Held-out seed · 300 episodes per setting · full sweep in [`sim_benchmark.md`](docs/results/sim_benchmark.md) ·
`python scripts/sim_benchmark.py`

> ⚠️ **Read this honestly:** the simulator and the rules were written by the same person, so near-perfect simulated
> scores are expected. They show the *decision logic* survives noise. They say nothing about the detector or
> real-world accuracy. That is what the real-video benchmark below is for.

### What each part contributes (ablation)

Single-situation tests are too easy to tell the parts apart, so there is a harder one: a **busy simulated junction** where
vehicles queue, follow and hide each other, and the **real tracker** hands out the IDs. 36 held-out minutes, 2,246
vehicles, 238 offences. One part is switched off at a time:

<p align="center"><img src="docs/assets/ablation.png" alt="F1 when one part of RoadWarden is switched off" width="90%"></p>

- **Matters most:** the stop-line margin and depth check, and deciding which bike a person belongs to. Without either, false
  alarms go from 1 to about 145.
- **Without Kalman smoothing**, 52 of the 238 offences are missed.
- **The sequential test** cuts false alarms from 7 (with "3 of 5 frames") to 1.
- **No measurable effect here:** parking hand-over. The filter restart only helps when the median-motion check is off.

**The error analysis fixed real bugs.** On separate tuning clips it showed that a braking car missed for a moment looked like it
was *reversing*, that a bike could swap IDs with its own rider, and that a re-numbered vehicle got a second ticket. Fixing
these took false alarms on the held-out clips from **22 to 1**. In the one that remains, a bike was flagged twice after its track ID changed
([full report](docs/results/ablation.md)).

### Real-video benchmark (ready, waiting for clips)

`roadwarden benchmark data/clips` runs every labelled clip and scores it **per offence**: right type, right moment, right vehicle.
It reports precision, recall and F1 with 95% intervals (resampling whole clips), false alarms per hour, results by light, weather and
crowding, plate and GPS-speed accuracy, and a likely cause for **every** error. Clips that aren't fully labelled never count towards
precision. The scorer was itself checked against simulated traffic with known identities: same counts in 92 of 96 cases.

### Vehicle detector on real Indian traffic photos

Neither detector was trained on these photos. The model size was chosen on separate ones.

| 150 held-out photos, 208 motorcycles | YOLO26n (before) | **D-FINE-S (now)** |
|---|---|---|
| Motorcycles found | 76.4% | **93.3%** (89–97%) |
| Right number of riders | 58.2% | **74.0%** (68–80%) |
| Heads covered by the privacy search | 95.7% | **98.0%** (95–100%) |

These are street-level photos, not an elevated junction camera ([report](docs/results/detectors.md)).

### Helmet check: a trained model plus a sequential test

**The model.** A 6.8 MB ConvNeXt classifier fine-tuned on head crops from
[EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1) (2,392 photos of Indian motorcycle traffic, CC BY 4.0).
To keep the test honest, augmented copies **and near-identical burst shots** were grouped by photo, so no photo
appears in both training and test. Crops are randomly off-centred to match how the live system estimates heads.

| Held-out test: 399 head crops from 195 unseen photos | Result |
|---|---|
| Accuracy (95% CI, photo-level bootstrap) | **96.2%** (93.8–98.4%) |
| Recall: no helmet / helmet | 95.5% / 97.8% |
| Calibration error (ECE) | 0.037: its confidence can be trusted as evidence weight |
| Heads under 24 px | 50% (8 crops): the weak spot, and why tiny heads give no evidence |

All 15 errors were inspected: 2 broken dataset labels, 3 overlapping heads, 7 tiny or blurred heads, 3 real
mistakes ([error analysis](docs/results/helmet_errors.md)). They still count as errors in the 96.2%.

**On whole photos**, where it must first find the rider, the check is right **97.8%** of the time when it gives an answer
and flags 77% of bare heads; most of the rest are riders it could not find
([report](docs/results/helmet_photo.md)). [Try it on your own photo](https://sa-wasay125.github.io/roadwarden/).

**The decision.** Only people *riding a motorcycle* are judged, and evidence builds per rider. The benchmark below
uses a simulated classifier whose mistakes stick to a rider (a dark cap looks like a helmet in every frame), to find
how accurate the model must be:

<p align="center"><img src="docs/assets/helmet_benchmark.png" alt="No-helmet decision F1 and false alarms vs classifier accuracy" width="90%"></p>

At 90% per-frame accuracy: **F1 0.984 with 3 false alarms**, vs. 0.674 and 155 for a naive per-frame rule, which
also flags pedestrians and cyclists. The trained model's 96.2% clears that bar. Real-video accuracy is still to be
measured on labelled clips ([report](docs/results/helmet_benchmark.md)).

### Speed with honest error bars

<p align="center"><img src="docs/assets/speed_benchmark.png" alt="Measured vs true speed, and share of cars flagged" width="90%"></p>

| 400 simulated cars, 20–120 km/h, fresh calibration per car (2 px click error) | Result |
|---|---|
| Mean absolute error / bias | **1.50 km/h** / −0.14 km/h |
| Within ±3 km/h (≤ 100) or ±3% (> 100) | **89.8%** |
| 95% interval contains the true speed | **96.0%** |
| Cars at or below the limit flagged | **0 / 122** |
| Clear speeders (≥ 65 km/h) flagged | **226 / 226** |

Raw ground points → homography to metres → least-squares velocity over ≤ 3 s → statistical error **plus calibration
error propagated by Monte Carlo** (the homography is refitted 64× with simulated click error) → flag only if the
**95% lower bound** exceeds limit + tolerance. The driver gets the benefit of the doubt.

<p align="center"><img src="docs/assets/calibration_grid.jpg" alt="Calibration check: metric grid over lane markings" width="90%"></p>
<p align="center"><sub><code>roadwarden calibrate</code> projects a metric grid back onto the road. If it doesn't sit on the lane
markings, the calibration is wrong, and you find out before it produces a single speed. (Synthetic road; a 2 px click
error moves the 60 m mark by 86 cm.)</sub></p>

<details>
<summary><b>🐛 Six bugs the simulator caught, and how they were fixed</b></summary>
<br>

| Bug found | Root cause | Fix |
|---|---|---|
| Cars stopping at the line flagged as red-light jumps | Kalman filter tuned for smoothness (q = 50) lagged **46 px** behind a braking car | Measured lag vs. jitter across q; chose **q = 2000** (10 px lag, still 60% less jitter) |
| Slow red-light jumpers missed | Frames between the line and "clearly past" counted as evidence *against* | Only rolling back behind the line counts against; in-between is neutral |
| Parked car lost after a tracker ID switch | Hand-over compared single jittered boxes (overlap 0.578 vs 0.6 cutoff) | Compare averaged positions; retry during the new track's first second |
| All speeds ~3 km/h low, even with perfect calibration | **Truncation bias**: in/out of the calibrated area decided on noisy points | Decide in/out on the smoothed position, fit on raw points |
| 95% speed intervals covered the truth only 80% of the time | Flat 3% calibration margin underestimated far-field error | Monte Carlo propagation of click error → 96% coverage |
| Sample clip flagged "wrong-way" | The sample calibration had the lane direction backwards | Verified from real tracks; calibration preview + track log make it checkable |
</details>

<details>
<summary><b>🔎 Finding: off-the-shelf models don't transfer to every camera angle</b></summary>
<br>

<img src="docs/assets/day1_tracking.gif" alt="Day 1 tracking output on a top-down parking-lot clip" width="48%" align="right">

On a top-down parking-lot clip, COCO-pretrained YOLO found vehicles in only **19 / 95** sampled frames
(yolo26n at 960 px, conf 0.10; yolo11n was worse), and labelled this red car a *bus*. COCO has very few overhead
views of cars.

That's why RoadWarden **fine-tunes on its own labelled footage** instead of trusting pretrained weights, and why the
benchmark reports results by camera angle, time of day and weather.

<sub>Clip: "car-detection.mp4" by Intel IoT DevKit, <a href="https://github.com/intel-iot-devkit/sample-videos">sample-videos</a>,
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Annotated and cropped by RoadWarden.</sub>

<br clear="right"/>
</details>

<details>
<summary><b>🗂️ Project structure</b></summary>

```
roadwarden/
├── detector.py       D-FINE + tracking → plain Detection objects · onnx_models.py: runs the models
├── bytetrack.py      Own implementation of ByteTrack, written from the paper
├── api.py            Web API: job queue, evidence downloads
├── tracks.py         Kalman filter on the ground point · class voting · track lifecycle
├── sprt.py           Sequential Probability Ratio Test
├── signal.py         Signal state from ROI / auto-detected light / schedule
├── association.py    Rider ↔ two-wheeler ownership
├── evidence.py       Pre/post-roll clips + snapshots · ledger.py: hash chain + verify · privacy.py: blur
├── review.py         Case decisions + summary numbers · app.py: Streamlit control room
├── second_opinion.py  Local vision-language model: suggests missed cases, comments on found ones
├── plates.py         Plate detector, OCR, grammar repair, per-vehicle vote + abstain
├── helmet.py         Head crop + helmet classifier wrapper · helmet_data.py: leakage-safe dataset builder
├── speed.py          Speed + 95% CI · Monte Carlo calibration uncertainty · metric grid
├── annotations.py    Ground-truth label format (YAML per clip) + validator
├── tools/label_tool.html   Offline labelling tool
├── sim.py            Traffic simulator with ground truth · traffic.py: busy junction, real tracker
├── evaluate.py       Event-level scoring + error causes · benchmark.py: runs all labelled clips
├── pipeline.py · video.py · overlay.py · config.py · geometry.py · cli.py
└── rules/            red_light · wrong_way · triple_riding · parking · overspeed · no_helmet · baseline (naive, for ablation)
configs/              Scene and runtime configs
docs/                 Recording guide, benchmark results, and the website: demo (engine.js: all rules, detector.js: models, test.js: full test), blog
dataset/              Open benchmark: simulated junction traffic + scorer
scripts/              Reproducible benchmarks and figures
tests/                Unit + end-to-end tests
```
</details>

## 🗺️ Roadmap

<p><img alt="progress" src="https://img.shields.io/badge/progress-19%20of%2019%20days-ffd23f?style=for-the-badge"></p>

- [x] **Day 1:** Core engine: detection, tracking, Kalman smoothing, SPRT, signal state, calibration
- [x] **Day 2:** Red-light, wrong-way, triple-riding and illegal-parking rules · traffic simulator · baseline ablation
- [x] **Day 3:** Overspeed: homography → km/h with 95% CI, Monte Carlo calibration error, metric-grid check
- [x] **Days 4–5 (tools):** [Recording guide](docs/RECORDING_GUIDE.md) · [label format](docs/templates/annotation_example.yaml) · offline labelling tool · label checker
- [ ] **Days 4–5 (field work):** Record and label 40+ clips of Indian junctions (day / night / rain)
- [x] **Days 6–7 (helmet):** Helmet classifier: **96.2%** on held-out photos, per-rider sequential test, simulated benchmark
- [x] **Days 6–7 (plates):** Plate detector (AP@0.5 0.942), OCR with grammar repair, per-vehicle vote that abstains: 0 of 300 wrong plates vs 65
- [x] **Days 8–9:** Evidence clips, hash-chained ledger + `verify`, privacy blur, CPU speed-up with OpenVINO
- [x] **Day 10:** Streamlit control room: review queue, evidence viewer, analytics, audit, CSV export
- [x] **Days 11–13:** Event-level scorer + `benchmark` command, ablation study, error analysis (false alarms 22 → 1 on a busy simulated junction)
- [ ] **Days 11–13 (needs clips):** Real-video accuracy on the 40+ recorded clips
- [x] **Days 14–15:** Vision-language second opinion: triple riding found 7 → 16 of 20 on held-out photos
- [x] **Day 16:** ONNX models, web API, locked-down Docker image, and no AGPL parts left: motorcycles found 76% → 93% on held-out photos
- [x] **Days 17–19:** [Open dataset](dataset/README.md) (simulated junction, exact ground truth, its own scorer) · [blog post and demo video](https://sa-wasay125.github.io/roadwarden/blog/)
- [ ] **After that (needs clips):** Real, anonymised junction clips added to the dataset

## 🧰 Built with

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-005CED?logo=onnx&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
  <img alt="FFmpeg" src="https://img.shields.io/badge/FFmpeg-007808?logo=ffmpeg&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white">
  <img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white">
</p>

## ⚖️ Responsible use

RoadWarden is a research and portfolio project. It does **not** issue fines or connect to government systems.
Every flagged event needs **human verification**, detected bystander faces and plates are blurred in evidence clips, and footage
for the dataset is recorded with permission and anonymised.

## 📄 Licences and credits

- **RoadWarden's own code, figures, demo animation and video:** [MIT](LICENSE). **The open dataset:** [CC BY 4.0](dataset/README.md).
- **Vehicle detector** (`weights/dfine_s.onnx`): [D-FINE-S](https://github.com/Peterande/D-FINE), Peng et al. (2024), Apache-2.0, exported to ONNX.
- **Plate detector** (`weights/plate_det.onnx`): fine-tuned from D-FINE-N, Apache-2.0. **Helmet classifier** (`weights/helmet_cls.onnx`): fine-tuned from
  ConvNeXt-Atto via [timm](https://github.com/huggingface/pytorch-image-models), Apache-2.0. [Model cards](weights/README.md).
- **Tracking:** our own code, following the [ByteTrack paper](https://arxiv.org/abs/2110.06864) (Zhang et al., 2022).
- **No AGPL code or models are used by default.** Ultralytics YOLO (AGPL-3.0) is only an optional extra for comparing results (`.[vision]`).
  Early commits contain two small YOLO-based models, which stay AGPL-3.0.
- **Day 1 tracking clip:** Intel IoT DevKit [sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0, modified.
- **Helmet training data:** EdgeVision Dataset, Gajjar et al. (2026), Mendeley Data, [doi:10.17632/j82bnw7gsr.1](https://doi.org/10.17632/j82bnw7gsr.1), CC BY 4.0, cropped and resized.
- **Plate training data:** IURS Indian Number Plate Dataset (NPDS), Talaviya et al., Mendeley Data, [doi:10.17632/sxrnr7hwtk.1](https://doi.org/10.17632/sxrnr7hwtk.1), CC BY 4.0, re-split and converted.
- **Plate text** (`weights/plate_ocr.onnx`): `cct-xs-v2-global-model` from [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), MIT ([licence text](weights/plate_ocr.LICENSE)), not changed. [EasyOCR](https://github.com/JaidedAI/EasyOCR), Apache-2.0, is an optional alternative.
- **Web demo samples:** made from the Intel IoT DevKit [sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0. The number plate in the sample photo is invented. The demo runs on ONNX Runtime Web, MIT.
- **Control room (optional):** [Streamlit](https://github.com/streamlit/streamlit), Apache-2.0.
- **Second opinion (optional):** [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and [Transformers](https://github.com/huggingface/transformers), both Apache-2.0. The model is downloaded, not included here.
- **Triple-riding test labels** (`scripts/data/edgevision_riders.csv`): derived from the EdgeVision boxes, checked and corrected by eye, CC BY 4.0.
- **CPU engine (optional):** [OpenVINO](https://github.com/openvinotoolkit/openvino), Apache-2.0.
- **Models run on** [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) or OpenVINO; the web API uses [FastAPI](https://github.com/fastapi/fastapi) (MIT).
- Every dataset and its licence: [`DATA_SOURCES.md`](DATA_SOURCES.md). Research-only data is never redistributed.

<p align="center"><sub>Built by <a href="https://github.com/sa-wasay125">@sa-wasay125</a> · ⭐ Star the repo if it is useful</sub></p>
