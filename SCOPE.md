# RoadWarden: Project Description & Scope

## One-line summary
RoadWarden is a fully local, CPU-first AI system that watches traffic camera video,
detects six types of traffic violations, reads number plates without guessing,
captures tamper-evident evidence, and sends every case to a human reviewer.
Accuracy is reported on a public, event-level benchmark.

## Problem
Manual traffic enforcement in Indian cities doesn't scale. Existing automated
systems tend to have three weaknesses:
1. **False positives**, from jittery detections, pedestrians miscounted as
   riders, and plates "read" from blur.
2. **Weak evidence**: snapshots without context, records that can be edited
   silently, and no audit trail.
3. **Unproven accuracy**: numbers from a handful of images instead of real
   video with confidence ranges.

## Goal
Build a system that is **measurably more reliable** than typical hackathon/student
systems. It must be fast enough for live CPU use and careful enough that its
output could stand up to review.

## Target success metrics
| Metric | Target |
|---|---|
| Event-level F1 (all violation types) | ≥ 0.92, reported with 95% confidence interval |
| False alarms on violation-free footage | ≤ 0.5 per camera-hour |
| Plate exact-match accuracy (when the system commits to a read) | ≥ 95%; it abstains instead of guessing |
| Throughput | ≥ 15 FPS on a laptop CPU (1080p input) |
| Evidence integrity | 100% of tampering detected by ledger verifier |
| Benchmark size | ≥ 40 real videos (day/night/rain) + negative controls |

## In scope

### 1. Detection & tracking
- D-FINE vehicle + person detection (Apache-2.0), ByteTrack-style multi-object tracking
- Kalman-smoothed trajectories on the vehicle's ground contact point
- Class stabilisation (majority class over track life, fixes car↔truck flips)
- Zoomed second-pass crops only for small two-wheelers / riders

### 2. Violations (6 types)
| Violation | Method |
|---|---|
| Red-light / stop-line jump | Signal state (ROI colour, auto-detected light, or controller schedule) + hysteresis line crossing |
| Wrong-way driving | Lane polygons with expected direction, smoothed velocity vector |
| Overspeeding | Homography ground-plane calibration → real km/h, windowed regression, enforcement tolerance |
| Triple riding | One-owner rider↔bike assignment, pedestrian rejection |
| No helmet | **Custom-trained** helmet / no-helmet classifier on head crops |
| Illegal parking | Dwell-time in no-parking zones while stationary |

### 3. Decision logic
- **Sequential Probability Ratio Test (SPRT)** per track and violation, with configurable
  false-alarm / miss rates. Replaces fixed "3-of-5 frames" voting.
- **VLM second opinion** (small local model, e.g. Qwen2-VL / SmolVLM) for borderline
  cases only (confidence 0.5–0.8) → confirm, reject, or escalate to a human

### 4. Number-plate recognition
- **Custom-trained** plate detector + OCR (EasyOCR / PaddleOCR)
- Multi-frame, per-character confidence voting
- Indian plate grammar (standard + BH series), state-code validation,
  position-aware character correction (O↔0, I↔1, …)
- **Abstain rule**: returns `UNREADABLE` rather than a guess

### 5. Evidence & integrity
- Pre/post-roll H.264 clips (default 3 s + 3 s), key-frame snapshot, plate crop
- SQLite (WAL) ledger with **SHA-256 hash chain** over every event and review action
- `verify-ledger` command proves nothing was edited or deleted

### 6. Privacy
- Bystander face/head blur and uninvolved plate blur in exported evidence
- Mandatory human verification before any case is final

### 7. Control room (Streamlit)
Tabs: Live/Process · Review Queue (approve/reject + notes) · Evidence Browser ·
Analytics · Calibration · Audit & Integrity · Benchmarks

### 8. Evaluation
- Event-level matching (type + time window), per-violation precision/recall/F1
- Bootstrap 95% confidence intervals, false alarms per camera-hour
- Plate exact-match + character error rate, abstain rate
- Ablations: SPRT vs fixed voting, with/without Kalman, with/without VLM
- Written error analysis (night, rain, occlusion, crowding)

### 9. Engineering & deployment
- ONNX / OpenVINO export for CPU speed
- FastAPI endpoint for processing a video and querying events
- Docker image, CLI (`run`, `eval`, `verify-ledger`, `calibrate`), unit tests

### 10. Public outputs (differentiators)
- **Open dataset** of labelled Indian traffic-violation clips (Hugging Face / Kaggle)
- **Technical blog post** explaining design decisions with ablation charts
- GitHub repo with README, architecture diagram, results table, demo video

## Out of scope
- Issuing real challans or connecting to government (VAHAN / e-Challan) systems
- Multi-camera re-identification across junctions
- GPU / edge-device (Jetson) optimisation
- Cloud hosting, user accounts, mobile app
- Lane-change / seatbelt / phone-use detection (possible future work)
- Recording public footage without permission. Data collection follows local rules
  and the dataset release is anonymised.

## Assumptions & dependencies
- Fixed (non-moving) camera per scene, calibrated once
- Free GPU (Colab/Kaggle) available for training only; inference is CPU-only
- Footage: own recordings + permitted public datasets
- Speed accuracy depends on calibration quality (measured road markings)

## Key risks
| Risk | Mitigation |
|---|---|
| Not enough labelled data | Mix public helmet/plate datasets with own clips; label only violation windows for video |
| Night / rain accuracy drops | Dedicated test split; report separately rather than hide it |
| CPU speed with extra models | Run helmet/plate/VLM only on candidate tracks, not every frame |
| Speed estimation error | Enforcement tolerance; report measured error against known-speed runs |

## Timeline (19 days)
| Days | Work |
|---|---|
| 1–3 | Core engine, 6 violation rules, speed calibration |
| 4–5 | Data collection + labelling |
| 6–7 | Train helmet + plate models, plate OCR |
| 8–9 | Evidence ledger, privacy, CPU speed-up |
| 10 | Streamlit control room |
| 11 | Evaluation harness |
| 12–13 | Benchmark, error analysis, fixes |
| 14–15 | VLM second-opinion layer + ablation |
| 16 | ONNX/OpenVINO, FastAPI, Docker |
| 17 | Dataset release |
| 18 | Blog post |
| 19 | README, demo video, final report |

## Deliverables
1. Source code on GitHub (tested, documented)
2. Trained helmet and plate models + training notebooks
3. Benchmark report with confidence intervals and ablations
4. Public labelled dataset
5. Streamlit control room + FastAPI + Docker image
6. Demo video and technical blog post
