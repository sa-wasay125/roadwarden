# Simulated benchmark: decision logic under detector noise

Held-out seed 2026 · 300 episodes per setting (1.8 simulated hours) · 10 scenario types incl. 6 *should-not-fire* cases. Detections are simulated, so this isolates rule logic; it does not measure the detector.

## Headline (σ = 3 px jitter, 5% missed detections)

| Violation | RoadWarden F1 | Baseline F1 | RoadWarden FP | Baseline FP |
|---|---|---|---|---|
| red_light | **1.000** | 0.612 | 0 | 38 |
| wrong_way | **1.000** | 0.606 | 0 | 39 |
| triple_riding | **1.000** | 1.000 | 0 | 0 |
| illegal_parking | **1.000** | 0.000 | 0 | 0 |
| **all (micro)** | **1.000** | 0.627 | 0 | 77 |

## Robustness sweep (micro-averaged over all violation types)

| Jitter σ (px) | Missed dets | RoadWarden P / R / F1 | Baseline P / R / F1 | False alarms / hour (ours vs baseline) |
|---|---|---|---|---|
| 2 | 5% | 1.000 / 1.000 / **1.000** | 0.573 / 0.750 / 0.650 | 0.0 vs 37.8 |
| 3 | 5% | 1.000 / 1.000 / **1.000** | 0.539 / 0.750 / 0.627 | 0.0 vs 43.4 |
| 5 | 5% | 1.000 / 1.000 / **1.000** | 0.411 / 0.750 / 0.531 | 0.0 vs 72.7 |
| 8 | 5% | 1.000 / 1.000 / **1.000** | 0.307 / 0.750 / 0.436 | 0.0 vs 114.4 |
| 2 | 15% | 1.000 / 1.000 / **1.000** | 0.588 / 0.750 / 0.659 | 0.0 vs 35.5 |
| 3 | 15% | 1.000 / 1.000 / **1.000** | 0.545 / 0.750 / 0.632 | 0.0 vs 42.3 |
| 5 | 15% | 1.000 / 1.000 / **1.000** | 0.427 / 0.750 / 0.544 | 0.0 vs 68.2 |
| 8 | 15% | 1.000 / 0.975 / **0.987** | 0.337 / 0.750 / 0.465 | 0.0 vs 99.8 |

Baseline = raw boxes, no hysteresis, 3-of-5 frame voting, no grace period, no rider ownership, no ID hand-over; same motion thresholds as RoadWarden. Reproduce: `python scripts/sim_benchmark.py`.
