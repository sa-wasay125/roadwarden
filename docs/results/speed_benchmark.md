# Speed benchmark (simulated perspective highway)

400 cars · true speed 20–120 km/h · fresh calibration per car with 2 px click error · 3 px box jitter · 5% missed detections · held-out seed 2026. Limit 50 km/h + 5 km/h tolerance; a car is flagged only if its **95% lower bound** exceeds 55 km/h.

| Metric | Value |
|---|---|
| Mean absolute error | **1.50 km/h** |
| Bias | -0.14 km/h |
| RMSE | 1.96 km/h |
| Within ±3 km/h (≤100) / ±3% (>100) | **89.8%** |
| 95% CI actually contains the true speed | **96.0%** (target 95%) |
| Cars at or under the limit that were flagged | **0 / 122** |
| Cars at or under limit + tolerance that were flagged | **0** |
| Clear speeders (≥ 65 km/h) flagged | **226 / 226** |

## By speed band

| True speed (km/h) | Cars | MAE (km/h) | Flagged |
|---|---|---|---|
| 20–50 | 122 | 1.17 | 0 / 122 (0%) |
| 50–55 | 17 | 1.28 | 0 / 17 (0%) |
| 55–65 | 35 | 1.27 | 30 / 35 (86%) |
| 65–90 | 121 | 1.49 | 121 / 121 (100%) |
| 90–120 | 105 | 2.00 | 105 / 105 (100%) |

Cars just over the tolerance (55–65 km/h) are flagged only when the measurement is precise enough to be sure: the benefit of the doubt goes to the driver. Reproduce: `python scripts/speed_benchmark.py`.
