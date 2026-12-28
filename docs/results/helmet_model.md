# Helmet classifier: held-out test results

399 head crops from 195 photos never seen in training (augmented copies grouped by original photo). Target from the simulated benchmark: **≥ 90%** per-frame accuracy.

| Metric | Value |
|---|---|
| Accuracy (95% CI, photo-level bootstrap) | **96.5%** (94.5% to 98.2%) |
| Balanced accuracy | 96.1% |
| Recall: no_helmet / helmet | 97.4% / 94.8% |
| Precision: no_helmet / helmet | 97.4% / 94.8% |
| Calibration error (ECE) | 0.030 |
| Meets ≥ 90% target | yes |

## By head size

| Head size | Crops | Accuracy |
|---|---|---|
| < 24 px | 8 | 75.0% |
| 24-40 px | 23 | 95.7% |
| 40-80 px | 73 | 98.6% |
| > 80 px | 295 | 96.6% |

## By source

| Source | Crops | Accuracy |
|---|---|---|
| edgevision | 399 | 96.5% |

## Training data

| Source | Licence |
|---|---|
| edgevision | CC BY 4.0 |

Reproduce: `python scripts/train_helmet.py --data <crops>`. Public datasets are photos, not RoadWarden's camera angle: real-footage accuracy is measured separately on labelled clips.
