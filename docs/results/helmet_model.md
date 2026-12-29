# Helmet classifier: held-out test results

399 head crops from 195 photos never seen in training (augmented copies grouped by original photo). Target from the simulated benchmark: **≥ 90%** per-frame accuracy.

| Metric | Value |
|---|---|
| Accuracy (95% CI, photo-level bootstrap) | **96.2%** (93.8% to 98.4%) |
| Balanced accuracy | 96.6% |
| Recall: no_helmet / helmet | 95.5% / 97.8% |
| Precision: no_helmet / helmet | 98.8% / 91.6% |
| Calibration error (ECE) | 0.037 |
| Meets ≥ 90% target | yes |

## By head size

| Head size | Crops | Accuracy |
|---|---|---|
| < 24 px | 8 | 50.0% |
| 24-40 px | 23 | 87.0% |
| 40-80 px | 73 | 100.0% |
| > 80 px | 295 | 97.3% |

## By source

| Source | Crops | Accuracy |
|---|---|---|
| edgevision | 399 | 96.2% |

## Training data

| Source | Licence |
|---|---|
| edgevision | CC BY 4.0 |

Reproduce: `python scripts/train_helmet_onnx.py --data <crops>`. Public datasets are photos, not RoadWarden's camera angle: real-footage accuracy is measured separately on labelled clips.
