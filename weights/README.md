# Weights

| File | What | Trained on | Licence |
|---|---|---|---|
| `helmet_cls.pt` (3.2 MB) | Helmet / no_helmet head-crop classifier, YOLO26n-cls fine-tuned at 128 px | EdgeVision (CC BY 4.0), head crops re-split by photo with near-duplicates grouped | **AGPL-3.0** (fine-tuned from Ultralytics weights); training data credit below |
| `plate_det.pt` (5.4 MB) | One-class number-plate detector, YOLO26n fine-tuned at 512 px | IURS NPDS (CC BY 4.0), re-split by original photo, upright copies | **AGPL-3.0** (fine-tuned from Ultralytics weights); training data credit below |
| `yolo26n.pt`, `yolo11n.pt` | COCO detectors (not committed: download from Ultralytics) | COCO | AGPL-3.0 |

**helmet_cls.pt results** (held-out test, 399 crops / 195 photos): accuracy **96.5%** (95% CI 94.5–98.2%),
balanced accuracy 96.1%, calibration error 0.030. Details: [`docs/results/helmet_model.md`](../docs/results/helmet_model.md),
errors: [`docs/results/helmet_errors.md`](../docs/results/helmet_errors.md).
Intended use: judging heads of riders already matched to a motorcycle, as evidence for a per-rider sequential
test, with human review. Not validated on elevated CCTV views yet (training photos are street-level).

**Training data credit:** Gajjar, K., Patel, N., Patel, R., Patel, K., Dabhi, C., Trivedi, H., Goyani, M.,
Bhatt, C. (2026). *EdgeVision Dataset*. Mendeley Data, V1. doi:10.17632/j82bnw7gsr.1. CC BY 4.0. Changes:
head boxes cropped, jittered and resized to 128 px.

Reproduce: `python scripts/download_edgevision.py`, then
`python scripts/prepare_helmet_data.py --out data/helmet_crops --src data/raw/edgevision name=edgevision license="CC BY 4.0" box=head`,
then `python scripts/train_helmet.py --data data/helmet_crops`.

## plate_det.pt

**Results** (held-out test, 265 photos / 282 plates, grouped by original photo): precision
**0.956**, recall **0.940**, mAP@0.5 **0.960**, mAP@0.5:0.95 0.607;
31 ms per image on CPU. Details: [`docs/results/plate_detector.md`](../docs/results/plate_detector.md).
The source photos are grayscale and heavily augmented, so live frames are converted to grayscale before detection.
Intended use: finding the plate on a tracked vehicle so it can be read across frames; plates are only reported when
frames agree ([reading benchmark](../docs/results/plate_ocr.md)).

**Training data credit:** Talaviya, V., Kathiriya, H., Patel, V., Patel, K., Kevadiya, P., Trivedi, H. *Indian Number
Plate Dataset (IURS) - NPDS*. Mendeley Data, V1. doi:10.17632/sxrnr7hwtk.1. CC BY 4.0. Changes: re-split by original
photo, near-duplicates merged, one upright copy per photo kept, converted from COCO to YOLO.

Reproduce: `python scripts/download_npds.py && python scripts/prepare_plate_data.py && python scripts/train_plates.py`.
