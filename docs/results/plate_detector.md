# Plate detector: held-out test results

Test photos were never seen in training: augmented copies were grouped by original photo and
near-identical photos merged before splitting (the dataset's own splits leak). The source images are
heavily augmented (grayscale, noise, flips), so this measures detection on altered photos, not live video.

265 test photos with 282 plates.

| Metric | Value |
|---|---|
| Precision | **0.956** |
| Recall | **0.940** |
| F1 | 0.948 |
| mAP@0.5 | **0.960** |
| mAP@0.5:0.95 | 0.607 |
| CPU inference | 30.6 ms / image at 512 px |

Training data: IURS Indian Number Plate Dataset (NPDS), CC BY 4.0. Reproduce:
`python scripts/download_npds.py && python scripts/prepare_plate_data.py && python scripts/train_plates.py`.
