# Plate detector: held-out test results

265 test photos with 282 plates, never seen in training: augmented copies were grouped by original photo and near-identical photos merged before splitting (the dataset's own splits leak). The photos are heavily augmented (grayscale, noise, flips), so this measures detection on altered photos, not live video.

| Model | AP@0.5 (95% CI) | AP@0.5:0.95 | Precision | Recall | ms / photo |
|---|---|---|---|---|---|
| `plate_det.onnx` | **0.942** (0.910–0.969) | 0.557 | 0.900 | 0.926 | 16 |
| `plate_det.pt` | **0.962** (0.933–0.985) | 0.606 | 0.953 | 0.943 | 14 |

Precision and recall at confidence 0.35. Intervals by resampling photos. Every model is scored by the same code. Speed: 4-core CPU.

`plate_det.onnx` is the default (D-FINE-N base, Apache-2.0). `plate_det.pt` is the earlier YOLO26n model (AGPL-3.0).

Training data: IURS Indian Number Plate Dataset (NPDS), CC BY 4.0. Reproduce: `python scripts/download_npds.py && python scripts/prepare_plate_data.py && python scripts/train_plates_onnx.py && python scripts/plate_detector_benchmark.py weights/plate_det.onnx weights/plate_det.pt`.
