# Weights

All four models are ONNX files that run on ONNX Runtime or OpenVINO. None of them contains Ultralytics code or weights.

| File | What | Base | Fine-tuned on | Licence |
|---|---|---|---|---|
| `dfine_s.onnx` (21 MB) | Vehicles, people and traffic lights | [D-FINE-S](https://github.com/Peterande/D-FINE) (COCO), Apache-2.0 | not fine-tuned | Apache-2.0 |
| `helmet_cls.onnx` (6.8 MB) | Helmet / no_helmet for a head crop, 160 px | ConvNeXt-Atto from [timm](https://github.com/huggingface/pytorch-image-models) (ImageNet), Apache-2.0 | EdgeVision (CC BY 4.0) | Apache-2.0 |
| `plate_det.onnx` (8 MB) | Number plates, 416 px | D-FINE-N (COCO), Apache-2.0 | IURS NPDS (CC BY 4.0) | Apache-2.0 |
| `plate_ocr.onnx` (3.3 MB) | Text on a plate crop, 128 x 64 px | `cct-xs-v2-global-model` from [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | not fine-tuned | MIT ([text](plate_ocr.LICENSE)) |

The first three files store weights as 16-bit numbers to halve their size. Confidence scores are rescaled so that 0.25 is the normal cut-off, as in the rest of the code.

## dfine_s.onnx

On 150 held-out photos of Indian traffic it finds **93.3%** of motorcycles, against 76.4% for YOLO26n
([report](../docs/results/detectors.md)). Reproduce: `python scripts/export_dfine.py`.

> Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., Wu, F. (2024). *D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement.*

## helmet_cls.onnx

Held-out test (399 crops from 195 photos): accuracy **96.2%** (95% CI 93.8–98.4%), balanced accuracy 96.6%, calibration
error 0.037. Heads under 24 px: 50%, so tiny heads are a known weak spot.
Details: [results](../docs/results/helmet_model.md), [errors](../docs/results/helmet_errors.md).

Intended use: judging heads of riders already matched to a motorcycle, as evidence for a per-rider sequential test, with human
review. Not validated on elevated CCTV views yet (training photos are street-level).

**Training data credit:** Gajjar, K., Patel, N., Patel, R., Patel, K., Dabhi, C., Trivedi, H., Goyani, M.,
Bhatt, C. (2026). *EdgeVision Dataset*. Mendeley Data, V1. doi:10.17632/j82bnw7gsr.1. CC BY 4.0. Changes: head boxes cropped, jittered and resized.

Reproduce: `python scripts/download_edgevision.py`, then
`python scripts/prepare_helmet_data.py --out data/helmet_crops --src data/raw/edgevision name=edgevision license="CC BY 4.0" box=head`,
then `python scripts/train_helmet_onnx.py --data data/helmet_crops`.

## plate_det.onnx

Held-out test (265 photos, 282 plates, grouped by original photo): AP@0.5 **0.942** (0.910–0.969), precision 0.900, recall 0.926.
The earlier AGPL-licensed YOLO26n model scored 0.962 (0.933–0.985): slightly higher, with overlapping intervals.
Details: [results](../docs/results/plate_detector.md).

The source photos are grayscale and heavily augmented, so live frames are converted to grayscale before detection. Plates are only
reported when several frames agree ([reading benchmark](../docs/results/plate_ocr.md)).

**Training data credit:** Talaviya, V., Kathiriya, H., Patel, V., Patel, K., Kevadiya, P., Trivedi, H. *Indian Number
Plate Dataset (IURS) - NPDS*. Mendeley Data, V1. doi:10.17632/sxrnr7hwtk.1. CC BY 4.0. Changes: re-split by original
photo, near-duplicates merged, one upright copy per photo kept, converted from COCO format.

Reproduce: `python scripts/download_npds.py && python scripts/prepare_plate_data.py && python scripts/train_plates_onnx.py`.

## plate_ocr.onnx

On 110 real Indian plates, one photo each: 84 right, 1 wrong, 25 unread ([report](../docs/results/plate_real.md)). It has room for
10 characters, so 11-character plates are left unread, and readings that look like they lost a digit are thrown away.
RoadWarden only adds four metadata fields to the original file. The authors don't list the training photos.
