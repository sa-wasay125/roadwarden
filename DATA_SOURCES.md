# Data sources

Every dataset used to train or evaluate RoadWarden is listed here with its licence. Rules:

- **Only free data with a licence that allows it.** Licence unknown = not used until confirmed.
- **Attribution** for CC BY data is given here and in the model report.
- **Research-only data** (e.g. AI City Challenge) may train models for this research project but is
  **never redistributed** in RoadWarden's dataset release, and models trained on it are marked research-only.
- **Splits are grouped by original photo / video** (`roadwarden/helmet_data.py`), so test results never
  include augmented copies of training images.

| Dataset | Used for | Licence | Link | Status |
|---|---|---|---|---|
| Intel IoT DevKit sample-videos (`car-detection.mp4`) | Day 1 tracking demo; one frame is the photo demo's sample | CC BY 4.0 | [github.com/intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) | used |
| Intel IoT DevKit sample-videos (`person-bicycle-car-detection.mp4`) | Signal-jump demo: 11 s cut, with a pretend stop line and light | CC BY 4.0 | [github.com/intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) | used |
| **EdgeVision Dataset**: Gajjar, K., Patel, N., Patel, R., Patel, K., Dabhi, C., Trivedi, H., Goyani, M., Bhatt, C. (2026), Mendeley Data V1, doi:10.17632/j82bnw7gsr.1. 2,392 motorcycle traffic images, Helmet / NoHelmet / BikeWithRider boxes | Helmet classifier (head crops, re-split by photo); second-opinion test: 159 bikes, rider counts checked by eye (`scripts/data/edgevision_riders.csv`) | **CC BY 4.0**, confirmed from the dataset record | [data.mendeley.com/datasets/j82bnw7gsr](https://data.mendeley.com/datasets/j82bnw7gsr/1) | used (`scripts/download_edgevision.py`) |
| **IURS Indian Number Plate Dataset (NPDS)**: Talaviya, V., Kathiriya, H., Patel, V., Patel, K., Kevadiya, P., Trivedi, H., Mendeley Data V1, doi:10.17632/sxrnr7hwtk.1. 19,309 augmented images of ~3,354 Indian vehicle photos, plate boxes | Plate detector (re-split by original photo; its own splits leak 1,513 photos) | **CC BY 4.0**, confirmed from the dataset record | [data.mendeley.com/datasets/sxrnr7hwtk](https://data.mendeley.com/datasets/sxrnr7hwtk/1) | used (`scripts/download_npds.py`) |
| **fast-plate-ocr** `cct-xs-v2-global-model` (a model, not a dataset; its training photos are not listed) | Reads the text on plates | **MIT** | [github.com/ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | used (`weights/plate_ocr.onnx`) |
| *Further helmet / plate datasets* | Helmet classifier, plate detector | to confirm before use | see [Recording guide §7](docs/RECORDING_GUIDE.md) | pending |
