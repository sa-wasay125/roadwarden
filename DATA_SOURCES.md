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
| Intel IoT DevKit sample-videos (`car-detection.mp4`) | Day 1 tracking demo | CC BY 4.0 | [github.com/intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) | used |
| *Helmet datasets* | Helmet classifier | to confirm before use | see [Recording guide §7](docs/RECORDING_GUIDE.md) | pending |
