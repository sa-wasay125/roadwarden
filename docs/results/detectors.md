# Vehicle detectors on real Indian traffic photos

Photos: [EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1), CC BY 4.0, scaled to 1280 px. No detector was trained on them. 150 photos, 208 motorcycles, 300 heads (test split). 95% intervals by resampling photos. The model size was chosen on separate photos.

| Detector | Motorcycles found | Right number of riders | Heads covered | Heads covered (privacy search) | ms / photo |
|---|---|---|---|---|---|
| `yolo26n.pt` | 76.4% (70%–82%) | 58.2% (51%–65%) | 93.3% (90%–96%) | 95.7% (92%–98%) | 26 |
| `dfine_s.onnx` | 93.3% (89%–97%) | 74.0% (68%–80%) | 96.0% (93%–98%) | 98.0% (95%–100%) | 31 |

- **Right number of riders** counts a missed motorcycle as wrong.
- **Heads covered** is what face blurring depends on: a head outside every detected person stays visible.
- Rider counts of one and two come from the dataset's own labels, which contain some mistakes, so no detector can reach 100%.
- Speed: 4-core CPU, one photo at a time. `.pt` files run through OpenVINO, `.onnx` files through ONNX Runtime.
- Street-level photos, not an elevated junction camera.

Reproduce: `python scripts/detector_benchmark.py --split test --report weights/yolo26n.pt weights/dfine_s.onnx`
