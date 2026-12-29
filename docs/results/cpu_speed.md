# CPU speed

Full pipeline (detection, tracking, rules, plate reading, evidence buffering) on a 4-core Intel Xeon @ 2.3 GHz, no GPU.
Clip: Intel `car-detection.mp4`, 768x432, 300 frames. Two runs each, on the same day.

| Detector | Engine | Detect + track | Whole pipeline |
|---|---|---|---|
| **D-FINE-S** (default) | **OpenVINO** | 52-55 ms/frame | **16.6-17.5 fps** |
| D-FINE-S | ONNX Runtime | 162 ms/frame | 5.7 fps |
| YOLO26n (earlier default, AGPL-3.0) | OpenVINO | 31-36 ms/frame | 24-29 fps |

- **Accuracy was chosen over speed:** D-FINE-S finds 93% of motorcycles on held-out photos, YOLO26n 76% ([report](detectors.md)).
- **Install the `fast` extra.** OpenVINO is about three times as fast here and is used automatically when present.
- To go faster on long videos, analyse every second frame: `--set frame_stride=2` in the profiler, `frame_stride` in `configs/runtime.yaml`.
- The machine is a shared virtual one, so its speed changes from day to day. On a faster day the earlier default reached 39 fps.
- This is a quiet clip with few vehicles. Busy scenes run slower: more plates are read, more heads are classified, and
  exporting a clip shares the same CPU. `annotated.mp4` also costs time.

Reproduce: `python scripts/profile_pipeline.py --frames 300 --set backend=openvino` (or `backend=onnxruntime`).
