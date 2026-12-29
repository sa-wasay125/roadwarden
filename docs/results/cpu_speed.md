# CPU speed

Full pipeline (detection, tracking, rules, plate reading, evidence buffering) on a 4-core Intel Xeon @ 2.3 GHz, no GPU.
Clip: Intel `car-detection.mp4`, 768x432, 300 frames, detector at 960 px. Two runs each.

| Engine | Detect + track | Whole pipeline |
|---|---|---|
| PyTorch | 39-41 ms/frame | 22.6-23.2 fps |
| **OpenVINO** (same weights) | 20-21 ms/frame | **38.6-39.0 fps** |

Same weights, near-identical output: over 40 frames from two clips, 617 of PyTorch's 622 boxes had an OpenVINO match
(same class, IoU > 0.9; OpenVINO gave 620 boxes), with confidences within 0.025.

This is a quiet clip with few vehicles. Busy scenes run slower: more plates are read, more heads are classified, and
exporting a clip shares the same CPU (34 fps on this clip while one violation was exported). `annotated.mp4` also costs time.

Reproduce: `python scripts/profile_pipeline.py --set backend=openvino` (or `backend=pytorch`).
