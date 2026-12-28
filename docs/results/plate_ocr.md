# Plate reading: synthetic benchmark

300 simulated vehicles (held-out seed 2026; voter thresholds tuned on seed 7), each seen in
8 frames while approaching: plate text grows from 10 to 34 px tall, with per-vehicle blur and tilt,
motion blur, noise and JPEG compression. 40% are two-row motorcycle plates. Plates are rendered with free
fonts (DejaVu, Liberation) and read by EasyOCR, so this tests the **reading and voting logic**; accuracy on
real plates is measured on labelled clips.

## One plate per vehicle, from 8 frames

| Method | Correct plate | Wrong plate | No plate (abstain) |
|---|---|---|---|
| best frame | 51.7% | **48.3%** | 0.0% |
| majority | 49.3% | **50.7%** | 0.0% |
| RoadWarden | 60.7% | **3.0%** | 36.3% |

A wrong plate fines an innocent owner; an abstained one goes to a human. Thresholds were chosen on the dev
seed treating one wrong plate as five times worse than one abstention.

## Per frame, by plate text height

| Text height | Frames | Exact (raw OCR) | Exact (after format repair) |
|---|---|---|---|
| < 14 px | 600 | 14.0% | 25.2% |
| 14-20 px | 449 | 30.5% | 47.7% |
| 20-28 px | 727 | 41.3% | 68.5% |
| >= 28 px | 624 | 46.3% | 75.3% |

Over all frames: raw 33.8%, after format repair 55.5%.
