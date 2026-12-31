# Plate reading: synthetic benchmark

300 simulated vehicles (held-out seed 2026; voter thresholds tuned on seed 7), each seen in
8 frames while approaching: plate text grows from 10 to 34 px tall, with per-vehicle blur and tilt,
motion blur, noise and JPEG compression. 40% are two-row motorcycle plates. Plates are rendered with free
fonts (DejaVu, Liberation) and read by PlateNet (fast-plate-ocr cct-xs-v2, MIT), so this tests the **reading and voting logic**.
Real plates: [plate_real.md](plate_real.md).

## One plate per vehicle, from 8 frames

| Method | Correct plate | Wrong plate | No plate (abstain) |
|---|---|---|---|
| best frame | 76.3% | **21.7%** | 2.0% |
| majority | 75.3% | **22.7%** | 2.0% |
| RoadWarden | 71.3% | **0.0%** | 28.7% |

A wrong plate fines an innocent owner; an abstained one goes to a human. Thresholds were chosen on the dev
seed treating one wrong plate as five times worse than one abstention.

## Per frame, by plate text height

| Text height | Frames | Exact (raw OCR) | Exact (after format repair) |
|---|---|---|---|
| < 14 px | 600 | 34.0% | 33.0% |
| 14-20 px | 449 | 60.6% | 56.3% |
| 20-28 px | 727 | 71.5% | 68.2% |
| >= 28 px | 624 | 73.7% | 69.7% |

Over all frames: raw 60.7%, after format repair 57.6%.
