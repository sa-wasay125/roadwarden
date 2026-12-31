# Helmet check on a single photo, end to end

What the live demo page does: find riders, estimate each head, classify it. 200 test photos from
[EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1) (CC BY 4.0) that no model here was trained on. 95% intervals by resampling photos.

| Measure | Result |
|---|---|
| Right, when it gives an answer | **97.8% (96%–99%)** |
| Bare heads flagged | 77.1% (72%–83%) |
| "No helmet" flags that are right | 98.6% (97%–100%) |
| Helmets wrongly flagged | 2.2% (0%–5%) |

| Really wearing | Heads | Said "no helmet" | Said "helmet" | Not sure | Not checked |
|---|---|---|---|---|---|
| No helmet | 266 | 205 | 4 | 9 | 48 |
| Helmet | 134 | 3 | 106 | 6 | 19 |

- **Not checked:** the rider or the bike was not found, or the head is under 16 px. These count as misses in "bare heads flagged".
- "Not sure" is a score between 0.2 and 0.8; the limits were chosen on separate photos.
- Street-level photos. One photo is a hint; on video, RoadWarden adds up many frames before it flags anyone.

Reproduce: `python scripts/helmet_photo_benchmark.py`
