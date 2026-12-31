---
license: cc-by-4.0
pretty_name: RoadWarden Junction Benchmark
tags: [traffic, tracking, event-detection, simulation, tabular]
size_categories: [1M<n<10M]
---

# RoadWarden Junction Benchmark

**Can your rules tell a traffic violation from a noisy detector?** 54 minutes of simulated junction traffic, given as the boxes a
detector would report, with every real offence listed.

> **This is simulated data, not camera footage.** It tests tracking and decision rules. It says nothing about how well a detector
> sees real vehicles. No people, faces or real number plates are in it.

| Split | Clips | Minutes | Vehicles | Boxes | Scored offences |
|---|---|---|---|---|---|
| `dev` | 12 | 18 | 1,134 | 412,548 | 117 |
| `test` | 24 | 36 | 2,246 | 812,560 | 238 |

Four offences: red-light jump, wrong way, triple riding and illegal parking. Vehicles queue, follow and hide each other. Boxes jitter,
go missing in bursts and sometimes get the wrong class, and they carry **no identity**, so you have to track them yourself.

## Results so far (test split)

| Method | Found | Missed | False alarms | F1 |
|---|---|---|---|---|
| RoadWarden | 238 | 0 | 1 | **0.998** |
| Simple frame-by-frame rules | 187 | 51 | 1,334 | 0.213 |

RoadWarden's rules and this simulator have the same author, so its score is expected to be high. Results from other people's
methods are more interesting: open an issue to add yours.

## Files

| File | Columns |
|---|---|
| `{dev,test}/detections.csv.gz` | clip, frame, det, class, x1, y1, x2, y2, conf |
| `{dev,test}/identities.csv.gz` | clip, frame, det, object (which vehicle a box really was; people are negative, stray boxes 0) |
| `{dev,test}/events.csv` | clip, type, object, t (seconds), vehicle, scored (0 = borderline, ignored) |
| `scene.json` | Stop line, lane, no-parking zone, signal timing, limits |
| `answers/*.csv` | The two methods above, in the format the scorer reads |
| `rider_counts.csv` | A separate, real-photo label set: see below |

Frames are 1280 x 720 at 25 per second, and 90 seconds per clip. Use `identities` and `events` of the test split for scoring only.

## Score your method

Write one row per offence to a CSV: `clip,type,frame,det`, where `frame` and `det` point at any one box of the offending vehicle.

```bash
python score.py answers/roadwarden.csv
```

Only Python is needed. Flagging the same vehicle twice for one offence counts as a false alarm, because it would be a second ticket.

## Rider counts on real photos

`rider_counts.csv` says how many people are on 159 motorcycles (1, 2 or 3+) in photos from the
[EdgeVision dataset](https://data.mendeley.com/datasets/j82bnw7gsr/1), with the box around each bike (centre x, centre y, width,
height as fractions of the photo). Every row was checked by eye. The photos are not included: download them from the link.

## Limits

- Boxes are computer-made. Real detectors fail in more varied ways: night, rain, glare, unusual vehicles.
- One junction layout, one camera angle, one signal cycle.
- Real, labelled Indian junction clips are planned and will be added only after faces and plates are blurred.

## Licence and credit

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: "RoadWarden Junction Benchmark, sa-wasay125, 2026".
`rider_counts.csv` is derived from: Gajjar, K. et al. (2026), *EdgeVision Dataset*, Mendeley Data V1,
doi:10.17632/j82bnw7gsr.1, CC BY 4.0. Changes: boxes selected, rider counts checked and corrected by eye.

Rebuild it: `python scripts/build_dataset.py` in the [RoadWarden repo](https://github.com/sa-wasay125/roadwarden).
