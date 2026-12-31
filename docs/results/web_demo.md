# The web demo: what it can and can't do

The [demo page](https://sa-wasay125.github.io/roadwarden/) runs the same models and the same rules as the Python version.
[A test](../../tests/test_web_engine.py) feeds both the same traffic and checks that every decision, time and speed agrees.

## Eight frames a second

To finish in reasonable time, the page reads 8 frames a second of a video, not 25. On simulated traffic with detector-like errors,
fewer frames mean less evidence:

| Check | 25 frames a second | 8.3 frames a second |
|---|---|---|
| Red light | 40 of 40, 0 false | 40 of 40, 0 false |
| Wrong way | 50 of 50, 0 false | 49 of 50, 0 false |
| Illegal parking | 54 of 54, 0 false | 51 of 54, 0 false |
| More than two riders | 94 of 94, 1 false | 89 of 94, 4 false |
| No helmet (classifier right 85% of the time) | 154 of 160, 10 false | 130 of 160, 6 false |
| Speeding (over 55 km/h in a 50 zone) | 99 of 104, 0 false | 99 of 104, 0 false |

The speed error is 1.7 km/h on average at 25 frames and 2.1 km/h at 8.3. The 95% range held the true speed for
139 of 150 vehicles and 132 of 150. So at 8 frames
the range is a little too narrow. A car is flagged only when the whole range is above 55, so slight speeding is missed: up to 57.1 km/h at 25 frames and 57.1 at 8.3. The road points are assumed to be marked within about 2 pixels.

**These are simulated vehicles, not real junction video.** The simulator was written for this project, so real results will be lower.

## The full test

The button "Run the full test" plays 25 frames a second of drawn traffic with seven violations and several look-alikes. Boxes are
jittered, 5% are missed and some have the wrong class. The helmet answers are simulated too. Over 600 random runs it caught
**4200 of 4200** violations with **1** false alarm. The scene is deliberately clear, so this shows that all six
checks work, not how accurate they are on a road.

## Limits

- The camera must stay still, and at most one minute of video is checked at a time.
- Plates: only the Indian format is accepted. In a photo one reading is enough; in a video at least two must agree.
- Real-photo results: [helmets](helmet_photo.md), [plates](plate_real.md), [vehicle detector](detectors.md).

Reproduce: `python scripts/web_benchmark.py`
