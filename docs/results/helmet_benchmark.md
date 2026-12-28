# Simulated helmet benchmark: how accurate must the classifier be?

Held-out seed 2026 · 240 episodes (160 riders without helmets) · 6 scenarios, 3 of which must **not** fire: two riders both wearing helmets, a pedestrian without a helmet beside a bike, and a cyclist without a helmet (no helmet law for bicycles).

Classifier errors are **correlated within each rider** (a rider in a dark cap is misread in most frames), which is how real classifiers fail; independent per-frame noise would make every method look better.

| Per-frame classifier accuracy | RoadWarden P / R / F1 | False alarms | Naive P / R / F1 | False alarms |
|---|---|---|---|---|
| 70% | 0.786 / 0.781 / **0.784** | 34 | 0.460 / 1.000 / 0.630 | 188 |
| 75% | 0.848 / 0.838 / **0.843** | 24 | 0.467 / 1.000 / 0.636 | 183 |
| 80% | 0.890 / 0.906 / **0.898** | 18 | 0.475 / 1.000 / 0.644 | 177 |
| 85% | 0.922 / 0.963 / **0.942** | 13 | 0.483 / 1.000 / 0.652 | 171 |
| 90% | 0.981 / 0.988 / **0.984** | 3 | 0.508 / 1.000 / 0.674 | 155 |
| 95% | 0.994 / 1.000 / **0.997** | 1 | 0.588 / 1.000 / 0.741 | 112 |

**Reading it:** the naive rule's false alarms come mostly from people it should never judge (pedestrians beside a bike, cyclists); RoadWarden checks only riders owned by a motorcycle. RoadWarden never flagged a pedestrian or a cyclist (its few false alarms in those scenarios are the *helmeted rider* being misread). Its remaining false alarms are riders the classifier misreads in almost every frame: no decision rule can fix that, only a better classifier. That sets the training target.

Reproduce: `python scripts/helmet_benchmark.py`.
