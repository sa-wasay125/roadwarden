# Ablation and error analysis: busy simulated junction

Held-out seeds 2026–2049 · 36 minutes · 2,246 vehicles · 238 offences. Vehicles queue, follow and hide each other; the real ByteTrack assigns the IDs. Boxes are simulated, so this measures tracking and decision logic, **not** the detector or real-world accuracy. It covers four of the six rules; helmets and speed have their own benchmarks.

## What each part contributes

One part is switched off at a time; the clips stay the same.

| Variant | F1 | Change in F1 (95% CI) | Found | Missed | False alarms |
|---|---|---|---|---|---|
| **Full RoadWarden** | **0.998** | – | 238 | 0 | 1 |
| 3-of-5 votes instead of SPRT | 0.986 | -0.012 (-0.021 to -0.004) | 238 | 0 | 7 |
| SPRT without confidence weights | 0.996 | -0.002 (-0.007 to +0.000) | 238 | 0 | 2 |
| No Kalman smoothing | 0.873 | -0.125 (-0.147 to -0.103) | 186 | 52 | 2 |
| No stop-line margin or depth check | 0.767 | -0.231 (-0.263 to -0.205) | 238 | 0 | 145 |
| No red-light grace period | 0.992 | -0.006 (-0.014 to +0.000) | 238 | 0 | 4 |
| No median-motion check | 0.996 | -0.002 (-0.006 to +0.000) | 238 | 0 | 2 |
| No filter restart after gaps | 0.998 | +0.000 (+0.000 to +0.000) | 238 | 0 | 1 |
| No filter restart, no median check | 0.977 | -0.020 (-0.033 to -0.010) | 238 | 0 | 11 |
| No re-linking of new track IDs | 0.979 | -0.018 (-0.029 to -0.008) | 238 | 0 | 10 |
| One tracker for people and vehicles | 0.979 | -0.018 (-0.030 to -0.008) | 238 | 0 | 10 |
| No rider ownership | 0.768 | -0.230 (-0.271 to -0.189) | 238 | 0 | 144 |
| No parking hand-over | 0.998 | +0.000 (+0.000 to +0.000) | 238 | 0 | 1 |
| RoadWarden before this analysis | 0.956 | -0.042 (-0.056 to -0.028) | 238 | 0 | 22 |
| Naive baseline | 0.213 | -0.785 (-0.811 to -0.756) | 187 | 51 | 1334 |

If an interval includes 0, this test shows no reliable effect for that part.

## Full system by violation

| Violation | Precision | Recall | F1 | Missed | False alarms |
|---|---|---|---|---|---|
| red_light | 1.000 | 1.000 | 1.000 | 0 | 0 |
| wrong_way | 1.000 | 1.000 | 1.000 | 0 | 0 |
| triple_riding | 0.989 | 1.000 | 0.995 | 0 | 1 |
| illegal_parking | 1.000 | 1.000 | 1.000 | 0 | 0 |

## Every remaining error

| Kind | Violation | Cause | Count |
|---|---|---|---|
| duplicate | triple_riding | same vehicle, new track ID after being hidden for over 2 s | 1 |

## Is the scorer itself right?

The real-video scorer (`evaluate.py`) sees only times and positions, never true identities. On these clips it gave exactly the same counts as identity-based scoring in **92 of 96** clip × violation cells.

Reproduce: `python scripts/ablation.py`
