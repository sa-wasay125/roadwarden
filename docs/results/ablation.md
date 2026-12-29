# Ablation and error analysis: busy simulated junction

Held-out seeds 2026–2049 · 36 minutes · 2,246 vehicles · 238 offences. Vehicles queue, follow and hide each other; the real ByteTrack assigns the IDs. Boxes are simulated, so this measures tracking and decision logic, **not** the detector or real-world accuracy. It covers four of the six rules; helmets and speed have their own benchmarks.

## What each part contributes

One part is switched off at a time; the clips stay the same.

| Variant | F1 | Change in F1 (95% CI) | Found | Missed | False alarms |
|---|---|---|---|---|---|
| **Full RoadWarden** | **0.996** | – | 238 | 0 | 2 |
| 3-of-5 votes instead of SPRT | 0.971 | -0.024 (-0.036 to -0.013) | 238 | 0 | 14 |
| SPRT without confidence weights | 0.994 | -0.002 (-0.007 to +0.000) | 238 | 0 | 3 |
| No Kalman smoothing | 0.871 | -0.125 (-0.147 to -0.103) | 186 | 52 | 3 |
| No stop-line margin or depth check | 0.765 | -0.231 (-0.261 to -0.205) | 238 | 0 | 146 |
| No red-light grace period | 0.990 | -0.006 (-0.014 to +0.000) | 238 | 0 | 5 |
| No median-motion check | 0.994 | -0.002 (-0.006 to +0.000) | 238 | 0 | 3 |
| No filter restart after gaps | 0.996 | +0.000 (+0.000 to +0.000) | 238 | 0 | 2 |
| No filter restart, no median check | 0.975 | -0.020 (-0.033 to -0.010) | 238 | 0 | 12 |
| No re-linking of new track IDs | 0.981 | -0.014 (-0.024 to -0.005) | 238 | 0 | 9 |
| One tracker for people and vehicles | 0.977 | -0.018 (-0.032 to -0.007) | 237 | 1 | 10 |
| No rider ownership | 0.768 | -0.228 (-0.268 to -0.186) | 238 | 0 | 144 |
| No parking hand-over | 0.996 | +0.000 (+0.000 to +0.000) | 238 | 0 | 2 |
| RoadWarden before this analysis | 0.954 | -0.042 (-0.057 to -0.028) | 237 | 1 | 22 |
| Naive baseline | 0.213 | -0.783 (-0.808 to -0.755) | 187 | 51 | 1332 |

If an interval includes 0, this test shows no reliable effect for that part.

## Full system by violation

| Violation | Precision | Recall | F1 | Missed | False alarms |
|---|---|---|---|---|---|
| red_light | 1.000 | 1.000 | 1.000 | 0 | 0 |
| wrong_way | 1.000 | 1.000 | 1.000 | 0 | 0 |
| triple_riding | 0.979 | 1.000 | 0.989 | 0 | 2 |
| illegal_parking | 1.000 | 1.000 | 1.000 | 0 | 0 |

## Every remaining error

| Kind | Violation | Cause | Count |
|---|---|---|---|
| duplicate | triple_riding | same vehicle, new track ID after being hidden for over 2 s | 1 |
| duplicate | triple_riding | same vehicle, new track ID after being hidden for 2 s or less | 1 |

## Is the scorer itself right?

The real-video scorer (`evaluate.py`) sees only times and positions, never true identities. On these clips it gave exactly the same counts as identity-based scoring in **92 of 96** clip × violation cells.

Reproduce: `python scripts/ablation.py`
