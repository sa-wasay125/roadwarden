# Helmet classifier: what the 14 test errors are

All 14 misclassified test crops (of 399) were inspected by eye. The test set was **not** relabelled:
the reported 96.5% counts every one of these as an error.

| Kind | Count | What it looks like | What helps |
|---|---|---|---|
| Broken dataset label | 2 | "NoHelmet" box drawn on a scooter floorboard, not a head (one burst, two near-identical photos) | Report upstream; exclude from future training |
| Overlapping heads | 5 | Helmeted rider and bare-headed pillion in one crop; the label refers to the person behind | Same risk live: per-rider tracking keeps evidence apart over time, and riders are judged over many frames |
| Tiny or blurred head (18–28 px) | 4 | A few dozen pixels of motion blur | The live rule doesn't judge heads under 16 px; below ~24 px accuracy is 75% (only 8 test crops) |
| Real model mistake | 3 | e.g. the back of a bright blue helmet read as "no helmet"; a visor-up helmet | More varied helmet data (colours, rear views) |

Crops are not published here: they show real people's faces.
