# Helmet classifier: what the 15 test errors are

All 15 test crops (of 399) that `helmet_cls.onnx` gets wrong were inspected by eye. The test set was **not** relabelled:
the reported 96.2% counts every one of these as an error.

| Kind | Count | What it looks like | What helps |
|---|---|---|---|
| Broken dataset label | 2 | "NoHelmet" box drawn on a scooter floorboard, not a head (one burst, two near-identical photos) | Report upstream; exclude from future training |
| Overlapping heads | 3 | Helmeted rider and bare-headed pillion in one crop; the label refers to the person behind | Same risk live: riders are tracked one by one and judged over many frames |
| Tiny or blurred head (16–36 px) | 7 | A few dozen pixels of motion blur | The live rule doesn't judge heads under 16 px. Below 24 px accuracy is only 50% (8 test crops), so nearer cameras matter |
| Real model mistake | 3 | A cap with a scarf, or a shawl, taken for a helmet; a helmet in a washed-out photo | More varied data (head coverings, glare) |

Crops are not published here: they show real people's faces.
