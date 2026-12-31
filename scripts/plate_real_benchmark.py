"""How well does each reader read REAL Indian plates from a single photo?

    python scripts/plate_real_benchmark.py      # about a minute; writes docs/results/plate_real.{md,json}

Needs data/plates (scripts/prepare_plate_data.py) and data/plate_text.csv with columns image,plate: plates typed in by eye.
That list is not published, because it names real vehicles.
"""
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2

from roadwarden.plates import PlateDetector, PlateNet, PlateOCR, PlateVoter, clean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/plates"
NAMES = {"platenet": "PlateNet (default)", "easyocr": "EasyOCR (before)"}
_reader = {}


def crop(image: str):
    """The plate our own detector finds, cut out with the same margins PlateReader uses; None when it finds none."""
    im = cv2.imread(str(DATA / image))
    if "find" not in _reader:
        _reader["find"] = PlateDetector(str(ROOT / "weights/plate_det.onnx"), backend="onnxruntime")
    found = _reader["find"](im)
    if not found:
        return None
    x0, y0, x1, y1 = max(found, key=lambda f: f[1])[0]
    w, h = x1 - x0, y1 - y0
    x0, y0, x1, y1 = x0 - .08 * w, y0 - .12 * h, x1 + .08 * w, y1 + .12 * h
    return im[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]


def read(job):
    name, image, truth = job
    if name not in _reader:
        if name == "easyocr":
            import torch

            torch.set_num_threads(1)
        _reader[name] = PlateOCR() if name == "easyocr" else PlateNet(str(ROOT / "weights/plate_ocr.onnx"))
    im, vote = crop(image), PlateVoter(min_valid=1, **getattr(_reader[name], "voter", {}))
    vote.add(None if im is None else _reader[name](im))
    got = vote.verdict().plate
    return name, "unread" if got is None else "right" if got == clean(truth) else "wrong"


if __name__ == "__main__":
    rows = list(csv.DictReader(open(ROOT / "data/plate_text.csv")))
    with Pool(4) as p:
        out = p.map(read, [(n, r["image"], r["plate"]) for n in NAMES for r in rows], chunksize=5)
    res = {n: {k: out.count((n, k)) for k in ("right", "wrong", "unread")} for n in NAMES}
    print(res)
    n = len(rows)
    (ROOT / "docs/results/plate_real.json").write_text(json.dumps({"plates": n, "readers": res}, indent=1))
    table = "\n".join(f"| {NAMES[k]} | **{v['right']}** | {v['wrong']} | {v['unread']} |" for k, v in res.items())
    (ROOT / "docs/results/plate_real.md").write_text(f"""# Plate reading: real Indian plates, one photo each

{n} plates from the validation and test photos of the IURS number-plate dataset (CC BY 4.0). They are the upright copies a
person can read; mirrored, sideways and unreadable copies were left out. The text was typed in by eye, once, without a
second check.

| Reader | Right | Wrong | Unread |
|---|---|---|---|
{table}

The whole system on one photo each: our detector finds the plate, the reader reads it, and the vote accepts or refuses it.
These photos are close-ups. One rule was added after looking at them: the letters O and I are taken as 0 and 1 where only a digit
is allowed (59 right without it), so the result is slightly optimistic. On video a plate needs several frames that agree, so wrong plates should be rarer, but
that has not been measured on real clips yet. The dataset is mostly from Gujarat (GJ) and grayscale, so other states'
plates may read better or worse. PlateNet has room for 10 characters: it leaves 11-character plates (three series letters) unread.

PlateNet is `cct-xs-v2-global-model` from [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), MIT, not
fine-tuned. The authors don't list its training photos, so some of these vehicles might be among them. The plate list is not published, because it
names real vehicles. Reproduce with your own list: `python scripts/plate_real_benchmark.py`.
""")
