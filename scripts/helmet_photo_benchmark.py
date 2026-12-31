"""How good is the helmet check on a single photo, end to end? (What the live demo page does.)

    python scripts/helmet_photo_benchmark.py            # writes docs/results/helmet_photo.md

Find people and bikes, give each rider to one bike, estimate the head, classify it. Every labelled head counts,
including those of riders the detector never found. Limits are chosen on the `val` photos and scored on `test`:
the helmet model was not trained on either.
"""
from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadwarden.association import assign_riders  # noqa: E402
from roadwarden.helmet import crop, head_box  # noqa: E402
from roadwarden.tracks import Detection  # noqa: E402

RAW = ROOT / "data/raw/edgevision"
LO, HI = 0.2, 0.8  # below: helmet. Above: no helmet. Between: not sure. Chosen on val; also used by docs/index.html
MIN_HEAD = 16


def one(stem):
    global NET
    if "NET" not in globals():
        cv2.setNumThreads(1)
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        real = ort.InferenceSession
        ort.InferenceSession = lambda p, _o=None, **k: real(p, o, **k)
        from roadwarden.onnx_models import OnnxClassifier, OnnxDetector

        NET = (OnnxDetector(str(ROOT / "weights/dfine_s.onnx"), "onnxruntime"),
               OnnxClassifier(str(ROOT / "weights/helmet_cls.onnx"), "onnxruntime"))
    im = cv2.imread(str(RAW / "images" / f"{stem}.jpg"))
    f = min(1, 1600 / max(im.shape[:2]))
    im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
    h, w = im.shape[:2]
    ds = [Detection(i, n, tuple(b), p) for i, (n, b, p) in enumerate(NET[0](im, .25, {"person", "motorcycle", "bicycle"}))]
    own, riders = assign_riders(ds), []
    for b in ds:
        riders += own.get(b.track_id, []) if b.cls == "motorcycle" else []
    hb = [head_box(r.box) for r in riders]
    p = [float(NET[1]([crop(im, b)])[0, 1]) if b[2] - b[0] >= MIN_HEAD else None for b in hb]
    rows, used = [], set()
    for ln in (RAW / "labels" / f"{stem}.txt").read_text().splitlines():
        v = ln.split()
        if len(v) != 5 or v[0] not in "12":
            continue
        x, y = float(v[1]) * w, float(v[2]) * h
        near = [(np.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2), i) for i, b in enumerate(hb)
                if i not in used and b[0] - .15 * (b[2] - b[0]) <= x <= b[2] + .15 * (b[2] - b[0]) and b[1] <= y <= b[3] + .3 * (b[3] - b[1])]
        i = min(near)[1] if near else None
        used.add(i)
        rows.append((stem, "no_helmet" if v[0] == "1" else "helmet", i is not None, p[i] if i is not None else None))
    return rows


def table(rows, lo=LO, hi=HI):
    out = {}
    for c in ("no_helmet", "helmet"):
        r = [p for _, cc, _, p in rows if cc == c]
        out[c] = {"heads": len(r), "said_no_helmet": sum(v is not None and v >= hi for v in r),
                  "said_helmet": sum(v is not None and v <= lo for v in r),
                  "not_sure": sum(v is not None and lo < v < hi for v in r), "not_checked": sum(v is None for v in r)}
    return out


def rates(rows):
    t = table(rows)
    n, h = t["no_helmet"], t["helmet"]
    ans = sum(x["said_no_helmet"] + x["said_helmet"] for x in (n, h))
    return {"right_when_answered": (n["said_no_helmet"] + h["said_helmet"]) / ans,
            "bare_heads_flagged": n["said_no_helmet"] / n["heads"],
            "helmets_wrongly_flagged": h["said_no_helmet"] / h["heads"],
            "flags_that_are_right": n["said_no_helmet"] / (n["said_no_helmet"] + h["said_no_helmet"])}


def interval(rows, key, n=2000):
    by, rng = {}, np.random.default_rng(0)
    for r in rows:
        by.setdefault(r[0], []).append(r)
    photos = list(by.values())
    v = [rates([r for i in rng.integers(0, len(photos), len(photos)) for r in photos[i]])[key] for _ in range(n)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def main():
    man = list(csv.DictReader((ROOT / "data/helmet_crops/manifest.csv").open()))
    res = {}
    with Pool(4) as pool:
        for s in ("val", "test"):
            stems = sorted({Path(r["image"]).stem for r in man if r["split"] == s})
            rows = [r for rs in pool.imap(one, stems, 4) for r in rs]
            res[s] = {"photos": len(stems), "counts": table(rows), "limits": [LO, HI],
                      "rates": {k: [v, *interval(rows, k)] for k, v in rates(rows).items()}}
    out = ROOT / "docs/results"
    (out / "helmet_photo.json").write_text(json.dumps(res, indent=1) + "\n")
    t = res["test"]
    f = lambda k: "{:.1%} ({:.0%}–{:.0%})".format(*t["rates"][k])  # noqa: E731
    row = lambda name, c: f"| {name} | " + " | ".join(str(v) for v in c.values()) + " |"  # noqa: E731
    (out / "helmet_photo.md").write_text(f"""# Helmet check on a single photo, end to end

What the live demo page does: find riders, estimate each head, classify it. {t["photos"]} test photos from
[EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1) (CC BY 4.0) that no model here was trained on. 95% intervals by resampling photos.

| Measure | Result |
|---|---|
| Right, when it gives an answer | **{f("right_when_answered")}** |
| Bare heads flagged | {f("bare_heads_flagged")} |
| "No helmet" flags that are right | {f("flags_that_are_right")} |
| Helmets wrongly flagged | {f("helmets_wrongly_flagged")} |

| Really wearing | Heads | Said "no helmet" | Said "helmet" | Not sure | Not checked |
|---|---|---|---|---|---|
{row("No helmet", t["counts"]["no_helmet"])}
{row("Helmet", t["counts"]["helmet"])}

- **Not checked:** the rider or the bike was not found, or the head is under {MIN_HEAD} px. These count as misses in "bare heads flagged".
- "Not sure" is a score between {LO} and {HI}; the limits were chosen on separate photos.
- Street-level photos. One photo is a hint; on video, RoadWarden adds up many frames before it flags anyone.

Reproduce: `python scripts/helmet_photo_benchmark.py`
""")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
