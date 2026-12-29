"""Compare vehicle detectors on real photos of Indian traffic (EdgeVision, CC BY 4.0). None of them was trained on it.

    python scripts/detector_benchmark.py --split dev weights/yolo26n.pt weights/dfine_s.onnx
    python scripts/detector_benchmark.py --split test --report weights/yolo26n.pt weights/dfine_s.onnx

For every labelled motorcycle with one or two riders (three or more: checked by eye), is the bike found, is the
number of riders right, and is every labelled head inside a detected person (which is what privacy blurring needs)?
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadwarden.association import assign_riders  # noqa: E402
from roadwarden.tracks import Detection  # noqa: E402

RAW = ROOT / "data/raw/edgevision"
KEEP = {"person", "motorcycle"}


def photos(split: str, n: int):
    """[(image, bikes [(box, riders)], heads)], split by photo group so near-copies stay together."""
    group = {Path(r["image"]).stem: r["group"] for r in csv.DictReader((ROOT / "data/helmet_crops/manifest.csv").open())}
    checked = {}
    for r in csv.DictReader((ROOT / "scripts/data/edgevision_riders.csv").open()):
        if r["riders"] == "3+":
            checked.setdefault(r["image"], []).append([float(r[k]) for k in ("cx", "cy", "w", "h")])
    seen, out = set(), []
    for stem, g in sorted(group.items(), key=lambda kv: hashlib.sha1(kv[1].encode()).hexdigest()):
        if g in seen or (int(hashlib.sha1(("detector" + g).encode()).hexdigest(), 16) % 2 == 0) != (split == "dev"):
            continue
        rows = [[float(v) for v in ln.split()] for ln in (RAW / "labels" / f"{stem}.txt").read_text().splitlines()
                if ln[:1] in "012" and len(ln.split()) == 5]
        corner = lambda b: (b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2)  # noqa: E731
        bikes, heads = [corner(r[1:]) for r in rows if r[0] == 0], [r[1:3] for r in rows if r[0] != 0]
        inside = [[i for i, b in enumerate(bikes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]] for x, y in heads]
        good = []
        for i, b in enumerate(bikes):
            k = sum(i in v for v in inside)
            if any(i in v and len(v) > 1 for v in inside) or b[3] - b[1] < 0.12:
                continue  # a head shared by two boxes, or a tiny bike: the label does not say how many riders
            if k in (1, 2) or (k >= 3 and any(np.allclose(corner(c), b, atol=1e-3) for c in checked.get(stem, []))):
                good.append((b, k))
        if good:
            seen.add(g)
            out.append((stem, good, heads))
        if len(out) == n:
            break
    return out


def loader(path: str, imgsz: int):
    if path.endswith(".onnx"):
        from roadwarden.onnx_models import OnnxDetector

        m = OnnxDetector(path)
        return lambda im, conf: m(im, conf, KEEP)
    from roadwarden.accel import resolve, yolo

    m = yolo(resolve(path, "auto", "cpu", imgsz), "detect")

    def f(im, conf):
        b = m.predict(im, imgsz=imgsz, conf=conf, verbose=False)[0].boxes
        return [(m.names[int(c)], tuple(x), p) for x, c, p in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())
                if m.names[int(c)] in KEEP]
    return f


def evaluate(path, data, imgsz):
    f = loader(path, imgsz)
    rows, ms = [], []
    for stem, bikes, heads in data:
        im = cv2.imread(str(RAW / "images" / f"{stem}.jpg"))
        s = 1280 / max(im.shape[:2])  # about what a 720p camera gives
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        t0 = time.perf_counter()
        low = f(im, 0.08)
        ms.append(1000 * (time.perf_counter() - t0))
        dets = [Detection(i, *d) for i, d in enumerate(d for d in low if d[2] >= 0.25)]
        own = assign_riders(dets)
        found = right = 0
        for b, k in bikes:
            g = (b[0] * w, b[1] * h, b[2] * w, b[3] * h)
            best = (0, None)
            for d in dets:
                if d.cls == "motorcycle":
                    a = d.box
                    i = max(0, min(a[2], g[2]) - max(a[0], g[0])) * max(0, min(a[3], g[3]) - max(a[1], g[1]))
                    if i > 0.6 * (a[2] - a[0]) * (a[3] - a[1]) and i > best[0]:
                        best = (i, d)
            if best[1]:
                found += 1
                right += len(own[best[1].track_id]) == k
        cover = lambda c: sum(any(d[0] == "person" and d[2] >= c and d[1][0] <= x * w <= d[1][2]  # noqa: E731
                                  and d[1][1] - 0.02 * h <= y * h <= d[1][3] for d in low) for x, y in heads)
        rows.append([len(bikes), found, right, len(heads), cover(0.25), cover(0.08)])
    return np.array(rows), float(np.median(ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=960, help="for Ultralytics models; .onnx files know their own size")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    data, out, raw = photos(a.split, a.n), {}, {}
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(data), (2000, len(data)))
    L = ["| Detector | Motorcycles found | Right number of riders | Heads covered | Heads covered (privacy search) | ms / photo |",
         "|---|---|---|---|---|---|"]
    for p in a.models:
        r, ms = evaluate(p, data, a.imgsz)
        raw[p] = r
        s = r.sum(0)
        ci = lambda i, j: np.percentile(r[pick][:, :, i].sum(1) / r[pick][:, :, j].sum(1), [2.5, 97.5])  # noqa: E731
        cell = lambda i, j: f"{s[i] / s[j]:.1%} ({ci(i, j)[0]:.0%}–{ci(i, j)[1]:.0%})"  # noqa: E731
        out[Path(p).name] = {"found": s[1] / s[0], "riders_right": s[2] / s[0], "heads": s[4] / s[3], "heads_low": s[5] / s[3], "ms": ms}
        L.append(f"| `{Path(p).name}` | {cell(1, 0)} | {cell(2, 0)} | {cell(4, 3)} | {cell(5, 3)} | {ms:.0f} |")
    n = raw[a.models[0]].sum(0)
    head = f"{len(data)} photos, {n[0]} motorcycles, {n[3]} heads ({a.split} split)."
    print(head, "\n", "\n".join(L), sep="")
    if a.report:
        res = ROOT / "docs/results"
        (res / "detectors.json").write_text(json.dumps(out, indent=1))
        (res / "detectors.md").write_text("\n".join([
            "# Vehicle detectors on real Indian traffic photos\n",
            "Photos: [EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1), CC BY 4.0, scaled to 1280 px. No detector was "
            f"trained on them. {head} 95% intervals by resampling photos. The model size was chosen on separate photos.\n", *L, "",
            "- **Right number of riders** counts a missed motorcycle as wrong.",
            "- **Heads covered** is what face blurring depends on: a head outside every detected person stays visible.",
            "- Rider counts of one and two come from the dataset's own labels, which contain some mistakes, so no detector can reach 100%.",
            "- Speed: 4-core CPU, one photo at a time. `.pt` files run through OpenVINO, `.onnx` files through ONNX Runtime.",
            "- Street-level photos, not an elevated junction camera.", "",
            "Reproduce: `python scripts/detector_benchmark.py --split test --report weights/yolo26n.pt weights/dfine_s.onnx`"]) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
