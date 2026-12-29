"""Score plate detectors on the held-out NPDS photos, all with the same code.

    python scripts/plate_detector_benchmark.py weights/plate_det.onnx [weights/plate_det.pt]

AP is computed here (IoU 0.5, all-point interpolation), not by each library, so the numbers can be compared.
Precision and recall are at RoadWarden's own confidence cut-off (0.35).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from roadwarden.detector import finder  # noqa: E402
from roadwarden.onnx_models import _iou  # noqa: E402

CONF = 0.35


def truth(root, split):
    out = []
    for p in sorted((root / "images" / split).glob("*.jpg")):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        t = [[float(v) for v in ln.split()[1:]] for ln in (root / "labels" / split / f"{p.stem}.txt").read_text().splitlines() if ln]
        out.append((im, [((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h) for x, y, bw, bh in t]))
    return out


def match(preds, truths, thr=0.5):
    """Per image: [(score, hit)]"""
    rows = []
    for ps, ts in zip(preds, truths):
        used, r = set(), []
        for _, b, s in ps:  # best score first
            v, j = max(((_iou(b, t), j) for j, t in enumerate(ts) if j not in used), default=(0, -1))
            if v >= thr:
                used.add(j)
            r.append((s, v >= thr))
        rows.append(r)
    return rows


def ap(rows, n):
    r = sorted((x for q in rows for x in q), key=lambda x: -x[0])
    if not r or not n:
        return 0.0
    tp = np.cumsum([x[1] for x in r])
    p = np.maximum.accumulate((tp / np.arange(1, len(r) + 1))[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, tp / n]) * p))


def score(path, data, imgsz=512):
    f = finder(path, imgsz)
    preds, ms = [], []
    for im, _ in data:
        t0 = time.perf_counter()
        preds.append(f(im, 0.01, {"plate"}))
        ms.append(1000 * (time.perf_counter() - t0))
    ts = [t for _, t in data]
    rows, n = match(preds, ts), np.array([len(t) for t in ts])
    at = [[x for x in r if x[0] >= CONF] for r in rows]
    tp, k = np.array([sum(x[1] for x in r) for r in at]), np.array([len(r) for r in at])
    rng = np.random.default_rng(0)
    boot = [ap([rows[i] for i in q], n[q].sum()) for q in rng.integers(0, len(data), (300, len(data)))]
    return {"ap50": ap(rows, n.sum()), "ap50_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "ap50_95": float(np.mean([ap(match(preds, ts, t), n.sum()) for t in np.arange(0.5, 1, 0.05)])),
            "precision": float(tp.sum() / max(1, k.sum())), "recall": float(tp.sum() / n.sum()), "ms": float(np.median(ms))}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("models", nargs="+")
    a.add_argument("--data", type=Path, default=ROOT / "data/plates")
    a.add_argument("--split", choices=["val", "test"], default="test")
    a = a.parse_args()
    data = truth(a.data, a.split)
    res = {Path(m).name: score(m, data) for m in a.models}
    L = ["| Model | AP@0.5 (95% CI) | AP@0.5:0.95 | Precision | Recall | ms / photo |", "|---|---|---|---|---|---|"]
    L += [f"| `{m}` | **{r['ap50']:.3f}** ({r['ap50_ci95'][0]:.3f}–{r['ap50_ci95'][1]:.3f}) | {r['ap50_95']:.3f} | "
          f"{r['precision']:.3f} | {r['recall']:.3f} | {r['ms']:.0f} |" for m, r in res.items()]
    print("\n".join(L))
    if a.split == "test":
        n = sum(len(t) for _, t in data)
        (ROOT / "docs/results/plate_detector.json").write_text(json.dumps(res, indent=1))
        (ROOT / "docs/results/plate_detector.md").write_text("\n".join([
            "# Plate detector: held-out test results\n",
            f"{len(data)} test photos with {n} plates, never seen in training: augmented copies were grouped by original photo and near-identical "
            "photos merged before splitting (the dataset's own splits leak). The photos are heavily augmented (grayscale, noise, flips), "
            "so this measures detection on altered photos, not live video.\n", *L, "",
            f"Precision and recall at confidence {CONF}. Intervals by resampling photos. Every model is scored by the same code. Speed: 4-core CPU.\n",
            "`plate_det.onnx` is the default (D-FINE-N base, Apache-2.0). `plate_det.pt` is the earlier YOLO26n model (AGPL-3.0).\n",
            "Training data: IURS Indian Number Plate Dataset (NPDS), CC BY 4.0. Reproduce: `python scripts/download_npds.py && "
            "python scripts/prepare_plate_data.py && python scripts/train_plates_onnx.py && python scripts/plate_detector_benchmark.py "
            "weights/plate_det.onnx weights/plate_det.pt`."]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
