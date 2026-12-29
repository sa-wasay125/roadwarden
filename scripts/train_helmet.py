"""Evaluate the helmet / no_helmet head-crop classifier, or train the older Ultralytics version of it.

The default model comes from scripts/train_helmet_onnx.py (Apache-2.0 base).

    python scripts/train_helmet.py --data data/helmet_crops                 # train + evaluate
    python scripts/train_helmet.py --data data/helmet_crops --eval weights/helmet_cls.pt

Evaluation is on the held-out test split (grouped by original photo, see roadwarden/helmet_data.py):
accuracy, balanced accuracy, per-class precision/recall, calibration (ECE), and accuracy by head size,
because small, distant heads are where helmet checks fail. Target from the simulated benchmark:
>= 90% per-frame accuracy (docs/results/helmet_benchmark.md).
Training writes weights/helmet_cls.pt; evaluation writes docs/results/helmet_model.{md,json}.
Note: Ultralytics and its pretrained weights are AGPL-3.0.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadwarden.helmet import CLASSES  # noqa: E402

TARGET = 0.90
SIZE_BINS = [(0, 24, "< 24 px"), (24, 40, "24-40 px"), (40, 80, "40-80 px"), (80, 1e9, "> 80 px")]


def train(a):
    from ultralytics import YOLO

    model = YOLO(a.model)
    res = model.train(data=str(a.data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
                      patience=a.patience, seed=0, deterministic=True, project=str(ROOT / "runs" / "helmet"),
                      name="train", exist_ok=True, fliplr=0.5, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4,
                      degrees=8, translate=0.08, scale=0.25, erasing=0.25, plots=False, verbose=False)
    best = Path(res.save_dir) / "weights" / "best.pt"
    (ROOT / "weights").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "weights" / "helmet_cls.pt")
    return ROOT / "weights" / "helmet_cls.pt"


def ece(p_no, y_no, bins=10):
    conf = np.maximum(p_no, 1 - p_no)
    pred = p_no >= 0.5
    err, n = 0.0, len(conf)
    for lo in np.linspace(0.5, 1.0, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + 0.5 / bins + (1e-9 if lo + 0.5 / bins >= 1 else 0))
        if m.any():
            err += m.sum() / n * abs((pred[m] == y_no[m]).mean() - conf[m].mean())
    return float(err)


def evaluate(a, weights: Path) -> dict:
    if str(weights).endswith(".onnx"):
        import cv2

        from roadwarden.onnx_models import OnnxClassifier

        model = OnnxClassifier(str(weights))
        probs = lambda paths: model([cv2.imread(p) for p in paths])  # noqa: E731
    else:
        from ultralytics import YOLO

        model = YOLO(str(weights), task="classify")
        probs = lambda paths: [r.probs.data for r in model.predict(paths, imgsz=a.imgsz, device=a.device, verbose=False)]  # noqa: E731
    idx_no = next(i for i, n in model.names.items() if n == "no_helmet")
    rows = [r for r in csv.DictReader((Path(a.data) / "manifest.csv").open()) if r["split"] == "test"]
    if not rows:
        raise SystemExit("test split is empty")
    p_no = []
    for i in range(0, len(rows), 256):
        batch = [str(Path(a.data) / r["crop"]) for r in rows[i:i + 256]]
        p_no += [float(p[idx_no]) for p in probs(batch)]
    p_no = np.array(p_no)
    y_no = np.array([r["cls"] == "no_helmet" for r in rows])
    pred = p_no >= 0.5
    acc = float((pred == y_no).mean())
    rec = {c: float((pred == y_no)[y_no == (c == "no_helmet")].mean()) for c in CLASSES}
    prec = {"no_helmet": float(y_no[pred].mean()) if pred.any() else 0.0,
            "helmet": float((~y_no)[~pred].mean()) if (~pred).any() else 0.0}
    sizes = np.array([float(r["head_px"]) for r in rows])
    by_size = {}
    for lo, hi, name in SIZE_BINS:
        m = (sizes >= lo) & (sizes < hi)
        if m.sum():
            by_size[name] = {"n": int(m.sum()), "accuracy": float((pred[m] == y_no[m]).mean())}
    by_source = {}
    for s in sorted({r["source"] for r in rows}):
        m = np.array([r["source"] == s for r in rows])
        by_source[s] = {"n": int(m.sum()), "accuracy": float((pred[m] == y_no[m]).mean())}
    # 95% CI for accuracy by bootstrap over photo groups (crops from one photo are not independent)
    groups = np.array([r["group"] for r in rows])
    ug = np.unique(groups)
    gi = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):
        idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])
        boots.append((pred[idx] == y_no[idx]).mean())
    return {"weights": str(weights.name), "test_crops": len(rows), "test_photos": int(len(ug)),
            "accuracy": acc, "accuracy_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "balanced_accuracy": float(np.mean(list(rec.values()))), "recall": rec, "precision": prec,
            "ece": ece(p_no, y_no), "by_head_size": by_size, "by_source": by_source,
            "class_counts": {"helmet": int((~y_no).sum()), "no_helmet": int(y_no.sum())},
            "meets_target": acc >= TARGET}


def write_report(m: dict, data: Path):
    srcs = json.loads((data / "sources.json").read_text())["sources"] if (data / "sources.json").exists() else []
    lo, hi = m["accuracy_ci95"]
    L = ["# Helmet classifier: held-out test results\n",
         f"{m['test_crops']} head crops from {m['test_photos']} photos never seen in training "
         f"(augmented copies grouped by original photo). Target from the simulated benchmark: "
         f"**≥ {TARGET:.0%}** per-frame accuracy.\n",
         "| Metric | Value |", "|---|---|",
         f"| Accuracy (95% CI, photo-level bootstrap) | **{m['accuracy']:.1%}** ({lo:.1%} to {hi:.1%}) |",
         f"| Balanced accuracy | {m['balanced_accuracy']:.1%} |",
         f"| Recall: no_helmet / helmet | {m['recall']['no_helmet']:.1%} / {m['recall']['helmet']:.1%} |",
         f"| Precision: no_helmet / helmet | {m['precision']['no_helmet']:.1%} / {m['precision']['helmet']:.1%} |",
         f"| Calibration error (ECE) | {m['ece']:.3f} |",
         f"| Meets ≥ {TARGET:.0%} target | {'yes' if m['meets_target'] else '**no**'} |", "",
         "## By head size\n", "| Head size | Crops | Accuracy |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['accuracy']:.1%} |" for k, v in m["by_head_size"].items()]
    L += ["", "## By source\n", "| Source | Crops | Accuracy |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['accuracy']:.1%} |" for k, v in m["by_source"].items()]
    if srcs:
        L += ["", "## Training data\n", "| Source | Licence |", "|---|---|"]
        L += [f"| {s['name']} | {s.get('license', 'unknown')} |" for s in srcs]
    L += ["", "Reproduce: `python scripts/train_helmet_onnx.py --data <crops>`. Public datasets are photos, "
          "not RoadWarden's camera angle: real-footage accuracy is measured separately on labelled clips."]
    out = ROOT / "docs" / "results"
    (out / "helmet_model.md").write_text("\n".join(L) + "\n")
    (out / "helmet_model.json").write_text(json.dumps(m, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval", type=Path, help="only evaluate these weights")
    ap.add_argument("--no-report", action="store_true", help="don't write docs/results (smoke tests)")
    a = ap.parse_args()
    weights = a.eval or train(a)
    m = evaluate(a, weights)
    print(json.dumps(m, indent=1))
    if not a.no_report:
        write_report(m, a.data)


if __name__ == "__main__":
    main()
