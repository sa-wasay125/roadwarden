"""Train and evaluate the one-class plate detector (YOLO26n) on a dataset from prepare_plate_data.py.

    python scripts/train_plates.py --data data/plates/data.yaml          # train + test report
    python scripts/train_plates.py --data data/plates/data.yaml --eval weights/plate_det.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def evaluate(weights: str, data: str, imgsz: int) -> dict:
    from ultralytics import YOLO

    m = YOLO(weights, task="detect")
    r = m.val(data=data, split="test", imgsz=imgsz, batch=16, device="cpu", plots=False, verbose=False)
    p, rc = float(r.box.mp), float(r.box.mr)
    import yaml

    d = yaml.safe_load(Path(data).read_text())
    lbl = Path(d["path"]) / d["test"].replace("images", "labels")
    n_img = len(list(lbl.glob("*.txt")))
    n_obj = sum(len(f.read_text().split("\n")) - 1 for f in lbl.glob("*.txt"))
    return {"weights": Path(weights).name, "test_images": n_img, "test_plates": n_obj,
            "precision": p, "recall": rc, "f1": 2 * p * rc / max(p + rc, 1e-9),
            "map50": float(r.box.map50), "map50_95": float(r.box.map),
            "speed_ms": {k: round(v, 1) for k, v in r.speed.items()}}


def report(res: dict, out: Path) -> None:
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    out.write_text(f"""# Plate detector: held-out test results

Test photos were never seen in training: augmented copies were grouped by original photo and
near-identical photos merged before splitting (the dataset's own splits leak). The source images are
heavily augmented (grayscale, noise, flips), so this measures detection on altered photos, not live video.

{res['test_images']} test photos with {res['test_plates']} plates.

| Metric | Value |
|---|---|
| Precision | **{res['precision']:.3f}** |
| Recall | **{res['recall']:.3f}** |
| F1 | {res['f1']:.3f} |
| mAP@0.5 | **{res['map50']:.3f}** |
| mAP@0.5:0.95 | {res['map50_95']:.3f} |
| CPU inference | {res['speed_ms'].get('inference', '?')} ms / image at {res['imgsz']} px |

Training data: IURS Indian Number Plate Dataset (NPDS), CC BY 4.0. Reproduce:
`python scripts/download_npds.py && python scripts/prepare_plate_data.py && python scripts/train_plates.py`.
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/plates/data.yaml"))
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval", help="evaluate these weights only")
    a = ap.parse_args()
    weights = a.eval
    if not weights:
        from ultralytics import YOLO

        m = YOLO(a.model)
        m.train(data=a.data, epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch, device="cpu",
                workers=4, project=str(ROOT / "runs/plates"), name="train", exist_ok=True, plots=False,
                flipud=0.0, fliplr=0.0,  # mirrored text is not a real plate; the dataset already has flips
                hsv_h=0.0, hsv_s=0.0, mosaic=1.0, close_mosaic=5, degrees=5, scale=0.5)
        best = ROOT / "runs/plates/train/weights/best.pt"
        weights = str(ROOT / "weights/plate_det.pt")
        shutil.copy(best, weights)
    res = evaluate(weights, a.data, a.imgsz)
    res["imgsz"] = a.imgsz
    print(json.dumps(res, indent=1))
    report(res, ROOT / "docs/results/plate_detector.md")


if __name__ == "__main__":
    main()
