"""Train the number-plate detector from an Apache-2.0 base (D-FINE-N), and export it to ONNX.

    pip install -e ".[train]"
    python scripts/train_plates_onnx.py                                   # -> weights/plate_det.onnx
    python scripts/plate_detector_benchmark.py weights/plate_det.onnx     # held-out test report

No Ultralytics code or weights are involved. The best epoch comes from the validation split; test photos are not read.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from export_dfine import MODELS, export

ROOT = Path(__file__).resolve().parents[1]


def load(root: Path, split: str):
    out = []
    for p in sorted((root / "images" / split).glob("*.jpg")):
        t = [[float(v) for v in ln.split()[1:]] for ln in (root / "labels" / split / f"{p.stem}.txt").read_text().splitlines() if ln]
        out.append((cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), np.array(t, np.float32).reshape(-1, 4)))
    return out


def tensor(ims):
    return torch.from_numpy(np.repeat(np.stack(ims)[:, None], 3, 1).astype(np.float32) / 255)


def augment(im, boxes, size, rng):
    """Zoom, shift, small rotation, brightness, blur. No mirroring: mirrored text is not a plate."""
    h, w = im.shape
    s, a = float(np.exp(rng.uniform(np.log(0.45), np.log(1.7)))), np.deg2rad(rng.uniform(-6, 6))
    ax = s * float(np.exp(rng.uniform(-0.2, 0.2)))
    A = np.array([[ax * size / w * np.cos(a), -s * size / w * np.sin(a)], [ax * size / h * np.sin(a), s * size / h * np.cos(a)]])
    c = boxes[rng.integers(len(boxes))][:2] * (w, h) if len(boxes) and rng.random() < 0.5 else np.array([w / 2, h / 2])
    t = size / 2 + rng.uniform(-0.3, 0.3, 2) * size - A @ c
    out = cv2.warpAffine(im, np.c_[A, t], (size, size), borderValue=114, flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    nb = []
    for cx, cy, bw, bh in boxes:
        q = np.array([[cx + i * bw / 2, cy + j * bh / 2] for i in (-1, 1) for j in (-1, 1)]) * (w, h) @ A.T + t
        x1, y1, x2, y2 = *q.min(0), *q.max(0)
        k = np.clip([x1, y1, x2, y2], 0, size)
        if (k[2] - k[0]) * (k[3] - k[1]) > 0.5 * (x2 - x1) * (y2 - y1) and min(k[2] - k[0], k[3] - k[1]) > 3:
            nb.append([(k[0] + k[2]) / 2 / size, (k[1] + k[3]) / 2 / size, (k[2] - k[0]) / size, (k[3] - k[1]) / size])
    f = (out.astype(np.float32) - 114) * rng.uniform(0.6, 1.4) + 114 + rng.uniform(-40, 40)
    if rng.random() < 0.2:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.2:
        f = f + rng.normal(0, rng.uniform(3, 15), f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), np.array(nb, np.float32).reshape(-1, 4)


def ap50(preds, truth):
    """Average precision at IoU 0.5. preds: per image (scores, cxcywh boxes)."""
    rows, n = [], sum(len(t) for t in truth)
    for (s, b), t in zip(preds, truth):
        used = set()
        for i in np.argsort(-s):
            best = (0.5, None)
            for j, g in enumerate(t):
                iw = min(b[i][0] + b[i][2] / 2, g[0] + g[2] / 2) - max(b[i][0] - b[i][2] / 2, g[0] - g[2] / 2)
                ih = min(b[i][1] + b[i][3] / 2, g[1] + g[3] / 2) - max(b[i][1] - b[i][3] / 2, g[1] - g[3] / 2)
                if iw > 0 and ih > 0 and j not in used:
                    v = iw * ih / (b[i][2] * b[i][3] + g[2] * g[3] - iw * ih)
                    if v >= best[0]:
                        best = (v, j)
            if best[1] is not None:
                used.add(best[1])
            rows.append((s[i], best[1] is not None))
    rows.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in rows])
    prec = tp / np.arange(1, len(rows) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, tp / n]) * prec))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/plates")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, help="use only this many training photos (smoke test)")
    ap.add_argument("--out", type=Path, default=ROOT / "weights/plate_det.onnx")
    a = ap.parse_args()
    from transformers import DFineForObjectDetection

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    repo, rev = MODELS["n"]
    m = DFineForObjectDetection.from_pretrained(repo, revision=rev, num_labels=1, ignore_mismatched_sizes=True)
    tr, va = load(a.data, "train")[:a.limit], load(a.data, "val")
    ema = copy.deepcopy(m).eval()
    slow = [p for n, p in m.named_parameters() if "backbone" in n]
    fast = [p for n, p in m.named_parameters() if "backbone" not in n]
    steps = a.epochs * (len(tr) // a.batch)
    opt = torch.optim.AdamW([{"params": slow, "lr": 1e-4}, {"params": fast, "lr": 4e-4}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 4e-4], total_steps=steps, pct_start=0.1)
    best, k, t0 = (0, None), 0, time.time()
    vx = [cv2.resize(im, (a.imgsz, a.imgsz)) for im, _ in va]
    for ep in range(a.epochs):
        m.train()
        for mod in m.modules():  # batches of 8 are too small for batch statistics
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.eval()
        order, tot = rng.permutation(len(tr)), 0.0
        for i in range(0, len(tr) - a.batch + 1, a.batch):
            pairs = [augment(*tr[j], a.imgsz, rng) for j in order[i:i + a.batch]]
            lab = [{"class_labels": torch.zeros(len(b), dtype=torch.long), "boxes": torch.from_numpy(b)} for _, b in pairs]
            loss = m(pixel_values=tensor([p[0] for p in pairs]), labels=lab).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.1)
            opt.step()
            sch.step()
            k += 1
            tot += float(loss.detach())
            d = 0.998 * (1 - np.exp(-k / 200))
            with torch.no_grad():
                for e, q in zip(ema.state_dict().values(), m.state_dict().values()):
                    e.copy_(e * d + q * (1 - d) if e.dtype.is_floating_point else q)
            if k % 50 == 0:
                print(f"  step {k}/{steps} loss {float(loss.detach()):.2f} {time.time() - t0:.0f}s", flush=True)
        preds = []
        with torch.no_grad():
            for i in range(0, len(vx), 16):
                o = ema(pixel_values=tensor(vx[i:i + 16]))
                preds += [(s.numpy(), b.numpy()) for s, b in zip(o.logits.sigmoid()[..., 0], o.pred_boxes)]
        v = ap50([(s[s > 0.01], b[s > 0.01]) for s, b in preds], [b for _, b in va])
        print(f"epoch {ep + 1}: loss {tot / max(1, len(tr) // a.batch):.2f} val AP50 {v:.4f} {time.time() - t0:.0f}s", flush=True)
        if v > best[0]:
            best = (v, copy.deepcopy(ema.state_dict()))
            m2 = copy.deepcopy(ema)  # save after every improvement, so an interrupted run is not lost
            export(m2, {0: "plate"}, a.out, a.imgsz, f"{repo}@{rev}, fine-tuned on NPDS (CC BY 4.0)", "Apache-2.0")
    print(f"best val AP50 {best[0]:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
