"""Train the helmet / no_helmet classifier from an Apache-2.0 base, and export it to ONNX.

    pip install -e ".[train]"
    python scripts/train_helmet_onnx.py --data data/helmet_crops        # -> weights/helmet_cls.onnx
    python scripts/train_helmet.py --data data/helmet_crops --eval weights/helmet_cls.onnx     # held-out test report

Base: ConvNeXt-atto from timm (Apache-2.0, ImageNet), chosen on the validation split over MobileNetV3/V4-small. No Ultralytics code or weights are involved, so the result
is not under the AGPL. The best epoch and the probability calibration come from the validation split; test photos are not read.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from export_dfine import half

ROOT = Path(__file__).resolve().parents[1]
BASE, REV = "timm/convnext_atto.d2_in1k", "435c0a8d02d5b872e90c8cde36887465982cb399"
SIZE = 160  # the 128 px crops are enlarged to this inside the model
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Net(torch.nn.Module):
    """RGB 0-1 in, probabilities out: normalisation and calibration are part of the file."""

    def __init__(self, m, temperature=1.0):
        super().__init__()
        self.m = m
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer("t", torch.tensor(float(temperature)))

    def forward(self, images):
        return (self.logits(images) / self.t).softmax(1)

    def logits(self, images):
        x = torch.nn.functional.interpolate(images, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        return self.m((x - self.mean) / self.std)


def load(data: Path, split: str):
    rows = [r for r in csv.DictReader((data / "manifest.csv").open()) if r["split"] == split]
    x = np.stack([cv2.resize(cv2.imread(str(data / r["crop"])), (128, 128))[:, :, ::-1] for r in rows])
    return x, np.array([r["cls"] == "no_helmet" for r in rows], int)


def augment(x, rng):
    out = []
    for im in x:
        a, s = rng.uniform(-12, 12), rng.uniform(0.8, 1.25)
        M = cv2.getRotationMatrix2D((64, 64), a, s)
        M[:, 2] += rng.uniform(-10, 10, 2)
        im = cv2.warpAffine(im, M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < 0.5:
            im = im[:, ::-1]
        if rng.random() < 0.35:  # distant heads are a few pixels wide
            k = int(rng.integers(18, 64))
            im = cv2.resize(cv2.resize(im, (k, k), interpolation=cv2.INTER_AREA), (128, 128))
        if rng.random() < 0.15:
            im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 2))
        im = im.astype(np.float32) / 255
        if rng.random() < 0.1:
            im = np.repeat(im.mean(2, keepdims=True), 3, 2)
        im = im * rng.uniform(0.6, 1.4) + rng.uniform(-0.1, 0.1)
        im = im * rng.uniform(0.9, 1.1, 3)
        if rng.random() < 0.25:
            y, x0, h, w = rng.integers(0, 100), rng.integers(0, 100), *rng.integers(12, 40, 2)
            im[y:y + h, x0:x0 + w] = rng.random(3)
        out.append(np.clip(im, 0, 1))
    return torch.from_numpy(np.stack(out).transpose(0, 3, 1, 2).astype(np.float32).copy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/helmet_crops")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "weights/helmet_cls.onnx")
    a = ap.parse_args()
    import timm

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x, y = load(a.data, "train")
    vx, vy = load(a.data, "val")
    vt = torch.from_numpy(vx.transpose(0, 3, 1, 2).astype(np.float32) / 255)
    m = timm.create_model(f"hf_hub:{BASE}@{REV}", pretrained=True, num_classes=2, drop_rate=0.1, drop_path_rate=0.1)
    net, ema = Net(m), Net(copy.deepcopy(m)).eval()
    head = [p for n, p in m.named_parameters() if n.startswith("head.fc")]
    body = [p for n, p in m.named_parameters() if not n.startswith("head.fc")]
    steps = a.epochs * (len(x) // a.batch)
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-4}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 1e-3], total_steps=steps, pct_start=0.15)
    w = torch.tensor(len(y) / (2 * np.bincount(y)), dtype=torch.float32)
    best, k = (9e9, None, 0), 0
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(len(x))
        for i in range(0, len(x) - a.batch + 1, a.batch):
            j = order[i:i + a.batch]
            p = net(augment(x[j], rng))
            loss = torch.nn.functional.cross_entropy(p.clamp_min(1e-7).log(), torch.from_numpy(y[j]), weight=w,
                                                     label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            sch.step()
            k += 1
            d = min(0.995, k / (k + 20))
            with torch.no_grad():
                for e, q in zip(ema.state_dict().values(), net.state_dict().values()):
                    e.copy_(e * d + q * (1 - d) if e.dtype.is_floating_point else q)
        with torch.no_grad():
            z = torch.cat([ema.logits(v) for v in vt.split(128)])
        nll = float(torch.nn.functional.cross_entropy(z, torch.from_numpy(vy)))
        acc = float((z.argmax(1).numpy() == vy).mean())
        print(f"epoch {ep + 1}: val accuracy {acc:.4f} loss {nll:.4f}", flush=True)
        if nll < best[0]:
            best = (nll, copy.deepcopy(ema.m.state_dict()), acc, z)
    ts = np.linspace(0.3, 3, 109)
    T = ts[np.argmin([float(torch.nn.functional.cross_entropy(best[3] / t, torch.from_numpy(vy))) for t in ts])]
    m.load_state_dict(best[1])
    final = Net(m, T).eval()
    print(f"best val accuracy {best[2]:.4f}, temperature {T:.2f}")
    import onnx

    torch.onnx.export(final, (vt[:2],), str(a.out), input_names=["images"], output_names=["probs"], opset_version=17,
                      dynamo=False, dynamic_axes={"images": {0: "n"}, "probs": {0: "n"}})
    o = onnx.load(str(a.out))
    onnx.helper.set_model_props(o, {"names": json.dumps({0: "helmet", 1: "no_helmet"}), "imgsz": "128",
                                    "source": f"{BASE}@{REV}, fine-tuned on EdgeVision (CC BY 4.0)", "license": "Apache-2.0"})
    half(o)
    onnx.save(o, str(a.out))
    print(f"{a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
