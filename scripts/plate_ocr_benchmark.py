"""Plate reading benchmark: synthetic plates with known text, degraded like video, read by a real text reader.

Each simulated vehicle is seen in 8 frames while it approaches (plate text 10 -> 34 px tall), with its
own camera blur and angle. Three ways of turning those frames into one plate are compared:

  best frame   the single most confident OCR read (what most demos do)
  majority     the most common raw string across frames
  RoadWarden   format repair + per-character confidence vote + abstain unless frames agree

The number that matters most is *wrong plates*: a wrong plate fines an innocent owner.

    python scripts/plate_ocr_benchmark.py --vehicles 200   # -> docs/results/plate_ocr.{md,json}
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from roadwarden.plates import STATE_CODES, PlateNet, PlateOCR, PlateRead, PlateVoter, clean, repair

ROOT = Path(__file__).resolve().parents[1]
FONTS = [p for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"] if Path(p).exists()]
COMMON = ["MH", "DL", "KA", "GJ", "TN", "UP", "RJ", "HR", "TS", "KL", "WB", "MP", "PB", "AP", "BR"]
SIZE_ORDER = ["< 14 px", "14-20 px", "20-28 px", ">= 28 px"]
READERS = {"platenet": "PlateNet (fast-plate-ocr cct-xs-v2, MIT)", "easyocr": "EasyOCR (Apache-2.0), allowlist A-Z0-9"}
LET = "ABCDEFGHJKLMNPRSTUVWXYZ"  # series letters avoid I and O on real plates


def random_plate(r: random.Random) -> str:
    if r.random() < 0.05:
        return f"{r.randint(21, 26)}BH{r.randint(0, 9999):04d}{''.join(r.choices(LET, k=r.choice([1, 2])))}"
    st = r.choice(COMMON) if r.random() < 0.8 else r.choice(sorted(STATE_CODES))
    d = r.randint(1, 99)
    dist = f"{d:02d}" if r.random() < 0.85 else str(r.randint(1, 9))
    return f"{st}{dist}{''.join(r.choices(LET, k=r.choice([1, 2, 2, 2, 3])))}{r.randint(1, 9999):04d}"


def render(plate: str, two_row: bool, r: random.Random) -> np.ndarray:
    font = ImageFont.truetype(r.choice(FONTS), 80)
    bg, fg = ((255, 255, 255), (0, 0, 0)) if r.random() < 0.7 else ((255, 205, 0), (0, 0, 0))
    if two_row:
        import re

        cut = 4 if plate[:2].isdigit() else re.match(r"[A-Z]{2}\d{1,2}", plate).end()  # top row: state + district
        lines = [plate[:cut], plate[cut:]]
    else:
        lines = [plate]
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    sizes = [tmp.textbbox((0, 0), ln, font=font) for ln in lines]
    w = max(b[2] - b[0] for b in sizes) + 60
    h = sum(b[3] - b[1] for b in sizes) + 40 + 20 * (len(lines) - 1)
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([3, 3, w - 4, h - 4], outline=fg, width=5)
    y = 20
    for ln, b in zip(lines, sizes):
        d.text(((w - (b[2] - b[0])) / 2 - b[0], y - b[1]), ln, font=font, fill=fg)
        y += b[3] - b[1] + 20
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def degrade(img: np.ndarray, text_px: float, blur: float, angle: float, r: random.Random) -> np.ndarray:
    """Perspective tilt, downscale to the target text height, blur, noise, JPEG, a little crop slop."""
    h, w = img.shape[:2]
    k = angle * w
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, k * 0.3], [w, 0], [w, h], [0, h - k * 0.3]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(90, 90, 90))
    rows = 2 if h / w > 0.45 else 1
    scale = text_px * rows / (h * 0.72)
    img = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    pad = int(0.1 * img.shape[0]) + 1
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(70, 70, 70))
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if r.random() < 0.4:  # motion blur along the direction of travel
        kk = r.choice([3, 5])
        ker = np.zeros((kk, kk), np.float32)
        ker[:, kk // 2] = 1 / kk
        img = cv2.filter2D(img, -1, ker)
    img = np.clip(img.astype(np.float32) * r.uniform(0.6, 1.2) + np.random.default_rng(r.randint(0, 1 << 30))
                  .normal(0, r.uniform(2, 10), img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 80)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def collect(vehicles: int, frames: int, seed: int, threads: int, reader: str = "platenet") -> list[dict]:
    """OCR every frame of every simulated vehicle once; cached, since OCR is the slow part."""
    cache = ROOT / f"data/plate_ocr_cache/{'' if reader == 'easyocr' else reader + '_'}seed{seed}_n{vehicles}_f{frames}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if reader == "easyocr":
        import torch

        torch.set_num_threads(threads)
        ocr = PlateOCR()
    else:
        ocr = PlateNet(str(ROOT / "weights/plate_ocr.onnx"))
    r = random.Random(seed)
    out, t0 = [], time.time()
    for v in range(vehicles):
        truth = random_plate(r)
        two_row = r.random() < 0.4  # motorcycles carry two-row plates
        base = render(truth, two_row, r)
        blur, angle = r.uniform(0, 1.2), r.uniform(-0.12, 0.12)
        reads = []
        for i in range(frames):
            px = 10 + (34 - 10) * i / (frames - 1) * r.uniform(0.85, 1.1)
            read = ocr(degrade(base, px, blur, angle, r))
            reads.append([clean(read.text) if read else "", read.conf if read else 0.0, px])
        out.append({"truth": truth, "two_row": two_row, "reads": reads})
        if (v + 1) % 25 == 0:
            print(f"  OCR {v + 1}/{vehicles}  {time.time() - t0:.0f}s", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def evaluate(data: list[dict], **voter_kw) -> dict:
    outcomes = {k: Counter() for k in ("best frame", "majority", "RoadWarden")}
    by_size: dict[str, Counter] = {}
    frames = exact = repaired = 0
    for veh in data:
        truth, reads = veh["truth"], veh["reads"]
        voter = PlateVoter(**voter_kw)
        for raw, conf, px in reads:
            voter.add(PlateRead(raw, conf) if raw else None)
            rep = repair(raw)[0] if raw else None
            frames += 1
            exact += raw == truth
            repaired += rep == truth
            b = "< 14 px" if px < 14 else "14-20 px" if px < 20 else "20-28 px" if px < 28 else ">= 28 px"
            by_size.setdefault(b, Counter()).update(n=1, raw=raw == truth, repaired=rep == truth)
        good = [x for x in reads if x[0]]

        def score(name, guess):
            outcomes[name]["none" if not guess else "correct" if guess == truth else "wrong"] += 1

        score("best frame", max(good, key=lambda x: x[1])[0] if good else None)
        score("majority", Counter(x[0] for x in good).most_common(1)[0][0] if good else None)
        score("RoadWarden", voter.verdict().plate)
    n = len(data)
    return {"frame_exact": exact / frames, "frame_exact_after_repair": repaired / frames,
            "by_text_height": {k: {"frames": c["n"], "raw": c["raw"] / c["n"], "repaired": c["repaired"] / c["n"]}
                               for k, c in sorted(by_size.items(), key=lambda kv: SIZE_ORDER.index(kv[0]))},
            "vehicle": {k: {o: c[o] / n for o in ("correct", "wrong", "none")} for k, c in outcomes.items()}}


def tune(data: list[dict]) -> dict:
    """Pick voter thresholds on dev data: a wrong plate costs as much as five abstentions."""
    best = None
    for mv in (2, 3, 4):
        for ag in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
            for ls in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                v = evaluate(data, min_valid=mv, min_agreement=ag, min_layout_share=ls)["vehicle"]["RoadWarden"]
                util = v["correct"] - 5 * v["wrong"]
                if best is None or util > best[0] + 1e-9:
                    best = (util, {"min_valid": mv, "min_agreement": ag, "min_layout_share": ls}, v)
    print("tuned on dev:", best)
    return best[1]


def chart(res: dict, path: Path) -> None:
    """Stacked bars: per vehicle, how often each method gives the right plate, a wrong one, or none."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res["vehicle"])[::-1]
    segs = [("correct", "correct plate", "#30a46c"), ("wrong", "wrong plate", "#e5484d"),
            ("none", "unread → human", "#c1c8cd")]
    fig, ax = plt.subplots(figsize=(10, 2.6), dpi=160)
    left = [0.0] * len(names)
    for key, label, col in segs:
        vals = [res["vehicle"][n][key] * 100 for n in names]
        ax.barh(names, vals, left=left, color=col, label=label, height=0.62, edgecolor="white", lw=1.5)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v >= 2.5:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9 if v >= 6 else 7.5,
                        color="white" if key != "none" else "#3c4043", fontweight="bold")
        left = [l + v for l, v in zip(left, vals)]
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {res['vehicles']} vehicles (held-out seed)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.01, 0.98), fontsize=9)
    fig.suptitle("Plate reading: one plate per vehicle from 8 video frames", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", type=int, default=300)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026, help="held-out test seed")
    ap.add_argument("--dev-seed", type=int, default=7, help="seed used to tune the voter")
    ap.add_argument("--tune", action="store_true", help="tune thresholds on the dev seed first")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reader", choices=["platenet", "easyocr"], default="platenet")
    a = ap.parse_args()
    params = PlateNet.voter if a.reader == "platenet" else {}
    if a.tune:
        params = tune(collect(a.vehicles, a.frames, a.dev_seed, a.threads, a.reader))
    data = collect(a.vehicles, a.frames, a.seed, a.threads, a.reader)
    res = evaluate(data, **params)
    res.update(vehicles=len(data), frames_per_vehicle=a.frames, seed=a.seed, voter=params or "defaults",
               ocr=READERS[a.reader])
    n = len(data)
    out = ROOT / "docs/results/plate_ocr"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    rows = "\n".join(f"| {k} | {v['correct']:.1%} | **{v['wrong']:.1%}** | {v['none']:.1%} |"
                     for k, v in res["vehicle"].items())
    sizes = "\n".join(f"| {k} | {v['frames']} | {v['raw']:.1%} | {v['repaired']:.1%} |"
                      for k, v in res["by_text_height"].items())
    out.with_suffix(".md").write_text(f"""# Plate reading: synthetic benchmark

{n} simulated vehicles (held-out seed {a.seed}; voter thresholds tuned on seed {a.dev_seed}), each seen in
{a.frames} frames while approaching: plate text grows from 10 to 34 px tall, with per-vehicle blur and tilt,
motion blur, noise and JPEG compression. 40% are two-row motorcycle plates. Plates are rendered with free
fonts (DejaVu, Liberation) and read by {READERS[a.reader]}, so this tests the **reading and voting logic**.
Real plates: [plate_real.md](plate_real.md).

## One plate per vehicle, from {a.frames} frames

| Method | Correct plate | Wrong plate | No plate (abstain) |
|---|---|---|---|
{rows}

A wrong plate fines an innocent owner; an abstained one goes to a human. Thresholds were chosen on the dev
seed treating one wrong plate as five times worse than one abstention.

## Per frame, by plate text height

| Text height | Frames | Exact (raw OCR) | Exact (after format repair) |
|---|---|---|---|
{sizes}

Over all frames: raw {res['frame_exact']:.1%}, after format repair {res['frame_exact_after_repair']:.1%}.
""")
    chart(res, ROOT / "docs/assets/plate_ocr.png")
    print(json.dumps({k: res[k] for k in ("frame_exact", "frame_exact_after_repair", "vehicle", "voter")}, indent=1))


if __name__ == "__main__":
    main()
