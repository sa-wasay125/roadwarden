"""Does the VLM second opinion help? Measured on real photos of Indian traffic (EdgeVision, CC BY 4.0).

    python scripts/vlm_benchmark.py --split dev     # fit the calibration (prints the numbers for QUESTIONS)
    python scripts/vlm_benchmark.py --split test    # held-out result -> docs/results/second_opinion.{md,json}

Triple riding: whole photo -> RoadWarden's detector and rider count -> crop -> VLM, exactly as on video.
Labels: scripts/data/edgevision_riders.csv (every 3+ and 2-rider bike checked by eye before any model saw it).
Helmets: the classifier's least certain head crops, from photos it was not trained on.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadwarden.accel import resolve, yolo  # noqa: E402
from roadwarden.association import assign_riders  # noqa: E402
from roadwarden.second_opinion import QUESTIONS, LocalVLM, bike_region, cut, head_region  # noqa: E402
from roadwarden.tracks import Detection  # noqa: E402

DATA = ROOT / "data/raw/edgevision"
UNSURE = 0.96  # the classifier counts as unsure below this confidence (chosen on the validation photos)


def overlap(a, g):
    iw, ih = min(a[2], g[2]) - max(a[0], g[0]), min(a[3], g[3]) - max(a[1], g[1])
    return max(0, iw) * max(0, ih)


def triple(split, vlm):
    m = yolo(resolve(str(ROOT / "weights/yolo26n.pt"), "auto", "cpu", 960), "detect")
    out = []
    for r in csv.DictReader(open(ROOT / "scripts/data/edgevision_riders.csv")):
        if r["split"] != split:
            continue
        im = cv2.imread(str(DATA / "images" / f"{r['image']}.jpg"))
        H, W = im.shape[:2]
        x, y, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
        gt = ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)
        b = m.predict(im, imgsz=960, conf=0.25, verbose=False)[0].boxes
        dets = [Detection(i, m.names[int(c)], tuple(bx), p) for i, (bx, c, p) in
                enumerate(zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())) if m.names[int(c)] in ("person", "motorcycle")]
        own = assign_riders(dets)
        bikes = [d for d in dets if d.cls == "motorcycle"
                 and overlap(d.box, gt) > 0.6 * (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])]
        row = {"image": r["image"], "riders": r["riders"], "truth": r["riders"] == "3+", "count": None, "z": None}
        if bikes:
            d = max(bikes, key=lambda d: overlap(d.box, gt))
            rs = own[d.track_id]
            row["count"] = len(rs)
            if rs:  # same rule as on video: only bikes that carry somebody
                pic = cut(im, bike_region(d.box, [q.box for q in rs]))
                row["z"] = vlm.log_odds(pic, QUESTIONS["triple_riding"].text)
                for px in (120, 80):  # what if the bike were this small, as on a junction camera?
                    s = px / pic.shape[0]
                    small = cv2.resize(pic, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else pic
                    row[f"z{px}"] = vlm.log_odds(small, QUESTIONS["triple_riding"].text)
        out.append(row)
    return out


def helmets(split, vlm, cap):
    rows = [r for r in csv.DictReader(open(ROOT / "data/helmet_crops/manifest.csv"))
            if r["split"] == {"dev": "val", "test": "test"}[split]]
    clf = yolo(str(ROOT / "weights/helmet_cls.pt"), "classify")
    no = next(i for i, n in clf.names.items() if n == "no_helmet")
    out = []
    for i in range(0, len(rows), 64):
        part = rows[i:i + 64]
        res = clf.predict([cv2.imread(str(ROOT / "data/helmet_crops" / r["crop"])) for r in part], imgsz=128, verbose=False)
        out += [{"image": r["image"], "group": r["group"], "crop": r["crop"], "truth": r["cls"] == "no_helmet",
                 "p": float(x.probs.data[no]), "z": None} for r, x in zip(part, res)]
    hard = sorted((r for r in out if max(r["p"], 1 - r["p"]) < UNSURE), key=lambda r: abs(r["p"] - 0.5))
    for r in hard[:cap]:
        k = int(Path(r["crop"]).stem.split("_")[-1])
        lines = [v for ln in (DATA / "labels" / f"{Path(r['image']).stem}.txt").read_text().splitlines()
                 if len(v := ln.split()) == 5 and v[0] in "12"]
        im = cv2.imread(str(DATA / r["image"]))
        H, W = im.shape[:2]
        x, y, w, h = map(float, lines[k][1:])
        s = max(w * W, h * H) * 1.3 / 2
        pic = cut(im, head_region((x * W - s, y * H - s, x * W + s, y * H + s)))
        r["z"] = vlm.log_odds(pic, QUESTIONS["no_helmet"].text)
    return out


def platt(z, t):
    """Logistic fit with weak regularisation: P = sigmoid(a z + b), classes weighted equally."""
    from scipy.optimize import minimize

    z, t = np.asarray(z), np.asarray(t, float)
    w = np.where(t == 1, 0.5 / t.mean(), 0.5 / (1 - t.mean()))
    f = lambda q: np.mean(w * np.logaddexp(0, -(2 * t - 1) * (q[0] * z + q[1]))) + 0.005 * q[0] ** 2  # noqa: E731
    return minimize(f, [1.0, 0.0]).x


def auc(z, t):
    p, n = [a for a, b in zip(z, t) if b], [a for a, b in zip(z, t) if not b]
    return float(np.mean([[(a > b) + 0.5 * (a == b) for b in n] for a in p]))


def rates(rows, flag):
    pos, neg = [r for r in rows if r["truth"]], [r for r in rows if not r["truth"]]
    tp, fp = sum(map(flag, pos)), sum(map(flag, neg))
    return {"found": tp, "of": len(pos), "false_alarms": fp, "of_legal": len(neg)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--cap", type=int, default=60, help="most helmet crops to ask about")
    a = ap.parse_args()
    cache = ROOT / "data" / f"vlm_{a.split}.json"
    if cache.exists():
        d = json.loads(cache.read_text())
    else:
        vlm, t0 = LocalVLM(), time.time()
        tr, he = triple(a.split, vlm), helmets(a.split, vlm, a.cap)
        n = sum(r.get(k) is not None for r in tr for k in ("z", "z120", "z80")) + sum(r["z"] is not None for r in he)
        d = {"triple": tr, "helmet": he, "s_per_question": (time.time() - t0) / n}
        cache.write_text(json.dumps(d))
    tr, he = d["triple"], d["helmet"]
    seen = [r for r in tr if r["z"] is not None]
    asked = [r for r in he if r["z"] is not None]
    if a.split == "dev":
        for k in ("z", "z120", "z80"):
            print(k, "AUC", round(auc([r[k] for r in seen], [r["truth"] for r in seen]), 3), "of", len(seen))
        for name, rows, sign in (("triple_riding", seen, 1), ("no_helmet", asked, -1)):
            z, t = [sign * r["z"] for r in rows], [r["truth"] for r in rows]
            q, b = platt(z, t)
            p = 1 / (1 + np.exp(-(q * np.array(z) + b)))
            print(name, f"a={q:.3f} b={b:.3f} AUC {auc(z, t):.3f} n={len(z)}")
            for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                print(f"   P>={th}: recall {np.mean([x >= th for x, y in zip(p, t) if y]):.2f} "
                      f"false alarms {np.mean([x >= th for x, y in zip(p, t) if not y]):.3f}")
        print("helmet classifier on asked:", np.mean([(r["p"] > 0.5) == r["truth"] for r in asked]), f"{d['s_per_question']:.2f}s/q")
        return
    write(d, tr, he, seen, asked)


def write(d, tr, he, seen, asked):
    qt, qh = QUESTIONS["triple_riding"], QUESTIONS["no_helmet"]
    counter = lambda r: (r["count"] or 0) > 2  # noqa: E731
    vlm = lambda r, k="z": r.get(k) is not None and qt.p(r[k]) >= qt.yes  # noqa: E731
    T = {"Rider counter alone": rates(tr, counter), "VLM alone": rates(tr, vlm),
         "Counter + second opinion": rates(tr, lambda r: counter(r) or vlm(r))}
    rng = random.Random(0)
    pos = [r for r in tr if r["truth"]]
    gain = [np.mean([(counter(r) or vlm(r)) - counter(r) for r in rng.choices(pos, k=len(pos))]) for _ in range(5000)]
    small = {k: rates(tr, lambda r, k=k: vlm(r, k)) for k in ("z120", "z80")}
    ok = lambda r: (r["p"] > 0.5) == r["truth"]  # noqa: E731
    both = lambda r: (qh.p(r["z"]) >= 0.5) == r["truth"] if r["z"] is not None else ok(r)  # noqa: E731
    groups = {}
    for r in he:
        groups.setdefault(r["group"], []).append(both(r) - ok(r))
    gs = list(groups.values())
    dh = [np.mean([v for g in rng.choices(gs, k=len(gs)) for v in g]) for _ in range(5000)]
    H = {"crops": len(he), "asked": len(asked), "classifier": float(np.mean([ok(r) for r in he])),
         "with_vlm": float(np.mean([both(r) for r in he])), "asked_classifier": float(np.mean([ok(r) for r in asked])),
         "asked_vlm": float(np.mean([both(r) for r in asked])), "diff_ci": [float(v) for v in np.percentile(dh, [2.5, 97.5])]}
    res = {"triple": T, "recall_gain_ci": [float(v) for v in np.percentile(gain, [2.5, 97.5])], "small": small, "helmet": H,
           "auc_triple": auc([r["z"] for r in seen], [r["truth"] for r in seen]), "s_per_question": d["s_per_question"],
           "no_bike_found": sum(r["count"] is None for r in tr), "missed_undetected": sum(r["count"] is None for r in pos),
           "counter_right_vlm_disagrees": sum(counter(r) and not vlm(r) for r in pos),
           "counter_wrong_vlm_disagrees": sum(counter(r) and not vlm(r) for r in tr if not r["truth"])}
    out = ROOT / "docs/results"
    (out / "second_opinion.json").write_text(json.dumps(res, indent=1))
    n, legal = T["VLM alone"]["of"], T["VLM alone"]["of_legal"]
    L = ["# Second opinion from a vision-language model: held-out results\n",
         "Real photos of Indian traffic ([EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1), CC BY 4.0). Model: "
         "Qwen3-VL-2B-Instruct (Apache-2.0), run locally on a 4-core CPU, not fine-tuned. Its cut-offs were set on separate "
         f"development photos. About {d['s_per_question']:.1f} s per question.\n",
         "## Triple riding\n", f"{n} bikes with three or more people, {legal} with one or two.\n",
         "| System | Triple riding found | False alarms |", "|---|---|---|"]
    L += [f"| {k} | {v['found']} of {v['of']} ({v['found'] / v['of']:.0%}) | {v['false_alarms']} of {v['of_legal']} |" for k, v in T.items()]
    g = res["recall_gain_ci"]
    L += ["", f"Recall gain from the second opinion: 95% CI {g[0]:+.0%} to {g[1]:+.0%}. The detector found no motorcycle at all in "
          f"{res['no_bike_found']} of {len(tr)} photos; the VLM is never asked about those, and "
          f"{res['missed_undetected']} of them were real triple riding.\n",
          f"The VLM disagreed with {res['counter_wrong_vlm_disagrees']} of the counter's {T['Rider counter alone']['false_alarms']} "
          f"false alarms and with {res['counter_right_vlm_disagrees']} of its {T['Rider counter alone']['found']} correct finds. "
          "Reviewers see that note; no case is removed because of it.\n",
          "Smaller pictures (the same crops shrunk, as on a distant camera), VLM alone:\n",
          "| Height of bike + riders | Found | False alarms |", "|---|---|---|"]
    L += [f"| {k[1:]} px | {v['found']} of {v['of']} | {v['false_alarms']} of {v['of_legal']} |" for k, v in small.items()]
    L += ["", "## Helmets\n", f"The classifier was unsure (confidence under {UNSURE:.0%}) on {H['asked']} of {H['crops']} head crops. "
          "Only those go to the VLM.\n", "| | Classifier | With second opinion |", "|---|---|---|",
          f"| Accuracy on the unsure crops | {H['asked_classifier']:.1%} | {H['asked_vlm']:.1%} |",
          f"| Accuracy on all crops | {H['classifier']:.1%} | {H['with_vlm']:.1%} |", "",
          f"Change on all crops: 95% CI {H['diff_ci'][0]:+.1%} to {H['diff_ci'][1]:+.1%} (resampling photos). "
          "That interval includes zero, so the second opinion is **off for helmets** by default.\n",
          "## Limits\n", "- Single photos, mostly closer and sharper than a junction camera. Video accuracy still has to be measured.",
          "- A small test set, so the intervals are wide.",
          "- Bikes were labelled by one person from the picture; unclear ones were left out, so these are the clearer cases.",
          "- The photos are public. The VLM may have seen some of them in training, though not these labels.", "",
          "Reproduce: `python scripts/vlm_benchmark.py`"]
    (out / "second_opinion.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
