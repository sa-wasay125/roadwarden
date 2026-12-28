"""Turn helmet detection datasets (YOLO format) into a head-crop classification dataset.

Leakage matters more than model choice here:
  * Roboflow exports put augmented copies of one photo ("x_jpg.rf.<hash>.jpg") into train AND test,
    so a model can be tested on an image it trained on. We group copies by original photo.
  * Consecutive video frames are near-duplicates. Datasets that name frames "<video>_<frame>" are
    grouped by video (`--group-regex`).
Splits are assigned per group by a stable hash, so the same photo always lands in the same split,
and adding a dataset never reshuffles the others.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .helmet import CLASSES, crop, head_box

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RF_SUFFIX = re.compile(r"[_.](jpe?g|png|bmp|webp)\.rf\.[0-9a-f]{16,}$", re.I)


def map_class(name: str) -> str | None:
    """Default mapping from a dataset's class name to helmet / no_helmet (None = ignore)."""
    n = re.sub(r"[^a-z]+", " ", name.lower()).strip()
    if "helmet" not in n.replace(" ", ""):
        return None
    if re.search(r"\b(no|without|not|non|nohelmet|withouthelmet)\b", n) or n.replace(" ", "").startswith(("no", "without")):
        return "no_helmet"
    return "helmet"


def group_key(stem: str, group_regex: str | None = None) -> str:
    stem = RF_SUFFIX.sub("", stem)
    if group_regex:
        m = re.search(group_regex, stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    return stem


def near_duplicate_groups(paths: list[Path], thresh: float = 0.15) -> dict[str, str]:
    """Group visually near-identical photos (burst shots of one rider) across the whole dataset.

    Average-hash (16x16) every image, link any pair differing in < `thresh` of bits, and return
    {image stem: group id} from the connected components, so look-alikes share a split."""
    import cv2
    import numpy as np

    hs = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        im = cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA)
        hs.append(np.packbits(im > im.mean()))
    H = np.array(hs)
    parent = list(range(len(paths)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bits = np.unpackbits(H, axis=1).astype(np.int16)
    for i in range(len(paths) - 1):  # pairwise Hamming distance, one row at a time
        d = (bits[i + 1:] != bits[i]).mean(axis=1)
        for j in np.nonzero(d < thresh)[0] + i + 1:
            parent[root(int(j))] = root(i)
    return {p.stem: paths[root(i)].stem for i, p in enumerate(paths)}


def split_of(key: str, val: float = 0.1, test: float = 0.1) -> str:
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


@dataclass
class Box:
    cls: str
    box: tuple[float, float, float, float]  # pixels


def read_yolo_labels(path: Path, w: int, h: int, names: dict[int, str], mapping: dict[str, str] | None):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().split("\n"):
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        raw = names.get(cid, str(cid))
        cls = mapping.get(raw) if mapping is not None and raw in mapping else map_class(raw)
        if cls not in CLASSES:
            continue
        if len(parts) == 5:  # cx cy w h
            cx, cy, bw, bh = map(float, parts[1:5])
            box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        else:  # polygon -> bounding box
            xs, ys = [float(v) * w for v in parts[1::2]], [float(v) * h for v in parts[2::2]]
            box = (min(xs), min(ys), max(xs), max(ys))
        out.append(Box(cls, box))
    return out


def dataset_names(root: Path) -> dict[int, str]:
    for f in ("data.yaml", "data.yml", "dataset.yaml"):
        p = root / f
        if p.exists():
            names = yaml.safe_load(p.read_text()).get("names", {})
            return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    raise FileNotFoundError(f"no data.yaml in {root}")


def find_pairs(root: Path):
    """Yield (image, label) for YOLO layouts: */images/x.jpg <-> */labels/x.txt."""
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() in IMG_EXT and "images" in img.parts:
            parts = list(img.parts)
            i = len(parts) - 1 - parts[::-1].index("images")
            parts[i] = "labels"
            yield img, Path(*parts).with_suffix(".txt")


def square(box, pad: float = 0.15):
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)


def jitter(box, key: str, shift: float = 0.15, scale=(0.85, 1.35)):
    """Off-centre the crop like the live system does: there the head box is *estimated* from the
    person box, so it is rarely centred. Seeded by `key`, so every run builds the same dataset."""
    import random

    r = random.Random(key)
    x1, y1, x2, y2 = box
    s = x2 - x1
    cx, cy = (x1 + x2) / 2 + r.uniform(-shift, shift) * s, (y1 + y2) / 2 + r.uniform(-shift, shift) * s
    s *= r.uniform(*scale)
    return (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)


def prepare(sources: list[dict], out: Path, size: int = 128, min_px: float = 12.0,
            jitter_crops: bool = True) -> dict:
    """sources: [{"path", "name", "license", "box": "head"|"rider", "map": {...} | None, "group_regex": ...}]"""
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    rows, stats = [], {}
    for src in sources:
        root = Path(src["path"])
        names = dataset_names(root)
        pairs = list(find_pairs(root))
        dup = near_duplicate_groups([p for p, _ in pairs]) if src.get("dedup", True) not in (False, "false", "0") else {}
        for img_path, lbl_path in pairs:
            img = None
            boxes = []
            for k, b in enumerate(read_yolo_labels(lbl_path, 1, 1, names, src.get("map"))):
                if img is None:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        break
                h, w = img.shape[:2]
                bx = (b.box[0] * w, b.box[1] * h, b.box[2] * w, b.box[3] * h)
                hb = head_box(bx) if src.get("box") == "rider" else square(bx)
                if hb[2] - hb[0] < min_px:
                    continue
                boxes.append((k, b.cls, hb, bx[2] - bx[0]))
            if not boxes:
                continue
            g = f"{src['name']}/{group_key(dup.get(img_path.stem, img_path.stem), src.get('group_regex'))}"
            sp = split_of(g)
            for k, cls, hb, size_px in boxes:
                rel = Path(sp) / cls / f"{src['name']}_{img_path.stem}_{k}.jpg"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cb = jitter(hb, f"{src['name']}/{img_path.stem}/{k}") if jitter_crops else hb
                cv2.imwrite(str(out / rel), crop(img, cb, size))
                rows.append({"crop": str(rel), "split": sp, "cls": cls, "source": src["name"],
                             "license": src.get("license", "unknown"), "image": str(img_path.relative_to(root)),
                             "group": g, "head_px": round(hb[2] - hb[0], 1)})
                key = (src["name"], sp, cls)
                stats[key] = stats.get(key, 0) + 1
    with (out / "manifest.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["crop"])
        wr.writeheader()
        wr.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], set()).add(r["split"])
    leaks = sum(1 for s in groups.values() if len(s) > 1)
    return {"crops": len(rows), "groups": len(groups), "groups_in_two_splits": leaks,
            "by_source_split_class": {"/".join(k): v for k, v in sorted(stats.items())}}
