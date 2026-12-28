"""Build a leakage-safe YOLO plate-detection dataset from Roboflow-style COCO exports.

Roboflow exports often put augmented copies of one photo into different splits (NPDS: 1,513 of 3,354
photos sit in more than one of its own splits). Here every copy is grouped by its original photo,
near-identical photos are grouped too, and each group is assigned to one split by a stable hash.
From each group only the copies that look upright are kept: plates are never sideways on the road,
and the trainer applies its own realistic augmentation.
"""
from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

from .helmet_data import group_key, near_duplicate_groups, split_of


def upright_score(boxes: list[list[float]]) -> float:
    """Share of plate boxes wider than tall; rotated-by-90 copies score 0."""
    return sum(w > h for _, _, w, h in boxes) / len(boxes) if boxes else 0.0


def load_coco(root: Path) -> list[dict]:
    """[{path, w, h, boxes:[[x,y,w,h], ...]}] for every image in every COCO json under root."""
    items = []
    for js in sorted(root.rglob("_annotations.coco.json")):
        d = json.loads(js.read_text())
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a["bbox"])
        for im in d["images"]:
            items.append({"path": js.parent / im["file_name"], "w": im["width"], "h": im["height"],
                          "boxes": anns.get(im["id"], [])})
    return items


def prepare(root: Path, out: Path, copies: int = 1, dedup: bool = True) -> dict:
    items = load_coco(root)
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[group_key(it["path"].stem)].append(it)
    # near-duplicate originals (burst shots), compared on one representative copy per group
    reps = {g: max(v, key=lambda it: upright_score(it["boxes"]))["path"] for g, v in groups.items()}
    if dedup:
        dup = near_duplicate_groups(list(reps.values()))
        merged = {g: dup.get(p.stem, p.stem) for g, p in reps.items()}
        merged = {g: group_key(m) for g, m in merged.items()}
    else:
        merged = {g: g for g in groups}
    if out.exists():
        shutil.rmtree(out)
    stats: dict = defaultdict(int)
    split_of_group = {}
    for g, its in groups.items():
        sp = split_of(f"npds/{merged[g]}")
        split_of_group[g] = sp
        its = sorted(its, key=lambda it: (-upright_score(it["boxes"]), it["path"].name))
        keep = [it for it in its if it["boxes"] and upright_score(it["boxes"]) >= 0.5][:copies]
        for it in keep:
            (out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
            dst = out / "images" / sp / it["path"].name
            shutil.copy2(it["path"], dst)
            lines = []
            for x, y, w, h in it["boxes"]:
                lines.append(f"0 {(x + w / 2) / it['w']:.6f} {(y + h / 2) / it['h']:.6f} "
                             f"{w / it['w']:.6f} {h / it['h']:.6f}")
            (out / "labels" / sp / (it["path"].stem + ".txt")).write_text("\n".join(lines) + "\n")
            stats[f"images_{sp}"] += 1
            stats[f"plates_{sp}"] += len(it["boxes"])
        if not keep:
            stats["groups_without_upright_copy"] += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plate\n")
    split_sets = defaultdict(set)
    for g, sp in split_of_group.items():
        split_sets[merged[g]].add(sp)
    stats.update(source_images=len(items), photos=len(groups), groups=len(split_sets),
                 groups_in_two_splits=sum(len(s) > 1 for s in split_sets.values()))
    return dict(stats)
