import csv
import random

import cv2
import numpy as np
import pytest

from roadwarden.helmet_data import group_key, map_class, prepare, split_of


@pytest.mark.parametrize("name,expected", [
    ("With Helmet", "helmet"), ("helmet", "helmet"), ("Helmet", "helmet"),
    ("Without Helmet", "no_helmet"), ("NoHelmet", "no_helmet"), ("no-helmet", "no_helmet"),
    ("without_helmet", "no_helmet"), ("BikeWithRider", None), ("person", None), ("motorbike", None),
])
def test_class_name_mapping(name, expected):
    assert map_class(name) == expected


def test_roboflow_copies_share_a_group():
    a = group_key("BikesHelmets12_png_jpg.rf.3f2c1a9b8d7e6f5a4b3c2d1e0f9a8b7c")
    b = group_key("BikesHelmets12_png_jpg.rf.0a1b2c3d4e5f60718293a4b5c6d7e8f9")
    assert a == b == "BikesHelmets12_png"


def test_video_frames_grouped_by_regex():
    assert group_key("cam3_frame0012", r"^(.*)_frame\d+$") == group_key("cam3_frame0450", r"^(.*)_frame\d+$")


def test_split_is_stable_and_roughly_80_10_10():
    s = [split_of(f"g{i}") for i in range(5000)]
    assert s == [split_of(f"g{i}") for i in range(5000)]
    assert 0.07 < s.count("test") / 5000 < 0.13 and 0.07 < s.count("val") / 5000 < 0.13


def _head(img, x, y, r, helmet):
    if helmet:
        cv2.circle(img, (x, y), r, (30, 30, 200), -1)
        cv2.rectangle(img, (x - r // 2, y - r // 4), (x + r // 2, y + r // 4), (40, 40, 40), -1)
    else:
        cv2.circle(img, (x, y), r, (120, 160, 220), -1)
        cv2.ellipse(img, (x, y - r // 3), (r, r // 2), 0, 180, 360, (20, 20, 20), -1)


def make_dataset(root, n=30, seed=0):
    rng = random.Random(seed)
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    (root / "data.yaml").write_text("names: ['With Helmet', 'Without Helmet']\n")
    for i in range(n):
        # each photo gets its own coarse random background, so different photos really differ
        bg = np.random.default_rng(seed * 1000 + i).integers(40, 200, (6, 8, 3)).astype(np.uint8)
        img = cv2.resize(bg, (320, 240), interpolation=cv2.INTER_NEAREST)
        lines = []
        for _ in range(2):
            x, y, r, hm = rng.randint(40, 280), rng.randint(40, 200), rng.randint(12, 30), rng.random() < 0.5
            _head(img, x, y, r, hm)
            lines.append(f"{0 if hm else 1} {x / 320} {y / 240} {2 * r / 320} {2 * r / 240}")
        for copy in range(2):  # two augmented copies of each photo, Roboflow-style
            stem = f"photo{i}_jpg.rf.{copy:032x}"
            cv2.imwrite(str(root / "train" / "images" / f"{stem}.jpg"), img)
            (root / "train" / "labels" / f"{stem}.txt").write_text("\n".join(lines))
    return root


def test_prepare_builds_crops_without_leakage(tmp_path):
    src = make_dataset(tmp_path / "raw")
    rep = prepare([{"path": str(src), "name": "synth", "license": "test", "box": "head"}], tmp_path / "out", 64)
    assert rep["crops"] == 30 * 2 * 2
    assert rep["groups"] == 30 and rep["groups_in_two_splits"] == 0
    rows = list(csv.DictReader((tmp_path / "out" / "manifest.csv").open()))
    assert {r["cls"] for r in rows} == {"helmet", "no_helmet"}
    assert all((tmp_path / "out" / r["crop"]).exists() for r in rows)
    assert cv2.imread(str(tmp_path / "out" / rows[0]["crop"])).shape == (64, 64, 3)


def test_jitter_is_seeded_and_bounded():
    from roadwarden.helmet_data import jitter

    b = (100, 100, 140, 140)
    assert jitter(b, "a") == jitter(b, "a") != jitter(b, "b")
    for k in range(200):
        x1, y1, x2, y2 = jitter(b, str(k))
        assert 0.84 * 40 <= x2 - x1 <= 1.36 * 40 and abs((x1 + x2) / 2 - 120) <= 0.16 * 40


def test_near_duplicates_share_a_group(tmp_path):
    from roadwarden.helmet_data import near_duplicate_groups

    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    paths = []
    for name, img in [("a", base), ("b", np.clip(base.astype(int) + 6, 0, 255).astype(np.uint8)),
                      ("c", rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))]:
        p = tmp_path / f"{name}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(p)
    g = near_duplicate_groups(paths)
    assert g["a"] == g["b"] != g["c"]
