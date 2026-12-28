"""Build the head-crop helmet dataset from one or more YOLO-format detection datasets.

    python scripts/prepare_helmet_data.py --out data/helmet_crops \
        --src data/raw/edgevision name=edgevision license="CC BY 4.0" box=head \
        --src data/raw/rf_helmet  name=rf_helmet  license="CC BY 4.0" box=head

Options per --src (after the path): name=, license=, box=head|rider (what the labelled box covers),
group=<regex> (group video frames, e.g. "^(.*)_frame\\d+"), map.<dataset class>=helmet|no_helmet|ignore.
Class names are mapped automatically ("With Helmet" -> helmet, "Without Helmet"/"NoHelmet" -> no_helmet)
unless map.* is given. Writes <out>/{train,val,test}/{helmet,no_helmet}/*.jpg, manifest.csv, sources.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadwarden.helmet_data import prepare  # noqa: E402


def parse_sources(argv):
    srcs, cur = [], None
    for tok in argv:
        if tok == "--src":
            cur = None
            continue
        if cur is None:
            cur = {"path": tok, "name": Path(tok).name, "license": "unknown", "box": "head", "map": None}
            srcs.append(cur)
            continue
        k, _, v = tok.partition("=")
        if k.startswith("map."):
            cur["map"] = cur["map"] or {}
            cur["map"][k[4:]] = None if v == "ignore" else v
        elif k == "group":
            cur["group_regex"] = v
        else:
            cur[k] = v
    return srcs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=128)
    a, rest = ap.parse_known_args()
    srcs = parse_sources(rest)
    if not srcs:
        ap.error("give at least one --src <path> [name=...] [license=...]")
    for s in srcs:
        if s["box"] not in ("head", "rider"):
            ap.error(f"box must be head or rider, got {s['box']}")
    rep = prepare(srcs, Path(a.out), a.size)
    (Path(a.out) / "sources.json").write_text(json.dumps({"sources": srcs, "report": rep}, indent=1))
    print(json.dumps(rep, indent=1))
    if rep["groups_in_two_splits"]:
        print("WARNING: some photos landed in two splits; check group= settings", file=sys.stderr)


if __name__ == "__main__":
    main()
