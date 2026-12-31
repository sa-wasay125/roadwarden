"""Score answers on the test split. Needs only Python.

    python score.py answers/roadwarden.csv

An answer is one row per offence: clip, type, frame, det. `frame` and `det` point at any one box of the offending
vehicle in detections.csv.gz. A second answer for the same vehicle and type is a false alarm, because it would be
a second ticket. Offences marked scored=0 are borderline and count neither for nor against.
"""
import csv
import gzip
import sys
from collections import Counter
from pathlib import Path


def rows(path):
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, newline="")) as f:
        yield from csv.DictReader(f)


def score(answers, split=Path(__file__).parent / "test"):
    truth = {(e["clip"], e["type"], e["object"]): e["scored"] == "1" for e in rows(split / "events.csv")}
    answers = [(a["clip"], a["type"], a["frame"], a["det"]) for a in rows(answers)]
    want = {(c, f, d) for c, _, f, d in answers}
    who = {k: r["object"] for r in rows(split / "identities.csv.gz")
           if (k := (r["clip"], r["frame"], r["det"])) in want}
    n, hit = {}, set()
    for clip, typ, f, d in answers:
        if (clip, f, d) not in who:
            raise SystemExit(f"no such box: clip {clip}, frame {f}, det {d}")
        k, c = (clip, typ, who[clip, f, d]), n.setdefault(typ, Counter())
        if k not in truth or (k in hit and truth[k]):
            c["fp"] += 1
        elif truth[k]:
            c["tp"] += 1
        hit.add(k)
    for k, scored in truth.items():
        if scored and k not in hit:
            n.setdefault(k[1], Counter())["fn"] += 1
    return n


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    n = score(sys.argv[1])
    n["all"] = sum(n.values(), Counter())
    print(f"{'type':<17}{'found':>7}{'missed':>8}{'false':>7}{'F1':>8}")
    for t, c in n.items():
        f1 = 2 * c["tp"] / max(1, 2 * c["tp"] + c["fp"] + c["fn"])
        print(f"{t:<17}{c['tp']:>7}{c['fn']:>8}{c['fp']:>7}{f1:>8.3f}")
