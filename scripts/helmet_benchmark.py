"""Simulated helmet benchmark: how accurate must the helmet classifier be?

    python scripts/helmet_benchmark.py     # writes docs/results/helmet_benchmark.{md,json} + chart

Sweeps the per-frame accuracy of a simulated classifier whose errors are correlated within a
rider (see SimHelmetClassifier) and compares RoadWarden's per-rider sequential test with a naive
rule (any person overlapping a two-wheeler, 3 of the last 5 frames). Held-out seed 2026; the rule
was tuned on seed 1. This tests DECISION LOGIC only: the real classifier is trained and measured
separately (scripts/train_helmet.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadwarden.rules import NoHelmetRule  # noqa: E402
from roadwarden.rules.baseline import NaiveNoHelmet  # noqa: E402
from roadwarden.sim import SimHelmetClassifier, make_helmet_episodes, run_episode, score  # noqa: E402

SEED, N_PER = 2026, 40
ACCS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
SYSTEMS = {"RoadWarden": lambda a: NoHelmetRule(SimHelmetClassifier(a)),
           "Naive baseline": lambda a: NaiveNoHelmet(SimHelmetClassifier(a))}


def main():
    eps = make_helmet_episodes(N_PER, seed=SEED)
    hours = sum(e.duration for e, _ in eps) / 3600
    n_events = sum(len(e.gt) for e, _ in eps)
    results = []
    for acc in ACCS:
        for name, mk in SYSTEMS.items():
            res = [(e, run_episode(e, [mk(acc)], seed=s)) for e, s in eps]
            sc = score(res).get("no_helmet", {"tp": 0, "fp": 0, "fn": n_events, "precision": 1, "recall": 0, "f1": 0})
            fp_by = {}
            for e, pr in res:
                n = sum(1 for p in pr if not any(g[0] == p.type and p.track_id in g[1] for g in e.gt))
                if n:
                    fp_by[e.name] = fp_by.get(e.name, 0) + n
            results.append({"system": name, "acc": acc, **sc, "false_alarms_by_scenario": fp_by})
            print(f"{name:15s} acc={acc:.2f}  P={sc['precision']:.3f} R={sc['recall']:.3f} F1={sc['f1']:.3f} FP={sc['fp']} {fp_by}")
    out = ROOT / "docs" / "results"
    (out / "helmet_benchmark.json").write_text(json.dumps(
        {"seed": SEED, "episodes": len(eps), "violations": n_events, "simulated_hours": hours, "results": results}, indent=1))
    write_md(out / "helmet_benchmark.md", results, len(eps), n_events)
    plot(ROOT / "docs" / "assets" / "helmet_benchmark.png", results)


def write_md(path, results, n_eps, n_ev):
    get = {(r["system"], r["acc"]): r for r in results}
    L = ["# Simulated helmet benchmark: how accurate must the classifier be?\n",
         f"Held-out seed {SEED} · {n_eps} episodes ({n_ev} riders without helmets) · 6 scenarios, 3 of which must "
         "**not** fire: two riders both wearing helmets, a pedestrian without a helmet beside a bike, and a cyclist "
         "without a helmet (no helmet law for bicycles).\n",
         "Classifier errors are **correlated within each rider** (a rider in a dark cap is misread in most frames), "
         "which is how real classifiers fail; independent per-frame noise would make every method look better.\n",
         "| Per-frame classifier accuracy | RoadWarden P / R / F1 | False alarms | Naive P / R / F1 | False alarms |",
         "|---|---|---|---|---|"]
    for a in ACCS:
        r, b = get[("RoadWarden", a)], get[("Naive baseline", a)]
        L.append(f"| {a:.0%} | {r['precision']:.3f} / {r['recall']:.3f} / **{r['f1']:.3f}** | {r['fp']} | "
                 f"{b['precision']:.3f} / {b['recall']:.3f} / {b['f1']:.3f} | {b['fp']} |")
    L += ["", "**Reading it:** the naive rule's false alarms come mostly from people it should never judge "
          "(pedestrians beside a bike, cyclists); RoadWarden checks only riders owned by a motorcycle. RoadWarden never "
          "flagged a pedestrian or a cyclist (its few false alarms in those scenarios are the *helmeted rider* being "
          "misread). Its remaining false alarms are riders the classifier misreads in almost every frame: no decision rule can fix "
          "that, only a better classifier. That sets the training target.",
          "", "Reproduce: `python scripts/helmet_benchmark.py`."]
    path.write_text("\n".join(L) + "\n")


def plot(path, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160)
    colors = {"RoadWarden": "#e5484d", "Naive baseline": "#8b8d98"}
    for name in SYSTEMS:
        rs = [r for r in results if r["system"] == name]
        xs = [r["acc"] * 100 for r in rs]
        axes[0].plot(xs, [r["f1"] for r in rs], marker="o", lw=2.2, color=colors[name], label=name)
        for x, r in zip(xs, rs):
            axes[0].annotate(f"{r['f1']:.2f}", (x, r["f1"]), xytext=(0, 7), textcoords="offset points",
                             ha="center", fontsize=8, color=colors[name])
        axes[1].plot(xs, [r["fp"] for r in rs], marker="o", lw=2.2, color=colors[name], label=name)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("F1")
    axes[1].set_ylabel("false alarms")
    axes[0].set_title("Decision F1", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_title("False alarms (240 episodes)", loc="left", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("per-frame helmet classifier accuracy (%)")
        ax.grid(axis="y", color="#eceef0")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("No-helmet decisions vs. classifier accuracy: held-out simulated benchmark", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main()
