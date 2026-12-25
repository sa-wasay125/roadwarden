"""Simulated benchmark: RoadWarden rules vs. naive baseline under increasing detector noise.

    python scripts/sim_benchmark.py            # writes docs/results/sim_benchmark.{md,json} + chart

Held-out: rules were tuned on simulator seeds 1, 7 and 11; this uses seed 2026.
This measures DECISION LOGIC only (detections are simulated). Real-video
accuracy, which includes the detector, is measured separately on Day 12.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadwarden.rules import default_rules  # noqa: E402
from roadwarden.rules.baseline import baseline_rules  # noqa: E402
from roadwarden.sim import make_episodes, run_episode, score, sim_scene  # noqa: E402

SEED = 2026
N_PER = 30  # episodes per scenario type (10 types -> 300 episodes per setting)
SIGMAS = [2.0, 3.0, 5.0, 8.0]  # box-corner jitter, px at 1280x720
DROPOUTS = [0.05, 0.15]
TYPES = ["red_light", "wrong_way", "triple_riding", "illegal_parking"]
SYSTEMS = {"RoadWarden": lambda: default_rules(sim_scene()), "Naive baseline": baseline_rules}


def micro(sc: dict) -> dict:
    tp = sum(v["tp"] for v in sc.values())
    fp = sum(v["fp"] for v in sc.values())
    fn = sum(v["fn"] for v in sc.values())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0}


def main():
    eps = make_episodes(N_PER, seed=SEED)
    sim_seconds = sum(e.duration for e, _ in eps)
    results = []
    t0 = time.time()
    for dropout in DROPOUTS:
        for sigma in SIGMAS:
            for name, mk in SYSTEMS.items():
                res = [(ep, run_episode(ep, mk(), seed=s, sigma=sigma, dropout=dropout)) for ep, s in eps]
                sc = score(res)
                results.append({"system": name, "sigma": sigma, "dropout": dropout,
                                "per_type": sc, "micro": micro(sc),
                                "false_alarms_per_hour": micro(sc)["fp"] / (sim_seconds / 3600)})
                m = results[-1]["micro"]
                print(f"{name:15s} sigma={sigma:3.0f} drop={dropout:.2f}  P={m['precision']:.3f} "
                      f"R={m['recall']:.3f} F1={m['f1']:.3f}  FP={m['fp']}")
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim_benchmark.json").write_text(json.dumps(
        {"seed": SEED, "episodes": len(eps), "simulated_hours": sim_seconds / 3600, "results": results},
        indent=1))
    write_markdown(out / "sim_benchmark.md", results, len(eps), sim_seconds)
    plot(out.parent / "assets" / "sim_benchmark.png", results)
    print(f"done in {time.time() - t0:.0f}s")


def write_markdown(path, results, n_eps, sim_s):
    L = [f"# Simulated benchmark: decision logic under detector noise\n",
         f"Held-out seed {SEED} · {n_eps} episodes per setting ({sim_s / 3600:.1f} simulated hours) · "
         f"10 scenario types incl. 6 *should-not-fire* cases. Detections are simulated, so this isolates "
         f"rule logic; it does not measure the detector.\n",
         "## Headline (σ = 3 px jitter, 5% missed detections)\n",
         "| Violation | RoadWarden F1 | Baseline F1 | RoadWarden FP | Baseline FP |", "|---|---|---|---|---|"]
    get = {(r["system"], r["sigma"], r["dropout"]): r for r in results}
    a, b = get[("RoadWarden", 3.0, 0.05)], get[("Naive baseline", 3.0, 0.05)]
    for t in TYPES:
        pa, pb = a["per_type"].get(t, {}), b["per_type"].get(t, {})
        L.append(f"| {t} | **{pa.get('f1', 0):.3f}** | {pb.get('f1', 0):.3f} | {pa.get('fp', 0)} | {pb.get('fp', 0)} |")
    L.append(f"| **all (micro)** | **{a['micro']['f1']:.3f}** | {b['micro']['f1']:.3f} | "
             f"{a['micro']['fp']} | {b['micro']['fp']} |\n")
    L += ["## Robustness sweep (micro-averaged over all violation types)\n",
          "| Jitter σ (px) | Missed dets | RoadWarden P / R / F1 | Baseline P / R / F1 | False alarms / hour (ours vs baseline) |",
          "|---|---|---|---|---|"]
    for d in DROPOUTS:
        for s in SIGMAS:
            a, b = get[("RoadWarden", s, d)], get[("Naive baseline", s, d)]
            fa = lambda r: f"{r['micro']['precision']:.3f} / {r['micro']['recall']:.3f} / **{r['micro']['f1']:.3f}**"
            L.append(f"| {s:.0f} | {d:.0%} | {fa(a)} | {fa(b).replace('**', '')} | "
                     f"{a['false_alarms_per_hour']:.1f} vs {b['false_alarms_per_hour']:.1f} |")
    L += ["", "Baseline = raw boxes, no hysteresis, 3-of-5 frame voting, no grace period, no rider "
          "ownership, no ID hand-over; same motion thresholds as RoadWarden. Reproduce: "
          "`python scripts/sim_benchmark.py`."]
    path.write_text("\n".join(L) + "\n")


def plot(path, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160, sharey=True)
    colors = {"RoadWarden": "#e5484d", "Naive baseline": "#8b8d98"}
    for ax, d in zip(axes, DROPOUTS):
        for name in SYSTEMS:
            pts = [(r["sigma"], r["micro"]["f1"]) for r in results if r["system"] == name and r["dropout"] == d]
            ax.plot(*zip(*pts), marker="o", lw=2.2, color=colors[name], label=name)
            for x, y in pts:
                ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                            fontsize=8, color=colors[name])
        ax.set_title(f"{d:.0%} missed detections", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("box jitter σ (px)")
        ax.set_xticks(SIGMAS)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color="#eceef0")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("F1 (all violation types)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Decision logic under detector noise: held-out simulated benchmark", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main()
