"""Speed-estimation benchmark on a simulated perspective highway.

    python scripts/speed_benchmark.py     # writes docs/results/speed_benchmark.{md,json} + chart

Each car gets a random true speed (20-120 km/h) and lane, and EACH episode uses a
fresh calibration clicked with 2 px error (as if a different operator calibrated
a different camera). Box jitter 3 px, 5% missed detections. Held-out seed.
Limit 50 km/h + 5 km/h tolerance -> flag only if the 95% lower bound exceeds 55.
"""
from __future__ import annotations

import json
import random
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadwarden.rules import OverspeedRule  # noqa: E402
from roadwarden.sim import SPEED_LIMIT, SPEED_TOL, run_episode, speed_episode, speed_scene  # noqa: E402

SEED, N, CLICK_PX = 2026, 400, 2.0


def main():
    rng = random.Random(SEED)
    rows = []
    for _ in range(N):
        true = rng.uniform(20, 120)
        ep = speed_episode(rng, true)
        rule = OverspeedRule()
        preds = run_episode(ep, [rule], seed=rng.randrange(1 << 30), scene=speed_scene(CLICK_PX, rng))
        e = rule.speeds.get(1)
        if e is None:
            continue
        rows.append({"true": true, "est": e["kmh"], "lo": e["ci95"][0], "hi": e["ci95"][1],
                     "flagged": bool(preds)})
    thr = SPEED_LIMIT + SPEED_TOL
    err = [r["est"] - r["true"] for r in rows]
    within = [abs(r["est"] - r["true"]) <= (3.0 if r["true"] <= 100 else 0.03 * r["true"]) for r in rows]
    legal = [r for r in rows if r["true"] <= SPEED_LIMIT]
    clear = [r for r in rows if r["true"] >= thr + 10]
    m = {
        "n": len(rows), "mae_kmh": stats.mean(map(abs, err)), "bias_kmh": stats.mean(err),
        "rmse_kmh": stats.mean(e * e for e in err) ** 0.5,
        "within_3kmh_or_3pct": sum(within) / len(rows),
        "ci95_coverage": sum(r["lo"] <= r["true"] <= r["hi"] for r in rows) / len(rows),
        "legal_cars": len(legal), "legal_flagged": sum(r["flagged"] for r in legal),
        "clear_speeders": len(clear), "clear_speeders_flagged": sum(r["flagged"] for r in clear),
        "below_threshold_flagged": sum(r["flagged"] for r in rows if r["true"] <= thr),
    }
    for k, v in m.items():
        print(f"{k:26s} {v:.4f}" if isinstance(v, float) else f"{k:26s} {v}")
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed_benchmark.json").write_text(json.dumps({"seed": SEED, "click_px": CLICK_PX, "metrics": m,
                                                          "rows": rows}, indent=1))
    bands = [(20, 50), (50, 55), (55, 65), (65, 90), (90, 120)]
    L = ["# Speed benchmark (simulated perspective highway)\n",
         f"{len(rows)} cars · true speed 20–120 km/h · fresh calibration per car with {CLICK_PX:g} px click error · "
         f"3 px box jitter · 5% missed detections · held-out seed {SEED}. Limit {SPEED_LIMIT:g} km/h + "
         f"{SPEED_TOL:g} km/h tolerance; a car is flagged only if its **95% lower bound** exceeds "
         f"{thr:g} km/h.\n",
         "| Metric | Value |", "|---|---|",
         f"| Mean absolute error | **{m['mae_kmh']:.2f} km/h** |",
         f"| Bias | {m['bias_kmh']:+.2f} km/h |",
         f"| RMSE | {m['rmse_kmh']:.2f} km/h |",
         f"| Within ±3 km/h (≤100) / ±3% (>100) | **{m['within_3kmh_or_3pct']:.1%}** |",
         f"| 95% CI actually contains the true speed | **{m['ci95_coverage']:.1%}** (target 95%) |",
         f"| Cars at or under the limit that were flagged | **{m['legal_flagged']} / {m['legal_cars']}** |",
         f"| Cars at or under limit + tolerance that were flagged | **{m['below_threshold_flagged']}** |",
         f"| Clear speeders (≥ {thr + 10:g} km/h) flagged | **{m['clear_speeders_flagged']} / {m['clear_speeders']}** |",
         "", "## By speed band\n", "| True speed (km/h) | Cars | MAE (km/h) | Flagged |", "|---|---|---|---|"]
    for a, b in bands:
        rs = [r for r in rows if a <= r["true"] < b]
        if rs:
            L.append(f"| {a}–{b} | {len(rs)} | {stats.mean(abs(r['est'] - r['true']) for r in rs):.2f} | "
                     f"{sum(r['flagged'] for r in rs)} / {len(rs)} ({sum(r['flagged'] for r in rs) / len(rs):.0%}) |")
    L += ["", "Cars just over the tolerance (55–65 km/h) are flagged only when the measurement is precise enough "
          "to be sure: the benefit of the doubt goes to the driver. Reproduce: `python scripts/speed_benchmark.py`."]
    (out / "speed_benchmark.md").write_text("\n".join(L) + "\n")
    plot(ROOT / "docs" / "assets" / "speed_benchmark.png", rows, thr)


def plot(path, rows, thr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    rows = sorted(rows, key=lambda r: r["true"])
    tr = np.array([r["true"] for r in rows])
    es = np.array([r["est"] for r in rows])
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    fl = np.array([r["flagged"] for r in rows])
    a1.errorbar(tr, es, yerr=[es - lo, hi - es], fmt="none", ecolor="#c1c8cd", elinewidth=0.8, zorder=1)
    a1.scatter(tr[~fl], es[~fl], s=9, color="#3e63dd", label="not flagged", zorder=2)
    a1.scatter(tr[fl], es[fl], s=9, color="#e5484d", label="flagged", zorder=3)
    a1.plot([20, 120], [20, 120], color="#11181c", lw=0.8, ls="--")
    a1.axvline(thr, color="#889096", lw=0.8, ls=":")
    a1.set_xlabel("true speed (km/h)")
    a1.set_ylabel("measured speed with 95% CI (km/h)")
    a1.set_title("Measured vs. true speed", loc="left", fontweight="bold", fontsize=11)
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    edges = np.arange(20, 125, 5)
    centers, rate = [], []
    for a, b in zip(edges, edges[1:]):
        sel = (tr >= a) & (tr < b)
        if sel.any():
            centers.append((a + b) / 2)
            rate.append(fl[sel].mean())
    a2.step(centers, rate, where="mid", color="#e5484d", lw=2.2)
    a2.axvline(thr, color="#889096", lw=0.8, ls=":")
    a2.axvspan(20, 50, color="#3e63dd", alpha=0.06)
    a2.text(thr + 1, 0.05, f"limit + tolerance\n= {thr:g} km/h", fontsize=8, color="#687076")
    a2.text(22, 0.9, "legal:\nnever flagged", fontsize=8, color="#3e63dd")
    a2.set_ylim(-0.03, 1.05)
    a2.set_xlabel("true speed (km/h)")
    a2.set_ylabel("share of cars flagged")
    a2.set_title("Who gets flagged", loc="left", fontweight="bold", fontsize=11)
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color="#eceef0", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main()
