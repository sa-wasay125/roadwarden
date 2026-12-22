"""Generate docs/assets/sprt.png: how SPRT decides vs. fixed 3-of-5 voting.

    python scripts/plot_sprt.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from roadwarden.sprt import SPRT

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "sprt.png"

cases = {
    "Clear violation (conf 0.9)": [(True, 0.9)] * 12,
    "Weak detections (conf 0.4)": [(True, 0.4)] * 12,
    "Detector flicker (on/off)": [(i % 2 == 0, 0.6) for i in range(12)],
}
colors = ["#e5484d", "#f5a524", "#3e63dd"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
ref = SPRT()
for (label, obs), c in zip(cases.items(), colors):
    s = SPRT()
    xs, ys, hit = [0], [0.0], None
    for i, (pos, w) in enumerate(obs, 1):
        before = s.decided
        s.update(pos, w)
        xs.append(i)
        ys.append(s.llr)
        if before != "confirmed" and s.decided == "confirmed":
            hit = (i, s.llr)
        if s.decided == "confirmed":
            break
    ax.plot(xs, ys, marker="o", ms=4, lw=2, color=c, label=label)
    if hit:
        ax.annotate(f"confirmed @ frame {hit[0]}", hit, xytext=(6, 6), textcoords="offset points",
                    color=c, fontsize=9, fontweight="bold")

ax.axhline(ref.upper, color="#11181c", ls="--", lw=1)
ax.text(12.2, ref.upper, "confirm\n(α = 1%)", va="center", fontsize=9)
ax.axhline(ref.lower, color="#889096", ls=":", lw=1)
ax.text(12.2, ref.lower, "no violation\n(floor)", va="center", fontsize=9, color="#687076")
ax.set_xlim(0, 12)
ax.set_xlabel("frames observed")
ax.set_ylabel("evidence (log-likelihood ratio)")
ax.set_title("SPRT decides as fast as the evidence allows; flicker never confirms",
             loc="left", fontsize=12, fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#eceef0")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print(f"wrote {OUT}")
