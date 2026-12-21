"""Figure 2: combined decomposition (A, B, C) with 95% simulation intervals on A+B,
five overseas territories plus mainland France. Plots the values of manuscript Table 2
(data/table2_decomposition.csv); it does not recompute the model.
Usage: python scripts/06_figure2_combined.py   -> outputs/fig_decomposition_combined.png
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(root / "data" / "table2_decomposition.csv", encoding="utf-8")))
labels = {"Martinique": "Martinique\n(2001–23)", "Guadeloupe": "Guadeloupe\n(2001–23)", "Reunion": "Réunion\n(2001–23)",
          "French Guiana": "French Guiana\n(2001–23)", "Mayotte": "Mayotte\n(2011–23)",
          "Mainland France (reference)": "Mainland France\n(reference)"}
xs = [0, 1, 2, 3, 4, 5.5]
NAVY, RED, GREY = "#1B3A5C", "#C0392B", "#BDC3C7"
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(figsize=(7.2, 4.4))
w = 0.62
for xi, r in zip(xs, rows):
    A, B, C, ab, lo, hi = (float(r[k]) for k in ("A_NB_pct", "B_SCB_pct", "C_GA_pct", "AplusB_pct", "AplusB_lo95", "AplusB_hi95"))
    ax.bar(xi, A, w, color=NAVY); ax.bar(xi, B, w, bottom=A, color=RED); ax.bar(xi, C, w, bottom=A + B, color=GREY)
    ax.text(xi, A / 2, f"A {A:.1f}", ha="center", va="center", color="white", fontsize=7)
    if B >= 8:
        ax.text(xi, A + B / 2, f"B {B:.1f}", ha="center", va="center", color="white", fontsize=7)
    ax.text(xi, 97.5, f"C {C:.1f}", ha="center", va="center", color="#222222", fontsize=7)
    ax.errorbar(xi + 0.43, ab, yerr=[[ab - lo], [hi - ab]], fmt="o", ms=3, color="black", elinewidth=1.3, capsize=3, capthick=1.3, zorder=5)
    ax.text(xi, hi + 1.5, f"A+B {ab:.1f}\n[{lo:.1f}–{hi:.1f}]", ha="center", va="bottom", fontsize=7, fontweight="bold")
ax.axhline(30.3, color="#333333", ls="--", lw=0.9, zorder=0.5)
ax.axvline(4.75, color="#999999", lw=0.6, ls=":")
ax.set_xticks(xs); ax.set_xticklabels([labels[r["territory"]] for r in rows], fontsize=7)
ax.set_ylabel("Share of avoidable years of life lost (%)")
ax.set_ylim(0, 104); ax.set_xlim(-0.55, 6.05)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(fc=NAVY, label="A  Non-behavioral (NB)"), Patch(fc=RED, label="B  Structurally constrained (SCB)"),
                   Patch(fc=GREY, label="C  Genuinely agentic (GA)"),
                   Line2D([], [], color="black", marker="o", ms=3, lw=1.3, label="A+B with 95% interval"),
                   Line2D([], [], color="#333333", ls="--", lw=0.9, label="Mainland France A+B (30.3)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False, fontsize=7.5)
out = root / "outputs"; out.mkdir(exist_ok=True)
fig.savefig(out / "fig_decomposition_combined.png", dpi=300, bbox_inches="tight")
print("saved", out / "fig_decomposition_combined.png")
