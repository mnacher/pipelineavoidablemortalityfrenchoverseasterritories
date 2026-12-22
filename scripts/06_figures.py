"""Step 6 - figures from the outputs of steps 3-4.
Figure 2: decomposition (A, B, C) with 95% simulation intervals on A+B, five overseas territories and mainland France.
Figure 3: poverty rate vs NB+SCB fraction; OLS line fitted to the five overseas territories (descriptive, structural).
Outputs: outputs/fig2_decomposition.png, outputs/fig3_poverty_gradient.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import OUT, OVERSEAS, poverty

NAVY, RED, GREY = "#1B3A5C", "#C0392B", "#BDC3C7"
LABEL = {"Martinique": "Martinique", "Guadeloupe": "Guadeloupe", "Reunion": "Réunion", "French Guiana": "French\nGuiana",
         "Mayotte": "Mayotte", "France": "Mainland\nFrance"}


def fig2():
    t = pd.read_csv(OUT / "table2_decomposition.csv")
    fr = float(t.loc[t.territory == "France", "nbscb_pct"].iloc[0])
    xs = [0, 1, 2, 3, 4, 5.5]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for xi, r in zip(xs, t.itertuples()):
        ax.bar(xi, r.A_pct, 0.62, color=NAVY); ax.bar(xi, r.B_pct, 0.62, bottom=r.A_pct, color=RED)
        ax.bar(xi, r.C_pct, 0.62, bottom=r.A_pct + r.B_pct, color=GREY)
        ax.text(xi, r.A_pct / 2, f"A {r.A_pct:.1f}", ha="center", va="center", color="white", fontsize=7)
        if r.B_pct >= 6:
            ax.text(xi, r.A_pct + r.B_pct / 2, f"B {r.B_pct:.1f}", ha="center", va="center", color="white", fontsize=7)
        ax.text(xi, 97.5, f"C {r.C_pct:.1f}", ha="center", va="center", fontsize=7)
        ax.errorbar(xi + 0.43, r.nbscb_pct, yerr=[[r.nbscb_pct - r.nbscb_lo], [r.nbscb_hi - r.nbscb_pct]], fmt="o", ms=3,
                    color="black", elinewidth=1.3, capsize=3, zorder=5)
        ax.text(xi, r.nbscb_hi + 1.5, f"A+B {r.nbscb_pct:.1f}\n[{r.nbscb_lo:.1f}–{r.nbscb_hi:.1f}]", ha="center", va="bottom",
                fontsize=7, fontweight="bold")
    ax.axhline(fr, color="#333333", ls="--", lw=0.9, zorder=0.5)
    ax.axvline(4.75, color="#999999", lw=0.6, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[x] + ("\n(2014–23)" if x == "Mayotte" else "\n(2001–23)" if x != "France" else "") for x in t.territory], fontsize=7)
    ax.set_ylabel("Share of avoidable years of life lost (%)"); ax.set_ylim(0, 104); ax.set_xlim(-0.55, 6.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(fc=NAVY, label="A  Non-behavioral (NB)"), Patch(fc=RED, label="B  Structurally constrained (SCB)"),
                       Patch(fc=GREY, label="C  Genuinely agentic residual (GA)"),
                       Line2D([], [], color="black", marker="o", ms=3, lw=1.3, label="A+B with 95% simulation interval"),
                       Line2D([], [], color="#333333", ls="--", lw=0.9, label=f"Mainland France A+B ({fr:.1f})")],
              loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=3, frameon=False, fontsize=7.5)
    return fig


def fig3():
    t = pd.read_csv(OUT / "table2_decomposition.csv").set_index("territory")
    pov = poverty()["poverty_rate"] * 100
    x = pov.loc[OVERSEAS].values; y = t.loc[OVERSEAS, "nbscb_pct"].values
    b, a = np.polyfit(x, y, 1); r2 = np.corrcoef(x, y)[0, 1] ** 2
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    xx = np.linspace(10, 82, 50)
    ax.plot(xx, a + b * xx, ls="--", color="#555555", lw=1, label=f"OLS, five overseas territories\nNB+SCB = {a:.1f} + {b:.2f} × poverty,  R² = {r2:.2f}")
    for k in OVERSEAS + ["France"]:
        lo, hi, m = t.loc[k, "nbscb_lo"], t.loc[k, "nbscb_hi"], t.loc[k, "nbscb_pct"]
        ax.errorbar(pov[k], m, yerr=[[m - lo], [hi - m]], fmt="s" if k == "France" else "o", color=NAVY, ms=5, capsize=2.5, elinewidth=1)
        off = {"Martinique": (-6, 9), "Guadeloupe": (6, -36), "Reunion": (7, -3), "France": (6, 5), "French Guiana": (-8, 5)}.get(k, (6, 4))
        ax.annotate(LABEL[k].replace("\n", " "), (pov[k], m), textcoords="offset points", xytext=off, fontsize=7,
                    ha="right" if k in ("Martinique", "French Guiana") else "left")
    ax.set_xlabel("Monetary poverty rate, national threshold, 2017 (%)"); ax.set_ylabel("NB+SCB share of avoidable YLL (%)")
    ax.set_xlim(8, 85); ax.set_ylim(20, 75)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    return fig


if __name__ == "__main__":
    for name, f in (("fig2_decomposition.png", fig2()), ("fig3_poverty_gradient.png", fig3())):
        f.savefig(OUT / name, dpi=300, bbox_inches="tight"); plt.close(f)
        print("saved", OUT / name)
