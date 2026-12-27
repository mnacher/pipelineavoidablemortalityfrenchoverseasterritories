"""Step 6 - figures from the outputs of step 3 (v3).
Figure 2: modelled allocation (A, B, C) of premature YLL with 95% simulation intervals on A+B, five overseas territories and
          mainland France (page width, 7.2 in).
Figure 3: poverty rate vs modelled NB+SCB share; OLS line fitted to the five overseas territories (descriptive; structural,
          because poverty enters component B directly) (one column, 3.5 in).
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

NAVY, RED, GREY = "#1B3A5C", "#B03A2E", "#C9CED3"
LABEL = {"Martinique": "Martinique", "Guadeloupe": "Guadeloupe", "Reunion": "Réunion", "French Guiana": "French\nGuiana",
         "Mayotte": "Mayotte", "France": "Mainland\nFrance"}
STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42}


def fig2(t=None):
    plt.rcParams.update(STYLE)
    t = pd.read_csv(OUT / "table2_decomposition.csv") if t is None else t
    fr = float(t.loc[t.territory == "France", "nbscb_pct"].iloc[0])
    xs = [0, 1, 2, 3, 4, 5.5]
    fig, ax = plt.subplots(figsize=(7.08, 4.0), layout="constrained")
    for xi, r in zip(xs, t.itertuples()):
        ax.bar(xi, r.A_pct, 0.62, color=NAVY, edgecolor="white", linewidth=0.5)
        ax.bar(xi, r.B_pct, 0.62, bottom=r.A_pct, color=RED, edgecolor="white", linewidth=0.5, hatch="///")
        ax.bar(xi, r.C_pct, 0.62, bottom=r.A_pct + r.B_pct, color=GREY, edgecolor="white", linewidth=0.5)
        ax.text(xi, r.A_pct / 2, f"A {r.A_pct:.1f}", ha="center", va="center", color="white", fontsize=7)
        if r.B_pct >= 6:
            ax.text(xi, r.A_pct + r.B_pct / 2, f"B {r.B_pct:.1f}", ha="center", va="center", color="white", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc=RED, ec="none"))
        ax.text(xi, 96, f"C {r.C_pct:.1f}", ha="center", va="center", fontsize=7)
        ax.errorbar(xi + 0.43, r.nbscb_pct, yerr=[[r.nbscb_pct - r.nbscb_lo], [r.nbscb_hi - r.nbscb_pct]], fmt="o", ms=3,
                    color="black", elinewidth=1.2, capsize=2.5, zorder=5)
        ax.text(xi, r.nbscb_hi + 1.5, f"A+B {r.nbscb_pct:.1f}\n[{r.nbscb_lo:.1f}–{r.nbscb_hi:.1f}]", ha="center", va="bottom",
                fontsize=7, fontweight="bold", bbox=dict(boxstyle="round,pad=0.1", fc=GREY, ec="none"))
    ax.axhline(fr, color="#333333", ls="--", lw=0.8, zorder=0.5)
    ax.axvline(4.75, color="#999999", lw=0.6, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[x] + "\n(" + p.replace("-20", "–") + ")" for x, p in zip(t.territory, t.period)])
    ax.set_ylabel("Share of premature YLL, 12 cause groups (%)")
    ax.set_ylim(0, 100); ax.set_xlim(-0.55, 6.05)
    fig.legend(handles=[Patch(fc=NAVY, label="A  Non-behavioral (NB)"),
                        Patch(fc=RED, hatch="///", ec="white", label="B  Structurally constrained behavior (SCB)"),
                        Patch(fc=GREY, label="C  Residual, not allocated by the model"),
                        Line2D([], [], color="black", marker="o", ms=3, lw=1.2, label="A+B, mean and 95% simulation interval"),
                        Line2D([], [], color="#333333", ls="--", lw=0.8, label=f"Mainland France A+B ({fr:.1f}%)")],
               loc="outside lower center", ncols=3)
    return fig


def fig3(t=None):
    plt.rcParams.update(STYLE)
    t = (pd.read_csv(OUT / "table2_decomposition.csv") if t is None else t).set_index("territory")
    pov = poverty()["poverty_rate"] * 100
    x = pov.loc[OVERSEAS].values; y = t.loc[OVERSEAS, "nbscb_pct"].values
    b, a = np.polyfit(x, y, 1); r2 = np.corrcoef(x, y)[0, 1] ** 2
    fig, ax = plt.subplots(figsize=(3.38, 3.3), layout="constrained")
    xx = np.linspace(28, 82, 50)
    ax.plot(xx, a + b * xx, ls="--", color="#555555", lw=0.9)
    ax.grid(True, color="#EEEEEE", lw=0.5, zorder=0)
    for k in OVERSEAS + ["France"]:
        lo, hi, m = t.loc[k, "nbscb_lo"], t.loc[k, "nbscb_hi"], t.loc[k, "nbscb_pct"]
        ax.errorbar(pov[k], m, yerr=[[m - lo], [hi - m]], fmt="s" if k == "France" else "o", color=NAVY,
                    mfc="white" if k == "France" else NAVY, ms=4.5, capsize=2, elinewidth=0.9, zorder=3)
        if k == "Guadeloupe":
            continue                                   # labelled together with Martinique (33% vs 34% poverty)
        off = {"Martinique": (-6, 4), "Reunion": (6, -14), "France": (6, 4), "French Guiana": (-6, 8), "Mayotte": (-6, 8)}[k]
        lab = "Martinique,\nGuadeloupe" if k == "Martinique" else LABEL[k].replace("\n", " ")
        ax.annotate(lab, (pov[k], m), textcoords="offset points", xytext=off, fontsize=7,
                    ha="right" if k in ("Martinique", "French Guiana", "Mayotte") else "left")
    ax.text(0.97, 0.04, f"OLS, five overseas territories:\nNB+SCB = {a:.1f} + {b:.2f} × poverty\nR² = {r2:.2f} (descriptive)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    ax.set_xlabel("Monetary poverty rate, 2017 (%)")
    ax.set_ylabel("Modelled NB+SCB share of premature YLL (%)")
    ax.set_xlim(8, 85); ax.set_ylim(15, 75)
    return fig


if __name__ == "__main__":
    for name, f in (("fig2_decomposition.png", fig2()), ("fig3_poverty_gradient.png", fig3())):
        f.savefig(OUT / name); plt.close(f)
        print("saved", OUT / name)
