"""Step 7 - French Guiana sensitivity to the avoidable-cause definition (reviewer: chapter level vs OECD/Eurostat lists).

French Guiana is the only territory with deaths <75 by CepiDc European-shortlist heading
(data/french_guiana_deaths_by_shortlist_heading_with_OECD_class.csv, with the share of each heading's three-character ICD-10 codes
on the OECD/Eurostat preventable/treatable lists, January 2022 version). For each cause group (chapter) we compute the ratio
  restricted deaths / chapter deaths
under two rules: (a) whole headings only (heading counted if all its codes are on the lists), (b) whole headings + partly covered
headings weighted by the share of their codes on the lists. The French Guiana observed weights are multiplied by the ratio,
re-normalised, and the model is re-run with the main settings (same random stream as the main analysis).
Outputs: outputs/fg_restricted_ratios.csv, outputs/fg_restricted_sensitivity.csv.
Limitation: counts of deaths (all ages <75, whole period), not YLL; four-character codes were not available.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from _common import CFG, DATA, OUT, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, summary

S, G = settings(), cause_groups()
cg = pd.read_csv(CFG / "cause_groups.csv").set_index("group").loc[G, "chapter_code"]
h = pd.read_csv(DATA / "french_guiana_deaths_by_shortlist_heading_with_OECD_class.csv").dropna(subset=["deaths"])
h["chapter"] = h.code.astype(str).str.split(".").str[0].astype(int)
h["whole"] = np.where(h.class_ == "full", h.deaths, 0.0)
h["weighted"] = h.deaths * h.coverage_share
rat = []
for g in G:
    d = h[h.chapter == cg[g]]
    rat.append(dict(cause_group=g, chapter_deaths=d.deaths.sum(), whole_headings_deaths=d.whole.sum(), coverage_weighted_deaths=d.weighted.sum()))
rat = pd.DataFrame(rat)
rat["ratio_whole"] = rat.whole_headings_deaths / rat.chapter_deaths
rat["ratio_weighted"] = rat.coverage_weighted_deaths / rat.chapter_deaths
rat.round(4).to_csv(OUT / "fg_restricted_ratios.csv", index=False)
print(rat.round(3).to_string())

w = pd.read_csv(OUT / "observed_weights.csv", index_col=0).loc[TERRITORIES, G]
pov, par = poverty(), bounds()
rows = []
for name, col in [("chapter level (main analysis)", None), ("whole + coverage-weighted headings", "ratio_weighted"), ("whole headings only", "ratio_whole")]:
    W = {t: w.loc[t].values for t in TERRITORIES}
    if col:
        v = w.loc["French Guiana"].values * rat[col].values
        W["French Guiana"] = v / v.sum()
    sim = simulate(W, pov, par, S["n_draws"], S["seed"])
    m, lo, hi = summary(sim["French Guiana"]["nbscb"])
    rows.append(dict(definition=name, nbscb_pct=100 * m, lo=100 * lo, hi=100 * hi))
out = pd.DataFrame(rows).round(2)
out.to_csv(OUT / "fg_restricted_sensitivity.csv", index=False)
print(out.to_string())
