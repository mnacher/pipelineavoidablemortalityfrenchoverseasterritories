"""Step 7 - French Guiana sensitivity to the avoidable-cause definition (reviewer: chapter level vs OECD/Eurostat lists).

French Guiana is the only territory with deaths <75 by CepiDc European-shortlist heading
(data/french_guiana_deaths_by_shortlist_heading_with_OECD_class.csv, with the share of each heading's three-character ICD-10 codes
on the OECD/Eurostat preventable/treatable lists, January 2022 version). For each cause group (chapter) we compute the ratio
  restricted deaths / chapter deaths
under two rules: (a) whole headings only (heading counted if all its codes are on the lists), (b) whole headings + partly covered
headings weighted by the share of their codes on the lists. The French Guiana observed weights are multiplied by the ratio,
re-normalised, and the model is re-run with the main settings (same random stream as the main analysis).
Outputs: outputs/fg_restricted_ratios.csv, outputs/fg_restricted_sensitivity.csv, outputs/fg_crosswalk_by_chapter.csv (v3).
Crosswalk (v3, reviewer round 3): one table, built from the same heading file, gives for every ICD-10 chapter the deaths
<75 counted (i) in all leaf headings, (ii) in the study's chapter-level groups, (iii) in headings wholly on the OECD/Eurostat
lists and (iv) coverage-weighted. Only leaf headings are in the file (no parent totals such as 2.1, 7.1 or 17.1), so no
death is counted twice; the 8.3.1/8.3.2 split is the only assumed split. COVID-19 (chapter 18, U07.1-U12.9) is a group of
its own at chapter level; in the restricted count only U07.1 is on the January 2022 list (coverage 1/3).
Limitation: counts of deaths (all ages <75, whole period), not YLL: the ages of excluded deaths are unknown, so the effect of
the restriction on absolute YLL or on valuations is not estimated.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from _common import CFG, DATA, OUT, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, summary

S, G = settings(), cause_groups()
cg = pd.read_csv(CFG / "cause_groups.csv").set_index("group").loc[G, "chapter_code"]
h = pd.read_csv(DATA / "french_guiana_deaths_by_shortlist_heading_with_OECD_class.csv").dropna(subset=["deaths"])
# v3: counts taken from the raw CepiDc export (step 00) instead of the hand-entered column of the heading file, which differs
# by a few external-cause deaths (see outputs/restricted_heading_reconciliation.csv); the coverage mapping is unchanged.
raw = pd.read_csv(DATA / "cepidc_shortlist_deaths_by_heading.csv", dtype={"code": str}).query("territory == 'French Guiana'")
raw = raw.groupby("code").deaths.sum()
h["deaths"] = h.code.astype(str).str.rstrip(".").map(raw).astype(float)
assert h.deaths.notna().all()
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

# crosswalk by chapter
allc = h.groupby("chapter").agg(deaths_all_headings=("deaths", "sum"), whole=("whole", "sum"), weighted=("weighted", "sum")).reset_index()
allc["in_study_groups"] = allc.chapter.isin(cg.values)
allc["study_group"] = allc.chapter.map({v: k for k, v in cg.items()}).fillna("not in the twelve groups")
tot = pd.DataFrame([dict(chapter="all", deaths_all_headings=allc.deaths_all_headings.sum(), whole=allc.whole.sum(), weighted=allc.weighted.sum(),
                         in_study_groups=None, study_group="all leaf headings"),
                    dict(chapter="12 groups", deaths_all_headings=allc[allc.in_study_groups].deaths_all_headings.sum(),
                         whole=allc[allc.in_study_groups].whole.sum(), weighted=allc[allc.in_study_groups].weighted.sum(),
                         in_study_groups=True, study_group="the twelve study groups")])
cw = pd.concat([allc, tot], ignore_index=True)
cw.round(2).to_csv(OUT / "fg_crosswalk_by_chapter.csv", index=False)
print(cw.round(1).to_string())
chap_file = pd.read_csv(DATA / "cepidc_chapter_deaths_by_group.csv").query("territory == 'French Guiana'").groupby("cause_group").deaths.sum()
print("chapter-level file, 12 groups:", int(chap_file.sum()), "; heading file, 12 groups:", int(rat.chapter_deaths.sum()))
print((rat.set_index("cause_group").chapter_deaths - chap_file.reindex(G)).rename("heading minus chapter file").to_string())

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
