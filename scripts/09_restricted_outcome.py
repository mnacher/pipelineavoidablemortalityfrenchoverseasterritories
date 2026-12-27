"""Step 9 - outcome restricted to the OECD/Eurostat avoidable-cause lists, all six territories, by age (v3).

Third-round review: the round-2 check of the avoidable-cause definition used French Guiana only and death counts only.
The raw CepiDc exports contain every heading of the 2012 European shortlist by age class for all territories
(data/cepidc_shortlist_deaths_by_heading.csv, step 00), so the restricted outcome can be computed as YLL, with the same
life-loss definition, standardisation, model and draws as the main analysis.

Mapping: data/french_guiana_deaths_by_shortlist_heading_with_OECD_class.csv gives, for each LEAF heading of the shortlist,
the share of its three-character ICD-10 codes on the OECD/Eurostat preventable or treatable lists (January 2022 version)
('coverage_share') and whether all of them are ('class_' == 'full'). Leaf headings only, so no death is counted twice
(parents such as 2.1, 7.1, 8.3 or 17.1 are not used). COVID-19 is mapped at heading 18 (U07.1, U07.2, U10.9, U12.9; coverage
1/3), the sub-headings 18.1 and 18.2 not being used. Headings outside the twelve study groups (chapters 3, 10, 11, 13, 15,
16) stay out, so that the restricted outcome is a subset of the main outcome.
Two restricted outcomes: R1 whole headings only (headings whose codes are all on the lists); R2 whole headings plus partly
covered headings weighted by their coverage share (an approximation: the codes are assumed to carry deaths in proportion
to their number).
Outputs: outputs/restricted_outcome_rates.csv (rates and weights), outputs/restricted_outcome_results.csv (fractions,
ratios, valuation), outputs/restricted_heading_reconciliation.csv (French Guiana: heading file vs raw export).
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from _common import CFG, DATA, OUT, OVERSEAS, TERRITORIES, bounds, cause_groups, period_table, poverty, settings, simulate, std_yll, summary, weights_from

S, G = settings(), cause_groups()
cg = pd.read_csv(CFG / "cause_groups.csv").set_index("chapter_code").group
m = pd.read_csv(DATA / "french_guiana_deaths_by_shortlist_heading_with_OECD_class.csv")
m["code"] = m.code.astype(str).str.rstrip(".")
m["chapter"] = m.code.str.split(".").str[0].astype(int)
m = m[m.chapter.isin(cg.index)].copy()
m["cause_group"] = m.chapter.map(cg)
m["whole"] = (m.class_ == "full").astype(float)
h = pd.read_csv(DATA / "cepidc_shortlist_deaths_by_heading.csv", dtype={"code": str})
d = h.merge(m[["code", "cause_group", "whole", "coverage_share"]], on="code", how="inner")
assert set(m.code) <= set(h.code), set(m.code) - set(h.code)

# reconciliation for French Guiana: raw export leaf headings vs the heading file used in round 2
fg = d[d.territory == "French Guiana"].groupby("code").deaths.sum()
rec = m.set_index("code")[["cause_group", "deaths"]].rename(columns={"deaths": "heading_file_deaths"}).join(fg.rename("raw_export_deaths"))
rec["difference"] = rec.raw_export_deaths - rec.heading_file_deaths
rec.to_csv(OUT / "restricted_heading_reconciliation.csv")
print("French Guiana, 12 groups: heading file", rec.heading_file_deaths.sum(), "raw export", rec.raw_export_deaths.sum(),
      "; headings differing:", int((rec.difference.abs() > 0).sum()))

chap = pd.read_csv(DATA / "cepidc_chapter_deaths_by_group.csv")
pop = pd.read_csv(DATA / "insee_population_cepidc_classes_2001_2023.csv")
p20 = pd.read_csv(DATA / "insee_population_totals_2001_2023.csv").query("year == 2020").set_index("territory")
outs = {"R0 chapter level (main)": chap}
for name, col in (("R1 whole headings only", "whole"), ("R2 whole + coverage-weighted headings", "coverage_share")):
    x = d.assign(deaths=d.deaths * d[col])
    outs[name] = x.groupby(["territory", "year", "age_class", "cause_group"], as_index=False).deaths.sum()
rates, res = [], []
pov, par = poverty(), bounds()
leaf_total = d.groupby(["territory", "year", "age_class", "cause_group"], as_index=False).deaths.sum()
chk = leaf_total.merge(chap, on=["territory", "year", "age_class", "cause_group"], suffixes=("_leaf", "_chap"))
print("leaf headings vs chapter rows, all territories: max abs difference per cell", (chk.deaths_leaf - chk.deaths_chap).abs().max(),
      "; total", chk.deaths_leaf.sum(), "vs", chk.deaths_chap.sum())
base = None
for name, dd in outs.items():
    tab = period_table(std_yll(dd, pop, "years_lost_to_75"))
    w = weights_from(tab)
    if base is None:
        base = tab.total_12_groups
    for t in TERRITORIES:
        rates.append(dict(outcome=name, territory=t, rate_per100k=tab.loc[t, "total_12_groups"],
                          share_of_main_rate=tab.loc[t, "total_12_groups"] / base[t], **{f"w_{g}": w.loc[t, g] for g in G}))
    sim = simulate({t: w.loc[t].values for t in TERRITORIES}, pov, par, S["n_draws"], S["seed"])
    R = tab.total_12_groups
    for t in TERRITORIES:
        mm, lo, hi = summary(sim[t]["nbscb"])
        r = dict(outcome=name, territory=t, nbscb_pct=100 * mm, lo=100 * lo, hi=100 * hi, A_pct=100 * sim[t]["A"].mean(),
                 B_pct=100 * sim[t]["B"].mean(), rate_per100k=R[t])
        if t != "France":
            rm, rlo, rhi = summary(sim[t]["nbscb"] * R[t] / (sim["France"]["nbscb"] * R["France"]))
            r.update(ratio=rm, ratio_lo=rlo, ratio_hi=rhi, value_nbscb_meur=mm * R[t] / 1e5 * p20.loc[t, "population_0_74"] * S["vsly_eur"] / 1e6)
        res.append(r)
pd.DataFrame(rates).round(4).to_csv(OUT / "restricted_outcome_rates.csv", index=False)
res = pd.DataFrame(res)
res.round(3).to_csv(OUT / "restricted_outcome_results.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(rates)[["outcome", "territory", "rate_per100k", "share_of_main_rate"]].round(3).to_string(index=False))
print(res.round(2).to_string(index=False))
print(res.groupby("outcome").value_nbscb_meur.sum().round(0))
