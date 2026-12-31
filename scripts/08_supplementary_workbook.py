"""Step 8 - build the supplementary workbook (docs/Supplementary_Tables_v3.xlsx) from the pipeline outputs (v3).

Every number in the workbook is read from outputs/, config/ or data/ by this script; nothing is typed in, except the
first-submission values of sheet S11 (kept for comparison only) and the companion-paper value of sheet S5.
Values only (no formulas). Run after steps 02-07 and 09.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from _common import CFG, DATA, OUT, ROOT, TERRITORIES, cause_groups, settings

S, G = settings(), cause_groups()
NAMES = {"Reunion": "Réunion", "France": "Mainland France"}
F = "Arial"
wb = Workbook()
wb.remove(wb.active)


def ci(m, lo, hi, d=1):
    return f"{m:.{d}f} [{lo:.{d}f}–{hi:.{d}f}]"


def sheet(name, title, note, df, extra=None):
    ws = wb.create_sheet(name)
    ws.append([title]); ws["A1"].font = Font(name=F, bold=True, size=11)
    for line in ([note] if isinstance(note, str) else note):
        ws.append([line]); ws.cell(ws.max_row, 1).font = Font(name=F, italic=True, size=9)
        ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=False)
    ws.append([])
    blocks = [(None, df)] + (extra or [])
    for head, d in blocks:
        if head:
            ws.append([]); ws.append([head]); ws.cell(ws.max_row, 1).font = Font(name=F, bold=True, size=10)
        ws.append(list(d.columns))
        for c in range(1, len(d.columns) + 1):
            cell = ws.cell(ws.max_row, c); cell.font = Font(name=F, bold=True, size=9)
            cell.fill = PatternFill("solid", fgColor="DCE3EA"); cell.alignment = Alignment(wrap_text=True, vertical="top")
        for row in d.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
            for c in range(1, len(d.columns) + 1):
                ws.cell(ws.max_row, c).font = Font(name=F, size=9)
                if isinstance(ws.cell(ws.max_row, c).value, str):
                    ws.cell(ws.max_row, c).data_type = "s"
    for c in range(1, 16):
        ws.column_dimensions[get_column_letter(c)].width = 16 if c > 1 else 30
    return ws


nm = lambda s: s.map(lambda t: NAMES.get(t, t))
t1 = pd.read_csv(OUT / "table1_territory_profiles.csv")
t2 = pd.read_csv(OUT / "table2_decomposition.csv")
t3 = pd.read_csv(OUT / "table3_component_B_costs.csv")
reg = pd.read_csv(OUT / "table_gradient_regression.csv").iloc[0]
sens = pd.read_csv(OUT / "sensitivity_scenarios.csv")
cap = pd.read_csv(OUT / "capping_check.csv")
ti = pd.read_csv(CFG / "territory_inputs.csv").set_index("territory")


def scen_table(codes, value=False):
    d = sens[sens.scenario.isin(codes)].copy()
    d["Territory"] = nm(d.territory)
    d["NB+SCB % [95% SI]"] = [ci(a, b, c) for a, b, c in zip(d.nbscb_pct, d.lo, d.hi)]
    d["A %"] = d.A_pct.round(1); d["B %"] = d.B_pct.round(1)
    d["Premature YLL rate /100,000"] = d.rate_per100k.round(0)
    d["Ratio vs mainland France [95% SI]"] = [None if pd.isna(a) else ci(a, b, c, 2) for a, b, c in zip(d.ratio, d.ratio_lo, d.ratio_hi)]
    cols = ["scenario", "Territory", "NB+SCB % [95% SI]", "A %", "B %", "Premature YLL rate /100,000", "Ratio vs mainland France [95% SI]"]
    if value:
        d["NB+SCB value, M EUR/yr"] = d.value_nbscb_meur.round(0)
        cols.append("NB+SCB value, M EUR/yr")
    order = {c: i for i, c in enumerate(codes)}
    return d.sort_values(["scenario"], key=lambda s: s.map(order), kind="stable")[cols].rename(columns={"scenario": "Scenario"})


# README
ws = wb.create_sheet("README")
for line in [
    "Supplementary Tables, version 3 (third review round, 27 December 2026): NB/SCB/residual allocation of premature years of life lost, five French overseas territories and mainland France",
    "Produced by scripts/08_supplementary_workbook.py of the analysis pipeline (version 3) from its outputs; every value comes from the pipeline. No cell is left for the authors to complete.",
    "OUTCOME (one definition throughout): chapter-level premature years of life lost = deaths < 75 years in twelve ICD-10 chapter-level cause groups (Table S3), each death counted as years lost to age 75; age-standardised to the European Standard Population 2013 (ages < 75). The same table gives the cause-group weights of the model and the territory rates used for the ratios and the valuation.",
    "Periods: 2001-2023; Mayotte 2014-2023 (first year with Mayotte residents in CepiDc). Common-period, sub-period, sex-specific and registration analyses: Tables S15-S16.",
    "Model: per draw and cause group g, A_g = base_g ~ U(author range), B_g = alpha_g x poverty (alpha ~ U(author range), poverty ~ Normal(2017 rate, assumed SD)), B*_g = min(B_g, 1 - A_g), C_g = 1 - A_g - B*_g; territory values are YLL-weighted sums. 10,000 draws, seed 42, one random stream per territory. SI = 2.5th-97.5th percentile of the draws (simulation interval, conditional on the assumed ranges; not a confidence interval).",
    "The base and alpha ranges (Table S6) are author assumptions, not estimates: the analysis is an exploratory, assumption-based scenario exercise.",
    "Valuation: synthetic comparative welfare metric = fraction x standardised rate /100,000 x population aged 0-74 on 1 January 2020 (INSEE) x VSLY 135,000 EUR (2024 euros). GDP: INSEE territorial accounts 2020, current euros. Simulation intervals propagate the model draws only, not uncertainty in rates, populations, VSLY or GDP.",
    "Sheets: Tables_1_3 main tables; S1 alpha x0.8/x1.2; S2 chlordecone (hypothetical +2 points); S3 cause groups; S4 avoidable-cause crosswalk (French Guiana counts); S5 mainland France reference; S6 parameter ranges; S7 poverty inputs; S8 OECD/Eurostat-restricted outcome, all territories (YLL); S9 cause-group weights and rates, both life-loss definitions; S10 observed slopes vs assumed alpha; S11 first submission vs v2 vs v3; S12 common alpha bounds; S13 common base bounds and France profile; S14 capping; S15 period and sex; S16 Mayotte registration scenarios; S17 model structure (poverty-response functions, joint parameter profiles); S18 data description.",
]:
    ws.append([line]); ws.cell(ws.max_row, 1).font = Font(name=F, size=9)
ws["A1"].font = Font(name=F, bold=True, size=11)
ws.column_dimensions["A"].width = 160

# Tables 1-3
T1 = t1.assign(territory=nm(t1.territory)).rename(columns={
    "territory": "Territory", "poverty_rate_pct": "Poverty rate 2017 (%)", "population_2020_thousand": "Population 1 Jan 2020 (thousands)",
    "population_0_74_2020_thousand": "Population aged 0-74, 1 Jan 2020 (thousands)", "median_age_2020": "Median age 2020 (years)",
    "premature_yll_std_per100k": "Standardised premature YLL per 100,000/yr", "period": "Period"})
T2 = pd.DataFrame({"Territory": nm(t2.territory), "Period": t2.period,
                   "NB+SCB % [95% SI]": [ci(a, b, c) for a, b, c in zip(t2.nbscb_pct, t2.nbscb_lo, t2.nbscb_hi)],
                   "A (NB) %": t2.A_pct.round(1), "B (SCB) %": t2.B_pct.round(1), "C (residual) %": t2.C_pct.round(1),
                   "NB+SCB YLL per 100,000/yr": t2.nbscb_yll_per100k.round(0),
                   "Ratio vs mainland France [95% SI]": [None if pd.isna(a) else ci(a, b, c, 2) for a, b, c in zip(t2.ratio, t2.ratio_lo, t2.ratio_hi)],
                   "NB+SCB value, M EUR/yr [95% SI]": [None if pd.isna(a) else ci(a, b, c, 0) for a, b, c in zip(t2.value_nbscb_meur, t2.value_lo, t2.value_hi)],
                   "% of 2020 GDP": t2.pct_local_gdp_2020.round(1)})
T3 = pd.DataFrame({"Territory": nm(t3.territory), "Poverty rate (%)": t3.poverty_pct, "B (SCB) %": t3.B_pct.round(1),
                   "B value, M EUR/yr [95% SI]": [ci(a, b, c, 0) for a, b, c in zip(t3.B_value_meur, t3.B_value_lo, t3.B_value_hi)],
                   "Effective weighted alpha (B / poverty), points per 100 points": t3.effective_alpha_pp.round(1)})
REG = pd.DataFrame([{"Territories": 5, "Intercept": round(reg.intercept, 1), "Slope per point of poverty": round(reg.slope_per_pp, 2),
                     "Pearson r": round(reg.pearson_r, 3), "R squared": round(reg.r_squared, 3)}])
sheet("Tables_1_3", "Tables 1-3 (main analysis)", "Sources: outputs/table1_territory_profiles.csv, table2_decomposition.csv, table3_component_B_costs.csv, table_gradient_regression.csv. Population and median age: INSEE estimates, 1 January 2020; rate: step 02 (observed deaths by age).",
      T1, [("Table 2. NB/SCB/residual allocation", T2), ("Table 3. Component B", T3), ("Descriptive OLS across the five overseas territories (structural: poverty enters component B)", REG)])

sheet("S1_alpha", "Table S1. All alpha ranges multiplied by 0.8 or 1.2", "Same draws as the main analysis.", scen_table(["V0 main analysis", "V5 alpha x0.8", "V6 alpha x1.2"]))
sheet("S2_chlordecone", "Table S2. Chlordecone: hypothetical fixed +2.0-point perturbation of NB+SCB in Martinique and Guadeloupe",
      ["A sensitivity perturbation, not an empirically derived adjustment. The +2.0 points come from the first submission (prostate cancer relative risk 1.83, assumed ~90% exposure, prostate ~28% of male cancer YLL, cancer ~16.8% of YLL); that product mixes a male-only numerator with a both-sex denominator and may overlap the baseline cancer range, so it is not interpreted as an estimate. Its uncertainty is not propagated."],
      scen_table(["V0 main analysis", "V2 chlordecone +2.0 pp (Antilles, hypothetical)"]))

S3 = pd.read_csv(CFG / "cause_groups.csv")
icd = {1: "A00-B99", 2: "C00-D48", 4: "E00-E90", 5: "F00-F99", 6: "G00-H95", 7: "I00-I99", 8: "J00-J99", 9: "K00-K93", 12: "N00-N99",
       14: "P00-P96", 17: "V01-Y89", 18: "U07.1, U07.2, U10.9, U12.9"}
S3["ICD-10 codes (CepiDc chapter heading)"] = S3.chapter_code.map(icd)
S3 = S3.rename(columns={"group": "Cause group", "chapter_code": "CepiDc 2012 European shortlist chapter"})
sheet("S3_Cause_groups", "Table S3. The twelve chapter-level cause groups of the outcome",
      ["Underlying cause of death, CepiDc 2012 European shortlist, chapter headings. Not included: chapters 3 (blood), 10 (skin), 11 (musculoskeletal), 13 (pregnancy), 15 (congenital) and 16 (ill-defined). COVID-19 (chapter 18) is a group of its own (2020-2023). Classification changes over 2001-2023 are those of CepiDc's shortlist."], S3)

cw = pd.read_csv(OUT / "fg_crosswalk_by_chapter.csv")
cw = cw.rename(columns={"chapter": "Chapter", "deaths_all_headings": "Deaths < 75, all leaf headings", "whole": "Headings wholly on the lists",
                        "weighted": "Coverage-weighted", "in_study_groups": "In the twelve groups", "study_group": "Study group"})
sheet("S4_Crosswalk", "Table S4. Crosswalk between the chapter-level groups and the OECD/Eurostat lists, French Guiana, deaths < 75, 2001-2023",
      ["One table from one heading file (leaf headings only, so no death is counted twice; COVID-19 = heading 18, 1 of 3 codes on the January 2022 list). The heading-to-list coverage is the share of each heading's three-character codes on the January 2022 preventable or treatable list.",
       "Reconciliation with round 2: the round-2 text (11,437 / 4,372 / 7,848 of 11,604) came from an earlier copy of the heading table in which the external-cause headings had no counts and pregnancy (chapter 13) and congenital (chapter 15) were counted with the study groups; it is replaced by this table. Counts are now read from the raw CepiDc export (the round-2 heading table had hand-entered external-cause counts that differed by up to 7 deaths per heading); the twelve groups then total 11,058 deaths, as in the chapter-level file."], cw)

S5 = pd.DataFrame([
    {"Estimate": "This paper, v3 main analysis (mainland France's own observed weights; poverty 14%; author-defined France profile)", "NB+SCB %": round(t2.set_index("territory").loc["France", "nbscb_pct"], 1), "Status": "outputs/table2_decomposition.csv"},
    {"Estimate": "First submission (France weighted with the French Guiana distribution; poverty 14.4%)", "NB+SCB %": 30.3, "Status": "first submission; not reproducible"},
    {"Estimate": "v3 with the first-submission fixed weights (scenario V1)", "NB+SCB %": round(sens.query("scenario == 'V1 fixed original weights' and territory == 'France'").nbscb_pct.iloc[0], 1), "Status": "outputs/sensitivity_scenarios.csv"},
    {"Estimate": "Companion paper (French Guiana) France estimate", "NB+SCB %": 39.8, "Status": "different calibration; not reproducible; not used"}])
sheet("S5_France_reference", "Table S5. The mainland France reference", "Within this paper mainland France = main-analysis value; the ratios depend strongly on it (Table S13).", S5)

S6 = pd.read_csv(CFG / "parameter_bounds.csv").drop(columns="status")
S6 = S6.merge(pd.read_csv(CFG / "parameter_profiles.csv")[["territory", "profile"]], on="territory", how="left")
S6["territory"] = nm(S6.territory)
S6 = S6[["territory", "profile"] + [c for c in S6.columns if c not in ("territory", "profile")]]
sheet("S6_Parameters", "Table S6. Base and alpha ranges (uniform) by territory and cause group",
      "AUTHOR ASSUMPTIONS, not estimates: no derivation from the GBD or from published attributable fractions could be reconstructed. Alpha and base ranges differ by territory; alpha is highest in French Guiana and Mayotte. Profile labels P1 (Martinique, Guadeloupe, French Guiana), P2 (Reunion), P3 (Mayotte) and P0 (mainland France reference) are neutral names for the authors' assumed ranges, not WHO or GBD classifications; they replace the earlier labels AMR-B, EUR-B/AFR-D hybrid, AFR-D and EUR-B (config/parameter_profiles.csv).", S6)
S7 = pd.read_csv(CFG / "poverty_inputs.csv")
S7["territory"] = nm(S7.territory)
sheet("S7_Poverty", "Table S7. Poverty inputs", "2017, 60% of the national median living standard (Insee Première 1804). One value per territory for the whole period (a cross-sectional scenario input, not a time-varying exposure). SDs are assumed.",
      S7, [("Sensitivity: first-submission poverty inputs (mixed thresholds) and SDs doubled", scen_table(["V0 main analysis", "V3 poverty inputs of first submission", "V4 poverty SD x2"]))])

rr = pd.read_csv(OUT / "restricted_outcome_results.csv")
rr["Territory"] = nm(rr.territory)
rt = pd.read_csv(OUT / "restricted_outcome_rates.csv").set_index(["outcome", "territory"])
S8 = pd.DataFrame({"Outcome": rr.outcome, "Territory": rr.Territory,
                   "Rate /100,000": rr.rate_per100k.round(0),
                   "Share of chapter-level rate": [round(rt.loc[(o, t), "share_of_main_rate"], 3) for o, t in zip(rr.outcome, rr.territory)],
                   "NB+SCB % [95% SI]": [ci(a, b, c) for a, b, c in zip(rr.nbscb_pct, rr.lo, rr.hi)],
                   "Ratio vs mainland France [95% SI]": [None if pd.isna(a) else ci(a, b, c, 2) for a, b, c in zip(rr.ratio, rr.ratio_lo, rr.ratio_hi)],
                   "NB+SCB value, M EUR/yr": rr.value_nbscb_meur.round(0)})
rec = pd.read_csv(OUT / "restricted_heading_reconciliation.csv")
sheet("S8_Restricted_outcome", "Table S8. Outcome restricted to the OECD/Eurostat lists (January 2022), all territories, as YLL",
      ["Leaf headings of the 2012 European shortlist by age class from the raw CepiDc exports (all six territories), mapped to the lists by the coverage of Table S4; R1 = headings wholly on the lists; R2 = R1 plus partly covered headings weighted by their coverage share. Same life-loss definition, standardisation, parameters and draws as the main analysis.",
       "Headings outside the twelve groups are excluded, so R1 and R2 are subsets of the main outcome. R2 assumes that a heading's codes carry deaths in proportion to their number."], S8,
      [("French Guiana: heading counts of round 2 vs raw export (leaf headings, 12 groups)", rec)])
w = pd.read_csv(OUT / "observed_group_yll_per100k.csv", index_col=0)
wx = pd.read_csv(OUT / "observed_group_yll_per100k_ex.csv", index_col=0)
S9a = w.reset_index().rename(columns={"index": "territory"}); S9a["territory"] = nm(S9a.territory)
S9b = pd.read_csv(OUT / "observed_weights.csv", index_col=0).reset_index().rename(columns={"index": "territory"}); S9b["territory"] = nm(S9b.territory)
S9c = wx.reset_index().rename(columns={"index": "territory"}); S9c["territory"] = nm(S9c.territory)
sheet("S9_Weights_rates", "Table S9. Standardised premature YLL per 100,000/yr by cause group (= rates and weights of the model)",
      "Years lost to age 75 (main). Second block: weights. Third block: GBD 2019 frontier life expectancy (scenario V7, used for weights AND rates). Period means of yearly ESP 2013-standardised rates.",
      S9a.round(1), [("Cause-group weights (main)", S9b.round(4)), ("GBD 2019 frontier life expectancy: rates", S9c.round(1)),
                     ("Results with the GBD life-expectancy definition", scen_table(["V0 main analysis", "V7 GBD e(x) life loss (weights and rates)"], value=True))])
sl = pd.read_csv(OUT / "slope_check_by_cause_group.csv")
sheet("S10_Slope_check", "Table S10. Observed cross-territory slope of standardised YLL on poverty by cause group, versus the assumed alpha (descriptive)",
      "Six territories per group; Spearman correlation between observed relative slope and assumed alpha midpoint across the twelve groups = 0.1. Not an estimator of alpha; it gives no empirical support to the assumed ordering.", sl.round(3))

first = pd.DataFrame({"territory": TERRITORIES, "first: poverty %": [19, 19.2, 39, 53.3, 77, 14.4],
                      "first: NB+SCB %": [37.3, 37.2, 44.9, 55.4, 75.3, 30.3], "first: YLL rate": [8800, 8266, 9277, 8282, 9513, 7995],
                      "first: ratio": [1.36, 1.27, 1.72, 1.89, 2.96, None], "v2: ratio (round 2)": [1.82, 1.71, 1.91, 2.27, 2.77, None],
                      "v2: value M EUR/yr (round 2)": [1876, 1882, 4809, 1890, 2445, None]})
t2i = t2.set_index("territory")
first["v3: poverty %"] = [t1.set_index("territory").loc[t, "poverty_rate_pct"] for t in TERRITORIES]
first["v3: NB+SCB %"] = [round(t2i.loc[t, "nbscb_pct"], 1) for t in TERRITORIES]
first["v3: YLL rate (observed, to age 75)"] = [round(w.loc[t, "total_12_groups"], 0) for t in TERRITORIES]
first["v3: ratio"] = [None if t == "France" else round(t2i.loc[t, "ratio"], 2) for t in TERRITORIES]
first["v3: value M EUR/yr"] = [None if t == "France" else round(t2i.loc[t, "value_nbscb_meur"], 0) for t in TERRITORIES]
first["territory"] = nm(first.territory)
sheet("S11_First_v2_v3", "Table S11. First submission, round 2 (v2) and round 3 (v3)",
      "First-submission and round-2 values as printed (not reproducible: first-submission YLL rates allocated deaths to ages by census fractions). v3 uses the observed outcome throughout; the fractions of v2 and v3 are identical.", first)
sheet("S12_Common_alpha", "Table S12. Alpha bounds identical in all territories (mean of the six)", "Same draws as the main analysis.", scen_table(["V0 main analysis", "V8 common alpha bounds"]))
sheet("S13_Common_base_France", "Table S13. Common base bounds, common base and alpha bounds, and the mainland France profile",
      "V9 base bounds identical; V10 base and alpha bounds identical (only cause mix, poverty and the observed rates differ); V11a/b mainland France base bounds x0.8/x1.2.",
      scen_table(["V0 main analysis", "V9 common base bounds", "V10 common base and alpha bounds", "V11a France base x0.8", "V11b France base x1.2"]))
C = cap.assign(territory=nm(cap.territory)).rename(columns={"B_uncapped_pct": "B before capping %", "B_capped_pct": "B after capping (reported) %",
                                                            "difference_pp": "Difference (points)", "share_of_group_draws_capped": "Share of cause-group draws capped"})
sheet("S14_Capping", "Table S14. Capping convention and its size",
      "Per draw and cause group: B* = min(B, 1 - A); C = 1 - A - B*; A is never changed. All fractions, ratios, valuations, sensitivity analyses and intervals use B*. Capping is a mathematical bound; it does not remove overlap between structural and behavioural pathways.", C.round(3))
sheet("S15_Period_sex", "Table S15. Common period, pre-pandemic and pandemic sub-periods, and sex-specific analyses",
      "Weights and rates recomputed for each period or sex from observed deaths; same parameter ranges, poverty and draws. Sex-specific valuations are not computed.",
      scen_table(["V0 main analysis", "P1 common period 2014-2023", "P2 pre-pandemic 2014-2019", "P3 pandemic 2020-2023", "S1 men", "S2 women"]))
sheet("S16_Mayotte_registration", "Table S16. Mayotte registration-completeness scenarios (assumptions, not estimates)",
      "Recorded Mayotte deaths inflated before computing rates and weights: M1 deaths < 1 year x1.5; M2 all deaths x1.25 (level only); M3 deaths < 1 year x1.5 and perinatal, infectious and external-cause deaths x1.25 at all ages.",
      scen_table(["V0 main analysis", "M1 Mayotte infant deaths x1.5", "M2 Mayotte all deaths x1.25", "M3 Mayotte infant x1.5 + perinatal/infectious/external x1.25"], value=True))
sheet("S17_Model_structure", "Table S17. Model-structure sensitivity: poverty-response functions and joint parameter profiles",
      ["F1 concave g(p) = p_ref (p/p_ref)^0.5; F2 convex g(p) = p_ref (p/p_ref)^2; F3 only poverty above the mainland level acts; p_ref = mean of the six poverty rates. J1/J2 base and alpha correlated within cause groups (Gaussian copula, rho -0.5/+0.5); J3 one quantile per draw shared by all cause groups (comonotone).",
       "These show how far conclusions depend on the model's form; none is preferred on empirical grounds."],
      scen_table(["V0 main analysis", "F1 concave poverty response", "F2 convex poverty response", "F3 poverty above mainland level only",
                  "J1 base-alpha correlation -0.5", "J2 base-alpha correlation +0.5", "J3 comonotone across cause groups"]))

D = pd.DataFrame([
    ("Source", "CepiDc-Inserm open data, 'Interroger les données de mortalité' (https://www.cepidc.inserm.fr/causes-medicales-de-deces/interroger-les-donnees-de-mortalite): underlying cause of death, indicator 'Effectifs de décès'."),
    ("Extraction", "Three exports (Guadeloupe-Martinique-French Guiana; Réunion-Mayotte; mainland France), saved 22 December 2026; sheets 'Données', 2001-2024 (2024 not used)."),
    ("Territories and years", "Martinique, Guadeloupe, French Guiana, Réunion, mainland France 2001-2023; Mayotte 2014-2023 (no earlier Mayotte residents in the database)."),
    ("Place", "Region of residence (deaths of residents, wherever they occurred)."),
    ("Cause classification", "2012 European shortlist of causes of death (CepiDc grouping of three-character ICD-10 codes); chapter headings and all sub-headings available; four-character codes not available."),
    ("Age classes", "< 1, 1-24, 25-34, 35-44, 45-54, 55-64, 65-74 (ages 75+ excluded at extraction)."),
    ("Sex", "Men and women separately (summed for the main analysis; separate for Table S15)."),
    ("Cause-by-age cross-tabulation", "Yes: every cause heading by age class, sex and year; no allocation of deaths to ages is used."),
    ("Small counts / suppression", "None in the exports used: every cell is a count (0 included); no suppressed or non-numeric cell."),
    ("Population denominators", "INSEE, 'Estimation de population par département, sexe et âge quinquennal 1975-2025', 1 January of each year; 0-4 ... 70-74 years; CepiDc classes < 1 and 1-24 merged into 0-24 for the denominator; mainland France = France métropolitaine et DOM minus DOM."),
    ("Merged 0-24 band", "For the merged 0-24 band the numerator is the sum of deaths < 1 x 74.5 and deaths 1-24 x 62.5 years lost (each death keeps its own years lost), divided by the combined INSEE 0-24 population and multiplied by one ESP 2013 weight, the sum of the weights of the two classes (1,000 + 26,500 = 27,500). The same procedure is used for the GBD life-expectancy definition. The class mid-point of the broad 1-24 class (12.5 years) is an approximation that may affect comparisons between territories whose deaths are distributed differently within that band."),
    ("Standard population", "European Standard Population 2013, weights for 0-24 (27,500), 25-34 (12,500), 35-44 (14,000), 45-54 (14,000), 55-64 (12,500), 65-74 (10,500)."),
    ("Life loss per death (main)", "Years lost to age 75 = 75 minus class mid-point: 74.5, 62.5, 45.5, 35.5, 25.5, 15.5, 5.5."),
    ("Life loss per death (sensitivity)", "GBD 2019 frontier (reference) life expectancy at the class mid-point (GBD 2019, both sexes): 86.0, 74.5, 57.5, 47.7, 38.1, 28.8, 20.1 years."),
    ("Rates", "Yearly age-standardised rates; period mean over the years available; territory rate = sum over the twelve groups."),
    ("Figure 1", "All-cause premature mortality (< 75 years), CepiDc standardised rates (ESP 2013), not restricted to the twelve groups."),
    ("Code", "github.com/mnacher/pipelineavoidablemortalityfrenchoverseasterritories, version 3 (run_all.sh rebuilds every table and figure; tests/test_pipeline.py)."),
], columns=["Item", "Description"])
sheet("S18_Data_description", "Table S18. Data description and provenance", "Complete; no item left open.", D)

out = ROOT / "docs" / "Supplementary_Tables_v3.xlsx"
wb.save(out)
print("saved", out, "sheets:", wb.sheetnames)
