"""Arithmetic checks on the numbers printed in the manuscript (no model run needed).
Reproduces the recomputations requested by Reviewer 1 and a few more. Run: python tests/verify_manuscript_numbers.py
Writes outputs/verification_report.csv
"""
import pathlib
import numpy as np, pandas as pd
from scipy import stats

R = pathlib.Path(__file__).resolve().parents[1]
df = pd.read_csv(R / "data/manuscript_reported_values.csv").set_index("territory")
VSLY = 135_000
rows = []
def add(check, item, computed, reported, tol, note=""):
    ok = bool(abs(computed - reported) <= tol) if reported == reported else None
    rows.append(dict(check=check, item=item, computed=round(computed, 3), reported=reported, tolerance=tol,
                     status="OK" if ok else ("FLAG" if ok is False else "info"), note=note))

fr = df.loc["France"]
# 1. YLL ratio vs France = (rate x NB+SCB) / (France rate x France NB+SCB)
for t in df.index.drop("France"):
    r = df.loc[t]
    add("ratio_vs_France", t, (r.yll_std_per100k * r.nbscb_pct) / (fr.yll_std_per100k * fr.nbscb_pct), r.ratio, 0.01,
        "Tables 1-2 values")
# 2. Cost = rate/1e5 x population x fraction x VSLY
for t in df.index.drop("France"):
    r = df.loc[t]
    c = r.yll_std_per100k / 1e5 * r.pop_thousand * 1000 * r.nbscb_pct / 100 * VSLY / 1e6
    add("NB+SCB cost (M EUR)", t, c, r.cost_nbscb_Meur, 1.5, "standardised rate x population x fraction x VSLY")
# 2b. Table 1 YLL rate implied by Table 2 (cost and ratio), to locate which input the Antilles rows disagree with
for t in df.index.drop("France"):
    r = df.loc[t]
    imp_cost = r.cost_nbscb_Meur * 1e6 / (VSLY * r.nbscb_pct / 100 * r.pop_thousand * 1000) * 1e5
    imp_ratio = r.ratio * fr.yll_std_per100k * fr.nbscb_pct / r.nbscb_pct
    add("Table 1 YLL rate implied by Table 2 cost", t, imp_cost, r.yll_std_per100k, 25, "per 100,000; compare with Table 1")
    add("Table 1 YLL rate implied by Table 2 ratio", t, imp_ratio, r.yll_std_per100k, 25, "per 100,000; compare with Table 1")
# 3. components
for t in df.index:
    r = df.loc[t]
    add("A+B = NB+SCB", t, r.A_pct + r.B_pct, r.nbscb_pct, 0.11, "rounding tolerance 0.11 pp")
    add("C = 100 - NB+SCB", t, 100 - r.nbscb_pct, r.C_pct, 0.11)
# 4. sums
add("sum of Table 2 NB+SCB costs", "5 territories", df.cost_nbscb_Meur.sum(), 12939, 0.5, "text says 12,939; rows sum to 12,938")
add("sum of Table 3 B costs", "5 territories", df.B_cost_Meur_table3.sum(), 3145, 0.5)
# 5. Table 3 vs Table 2 on a common base, and vs VSLY x B x rate x pop
for t in df.index.drop("France"):
    r = df.loc[t]
    add("B cost implied by Table 2", t, r.cost_nbscb_Meur * r.B_pct / r.nbscb_pct, r.B_cost_Meur_table3, 1.5, "cost x B/(A+B)")
    add("B cost = VSLY x B x rate x pop", t, r.yll_std_per100k / 1e5 * r.pop_thousand * 1000 * r.B_pct / 100 * VSLY / 1e6,
        r.B_cost_Meur_table3, 1.5)
    add("B / poverty (pp per 100 pp)", t, r.B_pct / r.poverty_pct * 100 / 100, np.nan, 0, "compare with Table 3 (~15.3 ... ~33.8)")
    add("implied GDP (bn EUR) from % GDP", t, r.cost_nbscb_Meur / (r.pct_gdp / 100) / 1000, np.nan, 0, "ask: which GDP year?")
# 6. Table S1: linear +/-20% alpha check (A fixed, B scaled)
for t in df.index:
    r = df.loc[t]
    add("S1 alpha x0.8, linear", t, r.nbscb_pct - 0.2 * r.B_pct, r.s1_nbscb_alpha080, 0.1, "A fixed, B scaled")
    add("S1 alpha x1.2, linear", t, r.nbscb_pct + 0.2 * r.B_pct, r.s1_nbscb_alpha120, 0.1)
# 7. chlordecone
for rr in (1.10, 1.83, 3.05):
    paf = 0.9 * (rr - 1) / (1 + 0.9 * (rr - 1))
    add("chlordecone uplift (pp)", f"RR={rr}", paf * 0.28 * 0.168 * 100, {1.10: 1.2, 1.83: 2.0, 3.05: 3.6}[rr], 0.1,
        f"PAF={paf:.3f}; reported range 1.2-3.6 pp")
# 8. Figure 3 regression
x = df.poverty_pct.drop("France"); y = df.nbscb_pct.drop("France")
lr = stats.linregress(x, y)
add("Fig 3 slope (5 territories)", "slope", lr.slope, 0.64, 0.01); add("Fig 3 intercept", "intercept", lr.intercept, 23.5, 0.2)
add("Fig 3 R2 (5 territories)", "R2", lr.rvalue ** 2, 0.954, 0.005, "reported R2 = 0.954")
lr6 = stats.linregress(df.poverty_pct, df.nbscb_pct); add("Fig 3 R2 (6 points)", "R2", lr6.rvalue ** 2, 0.954, 0.005)
for t in ("Martinique", "Guadeloupe"):
    add("Fig 3 residual (obs - fit)", t, df.loc[t].nbscb_pct - (23.5 + 0.64 * df.loc[t].poverty_pct), np.nan, 0, "positive = above the line")
rep = pd.DataFrame(rows); (R / "outputs").mkdir(exist_ok=True)
rep.to_csv(R / "outputs/verification_report.csv", index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 60)
print(rep.to_string(index=False))
print("\nFLAGS:", int((rep.status == "FLAG").sum()), "of", int((rep.status != "info").sum()), "checks")
