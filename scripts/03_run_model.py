"""Step 3 - main analysis: NB / SCB / residual allocation, ratios vs mainland France, comparative valuation, poverty gradient.

Inputs  : config/*.csv, config/settings.json, outputs/observed_weights.csv and observed_group_yll_per100k.csv (step 2),
          data/insee_population_totals_2001_2023.csv (step 1)
Outcome : chapter-level premature YLL (deaths < 75, twelve cause groups), years lost to age 75, ESP 2013 (step 2). The
          cause-group weights and the territory rate R_t come from the same table, so fractions and rates match.
Ratio   : per draw, (NB+SCB_t x R_t) / (NB+SCB_France x R_France); France is the same draw for all territories.
Value   : synthetic comparative welfare metric, not an estimate of actual YLL, productivity loss or achievable savings:
          M EUR/yr = fraction x R_t / 1e5 x population aged 0-74 (INSEE, 1 Jan 2020) x VSLY (135,000 EUR, 2024 euros) / 1e6.
          Its simulation interval propagates the model draws only, not uncertainty in R_t, population, VSLY or GDP.
Outputs : outputs/table1_territory_profiles.csv, table2_decomposition.csv, table3_component_B_costs.csv,
          table_gradient_regression.csv, capping_check.csv
"""
import numpy as np
import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import DATA, OUT, OVERSEAS, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, summary, territory_inputs

S, pov, par, ti = settings(), poverty(), bounds(), territory_inputs()
G = cause_groups()
w = pd.read_csv(OUT / "observed_weights.csv", index_col=0).loc[TERRITORIES, G]
rate = pd.read_csv(OUT / "observed_group_yll_per100k.csv", index_col=0).loc[TERRITORIES]
tot = pd.read_csv(DATA / "insee_population_totals_2001_2023.csv")
p20 = tot[tot.year == 2020].set_index("territory").loc[TERRITORIES]
sim = simulate({t: w.loc[t].values for t in TERRITORIES}, pov, par, S["n_draws"], S["seed"])
vsly = S["vsly_eur"]
fr = sim["France"]
R = rate["total_12_groups"]
rows2, rows3, cap = [], [], []
for t in TERRITORIES:
    x = sim[t]
    m, lo, hi = summary(x["nbscb"])
    r = dict(territory=t, period=f"{int(rate.loc[t, 'first'])}-{int(rate.loc[t, 'last'])}", nbscb_pct=100 * m, nbscb_lo=100 * lo,
             nbscb_hi=100 * hi, A_pct=100 * x["A"].mean(), B_pct=100 * x["B"].mean(), C_pct=100 * x["C"].mean(),
             nbscb_yll_per100k=m * R[t])
    cap.append(dict(territory=t, B_uncapped_pct=100 * x["B_uncapped"].mean(), B_capped_pct=100 * x["B"].mean(),
                    difference_pp=100 * (x["B_uncapped"].mean() - x["B"].mean()),
                    share_of_group_draws_capped=x["share_capped"]))
    if t != "France":
        ratio = x["nbscb"] * R[t] / (fr["nbscb"] * R["France"])
        rm, rlo, rhi = summary(ratio)
        unit = R[t] / 1e5 * p20.loc[t, "population_0_74"] * vsly / 1e6       # M EUR per unit fraction
        cm, clo, chi = (unit * v for v in summary(x["nbscb"]))
        bm, blo, bhi = (unit * v for v in summary(x["B"]))
        r.update(ratio=rm, ratio_lo=rlo, ratio_hi=rhi, value_nbscb_meur=cm, value_lo=clo, value_hi=chi,
                 pct_local_gdp_2020=100 * cm / ti.loc[t, "gdp_meur"])
        rows3.append(dict(territory=t, poverty_pct=100 * pov.loc[t, "poverty_rate"], B_pct=100 * x["B"].mean(),
                          B_value_meur=bm, B_value_lo=blo, B_value_hi=bhi,
                          effective_alpha_pp=100 * x["B"].mean() / pov.loc[t, "poverty_rate"]))
    rows2.append(r)
t2, t3 = pd.DataFrame(rows2), pd.DataFrame(rows3)
t2.round(3).to_csv(OUT / "table2_decomposition.csv", index=False)
t3.round(3).to_csv(OUT / "table3_component_B_costs.csv", index=False)
pd.DataFrame(cap).round(4).to_csv(OUT / "capping_check.csv", index=False)
ov = t2[t2.territory.isin(OVERSEAS)]
print(t2.round(2).to_string(index=False))
print(t3.round(1).to_string(index=False))
print(pd.DataFrame(cap).round(3).to_string(index=False))
print("sum NB+SCB value, five territories (M EUR/yr):", round(ov.value_nbscb_meur.sum()), "; sum B value:", round(t3.B_value_meur.sum()))

# Table 1 (all from data files except poverty, which is config/poverty_inputs.csv, and GDP)
t1 = pd.DataFrame({"territory": TERRITORIES,
                   "poverty_rate_pct": [round(100 * pov.loc[t, "poverty_rate"], 1) for t in TERRITORIES],
                   "population_2020_thousand": (p20.population_all_ages / 1e3).round(1).values,
                   "population_0_74_2020_thousand": (p20.population_0_74 / 1e3).round(1).values,
                   "median_age_2020": p20.median_age.round(1).values,
                   "premature_yll_std_per100k": R.round(1).values,
                   "period": t2.period.values})
t1.to_csv(OUT / "table1_territory_profiles.csv", index=False)
print(t1.to_string(index=False))

# Poverty gradient (descriptive; poverty enters component B directly, so the fit is structural)
x = 100 * pov.loc[OVERSEAS, "poverty_rate"].values
y = ov.nbscb_pct.values
b, a = np.polyfit(x, y, 1)
r = np.corrcoef(x, y)[0, 1]
pd.DataFrame([dict(n_territories=5, intercept=a, slope_per_pp=b, pearson_r=r, r_squared=r * r)]).round(4) \
    .to_csv(OUT / "table_gradient_regression.csv", index=False)
print(f"NB+SCB% = {a:.1f} + {b:.2f} x poverty%   r = {r:.3f}   R2 = {r*r:.3f}")
