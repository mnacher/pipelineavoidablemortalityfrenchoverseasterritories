"""Step 3 - main analysis: NB / SCB / GA decomposition, ratios vs France, costs, poverty gradient.

Inputs  : config/*.csv, config/settings.json, outputs/observed_weights.csv (step 2)
Outputs : outputs/table1_territory_profiles.csv, table2_decomposition.csv, table3_component_B_costs.csv,
          table_gradient_regression.csv
Costs   : cost (M EUR/yr) = fraction x standardised avoidable YLL per 100,000 / 1e5 x population x VSLY / 1e6, with the
          territory population and YLL level of config/territory_inputs.csv (Table 1). Same population in every table.
Ratio   : per draw, (NB+SCB_T x YLL_T) / (NB+SCB_France x YLL_France); France is the same draw for all territories.
"""
import numpy as np
import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import OUT, OVERSEAS, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, summary, territory_inputs

S, pov, par, ti = settings(), poverty(), bounds(), territory_inputs()
w = pd.read_csv(OUT / "observed_weights.csv", index_col=0).loc[TERRITORIES, cause_groups()]
sim = simulate({t: w.loc[t].values for t in TERRITORIES}, pov, par, S["n_draws"], S["seed"])
sim_to_csv = {}
vsly = S["vsly_eur"]
fr = sim["France"]
rows2, rows3 = [], []
for t in TERRITORIES:
    x, T = sim[t], ti.loc[t]
    m, lo, hi = summary(x["nbscb"])
    r = dict(territory=t, period=T.period_weights, nbscb_pct=100 * m, nbscb_lo=100 * lo, nbscb_hi=100 * hi,
             A_pct=100 * x["A"].mean(), B_pct=100 * x["B"].mean(), C_pct=100 * x["C"].mean())
    if t != "France":
        ratio = x["nbscb"] * T.yll_std_per100k / (fr["nbscb"] * ti.loc["France", "yll_std_per100k"])
        rm, rlo, rhi = summary(ratio)
        unit = T.yll_std_per100k / 1e5 * T.population_thousand * 1e3 * vsly / 1e6       # M EUR per unit fraction
        cm, clo, chi = (unit * v for v in summary(x["nbscb"]))
        bm, blo, bhi = (unit * v for v in summary(x["B"]))
        r.update(ratio=rm, ratio_lo=rlo, ratio_hi=rhi, cost_nbscb_meur=cm, cost_lo=clo, cost_hi=chi,
                 pct_local_gdp=100 * cm / T.gdp_meur)
        rows3.append(dict(territory=t, poverty_pct=100 * pov.loc[t, "poverty_rate"], B_pct=100 * x["B"].mean(),
                          B_cost_meur=bm, B_cost_lo=blo, B_cost_hi=bhi,
                          effective_alpha_pp=100 * x["B"].mean() / pov.loc[t, "poverty_rate"]))
    rows2.append(r)
t2 = pd.DataFrame(rows2)
t3 = pd.DataFrame(rows3)
t2.round(3).to_csv(OUT / "table2_decomposition.csv", index=False)
t3.round(3).to_csv(OUT / "table3_component_B_costs.csv", index=False)
tot = t2[t2.territory.isin(OVERSEAS)]
print(t2.round(2).to_string(index=False))
print(t3.round(1).to_string(index=False))
print("sum NB+SCB cost, five territories (M EUR/yr):", round(tot.cost_nbscb_meur.sum()), "; sum B cost:", round(t3.B_cost_meur.sum()))

# Table 1
t1 = pd.DataFrame({"territory": TERRITORIES, "poverty_rate_pct": [round(100 * pov.loc[t, "poverty_rate"], 1) for t in TERRITORIES],
                   "population_thousand": ti.loc[TERRITORIES, "population_thousand"].values,
                   "median_age": ti.loc[TERRITORIES, "median_age"].values,
                   "yll_std_per100k": ti.loc[TERRITORIES, "yll_std_per100k"].values,
                   "yll_period": ti.loc[TERRITORIES, "yll_period"].values})
t1.to_csv(OUT / "table1_territory_profiles.csv", index=False)

# Poverty gradient (descriptive; poverty enters component B directly, so the fit is structural)
x = 100 * pov.loc[OVERSEAS, "poverty_rate"].values
y = tot.nbscb_pct.values
b, a = np.polyfit(x, y, 1)
r = np.corrcoef(x, y)[0, 1]
pd.DataFrame([dict(n_territories=5, intercept=a, slope_per_pp=b, pearson_r=r, r_squared=r * r)]).round(4) \
    .to_csv(OUT / "table_gradient_regression.csv", index=False)
print(f"NB+SCB% = {a:.1f} + {b:.2f} x poverty%   r = {r:.3f}   R2 = {r*r:.3f}")
