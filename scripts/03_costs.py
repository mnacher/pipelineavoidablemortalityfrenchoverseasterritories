"""Step 3 - monetised welfare loss (VSLY) per territory, from standardised rates (as in Table 2)
and, optionally, from crude YLL totals (Reviewer 1, 2.9 asks for this).
Inputs: outputs/montecarlo_draws.npz, outputs/yll_by_territory_cause_year.csv, config/territories.csv, config/settings.json
Output: outputs/costs.csv  (AUTHORS: add the GDP table with reference years to compute % of GDP)
"""
import sys, json, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from nbscbga import costs

R = pathlib.Path(__file__).resolve().parents[1]
S = json.loads((R / "config/settings.json").read_text())
T = pd.read_csv(R / "config/territories.csv")
y = pd.read_csv(R / "outputs/yll_by_territory_cause_year.csv")
d = np.load(R / "outputs/montecarlo_draws.npz")
rows = []
for _, r in T[T.territory != "France"].iterrows():
    yy = y[y.territory == r.territory]
    rate = yy.groupby("year")["std_yll_per100k"].sum().mean()
    crude = yy.groupby("year")["crude_yll"].sum().mean()
    for basis, kw in (("standardised_rate_x_population", dict(std_rate_per100k=rate, population=r.population_thousand_reported * 1000)),
                      ("crude_yll", dict(crude_yll_total=crude))):
        c = np.array([costs.welfare_cost_eur(f, S["vsly_eur"], **kw) for f in d[f"{r.territory}_f"]]) / 1e6
        b = np.array([costs.welfare_cost_eur(f, S["vsly_eur"], **kw) for f in d[f"{r.territory}_B"]]) / 1e6
        rows.append(dict(territory=r.territory, basis=basis, nbscb_cost_Meur_mean=c.mean(), nbscb_lo=np.percentile(c, 2.5),
                         nbscb_hi=np.percentile(c, 97.5), B_cost_Meur_mean=b.mean()))
pd.DataFrame(rows).to_csv(R / "outputs/costs.csv", index=False)
print(pd.DataFrame(rows).round(0).to_string(index=False))
