"""Step 2 - Monte Carlo NB/SCB/GA decomposition for each territory and the France reference.

Inputs: outputs/cause_weights_by_territory.csv, config/parameters.csv (copy and complete
parameters_TEMPLATE.csv), config/territories.csv (needs poverty_sd), config/settings.json.
Outputs: outputs/montecarlo_summary.csv, outputs/montecarlo_draws.npz
The ratio to France uses the SAME alpha draws for the territory and France, as in the Methods.
"""
import sys, json, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from nbscbga import montecarlo as mc

R = pathlib.Path(__file__).resolve().parents[1]
S = json.loads((R / "config/settings.json").read_text())
if S["seed"] is None:
    raise SystemExit("Set 'seed' in config/settings.json to the seed used for the published results.")
par = pd.read_csv(R / "config/parameters.csv")
W = pd.read_csv(R / "outputs/cause_weights_by_territory.csv")
T = pd.read_csv(R / "config/territories.csv")
yll = pd.read_csv(R / "outputs/yll_by_territory_cause_year.csv").groupby("territory")["std_yll_per100k"].sum()
nyears = pd.read_csv(R / "outputs/yll_by_territory_cause_year.csv").groupby("territory")["year"].nunique()
mean_rate = yll / nyears

def run(row, alpha_draws=None, alpha_scale=1.0):
    p = par[par.gbd_region == row.gbd_region].set_index("cause_group")
    w = W[W.territory == row.territory].set_index("cause_group")["weight"].reindex(p.index)
    return mc.simulate(w.values, p.base_lo.values, p.base_hi.values, p.alpha_lo.values, p.alpha_hi.values,
                       row.poverty_mean, row.poverty_sd, n=S["n_draws"], seed=S["seed"],
                       alpha_draws=alpha_draws, alpha_scale=alpha_scale,
                       poverty_handling=S["poverty_draw_handling"], clip_unit=S["clip_fraction_to_unit_interval"])

# NOTE: Reunion's hybrid region needs its own parameter rows (gbd_region == 'EUR-B/AFR-D hybrid') built from
# config/reunion_hybrid_weights.csv - AUTHORS: add them to parameters.csv.
ref = T[T.territory == "France"].iloc[0]
ref_res = run(ref)
out, draws = [], {"France": ref_res}
for _, row in T.iterrows():
    res = ref_res if row.territory == "France" else run(row, alpha_draws=ref_res["alpha"])
    draws[row.territory] = res
    for k in ("A", "B", "f", "C"):
        out.append(dict(territory=row.territory, quantity=k, **mc.summary(100 * res[k])))
    if row.territory != "France":
        ratio = (mean_rate[row.territory] * res["f"]) / (mean_rate["France"] * ref_res["f"])
        out.append(dict(territory=row.territory, quantity="ratio_vs_France", **mc.summary(ratio)))
pd.DataFrame(out).to_csv(R / "outputs/montecarlo_summary.csv", index=False)
np.savez_compressed(R / "outputs/montecarlo_draws.npz", **{f"{t}_{k}": v[k] for t, v in draws.items() for k in ("A", "B", "f", "C")})
print(pd.DataFrame(out).round(2).to_string(index=False))
