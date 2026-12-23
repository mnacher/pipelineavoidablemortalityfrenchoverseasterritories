"""Step 4 - sensitivity analyses. Scenario codes V0-V7 are internal to the pipeline (not the manuscript's Supplementary Tables S1-S9). Every scenario reuses the random streams of the main analysis (same seed, same draw order),
so differences from the main result are changes of the assumption, not Monte Carlo noise.

V0  main analysis (observed territory-specific weights; poverty 2017, national threshold)
V1  cause-group weights fixed at the French Guiana distribution of the original submission for every territory
    (config/fixed_weights_original.csv) - the approach of the first submission
V2  chlordecone prostate-cancer adjustment: +2.0 percentage points added to NB+SCB for Martinique and Guadeloupe
    (the manuscript's scenario S2; the 2.0 points are an input of the first submission, not re-derived here)
V3  poverty inputs of the first submission (config/poverty_inputs_original.csv; thresholds mixed across territories)
V4  assumed poverty standard deviations multiplied by 2
V5  alpha bounds multiplied by 0.8
V6  alpha bounds multiplied by 1.2
V8  alpha bounds identical in all territories (simple mean of the six territory-specific bounds; the config file has territory-specific alpha bounds, see README)
V9  base(g) bounds identical in all territories (simple mean of the six territory-specific bounds); alpha unchanged. Isolates the part of the gradient that comes from the region-specific base ranges
V10 base(g) and alpha(g) bounds both identical in all territories: only the cause mix (observed weights), the poverty rate and the YLL rates differ
V11a, V11b  mainland France base(g) bounds multiplied by 0.8 / 1.2 (France Component A -20% / +20%); all territories' ratios use this France draw
V7  weights from observed deaths, YLL counted with GBD 2019 frontier life expectancy e(x) instead of years lost to age 75
Output: outputs/sensitivity_scenarios.csv
"""
import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import CFG, OUT, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, summary, territory_inputs

S, pov, par, ti = settings(), poverty(), bounds(), territory_inputs()
G = cause_groups()
w_obs = pd.read_csv(OUT / "observed_weights.csv", index_col=0).loc[TERRITORIES, G]
fixed = pd.read_csv(CFG / "fixed_weights_original.csv").set_index("cause_group").loc[G, "share"].values
w_ex = pd.read_csv(OUT / "observed_weights_ex.csv", index_col=0).loc[TERRITORIES, G]
par_common = {t: d.copy() for t, d in par.items()}
for c in ["alpha_lo", "alpha_hi"]:
    m = sum(par[t][c] for t in TERRITORIES) / len(TERRITORIES)
    for t in TERRITORIES:
        par_common[t][c] = m
def common(cols):
    pc = {t: d.copy() for t, d in par.items()}
    for c in cols:
        m = sum(par[t][c] for t in TERRITORIES) / len(TERRITORIES)
        for t in TERRITORIES:
            pc[t][c] = m
    return pc
par_common_base = common(["base_lo", "base_hi"])
par_common_both = common(["base_lo", "base_hi", "alpha_lo", "alpha_hi"])
def france_base(k):
    pf = {t: d.copy() for t, d in par.items()}
    for c in ["base_lo", "base_hi"]:
        pf["France"][c] = pf["France"][c] * k
    return pf
pov0 = pd.read_csv(CFG / "poverty_inputs_original.csv").set_index("territory")
n, seed = S["n_draws"], S["seed"]
W = {t: w_obs.loc[t].values for t in TERRITORIES}
W_ex = {t: w_ex.loc[t].values for t in TERRITORIES}
scen = {
    "V0 main analysis": dict(w=W, pov=pov),
    "V1 fixed original weights": dict(w={t: fixed for t in TERRITORIES}, pov=pov),
    "V2 chlordecone +2.0 pp (Antilles)": dict(w=W, pov=pov, shift={"Martinique": 0.02, "Guadeloupe": 0.02}),
    "V3 poverty inputs of first submission": dict(w=W, pov=pov0),
    "V4 poverty SD x2": dict(w=W, pov=pov, kw=dict(pov_sd_scale=2.0)),
    "V5 alpha x0.8": dict(w=W, pov=pov, kw=dict(alpha_scale=0.8)),
    "V6 alpha x1.2": dict(w=W, pov=pov, kw=dict(alpha_scale=1.2)),
    "V7 weights with GBD e(x) YLL": dict(w=W_ex, pov=pov),
    "V8 common alpha bounds": dict(w=W, pov=pov, par=par_common),
    "V9 common base bounds": dict(w=W, pov=pov, par=par_common_base),
    "V10 common base and alpha bounds": dict(w=W, pov=pov, par=par_common_both),
    "V11a France base x0.8": dict(w=W, pov=pov, par=france_base(0.8)),
    "V11b France base x1.2": dict(w=W, pov=pov, par=france_base(1.2)),
}
rows = []
for name, sc in scen.items():
    sim = simulate(sc["w"], sc["pov"], sc.get("par", par), n, seed, **sc.get("kw", {}))
    shift = sc.get("shift", {})
    f = {t: sim[t]["nbscb"] + shift.get(t, 0.0) for t in TERRITORIES}
    for t in TERRITORIES:
        m, lo, hi = summary(f[t])
        r = dict(scenario=name, territory=t, nbscb_pct=100 * m, lo=100 * lo, hi=100 * hi, B_pct=100 * sim[t]["B"].mean())
        if t != "France":
            rm, rlo, rhi = summary(f[t] * ti.loc[t, "yll_std_per100k"] / (f["France"] * ti.loc["France", "yll_std_per100k"]))
            r.update(ratio=rm, ratio_lo=rlo, ratio_hi=rhi)
        rows.append(r)
out = pd.DataFrame(rows)
out.round(3).to_csv(OUT / "sensitivity_scenarios.csv", index=False)
print(out.pivot(index="territory", columns="scenario", values="nbscb_pct").loc[TERRITORIES].round(1).to_string())
