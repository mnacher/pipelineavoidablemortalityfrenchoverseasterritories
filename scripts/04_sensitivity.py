"""Step 4 - sensitivity analyses (v3). Scenario codes are internal to the pipeline; the manuscript's Supplementary Tables
cite them. Every scenario reuses the random streams of the main analysis (same seed, same draw order) unless the scenario
changes how draws are made (J1-J3), so differences from the main result are changes of assumption, not Monte Carlo noise.
In every scenario the cause-group weights and the territory rates that multiply the fractions come from the SAME outcome
table (outputs/outcome_variants.csv), and the capping convention of _common.simulate applies.

Outcome / data
  V0  main analysis
  V1  cause-group weights fixed at the French Guiana distribution of the first submission (rates: main)
  V7  GBD 2019 frontier life expectancy as life-loss definition, for weights AND rates (E1)
  P1  common period 2014-2023 for all territories; P2 2014-2019 (pre-pandemic); P3 2020-2023 (pandemic)
  S1  men; S2 women (sex-specific weights and rates; same parameter ranges and poverty rate)
  M1-M3 Mayotte registration-completeness scenarios (step 02; assumptions)
Parameters (parameter-value uncertainty)
  V2  chlordecone: hypothetical fixed +2.0 percentage points on NB+SCB in Martinique and Guadeloupe
  V3  poverty inputs of the first submission;  V4 poverty SD x2;  V5 / V6 alpha x0.8 / x1.2
  V8  common alpha bounds;  V9 common base bounds;  V10 common base and alpha bounds
  V11a / V11b mainland France base bounds x0.8 / x1.2
Model structure
  F1  concave poverty response  g(p) = p_ref (p/p_ref)^0.5
  F2  convex poverty response   g(p) = p_ref (p/p_ref)^2
  F3  only poverty above the mainland level acts: g(p) = max(p - p_France, 0) p_ref / (p_ref - p_France)
  J1  base and alpha negatively correlated within each cause group (Gaussian copula, rho = -0.5)
  J2  base and alpha positively correlated (rho = +0.5)
  J3  joint profiles across cause groups: one quantile per draw shared by all groups (comonotone), for base and for alpha
Output: outputs/sensitivity_scenarios.csv
"""
import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import CFG, DATA, OUT, OVERSEAS, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, summary, territory_inputs

S, pov, par, ti = settings(), poverty(), bounds(), territory_inputs()
G = cause_groups()
V = pd.read_csv(OUT / "outcome_variants.csv")
p20 = pd.read_csv(DATA / "insee_population_totals_2001_2023.csv").query("year == 2020").set_index("territory")


def outcome(name):
    d = V[V.variant == name]
    w = d.pivot(index="territory", columns="cause_group", values="weight").loc[TERRITORIES, G]
    r = d.drop_duplicates("territory").set_index("territory").territory_rate.loc[TERRITORIES]
    return {t: w.loc[t].values for t in TERRITORIES}, r


def common(cols):
    pc = {t: d.copy() for t, d in par.items()}
    for c in cols:
        m = sum(par[t][c] for t in TERRITORIES) / len(TERRITORIES)
        for t in TERRITORIES:
            pc[t][c] = m
    return pc


def france_base(k):
    pf = {t: d.copy() for t, d in par.items()}
    for c in ["base_lo", "base_hi"]:
        pf["France"][c] = pf["France"][c] * k
    return pf


pov0 = pd.read_csv(CFG / "poverty_inputs_original.csv").set_index("territory")
fixed = pd.read_csv(CFG / "fixed_weights_original.csv").set_index("cause_group").loc[G, "share"].values
W0, R0 = outcome("P0 main analysis")
scen = {
    "V0 main analysis": dict(),
    "V1 fixed original weights": dict(w={t: fixed for t in TERRITORIES}),
    "V7 GBD e(x) life loss (weights and rates)": dict(o="E1 GBD e(x) life loss"),
    "P1 common period 2014-2023": dict(o="P1 common period 2014-2023"),
    "P2 pre-pandemic 2014-2019": dict(o="P2 pre-pandemic 2014-2019"),
    "P3 pandemic 2020-2023": dict(o="P3 pandemic 2020-2023"),
    "S1 men": dict(o="S men"),
    "S2 women": dict(o="S women"),
    "M1 Mayotte infant deaths x1.5": dict(o="M1 Mayotte infant deaths x1.5"),
    "M2 Mayotte all deaths x1.25": dict(o="M2 Mayotte all deaths x1.25"),
    "M3 Mayotte infant x1.5 + perinatal/infectious/external x1.25": dict(o="M3 Mayotte infant x1.5 + perinatal/infectious/external x1.25"),
    "V2 chlordecone +2.0 pp (Antilles, hypothetical)": dict(shift={"Martinique": 0.02, "Guadeloupe": 0.02}),
    "V3 poverty inputs of first submission": dict(pov=pov0),
    "V4 poverty SD x2": dict(kw=dict(pov_sd_scale=2.0)),
    "V5 alpha x0.8": dict(kw=dict(alpha_scale=0.8)),
    "V6 alpha x1.2": dict(kw=dict(alpha_scale=1.2)),
    "V8 common alpha bounds": dict(par=common(["alpha_lo", "alpha_hi"])),
    "V9 common base bounds": dict(par=common(["base_lo", "base_hi"])),
    "V10 common base and alpha bounds": dict(par=common(["base_lo", "base_hi", "alpha_lo", "alpha_hi"])),
    "V11a France base x0.8": dict(par=france_base(0.8)),
    "V11b France base x1.2": dict(par=france_base(1.2)),
    "F1 concave poverty response": dict(kw=dict(pov_fn="concave")),
    "F2 convex poverty response": dict(kw=dict(pov_fn="convex")),
    "F3 poverty above mainland level only": dict(kw=dict(pov_fn="excess")),
    "J1 base-alpha correlation -0.5": dict(kw=dict(rho=-0.5)),
    "J2 base-alpha correlation +0.5": dict(kw=dict(rho=0.5)),
    "J3 comonotone across cause groups": dict(kw=dict(comonotone=True)),
}
rows = []
n, seed, vsly = S["n_draws"], S["seed"], S["vsly_eur"]
for name, sc in scen.items():
    W, R = outcome(sc["o"]) if "o" in sc else (sc.get("w", W0), R0)
    sim = simulate(W, sc.get("pov", pov), sc.get("par", par), n, seed, **sc.get("kw", {}))
    shift = sc.get("shift", {})
    f = {t: sim[t]["nbscb"] + shift.get(t, 0.0) for t in TERRITORIES}
    for t in TERRITORIES:
        m, lo, hi = summary(f[t])
        r = dict(scenario=name, territory=t, nbscb_pct=100 * m, lo=100 * lo, hi=100 * hi, A_pct=100 * sim[t]["A"].mean(),
                 B_pct=100 * sim[t]["B"].mean(), rate_per100k=R[t])
        if t != "France":
            rm, rlo, rhi = summary(f[t] * R[t] / (f["France"] * R["France"]))
            r.update(ratio=rm, ratio_lo=rlo, ratio_hi=rhi,
                     # valuation only where the rate refers to the whole population aged 0-74 (not for the sex-specific runs)
                     value_nbscb_meur=(float("nan") if name.startswith("S") else m * R[t] / 1e5 * p20.loc[t, "population_0_74"] * vsly / 1e6))
        rows.append(r)
out = pd.DataFrame(rows)
out.round(3).to_csv(OUT / "sensitivity_scenarios.csv", index=False)
pd.set_option("display.width", 250)
print(out.pivot(index="scenario", columns="territory", values="nbscb_pct")[TERRITORIES].round(1).to_string())
print(out.pivot(index="scenario", columns="territory", values="ratio")[OVERSEAS].round(2).to_string())
