"""Consistency checks on the outputs; run after run_all.sh (python3 -I tests/test_pipeline.py)."""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from _common import OUT, CFG, TERRITORIES, bounds, cause_groups, poverty, settings, simulate, territory_inputs

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)

G = cause_groups(); S = settings()
w = pd.read_csv(OUT / "observed_weights.csv", index_col=0)
check("weights sum to 1 in every territory", np.allclose(w.sum(axis=1), 1, atol=1e-5))
check("12 cause groups, 6 territories", w.shape == (6, 12))
t2 = pd.read_csv(OUT / "table2_decomposition.csv")
check("A + B + C = 100", np.allclose(t2.A_pct + t2.B_pct + t2.C_pct, 100, atol=0.06))
check("NB+SCB = A + B", np.allclose(t2.nbscb_pct, t2.A_pct + t2.B_pct, atol=0.06))
pb = bounds(); check("bounds for 6 territories x 12 groups, lo <= hi", set(pb) == set(TERRITORIES) and all(len(d) == 12 and (d.base_lo <= d.base_hi).all() and (d.alpha_lo <= d.alpha_hi).all() for d in pb.values()))
w_ = {t: w.loc[t, G].values for t in TERRITORIES}
a = simulate(w_, poverty(), pb, S["n_draws"], S["seed"]); b = simulate(w_, poverty(), pb, S["n_draws"], S["seed"])
check("simulation is deterministic (same seed, identical draws)", all(np.array_equal(a[t]["nbscb"], b[t]["nbscb"]) for t in TERRITORIES))
check("Table 2 reproduced from a fresh simulation", all(abs(100 * a[t]["nbscb"].mean() - t2.set_index("territory").loc[t, "nbscb_pct"]) < 0.01 for t in TERRITORIES))
t3 = pd.read_csv(OUT / "table3_component_B_costs.csv"); t1 = pd.read_csv(OUT / "table1_territory_profiles.csv")
ti = territory_inputs(); t2i = t2.set_index("territory")
exp = [t2i.loc[r.territory, "B_pct"] / 100 * ti.loc[r.territory, "yll_std_per100k"] / 1e5 * ti.loc[r.territory, "population_thousand"] * 1e3 * S["vsly_eur"] / 1e6 for _, r in t3.iterrows()]
check("Table 3 cost = B fraction x YLL/100k x population x VSLY (within rounding)", np.allclose(exp, t3.B_cost_meur, rtol=2e-3))
sens = pd.read_csv(OUT / "sensitivity_scenarios.csv")
s0 = sens[sens.scenario.str.startswith("V0")].set_index("territory").nbscb_pct
check("sensitivity V0 equals main analysis", all(abs(s0[t] - t2.set_index("territory").loc[t, "nbscb_pct"]) < 0.01 for t in TERRITORIES))
print("ALL PASSED" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
