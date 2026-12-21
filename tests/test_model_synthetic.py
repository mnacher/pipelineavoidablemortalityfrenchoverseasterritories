"""Integrity tests of the reference implementation on SYNTHETIC inputs (not study data).
Run: python tests/test_model_synthetic.py"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from nbscbga import montecarlo as mc, yll
import pandas as pd

w = [0.5, 0.3, 0.2]; blo = [0.1, 0.2, 0.15]; bhi = [0.3, 0.4, 0.35]; alo = [0.2, 0.1, 0.3]; ahi = [0.5, 0.4, 0.6]
kw = dict(n=20000, seed=1, poverty_handling="resample")
# 1 linearity without clipping: scaling alpha by s moves f by exactly (s-1) x B per draw
a = mc.simulate(w, blo, bhi, alo, ahi, 0.4, 0.03, clip_unit=False, **kw)
al = mc.simulate(w, blo, bhi, alo, ahi, 0.4, 0.03, clip_unit=False, alpha_draws=a["alpha"], alpha_scale=1.2, **kw)
assert np.allclose(al["f"] - a["f"], 0.2 * a["B"]), "alpha scaling is not linear"
# 2 bounds: C in [0,1] with clipping, even for very high poverty and SD
h = mc.simulate(w, [0.5] * 3, [0.6] * 3, [1.5] * 3, [2.0] * 3, 0.9, 0.2, clip_unit=True, **kw)
assert h["C"].min() >= 0 and h["f"].max() <= 1, "clipping failed"
# 3 resampled poverty stays in [0,1]
p = mc.draw_poverty(50000, 0.95, 0.2, np.random.default_rng(0), "resample"); assert p.min() >= 0 and p.max() <= 1
# 4 shared alpha draws narrow the ratio interval compared with independent draws
rng = np.random.default_rng(5)
A1 = mc.simulate(w, blo, bhi, alo, ahi, 0.2, 0.02, **kw); sh = mc.simulate(w, blo, bhi, alo, ahi, 0.5, 0.02, alpha_draws=A1["alpha"], **kw)
ind = mc.simulate(w, blo, bhi, alo, ahi, 0.5, 0.02, **{**kw, "seed": 2})
w_sh = np.ptp(np.percentile(sh["f"] / A1["f"], [2.5, 97.5])); w_in = np.ptp(np.percentile(ind["f"] / A1["f"], [2.5, 97.5]))
assert w_sh < w_in, "shared draws should narrow the ratio"
# 5 YLL allocation gives equal cause-specific death rates across classes (Reviewer 1, 2.3)
frac = pd.Series([0.02, 0.4, 0.15, 0.13, 0.12, 0.1, 0.08], index=yll.AGE_CLASSES); pop = 1e6 * frac
d = yll.allocate_deaths(500, frac); rates = d / pop
assert np.allclose(rates, rates.iloc[0]), "allocation should give identical rates"
# 6 ESP2013 weights
e = pd.read_csv(pathlib.Path(__file__).resolve().parents[1] / "config/esp2013_weights.csv"); assert e.weight.sum() == 100000
c = pd.read_csv(pathlib.Path(__file__).resolve().parents[1] / "config/esp2013_weights_by_cepidc_class.csv"); assert c.weight.sum() == 91000
print("ALL SYNTHETIC TESTS PASSED (shared-draw interval %.3f vs independent %.3f)" % (w_sh, w_in))
