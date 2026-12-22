"""Step 5 - empirical check on the poverty-amplification assumption (descriptive, not a calibration).

For each of the twelve cause groups, the period-mean observed age-standardised YLL rate (step 2) is regressed across the six
territories (five overseas + mainland France) on the poverty rate of config/poverty_inputs.csv. With six points, ecological
data and many other differences between territories (migration, health system, age of data, registration quality), this
only shows whether cause groups with a large assumed alpha also show a steeper observed gradient. It does not estimate alpha
and it cannot estimate the baseline component A.
Output: outputs/slope_check_by_cause_group.csv
"""
import numpy as np
import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import OUT, TERRITORIES, bounds, cause_groups, poverty

pov = poverty().loc[TERRITORIES, "poverty_rate"].values * 100
obs = pd.read_csv(OUT / "observed_group_yll_per100k.csv", index_col=0).loc[TERRITORIES, cause_groups()]
par = bounds()
mid_alpha = pd.concat([((par[t].alpha_lo + par[t].alpha_hi) / 2).rename(t) for t in TERRITORIES[:5]], axis=1).mean(axis=1)
rows = []
for g in cause_groups():
    y = obs[g].values
    b, a = np.polyfit(pov, y, 1)
    r = np.corrcoef(pov, y)[0, 1]
    rows.append(dict(cause_group=g, slope_yll_per100k_per_10pp_poverty=10 * b, pearson_r=r, mean_yll_france=y[-1],
                     slope_as_pct_of_france_per_10pp=100 * 10 * b / y[-1], assumed_alpha_midpoint_mean_overseas=mid_alpha[g]))
out = pd.DataFrame(rows)
out["rank_observed_slope_pct"] = out.slope_as_pct_of_france_per_10pp.rank(ascending=False).astype(int)
out["rank_assumed_alpha"] = out.assumed_alpha_midpoint_mean_overseas.rank(ascending=False).astype(int)
out.round(3).to_csv(OUT / "slope_check_by_cause_group.csv", index=False)
print(out.round(2).to_string(index=False))
sp = out[["slope_as_pct_of_france_per_10pp", "assumed_alpha_midpoint_mean_overseas"]].rank().corr().iloc[0, 1]
print("Spearman correlation, observed relative slope vs assumed alpha midpoint (12 groups):", round(sp, 2))
