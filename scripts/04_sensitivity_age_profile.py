"""Sensitivity of standardised YLL rates to the age profile used to allocate cause totals to age classes
(Reviewer 1, 2.3). Because cause totals are spread over CepiDc age classes in proportion to population,
the result depends on that profile.

Inputs
  data/cepidc_deaths.csv, data/population_annual.csv, config/age_inputs.csv, config/esp2013_weights_by_cepidc_class.csv
  data/population_age_fractions.csv                (baseline profile)
  data/population_age_fractions_alt_<label>.csv    (one or more alternatives: other census year, projections, ...)
Output: outputs/sensitivity_age_profile.csv (std YLL rate per profile and % change vs baseline)
No result is claimed until the authors run this on their data. If observed age-specific counts exist,
compare them with the allocation here and report that as a validation instead.
"""
import sys, glob, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from nbscbga import yll

R = pathlib.Path(__file__).resolve().parents[1]
deaths = pd.read_csv(R / "data/cepidc_deaths.csv"); pop = pd.read_csv(R / "data/population_annual.csv")
ex = pd.read_csv(R / "config/age_inputs.csv").set_index("age_class")["e_x_years"].reindex(yll.AGE_CLASSES)
esp = pd.read_csv(R / "config/esp2013_weights_by_cepidc_class.csv").set_index("age_class")["weight"].reindex(yll.AGE_CLASSES)
profiles = {"baseline": R / "data/population_age_fractions.csv"}
for f in sorted(glob.glob(str(R / "data/population_age_fractions_alt_*.csv"))):
    profiles[pathlib.Path(f).stem.replace("population_age_fractions_alt_", "")] = pathlib.Path(f)
rows = []
for label, path in profiles.items():
    frac = pd.read_csv(path)
    for (t, y), d in deaths.groupby(["territory", "year"]):
        f = frac[frac.territory == t].set_index("age_class")["fraction"].reindex(yll.AGE_CLASSES)
        P = pop[(pop.territory == t) & (pop.year == y)]["population"].iloc[0]
        d_x = yll.allocate_deaths(d["deaths"].sum(), f)
        rows.append(dict(profile=label, territory=t, year=y,
                         std_yll_per100k=yll.standardised_yll_rate(d_x, P * f, ex, esp)))
out = pd.DataFrame(rows).groupby(["profile", "territory"], as_index=False)["std_yll_per100k"].mean()
base = out[out.profile == "baseline"].set_index("territory")["std_yll_per100k"]
out["pct_change_vs_baseline"] = 100 * (out.std_yll_per100k / out.territory.map(base) - 1)
out.to_csv(R / "outputs/sensitivity_age_profile.csv", index=False); print(out.round(2).to_string(index=False))
