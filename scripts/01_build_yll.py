"""Step 1 - crude and age-standardised YLL by territory, cause group and year.

Inputs (AUTHORS: place these files in data/; schemas in data/README.md)
  data/cepidc_deaths.csv          territory,year,cause_group,deaths        (deaths <75 y, avoidable causes)
  data/population_annual.csv      territory,year,population
  data/population_age_fractions.csv  territory,age_class,fraction          (INSEE census profile)
  config/age_inputs.csv           age_class,e_x_years                      (copy and complete age_inputs_TEMPLATE.csv)
  config/esp2013_weights_by_cepidc_class.csv
Output
  outputs/yll_by_territory_cause_year.csv
  outputs/cause_weights_by_territory.csv   (share of mean standardised YLL by cause group; used as w_g)
"""
import sys, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from nbscbga import yll

R = pathlib.Path(__file__).resolve().parents[1]
deaths = pd.read_csv(R / "data/cepidc_deaths.csv")
pop = pd.read_csv(R / "data/population_annual.csv")
frac = pd.read_csv(R / "data/population_age_fractions.csv")
ex = pd.read_csv(R / "config/age_inputs.csv").set_index("age_class")["e_x_years"]
esp = pd.read_csv(R / "config/esp2013_weights_by_cepidc_class.csv").set_index("age_class")["weight"]

rows = []
for (t, y, g), d in deaths.groupby(["territory", "year", "cause_group"]):
    f = frac[frac.territory == t].set_index("age_class")["fraction"].reindex(yll.AGE_CLASSES)
    P = pop[(pop.territory == t) & (pop.year == y)]["population"].iloc[0]
    d_x = yll.allocate_deaths(d["deaths"].sum(), f)
    rows.append(dict(territory=t, year=y, cause_group=g, deaths=d["deaths"].sum(),
                     crude_yll=yll.crude_yll(d_x, ex.reindex(yll.AGE_CLASSES)),
                     std_yll_per100k=yll.standardised_yll_rate(d_x, P * f, ex.reindex(yll.AGE_CLASSES),
                                                               esp.reindex(yll.AGE_CLASSES))))
out = pd.DataFrame(rows)
out.to_csv(R / "outputs/yll_by_territory_cause_year.csv", index=False)
m = out.groupby(["territory", "cause_group"])["std_yll_per100k"].mean().reset_index()
m["weight"] = m["std_yll_per100k"] / m.groupby("territory")["std_yll_per100k"].transform("sum")
m.to_csv(R / "outputs/cause_weights_by_territory.csv", index=False)
print(out.groupby("territory")["std_yll_per100k"].sum().div(out.groupby("territory")["year"].nunique()))
