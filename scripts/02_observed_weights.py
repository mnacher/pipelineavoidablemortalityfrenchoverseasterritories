"""Step 2 - standardised YLL levels and territory-specific cause-group weights from OBSERVED deaths by age (reviewer 1b).

For each territory, year and cause group (12 ICD-10 chapter groups) the age-standardised YLL rate is
    YLL_std = sum_c [ deaths_c * e_c / population_c * 1e5 ] * ESP_c / sum_c ESP_c            (c = CepiDc age classes < 75)
with ESP 2013 weights (config/esp2013_cepidc_classes.csv). PRIMARY definition of e_c (used for the main analysis and
identical to the earlier observed-age analysis, Table S9 of the first revision): years lost to age 75 = 75 minus the class
mid-point (74.5, 62.5, 45.5, 35.5, 25.5, 15.5, 5.5). SECOND definition (sensitivity S8, files with suffix _ex): the GBD 2019
frontier life expectancy assigned to each class (86.0, 74.5, 57.5, 47.7, 38.1, 28.8, 20.1 years), which is the YLL definition
stated in the Methods of the manuscript for the territory-level YLL rates.
Population = INSEE, 1 January. CepiDc classes '< 1' and '1-24' are merged for the rates (INSEE gives 0-4 years), each death
keeping its own e_c. Years: 2001-2023 where deaths and population both exist (Mayotte: 2014-2023).
Level of a territory = period mean of the sum over the 12 groups (this is the 'standardised avoidable YLL per 100,000');
weight of a group = its share of that sum.
Outputs (outputs/): observed_group_yll_per100k.csv, observed_weights.csv, observed_yearly_group_yll.csv and the same
files with suffix _ex for the second definition.
Limitation: the chapter-level groups are the manuscript's definition of 'avoidable' (see Methods); chapters outside the twelve
groups are not included.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
import pandas as pd

from _common import DATA, CFG, OUT, TERRITORIES, cause_groups

esp = pd.read_csv(CFG / "esp2013_cepidc_classes.csv").set_index("age_class")
CL = ["0-24", "25-34", "35-44", "45-54", "55-64", "65-74"]
d0 = pd.read_csv(DATA / "cepidc_chapter_deaths_by_group.csv")
pop = pd.read_csv(DATA / "insee_population_cepidc_classes_2001_2023.csv")
G = cause_groups()


def compute(col, suffix):
    d = d0.copy()
    d["yl"] = d.age_class.map(esp[col])                                  # each death keeps its own class value
    d["age_class"] = d.age_class.replace({"< 1": "0-24", "1-24": "0-24"})
    d["death_years"] = d.deaths * d.yl
    g = d.groupby(["territory", "year", "age_class", "cause_group"], as_index=False)["death_years"].sum(min_count=1)
    g = g.merge(pop, on=["territory", "year", "age_class"], how="inner")  # inner join keeps only years with a denominator
    g["w"] = g.age_class.map(esp.esp_weight) / esp.loc[CL, "esp_weight"].sum()
    g["term"] = g.death_years / g.population * 1e5 * g.w
    yearly = g.groupby(["territory", "year", "cause_group"], as_index=False)["term"].sum().rename(columns={"term": "yll_std_per100k"})
    assert yearly.yll_std_per100k.notna().all()
    yearly.to_csv(OUT / f"observed_yearly_group_yll{suffix}.csv", index=False)
    mean = yearly.groupby(["territory", "cause_group"], as_index=False)["yll_std_per100k"].mean()
    wide = mean.pivot(index="territory", columns="cause_group", values="yll_std_per100k").loc[TERRITORIES, G]
    wide["total_12_groups"] = wide.sum(axis=1)
    yrs = yearly.groupby("territory").year.agg(first="min", last="max")
    wide.join(yrs).round(3).to_csv(OUT / f"observed_group_yll_per100k{suffix}.csv")
    wide[G].div(wide["total_12_groups"], axis=0).round(6).to_csv(OUT / f"observed_weights{suffix}.csv")
    return wide.join(yrs)


prim = compute("years_lost_to_75", "")
alt = compute("e_x_gbd2019_frontier", "_ex")
print("PRIMARY (years lost to age 75) - standardised YLL per 100,000, period means")
print(prim.round(0).to_string())
print("\nSecond definition (GBD 2019 frontier e(x)): total only")
print(alt[["total_12_groups"]].round(0).T.to_string())
