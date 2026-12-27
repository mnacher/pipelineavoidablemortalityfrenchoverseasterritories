"""Step 2 - OUTCOME: age-standardised chapter-level premature YLL, from OBSERVED deaths by age class (v3).

Definition (one for the whole paper): premature YLL = deaths < 75 years in the twelve chapter-level cause groups
(config/cause_groups.csv) x years of life lost per death; age-standardised to the ESP 2013 (ages < 75):
    YLL_std = sum_c [ deaths_c * L_c / population_c * 1e5 ] * ESP_c / sum_c ESP_c        (see _common.std_yll)
PRIMARY life-loss definition L_c: years lost to age 75 (75 minus the class mid-point: 74.5, 62.5, 45.5, 35.5, 25.5, 15.5,
5.5). SENSITIVITY (suffix _ex): GBD 2019 frontier life expectancy assigned to each class (86.0, 74.5, 57.5, 47.7, 38.1, 28.8,
20.1). The SAME definition gives (i) the cause-group weights of the model and (ii) the territory rates used for the ratios
and the valuation, so that the fractions and the rates they multiply always match (outcome, age structure, period).
Period: 2001-2023, Mayotte 2014-2023 (main); variants for the common period 2014-2023 and its sub-periods, and by sex.
Outputs (outputs/):
  observed_yearly_group_yll{_ex}.csv, observed_group_yll_per100k{_ex}.csv (period means, total_12_groups = territory rate),
  observed_weights{_ex}.csv; variants in outcome_variants.csv (long format: variant, territory, cause_group, yll, weight).
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
import pandas as pd

from _common import DATA, OUT, TERRITORIES, cause_groups, period_table, std_yll, weights_from

G = cause_groups()
deaths = pd.read_csv(DATA / "cepidc_chapter_deaths_by_group.csv")
pop = pd.read_csv(DATA / "insee_population_cepidc_classes_2001_2023.csv")
dsex = pd.read_csv(DATA / "cepidc_chapter_deaths_by_group_sex.csv")
psex = pd.read_csv(DATA / "insee_population_cepidc_classes_sex_2001_2023.csv")


def save(yearly, suffix):
    yearly.to_csv(OUT / f"observed_yearly_group_yll{suffix}.csv", index=False)
    tab = period_table(yearly)
    tab.round(3).to_csv(OUT / f"observed_group_yll_per100k{suffix}.csv")
    weights_from(tab).round(6).to_csv(OUT / f"observed_weights{suffix}.csv")
    return tab


prim = save(std_yll(deaths, pop, "years_lost_to_75"), "")
alt = save(std_yll(deaths, pop, "e_x_gbd2019_frontier"), "_ex")

# ---- variants (same definition, other periods / sexes / Mayotte registration scenarios) ----
variants = {
    "P1 common period 2014-2023": dict(years=range(2014, 2024)),
    "P2 pre-pandemic 2014-2019": dict(years=range(2014, 2020)),
    "P3 pandemic 2020-2023": dict(years=range(2020, 2024)),
}
rows = []


def add(name, tab):
    w = weights_from(tab)
    for t in tab.index:
        for g in G:
            rows.append(dict(variant=name, territory=t, cause_group=g, yll_std_per100k=tab.loc[t, g], weight=w.loc[t, g],
                             territory_rate=tab.loc[t, "total_12_groups"], first=tab.loc[t, "first"], last=tab.loc[t, "last"]))


add("P0 main analysis", prim)
add("E1 GBD e(x) life loss", alt)
for name, kw in variants.items():
    add(name, period_table(std_yll(deaths, pop, "years_lost_to_75", years=kw["years"])))
for sex in ("Men", "Women"):
    d = dsex[dsex.sex == sex].drop(columns="sex")
    p = psex[psex.sex == sex].drop(columns="sex")
    add(f"S {sex.lower()}", period_table(std_yll(d, p, "years_lost_to_75")))

# Mayotte registration-completeness scenarios (assumptions, not estimates): recorded deaths are inflated before the
# rates are computed; only Mayotte changes. M1: deaths < 1 year x 1.5. M2: all deaths x 1.25 (level only).
# M3: deaths < 1 year x 1.5 and, at all ages, perinatal, infectious and external-cause deaths x 1.25 (deaths outside
# health facilities assumed under-recorded); changes level and cause composition.
def mayotte(mult):
    d = deaths.astype({"deaths": float})
    m = d.territory.eq("Mayotte")
    d.loc[m, "deaths"] = d.loc[m, "deaths"] * d.loc[m].apply(mult, axis=1)
    return period_table(std_yll(d, pop, "years_lost_to_75"))


add("M1 Mayotte infant deaths x1.5", mayotte(lambda r: 1.5 if r.age_class == "< 1" else 1.0))
add("M2 Mayotte all deaths x1.25", mayotte(lambda r: 1.25))
add("M3 Mayotte infant x1.5 + perinatal/infectious/external x1.25",
    mayotte(lambda r: (1.5 if r.age_class == "< 1" else 1.0) * (1.25 if r.cause_group in ("Perinatal", "Infectious", "External") else 1.0)))
v = pd.DataFrame(rows)
v.round(6).to_csv(OUT / "outcome_variants.csv", index=False)

print("PRIMARY outcome: standardised chapter-level premature YLL per 100,000 (years lost to 75), period means")
print(prim.round(1).to_string())
print("\nGBD e(x) definition: totals")
print(alt[["total_12_groups"]].round(1).T.to_string())
print("\nTerritory rates by variant")
print(v.drop_duplicates(["variant", "territory"]).pivot(index="territory", columns="variant", values="territory_rate").loc[TERRITORIES].round(0).to_string())
