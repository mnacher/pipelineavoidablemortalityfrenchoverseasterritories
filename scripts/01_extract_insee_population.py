"""Step 1 - population denominators from INSEE.

Input  : INSEE workbook "Estimation de population par departement, sexe et age quinquennal - Annees 1975 a 2025"
         (https://www.insee.fr/fr/statistiques/8331297 ; the 2026 edition is https://www.insee.fr/fr/statistiques/8721456).
         One sheet per year; col 0 = department code, col 1 = name, cols 2-21 = 'Ensemble' by 5-year age group (0-4 ... 95+).
Output : data/insee_population_cepidc_classes_2001_2023.csv   (territory, year, age_class, population), both sexes
         data/insee_population_cepidc_classes_sex_2001_2023.csv (territory, year, age_class, sex, population)  [v3]
         data/insee_population_totals_2001_2023.csv (territory, year, population_all_ages, population_0_74, median_age)  [v3]
         Columns: 'Ensemble' 2-21 (0-4 ... 95+) and 22 (total); 'Hommes' 23-42 and 43; 'Femmes' 44-63 and 64.
         Population at 1 January of the year (approximation of the mid-year population).
         INSEE gives 5-year groups, so CepiDc classes '< 1' and '1-24' are merged into one '0-24' class.
         Mainland France = 'France metropolitaine et DOM' minus 'DOM'. Mayotte exists in the file from 2014 only.

Usage  : python scripts/01_extract_insee_population.py estim-pop-dep-sexe-aq-1975-2025.xlsx
"""
import sys

import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import DATA

ROWS = {"971": "Guadeloupe", "972": "Martinique", "973": "French Guiana", "974": "Reunion", "976": "Mayotte"}
CLASSES = {"0-24": range(0, 5), "25-34": range(5, 7), "35-44": range(7, 9), "45-54": range(9, 11),
           "55-64": range(11, 13), "65-74": range(13, 15)}      # indices of the 5-year groups 0-4 ... 70-74


def median_age(v):
    """Median age from 20 five-year groups (0-4 ... 95+), linear interpolation within the group that holds the median."""
    half, cum = v.sum() / 2, 0.0
    for i, n in enumerate(v):
        if cum + n >= half:
            return 5 * i + 5 * (half - cum) / n
        cum += n


def main(path):
    x = pd.ExcelFile(path)
    rows, tot = [], []
    for sh in x.sheet_names:
        if not (sh.isdigit() and 2001 <= int(sh) <= 2023):
            continue
        d = x.parse(sh, header=None)
        code = d[0].astype(str).str.strip()
        name = d[1].astype(str).str.strip()
        def vec(mask, start=2):
            r = d[mask]
            assert len(r) == 1, (sh, r.shape)
            return r.iloc[0, start:start + 21].astype(float).values     # 20 five-year groups 0-4 ... 95+, then total
        fm_mask = name.str.startswith("France métropolitaine et DOM") | code.str.startswith("France métropolitaine et DOM")
        dom_mask = name.eq("DOM") | code.eq("DOM")
        for sex, start in (("Both", 2), ("Men", 23), ("Women", 44)):
            series = {t: vec(code.eq(c), start) for c, t in ROWS.items() if code.eq(c).any()}
            series["France"] = vec(fm_mask, start) - vec(dom_mask, start)
            for t, v in series.items():
                assert abs(v[:20].sum() - v[20]) < 1.5, (sh, t, sex)
                for c, idx in CLASSES.items():
                    rows.append(dict(territory=t, year=int(sh), age_class=c, sex=sex, population=float(sum(v[i] for i in idx))))
                if sex == "Both":
                    tot.append(dict(territory=t, year=int(sh), population_all_ages=float(v[20]), population_0_74=float(v[:15].sum()),
                                    median_age=median_age(v[:20])))
    out = pd.DataFrame(rows).sort_values(["territory", "year", "sex", "age_class"])
    out[out.sex == "Both"].drop(columns="sex").to_csv(DATA / "insee_population_cepidc_classes_2001_2023.csv", index=False)
    out[out.sex != "Both"].to_csv(DATA / "insee_population_cepidc_classes_sex_2001_2023.csv", index=False)
    pd.DataFrame(tot).sort_values(["territory", "year"]).to_csv(DATA / "insee_population_totals_2001_2023.csv", index=False)
    print(out.groupby("territory").year.agg(["min", "max"]))


if __name__ == "__main__":
    main(sys.argv[1])
