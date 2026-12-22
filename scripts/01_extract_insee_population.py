"""Step 1 - population denominators from INSEE.

Input  : INSEE workbook "Estimation de population par departement, sexe et age quinquennal - Annees 1975 a 2025"
         (https://www.insee.fr/fr/statistiques/8331297 ; the 2026 edition is https://www.insee.fr/fr/statistiques/8721456).
         One sheet per year; col 0 = department code, col 1 = name, cols 2-21 = 'Ensemble' by 5-year age group (0-4 ... 95+).
Output : data/insee_population_cepidc_classes_2001_2023.csv   (territory, year, age_class, population)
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


def main(path):
    x = pd.ExcelFile(path)
    rows = []
    for sh in x.sheet_names:
        if not (sh.isdigit() and 2001 <= int(sh) <= 2023):
            continue
        d = x.parse(sh, header=None)
        code = d[0].astype(str).str.strip()
        name = d[1].astype(str).str.strip()
        def vec(mask):
            r = d[mask]
            assert len(r) == 1, (sh, r.shape)
            return r.iloc[0, 2:17].astype(float).values              # 0-4 ... 70-74, 'Ensemble'
        series = {t: vec(code.eq(c)) for c, t in ROWS.items() if code.eq(c).any()}
        dom = vec(name.eq("DOM") | code.eq("DOM"))
        fm = vec(name.str.startswith("France métropolitaine et DOM") | code.str.startswith("France métropolitaine et DOM"))
        series["France"] = fm - dom
        for t, v in series.items():
            for c, idx in CLASSES.items():
                rows.append(dict(territory=t, year=int(sh), age_class=c, population=float(sum(v[i] for i in idx))))
    out = pd.DataFrame(rows).sort_values(["territory", "year", "age_class"])
    out.to_csv(DATA / "insee_population_cepidc_classes_2001_2023.csv", index=False)
    print(out.groupby("territory").year.agg(["min", "max"]))


if __name__ == "__main__":
    main(sys.argv[1])
