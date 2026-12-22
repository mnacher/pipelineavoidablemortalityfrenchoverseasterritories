"""Step 0 - parse the raw CepiDc-Inserm open-data extracts into one tidy table.

Input  : the three CepiDc xlsx extracts (sheet 'Donnees'), downloaded by the authors from the CepiDc
         open-data query tool: underlying cause of death, European shortlist (2012), counts of deaths
         ('Effectifs de deces'), by year of death, place of residence, 10-year age class, sex and cause.
Output : data/cepidc_chapter_deaths_by_group.csv  (territory, year, age_class, cause_group, deaths)
         Only chapter-level headings of the twelve cause groups, ages < 75, both sexes added, 2001-2023.

Usage  : python scripts/00_parse_cepidc_raw.py FILE_GUADELOUPE_MARTINIQUE_GUYANE.xlsx FILE_REUNION_MAYOTTE.xlsx FILE_MAINLAND.xlsx
"""
import re
import sys

import pandas as pd

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # scripts/ on the path (also in isolated mode)
from _common import CFG, DATA

TERR = {"Guadeloupe": "Guadeloupe", "Martinique": "Martinique", "Guyane": "French Guiana",
        "La Réunion": "Reunion", "Mayotte": "Mayotte", "France métropolitaine": "France"}
AGES = ["< 1", "1-24", "25-34", "35-44", "45-54", "55-64", "65-74"]


def read(path):
    d = pd.read_excel(path, sheet_name="Données")
    d = d.rename(columns={"regdom_libelle": "place", "lieu_de_domicile": "place", "classe_d_age_de_10_ans": "age",
                          "annee_de_deces": "year", "cause_initiale_de_deces": "cause", "valeur": "n"})
    return d[["year", "place", "age", "sexe", "cause", "indicateur", "n"]]


def main(paths):
    d = pd.concat([read(p) for p in paths], ignore_index=True)
    groups = pd.read_csv(CFG / "cause_groups.csv")
    code2grp = dict(zip(groups.chapter_code.astype(str), groups.group))
    m = d.cause.astype(str).str.extract(r"^(\d{1,2})\.\s")[0]          # chapter-level headings only ("1. ...", not "2.1.3 ...")
    d = d.assign(code=m)[m.isin(code2grp) & d.indicateur.eq("Effectifs de décès") & d.age.isin(AGES)
                         & d.sexe.isin(["Hommes", "Femmes"]) & d.year.between(2001, 2023)].copy()
    d["territory"] = d.place.map(TERR)
    assert d.territory.notna().all(), d.place.unique()
    d["cause_group"] = d.code.map(code2grp)
    d["n"] = pd.to_numeric(d.n, errors="coerce")
    print("non-numeric counts set to missing:", int(d.n.isna().sum()))
    key = ["territory", "year", "age", "sexe", "cause_group"]
    assert not d.duplicated(key).any(), "duplicate rows across extracts"
    out = (d.groupby(["territory", "year", "age", "cause_group"], as_index=False)["n"].sum(min_count=1)
             .rename(columns={"age": "age_class", "n": "deaths"}))
    out.to_csv(DATA / "cepidc_chapter_deaths_by_group.csv", index=False)
    print(out.groupby("territory").year.agg(["min", "max"]), "\nrows:", len(out))


if __name__ == "__main__":
    main(sys.argv[1:])
