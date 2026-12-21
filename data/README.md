# Input data (AUTHORS: add the files below before archiving)

Aggregate public statistics only; no individual-level data. Describe the source, extraction date and
terms of use of each file in your archive's README.

| file | columns | source |
|---|---|---|
| cepidc_deaths.csv | territory, year, cause_group, deaths | CepiDc (Inserm) cause-of-death tables, deaths <75 y, avoidable causes mapped to the twelve groups |
| population_annual.csv | territory, year, population | INSEE annual population estimates |
| population_age_fractions.csv | territory, age_class (<1, 1-24, 25-34, 35-44, 45-54, 55-64, 65-74), fraction | INSEE RP2019 / RP2020 age tables |
| (config) age_inputs.csv | age_class, e_x_years | GBD 2019 frontier life expectancy (state the table and the age assigned to each class) |
| (config) parameters.csv | see config/parameters_TEMPLATE.csv | GBD 2019 comparative risk assessment and cited literature |

GBD data: check IHME's terms of use before redistributing downloaded files; if redistribution is not
allowed, archive the extraction settings and only the derived PAF values used.

`manuscript_reported_values.csv` holds the numbers printed in the submitted manuscript (Tables 1-3,
S1) and is used only by tests/verify_manuscript_numbers.py.
