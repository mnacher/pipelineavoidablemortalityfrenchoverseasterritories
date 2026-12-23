# Pipeline v2 - NB/SCB/residual decomposition of avoidable premature mortality, five French overseas territories

Companion code of the manuscript "Non-behavioral, behaviorally constrained, and residual avoidable premature mortality across five
French overseas territories" (Frontiers in Public Health, MS 2072959), round-2 revision. Version 2.0, 22 December 2026.

## Why this is a rebuild, not an update

The numbers of the first submission came from an earlier version of the analysis script that could not be located when the
reviewers asked for a reproducible pipeline. A September 2026 script (`analysis_domtom_reproducibility.py`) was found, but it
contained inputs that were not documented or were inconsistent with the manuscript. We therefore **rebuilt the whole analysis
from scratch from the raw CepiDc and INSEE files and one parameter folder (`config/`)**. Everything in `outputs/` is produced by
`scripts/` from `data/` + `config/`, nothing is typed into the code, and `tests/` checks it. **v2 supersedes the numbers of the
first submission; none of the first-submission outputs is reused except the five inputs marked FROZEN below.**

## What was changed relative to the first submission, and why

| Item | First submission | v2 | Reason |
|---|---|---|---|
| Cause-group weights | one French Guiana distribution applied to every territory | each territory's own observed distribution of age-standardised YLL by cause group, from CepiDc deaths by age (2001-2023; Mayotte 2014-2023) | reviewer 1: allocation by age/cause; former approach is kept as scenario V1 |
| Poverty rates | 19.0/19.2/39.0/53.3/77.0/14.4 % (mixed definitions: local threshold for the Antilles, national elsewhere) | 33/34/42/53/77/14 %, one definition: 60 % of the national median, 2017 (Insee Premiere 1804) | the earlier Antilles values used a local threshold; kept as scenario V3 |
| Poverty SD | undocumented | 1.5/1.5/2.0/3.0/4.0/1.0 points, **assumed**, flagged | no published SE; V4 doubles them |
| Parameter bounds (base, alpha per cause group) | undocumented | unchanged numbers (`config/parameter_bounds.csv`), now labelled **author assumptions**: no derivation exists in any file or earlier conversation | provenance unknown; V5/V6 scale alpha by 0.8/1.2 |
| Mayotte period | 2011-2023 | 2014-2023 (CepiDc includes Mayotte residents from 2014) | reviewer / data availability |
| Random numbers | one global stream | one independent stream per territory (`default_rng([42, k])`), France drawn once for all ratios | ratios are computed draw by draw, intervals are consistent |
| Costs | different populations in Antilles | all from Table 1 population x YLL rate x fraction x VSLY 135,000 EUR | reviewer 3 |
| Component C | "genuinely agentic" | "residual" | reviewer |

## Inputs: what is data, what is an author assumption, what is frozen

* **DATA (recomputed here):** CepiDc deaths <75 years by chapter-level cause group and 7 age classes (`data/cepidc_chapter_deaths_by_group.csv`,
  from the three CepiDc exports) and INSEE population estimates by 5-year age group (`data/insee_population_cepidc_classes_2001_2023.csv`).
* **AUTHOR ASSUMPTIONS (`config/`):** base and alpha uniform ranges for 12 cause groups x 6 territories (`parameter_bounds.csv`); poverty standard deviations
  (`poverty_inputs.csv`); the +2.0 point chlordecone adjustment (scenario V2). These are not estimated from data; the slope check (step 05) shows
  that the assumed alpha ordering is *not* supported by the observed cross-territory slopes (Spearman 0.1, 12 groups, 6 territories - descriptive only).
* **FROZEN (first-submission values; cannot be recomputed from the files supplied):** standardised avoidable YLL rate per territory
  (8,800 / 8,266 / 9,277 / 8,282 / 9,513 / 7,995 per 100,000), populations (355 / 380 / 870 / 287 / 305 / 63,500 thousand), GDP, median age
  (`config/territory_inputs.csv`). The YLL levels are not comparable with the chapter-level all-cause totals computed in step 02
  (definition/GBD anchoring unresolved) - AUTHORS must confirm their definition and period (Mayotte was labelled 2011-2023).

## Model (step 03; `scripts/_common.py::simulate`)

For territory t and cause group g (weights w_g = share of observed standardised YLL): f_g = clip(base_g + alpha_g x poverty_t, 0, 1), base_g ~ U(base_lo, base_hi), alpha_g ~ U(alpha_lo, alpha_hi), poverty_t ~ N(rate, SD) clipped to [0,1].
NB+SCB = sum_g w_g f_g; A = sum_g w_g base_g; B = NB+SCB - A (absorbs clipping); C = 1 - NB+SCB (residual). 10,000 draws, seed 42.
Ratio = (NB+SCB x YLL)_territory / (NB+SCB x YLL)_France per draw. Cost (M EUR/yr) = fraction x YLL per 100,000 / 1e5 x population x 135,000 EUR / 1e6.
Weights are all-cause chapter-level (not restricted to avoidable codes) - a limitation (see Supplementary Table S8 for the French Guiana restricted mapping).

**Territory-specific alpha (found while rebuilding).** `parameter_bounds.csv`, taken from the September script, contains alpha ranges that
differ by territory (France lowest, French Guiana highest, e.g. Circulatory 0.10-0.22 in France vs 0.28-0.56 in French Guiana), as well as
region-specific base ranges. The first-submission manuscript stated that alpha was identical across territories. The two statements cannot both
hold; v2 keeps the file as it is and the manuscript now describes it. Scenario V8 imposes the same (mean) alpha bounds in all territories:
NB+SCB then becomes 44.7 / 44.7 / 43.8 / 53.8 / 59.2 % (Martinique ... Mayotte) and 28.6 % for France, i.e. part of the French Guiana and Mayotte
excess in the main analysis comes from the territory-specific alpha assumption, not from poverty alone.

**Common base ranges, France Component A (round 2, second reviewer-driven check).** Scenarios V9 (base bounds identical in all territories), V10
(base and alpha bounds identical) and V11a/V11b (mainland France base bounds x0.8 / x1.2) isolate how much of the gradient is built into the region-specific parameter
ranges. With common base and alpha bounds (V10): 43.1 / 43.6 / 44.3 / 50.3 / 54.8 % (Martinique ... Mayotte); French Guiana and Mayotte stay 6-12 points above the other three,
but mainland France, given the same common ranges, rises to 36.7 % and the ratios fall to x1.24-1.79. Scaling France's base ranges by 0.8 / 1.2 moves France to 21.9 / 32.1 %
(Martinique ratio x2.24 / x1.54): the ratios depend strongly on the France parameter profile.

**Labels.** AMR-B, EUR-A and AFR-D are the WHO comparative-risk-assessment subregion names (Ezzati et al. 2004), used here as *proxy profile labels assigned by the
authors*; they are not official WHO or GBD classifications of these territories. Mainland France belongs to the WHO subregion EUR-A (the September script called
its parameters "EUR-B"); the numerical ranges are the authors' own assumptions, not WHO EUR-A estimates.

## Run

```
pip install -r requirements.txt
./run_all.sh        # steps 02-06 + tests from the included data/*.csv; add raw files (env vars in run_all.sh) to also run steps 00-01
```

| Step | Script | Produces |
|---|---|---|
| 00 | `00_parse_cepidc_raw.py` | `data/cepidc_chapter_deaths_by_group.csv` (needs the 3 raw CepiDc xlsx: wonder-type export, chapter level, both sexes, ages <1...65-74, 2001-2023) |
| 01 | `01_extract_insee_population.py` | `data/insee_population_cepidc_classes_2001_2023.csv` (needs INSEE `estim-pop-dep-sexe-aq-1975-2025.xlsx`) |
| 02 | `02_observed_weights.py` | observed group YLL and weights (primary: years lost to age 75; `_ex`: GBD e(x), scenario V7) |
| 03 | `03_run_model.py` | Table 1, Table 2, Table 3, regression |
| 04 | `04_sensitivity.py` | V0-V11 scenarios (internal codes, not the manuscript's Tables S1-S9), same random streams |
| 05 | `05_slope_check.py` | observed cross-territory slope per cause group vs assumed alpha |
| 06 | `06_figures.py` | Figures 2 and 3 |
| 07 | `07_french_guiana_restricted.py` | French Guiana chapter-level vs OECD/Eurostat-restricted definition (Supplementary Table S8); heading-level deaths from the CepiDc French Guiana shortlist export |

Raw CepiDc and INSEE files are not redistributed here; the parsed CSVs are. Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, matplotlib 3.11.

## Main results (outputs/table2_decomposition.csv)

NB+SCB % [95% simulation interval]: Martinique 44.5 [39.9-49.1]; Guadeloupe 44.4 [39.9-48.9]; Reunion 44.1 [39.8-48.5]; French Guiana 58.9 [53.5-64.4]; Mayotte (2014-2023) 62.4 [56.9-68.3]; mainland France 27.0 [23.3-30.7].
Cross-territory regression NB+SCB = 29.1 + 0.46 x poverty %, R2 = 0.84 (five territories; 0.972 in the first submission).
The three territories Martinique, Guadeloupe and Reunion are indistinguishable in this model although their poverty rates differ (33-42 %).

## Limitations that remain

Parameter ranges are assumptions; poverty SDs are assumed; a single poverty value per territory for 2001-2023; YLL levels are frozen; chapter-level groups
overcount avoidable deaths; Mayotte death registration is incomplete; the model allocates, it does not estimate intervention effects.

Licence: MIT (see `LICENSE`). Archived version: https://doi.org/10.5281/zenodo.25571356
