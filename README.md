# NB / SCB / GA decomposition - reproducibility package

Manuscript: "Non-behavioral, behaviorally constrained, and genuinely agentic avoidable premature mortality across five French overseas territories: a comparative analysis" (Frontiers in Public Health, MS ID 2072959).

## IMPORTANT - read first
* `src/nbscbga/` and `scripts/` are a **documented reference re-implementation** of the model as it is described in the manuscript. They are **not the authors' original analysis code** and have **not been validated against it**.
* The authors must either (a) replace these files with their original scripts, or (b) run both and show that they agree, before archiving this package as "the code used for the analysis".
* Input data that are not in the manuscript (CepiDc death counts, GBD parameter bounds, e(x) values, Reunion weights, standard deviations of poverty, random seed) are **templates to fill in**, not data.
* `tests/verify_manuscript_numbers.py` needs no external data. It recomputes numbers printed in the manuscript and lists those that do not reproduce.

## Layout
| path | content |
|---|---|
| `src/nbscbga/` | yll.py (allocation, crude YLL, ESP2013 standardisation), montecarlo.py (f = base + alpha x poverty draws), costs.py (VSLY) |
| `scripts/01_build_yll.py` | YLL by territory / cause / year, cause weights |
| `scripts/02_run_montecarlo.py` | NB+SCB (A+B), B, C, ratio to France (shared alpha draws) |
| `scripts/03_costs.py` | welfare cost, standardised-rate basis and crude-YLL basis |
| `scripts/06_figure2_combined.py` | draws Figure 2 (A, B, C with 95% intervals; five territories + France) from `data/table2_decomposition.csv` (values of Table 2, not recomputed) |
| `original_scripts_as_provided/` | the authors' own analysis scripts, unmodified, with a README on version status |
| `Supplementary_Tables.xlsx` | supplementary tables S1-S7 and checks |
| `tests/test_model_synthetic.py` | model integrity tests on synthetic inputs |
| `tests/verify_manuscript_numbers.py` | arithmetic consistency of Tables 1-3, S1, Figure 3, chlordecone |
| `config/` | settings.json (n_draws, seed, VSLY, clipping), ESP2013 weights, territory table, templates |
| `data/` | `manuscript_reported_values.csv` (values printed in the paper) and `README.md` (input schemas) |

## Figures
Figure 2 replaces former Figures 2 and 4 (revision). `python scripts/06_figure2_combined.py` redraws it.

## Run
```
pip install -r requirements.txt
python tests/test_model_synthetic.py
python tests/verify_manuscript_numbers.py     # writes outputs/verification_report.csv
# after filling data/ and config/ templates and setting "seed":
bash run_all.sh
```

## Model summary (as in the manuscript)
f(g,t) = base(g) + alpha(g) x poverty(t); A = sum w_g base_g; B = sum w_g alpha_g poverty; NB+SCB = A + B; C = 1 - f.
base ~ U(lo,hi) by GBD region; alpha ~ U(lo,hi) shared across territories; poverty ~ N(mu, sd), resampled (or clipped) to [0,1];
10,000 draws; the territory and France share the same alpha draws when ratios are computed; cost = standardised rate x population x f x VSLY (EUR 135,000 per YLL).

## Licence
AUTHORS: choose a licence (e.g. MIT for code, CC-BY 4.0 for data tables) and add a LICENSE file.
