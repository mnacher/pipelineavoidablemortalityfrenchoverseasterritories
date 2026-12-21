#!/usr/bin/env bash
# Full pipeline. Requires data/ inputs and config/{parameters,age_inputs}.csv completed (see README).
set -euo pipefail
cd "$(dirname "$0")"
python tests/test_model_synthetic.py
python tests/verify_manuscript_numbers.py
python scripts/01_build_yll.py
python scripts/02_run_montecarlo.py
python scripts/03_costs.py
python scripts/06_figure2_combined.py
# AUTHORS: add the scripts that draw Figures 1 and 3 and Tables 1-3 / S1-S2 here.
# optional: python scripts/04_sensitivity_age_profile.py   # needs data/population_age_fractions_alt_*.csv
