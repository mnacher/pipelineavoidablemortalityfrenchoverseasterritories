#!/usr/bin/env bash
# Rebuild every number, table and figure. Raw files are NOT redistributed (CepiDc and INSEE terms): download them as
# described in README.md and give their paths below, or skip steps 00-01 (the parsed CSVs in data/ are included).
set -euo pipefail
cd "$(dirname "$0")"
# Optional: raw inputs
#   CEPIDC_ANTILLES_GUYANE  CepiDc export, Guadeloupe + Martinique + French Guiana (xlsx)
#   CEPIDC_REUNION_MAYOTTE  CepiDc export, Reunion + Mayotte (xlsx)
#   CEPIDC_FRANCE           CepiDc export, mainland France (xlsx)
#   INSEE_POP               INSEE 'estim-pop-dep-sexe-aq-1975-2025.xlsx'
if [[ -n "${CEPIDC_ANTILLES_GUYANE:-}" && -n "${CEPIDC_REUNION_MAYOTTE:-}" && -n "${CEPIDC_FRANCE:-}" ]]; then
  python3 -I scripts/00_parse_cepidc_raw.py "$CEPIDC_ANTILLES_GUYANE" "$CEPIDC_REUNION_MAYOTTE" "$CEPIDC_FRANCE"
fi
if [[ -n "${INSEE_POP:-}" ]]; then python3 -I scripts/01_extract_insee_population.py "$INSEE_POP"; fi
mkdir -p outputs
for s in 02_observed_weights 03_run_model 04_sensitivity 05_slope_check 06_figures 07_french_guiana_restricted 09_restricted_outcome 08_supplementary_workbook; do
  echo "== $s"; python3 -I scripts/$s.py
done
python3 -I tests/test_pipeline.py
