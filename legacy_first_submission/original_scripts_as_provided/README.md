# Original analysis scripts, as provided by the authors (unmodified)

| file | note |
|---|---|
| analysis_nba_final.py, analysis_nba_corrected.py, analysis_nba_annotated.py | successive versions of the NB/SCB/GA Monte Carlo analysis |
| analysis_domtom_reproducibility.py | five-territory script with parameter tables, regression and costs |
| avoidable_mortality_replication.py | companion French Guiana / France replication script |

Status: these files are copied unchanged. They are NOT the same parameter set in every case: the output of
analysis_domtom_reproducibility.py (seed 42, 10,000 draws) gives France 29.3% [25.5-33.0], Martinique ratio x1.53 and r = 0.978,
while the manuscript reports 30.3% [26.9-33.7], x1.36 and r = 0.972 (regression R2) / 0.977 (r). Territory values also differ
(script: Guadeloupe 40.5%, Mayotte 64.7%; manuscript: 37.2% and 75.3%). The authors must state which version produced
the submitted tables before this package is archived. The reference re-implementation in src/ and scripts/01-05 is separate.
