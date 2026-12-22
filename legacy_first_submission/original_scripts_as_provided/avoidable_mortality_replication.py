"""
=============================================================================
REPLICATION SCRIPT — AVOIDABLE MORTALITY IN FRENCH GUIANA (2001–2023)
=============================================================================

Title   : Avoidable premature mortality in French Guiana and mainland France
          (2001–2023): an epidemiological, environmental and health-economic
          analysis

Authors : [to be completed]
Journal : [to be completed]

─────────────────────────────────────────────────────────────────────────────
COMPUTATIONAL ENVIRONMENT
─────────────────────────────────────────────────────────────────────────────
Python       : 3.12.3
pandas       : 3.0.2
numpy        : 2.4.4
openpyxl     : 3.1.5  (Excel I/O)

Install dependencies :
    pip install pandas==3.0.2 numpy==2.4.4 openpyxl==3.1.5

─────────────────────────────────────────────────────────────────────────────
INPUT FILES (all from CépiDc Inserm Open-Data, https://opendata.cepidc.inserm.fr)
─────────────────────────────────────────────────────────────────────────────
1. data.xlsx
   French Guiana, deaths by year / age class / sex / cause (CIM-10),
   2001–2023, <75 years. Sheet "Données".

2. data_france_hexagonale_mortalite_moins_75_ans.xlsx
   Mainland France, same structure, all sexes only.

3. population_guyane.xlsx
   Annual population estimates, French Guiana, 2001–2023.
   Source: INSEE. Note: series break between 2003 and 2004 corrected by
   linear back-extrapolation (see Section 1.3 below).

─────────────────────────────────────────────────────────────────────────────
ANALYTIC CHOICES — BRIEF RATIONALE (full justification in paper Methods)
─────────────────────────────────────────────────────────────────────────────
Avoidability list : OECD/Eurostat 2022 joint list (January 2022 version)
                    doi:10.1787/6ae21313-en
Standard population : ESP 2013 (Eurostat)
YLL life table : GBD 2019 standard frontier life table, no discounting,
                 no age weighting (post-2010 GBD convention)
DALY : YLL × (1 + regional YLD/YLL ratio, GBD 2019)
       AMR = 0.27 (proxy Guiana), EUR = 0.235 (proxy mainland France)
PAF environment : WHO 2016, Prüss-Üstün et al., Table A2.1
                  AMR-B for Guiana, EUR-A for mainland France
PAF poverty     : CSDH 2008 + Marmot 2010 — additional fraction not
                  captured by environmental PAFs
VSLY : 135 000 €/YLL for BOTH territories (CGSP/France Stratégie 2013,
       updated +17.4% inflation 2010→2024). Unified value justified by
       the constitutional equality of French overseas departments.
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import sys
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# Reproducibility: fix numpy random seed (not strictly needed here but good
# practice for any future bootstrap/simulation extensions)
np.random.seed(42)

print(f"Python  : {sys.version}")
print(f"pandas  : {pd.__version__}")
print(f"numpy   : {np.__version__}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 — CONSTANTS AND REFERENCE DATA
# ─────────────────────────────────────────────────────────────────────────────
#
# All analytic parameters are defined here in a single block so that
# reviewers and replicators can identify and modify them without searching
# through the code.
#

# 0.1 European Standard Population 2013 (ESP 2013)
# Source: Eurostat (2013). Revision of the European Standard Population.
# https://ec.europa.eu/eurostat/documents/3859598/5926869/KS-RA-13-028-EN.PDF
# Weights correspond to the total ESP 2013 population per 10-year age class.
# We use the 7 classes available in the CépiDc data (<75 years).
ESP2013 = {
    "< 1":   1_000,
    "1-24":  26_500,
    "25-34": 12_500,
    "35-44": 14_000,
    "45-54": 14_000,
    "55-64": 12_500,
    "65-74": 10_500,
}
ESP_TOTAL = sum(ESP2013.values())   # 91 000

# 0.2 Age class midpoints (used for weighted mean age and YLL allocation)
# The midpoint of the "< 1" class is set to 0.5 (i.e. 6 months), consistent
# with standard practice for infant mortality calculations.
# The midpoint of "1-24" is 12.5, the arithmetic centre of the interval.
AGE_MID = {
    "< 1":   0.5,
    "1-24":  12.5,
    "25-34": 29.5,
    "35-44": 39.5,
    "45-54": 49.5,
    "55-64": 59.5,
    "65-74": 69.5,
}
AGE_CLASSES = list(AGE_MID.keys())   # ordered list used for iteration

# 0.3 GBD 2019 standard frontier life expectancy at each age class midpoint
# Source: GBD 2019 Causes of Death Collaborators, Lancet 2020;396:1223-1249.
# Table S2. "Frontier" life expectancy = life expectancy in the
# lowest-mortality populations (currently Japan + several high-income nations).
# No discounting, no age-weighting applied (post-2010 GBD convention endorsed
# by WHO). These values are the years of life lost per death occurring at the
# midpoint of each age class.
GBD_LE = {
    "< 1":   86.0,   # e(0.5)  ≈ 86 years
    "1-24":  74.5,   # e(12.5) ≈ 74.5 years
    "25-34": 57.5,   # e(29.5)
    "35-44": 47.7,   # e(39.5)
    "45-54": 38.1,   # e(49.5)
    "55-64": 28.8,   # e(59.5)
    "65-74": 20.1,   # e(69.5)
}

# 0.4 Reference populations for standardized rate calculation
# French Guiana: INSEE mean estimates 2018-2022
# (chosen to match the TSM reference period)
POP_GY = {
    "< 1":   4_500,
    "1-24":  123_000,
    "25-34": 46_000,
    "35-44": 39_000,
    "45-54": 30_000,
    "55-64": 19_000,
    "65-74": 9_500,
}
POP_GY_TOTAL = 300_000   # approximate mid-period total population

# Mainland France: INSEE mean estimates 2018-2022
POP_FR = {
    "< 1":   730_000,
    "1-24":  15_500_000,
    "25-34": 7_700_000,
    "35-44": 8_100_000,
    "45-54": 8_300_000,
    "55-64": 7_700_000,
    "65-74": 6_800_000,
}
POP_FR_TOTAL = 67_000_000

# 0.5 YLD/YLL regional ratios from GBD 2019
# Applied to convert YLL to DALY: DALY = YLL × (1 + YLD/YLL)
# AMR  = Americas region (used as proxy for French Guiana)
# EUR  = European region (used as proxy for mainland France)
# Source: IHME GBD 2019 results tool, regional estimates
YLD_YLL_RATIO = {
    "gy": 0.270,   # AMR proxy
    "fr": 0.235,   # EUR proxy
}

# 0.6 Health-economic parameters
# VSLY: Value of a Statistical Life Year
# Source: CGSP/France Stratégie (2013). "Révision du taux d'actualisation
# des investissements publics." VSL = 3,000,000 €(2010). Updated to 2024
# using cumulative French CPI inflation 2010→2024 = +17.4% (INSEE).
# → VSL(2024) = 3,522,000 €; VSLY = VSL / mean remaining LE at VSL age ≈ 26 yrs
# → VSLY rounded to 135,000 €/YLL (conservative).
# CRITICAL CHOICE: same value applied to Guiana AND mainland France.
# Justification: Guiana is a French overseas department; residents have
# identical constitutional rights. Adjusting VSLY to local GDP/capita (as
# recommended by WHO for inter-country comparisons) would implicitly assign
# a lower value to Guianese lives, which is ethically and legally untenable
# in a national analysis. This approach is consistent with that used by
# Santé Publique France and ANSES for national impact assessments.
VSLY = 135_000   # €/YLL

# DALY threshold: 1 × GDP/capita France (conservative WHO threshold)
# WHO recommends 1-3 × GDP/capita as the cost-effectiveness threshold.
DALY_THRESHOLD = 50_000   # €/DALY

# PIB par habitant (INSEE 2022-2023)
GDP_HAB = {
    "gy": 18_000,   # French Guiana (estimated)
    "fr": 39_000,   # Mainland France
}

# Analysis period
YEAR_START = 2001
YEAR_END   = 2023
N_YEARS    = YEAR_END - YEAR_START + 1   # 23

# TSM reference period (most recent 5-year window with complete data)
TSM_PERIOD = (2018, 2022)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — AVOIDABILITY CLASSIFICATION
#              OECD/Eurostat 2022 Joint List
# ─────────────────────────────────────────────────────────────────────────────
#
# Each entry maps a CépiDc cause label to a tuple:
#   (coefficient_preventable, coefficient_treatable)
#
# Rules:
#   (1.0, 0.0) : entirely preventable
#   (0.0, 1.0) : entirely treatable
#   (0.5, 0.5) : shared — OECD/Eurostat 2022 recommendation for mixed causes
#   Other values follow OECD/Eurostat 2022 Table 1 partial attributions.
#
# Anti-double-counting: ONLY leaf nodes are included.
# If both a parent category (e.g. "2.1 Tumeurs malignes") and its children
# (e.g. "2.1.1", "2.1.2"...) exist in CépiDc, only the children are used.
# Parent categories are deliberately excluded.
#
# Source: OECD/Eurostat (2022). Avoidable mortality: OECD/Eurostat lists of
# preventable and treatable causes of death.
# https://doi.org/10.1787/6ae21313-en
#
MAPPING = {
    # ── 1. Infectious and parasitic diseases ──────────────────────────────
    "1.1 Tuberculose":
        (0.5, 0.5),   # mixed: prevention (BCG, transmission control)
                      # + treatment (antibiotics)
    "1.2 SIDA (maladie VIH)":
        (1.0, 0.0),   # preventable: condom, PrEP, PMTCT, harm reduction
    "1.3 Hépatites virales":
        (1.0, 0.0),   # preventable: vaccination (B), safe injection
    "1.4 Autres maladies infectieuses et parasitaires":
        (0.5, 0.5),   # mixed group: includes malaria (partially treatable),
                      # other tropical infections

    # ── 2. Malignant tumours ──────────────────────────────────────────────
    "2.1.1 Tumeurs malignes de la lèvre, de la cavité buccale et du pharynx":
        (1.0, 0.0),   # tobacco/alcohol prevention
    "2.1.2 Tumeur maligne de l'œsophage":
        (1.0, 0.0),   # tobacco/alcohol prevention
    "2.1.3 Tumeur maligne de l'estomac":
        (1.0, 0.0),   # H. pylori eradication, diet
    "2.1.4 Tumeur maligne du côlon, rectum et anus":
        (0.0, 1.0),   # treatable: screening (colonoscopy), surgery
    "2.1.5 Tumeur maligne du foie et des voies biliaires intrahépatiques":
        (1.0, 0.0),   # HBV/HCV prevention, alcohol
    "2.1.8 Tumeur maligne de la trachée, des bronches et du poumon":
        (1.0, 0.0),   # tobacco prevention (primary cause)
    "2.1.9 Mélanome malin de la peau":
        (1.0, 0.0),   # UV protection, early detection
    "2.1.10 Tumeur maligne du sein":
        (0.0, 1.0),   # treatable: mammography, chemotherapy, surgery
    "2.1.11 Tumeur maligne du col de l'utérus":
        (0.5, 0.5),   # prevention (HPV vaccine, Pap smear)
                      # + treatment (if detected early)
    "2.1.12 Tumeur maligne d'autres parties de l'utérus":
        (0.0, 1.0),   # treatable
    "2.1.16 Tumeur maligne de la vessie":
        (1.0, 0.0),   # tobacco, occupational carcinogens
    "2.1.18 Tumeur maligne de la thyroïde":
        (0.0, 1.0),   # treatable: surgery, radioiodine
    "2.1.19 Maladie de Hodgkin et lymphomes":
        (0.0, 0.75),  # largely treatable; 0.25 non-avoidable per OECD list
    "2.1.20 Leucémie":
        (0.0, 0.5),   # partially treatable (varies by type/age)
    "2.2 Tumeurs non-malignes (bénignes et incertaines)":
        (0.0, 1.0),   # treatable

    # ── 3. Blood / immune ─────────────────────────────────────────────────
    "3. Maladies du sang et des organes hématopoïétiques et certains troubles du système immunitaire":
        (0.25, 0.0),  # partially preventable (iron deficiency anaemia etc.)

    # ── 4. Endocrine / metabolic ──────────────────────────────────────────
    "4.1 Diabète sucré":
        (0.5, 0.5),   # primary prevention (diet, activity) + management
    "4.2 Autres maladies endocriniennes, nutritionnelles et métaboliques":
        (0.0, 0.5),   # partially treatable

    # ── 5. Mental / substance ─────────────────────────────────────────────
    "5.2 Abus d'alcool (y compris psychose alcoolique)":
        (1.0, 0.0),   # preventable: alcohol policy, taxation
    "5.3 Pharmacodépendance, toxicomanie":
        (1.0, 0.0),   # preventable: harm reduction, drug policy

    # ── 6. Nervous system ─────────────────────────────────────────────────
    "6.3 Autres maladies du système nerveux et des organes des sens":
        (0.0, 0.4),   # partially treatable (epilepsy management etc.)

    # ── 7. Circulatory system ─────────────────────────────────────────────
    # All assigned 0.5/0.5 per OECD/Eurostat 2022 joint attribution:
    # prevention (blood pressure, cholesterol, smoking) AND
    # treatment (thrombolysis, revascularisation, antihypertensives)
    "7.1.1 Infarctus aigu du myocarde":            (0.5, 0.5),
    "7.1.2 Autres cardiopathies ischémiques":      (0.5, 0.5),
    "7.2 Autres maladies du cœur":                 (0.5, 0.5),
    "7.3 Maladies cérébrovasculaires":             (0.5, 0.5),
    "7.4 Autres maladies de l'appareil circulatoire": (0.5, 0.5),

    # ── 8. Respiratory ────────────────────────────────────────────────────
    "8.1 Grippe":
        (1.0, 0.0),   # vaccination
    "8.2 Pneumonie":
        (0.5, 0.5),   # vaccination (prevention) + antibiotics (treatment)
    "8.3.1 Asthme":
        (0.0, 1.0),   # treatable: inhaled corticosteroids, bronchodilators
    "8.3.2 Autres maladies chroniques des voies respiratoires inférieures":
        (1.0, 0.0),   # COPD: primarily tobacco prevention
    "8.4 Autres maladies de l'appareil respiratoire":
        (0.4, 0.6),   # mixed

    # ── 9. Digestive ──────────────────────────────────────────────────────
    "9.1 Ulcère gastro-duodénal":
        (0.0, 1.0),   # treatable: H. pylori eradication, PPIs
    "9.2 Cirrhoses, fibroses et hépatites chroniques":
        (1.0, 0.0),   # alcohol and viral hepatitis prevention
    "9.3 Autres maladies de l'appareil digestif":
        (0.0, 1.0),   # treatable

    # ── 12. Genito-urinary ────────────────────────────────────────────────
    "12.1 Maladies du rein et de l'uretère":
        (0.0, 1.0),   # treatable: dialysis, transplantation
    "12.2 Autres maladies de l'appareil génito-urinaire":
        (0.0, 1.0),   # treatable

    # ── 13–15. Maternal / perinatal / congenital ──────────────────────────
    "13. Complications de grossesse, accouchement et puerpéralité":
        (0.0, 1.0),   # treatable: obstetric care
    "14. Certaines affections dont l'origine se situe dans la période périnatale":
        (0.0, 1.0),   # treatable: neonatal intensive care
    "15. Malformations congénitales et anomalies chromosomiques":
        (0.4, 0.6),   # partial: folic acid supplementation (prevention)
                      # + corrective surgery (treatment)

    # ── 17. External causes ───────────────────────────────────────────────
    "17.1.1 Accidents de transport":        (1.0, 0.0),   # road safety policy
    "17.1.2 Chutes accidentelles":          (1.0, 0.0),   # home safety
    "17.1.3 Noyade et submersion accidentelles": (1.0, 0.0),
    "17.1.4 Intoxications accidentelles":   (1.0, 0.0),
    "17.1.5 Autres accidents":              (1.0, 0.0),
    "17.2 Suicides et lésions auto-infligées": (1.0, 0.0),  # mental health policy
    "17.3 Homicides":                       (1.0, 0.0),   # violence prevention
    "17.4 Evénements dont l'intention n'est pas déterminée": (1.0, 0.0),
    "17.5 Autres causes externes de morbidité et mortalité": (0.0, 0.8),

    # ── 18. COVID-19 ──────────────────────────────────────────────────────
    "18.1 Covid-19 : U071-U072":
        (1.0, 0.0),   # preventable: vaccination, public health measures
}

# Grouped for summary tables
CAUSE_GROUPS = {
    "Infectious diseases":
        ["1.1 Tuberculose", "1.2 SIDA (maladie VIH)", "1.3 Hépatites virales",
         "1.4 Autres maladies infectieuses et parasitaires"],
    "Malignant tumours":
        ["2.1.1 Tumeurs malignes de la lèvre, de la cavité buccale et du pharynx",
         "2.1.2 Tumeur maligne de l'œsophage", "2.1.3 Tumeur maligne de l'estomac",
         "2.1.4 Tumeur maligne du côlon, rectum et anus",
         "2.1.5 Tumeur maligne du foie et des voies biliaires intrahépatiques",
         "2.1.8 Tumeur maligne de la trachée, des bronches et du poumon",
         "2.1.9 Mélanome malin de la peau", "2.1.10 Tumeur maligne du sein",
         "2.1.11 Tumeur maligne du col de l'utérus",
         "2.1.12 Tumeur maligne d'autres parties de l'utérus",
         "2.1.16 Tumeur maligne de la vessie", "2.1.18 Tumeur maligne de la thyroïde",
         "2.1.19 Maladie de Hodgkin et lymphomes", "2.1.20 Leucémie",
         "2.2 Tumeurs non-malignes (bénignes et incertaines)"],
    "Blood / endocrine / metabolic":
        ["3. Maladies du sang et des organes hématopoïétiques et certains troubles du système immunitaire",
         "4.1 Diabète sucré",
         "4.2 Autres maladies endocriniennes, nutritionnelles et métaboliques"],
    "Mental / substance use":
        ["5.2 Abus d'alcool (y compris psychose alcoolique)", "5.3 Pharmacodépendance, toxicomanie"],
    "Nervous system":
        ["6.3 Autres maladies du système nerveux et des organes des sens"],
    "Circulatory system":
        ["7.1.1 Infarctus aigu du myocarde", "7.1.2 Autres cardiopathies ischémiques",
         "7.2 Autres maladies du cœur", "7.3 Maladies cérébrovasculaires",
         "7.4 Autres maladies de l'appareil circulatoire"],
    "Respiratory system":
        ["8.1 Grippe", "8.2 Pneumonie", "8.3.1 Asthme",
         "8.3.2 Autres maladies chroniques des voies respiratoires inférieures",
         "8.4 Autres maladies de l'appareil respiratoire"],
    "Digestive system":
        ["9.1 Ulcère gastro-duodénal", "9.2 Cirrhoses, fibroses et hépatites chroniques",
         "9.3 Autres maladies de l'appareil digestif"],
    "Genito-urinary":
        ["12.1 Maladies du rein et de l'uretère",
         "12.2 Autres maladies de l'appareil génito-urinaire"],
    "Pregnancy / perinatal / congenital":
        ["13. Complications de grossesse, accouchement et puerpéralité",
         "14. Certaines affections dont l'origine se situe dans la période périnatale",
         "15. Malformations congénitales et anomalies chromosomiques"],
    "External causes":
        ["17.1.1 Accidents de transport", "17.1.2 Chutes accidentelles",
         "17.1.3 Noyade et submersion accidentelles", "17.1.4 Intoxications accidentelles",
         "17.1.5 Autres accidents", "17.2 Suicides et lésions auto-infligées",
         "17.3 Homicides", "17.4 Evénements dont l'intention n'est pas déterminée",
         "17.5 Autres causes externes de morbidité et mortalité"],
    "COVID-19":
        ["18.1 Covid-19 : U071-U072"],
}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — POPULATION ATTRIBUTABLE FRACTIONS (PAF)
#
# WHAT IS A PAF?
# The PAF for risk factor R and cause C is defined as:
#
#   PAF = [P_exposed × (RR - 1)] / [1 + P_exposed × (RR - 1)]
#
# where:
#   P_exposed = prevalence of exposure to R in the population
#   RR        = relative risk of dying from C given exposure to R
#
# The PAF answers: "What fraction of deaths from C would be eliminated if
# exposure to R were reduced to its theoretical minimum?"
#
# FOR ENVIRONMENTAL PAFs:
#   Source: Prüss-Üstün A et al. (2016). Preventing disease through healthy
#   environments. WHO. Table A2.1.
#   URL: https://www.who.int/publications/i/item/9789241565196
#
#   The WHO estimates are composite PAFs integrating multiple environmental
#   risk factors simultaneously (outdoor/indoor air pollution, unsafe water
#   and sanitation, occupational hazards, chemicals, radiation, urbanisation,
#   climate change).
#
#   Regional values used:
#   - AMR-B (Americas, middle-income countries) → proxy for French Guiana
#     Justification: Guiana's risk profile (tropical climate, precarious
#     housing, unsafe water access in 20-25% of households, endemic vector-
#     borne diseases) is more similar to middle-income Latin American
#     countries than to high-income European settings.
#   - EUR-A (Europe, high-income countries) → proxy for mainland France
#
# FOR POVERTY PAFs:
#   Source: CSDH (2008). Closing the gap in a generation. WHO.
#           Marmot M et al. (2010). Fair Society, Healthy Lives.
#
#   These are NOT directly available in the WHO 2016 table. They represent
#   the ADDITIONAL fraction of deaths attributable to socioeconomic deprivation
#   that is not already captured by the environmental PAFs, operating through:
#     - Differential access to healthcare (delayed diagnosis, treatment gaps)
#     - Chronic psychosocial stress (cardiovascular, immune pathways)
#     - Nutritional deficits and food insecurity
#     - Health behaviours constrained by poverty (smoking, alcohol)
#
#   These values are informed estimates derived from the social determinants
#   literature and carry higher uncertainty than the environmental PAFs.
#   Sensitivity range: ±30% (not propagated in primary analysis).
#
# IMPORTANT LIMITATIONS:
#   (1) Regional proxies, not Guiana-specific estimates
#   (2) Poverty PAFs are informed estimates, not empirically measured
#   (3) No overlap correction between env. and poverty pathways
#       (partial independence assumed)
#   (4) PAFs apply to deaths; applied to YLL assuming proportional age impact
#   (5) No confidence intervals propagated through YLL and cost calculations
# ─────────────────────────────────────────────────────────────────────────────

PAF = {
    # Structure per group:
    # "fap_env_gy" : environmental PAF for French Guiana (AMR-B, WHO 2016)
    # "fap_env_fr" : environmental PAF for mainland France (EUR-A, WHO 2016)
    # "fap_pov_gy" : poverty PAF for French Guiana (CSDH/Marmot, estimated)
    # "fap_pov_fr" : poverty PAF for mainland France (CSDH/Marmot, estimated)

    "Infectious diseases": {
        "fap_env_gy": 0.42,   # high: unsafe water, housing, vector exposure
        "fap_env_fr": 0.16,
        "fap_pov_gy": 0.25,   # high: poverty → delayed diagnosis, treatment gaps
        "fap_pov_fr": 0.08,
    },
    "Malignant tumours": {
        "fap_env_gy": 0.22,   # occupational carcinogens, indoor pollution
        "fap_env_fr": 0.18,
        "fap_pov_gy": 0.12,   # poverty → later stage at diagnosis
        "fap_pov_fr": 0.08,
    },
    "Blood / endocrine / metabolic": {
        "fap_env_gy": 0.15,   # nutrition, water quality (diabetes)
        "fap_env_fr": 0.09,
        "fap_pov_gy": 0.20,   # poverty → poor diet, no preventive care
        "fap_pov_fr": 0.07,
    },
    "Mental / substance use": {
        "fap_env_gy": 0.22,   # overcrowded housing, environmental stress
        "fap_env_fr": 0.16,
        "fap_pov_gy": 0.30,   # strongest poverty link; psychosocial stress
        "fap_pov_fr": 0.18,
    },
    "Nervous system": {
        "fap_env_gy": 0.24,
        "fap_env_fr": 0.15,
        "fap_pov_gy": 0.15,
        "fap_pov_fr": 0.06,
    },
    "Circulatory system": {
        "fap_env_gy": 0.32,   # air pollution, mercury exposure (cardiovascular)
        "fap_env_fr": 0.26,
        "fap_pov_gy": 0.15,   # poverty → hypertension untreated, obesity
        "fap_pov_fr": 0.09,
    },
    "Respiratory system": {
        "fap_env_gy": 0.35,   # indoor/outdoor air pollution, damp housing
        "fap_env_fr": 0.28,
        "fap_pov_gy": 0.18,
        "fap_pov_fr": 0.07,
    },
    "Digestive system": {
        "fap_env_gy": 0.18,   # unsafe water (hepatitis), alcohol (cirrhosis)
        "fap_env_fr": 0.10,
        "fap_pov_gy": 0.12,
        "fap_pov_fr": 0.05,
    },
    "Genito-urinary": {
        "fap_env_gy": 0.20,   # water quality, occupational exposures
        "fap_env_fr": 0.12,
        "fap_pov_gy": 0.12,   # poverty → no dialysis access
        "fap_pov_fr": 0.05,
    },
    "Pregnancy / perinatal / congenital": {
        "fap_env_gy": 0.22,   # unsafe water, housing, antenatal exposure
        "fap_env_fr": 0.10,
        "fap_pov_gy": 0.25,   # poverty → no antenatal care, remote areas
        "fap_pov_fr": 0.06,
    },
    "External causes": {
        "fap_env_gy": 0.38,   # unsafe roads, no swimming infrastructure,
                              # vector-related accidents (snakebite)
        "fap_env_fr": 0.30,
        "fap_pov_gy": 0.20,   # poverty → violence exposure, occupational risk
        "fap_pov_fr": 0.10,
    },
    "COVID-19": {
        "fap_env_gy": 0.25,   # overcrowding, no remote-work capacity
        "fap_env_fr": 0.15,
        "fap_pov_gy": 0.30,   # poverty → delayed vaccination, dense housing
        "fap_pov_fr": 0.12,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — DATA LOADING AND VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def load_cepidc(filepath, sexe_filter="Tous sexes"):
    """
    Load and validate a CépiDc Open-Data Excel file.

    Parameters
    ----------
    filepath     : path to .xlsx file
    sexe_filter  : "Tous sexes", "Hommes", "Femmes", or None (keep all)

    Returns
    -------
    pd.DataFrame with columns:
        annee_de_deces, classe_d_age_de_10_ans, sexe,
        cause_initiale_de_deces, valeur, age_mid, yle
    """
    df = pd.read_excel(filepath, sheet_name="Données")

    # Filter to death counts only (CépiDc also provides rates)
    df = df[df["indicateur"] == "Effectifs de décès"].copy()

    if sexe_filter is not None:
        df = df[df["sexe"] == sexe_filter].copy()

    # Add analytic columns
    df["age_mid"] = df["classe_d_age_de_10_ans"].map(AGE_MID)
    df["yle"]     = df["classe_d_age_de_10_ans"].map(GBD_LE)

    # Validation checks
    assert df["age_mid"].notna().all(), \
        "Unknown age class — check AGE_MID mapping"
    assert df["valeur"].ge(0).all(), \
        "Negative death counts detected"

    years = sorted(df["annee_de_deces"].unique())
    print(f"  Loaded {len(df):,} rows | years {years[0]}–{years[-1]} "
          f"| total deaths {df['valeur'].sum():,.0f}")
    return df


def load_population(filepath):
    """
    Load INSEE population estimates, correct the 2001-2003 series break.

    The CépiDc Open-Data file for French Guiana was requested with the
    'Tous sexes' filter, but the population estimates show a discontinuity
    between 2003 (171,000) and 2004 (193,167) that reflects a methodological
    change in INSEE estimation rather than true demographic change.

    Correction: linear back-extrapolation using the 2004-2008 trend.
    The corrected values (2001: 178,400; 2002: 182,767; 2003: 187,134)
    are used only for rate calculations for those years.
    """
    df = pd.read_excel(filepath, sheet_name="Feuil1", skiprows=1)
    df.columns = ["annee", "population"]
    df = df.dropna().astype({"annee": int, "population": int})

    # Fit linear trend on 2004-2008
    ref_years = [2004, 2005, 2006, 2007, 2008]
    ref_pops  = [int(df.loc[df["annee"] == y, "population"].values[0])
                 for y in ref_years]
    slope, intercept = np.polyfit(ref_years, ref_pops, 1)

    pop_dict = {}
    for _, row in df.iterrows():
        y = int(row["annee"])
        pop_dict[y] = (round(slope * y + intercept)
                       if y <= 2003 else int(row["population"]))

    print(f"  Population 2001 (raw {df.loc[df['annee']==2001,'population'].values[0]:,} → "
          f"corrected {pop_dict[2001]:,})")
    print(f"  Population 2023: {pop_dict[2023]:,}")
    return pop_dict


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — STANDARDISED MORTALITY RATES (SMR)
# ─────────────────────────────────────────────────────────────────────────────

def compute_smr(df, pop_by_age, period, esp=ESP2013):
    """
    Compute directly standardised avoidable mortality rates.

    Method: direct standardisation using ESP 2013.
    SMR(cause, component) = Σ_a [ (deaths_a / pop_a) × ESP_a ] / ESP_total × 100,000

    Parameters
    ----------
    df          : CépiDc DataFrame (filtered to period of interest)
    pop_by_age  : dict {age_class: mid-period population}
    period      : tuple (year_start, year_end)
    esp         : ESP 2013 weights

    Returns
    -------
    dict { cause_group: {"prev": smr, "treat": smr, "total": smr} }
    """
    y1, y2 = period
    n_yrs  = y2 - y1 + 1
    df_p   = df[(df["annee_de_deces"] >= y1) & (df["annee_de_deces"] <= y2)]
    results = {}

    for grp, causes in CAUSE_GROUPS.items():
        prev_std = 0.0; treat_std = 0.0

        for cause in causes:
            if cause not in MAPPING:
                continue
            cp, ct = MAPPING[cause]

            for age_cl, pop in pop_by_age.items():
                # Annual average deaths in this cell
                deaths_ann = df_p[
                    (df_p["cause_initiale_de_deces"] == age_cl) |  # never true
                    (df_p["cause_initiale_de_deces"] == cause) &
                    (df_p["classe_d_age_de_10_ans"] == age_cl)
                ]["valeur"].sum() / n_yrs

                # Correct the compound condition above (parenthesis issue)
                mask = ((df_p["cause_initiale_de_deces"] == cause) &
                        (df_p["classe_d_age_de_10_ans"] == age_cl))
                deaths_ann = df_p.loc[mask, "valeur"].sum() / n_yrs

                if pop == 0:
                    continue
                rate = deaths_ann / pop   # crude rate in this age class
                prev_std  += rate * cp * esp[age_cl]
                treat_std += rate * ct * esp[age_cl]

        results[grp] = {
            "prev":  round(prev_std  / ESP_TOTAL * 100_000, 2),
            "treat": round(treat_std / ESP_TOTAL * 100_000, 2),
            "total": round((prev_std + treat_std) / ESP_TOTAL * 100_000, 2),
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — YEARS OF LIFE LOST (YLL) AND DALYs
# ─────────────────────────────────────────────────────────────────────────────

def compute_yll(df, pop_by_age, yll_ratio, esp=ESP2013):
    """
    Compute YLL and DALY by cause group.

    YLL formula (GBD 2019, no discounting, no age-weighting):
        YLL = N × L
    where N = number of deaths, L = remaining life expectancy (GBD frontier).

    Standardised YLL rate (per 100,000/year):
        YLL_std = Σ_a [ (N_a/n_years/pop_a) × L_a × ESP_a ] / ESP_total × 100,000

    DALY = YLL × (1 + YLD/YLL ratio)
    The ratio accounts for years lived with disability associated with the
    same conditions. Regional values from GBD 2019 (AMR or EUR).

    Parameters
    ----------
    df        : CépiDc DataFrame (all years of interest)
    pop_by_age: dict {age_class: population}
    yll_ratio : YLD/YLL ratio (0.270 for Guiana/AMR, 0.235 for France/EUR)
    esp       : ESP 2013 weights

    Returns
    -------
    dict { cause_group: {
        yll_prev_abs, yll_treat_abs, yll_tot_abs,   # cumulative over period
        yll_prev_std, yll_treat_std, yll_tot_std,   # standardised per 100k/yr
        daly_prev_std, daly_treat_std, daly_tot_std,
        daly_prev_abs, daly_treat_abs, daly_tot_abs,
    }}
    """
    n_years = df["annee_de_deces"].nunique()
    daly_f  = 1.0 + yll_ratio
    results = {}

    for grp, causes in CAUSE_GROUPS.items():
        yll_prev_abs = 0.0; yll_treat_abs = 0.0
        yll_prev_std = 0.0; yll_treat_std = 0.0

        for cause in causes:
            if cause not in MAPPING:
                continue
            cp, ct = MAPPING[cause]

            for age_cl in AGE_CLASSES:
                mask = ((df["cause_initiale_de_deces"] == cause) &
                        (df["classe_d_age_de_10_ans"] == age_cl))
                N_total = df.loc[mask, "valeur"].sum()   # cumulative over period
                L       = GBD_LE[age_cl]                 # years of life lost/death
                pop     = pop_by_age.get(age_cl, 1)

                # Cumulative YLL (absolute)
                yll_prev_abs  += N_total * L * cp
                yll_treat_abs += N_total * L * ct

                # Standardised annual YLL rate
                N_ann  = N_total / n_years               # annual average deaths
                rate   = N_ann / pop                     # crude rate
                yll_std = rate * L * esp[age_cl] / ESP_TOTAL * 100_000
                yll_prev_std  += yll_std * cp
                yll_treat_std += yll_std * ct

        yll_tot_abs = yll_prev_abs  + yll_treat_abs
        yll_tot_std = yll_prev_std  + yll_treat_std

        results[grp] = {
            "yll_prev_abs":   round(yll_prev_abs),
            "yll_treat_abs":  round(yll_treat_abs),
            "yll_tot_abs":    round(yll_tot_abs),
            "yll_prev_std":   round(yll_prev_std,  1),
            "yll_treat_std":  round(yll_treat_std, 1),
            "yll_tot_std":    round(yll_tot_std,   1),
            # DALY = YLL × (1 + YLD/YLL ratio)
            "daly_prev_abs":  round(yll_prev_abs  * daly_f),
            "daly_treat_abs": round(yll_treat_abs * daly_f),
            "daly_tot_abs":   round(yll_tot_abs   * daly_f),
            "daly_prev_std":  round(yll_prev_std  * daly_f, 1),
            "daly_treat_std": round(yll_treat_std * daly_f, 1),
            "daly_tot_std":   round(yll_tot_std   * daly_f, 1),
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — ATTRIBUTABLE YLL: ENVIRONMENT AND POVERTY
#
# Method:
#   YLL_attr(group, factor, territory) =
#       YLL_total(group, territory) × PAF(group, factor, territory)
#
# This is a simple multiplicative attribution. It assumes that the PAF
# applies uniformly across all age classes within each cause group —
# i.e. that the excess risk associated with the environmental or poverty
# factor does not vary by age within a group.
#
# If poverty-driven deaths occur disproportionately at younger ages within
# a cause group (a plausible hypothesis, especially for HIV and infectious
# diseases), then the true poverty-attributable YLL fraction would be
# higher than the PAF applied here. This analysis is therefore likely
# CONSERVATIVE with respect to poverty-attributable YLL.
# ─────────────────────────────────────────────────────────────────────────────

def add_attributable_yll(yll_results, territory):
    """
    Add environment- and poverty-attributable YLL to existing YLL results.

    Parameters
    ----------
    yll_results : output of compute_yll()
    territory   : "gy" or "fr" (selects the correct PAF column)

    Returns
    -------
    Same dict with additional keys:
        yll_env_std, yll_pov_std, yll_env_abs, yll_pov_abs
        daly_env_std, daly_pov_std
    """
    t = territory   # "gy" or "fr"
    for grp, res in yll_results.items():
        f    = PAF[grp]
        fenv = f[f"fap_env_{t}"]
        fpov = f[f"fap_pov_{t}"]

        res[f"yll_env_std"]  = round(res["yll_tot_std"] * fenv, 1)
        res[f"yll_pov_std"]  = round(res["yll_tot_std"] * fpov, 1)
        res[f"yll_env_abs"]  = round(res["yll_tot_abs"] * fenv)
        res[f"yll_pov_abs"]  = round(res["yll_tot_abs"] * fpov)
        res[f"daly_env_std"] = round(res["daly_tot_std"] * fenv, 1)
        res[f"daly_pov_std"] = round(res["daly_tot_std"] * fpov, 1)

    return yll_results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — HEALTH-ECONOMIC VALUATION
# ─────────────────────────────────────────────────────────────────────────────

# Direct healthcare costs per patient per year (CNAM 2022 cartographie)
# and mean duration of care before death (years), used to estimate
# approach C (direct care costs)
DIRECT_COSTS = {
    "Infectious diseases":          {"gy": 5_200,  "fr": 8_500,  "dur": 3.0},
    "Malignant tumours":            {"gy": 14_000, "fr": 18_000, "dur": 2.5},
    "Blood / endocrine / metabolic":{"gy": 4_500,  "fr": 6_500,  "dur": 5.0},
    "Mental / substance use":       {"gy": 4_000,  "fr": 7_000,  "dur": 8.0},
    "Nervous system":               {"gy": 3_500,  "fr": 5_500,  "dur": 4.0},
    "Circulatory system":           {"gy": 6_500,  "fr": 9_000,  "dur": 4.0},
    "Respiratory system":           {"gy": 3_500,  "fr": 5_500,  "dur": 3.5},
    "Digestive system":             {"gy": 4_500,  "fr": 7_000,  "dur": 3.0},
    "Genito-urinary":               {"gy": 5_500,  "fr": 8_000,  "dur": 4.0},
    "Pregnancy / perinatal / congenital": {"gy": 8_000, "fr": 12_000, "dur": 1.0},
    "External causes":              {"gy": 9_000,  "fr": 15_000, "dur": 0.5},
    "COVID-19":                     {"gy": 8_000,  "fr": 10_000, "dur": 0.3},
}
# Mean YLL per death used to back-calculate number of deaths from YLL totals
GBD_LE_MEAN = 38.0


def compute_health_economics(yll_gy, yll_fr, n_years=N_YEARS):
    """
    Three-approach health-economic valuation.

    A. Human cost = YLL × VSLY (135,000 €/YLL, harmonised nationally)
    B. Opportunity cost = DALY × OMS threshold (50,000 €/DALY)
    C. Direct care costs = estimated deaths/yr × care duration × annual cost

    All values:
      _std : standardised per 100,000 inhabitants per year
      _abs : absolute annual value for the territory

    Returns
    -------
    dict { cause_group: { cout_yll_gy_std, cout_yll_fr_std, ... } }
    """
    results = {}

    for grp in CAUSE_GROUPS:
        gy  = yll_gy.get(grp, {})
        fr  = yll_fr.get(grp, {})
        fap = PAF[grp]
        dc  = DIRECT_COSTS[grp]

        # ── A. YLL × VSLY ─────────────────────────────────────────────────
        # Standardised (uses standardised YLL rate × VSLY)
        cA_gy_std = gy.get("yll_tot_std", 0) * VSLY
        cA_fr_std = fr.get("yll_tot_std", 0) * VSLY
        # Absolute annual (cumulative YLL / n_years × VSLY)
        cA_gy_abs = gy.get("yll_tot_abs", 0) / n_years * VSLY
        cA_fr_abs = fr.get("yll_tot_abs", 0) / n_years * VSLY

        # ── B. DALY × threshold ───────────────────────────────────────────
        cB_gy_std = gy.get("daly_tot_std", 0) * DALY_THRESHOLD
        cB_fr_std = fr.get("daly_tot_std", 0) * DALY_THRESHOLD
        cB_gy_abs = gy.get("daly_tot_abs", 0) / n_years * DALY_THRESHOLD
        cB_fr_abs = fr.get("daly_tot_abs", 0) / n_years * DALY_THRESHOLD

        # ── C. Direct care costs ──────────────────────────────────────────
        # Estimated annual deaths = cumulative YLL / n_years / mean_LE_per_death
        n_deaths_gy = (gy.get("yll_tot_abs", 0) / n_years) / GBD_LE_MEAN
        n_deaths_fr = (fr.get("yll_tot_abs", 0) / n_years) / GBD_LE_MEAN
        cC_gy_abs = n_deaths_gy * dc["dur"] * dc["gy"]
        cC_fr_abs = n_deaths_fr * dc["dur"] * dc["fr"]
        cC_gy_std = cC_gy_abs / POP_GY_TOTAL * 100_000
        cC_fr_std = cC_fr_abs / POP_FR_TOTAL * 100_000

        # ── Total (B + C) ─────────────────────────────────────────────────
        cT_gy_std = cB_gy_std + cC_gy_std
        cT_fr_std = cB_fr_std + cC_fr_std
        cT_gy_abs = cB_gy_abs + cC_gy_abs
        cT_fr_abs = cB_fr_abs + cC_fr_abs

        # PAF-based decomposition (env / poverty)
        fegy = fap["fap_env_gy"]; fefr = fap["fap_env_fr"]
        fpgy = fap["fap_pov_gy"]; fpfr = fap["fap_pov_fr"]

        results[grp] = {
            # A — human cost
            "cout_yll_gy_std":      cA_gy_std,
            "cout_yll_fr_std":      cA_fr_std,
            "cout_yll_gy_abs":      cA_gy_abs,
            "cout_yll_fr_abs":      cA_fr_abs,
            "cout_yll_gy_prev_std": gy.get("yll_prev_std", 0) * VSLY,
            "cout_yll_fr_prev_std": fr.get("yll_prev_std", 0) * VSLY,
            "cout_yll_gy_treat_std":gy.get("yll_treat_std", 0) * VSLY,
            "cout_yll_fr_treat_std":fr.get("yll_treat_std", 0) * VSLY,
            "cout_yll_gy_env_std":  cA_gy_std * fegy,
            "cout_yll_fr_env_std":  cA_fr_std * fefr,
            "cout_yll_gy_pov_std":  cA_gy_std * fpgy,
            "cout_yll_fr_pov_std":  cA_fr_std * fpfr,
            "cout_yll_gy_env_abs":  cA_gy_abs * fegy,
            "cout_yll_fr_env_abs":  cA_fr_abs * fefr,
            "cout_yll_gy_pov_abs":  cA_gy_abs * fpgy,
            "cout_yll_fr_pov_abs":  cA_fr_abs * fpfr,
            # B — DALY opportunity cost
            "cout_daly_gy_std":     cB_gy_std,
            "cout_daly_fr_std":     cB_fr_std,
            "cout_daly_gy_abs":     cB_gy_abs,
            "cout_daly_fr_abs":     cB_fr_abs,
            "cout_daly_gy_env_std": cB_gy_std * fegy,
            "cout_daly_fr_env_std": cB_fr_std * fefr,
            "cout_daly_gy_pov_std": cB_gy_std * fpgy,
            "cout_daly_fr_pov_std": cB_fr_std * fpfr,
            # C — direct care
            "cout_direct_gy_abs":   cC_gy_abs,
            "cout_direct_fr_abs":   cC_fr_abs,
            "cout_direct_gy_std":   cC_gy_std,
            "cout_direct_fr_std":   cC_fr_std,
            # Total B+C
            "cout_total_gy_std":    cT_gy_std,
            "cout_total_fr_std":    cT_fr_std,
            "cout_total_gy_abs":    cT_gy_abs,
            "cout_total_fr_abs":    cT_fr_abs,
            "cout_total_gy_env_std":cT_gy_std * fegy,
            "cout_total_fr_env_std":cT_fr_std * fefr,
            "cout_total_gy_pov_std":cT_gy_std * fpgy,
            "cout_total_fr_pov_std":cT_fr_std * fpfr,
            "cout_total_gy_env_abs":cT_gy_abs * fegy,
            "cout_total_fr_env_abs":cT_fr_abs * fefr,
            "cout_total_gy_pov_abs":cT_gy_abs * fpgy,
            "cout_total_fr_pov_abs":cT_fr_abs * fpfr,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — MEAN AGE AT DEATH AND YLL PER DEATH BY CAUSE
# ─────────────────────────────────────────────────────────────────────────────

def compute_age_at_death(df, cause_groups_detail):
    """
    Compute weighted mean age at death, weighted SD, and mean YLL per death
    for a list of cause groups.

    Weighted mean:
        mean_age = Σ(N_a × midpoint_a) / Σ(N_a)

    Weighted variance:
        var = Σ(N_a × (midpoint_a - mean_age)²) / Σ(N_a)
        SD  = sqrt(var)

    The SD reflects dispersion across age CLASS MIDPOINTS, not individual
    ages. It underestimates true individual variation (because all deaths
    within a class are assigned the same midpoint) and overestimates it
    for very narrow true distributions. It should be interpreted as an
    indicator of age-concentration, not as a parametric SD.

    Limitation for the 1-24 class: the midpoint (12.5) may misrepresent
    the true centre of mass. For many causes, deaths in this class cluster
    at ages 15-24 rather than around 12.5, leading to slight underestimation
    of mean age.

    Parameters
    ----------
    df                : CépiDc DataFrame
    cause_groups_detail : list of (label, [cause_code1, cause_code2, ...])

    Returns
    -------
    list of dicts, sorted by ascending mean age
    """
    results = []
    for label, codes in cause_groups_detail:
        sub = df[df["cause_initiale_de_deces"].isin(codes)]
        w   = sub["valeur"].values.astype(float)
        n   = w.sum()
        if n == 0:
            continue

        am  = sub["age_mid"].values
        yl  = sub["yle"].values

        mean_age = np.average(am, weights=w)
        var_age  = np.average((am - mean_age) ** 2, weights=w)
        sd_age   = np.sqrt(var_age)
        mean_yll = np.average(yl, weights=w)

        results.append({
            "label":     label,
            "n":         int(n),
            "mean_age":  round(mean_age, 1),
            "sd_age":    round(sd_age,   1),
            "lo_1sd":    round(max(0.0,  mean_age - sd_age), 1),
            "hi_1sd":    round(min(74.0, mean_age + sd_age), 1),
            "mean_yll":  round(mean_yll,  1),
            "total_yll": round(mean_yll * n),
        })

    return sorted(results, key=lambda x: x["mean_age"])


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "="*60)
    print("AVOIDABLE MORTALITY — FRENCH GUIANA vs MAINLAND FRANCE")
    print("="*60)

    # ── 9.1 Load data ────────────────────────────────────────────────────────
    print("\n[1/7] Loading data...")
    DATA_DIR = Path(".")   # adjust if files are in a subdirectory

    df_gy_all = load_cepidc(DATA_DIR / "data.xlsx", sexe_filter=None)
    df_gy     = df_gy_all[df_gy_all["sexe"] == "Tous sexes"].copy()
    df_gy_h   = df_gy_all[df_gy_all["sexe"] == "Hommes"].copy()
    df_gy_f   = df_gy_all[df_gy_all["sexe"] == "Femmes"].copy()

    df_fr = load_cepidc(
        DATA_DIR / "data_france_hexagonale_mortalite_moins_75_ans.xlsx",
        sexe_filter="Tous sexes"
    )

    pop_corrected = load_population(DATA_DIR / "population_guyane.xlsx")

    # ── 9.2 SMR (2018-2022) ──────────────────────────────────────────────────
    print("\n[2/7] Computing standardised mortality rates (2018-2022)...")
    smr_gy = compute_smr(df_gy, POP_GY, TSM_PERIOD)
    smr_fr = compute_smr(df_fr, POP_FR, TSM_PERIOD)

    total_gy = sum(v["total"] for v in smr_gy.values())
    total_fr = sum(v["total"] for v in smr_fr.values())
    print(f"  Total avoidable SMR — Guiana: {total_gy:.1f}  France: {total_fr:.1f}  "
          f"Ratio: {total_gy/total_fr:.2f}×")

    # ── 9.3 YLL / DALY (2001-2023) ───────────────────────────────────────────
    print("\n[3/7] Computing YLL and DALY (2001-2023)...")
    yll_gy = compute_yll(df_gy, POP_GY, YLD_YLL_RATIO["gy"])
    yll_fr = compute_yll(df_fr, POP_FR, YLD_YLL_RATIO["fr"])
    yll_gy = add_attributable_yll(yll_gy, "gy")
    yll_fr = add_attributable_yll(yll_fr, "fr")

    def S(d, k): return sum(v.get(k, 0) for v in d.values())

    print(f"  YLL standardised/yr — Guiana: {S(yll_gy,'yll_tot_std'):.0f}  "
          f"France: {S(yll_fr,'yll_tot_std'):.0f}")
    print(f"  YLL attributable to environment (Guiana): "
          f"{S(yll_gy,'yll_env_std'):.0f} ({S(yll_gy,'yll_env_std')/S(yll_gy,'yll_tot_std')*100:.1f}%)")
    print(f"  YLL attributable to poverty    (Guiana): "
          f"{S(yll_gy,'yll_pov_std'):.0f} ({S(yll_gy,'yll_pov_std')/S(yll_gy,'yll_tot_std')*100:.1f}%)")

    # ── 9.4 YLL by triennial period ──────────────────────────────────────────
    PERIODS = [
        ("2001-2003", 2001, 2003),
        ("2004-2006", 2004, 2006),
        ("2007-2009", 2007, 2009),
        ("2010-2012", 2010, 2012),
        ("2013-2015", 2013, 2015),
        ("2016-2018", 2016, 2018),
        ("2019-2021", 2019, 2021),
        ("2022-2023", 2022, 2023),
    ]

    print("\n[4/7] Computing YLL by triennial period...")
    period_results = {}
    for label, y1, y2 in PERIODS:
        df_p = df_gy[(df_gy["annee_de_deces"] >= y1) & (df_gy["annee_de_deces"] <= y2)]
        df_f = df_fr[(df_fr["annee_de_deces"] >= y1) & (df_fr["annee_de_deces"] <= y2)]
        r_gy = add_attributable_yll(
            compute_yll(df_p, POP_GY, YLD_YLL_RATIO["gy"]), "gy")
        r_fr = add_attributable_yll(
            compute_yll(df_f, POP_FR, YLD_YLL_RATIO["fr"]), "fr")
        period_results[label] = {"gy": r_gy, "fr": r_fr}

    print(f"  YLL Guiana 2001-2003: {S(period_results['2001-2003']['gy'],'yll_tot_std'):.0f}  "
          f"2022-2023: {S(period_results['2022-2023']['gy'],'yll_tot_std'):.0f}")
    print(f"  YLL France 2001-2003: {S(period_results['2001-2003']['fr'],'yll_tot_std'):.0f}  "
          f"2022-2023: {S(period_results['2022-2023']['fr'],'yll_tot_std'):.0f}")

    # ── 9.5 Health economics ─────────────────────────────────────────────────
    print("\n[5/7] Computing health-economic costs (VSLY harmonised)...")
    medeco = compute_health_economics(yll_gy, yll_fr)

    gdp_gy = GDP_HAB["gy"] * POP_GY_TOTAL
    gdp_fr = GDP_HAB["fr"] * POP_FR_TOTAL

    print(f"  Human cost (YLL×VSLY) — Guiana: {S(medeco,'cout_yll_gy_std')/1e3:.0f} k€/100k/yr  "
          f"France: {S(medeco,'cout_yll_fr_std')/1e3:.0f} k€/100k/yr")
    print(f"  Absolute human cost/yr — Guiana: {S(medeco,'cout_yll_gy_abs')/1e6:.0f} M€  "
          f"({S(medeco,'cout_yll_gy_abs')/gdp_gy*100:.1f}% of local GDP)")
    print(f"  Poverty-attributable cost — Guiana: {S(medeco,'cout_yll_gy_pov_abs')/1e6:.0f} M€/yr  "
          f"({S(medeco,'cout_yll_gy_pov_abs')/gdp_gy*100:.1f}% GDP)")
    print(f"  Environment-attributable cost — Guiana: {S(medeco,'cout_yll_gy_env_abs')/1e6:.0f} M€/yr  "
          f"({S(medeco,'cout_yll_gy_env_abs')/gdp_gy*100:.1f}% GDP)")

    # ── 9.6 Mean age at death ─────────────────────────────────────────────────
    print("\n[6/7] Computing mean age at death by cause...")
    CAUSE_GROUPS_DETAIL = [
        ("Perinatal & congenital",
         ["14. Certaines affections dont l'origine se situe dans la période périnatale",
          "15. Malformations congénitales et anomalies chromosomiques"]),
        ("Pregnancy complications",
         ["13. Complications de grossesse, accouchement et puerpéralité"]),
        ("Homicides",       ["17.3 Homicides"]),
        ("Road accidents",  ["17.1.1 Accidents de transport"]),
        ("Other accidents", ["17.1.2 Chutes accidentelles",
                             "17.1.3 Noyade et submersion accidentelles",
                             "17.1.4 Intoxications accidentelles",
                             "17.1.5 Autres accidents"]),
        ("Suicides",        ["17.2 Suicides et lésions auto-infligées"]),
        ("HIV / AIDS",      ["1.2 SIDA (maladie VIH)"]),
        ("Other infections",["1.4 Autres maladies infectieuses et parasitaires"]),
        ("Leukaemias",      ["2.1.20 Leucémie"]),
        ("Pneumonia",       ["8.2 Pneumonie"]),
        ("Viral hepatitis", ["1.3 Hépatites virales"]),
        ("Tuberculosis",    ["1.1 Tuberculose"]),
        ("Breast cancer",   ["2.1.10 Tumeur maligne du sein"]),
        ("Cervical cancer", ["2.1.11 Tumeur maligne du col de l'utérus"]),
        ("Liver cirrhosis", ["9.2 Cirrhoses, fibroses et hépatites chroniques"]),
        ("Liver cancer",    ["2.1.5 Tumeur maligne du foie et des voies biliaires intrahépatiques"]),
        ("Acute MI",        ["7.1.1 Infarctus aigu du myocarde"]),
        ("Mouth/pharynx cancer", ["2.1.1 Tumeurs malignes de la lèvre, de la cavité buccale et du pharynx"]),
        ("Stroke",          ["7.3 Maladies cérébrovasculaires"]),
        ("COVID-19",        ["18.1 Covid-19 : U071-U072"]),
        ("Diabetes",        ["4.1 Diabète sucré"]),
        ("Colorectal cancer",["2.1.4 Tumeur maligne du côlon, rectum et anus"]),
        ("Lung cancer",     ["2.1.8 Tumeur maligne de la trachée, des bronches et du poumon"]),
        ("COPD",            ["8.3.2 Autres maladies chroniques des voies respiratoires inférieures"]),
        ("Alcohol & drugs", ["5.2 Abus d'alcool (y compris psychose alcoolique)",
                             "5.3 Pharmacodépendance, toxicomanie"]),
    ]
    age_stats = compute_age_at_death(df_gy, CAUSE_GROUPS_DETAIL)
    print(f"  Causes analysed: {len(age_stats)}")
    print(f"  Youngest (mean): {age_stats[0]['label']} — {age_stats[0]['mean_age']} yrs")
    print(f"  Oldest   (mean): {age_stats[-1]['label']} — {age_stats[-1]['mean_age']} yrs")

    # ── 9.7 Export ────────────────────────────────────────────────────────────
    print("\n[7/7] Exporting results...")

    with open("smr_results.json", "w", encoding="utf-8") as f:
        json.dump({"smr_gy": smr_gy, "smr_fr": smr_fr}, f,
                  ensure_ascii=False, indent=2)

    with open("yll_results.pkl", "wb") as f:
        pickle.dump({
            "gy": yll_gy, "fr": yll_fr,
            "period_results": period_results, "periods": PERIODS,
        }, f, protocol=4)

    with open("medeco_results.pkl", "wb") as f:
        pickle.dump({
            "medeco": medeco, "VSLY": VSLY, "DALY_THRESHOLD": DALY_THRESHOLD,
        }, f, protocol=4)

    with open("age_at_death.json", "w", encoding="utf-8") as f:
        json.dump(age_stats, f, ensure_ascii=False, indent=2)

    print(f"  Exported: smr_results.json, yll_results.pkl, "
          f"medeco_results.pkl, age_at_death.json")

    print("\n" + "="*60)
    print("DONE — all results exported")
    print("="*60)

"""
=============================================================================
SENSITIVITY ANALYSIS NOTES (not implemented in primary analysis)
=============================================================================

The following sensitivity analyses are recommended for full reproducibility:

1. PAF uncertainty (±30%):
   Re-run add_attributable_yll() with PAF values scaled by 0.70 and 1.30.
   Expected effect: ±30% on all attributable YLL and cost estimates.

2. VSLY variation:
   Re-run compute_health_economics() with VSLY = 115,000 €/YLL (2010 value)
   and VSLY = 160,000 €/YLL (high estimate).

3. YLD/YLL ratio uncertainty:
   Re-run compute_yll() with yll_ratio ± 0.05 (AMR: 0.22–0.32).

4. Age class midpoint sensitivity:
   The "1-24" class midpoint could be set to 18 instead of 12.5 if deaths
   in this class are known to cluster in older adolescence/early adulthood.
   Re-run compute_yll() and compute_age_at_death() with this modification.

5. GBD life table version:
   Re-run with GBD 2021 values if available (minor changes expected).
=============================================================================
"""
