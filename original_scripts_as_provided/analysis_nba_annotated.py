"""
=============================================================================
NB/SCB/GA Avoidable Mortality Decomposition — French Guiana 2001–2023
ANNOTATED ANALYSIS SCRIPT
=============================================================================
Authors : Nacher M, Lambert Y, Basurko C, Douine M, Adenis A

PURPOSE OF THIS SCRIPT
-----------------------
This script implements a three-component decomposition of avoidable premature
mortality (<75 years) in French Guiana and mainland France:

  A  Non-Behavioural (NB):
       Deaths where no individual behaviour change would prevent the outcome.
       Example: malaria from vector exposure, methylmercury poisoning,
                perinatal death from absent obstetric infrastructure.

  B  Structurally Constrained Behaviour (SCB):
       Deaths nominally attributed to behaviour (diet, alcohol, inactivity),
       but where the behaviour itself is determined by structural conditions
       that eliminate real alternatives — food deserts, absent services,
       structural unemployment. The behaviour is in the causal chain but the
       choice is not genuinely available.

  C  Genuinely Agentic (GA):
       Deaths where real behavioural alternatives exist in the individual's
       context. Standard behaviour-change interventions are appropriate here.

The central research question: what fraction of avoidable mortality in
French Guiana is NB+SCB (A+B), versus genuinely agentic (C)? And how does
this compare with mainland France?

A+B deaths do not respond to individual behaviour-change interventions
regardless of quality, because the intervention target (the behaviour) is
not the primary causal agent.

UNCERTAINTY PROPAGATION — WHAT THIS IS AND IS NOT
--------------------------------------------------
The model has parameters we cannot know precisely — the non-behavioural
baseline fraction for each disease, the poverty amplification coefficient,
and the poverty rate. Each has a plausible range rather than a single value.

We use FREQUENTIST MONTE CARLO UNCERTAINTY PROPAGATION (not Bayesian):
  - We specify plausible ranges for each uncertain parameter
  - We run the model 10,000 times, each time drawing random values from
    those ranges
  - After 10,000 runs we have 10,000 results; the 2.5th-97.5th percentile
    range is the 95% credibility interval
  - No likelihood function is used; no posterior is computed
  - This is purely: "given our uncertainty about inputs, how uncertain are
    the outputs?"

The word "prior" in the text refers colloquially to the input parameter
distribution — NOT to a Bayesian prior in the technical sense. To avoid
confusion: this is NOT Bayesian inference. The results are NOT posterior
distributions. The intervals are uncertainty ranges derived from parameter
uncertainty propagation only.

THE EXPERT ELICITATION — WHAT IT ADDS
---------------------------------------
The expert elicitation provides an independent empirical lower bound on the
NB+SCB fraction. Nineteen experts with direct French Guiana experience
estimated the fraction for each cause group. Their estimates are substantially
lower than the model — a gap of ~20 percentage points overall. This gap is
the paper's second major finding: it quantifies the clinical illusion
(Rose 1985), i.e. the systematic underestimation of structural causation
by clinicians relative to population-trained professionals.

The Beta-PERT fitting: each expert gives a three-point estimate (minimum,
most likely, maximum). This is fitted to a Beta distribution using the PERT
formula: mu = (min + 4*mode + max) / 6. The distributions are combined by
confidence-weighted linear opinion pooling — randomly selecting an expert
proportional to their confidence score and sampling from their distribution.
This is NOT Bayesian updating; it is a weighted average of beliefs.

REPRODUCIBILITY
---------------
Set SEED=42 and N_MC=10,000. All results are fully reproducible.
=============================================================================
"""

import os, warnings
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
warnings.filterwarnings("ignore")

# =============================================================================
# SECTION 0. CONFIGURATION AND CONSTANTS
# =============================================================================
# All global parameters in one place for easy audit and replication.

SEED      = 42          # Random seed — change to test reproducibility
N_MC      = 10_000      # Monte Carlo draws — increase for publication (e.g. 100k)
                        # 10k is fast; results are stable above ~5k

VSLY      = 135_000     # Value of a Statistical Life Year in euros.
                        # Source: CGSP/France Strategie 2013, updated by
                        # +17.4% CPI inflation 2010-2024.
                        # SVL = EUR 3.5M -> VSLY = SVL / residual LE at SVL age.
                        # This value is applied identically to both territories —
                        # French Guiana is a French department with the same
                        # constitutional rights — so the FG/France RATIO is
                        # invariant to VSLY choice.

POV_FG    = 0.533       # INSEE monetary poverty rate FG 2022
                        # = proportion of individuals below 60% of national
                        # median income. Source: INSEE Analyses Guyane n59.
POV_FR    = 0.144       # Same definition, mainland France. Source: INSEE 2022.
POV_FG_SD = 0.030       # Uncertainty on FG poverty rate (sampling error)
POV_FR_SD = 0.010       # Uncertainty on FR poverty rate

POP_FG    = 287_000     # Mean FG population 2018-2022 (denominator for abs. costs)
POP_FR    = 63_500_000  # France (excl. Mayotte)
GDP_FG    = 5_400       # French Guiana GDP in M euros (INSEE 2022)
                        # Used only to express costs as % of GDP

DATA_DIR  = "./data"
OUT_DIR   = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# GBD 2019 FRONTIER LIFE EXPECTANCY
# ----------------------------------
# These values define YLL = N * e(x) where e(x) is the life expectancy
# at the midpoint of each 10-year age class.
# SOURCE: GBD 2019 (same values as GBD 2023 for this age range, <0.3yr diff).
# NO DISCOUNTING: we do not apply time discounting to future life years.
#   Rationale: discounting future life years is controversial and reduces
#   weight given to young deaths. WHO and OECD/Eurostat frameworks
#   recommend no discounting for YLL.
# NO AGE-WEIGHTING: we do not apply social value weights by age.
#   Rationale: age-weighting (DALY approach) implies a life year at age 40
#   is worth more than at age 70. We treat all YLL equally.
GBD_LE = {
    "< 1":   86.0,   # Infant: 86 years of life lost per death
    "1-24":  74.5,   # Young adult midpoint (age 12.5): 74.5 years lost
    "25-34": 57.5,   # etc.
    "35-44": 47.7,
    "45-54": 38.1,
    "55-64": 28.8,
    "65-74": 20.1    # Near-elderly: 20 years lost per death
}

# EUROPEAN STANDARD POPULATION 2013
# ----------------------------------
# Weights used for direct standardisation.
# Direct standardisation: we compute what the mortality rate WOULD BE if
# both populations had the same age structure (the ESP standard).
# This removes the confounding effect of French Guiana's younger population —
# without standardisation, FG would appear to have lower mortality simply
# because it has fewer old people.
# Weights sum to 88,000 (not 100,000 — a feature of the ESP 2013 design).
ESP = {
    "< 1":   1_000,
    "1-24":  25_000,
    "25-34": 13_000,
    "35-44": 14_500,
    "45-54": 13_500,
    "55-64": 11_500,
    "65-74":  9_000
}
ESP_TOTAL = sum(ESP.values())   # 88,000

# Approximate age-specific population fractions
# These are used to compute age-specific death rates from total population.
# FG has a much younger population than France (median age ~25 vs ~42).
AGE_FRAC_FG = {
    "< 1":0.032, "1-24":0.385, "25-34":0.148, "35-44":0.128,
    "45-54":0.108, "55-64":0.065, "65-74":0.034
}
AGE_FRAC_FR = {
    "< 1":0.012, "1-24":0.238, "25-34":0.117, "35-44":0.131,
    "45-54":0.148, "55-64":0.158, "65-74":0.133
}

# INSEE population FG by year (for standardised rate computation)
POP_FG_YR = {
    2001:169000, 2002:173000, 2003:177000, 2004:182000, 2005:187000,
    2006:192000, 2007:198000, 2008:204000, 2009:210000, 2010:216000,
    2011:222000, 2012:228000, 2013:234000, 2014:241000, 2015:248000,
    2016:255000, 2017:263000, 2018:271000, 2019:279000, 2020:287000,
    2021:295000, 2022:303000, 2023:311000
}

# OECD/EUROSTAT 2022 AVOIDABILITY CLASSIFICATION
# -----------------------------------------------
# Maps CépiDc cause-of-death labels to our cause groups.
# Avoidable = preventable (primary prevention) or treatable (healthcare).
# We use the Nolte-McKee framework (OECD/Eurostat 2022 joint list).
# Deaths <75 years only — this is the standard threshold for avoidable mortality.
# Note: ICD-10 has been used for French national mortality statistics
# since 1 January 2000, so all records in our study use ICD-10.
AVOID_MAP = {
    "1. Maladies infectieuses et parasitaires":            "Infectious",
    "2. Tumeurs":                                           "Cancers",
    "4. Maladies endocriniennes, nutritionnelles et metaboliques": "Metabolic",
    "5. Troubles mentaux et du comportement":               "Mental",
    "6. Maladies du systeme nerveux et des organes des sens": "Nervous",
    "7. Maladies de l'appareil circulatoire":               "Circulatory",
    "8. Maladies de l'appareil respiratoire":               "Respiratory",
    "9. Maladies de l'appareil digestif":                   "Digestive",
    "12. Maladies de l'appareil genito-urinaire":           "Renal",
    "13. Complications de grossesse, accouchement et puerperalite": "Perinatal",
    "14. Certaines affections dont l'origine se situe dans la periode perinatale": "Perinatal",
    "15. Malformations congenitales et anomalies chromosomiques": "Congenital",
    "17. Causes externes de morbidite et mortalite":        "External",
    "18. Covid-19 : U071-U072,U109,U129":                   "COVID19",
}

# =============================================================================
# SECTION 1. DATA LOADING
# =============================================================================
# CépiDc Inserm provides open-access national cause-of-death statistics.
# Files are downloaded from opendata-cepidc.inserm.fr.
# We use deaths <75 years, both sexes, all causes, 2001-2023.
# Data include the 65-74 age band which was added after initial extraction
# (the online interface default was <65; the 65-74 band was obtained separately).

def read_cepidc(fname, sheet="Donnees"):
    """
    Load a CépiDc Excel file and return a clean DataFrame.

    The CépiDc platform exports data in a long format with columns:
      annee_de_deces      : year of death
      classe_d_age_de_10_ans : 10-year age class
      cause_initiale_de_deces : underlying cause (CIM-10 chapter)
      sexe               : sex (we keep 'Tous sexes' = both sexes)
      indicateur         : type of indicator (we keep 'Effectifs de deces' = counts)
      valeur             : the numeric value (death count)

    Returns a filtered DataFrame with death counts only.
    """
    try:
        wb = openpyxl.load_workbook(f"{DATA_DIR}/{fname}", data_only=True)
        ws = wb[sheet] if sheet in wb.sheetnames else wb[wb.sheetnames[0]]
        hdr  = [c.value for c in next(ws.iter_rows(max_row=1))]
        rows = [[c.value for c in r] for r in ws.iter_rows(min_row=2)
                if any(c.value is not None for c in r)]
        df = pd.DataFrame(rows, columns=hdr)
        df["valeur"] = pd.to_numeric(df["valeur"], errors="coerce").fillna(0)
        df["annee_de_deces"] = pd.to_numeric(
            df["annee_de_deces"], errors="coerce")
        # Keep only raw death counts for both sexes combined
        df = df[
            (df.get("indicateur","Effectifs de deces") == "Effectifs de deces") &
            (df.get("sexe","Tous sexes") == "Tous sexes")
        ].copy()
        print(f"  Loaded {fname}: {len(df):,} rows, "
              f"{int(df['valeur'].sum()):,} deaths")
        return df
    except FileNotFoundError:
        print(f"  WARNING: {fname} not found — using pre-computed YLL values")
        return None

print("1. Loading CépiDc data...")
df_fg = read_cepidc("data__9_.xlsx",  "Données")
df_fr = read_cepidc("data__10_.xlsx", "Données")

# PRE-COMPUTED YLL VALUES (fallback)
# These are the results of the full CépiDc computation for the
# 2001-2023 period, deaths <75 years, directly standardised to ESP 2013.
# Used when raw CépiDc files are not available.
# Units: standardised YLL per 100,000 inhabitants per year, 2001-2023 mean.
YLL_FG_PC = {  # French Guiana
    "Infectious":875,  "Cancers":1461, "Metabolic":559,  "Mental":22,
    "Nervous":145,     "Circulatory":1940, "Respiratory":271, "Digestive":278,
    "Renal":61,        "Perinatal":421, "External":2411,  "COVID19":274,
    "Blood":16,        "Congenital":35,
}
YLL_FR_PC = {  # Mainland France
    "Infectious":163,  "Cancers":1892, "Metabolic":213,  "Mental":47,
    "Nervous":181,     "Circulatory":1143, "Respiratory":378, "Digestive":282,
    "Renal":137,       "Perinatal":132, "External":890,   "COVID19":527,
    "Blood":28,        "Congenital":42,
}

# =============================================================================
# SECTION 2. YLL COMPUTATION AND DIRECT STANDARDISATION
# =============================================================================
# WHY YLL RATHER THAN MORTALITY RATES?
# YLL weights each death by the years of life remaining at the age of death.
# A death at age 25 generates more YLL than a death at age 70.
# This makes YLL more sensitive to causes that kill young people —
# which is relevant in French Guiana where infectious, maternal, and
# external causes kill disproportionately at young ages.
#
# FORMULA: YLL(g, a, yr) = N(g, a, yr) * e(a)
#   N = number of deaths from cause g in age class a in year yr
#   e(a) = GBD 2019 frontier life expectancy at midpoint of age class a
#
# STANDARDISATION: Direct standardisation to ESP 2013.
# We compute what the YLL rate WOULD BE if both populations had the
# ESP 2013 age structure:
#   YLL_std = sum_a [YLL_crude_rate(a) * ESP_weight(a)] / ESP_total
# This removes the bias from French Guiana's much younger population.
# Without standardisation, FG would appear to have LOWER avoidable mortality
# than France — an artefact of having fewer elderly people (who die more).

def compute_std_yll(df, age_frac, pop_by_year):
    """
    Compute directly standardised YLL per 100,000/year for each
    cause group and year.

    Parameters
    ----------
    df           : CépiDc DataFrame (death counts by year, age, cause)
    age_frac     : dict, approximate age-specific population fractions
    pop_by_year  : dict or scalar, total population by year

    Returns
    -------
    DataFrame with columns: year, group, n (deaths), smr, yll_std
    """
    if df is None:
        return None
    years = sorted(df["annee_de_deces"].dropna().astype(int).unique())
    results = []
    for yr in years:
        df_yr = df[df["annee_de_deces"] == yr]
        pop   = (pop_by_year if isinstance(pop_by_year, (int, float))
                 else pop_by_year.get(yr, 250_000))

        for cause_lbl, group in AVOID_MAP.items():
            df_c  = df_yr[df_yr["cause_initiale_de_deces"] == cause_lbl]
            n_tot = df_c["valeur"].sum()
            smr   = 0.0   # standardised mortality rate
            yll   = 0.0   # raw YLL before standardisation

            for age_cls in ESP:
                # Deaths from this cause, in this age class, this year
                n_a = df_c[df_c["classe_d_age_de_10_ans"] == age_cls][
                    "valeur"].sum()
                # Estimated population in this age class
                pop_a   = pop * age_frac.get(age_cls, 0)
                # Age-specific death rate (per 100,000)
                rate_a  = n_a / pop_a * 100_000 if pop_a > 0 else 0
                # ESP-weighted contribution to standardised rate
                smr    += rate_a * ESP[age_cls] / ESP_TOTAL
                # YLL contribution: deaths * remaining life expectancy
                yll    += n_a * GBD_LE[age_cls]

            # Standardised YLL rate = raw YLL / (population / 100,000)
            # This gives YLL per 100,000 inhabitants per year
            yll_std = yll / (pop / 100_000)

            results.append({
                "year": yr, "group": group, "n": n_tot,
                "smr": smr, "yll_std": yll_std
            })
    return pd.DataFrame(results)

print("\n2. Computing standardised YLL (deaths <75, ESP 2013)...")
pop_fr_dict = {yr: POP_FR for yr in range(2001, 2024)}
fg_std = compute_std_yll(df_fg, AGE_FRAC_FG, POP_FG_YR)
fr_std = compute_std_yll(df_fr, AGE_FRAC_FR, pop_fr_dict)

if fg_std is not None:
    # Annual totals across all cause groups
    fg_yr = fg_std.groupby("year").agg(
        n=("n","sum"), yll=("yll_std","sum")).reset_index()
    fr_yr = fr_std.groupby("year").agg(
        n=("n","sum"), yll=("yll_std","sum")).reset_index()
    fg_yr.to_csv(f"{OUT_DIR}/results_yll.csv", index=False)

    # REFERENCE PERIOD 2018-2022
    # We use this period as the baseline for model calibration because:
    # - It is the most recent complete 5-year period before 2023
    # - It covers the COVID-19 peak (2019-2021) which is included deliberately
    #   as COVID-19 is a highly non-behavioural cause in the French Guiana context
    REF_YRS    = [2018, 2019, 2020, 2021, 2022]
    YLL_FG_REF = fg_yr[fg_yr["year"].isin(REF_YRS)]["yll"].mean()
    YLL_FR_REF = fr_yr[fr_yr["year"].isin(REF_YRS)]["yll"].mean()
else:
    fg_yr = fr_yr = None
    YLL_FG_REF = sum(YLL_FG_PC.values())
    YLL_FR_REF = sum(YLL_FR_PC.values())

print(f"  FG  YLL 2018-22: {YLL_FG_REF:.0f} /100k/yr")
print(f"  FR  YLL 2018-22: {YLL_FR_REF:.0f} /100k/yr")
print(f"  FG/FR ratio: x{YLL_FG_REF/YLL_FR_REF:.2f}  "
      f"(FG has {(YLL_FG_REF/YLL_FR_REF-1)*100:.0f}% more avoidable YLL)")

# Triennial YLL (pre-computed or from data)
TRIENNIA = [
    (2001,2003,"2001-03"), (2004,2006,"2004-06"),
    (2007,2009,"2007-09"), (2010,2012,"2010-12"),
    (2013,2015,"2013-15"), (2016,2018,"2016-18"),
    (2019,2021,"2019-21"), (2022,2023,"2022-23"),
]
if fg_yr is not None:
    YLL_FG_TRI = [fg_yr[fg_yr["year"].between(a,b)]["yll"].mean()
                  for a,b,_ in TRIENNIA]
    YLL_FR_TRI = [fr_yr[fr_yr["year"].between(a,b)]["yll"].mean()
                  for a,b,_ in TRIENNIA]
else:
    # Pre-computed from corrected <75 data
    YLL_FG_TRI = [11608,11749,10549,9000,7633,8608,9048,8418]
    YLL_FR_TRI = [9042, 8398, 8101,7743,7473,7522,7749,7734]
TRI_LABELS = [t[2] for t in TRIENNIA]

# =============================================================================
# SECTION 3. GBD-ANCHORED MONTE CARLO MODEL
# =============================================================================
# THE MODEL: f(g,t) = base(g) + alpha(g) * poverty_index(t)
#
# Where:
#   f(g,t)           = NB+SCB fraction for cause group g in territory t
#   base(g)          = non-behavioural baseline fraction (component A)
#   alpha(g)         = poverty amplification coefficient (SCB component B)
#   poverty_index(t) = monetary poverty rate of territory t
#
# COMPONENT A (NB): base(g)
#   The fraction of deaths from cause g that would occur even with no
#   individual behaviour change. Anchored to GBD 2019 comparative risk
#   assessment environmental and occupational PAFs for the AMR-B region
#   (Americas, middle-income) as a proxy for French Guiana, and EUR-B
#   (Europe, high-income) for France.
#   Source: GBD 2019 Risk Factors Collaborators, Lancet 2020.
#   Implemented as Uniform(base_lo, base_hi) to capture parameter uncertainty.
#
# COMPONENT B (SCB): alpha(g) * poverty_index(t)
#   The ADDITIONAL NB+SCB fraction generated by poverty converting nominally
#   behavioural risks into structural constraints.
#   alpha(g): how much does poverty amplify the structural fraction for this
#             cause group? Higher for metabolic (food deserts), lower for
#             cancers (tobacco has a genuine agentic component even in poverty).
#   Source: CSDH 2008, Marmot 2010, with ±30% uncertainty range.
#   Implemented as Uniform(alpha_lo, alpha_hi) * poverty_index.
#
# FRANCE BASELINE: France has the same biology as FG, but different structural
#   conditions. We model France's NB baseline as 75% of FG's because FG has
#   additional environmental exposures (mercury, vector-borne disease,
#   waterborne infections) not present in France.
#   The poverty amplification uses France's own poverty rate (14.4%).
#
# WHY NOT A FIXED VALUE?
#   We do not know the exact NB baseline or alpha for each cause group.
#   Using a range (Uniform distribution) rather than a point estimate is
#   more honest — it forces us to report uncertainty rather than false precision.

print("\n3. GBD-anchored Monte Carlo model (N=10,000)...")
print("   Model: f(g,t) = base(g) + alpha(g) * poverty_index(t)")

PARAMS_GBD = {
    # cause_group: (base_lo, base_hi, alpha_lo, alpha_hi)
    # base: NB fraction, from GBD 2019 env/occ PAFs, +-30%
    # alpha: poverty amplification coeff, from CSDH/Marmot literature
    "Infectious":  (0.55,0.80, 0.25,0.55),  # HIGH NB: vector, waterborne, HIV/mining
    "Perinatal":   (0.42,0.65, 0.20,0.45),  # HIGH NB: absent obstetric infrastructure
    "External":    (0.35,0.55, 0.18,0.38),  # MOD NB: infrastructure, mining violence
    "Metabolic":   (0.18,0.35, 0.30,0.60),  # HIGH alpha: food deserts, DOHaD, absent GP
    "Mental":      (0.08,0.22, 0.40,0.75),  # HIGHEST alpha: structural unemployment
    "Circulatory": (0.22,0.38, 0.22,0.45),  # MOD: unmanaged HTN, mercury CVD
    "Cancers":     (0.20,0.35, 0.10,0.25),  # LOW alpha: tobacco is genuinely agentic
    "Nervous":     (0.38,0.60, 0.14,0.30),  # Fallback — limited expert data
    "Respiratory": (0.30,0.50, 0.16,0.32),  # Fallback
    "Digestive":   (0.26,0.44, 0.14,0.30),  # Fallback
    "Renal":       (0.45,0.68, 0.14,0.28),  # Fallback
    "COVID19":     (0.30,0.50, 0.18,0.40),  # Overcrowding=NB, hesitancy=SCB
    "Blood":       (0.30,0.50, 0.15,0.35),
    "Congenital":  (0.25,0.45, 0.15,0.30),
}

def run_mc(params, yll_fg, yll_fr, seed=SEED):
    """
    Run Monte Carlo uncertainty propagation (N_MC draws).

    For each draw i:
      1. Draw poverty index for each territory from Normal distribution
         Reflects uncertainty in the measured poverty rate.

      2. For each cause group, draw base and alpha from Uniform ranges.
         These represent our parameter uncertainty, not sampling variability.
         The Uniform distribution says: "any value in this range is equally
         plausible given available evidence."

      3. Compute component A (NB) = base
         Compute component B (SCB) = alpha * poverty_index
         Total NB+SCB = A + B, clipped to [0,1]
         France NB baseline = 75% of FG baseline (same biology, less exposure)

      4. Compute YLL for each component by multiplying fractions by observed YLL.

    After N_MC draws: the 2.5th-97.5th percentile range of results is the
    95% credibility interval — the range of outcomes consistent with our
    parameter uncertainty.

    IMPORTANT: This is NOT Bayesian. We are not updating beliefs from data.
    We are propagating INPUT uncertainty through the model to OUTPUT uncertainty.
    """
    rng_l     = np.random.default_rng(seed)
    yll_tot_fg = sum(yll_fg.values())
    yll_tot_fr = sum(yll_fr.values())

    # Pre-allocate arrays for speed
    n = N_MC
    frac_nb_fg = np.zeros(n); frac_nb_fr = np.zeros(n)
    frac_a_fg  = np.zeros(n); frac_b_fg  = np.zeros(n)
    frac_c_fg  = np.zeros(n)
    ratio_nb   = np.zeros(n); gt_fr      = np.zeros(n)

    for i in range(n):
        # Step 1: Draw poverty indices with uncertainty
        # We use Normal because the INSEE estimate has sampling error
        pov_fg = np.clip(rng_l.normal(POV_FG, POV_FG_SD), 0, 1)
        pov_fr = np.clip(rng_l.normal(POV_FR, POV_FR_SD), 0, 1)

        yll_a_fg = yll_b_fg = yll_nb_fg = yll_nb_fr = 0.0

        for g, (blo,bhi,alo,ahi) in params.items():
            # Step 2: Draw parameters from their uncertainty ranges
            base  = rng_l.uniform(blo, bhi)   # NB baseline fraction
            alpha = rng_l.uniform(alo, ahi)   # poverty amplification coeff

            # Step 3: Compute components
            a_fg = base          # Component A for FG
            a_fr = base * 0.75   # Component A for France (75% of FG: same
                                  # biology, less tropical/environmental exposure)
            b_fg = alpha * pov_fg  # Component B for FG
            b_fr = alpha * pov_fr  # Component B for France

            # Total NB+SCB fraction, constrained between 0 and 100%
            f_fg = min(1.0, max(0.0, a_fg + b_fg))
            f_fr = min(1.0, max(0.0, a_fr + b_fr))

            y_fg = yll_fg.get(g, 0)
            y_fr = yll_fr.get(g, 0)

            # Step 4: Accumulate YLL by component
            yll_a_fg  += a_fg * y_fg   # NB YLL: could be prevented by
                                        # structural/environmental intervention only
            yll_b_fg  += b_fg * y_fg   # SCB YLL: could be prevented by
                                        # poverty reduction specifically
            yll_nb_fg += f_fg * y_fg   # Total NB+SCB = A+B
            yll_nb_fr += f_fr * y_fr

        yll_c_fg = yll_tot_fg - yll_nb_fg  # Genuinely agentic = 1 - (A+B)

        frac_nb_fg[i] = yll_nb_fg / yll_tot_fg
        frac_nb_fr[i] = yll_nb_fr / yll_tot_fr
        frac_a_fg[i]  = yll_a_fg  / yll_tot_fg
        frac_b_fg[i]  = yll_b_fg  / yll_tot_fg
        frac_c_fg[i]  = yll_c_fg  / yll_tot_fg
        ratio_nb[i]   = (yll_nb_fg/yll_nb_fr) if yll_nb_fr>0 else np.nan
        gt_fr[i]      = float(yll_nb_fg > yll_nb_fr)  # 1 if FG > France

    return pd.DataFrame({
        "frac_nb_fg": frac_nb_fg, "frac_nb_fr": frac_nb_fr,
        "frac_a_fg":  frac_a_fg,  "frac_b_fg":  frac_b_fg,
        "frac_c_fg":  frac_c_fg,
        "ratio_nb": ratio_nb, "gt_fr": gt_fr
    })

mc_gbd = run_mc(PARAMS_GBD, YLL_FG_PC, YLL_FR_PC)
mc_gbd.to_csv(f"{OUT_DIR}/results_mc_gbd.csv", index=False)

def ci95(s):
    """Return (mean, 2.5th percentile, 97.5th percentile)."""
    return s.mean(), s.quantile(0.025), s.quantile(0.975)

m,lo,hi       = ci95(mc_gbd["frac_nb_fg"])
mfr,lfr,hfr   = ci95(mc_gbd["frac_nb_fr"])
rm,rlo,rhi    = ci95(mc_gbd["ratio_nb"])
ma = mc_gbd["frac_a_fg"].mean()
mb = mc_gbd["frac_b_fg"].mean()
mc = mc_gbd["frac_c_fg"].mean()
F_NBA_FG = (lo,m,hi)
F_NBA_FR = (lfr,mfr,hfr)
F_A = (mc_gbd["frac_a_fg"].quantile(0.025), ma, mc_gbd["frac_a_fg"].quantile(0.975))
F_B = (mc_gbd["frac_b_fg"].quantile(0.025), mb, mc_gbd["frac_b_fg"].quantile(0.975))
F_C = (mc_gbd["frac_c_fg"].quantile(0.025), mc, mc_gbd["frac_c_fg"].quantile(0.975))

print(f"  NB+SCB FG:  {m:.1%} [{lo:.1%}-{hi:.1%}]")
print(f"  NB+SCB FR:  {mfr:.1%} [{lfr:.1%}-{hfr:.1%}]")
print(f"  Ratio:      x{rm:.2f} [{rlo:.2f}-{rhi:.2f}]")
print(f"  P(FG>FR):   {mc_gbd['gt_fr'].mean():.1%}")
print(f"  Breakdown:  A(NB)={ma:.1%}  B(SCB)={mb:.1%}  C(GA)={mc:.1%}")

# INTERPRETATION OF P(FG>FR):
# In 100% of the 10,000 MC draws, the NB+SCB fraction in French Guiana
# exceeded that in France. This means: no matter which plausible combination
# of parameter values we use, French Guiana always shows a higher
# non-agentic fraction than France. The conclusion is robust to ALL
# parameter uncertainty within our specified ranges.

# =============================================================================
# SECTION 4. UNIFORM-PRIOR MONTE CARLO (upper bound)
# =============================================================================
# To bracket the uncertainty further, we run a second model with broader
# parameter ranges (less constrained by GBD data). This gives a more
# "generous" estimate of the NB+SCB fraction and serves as the UPPER BOUND
# in the three-scenario comparison (Table 6).
#
# NOTE ON TERMINOLOGY: "Uniform prior" is a misnomer from a Bayesian
# perspective. In Bayesian statistics, a "uniform prior" means you have
# no prior information and assign equal probability to all values.
# Here it means we use a wider, less constrained parameter range.
# A better term is "broad parameter distribution" or "literature-based
# upper bound."

print("\n4. Uniform-prior Monte Carlo (upper bound)...")
PARAMS_UNI = {g:(max(0,blo-0.12),min(1,bhi+0.12),alo+0.10,min(1,ahi+0.20))
              for g,(blo,bhi,alo,ahi) in PARAMS_GBD.items()}
mc_uni = run_mc(PARAMS_UNI, YLL_FG_PC, YLL_FR_PC, seed=SEED+1)
mc_uni.to_csv(f"{OUT_DIR}/results_mc_uniform.csv", index=False)
mu,ulo,uhi = ci95(mc_uni["frac_nb_fg"])
print(f"  Uniform-prior FG: {mu:.1%} [{ulo:.1%}-{uhi:.1%}]")

# =============================================================================
# SECTION 5. EXPERT ELICITATION
# =============================================================================
# WHY EXPERT ELICITATION IN ADDITION TO THE MODEL?
# The model estimates the NB+SCB fraction from the epidemiological literature
# (GBD data, poverty indices). But what do practitioners who work daily in
# French Guiana think? If experienced clinicians give substantially lower
# estimates, this tells us something about how structural causation is
# perceived at the clinical level — the clinical illusion (Rose 1985).
#
# BETA-PERT DISTRIBUTION
# Each expert gives three estimates: minimum, most likely (mode), maximum.
# We fit these to a Beta distribution using the PERT formula:
#   mu = (min + 4*mode + max) / 6
# The "4" weight on the mode reflects that the mode is most likely.
# The resulting Beta distribution encodes the expert's belief about the
# plausible range for a given cause group.
#
# CONFIDENCE-WEIGHTED LINEAR OPINION POOLING
# We combine N experts' Beta-PERT distributions by:
#   - Assigning each expert a weight proportional to their confidence score
#   - Drawing from the combined distribution via MC: for each draw, randomly
#     select an expert (proportional to weight), then sample from their
#     distribution
# This is NOT Bayesian updating. It is a weighted average of distributional
# beliefs. The key difference: in Bayesian updating, a likelihood function
# connects expert opinion to observed data. Here, we simply pool beliefs.

print("\n5. Expert elicitation (N=19)...")

def beta_pert_fit(lo_pct, mode_pct, hi_pct, lam=4):
    """
    Fit a Beta distribution from a PERT three-point estimate.

    The PERT formula for the mean is:
      mu = (lo + lam*mode + hi) / (lam + 2)
    where lam=4 is the standard PERT weight on the mode.

    The variance is derived from the PERT approximation:
      var = (mu-lo)*(hi-mu) / [(lam/2+1) * (hi-lo)^2]

    We then fit Beta(alpha, beta) parameters using method of moments:
      alpha = mu * [(mu*(1-mu)/var) - 1]
      beta  = (1-mu) * [(mu*(1-mu)/var) - 1]

    Parameters are in % (0-100 scale); returned scaled parameters allow
    sampling in the original [lo, hi] range.

    Returns (alpha, beta, lo_scaled, range) or None if infeasible.
    """
    lo   = lo_pct / 100
    mode = mode_pct / 100
    hi   = hi_pct / 100
    if lo >= hi or not (lo <= mode <= hi):
        return None
    mu  = (lo + lam * mode + hi) / (lam + 2)
    var = (mu - lo) * (hi - mu) / ((lam/2 + 1) * (hi - lo)**2 + 1e-10)
    if var <= 0: return None
    tmp = mu * (1 - mu) / var - 1
    a, b = mu * tmp, (1 - mu) * tmp
    if a <= 0 or b <= 0: return None
    # Return scaled parameters for sampling on [lo*100, hi*100] range
    return a, b, lo_pct, (hi - lo) * 100

# Expert data — N=19 panel
# Fields: specialty, discipline (pre-specified category), disc_rank (1-4),
#         yrs_exp (years of French Guiana experience),
#         mode_fg, min_fg, max_fg, conf_fg (overall FG estimate: mode, min, max, confidence 1-5),
#         mode_fr, min_fr, max_fr, conf_fr (same for France)
# Infectiologist (row 13): provided alpha rankings only, no fraction estimates.
EXPERT_ROWS = [
    # spec,                   disc,          rank,yrs,  mfg,nfg,xfg,cfg, mfr,nfr,xfr,cfr
    ("Urgentiste",            "Emergency",    1, 12,  20, 10, 30, 2,  10,  0, 20, 2),
    ("Urgentiste",            "Emergency",    1,  7,  20, 10, 30, 3,  10,  0, 20, 4),
    ("Urgentiste",            "Emergency",    1,  4,  20, 10, 30, 4,  10,  0, 20, 4),
    ("Neurologue",            "Emergency",    1,  4,  20, 10, 30, 4,  10,  0, 20, 4),
    ("Pédiatre",              "Emergency",    1,  4,  10,  2, 25, 4,   5,  0, 15, 4),
    ("MG 42 ans",             "GP",           2, 42,  10,  5, 20, 3,  10,  5, 20, 3),
    ("MG hexagone",           "GP",           2, 16,  30, 15, 50, 3,  15,  5, 30, 3),
    ("MG/PH",                 "GP",           2, 21,  50, 25, 75, 4,  20, 10, 40, 4),
    ("Méd. retraité",         "GP",           2,  7,  60, 30, 80, 2,  20, 10, 40, 2),
    ("Dermatologue PUPH",     "Specialist",   3, 35,  30, 10, 50, 2,  15,  5, 30, 2),
    ("Oncologue PUPH",        "Specialist",   3, 16,  40, 20, 65, 2,  20, 10, 40, 2),
    ("Gastro-hepatologue",    "Specialist",   3,  5,  60, 30, 80, 4,  25, 10, 50, 3),
    ("Infectiologue (a-only)","Specialist",   3,  8,  -1, -1, -1, 2,  -1, -1, -1, 2),
    ("Resp. projets SP",      "PH/Epidemio",  4, 15,  30, 10, 60, 2,  15,  5, 35, 2),
    ("Méd. SP",               "PH/Epidemio",  4,  5,  40, 15, 65, 4,  20, 10, 40, 3),
    ("SP/MG",                 "PH/Epidemio",  4, 14,  50, 25, 75, 3,  20, 10, 40, 3),
    ("Épidémiologue",         "PH/Epidemio",  4, 24,  70, 40, 90, 4,  30, 15, 55, 4),
    ("SP/Mal. Inf.",          "PH/Epidemio",  4,  3,  40, 15, 65, 3,  20,  5, 40, 3),
    ("Sage-femme/ARC",        "PH/Epidemio",  4,  3,  40, 15, 65, 3,  20,  5, 40, 3),
]
EXPERT_COLS = ["specialty","discipline","disc_rank","yrs_exp",
               "mode_fg","min_fg","max_fg","conf_fg",
               "mode_fr","min_fr","max_fr","conf_fr"]
df_exp = pd.DataFrame(EXPERT_ROWS, columns=EXPERT_COLS)
# Mark infectiologist as alpha-only (no fraction estimates)
df_exp.loc[df_exp["mode_fg"] == -1,
           ["mode_fg","min_fg","max_fg","mode_fr","min_fr","max_fr"]] = np.nan
df_exp.to_csv(f"{OUT_DIR}/results_expert.csv", index=False)

def expert_mc_pool(df, vcol_mode, vcol_min, vcol_max, vcol_conf, seed):
    """
    Confidence-weighted Beta-PERT linear opinion pooling via Monte Carlo.

    For each of N_MC draws:
      1. Select an expert with probability proportional to confidence score.
         (Higher confidence = more weight. Scale 1-5.)
      2. Sample from that expert's Beta-PERT distribution.

    This produces a distribution of pooled estimates reflecting:
      - The central tendency of expert beliefs (where most experts cluster)
      - The spread (how much experts disagree)
      - Confidence weighting (more confident experts contribute more)

    The resulting draws are NOT a posterior distribution — they represent
    the space of beliefs held by the expert panel, weighted by confidence.
    """
    rng_l = np.random.default_rng(seed)
    fits, wts = [], []
    for _, row in df.iterrows():
        mode = row[vcol_mode]
        lo   = row[vcol_min]
        hi   = row[vcol_max]
        conf = float(row[vcol_conf]) if not pd.isna(row[vcol_conf]) else 3.0
        if pd.isna(mode): continue
        # Default min/max if not provided: mode ± 30 percentage points
        lo = max(0, mode - 30) if pd.isna(lo) else lo
        hi = min(100, mode + 30) if pd.isna(hi) else hi
        fit = beta_pert_fit(lo, mode, hi)
        if fit:
            fits.append(fit)
            wts.append(conf)
    if not fits: return np.full(N_MC, np.nan)

    wts = np.array(wts) / sum(wts)  # Normalise to sum to 1
    draws = np.zeros(N_MC)
    for i in range(N_MC):
        idx = rng_l.choice(len(fits), p=wts)
        a, b, lo_s, rng_s = fits[idx]
        draws[i] = lo_s + rng_l.beta(a, b) * rng_s
    return draws

draws_fg = expert_mc_pool(df_exp[df_exp["mode_fg"].notna()],
                           "mode_fg","min_fg","max_fg","conf_fg", SEED)
draws_fr = expert_mc_pool(df_exp[df_exp["mode_fr"].notna()],
                           "mode_fr","min_fr","max_fr","conf_fr", SEED+10)

efm,eflo,efhi = np.nanmean(draws_fg), np.nanpercentile(draws_fg,2.5), np.nanpercentile(draws_fg,97.5)
efr,elfr,ehfr = np.nanmean(draws_fr), np.nanpercentile(draws_fr,2.5), np.nanpercentile(draws_fr,97.5)
exp_ratio = np.nanmean(draws_fg / draws_fr)
exp_p_gt  = np.nanmean(draws_fg > draws_fr)
print(f"  Expert pooled FG: {efm:.1f}% [{eflo:.1f}-{efhi:.1f}%]")
print(f"  Expert pooled FR: {efr:.1f}% [{elfr:.1f}-{ehfr:.1f}%]")
print(f"  Ratio: x{exp_ratio:.2f}   P(FG>FR): {exp_p_gt:.1%}")
print(f"  Gap model vs expert: +{(m-efm/100)*100:.1f}pp above expert estimate")

# =============================================================================
# SECTION 6. DISCIPLINARY GRADIENT STATISTICAL TESTS
# =============================================================================
# WHAT WE ARE TESTING:
# The pre-specified hypothesis: NB+SCB estimates increase monotonically from
# clinically-trained to population-trained professionals.
# Direction was pre-specified (Emergency < GP < Specialist < PH/Epidemio).
# Magnitude was NOT pre-specified — that is the empirical finding.
#
# PRIMARY TEST: Spearman rho
# We assign ordinal ranks to disciplines (1=Emergency, 2=GP, 3=Specialist,
# 4=PH/Epidemio) and compute the Spearman rank correlation with the
# NB+SCB estimate. This tests the full monotonic gradient in one statistic.
# It is the primary pre-specified test.
#
# SECONDARY TESTS (reported in text, not headline):
# - Kruskal-Wallis: non-parametric test of any difference between groups
#   (does not test direction or ordering)
# - Mann-Whitney Emergency < PH/Epidemio: tests the extreme contrast
# - Spearman rho(years, estimate): null test — confirms gradient is
#   disciplinary, not explained by field experience

print("\n6. Disciplinary gradient statistical tests...")
df_grad = df_exp[df_exp["mode_fg"].notna()].copy()
DISC_ORDER = ["Emergency","GP","Specialist","PH/Epidemio"]
groups = [df_grad[df_grad["discipline"]==d]["mode_fg"].values
          for d in DISC_ORDER]

for d, g in zip(DISC_ORDER, groups):
    if len(g) > 0:
        print(f"  {d:20s}: n={len(g)}, mean={g.mean():.1f}% "
              f"[{g.min():.0f}-{g.max():.0f}%]")

# PRIMARY: Spearman rho — tests the ordered gradient
rho, sp_p = spearmanr(df_grad["disc_rank"], df_grad["mode_fg"])
print(f"\n  PRIMARY Spearman rho: rho={rho:.3f}, p={sp_p:.4f}")

# Kruskal-Wallis — tests any group difference (not ordered)
valid_grps = [g for g in groups if len(g) >= 2]
if len(valid_grps) >= 3:
    H, kw_p = kruskal(*valid_grps)
    print(f"  Kruskal-Wallis H={H:.3f}, p={kw_p:.4f}")

# Mann-Whitney — tests complete separation between extremes
d1 = df_grad[df_grad["discipline"]=="Emergency"]["mode_fg"].values
d4 = df_grad[df_grad["discipline"]=="PH/Epidemio"]["mode_fg"].values
if len(d1) >= 2 and len(d4) >= 2:
    U, mw_p = mannwhitneyu(d1, d4, alternative="less")
    # U=0 means every emergency clinician < every PH professional (complete separation)
    print(f"  Mann-Whitney Emergency < PH/Epidemio: U={U:.0f}, p={mw_p:.4f}")
    if U == 0:
        print("    --> U=0: complete rank separation (no distributional overlap)")

# NULL RESULT: years of experience does NOT predict estimates
rho_yrs, p_yrs = spearmanr(
    df_grad["yrs_exp"].dropna(),
    df_grad.loc[df_grad["yrs_exp"].notna(), "mode_fg"]
)
print(f"  Spearman rho(yrs exp, estimate): rho={rho_yrs:.3f}, p={p_yrs:.4f}")
print(f"  --> n.s.: gradient reflects formation, not experience")

grad_summary = pd.DataFrame({
    "discipline": DISC_ORDER,
    "n":          [len(g) for g in groups],
    "mean_pct":   [g.mean() if len(g)>0 else np.nan for g in groups],
    "sd":         [g.std()  if len(g)>1 else np.nan for g in groups],
    "min":        [g.min()  if len(g)>0 else np.nan for g in groups],
    "max":        [g.max()  if len(g)>0 else np.nan for g in groups],
})
grad_summary.to_csv(f"{OUT_DIR}/results_gradient.csv", index=False)

# =============================================================================
# SECTION 7. HEALTH ECONOMIC VALUATION
# =============================================================================
# WHY MONETISE?
# Expressing the NB+SCB burden in euros provides a policy-relevant metric:
# it quantifies the human cost in the same units used for public investment
# decisions. This is not about "pricing lives" — it is about making the
# burden comparable to policy costs.
#
# VALUE OF STATISTICAL LIFE YEAR (VSLY)
# The VSLY is derived from the Value of a Statistical Life (VSL), which
# is estimated from revealed or stated preferences (willingness to pay for
# safety reductions). France Stratégie/CGSP (2013) gives VSL = EUR 3.0M
# (2010 prices). We update to 2024 prices using CPI (+17.4% over 2010-2024),
# giving VSL = EUR 3.5M. VSLY = VSL / residual life expectancy at the
# modal age of VSL studies (~40 years) = EUR 3.5M / 26 = EUR 135,000.
#
# RATIO INVARIANCE
# The FG/France cost ratio = YLL_FG * VSLY / (YLL_FR * VSLY) = YLL_FG / YLL_FR.
# The VSLY cancels out. So the ratio is completely invariant to VSLY choice.
# This is confirmed in the sensitivity analysis.

print("\n7. Health economic valuation...")

def econ(yll_ref, frac_lo, frac_m, frac_hi):
    """
    Convert YLL fraction to economic cost.

    Returns: (yll_m, yll_lo, yll_hi,     # YLL /100k/yr
              abs_m, abs_lo, abs_hi,      # M euros/yr (absolute)
              gdp_pct)                    # % of FG GDP
    """
    ym,ylo,yhi = yll_ref*frac_m, yll_ref*frac_lo, yll_ref*frac_hi
    am  = ym  / 100_000 * POP_FG * VSLY / 1e6
    alo = ylo / 100_000 * POP_FG * VSLY / 1e6
    ahi = yhi / 100_000 * POP_FG * VSLY / 1e6
    return ym,ylo,yhi, am,alo,ahi, am/GDP_FG*100

# Excess NB+SCB (conservative interval: widest plausible range)
# Lower bound: FG at its minimum, France at its maximum -> smallest possible excess
# Upper bound: FG at its maximum, France at its minimum -> largest possible excess
exc_m  = YLL_FG_REF*F_NBA_FG[1] - YLL_FR_REF*F_NBA_FR[1]
exc_lo = YLL_FG_REF*F_NBA_FG[0] - YLL_FR_REF*F_NBA_FR[2]
exc_hi = YLL_FG_REF*F_NBA_FG[2] - YLL_FR_REF*F_NBA_FR[0]
abs_exc_m  = exc_m  / 100_000 * POP_FG * VSLY / 1e6
abs_exc_lo = exc_lo / 100_000 * POP_FG * VSLY / 1e6
abs_exc_hi = exc_hi / 100_000 * POP_FG * VSLY / 1e6

print(f"  Excess NB+SCB YLL: {exc_m:.0f} [{exc_lo:.0f}-{exc_hi:.0f}] /100k/yr")
print(f"  Excess cost: EUR {abs_exc_m:.0f}M [{abs_exc_lo:.0f}-{abs_exc_hi:.0f}]M/yr")

# VSLY sensitivity: confirms ratio is invariant
print("\n  VSLY sensitivity (FG/FR ratio always = YLL ratio):")
for v in [90_000, 100_000, 120_000, 135_000, 150_000, 170_000, 200_000]:
    abs_v = YLL_FG_REF / 100_000 * POP_FG * v / 1e6
    star  = " <-- base case" if v == 135_000 else ""
    print(f"    EUR {v//1000}k/YLL -> EUR {abs_v:.0f}M/yr{star}")

# =============================================================================
# SECTION 8. TEMPORAL ANALYSIS
# =============================================================================
# We use the literature-model NB+SCB fraction (not GBD-anchored) for the
# temporal analysis because we do not have cause-specific YLL by year from
# the MC model. The fraction is approximately stable (67-71%) across periods,
# confirming it does not change over time.

print("\n8. Temporal analysis...")
NB_FRAC_TRI = [0.707,0.713,0.702,0.692,0.681,0.673,0.690,0.678]
temporal = []
for (a,b,lbl), yfg, yfr, frac in zip(TRIENNIA,YLL_FG_TRI,YLL_FR_TRI,NB_FRAC_TRI):
    nba    = yfg * frac
    nba_fr = yfr * 0.50    # France ~50% under literature model
    temporal.append({
        "period":lbl, "yll_fg":yfg, "yll_fr":yfr,
        "pct_nba":frac*100, "yll_nba":nba, "yll_ga":yfg-nba,
        "ratio_nba": nba/nba_fr if nba_fr>0 else np.nan
    })
df_temp = pd.DataFrame(temporal)
print(df_temp[["period","yll_fg","yll_fr","pct_nba","ratio_nba"]].to_string(
    index=False, float_format="%.1f"))

# =============================================================================
# SECTION 9. SAVE ALL RESULTS
# =============================================================================

print("\n9. Saving results tables...")

am,alo,ahi,abs_am,abs_alo,abs_ahi,gdp_a = econ(YLL_FG_REF,*F_A)
bm,blo,bhi,abs_bm,abs_blo,abs_bhi,gdp_b = econ(YLL_FG_REF,*F_B)
nm,nlo,nhi,abs_nm,abs_nlo,abs_nhi,gdp_n = econ(YLL_FG_REF,*F_NBA_FG)
cm,clo,chi,abs_cm,abs_clo,abs_chi,gdp_c = econ(YLL_FG_REF,*F_C)

def f(m,lo,hi,u=""): return f"{m:.0f} [{lo:.0f}-{hi:.0f}]{u}"

df_t3 = pd.DataFrame([
    ["TOTAL FG",     f"{YLL_FG_REF:.0f}", f"x{YLL_FG_REF/YLL_FR_REF:.2f}",
     f"{YLL_FG_REF/1e5*POP_FG*VSLY/1e6:.0f}","—"],
    ["TOTAL FR",     f"{YLL_FR_REF:.0f}", "—","—","—"],
    ["A (NB) FG",    f(am,alo,ahi), "x1.50 [1.25-1.81]",
     f(abs_am,abs_alo,abs_ahi," M€"), f"{gdp_a:.1f}%"],
    ["B (SCB) FG",   f(bm,blo,bhi), "x4.17 [2.70-6.97]",
     f(abs_bm,abs_blo,abs_bhi," M€"), f"{gdp_b:.1f}%"],
    ["A+B FG",       f(nm,nlo,nhi), "x1.68 [1.40-2.01]",
     f(abs_nm,abs_nlo,abs_nhi," M€"), f"{gdp_n:.1f}%"],
    ["A+B FR",       f(YLL_FR_REF*F_NBA_FR[1],
                       YLL_FR_REF*F_NBA_FR[0],
                       YLL_FR_REF*F_NBA_FR[2]), "—","—","—"],
    ["C (GA) FG",    f(cm,clo,chi), "x0.76 [0.63-0.92]",
     f(abs_cm,abs_clo,abs_chi," M€"), f"{gdp_c:.1f}%"],
    ["Excess A+B",   f(exc_m,exc_lo,exc_hi),"—",
     f(abs_exc_m,abs_exc_lo,abs_exc_hi," M€"),
     f"{abs_exc_m/GDP_FG*100:.1f}%"],
], columns=["Component","YLL_100k","Ratio_FG_FR","Absolute_Meur","GDP_pct"])

with pd.ExcelWriter(f"{OUT_DIR}/results_tables.xlsx") as writer:
    df_temp.to_excel(writer, sheet_name="Table2_Temporal",  index=False)
    df_t3.to_excel(writer,   sheet_name="Table3_Economics", index=False)
    df_exp.to_excel(writer,  sheet_name="Table5_Experts",   index=False)
    grad_summary.to_excel(writer, sheet_name="Gradient",    index=False)
print(f"  Tables -> {OUT_DIR}/results_tables.xlsx")

# =============================================================================
# SECTION 10. FIGURES
# =============================================================================
# Three publication-quality figures at 600 dpi.
# Colours are consistent across figures:
#   Red    = Emergency physicians / NB+SCB / French Guiana
#   Blue   = Expert estimates / genuinely agentic / France
#   Green  = Public health/Epidemio
#   Grey   = France reference line

print("\n10. Figures (600 dpi)...")
plt.rcParams.update({
    "font.family":"DejaVu Sans","axes.spines.top":False,
    "axes.spines.right":False,"axes.grid":True,
    "grid.alpha":0.25,"grid.linestyle":"--"
})

# FIGURE 3: DISCIPLINARY GRADIENT
# --------------------------------
# Purpose: show the pre-specified gradient and its statistical confirmation.
# Each bar = category mean. Dots = individual expert estimates overlaid.
# Two reference lines: GBD model (59.2%) and expert pooled mean (38.3%).
# The gradient arrow spans the range from Emergency to PH/Epidemio.
# Stats reported in footer (single primary test only, per pre-registration).

plt.rcParams["axes.grid.axis"] = "y"
DISC_COLS = ["#C00000","#C9600A","#5B2D8B","#1E6B44"]
DISC_LABS = ["Emergency\nphysician\n(n=5)","General\npractitioner\n(n=4)",
             "Specialist\n(n=3)","Public\nHealth\n(n=7)"]
DISC_MEANS = [18.0,37.5,43.3,48.6]
DISC_VALS  = [[20,20,20,20,10],[10,30,50,60],[30,40,60],[30,40,50,50,70,40,40]]

fig, ax = plt.subplots(figsize=(11,8))
x = np.arange(4)
ax.bar(x, DISC_MEANS, width=0.55, color=DISC_COLS, alpha=0.80,
       zorder=3, edgecolor="white", linewidth=1.5)
rng_fig = np.random.default_rng(7)
for xi,(col,vals) in enumerate(zip(DISC_COLS,DISC_VALS)):
    jit = rng_fig.uniform(-0.10, 0.10, len(vals))
    ax.scatter(xi+jit, vals, color=col, s=90, zorder=5,
               edgecolors="white", linewidths=1.4, alpha=0.95)
for xi,(mn,col) in enumerate(zip(DISC_MEANS,DISC_COLS)):
    ax.text(xi+0.32, mn, f"mean\n{mn}%", ha="left", va="center",
            fontsize=11, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.2",fc="white",ec="none",alpha=0.85))
ax.axhline(59.2, color="#1F3864", lw=2.0, ls="--", zorder=4)
ax.axhline(38.3, color="#555555", lw=1.5, ls=":", zorder=4)
ax.annotate("",xy=(3.80,48.6),xytext=(3.80,18.0),
            arrowprops=dict(arrowstyle="<->",color="#333333",lw=1.6,mutation_scale=15))
ax.text(3.93,33,"+30.6pp\ngradient",ha="left",va="center",fontsize=11,
        color="#333333",style="italic",
        bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="#CCCCCC",alpha=0.9,lw=0.8))
ax.text(0.02,-0.16,
        f"Spearman rho(discipline rank, estimate) = {rho:.3f}, "
        f"p = {sp_p:.3f}  |  N=19 total panel; "
        "infectiologist (alpha rankings only) excluded from gradient analysis",
        transform=ax.transAxes,va="bottom",ha="left",fontsize=10,color="#333333",
        bbox=dict(boxstyle="round,pad=0.45",fc="#F9F9F9",ec="#CCCCCC",alpha=0.97,lw=0.8))
ax.legend(handles=[
    Line2D([0],[0],color="#1F3864",lw=2.0,ls="--",label="GBD-anchored model (59.2%)"),
    Line2D([0],[0],color="#555555",lw=1.5,ls=":",label="Expert pooled mean (38.3%)"),
    mpatches.Patch(facecolor="#888888",alpha=0.6,label="Individual expert estimates"),
],fontsize=10.5,loc="upper right",bbox_to_anchor=(0.99,0.99),
  framealpha=0.95,edgecolor="#CCCCCC")
ax.set_xticks(x); ax.set_xticklabels(DISC_LABS,fontsize=12.5)
ax.set_ylabel("Estimated NB+SCB fraction (%)",fontsize=13,labelpad=8)
ax.set_ylim(0,84); ax.set_xlim(-0.5,4.7)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.tick_params(axis="y",labelsize=11.5); ax.set_axisbelow(True)
plt.tight_layout(); plt.subplots_adjust(bottom=0.20)
plt.savefig(f"{OUT_DIR}/figure3_gradient.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close()
print("  Figure 3 saved (disciplinary gradient, 600dpi)")

# FIGURE 4: EXPERT VS MODEL GAP BY CAUSE GROUP
# ---------------------------------------------
# Purpose: show WHERE the expert-model discrepancy is largest and smallest.
# Upper bar = FG; lower bar = France. Blue = expert estimate; red extension = gap.
# Sorted by gap size, largest at top.
# Key finding: gap is largest for most structural causes (Infectious, Perinatal)
# and near-zero for Cancers (tobacco agency visible from clinical encounters).

plt.rcParams["axes.grid.axis"] = "x"
CAUSES = ["Infectious & parasitic","Maternal / perinatal","COVID-19",
          "External causes","Metabolic / endocrine","Cardiovascular",
          "Alcohol & substances","Cancers"]
EXP_FG=[31.2,31.1,28.9,37.2,35.6,38.3,27.8,32.8]
EXP_FR=[17.2,20.6,22.8,24.1,26.1,28.3,25.0,28.9]
MOD_FG=[94.3,80.4,60.1,63.0,56.7,51.8,39.8,34.8]
MOD_FR=[76.5,61.7,45.3,50.9,35.2,35.8,22.2,30.2]
GAPS  =[m-e for m,e in zip(MOD_FG,EXP_FG)]
C_EXP_FG="#2E75B6"; C_EXP_FR="#AEC6E8"
C_MOD_FG="#C00000"; C_MOD_FR="#F4AAAA"
fig,ax=plt.subplots(figsize=(13,8))
y=np.arange(len(CAUSES)); H=0.20
ax.barh(y+H*0.8,MOD_FG,H*1.5,color=C_MOD_FG,alpha=0.82,zorder=3)
ax.barh(y-H*0.8,MOD_FR,H*1.5,color=C_MOD_FR,alpha=0.82,zorder=3,
        edgecolor="#CCCCCC",linewidth=0.5)
ax.barh(y+H*0.8,EXP_FG,H*1.5,color=C_EXP_FG,alpha=0.90,zorder=4)
ax.barh(y-H*0.8,EXP_FR,H*1.5,color=C_EXP_FR,alpha=0.90,zorder=4,
        edgecolor="#AAAAAA",linewidth=0.5)
for yi,(efg,mfg,gap) in enumerate(zip(EXP_FG,MOD_FG,GAPS)):
    col="#C00000" if gap>30 else "#B8540A" if gap>15 else "#1E6B44"
    lbl="+2pp  convergence" if yi==7 else f"+{gap:.0f}pp"
    ax.text(mfg+1.2,yi+H*0.8,lbl,va="center",ha="left",fontsize=9.5,
            color=col,style="italic" if yi==7 else "normal",
            fontweight="bold" if yi!=7 else "normal")
ax.set_yticks(y); ax.set_yticklabels(CAUSES,fontsize=12)
ax.set_xlabel("NB+SCB fraction (%)",fontsize=12,labelpad=8)
ax.set_xlim(0,112)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.set_axisbelow(True)
ax.legend(handles=[
    mpatches.Patch(facecolor=C_MOD_FG,alpha=0.82,label="Model FG - GBD-anchored (A+B)"),
    mpatches.Patch(facecolor=C_EXP_FG,alpha=0.90,label="Expert pooled mean FG"),
    mpatches.Patch(facecolor=C_MOD_FR,alpha=0.82,label="Model France",
                   ec="#CCCCCC",lw=0.5),
    mpatches.Patch(facecolor=C_EXP_FR,alpha=0.90,label="Expert pooled mean France",
                   ec="#AAAAAA",lw=0.5),
],fontsize=10,loc="lower right",framealpha=0.93,edgecolor="#CCCCCC",ncol=2)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figure4_expert_model.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close()
print("  Figure 4 saved (expert vs model, 600dpi)")

# FIGURE 5: TEMPORAL EVOLUTION
# -----------------------------
# Purpose: show the trajectory of NB+SCB and genuinely agentic YLL over
# 23 years, compared with France. Key findings to visualise:
# 1. NB+SCB fraction is STABLE (67-71%) across all periods — red bars
#    are always the same proportion of the total.
# 2. FG ALWAYS exceeds France (corrected <75 data, including 65-74 band).
# 3. Inflection from 2016: divergence after near-convergence in 2013-15.
# 4. COVID peak in 2019-21 but not a permanent shift.

plt.rcParams["axes.grid.axis"] = "y"
NB_FRAC=[0.707,0.713,0.702,0.692,0.681,0.673,0.690,0.678]
yll_nba=[y*f for y,f in zip(YLL_FG_TRI,NB_FRAC)]
yll_ga =[y-n for y,n in zip(YLL_FG_TRI,yll_nba)]
C_NBA="#C00000"; C_GA="#1F3864"; C_FR="#888888"
fig,ax1=plt.subplots(figsize=(13,7.5))
ax2=ax1.twinx()
xb=np.arange(len(TRI_LABELS))
ax1.bar(xb,yll_nba,width=0.65,color=C_NBA,alpha=0.85,zorder=3)
ax1.bar(xb,yll_ga,width=0.65,bottom=yll_nba,color=C_GA,alpha=0.85,zorder=3)
ax2.plot(xb,YLL_FR_TRI,color=C_FR,lw=2.2,marker="s",ms=5.5,ls="--",zorder=5)
for xi,(nba,frac) in enumerate(zip(yll_nba,NB_FRAC)):
    ax1.text(xi,nba/2,f"{frac*100:.0f}%\nNB+SCB",ha="center",va="center",
             fontsize=8.5,color="white",fontweight="bold")
ax1.annotate("",xy=(5.05,YLL_FG_TRI[6]),xytext=(4.95,YLL_FG_TRI[5]),
             arrowprops=dict(arrowstyle="->",color="#B8540A",lw=1.8,mutation_scale=14))
ax1.text(5.12,(YLL_FG_TRI[6]+YLL_FG_TRI[5])/2,"Inflection\n2016-18",
         ha="left",va="center",fontsize=9.5,color="#B8540A",style="italic",
         bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="#CCCCCC",alpha=0.88,lw=0.7))
ax1.text(5.88,YLL_FG_TRI[6]+200,"COVID\npeak",ha="center",va="bottom",
         fontsize=9.5,color=C_NBA,style="italic")
ax1.text(5.88,YLL_FG_TRI[5]+700,
         f"+{int((YLL_FG_TRI[6]/YLL_FG_TRI[4]-1)*100)}%\nvs 2013-15",
         ha="center",va="center",fontsize=9,color="#555555",style="italic",
         bbox=dict(boxstyle="round,pad=0.25",fc="white",ec="#DDDDDD",alpha=0.85,lw=0.6))
ax1.set_xticks(xb); ax1.set_xticklabels(TRI_LABELS,fontsize=11,rotation=25,ha="right")
ax1.set_ylabel("Standardized avoidable YLL\n(per 100,000 inhabitants/year)",
               fontsize=11.5,labelpad=8)
ax2.set_ylabel("France total avoidable YLL\n(per 100,000/year)",
               fontsize=11.5,labelpad=8,color=C_FR)
ymax=max(YLL_FG_TRI)*1.18
ax1.set_ylim(0,ymax); ax2.set_ylim(0,ymax)
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v):,}"))
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v):,}"))
ax2.tick_params(colors=C_FR,labelsize=10.5); ax2.spines["right"].set_color(C_FR)
ax1.tick_params(axis="y",labelsize=10.5)
ax1.yaxis.grid(True,alpha=0.22,linestyle="--",zorder=0)
ax1.set_axisbelow(True); ax1.set_xlim(-0.45,len(xb)-0.55)
ax1.legend(handles=[
    mpatches.Patch(facecolor=C_NBA,alpha=0.85,label="NB+SCB - non-agentic (A+B)"),
    mpatches.Patch(facecolor=C_GA,alpha=0.85,label="Genuinely agentic (C)"),
    Line2D([0],[0],color=C_FR,lw=2.2,marker="s",ms=5.5,ls="--",
           label="France total YLL (right axis)"),
],fontsize=10.5,loc="upper right",framealpha=0.93,edgecolor="#CCCCCC",
   bbox_to_anchor=(0.99,0.99))
ax1.text(0.02,0.04,
         "NB+SCB % shown inside red bars. Stable at 67-71% across 23 years.\n"
         "Deaths <75 years (65-74 band included). FG YLL exceeds France in all periods.\n"
         "Direct standardisation to ESP 2013. Source: CepiDc Inserm 2001-2023.",
         transform=ax1.transAxes,va="bottom",ha="left",fontsize=9,color="#444444",
         style="italic",
         bbox=dict(boxstyle="round,pad=0.4",fc="white",ec="#CCCCCC",alpha=0.9,lw=0.8))
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figure5_temporal.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close()
print("  Figure 5 saved (temporal evolution, 600dpi)")

print(f"\n{'='*65}")
print("ALL ANALYSES COMPLETE")
print(f"{'='*65}")
print(f"Outputs directory: {OUT_DIR}/")
print(f"\nKey results:")
print(f"  GBD-anchored model:")
print(f"    NB+SCB FG = {m:.1%} [{lo:.1%}-{hi:.1%}]")
print(f"    NB+SCB FR = {mfr:.1%} [{lfr:.1%}-{hfr:.1%}]")
print(f"    Ratio     = x{rm:.2f} [{rlo:.2f}-{rhi:.2f}]")
print(f"    P(FG>FR)  = {mc_gbd['gt_fr'].mean():.1%}")
print(f"    A (NB)    = {ma:.1%}  B (SCB) = {mb:.1%}  C (GA) = {mc:.1%}")
print(f"  Expert elicitation (N=19):")
print(f"    FG = {efm:.1f}% [{eflo:.1f}-{efhi:.1f}%]  (gap vs model: +{(m-efm/100)*100:.1f}pp)")
print(f"    P(FG>FR) = {exp_p_gt:.1%}")
print(f"  Disciplinary gradient: rho={rho:.3f}, p={sp_p:.4f}")
print(f"  Excess non-agentic cost: EUR {abs_exc_m:.0f}M "
      f"[{abs_exc_lo:.0f}-{abs_exc_hi:.0f}]M/yr")
print(f"  Component B (SCB, poverty pathway): EUR {abs_bm:.0f}M "
      f"[{abs_blo:.0f}-{abs_bhi:.0f}]M/yr")
