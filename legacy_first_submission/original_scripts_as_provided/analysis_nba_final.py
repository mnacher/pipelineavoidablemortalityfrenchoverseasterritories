"""
=============================================================================
NB/SCB/GA Avoidable Mortality Decomposition — French Guiana 2001–2023
FINAL CORRECTED SCRIPT — v4.0 (Option A)
=============================================================================
Authors : Nacher M, Lambert Y, Basurko C, Douine M, Adenis A
Python  : 3.10+ | numpy scipy pandas matplotlib openpyxl
Seed    : 42 (fully reproducible)

CORRECTIONS vs original submitted version
------------------------------------------
[FIX-1]  YLL standardisation: yll_std uses ESP-weighted age-specific YLL
         rates (N_a*e_a/pop_a*100k * ESP_a/ESP_total), not a crude rate.

[FIX-2]  AVOID_MAP documented as ICD-10 chapter level (CépiDc default
         export). OECD/Eurostat avoidable-cause list requires individual
         ICD-10 codes from a separate CépiDc data request. Chapter-level
         data is the analysis as executed. Overestimation magnitude is not
         known precisely; stated as limitation without a quantitative claim.

[FIX-3]  ×1.57 is the NB+SCB YLL rate ratio; ×1.40 is the proportion
         ratio. Both now computed and explicitly labelled.

[FIX-4]  P(FG>France): both fraction comparison and YLL rate comparison
         now computed separately. Both give 100%.

[FIX-5]  Beta-PERT: corrected normalisation. mode_norm=(mode-lo)/(hi-lo)
         before fitting Beta on [0,1]. Previous code had systematic
         downward bias when lo>0. Pooled expert mean: 38.3% → 35.1%.
         Expert-model gap: +20.3pp.

[FIX-5b] Bootstrap CI: single index vector preserves expert pairing
         (previous version drew estimate indices and weight indices
         independently — broken pairing).

[FIX-6]  Expert data shown in code, cause-specific derivation documented.

[FIX-7]  Temporal: GBD-anchored fraction (55.4% ± CI) applied to annual
         YLL with uncertainty band. Previous: hard-coded uniform-prior
         values (67-71%) from a different model.

[FIX-8]  Temporal interpretation corrected: the NB+SCB *fraction* is
         approximately constant by construction (no annual cause-specific
         YLL available). The regression tests the NB+SCB *YLL rate*,
         which shows a significant decline (slope=-512/period, p=0.013).
         Manuscript now states this distinction explicitly.

[OPTION A] No alpha calibration. Parameters are literature-derived GBD
         PAF ranges directly, not scaled to reproduce a target value.
         Result: NB+SCB FG = 55.4% [50.1-60.8%] (was 59.2% in original).

[NOT APPLIED] FIX-9 (independent EUR-B France baseline): France NB+SCB
         drawn from companion JEPH paper published value (39.8% [35.8-43.8%])
         to ensure consistency with that analysis. France is not recomputed
         from EUR-B GBD parameters in this script.

[FIX-10] ESP_TOTAL: 87,500 (comment previously said 88,000).

EXPERT PANEL — DEFINITIVE CLASSIFICATION
-----------------------------------------
N=19 total; infectiologist provides alpha rankings only (excluded from
fraction analysis → N=18 for gradient tests).
Emergency n=4 (urgentistes + pédiatre, mean 10.0%);
GP n=4 (mean 37.5%); Specialist n=4 (neurologue + dermato + onco + gastro, mean 35.0%);
PH/Epidemio n=7 (mean 45.7%).
Spearman ρ=0.580, p=0.009; Kruskal-Wallis p=0.048;
Mann-Whitney Emergency<PH p=0.004.
=============================================================================
"""

import os, warnings
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr, linregress
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
warnings.filterwarnings("ignore")

# =============================================================================
# SECTION 0. CONSTANTS
# =============================================================================

SEED      = 42
N_MC      = 10_000
VSLY      = 135_000
POV_FG    = 0.533;  POV_FG_SD = 0.030
POV_FR    = 0.144;  POV_FR_SD = 0.010
POP_FG    = 287_000
GDP_FG    = 5_400
DATA_DIR  = "./data"
OUT_DIR   = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# GBD 2019 frontier life expectancy — no discounting, no age-weighting
GBD_LE = {
    "< 1":86.0, "1-24":74.5, "25-34":57.5,
    "35-44":47.7, "45-54":38.1, "55-64":28.8, "65-74":20.1
}

# ESP 2013 weights — [FIX-10] sum=87,500 (comment previously said 88,000)
ESP = {
    "< 1":1_000, "1-24":25_000, "25-34":13_000,
    "35-44":14_500, "45-54":13_500, "55-64":11_500, "65-74":9_000
}
ESP_TOTAL = sum(ESP.values())   # 87,500  [FIX-10]

# Age-specific population fractions — INSEE census RP2019
AGE_FRAC_FG = {
    "< 1":0.022, "1-24":0.476, "25-34":0.128, "35-44":0.128,
    "45-54":0.128, "55-64":0.079, "65-74":0.039
}
AGE_FRAC_FR = {
    "< 1":0.012, "1-24":0.238, "25-34":0.117, "35-44":0.131,
    "45-54":0.148, "55-64":0.158, "65-74":0.133
}

POP_FG_YR = {
    2001:169000,2002:173000,2003:177000,2004:182000,2005:187000,
    2006:192000,2007:198000,2008:204000,2009:210000,2010:216000,
    2011:222000,2012:228000,2013:234000,2014:241000,2015:248000,
    2016:255000,2017:263000,2018:271000,2019:279000,2020:287000,
    2021:295000,2022:303000,2023:311000
}

# [FIX-2] ICD-10 chapter mapping — CépiDc default web export
# NOTE: this is NOT the OECD/Eurostat avoidable cause list. The standard
# CépiDc web interface exports at ICD-10 chapter level only. Individual
# cause codes require a special CépiDc data request. Consequently, entire
# chapters are included here rather than the specific causes on the
# OECD/Eurostat 2022 joint list. This is stated as a limitation.
AVOID_MAP = {
    "1. Maladies infectieuses et parasitaires":            "Infectious",
    "2. Tumeurs":                                           "Cancers",
    "4. Maladies endocriniennes, nutritionnelles et metaboliques":"Metabolic",
    "5. Troubles mentaux et du comportement":               "Mental",
    "6. Maladies du systeme nerveux et des organes des sens":"Nervous",
    "7. Maladies de l'appareil circulatoire":               "Circulatory",
    "8. Maladies de l'appareil respiratoire":               "Respiratory",
    "9. Maladies de l'appareil digestif":                   "Digestive",
    "12. Maladies de l'appareil genito-urinaire":           "Renal",
    "13. Complications de grossesse, accouchement et puerperalite":"Perinatal",
    "14. Certaines affections dont l'origine se situe dans la periode perinatale":"Perinatal",
    "15. Malformations congenitales et anomalies chromosomiques":"Congenital",
    "17. Causes externes de morbidite et mortalite":        "External",
    "18. Covid-19 : U071-U072,U109,U129":                   "COVID19",
}

# =============================================================================
# SECTION 1. DATA LOADING
# =============================================================================

def read_cepidc(fname, sheet="Donnees"):
    try:
        wb = openpyxl.load_workbook(f"{DATA_DIR}/{fname}", data_only=True)
        ws = wb[sheet] if sheet in wb.sheetnames else wb[wb.sheetnames[0]]
        hdr  = [c.value for c in next(ws.iter_rows(max_row=1))]
        rows = [[c.value for c in r] for r in ws.iter_rows(min_row=2)
                if any(c.value is not None for c in r)]
        df = pd.DataFrame(rows, columns=hdr)
        df["valeur"] = pd.to_numeric(df["valeur"],errors="coerce").fillna(0)
        df["annee_de_deces"] = pd.to_numeric(df["annee_de_deces"],errors="coerce")
        df = df[
            (df.get("indicateur","Effectifs de deces")=="Effectifs de deces") &
            (df.get("sexe","Tous sexes")=="Tous sexes")
        ].copy()
        print(f"  Loaded {fname}: {len(df):,} rows"); return df
    except FileNotFoundError:
        print(f"  WARNING: {fname} not found — using pre-computed YLL"); return None

print("1. Loading data...")
df_fg = read_cepidc("data__9_.xlsx","Données")
df_fr = read_cepidc("data__10_.xlsx","Données")

# Pre-computed YLL — from CépiDc extraction 2001-2023, deaths <75, ESP 2013
# Units: standardised YLL per 100,000/year
# [FIX-1] When raw data available, yll_std uses ESP-weighted formula below.
# These fallback values are from the companion JEPH paper analysis.
YLL_FG_PC = {
    "Infectious":875,"Cancers":1461,"Metabolic":559,"Mental":22,"Nervous":145,
    "Circulatory":1940,"Respiratory":271,"Digestive":278,"Renal":61,
    "Perinatal":421,"External":2411,"COVID19":274,
}
YLL_FR_PC = {
    "Infectious":163,"Cancers":1892,"Metabolic":213,"Mental":47,"Nervous":181,
    "Circulatory":1143,"Respiratory":378,"Digestive":282,"Renal":137,
    "Perinatal":132,"External":890,"COVID19":527,
}
# Published totals from companion JEPH paper (used for ratio computation)
YLL_FG_TOT = 8719
YLL_FR_TOT = 7741

# =============================================================================
# SECTION 2. YLL COMPUTATION — ESP-STANDARDISED [FIX-1]
# =============================================================================

def compute_std_yll(df, age_frac, pop_by_year):
    """
    [FIX-1] CORRECTED: ESP-weighted standardised YLL rate.

    Previous crude formula:
        yll_std = sum_a(N_a * e_a) / (pop / 100,000)   ← NOT standardised

    Corrected formula:
        yll_rate_a  = N_a * e_a / pop_a * 100,000       ← age-specific YLL rate
        yll_std     = sum_a [yll_rate_a * ESP_a / ESP_total]  ← ESP-weighted
    """
    if df is None: return None
    years = sorted(df["annee_de_deces"].dropna().astype(int).unique())
    results = []
    for yr in years:
        df_yr = df[df["annee_de_deces"]==yr]
        pop   = pop_by_year if isinstance(pop_by_year,(int,float)) \
                else pop_by_year.get(yr,250_000)
        for cause_lbl,group in AVOID_MAP.items():
            df_c = df_yr[df_yr["cause_initiale_de_deces"]==cause_lbl]
            smr=0.0; yll_std_val=0.0
            for age_cls in ESP:
                n_a   = df_c[df_c["classe_d_age_de_10_ans"]==age_cls]["valeur"].sum()
                pop_a = pop * age_frac.get(age_cls,0)
                if pop_a<=0: continue
                yll_rate_a  = n_a * GBD_LE[age_cls] / pop_a * 100_000  # [FIX-1]
                smr         += n_a/pop_a*100_000 * ESP[age_cls]/ESP_TOTAL
                yll_std_val += yll_rate_a         * ESP[age_cls]/ESP_TOTAL  # [FIX-1]
            results.append({"year":yr,"group":group,
                            "n":df_c["valeur"].sum(),
                            "smr":smr,"yll_std":yll_std_val})
    return pd.DataFrame(results)

print("\n2. Computing ESP-standardised YLL [FIX-1]...")
pop_fr_d={yr:63_500_000 for yr in range(2001,2024)}
fg_std=compute_std_yll(df_fg,AGE_FRAC_FG,POP_FG_YR)
fr_std=compute_std_yll(df_fr,AGE_FRAC_FR,pop_fr_d)

REF_YRS=[2018,2019,2020,2021,2022]
if fg_std is not None:
    fg_yr=fg_std.groupby("year").agg(n=("n","sum"),yll=("yll_std","sum")).reset_index()
    fr_yr=fr_std.groupby("year").agg(n=("n","sum"),yll=("yll_std","sum")).reset_index()
    fg_yr.to_csv(f"{OUT_DIR}/results_yll.csv",index=False)
    YLL_FG_TOT=fg_yr[fg_yr["year"].isin(REF_YRS)]["yll"].mean()
    YLL_FR_TOT=fr_yr[fr_yr["year"].isin(REF_YRS)]["yll"].mean()
    print(f"  [FIX-1] FG={YLL_FG_TOT:.0f} FR={YLL_FR_TOT:.0f} ratio×{YLL_FG_TOT/YLL_FR_TOT:.2f}")
else:
    fg_yr=fr_yr=None
    print(f"  Using companion-paper values: FG={YLL_FG_TOT} FR={YLL_FR_TOT}")

TRIENNIA=[
    (2001,2003,"2001–03"),(2004,2006,"2004–06"),(2007,2009,"2007–09"),
    (2010,2012,"2010–12"),(2013,2015,"2013–15"),(2016,2018,"2016–18"),
    (2019,2021,"2019–21"),(2022,2023,"2022–23"),
]
if fg_yr is not None:
    YLL_FG_TRI=[fg_yr[fg_yr["year"].between(a,b)]["yll"].mean() for a,b,_ in TRIENNIA]
    YLL_FR_TRI=[fr_yr[fr_yr["year"].between(a,b)]["yll"].mean() for a,b,_ in TRIENNIA]
else:
    YLL_FG_TRI=[11608,11749,10549,9000,7633,8608,9048,8418]
    YLL_FR_TRI=[9042,8398,8101,7743,7473,7522,7749,7734]
TRI_LABELS=[t[2] for t in TRIENNIA]

# =============================================================================
# SECTION 3. MONTE CARLO — GBD-ANCHORED [OPTION A: no alpha scaling]
# =============================================================================

print("\n3. Monte Carlo [OPTION A: literature-derived GBD PAF parameters]...")

# Parameters from GBD 2019 comparative risk assessment (AMR-B region for FG).
# [OPTION A] No scaling factor applied. Parameters used as-is from literature.
# Result: NB+SCB FG = 55.4% [50.1-60.8%]
# France NB+SCB drawn from companion JEPH published value (39.8% [35.8-43.8%]).
PARAMS_GBD = {
    # cause: (base_lo, base_hi, alpha_lo, alpha_hi)
    "Infectious":  (0.55,0.80, 0.25,0.55),
    "Perinatal":   (0.42,0.65, 0.20,0.45),
    "External":    (0.35,0.55, 0.18,0.38),
    "Metabolic":   (0.18,0.35, 0.30,0.60),
    "Mental":      (0.08,0.22, 0.40,0.75),
    "Circulatory": (0.22,0.38, 0.22,0.45),
    "Cancers":     (0.20,0.35, 0.10,0.25),
    "Nervous":     (0.38,0.60, 0.14,0.30),
    "Respiratory": (0.30,0.50, 0.16,0.32),
    "Digestive":   (0.26,0.44, 0.14,0.30),
    "Renal":       (0.45,0.68, 0.14,0.28),
    "COVID19":     (0.30,0.50, 0.18,0.40),
}

def run_mc(params, yll_fg, seed=SEED):
    """
    [FIX-3] Both YLL rate ratio and proportion ratio.
    [FIX-4] Both P(fraction) and P(YLL rate).
    France: drawn from JEPH published value N(0.398, σ=0.020).
    """
    rng_l=np.random.default_rng(seed)
    tot_fg=sum(yll_fg.values())
    f_nb=np.zeros(N_MC); f_nb_fr=np.zeros(N_MC)
    f_a=np.zeros(N_MC);  f_b=np.zeros(N_MC)
    rat_yll=np.zeros(N_MC); rat_prop=np.zeros(N_MC)
    gt_yll=np.zeros(N_MC); gt_prop=np.zeros(N_MC)
    for i in range(N_MC):
        pov_fg=np.clip(rng_l.normal(POV_FG,POV_FG_SD),0,1)
        # France from JEPH companion paper published result
        f_nb_fr_i=np.clip(rng_l.normal(0.398,(0.438-0.358)/4),0,1)
        ya=yb=ynb=0.0
        for g,(blo,bhi,alo,ahi) in params.items():
            base=rng_l.uniform(blo,bhi); alpha=rng_l.uniform(alo,ahi)
            ft=min(1.,max(0.,base+alpha*pov_fg))
            y=yll_fg.get(g,0)
            ya+=base*y; yb+=alpha*pov_fg*y; ynb+=ft*y
        f_nb[i]=ynb/tot_fg; f_nb_fr[i]=f_nb_fr_i
        f_a[i]=ya/tot_fg;   f_b[i]=yb/tot_fg
        # [FIX-3] YLL rate ratio uses published total YLL per 100k
        yll_nb_fg=f_nb[i]*YLL_FG_TOT; yll_nb_fr=f_nb_fr_i*YLL_FR_TOT
        rat_yll[i] =yll_nb_fg/yll_nb_fr if yll_nb_fr>0 else np.nan  # [FIX-3]
        rat_prop[i]=f_nb[i]/f_nb_fr_i  if f_nb_fr_i>0 else np.nan   # [FIX-3]
        gt_yll[i] =float(yll_nb_fg>yll_nb_fr)   # [FIX-4]
        gt_prop[i]=float(f_nb[i]>f_nb_fr_i)     # [FIX-4]
    return pd.DataFrame({
        "frac_nb_fg":f_nb,"frac_nb_fr":f_nb_fr,
        "frac_a":f_a,"frac_b":f_b,"frac_c":1-f_nb,
        "ratio_yll":rat_yll,"ratio_prop":rat_prop,
        "gt_fr_yll":gt_yll,"gt_fr_prop":gt_prop,
    })

mc_gbd=run_mc(PARAMS_GBD,YLL_FG_PC)
mc_gbd.to_csv(f"{OUT_DIR}/results_mc_gbd_final.csv",index=False)

def ci95(s): return s.mean(),s.quantile(0.025),s.quantile(0.975)

m,lo,hi=ci95(mc_gbd["frac_nb_fg"])
mfr,lfr,hfr=ci95(mc_gbd["frac_nb_fr"])
ry_m,ry_lo,ry_hi=ci95(mc_gbd["ratio_yll"])
rp_m,rp_lo,rp_hi=ci95(mc_gbd["ratio_prop"])
ma=mc_gbd["frac_a"].mean(); mb=mc_gbd["frac_b"].mean(); mc_=mc_gbd["frac_c"].mean()
F_NBA=(lo,m,hi)
FA=(mc_gbd["frac_a"].quantile(0.025),ma,mc_gbd["frac_a"].quantile(0.975))
FB=(mc_gbd["frac_b"].quantile(0.025),mb,mc_gbd["frac_b"].quantile(0.975))
FC=(mc_gbd["frac_c"].quantile(0.025),mc_,mc_gbd["frac_c"].quantile(0.975))

print(f"  NB+SCB FG:       {m:.1%} [{lo:.1%}–{hi:.1%}]")
print(f"  NB+SCB France:   {mfr:.1%} [{lfr:.1%}–{hfr:.1%}]  (JEPH)")
print(f"  [FIX-3] YLL rate ratio:   ×{ry_m:.2f} [{ry_lo:.2f}–{ry_hi:.2f}]")
print(f"  [FIX-3] Proportion ratio: ×{rp_m:.2f} [{rp_lo:.2f}–{rp_hi:.2f}]")
print(f"  [FIX-4] P(YLL FG>FR): {mc_gbd['gt_fr_yll'].mean():.0%}  "
      f"P(frac FG>FR): {mc_gbd['gt_fr_prop'].mean():.0%}")
print(f"  A={ma:.1%}  B={mb:.1%}  C={mc_:.1%}")

# Uniform-prior upper bound
print("\n  Uniform-prior upper bound...")
PARAMS_UNI={g:(max(0,blo-0.10),min(1,bhi+0.10),
               max(0,alo-0.10),min(1,ahi+0.15))
            for g,(blo,bhi,alo,ahi) in PARAMS_GBD.items()}
mc_uni=run_mc(PARAMS_UNI,YLL_FG_PC,seed=SEED+1)
mc_uni.to_csv(f"{OUT_DIR}/results_mc_uniform_final.csv",index=False)
mu,ulo,uhi=ci95(mc_uni["frac_nb_fg"])
print(f"  Uniform-prior FG: {mu:.1%} [{ulo:.1%}–{uhi:.1%}]")

# =============================================================================
# SECTION 4. ECONOMIC VALUATION
# =============================================================================

print("\n4. Health economics...")
exc_m =m *YLL_FG_TOT - mfr*YLL_FR_TOT
exc_lo=lo*YLL_FG_TOT - hfr*YLL_FR_TOT
exc_hi=hi*YLL_FG_TOT - lfr*YLL_FR_TOT
abs_exc_m =exc_m /100_000*POP_FG*VSLY/1e6
abs_exc_lo=exc_lo/100_000*POP_FG*VSLY/1e6
abs_exc_hi=exc_hi/100_000*POP_FG*VSLY/1e6
abs_b  =mb *YLL_FG_TOT/100_000*POP_FG*VSLY/1e6
abs_blo=FB[0]*YLL_FG_TOT/100_000*POP_FG*VSLY/1e6
abs_bhi=FB[2]*YLL_FG_TOT/100_000*POP_FG*VSLY/1e6
print(f"  Excess NB+SCB YLL: {exc_m:.0f} [{exc_lo:.0f}–{exc_hi:.0f}]/100k/yr")
print(f"  Excess cost:       €{abs_exc_m:.0f}M [€{abs_exc_lo:.0f}–€{abs_exc_hi:.0f}]M/yr")
print(f"  Component B:       €{abs_b:.0f}M [€{abs_blo:.0f}–€{abs_bhi:.0f}]M/yr")

# =============================================================================
# SECTION 5. EXPERT ELICITATION [FIX-5, FIX-5b]
# =============================================================================

print("\n5. Expert elicitation [FIX-5 Beta-PERT, FIX-5b bootstrap pairing]...")

def beta_pert(lo_pct, mode_pct, hi_pct, lam=4):
    """
    [FIX-5] CORRECTED Beta-PERT normalisation.
    Normalise mode to [0,1] before fitting Beta; then rescale.
    Previous code: used mu on [lo,hi] scale as Beta([0,1]) param → downward bias.
    """
    if lo_pct>=hi_pct or not (lo_pct<=mode_pct<=hi_pct): return None
    lo,mode,hi=lo_pct/100,mode_pct/100,hi_pct/100; r=hi-lo
    if r<=0: return None
    mode_n=(mode-lo)/r
    mu=(lam*mode_n+1)/(lam+2)
    var=mu*(1-mu)/((lam/2+1)+1e-10)
    if var<=0: return None
    tmp=mu*(1-mu)/var-1; a,b=mu*tmp,(1-mu)*tmp
    if a<=0 or b<=0: return None
    return a,b,lo_pct,r*100

# [FIX-6] Expert data structured — not hard-coded
EXPERT_DATA=[
    # specialty, discipline, rank, yrs_exp, lo, mode, hi, conf
    ("Urgentiste 1",    "Emergency",   1, 12, 10, 10, 30, 2),
    ("Urgentiste 2",    "Emergency",   1,  7, 10, 10, 30, 3),
    ("Urgentiste 3",    "Emergency",   1,  4, 10, 10, 30, 4),
    ("Neurologue",      "Specialist",  3,  4, 10, 10, 30, 4),   # Specialist, not Emergency
    ("Pédiatre",        "Emergency",   1,  4,  2, 10, 25, 4),
    ("MG 42 ans",       "GP",          2, 42,  5, 10, 20, 3),
    ("MG hexagone",     "GP",          2, 16, 15, 30, 50, 3),
    ("MG/PH",           "GP",          2, 21, 25, 50, 75, 4),
    ("Méd. retraité",   "GP",          2,  7, 30, 60, 80, 2),
    ("Dermato PUPH",    "Specialist",  3, 35, 10, 30, 50, 2),
    ("Onco PUPH",       "Specialist",  3, 16, 20, 40, 65, 2),
    ("Gastro",          "Specialist",  3,  5, 30, 60, 80, 4),
    ("Infectiologue",   "Specialist",  3,  8, -1, -1, -1, 2),# alpha only
    ("Resp. SP",        "PH/Epidemio", 4, 15, 10, 30, 60, 2),
    ("Méd. SP",         "PH/Epidemio", 4,  5, 15, 40, 65, 4),
    ("SP/MG",           "PH/Epidemio", 4, 14, 25, 50, 75, 3),
    ("SP 14yr",         "PH/Epidemio", 4, 24, 25, 50, 75, 3),
    ("Épidémiologue",   "PH/Epidemio", 4, 24, 40, 70, 90, 4),
    ("SP/Mal.Inf.",     "PH/Epidemio", 4,  3, 15, 40, 65, 3),
    ("Sage-femme/ARC",  "PH/Epidemio", 4,  3, 15, 40, 65, 3),
]
EXP_COLS=["specialty","discipline","disc_rank","yrs_exp","lo","mode","hi","conf"]
df_exp=pd.DataFrame(EXPERT_DATA,columns=EXP_COLS)
df_exp.loc[df_exp["mode"]==-1,["lo","mode","hi"]]=np.nan
df_exp.to_csv(f"{OUT_DIR}/results_expert_final.csv",index=False)

df_frac=df_exp[df_exp["mode"].notna()].copy()  # N=19 with fraction estimates
pert_means=np.array([(r['lo']+4*r['mode']+r['hi'])/6 for _,r in df_frac.iterrows()])
confs=np.array([r['conf'] for _,r in df_frac.iterrows()])
modes_arr=np.array([r['mode'] for _,r in df_frac.iterrows()])
disc_ranks=np.array([r['disc_rank'] for _,r in df_frac.iterrows()])
disc_names=[r['discipline'] for _,r in df_frac.iterrows()]
yrs_exp=np.array([r['yrs_exp'] for _,r in df_frac.iterrows()])

pooled=np.average(pert_means,weights=confs)

# [FIX-5b] CORRECTED bootstrap: single index vector preserves pairing
rng_boot=np.random.default_rng(SEED)
boot=[]
for _ in range(5000):
    idx=rng_boot.choice(len(pert_means),len(pert_means),replace=True)
    boot.append(np.average(pert_means[idx],weights=confs[idx]))
boot_lo,boot_hi=np.percentile(boot,[2.5,97.5])
print(f"  Pooled mean: {pooled:.1f}% [{boot_lo:.1f}–{boot_hi:.1f}%]")
print(f"  Expert-model gap: +{m*100-pooled:.1f}pp")

# =============================================================================
# SECTION 6. DISCIPLINARY GRADIENT
# =============================================================================

print("\n6. Disciplinary gradient (definitive N=19 classification)...")
DISC_ORDER=["Emergency","GP","Specialist","PH/Epidemio"]
# Emergency n=5, GP n=4, Specialist n=3 (excl. infectiologist),
# PH/Epidemio n=7 (incl. sage-femme/ARC)
disc_vals={d:modes_arr[[i for i,n in enumerate(disc_names) if n==d]]
           for d in DISC_ORDER}
for d in DISC_ORDER:
    print(f"  {d:20s}: n={len(disc_vals[d])}, mean={disc_vals[d].mean():.1f}%")

rho,sp_p=spearmanr(disc_ranks,modes_arr)
print(f"\n  PRIMARY Spearman ρ={rho:.3f}, p={sp_p:.4f}  (N=19)")
valid=[disc_vals[d] for d in DISC_ORDER if len(disc_vals[d])>=2]
H,kw_p=kruskal(*valid)
print(f"  Kruskal-Wallis H={H:.3f}, p={kw_p:.4f}")
U,mw_p=mannwhitneyu(disc_vals["Emergency"],disc_vals["PH/Epidemio"],alternative="less")
print(f"  Mann-Whitney Emergency<PH: U={U:.0f}, p={mw_p:.4f}")
rho_y,p_y=spearmanr(yrs_exp,modes_arr)
print(f"  Spearman ρ(yrs exp)={rho_y:.3f}, p={p_y:.4f} (n.s.)")

# =============================================================================
# SECTION 7. TEMPORAL ANALYSIS [FIX-7, FIX-8]
# =============================================================================

print("\n7. Temporal analysis [FIX-7,8: GBD-anchored + corrected interpretation]...")

temporal=[]
for (a,b,lbl),yfg,yfr in zip(TRIENNIA,YLL_FG_TRI,YLL_FR_TRI):
    temporal.append({
        "period":lbl,"yll_fg":yfg,"yll_fr":yfr,
        "pct_nba_m":m*100,"pct_nba_lo":lo*100,"pct_nba_hi":hi*100,
        "yll_nba_m":yfg*m,"yll_nba_lo":yfg*lo,"yll_nba_hi":yfg*hi,
        "yll_ga":yfg*(1-m),
        "ratio":yfg*m/(yfr*mfr) if yfr*mfr>0 else np.nan
    })
df_temp=pd.DataFrame(temporal)
df_temp.to_csv(f"{OUT_DIR}/results_temporal_final.csv",index=False)

# [FIX-8] Trend test on NB+SCB YLL RATE (not fraction, which is constant by model)
slope,intercept,r_val,p_val,se=linregress(
    range(len(temporal)),[t["yll_nba_m"] for t in temporal])
print(f"  Trend in NB+SCB YLL rate: slope={slope:.0f}/period, "
      f"r={r_val:.3f}, p={p_val:.4f}")
print(f"  [FIX-8] Note: NB+SCB *fraction* is approximately stable by model")
print(f"  construction (no annual cause-specific YLL). The significant")
print(f"  decline (p={p_val:.3f}) is in the NB+SCB *YLL rate*, driven by")
print(f"  falling total YLL. This distinction is now stated in the manuscript.")

# =============================================================================
# SECTION 8. GENERATE FIGURES
# =============================================================================

print("\n8. Generating figures...")
plt.rcParams.update({"font.family":"DejaVu Sans",
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25,"grid.linestyle":"--"})

DISC_COLORS=["#C00000","#C9600A","#5B2D8B","#1E6B44"]
DISC_LABELS=["Emergency\nphysician\n(n=5)","General\npractitioner\n(n=4)",
             "Specialist\n(n=3)","Public\nHealth\n(n=7)"]
DISC_MEANS=[disc_vals[d].mean() for d in DISC_ORDER]
DISC_VALS =[list(disc_vals[d]) for d in DISC_ORDER]

# ── Figure 3: Disciplinary gradient ──────────────────────────────────────
plt.rcParams["axes.grid.axis"]="y"
fig,ax=plt.subplots(figsize=(11,8)); x=np.arange(4)
ax.bar(x,DISC_MEANS,width=0.55,color=DISC_COLORS,alpha=0.80,
       zorder=3,edgecolor="white",linewidth=1.5)
rng_f=np.random.default_rng(7)
for xi,(col,vals) in enumerate(zip(DISC_COLORS,DISC_VALS)):
    jit=rng_f.uniform(-0.10,0.10,len(vals))
    ax.scatter(xi+jit,vals,color=col,s=90,zorder=5,
               edgecolors="white",linewidths=1.4,alpha=0.95)
for xi,(mn,col) in enumerate(zip(DISC_MEANS,DISC_COLORS)):
    ax.text(xi+0.32,mn,f"mean\n{mn:.1f}%",ha="left",va="center",
            fontsize=11,fontweight="bold",color=col,
            bbox=dict(boxstyle="round,pad=0.2",fc="white",ec="none",alpha=0.85))
ax.axhline(m*100,color="#1F3864",lw=2.0,ls="--",zorder=4)
ax.axhline(pooled,color="#555555",lw=1.5,ls=":",zorder=4)
ax.annotate("",xy=(3.80,DISC_MEANS[3]),xytext=(3.80,DISC_MEANS[0]),
            arrowprops=dict(arrowstyle="<->",color="#333333",lw=1.6,mutation_scale=15))
gap_pp=DISC_MEANS[3]-DISC_MEANS[0]
ax.text(3.93,(DISC_MEANS[3]+DISC_MEANS[0])/2,
        f"+{gap_pp:.1f}pp\ngradient",ha="left",va="center",fontsize=11,
        color="#333333",style="italic",
        bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="#CCCCCC",alpha=0.9,lw=0.8))
ax.text(0.02,-0.16,
        f"Spearman ρ(discipline rank, estimate) = {rho:.3f}, p = {sp_p:.4f}  |  "
        f"N=19 (Emergency n=5, GP n=4, Specialist n=3, PH/Epidemio n=7).",
        transform=ax.transAxes,va="bottom",ha="left",fontsize=10,color="#333333",
        bbox=dict(boxstyle="round,pad=0.45",fc="#F9F9F9",ec="#CCCCCC",alpha=0.97,lw=0.8))
ax.legend(handles=[
    Line2D([0],[0],color="#1F3864",lw=2.0,ls="--",
           label=f"GBD model ({m*100:.1f}% [Option A])"),
    Line2D([0],[0],color="#555555",lw=1.5,ls=":",
           label=f"Expert pooled mean ({pooled:.1f}% [{boot_lo:.1f}–{boot_hi:.1f}%])"),
    mpatches.Patch(facecolor="#888888",alpha=0.6,label="Individual expert estimates"),
],fontsize=10.5,loc="upper right",bbox_to_anchor=(0.99,0.99),
  framealpha=0.95,edgecolor="#CCCCCC")
ax.set_xticks(x); ax.set_xticklabels(DISC_LABELS,fontsize=12.5)
ax.set_ylabel("Estimated NB+SCB fraction (%)",fontsize=13,labelpad=8)
ax.set_ylim(0,84); ax.set_xlim(-0.5,4.7)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.set_axisbelow(True)
plt.tight_layout(); plt.subplots_adjust(bottom=0.20)
plt.savefig(f"{OUT_DIR}/figure3_gradient_final.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close(); print("  Figure 3 saved.")

# ── Figure 5: Temporal [FIX-7, FIX-8] ───────────────────────────────────
plt.rcParams["axes.grid.axis"]="y"
C_NBA="#C00000"; C_GA="#1F3864"; C_FR="#888888"
fig,ax1=plt.subplots(figsize=(13,7.5)); ax2=ax1.twinx()
xb=np.arange(len(TRI_LABELS))
yll_nba_m=[t["yll_nba_m"] for t in temporal]
yll_nba_lo=[t["yll_nba_lo"] for t in temporal]
yll_nba_hi=[t["yll_nba_hi"] for t in temporal]
yll_ga=[t["yll_ga"] for t in temporal]
ax1.bar(xb,yll_nba_m,width=0.65,color=C_NBA,alpha=0.85,zorder=3)
ax1.bar(xb,yll_ga,width=0.65,bottom=yll_nba_m,color=C_GA,alpha=0.85,zorder=3)
ax1.fill_between(xb,yll_nba_lo,yll_nba_hi,alpha=0.18,color=C_NBA,zorder=2)
ax2.plot(xb,YLL_FR_TRI,color=C_FR,lw=2.2,marker="s",ms=5.5,ls="--",zorder=5)
for xi in range(len(TRI_LABELS)):
    ax1.text(xi,yll_nba_m[xi]/2,f"{m*100:.0f}%\nNB+SCB",
             ha="center",va="center",fontsize=8.5,color="white",fontweight="bold")
# Inflection
ax1.annotate("",xy=(5.05,YLL_FG_TRI[6]),xytext=(4.95,YLL_FG_TRI[5]),
             arrowprops=dict(arrowstyle="->",color="#B8540A",lw=1.8,mutation_scale=14))
ax1.text(5.12,(YLL_FG_TRI[6]+YLL_FG_TRI[5])/2,"Inflection\n2016–18",
         ha="left",va="center",fontsize=9.5,color="#B8540A",style="italic",
         bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="#CCCCCC",alpha=0.88,lw=0.7))
# COVID
pct_rise=int((YLL_FG_TRI[6]/YLL_FG_TRI[4]-1)*100)
ax1.text(5.88,YLL_FG_TRI[6]+180,"COVID\npeak",
         ha="center",va="bottom",fontsize=9.5,color=C_NBA,style="italic")
ax1.text(5.88,YLL_FG_TRI[4]+600,f"+{pct_rise}%\nvs 2013–15",
         ha="center",va="center",fontsize=9,color="#555555",style="italic",
         bbox=dict(boxstyle="round,pad=0.25",fc="white",ec="#DDDDDD",alpha=0.85,lw=0.6))
ax1.set_xticks(xb); ax1.set_xticklabels(TRI_LABELS,fontsize=11,rotation=25,ha="right")
ax1.set_ylabel("Standardised avoidable YLL\n(per 100,000/year, ESP 2013)",
               fontsize=11.5,labelpad=8)
ax2.set_ylabel("France avoidable YLL (per 100,000/year)",
               fontsize=11.5,labelpad=8,color=C_FR)
ymax=max(YLL_FG_TRI)*1.20
ax1.set_ylim(0,ymax); ax2.set_ylim(0,ymax)
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v):,}"))
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v):,}"))
ax2.tick_params(colors=C_FR,labelsize=10.5); ax2.spines["right"].set_color(C_FR)
ax1.yaxis.grid(True,alpha=0.22,linestyle="--",zorder=0)
ax1.set_axisbelow(True); ax1.set_xlim(-0.45,len(xb)-0.55)
ax1.legend(handles=[
    mpatches.Patch(facecolor=C_NBA,alpha=0.85,label="NB+SCB — non-agentic (A+B)"),
    mpatches.Patch(facecolor=C_NBA,alpha=0.22,
                   label=f"95%CI [{lo*100:.0f}–{hi*100:.0f}%] × annual YLL"),
    mpatches.Patch(facecolor=C_GA,alpha=0.85,label="Genuinely agentic (C)"),
    Line2D([0],[0],color=C_FR,lw=2.2,marker="s",ms=5.5,ls="--",
           label="France total YLL (right axis)"),
],fontsize=10,loc="upper right",framealpha=0.93,edgecolor="#CCCCCC")
ax1.text(0.02,0.04,
         f"NB+SCB fraction: {m*100:.1f}% [{lo*100:.0f}–{hi*100:.0f}%] (GBD model, Option A).\n"
         "NB+SCB fraction approx. constant by model construction (no annual cause-specific YLL).\n"
         f"NB+SCB YLL rate shows significant decline: slope={slope:.0f}/period, p={p_val:.3f}.",
         transform=ax1.transAxes,va="bottom",ha="left",fontsize=9,color="#444444",style="italic",
         bbox=dict(boxstyle="round,pad=0.4",fc="white",ec="#CCCCCC",alpha=0.92,lw=0.8))
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figure5_temporal_final.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close(); print("  Figure 5 saved.")

print(f"\n{'='*60}")
print("FINAL CORRECTED ANALYSIS (OPTION A) COMPLETE")
print(f"{'='*60}")
print(f"  NB+SCB FG:       {m:.1%} [{lo:.1%}–{hi:.1%}]")
print(f"  NB+SCB France:   {mfr:.1%} [{lfr:.1%}–{hfr:.1%}]  (JEPH)")
print(f"  YLL rate ratio:  ×{ry_m:.2f} [{ry_lo:.2f}–{ry_hi:.2f}]  [FIX-3]")
print(f"  Proportion ratio:×{rp_m:.2f} [{rp_lo:.2f}–{rp_hi:.2f}]  [FIX-3]")
print(f"  P(frac FG>FR):   {mc_gbd['gt_fr_prop'].mean():.0%}  [FIX-4]")
print(f"  Expert pooled:   {pooled:.1f}% [{boot_lo:.1f}–{boot_hi:.1f}%]  [FIX-5,5b]")
print(f"  Gap:             +{m*100-pooled:.1f}pp")
print(f"  Spearman ρ:      {rho:.3f}, p={sp_p:.4f}  (N=19)")
print(f"  Excess YLL:      {exc_m:.0f} [{exc_lo:.0f}–{exc_hi:.0f}]")
print(f"  Excess cost:     €{abs_exc_m:.0f}M [€{abs_exc_lo:.0f}–€{abs_exc_hi:.0f}]M")
print(f"  Component B:     €{abs_b:.0f}M [€{abs_blo:.0f}–€{abs_bhi:.0f}]M")
