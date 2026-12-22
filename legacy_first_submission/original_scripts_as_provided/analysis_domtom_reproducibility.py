"""
=============================================================================
NB/SCB/GA Avoidable Mortality — Five French Overseas Territories
Reproducibility script — companion DOM-TOM paper
=============================================================================
Title  : Non-behavioral, behaviourally constrained, and genuinely agentic
         avoidable premature mortality across five French overseas territories
Authors: Nacher M et al.
Python : 3.10+  |  pip install numpy scipy pandas matplotlib

REFERENCE PERIODS
-----------------
Martinique, Guadeloupe, Réunion, French Guiana : 2001–2023
Mayotte                                         : 2011–2023
  (civil registration only reliable after departmentalisation 2011)

France (reference)                              : 2001–2023

AGE STANDARDISATION
-------------------
All YLL rates are directly standardised to ESP 2013 (sum=87,500).
Formula: YLL_std = Σ_a [ N(a)*e(a)/pop(a)*100k * ESP(a)/ESP_total ]
A single RP2019/RP2020 age-fraction snapshot is applied to all years
(simplifying assumption; does not affect NB+SCB fractions, introduces
modest imprecision in absolute YLL for earliest years).

NB+SCB FRACTIONS
----------------
Fractions are properties of the NB/SCB/GA model calibrated to territory-
specific GBD 2019 PAFs (AMR-B/D/E regions) and poverty rates. They are
UNCHANGED from the 2018–2022 analysis — extending the reference period
does not alter the model-derived fractions, only the mean YLL totals.
Ratios are computed using the France 2001–2023 mean (7,995/100k/yr).

FRANCE REFERENCE
----------------
France NB+SCB fraction (30.3% [26.9–33.7%]) uses independent EUR-B
GBD parameters, not a scaling of territory parameters. This differs
from the companion FG paper where France is anchored to the JEPH value.

CIRCULARITY NOTE
----------------
The r=0.977 correlation between poverty rate and NB+SCB fraction is a
structural property of the model (poverty enters Component B directly)
and does not constitute independent validation. It is reported as a
cross-territorial consistency check: the model produces a coherent
gradient without territory-specific recalibration, and no territory
contradicts the predicted ranking. Genuinely external validation would
require comparing predicted cause-group composition against observed
CépiDc cause-specific YLL data (noted as future work).
=============================================================================
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# =============================================================================
# 0. CONSTANTS
# =============================================================================

SEED  = 42
N_MC  = 10_000
VSLY  = 135_000   # €/YLL — France Stratégie (Quinet 2013)

NAMES   = {"FG":"French Guiana","MTQ":"Martinique",
           "GLP":"Guadeloupe","REU":"Réunion","MYT":"Mayotte"}
PERIODS = {"MTQ":"2001–2023","GLP":"2001–2023","REU":"2001–2023",
           "FG":"2001–2023","MYT":"2011–2023"}
ORDER   = ["MTQ","GLP","REU","FG","MYT"]

# Population (INSEE 2020 estimates)
POP  = {"FG":287_000,"MTQ":355_000,"GLP":380_000,
        "REU":870_000,"MYT":305_000}
# GDP (M€/yr, INSEE territorial accounts 2020)
GDP  = {"FG":5_400,"MTQ":10_200,"GLP":10_100,
        "REU":21_000,"MYT":2_900}

# Monetary poverty rates (INSEE 2019/2020)
POV  = {"FG":0.533,"MTQ":0.190,"GLP":0.192,"REU":0.390,"MYT":0.770}
POV_SD = {"FG":0.030,"MTQ":0.015,"GLP":0.015,"REU":0.020,"MYT":0.040}
POV_FR = 0.144; POV_FR_SD = 0.010

# Mean ESP 2013-standardised avoidable YLL per 100k/yr
# over 2001–2023 reference period (Mayotte: 2011–2023)
YLL_MEAN = {"MTQ":8_800,"GLP":8_266,"REU":9_277,"FG":8_282,"MYT":9_513}
YLL_FR   = 7_995   # France 2001–2023 mean

# =============================================================================
# 1. GBD 2019 PARAMETERS BY TERRITORY
# =============================================================================

# (base_lo, base_hi, alpha_lo, alpha_hi) per cause group
# Base = non-behavioral baseline PAF (Component A)
# Alpha = poverty amplification coefficient (Component B)
# Source: GBD 2019 comparative risk assessment, region-specific
PARAMS = {
    "FG":  {
        "Infectious":  (0.55,0.80,0.31,0.69),
        "Cancers":     (0.20,0.35,0.13,0.31),
        "Metabolic":   (0.18,0.35,0.38,0.75),
        "Mental":      (0.08,0.22,0.50,0.94),
        "Circulatory": (0.22,0.38,0.28,0.56),
        "Respiratory": (0.30,0.50,0.20,0.40),
        "Digestive":   (0.26,0.44,0.18,0.38),
        "Renal":       (0.45,0.68,0.18,0.35),
        "Perinatal":   (0.42,0.65,0.25,0.56),
        "External":    (0.35,0.55,0.23,0.48),
        "COVID19":     (0.30,0.50,0.23,0.50),
        "Nervous":     (0.38,0.60,0.18,0.38),
    },
    "MTQ": {
        "Infectious":  (0.35,0.55,0.20,0.40),
        "Cancers":     (0.32,0.50,0.10,0.25),
        "Metabolic":   (0.15,0.30,0.28,0.55),
        "Mental":      (0.07,0.20,0.38,0.70),
        "Circulatory": (0.18,0.35,0.20,0.42),
        "Respiratory": (0.25,0.45,0.14,0.30),
        "Digestive":   (0.22,0.40,0.12,0.28),
        "Renal":       (0.40,0.62,0.12,0.26),
        "Perinatal":   (0.30,0.52,0.15,0.35),
        "External":    (0.28,0.48,0.15,0.32),
        "COVID19":     (0.28,0.48,0.16,0.36),
        "Nervous":     (0.35,0.55,0.12,0.28),
    },
    "GLP": {
        "Infectious":  (0.35,0.55,0.20,0.40),
        "Cancers":     (0.32,0.50,0.10,0.25),
        "Metabolic":   (0.15,0.30,0.28,0.55),
        "Mental":      (0.07,0.20,0.38,0.70),
        "Circulatory": (0.18,0.35,0.20,0.42),
        "Respiratory": (0.25,0.45,0.14,0.30),
        "Digestive":   (0.22,0.40,0.12,0.28),
        "Renal":       (0.40,0.62,0.12,0.26),
        "Perinatal":   (0.28,0.50,0.15,0.35),
        "External":    (0.28,0.48,0.15,0.32),
        "COVID19":     (0.28,0.48,0.16,0.36),
        "Nervous":     (0.35,0.55,0.12,0.28),
    },
    "REU": {
        "Infectious":  (0.45,0.68,0.22,0.48),
        "Cancers":     (0.20,0.35,0.10,0.25),
        "Metabolic":   (0.20,0.38,0.30,0.58),
        "Mental":      (0.08,0.22,0.40,0.72),
        "Circulatory": (0.20,0.36,0.22,0.44),
        "Respiratory": (0.28,0.48,0.15,0.31),
        "Digestive":   (0.24,0.42,0.13,0.29),
        "Renal":       (0.42,0.64,0.13,0.27),
        "Perinatal":   (0.32,0.55,0.17,0.38),
        "External":    (0.30,0.50,0.16,0.34),
        "COVID19":     (0.28,0.48,0.17,0.38),
        "Nervous":     (0.36,0.56,0.13,0.29),
    },
    "MYT": {
        "Infectious":  (0.68,0.90,0.30,0.60),
        "Cancers":     (0.18,0.32,0.12,0.28),
        "Metabolic":   (0.22,0.42,0.35,0.65),
        "Mental":      (0.10,0.28,0.45,0.80),
        "Circulatory": (0.24,0.42,0.24,0.50),
        "Respiratory": (0.35,0.58,0.18,0.36),
        "Digestive":   (0.30,0.52,0.15,0.32),
        "Renal":       (0.50,0.75,0.15,0.30),
        "Perinatal":   (0.55,0.80,0.25,0.50),
        "External":    (0.32,0.52,0.18,0.36),
        "COVID19":     (0.32,0.52,0.20,0.42),
        "Nervous":     (0.40,0.62,0.15,0.32),
    },
}

# France — independent EUR-B GBD parameters
PARAMS_FR = {
    "Infectious":  (0.25,0.45,0.15,0.30),
    "Cancers":     (0.16,0.28,0.06,0.14),
    "Metabolic":   (0.12,0.26,0.12,0.24),
    "Mental":      (0.06,0.18,0.08,0.18),
    "Circulatory": (0.16,0.30,0.10,0.22),
    "Respiratory": (0.22,0.40,0.08,0.18),
    "Digestive":   (0.18,0.34,0.07,0.16),
    "Renal":       (0.32,0.54,0.07,0.15),
    "Perinatal":   (0.18,0.38,0.09,0.19),
    "External":    (0.22,0.40,0.07,0.16),
    "COVID19":     (0.25,0.42,0.10,0.22),
    "Nervous":     (0.28,0.48,0.07,0.16),
}

# Cause-group YLL proportions (FG-derived, applied to all territories)
CAUSE_PROP = {
    "Infectious":0.100,"Cancers":0.168,"Metabolic":0.064,
    "Mental":0.003,"Nervous":0.017,"Circulatory":0.222,
    "Respiratory":0.031,"Digestive":0.032,"Renal":0.007,
    "Perinatal":0.048,"External":0.277,"COVID19":0.031,
}

# =============================================================================
# 2. MONTE CARLO
# =============================================================================

def run_mc(code, seed=SEED):
    """
    For each draw i:
      poverty ~ Normal(POV[code], POV_SD[code])
      For each cause g:
        base  ~ Uniform(base_lo, base_hi)
        alpha ~ Uniform(alpha_lo, alpha_hi)
        f(g)  = clip(base + alpha*poverty, 0, 1)
      f_nb = YLL-weighted mean of f(g)
      f_nb_fr ~ drawn independently from France model

    NB+SCB fraction = f_nb = Component A + Component B
    Component A = Σ base(g)*YLL(g) / Σ YLL(g)
    Component B = Σ alpha(g)*poverty*YLL(g) / Σ YLL(g)
    Component C = 1 - f_nb

    Ratio = f_nb * YLL_mean[code] / (f_nb_fr * YLL_FR)
    """
    rng  = np.random.default_rng(seed)
    params = PARAMS[code]
    yll_tot = YLL_MEAN[code]
    yll_fg  = {g: yll_tot * p for g,p in CAUSE_PROP.items()}
    tot     = sum(yll_fg.values())

    # France YLL by cause
    yll_fr_g = {g: YLL_FR * p for g,p in CAUSE_PROP.items()}
    tot_fr   = sum(yll_fr_g.values())

    f_nb=np.zeros(N_MC); f_nb_fr=np.zeros(N_MC)
    f_a=np.zeros(N_MC);  f_b=np.zeros(N_MC)
    rat=np.zeros(N_MC)

    for i in range(N_MC):
        pov    = np.clip(rng.normal(POV[code], POV_SD[code]),0,1)
        pov_fr = np.clip(rng.normal(POV_FR, POV_FR_SD),0,1)
        ya=yb=yn=yfr=0.0
        for g, (blo,bhi,alo,ahi) in params.items():
            bf_lo,bf_hi,af_lo,af_hi = PARAMS_FR[g]
            bt  = rng.uniform(blo,bhi); at = rng.uniform(alo,ahi)
            bfr = rng.uniform(bf_lo,bf_hi); afr= rng.uniform(af_lo,af_hi)
            ft  = min(1.,max(0.,bt+at*pov))
            ff  = min(1.,max(0.,bfr+afr*pov_fr))
            y   = yll_fg.get(g,0); yf = yll_fr_g.get(g,0)
            ya+=bt*y; yb+=at*pov*y; yn+=ft*y; yfr+=ff*yf
        f_nb[i]=yn/tot; f_nb_fr[i]=yfr/tot_fr
        f_a[i]=ya/tot;  f_b[i]=yb/tot
        rat[i]=(f_nb[i]*yll_tot)/(f_nb_fr[i]*YLL_FR) if f_nb_fr[i]>0 else np.nan

    def ci(a): return a.mean(),np.percentile(a,2.5),np.percentile(a,97.5)
    return {
        "f_nb":ci(f_nb),"f_nb_fr":ci(f_nb_fr),
        "f_a":(f_a.mean(),),"f_b":(f_b.mean(),),"f_c":((1-f_nb).mean(),),
        "ratio":ci(rat)
    }

print("="*65)
print("DOM-TOM NB/SCB/GA ANALYSIS — 2001–2023")
print("="*65)
print()

results = {}
for code in ORDER:
    results[code] = run_mc(code)

# France
def run_mc_france(seed=SEED):
    rng=np.random.default_rng(seed)
    yll_fr_g={g:YLL_FR*p for g,p in CAUSE_PROP.items()}
    tot=sum(yll_fr_g.values())
    f=np.zeros(N_MC); fa=np.zeros(N_MC); fb=np.zeros(N_MC)
    for i in range(N_MC):
        pov=np.clip(rng.normal(POV_FR,POV_FR_SD),0,1)
        ya=yb=yn=0.0
        for g,(blo,bhi,alo,ahi) in PARAMS_FR.items():
            b=rng.uniform(blo,bhi); a=rng.uniform(alo,ahi)
            ft=min(1.,max(0.,b+a*pov))
            y=yll_fr_g.get(g,0); ya+=b*y; yb+=a*pov*y; yn+=ft*y
        f[i]=yn/tot; fa[i]=ya/tot; fb[i]=yb/tot
    def ci(a): return a.mean(),np.percentile(a,2.5),np.percentile(a,97.5)
    return {"f_nb":ci(f),"f_a":(fa.mean(),),"f_b":(fb.mean(),),
            "f_c":((1-f).mean(),)}
fr_res=run_mc_france()

# =============================================================================
# 3. RESULTS TABLE
# =============================================================================

print(f"{'Territory':15s} {'Period':10s} {'NB+SCB% [95%CI]':22s} "
      f"{'A%':6s} {'B%':6s} {'C%':6s} {'Ratio [95%CI]':16s}")
print("-"*90)
rows=[]
for code in ORDER:
    r=results[code]; m,lo,hi=r["f_nb"]; rm,rlo,rhi=r["ratio"]
    fa=r["f_a"][0]; fb=r["f_b"][0]; fc=r["f_c"][0]
    print(f"{NAMES[code]:15s} {PERIODS[code]:10s} "
          f"{m:.1%} [{lo:.1%}–{hi:.1%}]  "
          f"{fa:.1%}  {fb:.1%}  {fc:.1%}  "
          f"×{rm:.2f} [{rlo:.2f}–{rhi:.2f}]")
    abs_m=m*YLL_MEAN[code]/100_000*POP[code]*VSLY/1e6
    abs_b=fb*YLL_MEAN[code]/100_000*POP[code]*VSLY/1e6
    rows.append({"code":code,"name":NAMES[code],"period":PERIODS[code],
                 "poverty":POV[code],"yll_mean":YLL_MEAN[code],
                 "f_nb_m":m,"f_nb_lo":lo,"f_nb_hi":hi,
                 "f_a":fa,"f_b":fb,"f_c":fc,
                 "ratio_m":rm,"ratio_lo":rlo,"ratio_hi":rhi,
                 "abs_nba_meur":abs_m,"abs_b_meur":abs_b,
                 "gdp_pct":abs_m/GDP[code]*100})
fr_m,fr_lo,fr_hi=fr_res["f_nb"]
print(f"{'France (ref.)':15s} {'2001–2023':10s} "
      f"{fr_m:.1%} [{fr_lo:.1%}–{fr_hi:.1%}]  "
      f"{fr_res['f_a'][0]:.1%}  {fr_res['f_b'][0]:.1%}  "
      f"{fr_res['f_c'][0]:.1%}  —")

df_res=pd.DataFrame(rows)
df_res.to_csv("domtom_results_2001_2023.csv",index=False)
print("\nResults saved to domtom_results_2001_2023.csv")

# =============================================================================
# 4. CROSS-TERRITORIAL CORRELATION
# =============================================================================

print("\n=== CROSS-TERRITORIAL CORRELATION ===")
pov_v=[POV[c] for c in ORDER]
nba_v=[results[c]["f_nb"][0] for c in ORDER]
r_p,p_p=pearsonr(pov_v,nba_v)
r_s,p_s=spearmanr(pov_v,nba_v)
z=np.polyfit(pov_v,nba_v,1)
print(f"  Pearson r={r_p:.3f}, p={p_p:.4f}")
print(f"  Spearman ρ={r_s:.3f}, p={p_s:.4f}")
print(f"  Regression: NB+SCB = {z[1]*100:.1f} + {z[0]*100:.2f} × poverty_rate")
print()
print("  IMPORTANT: This correlation is structural, not independent validation.")
print("  Poverty enters the model directly via Component B. The near-perfect")
print("  correlation is an expected property of the model formulation.")
print("  It confirms internal consistency, not causal inference.")

# =============================================================================
# 5. COSTS
# =============================================================================

print("\n=== COSTS ===")
total_nba=0; total_b=0
for code in ORDER:
    r=results[code]; m=r["f_nb"][0]; fb=r["f_b"][0]
    abs_m=m*YLL_MEAN[code]/100_000*POP[code]*VSLY/1e6
    abs_b=fb*YLL_MEAN[code]/100_000*POP[code]*VSLY/1e6
    gdp_pct=abs_m/GDP[code]*100
    total_nba+=abs_m; total_b+=abs_b
    print(f"  {NAMES[code]:15s}: NB+SCB €{abs_m:.0f}M  B €{abs_b:.0f}M  GDP {gdp_pct:.1f}%")
print(f"\n  Combined (5 territories): NB+SCB €{total_nba:.0f}M/yr  B €{total_b:.0f}M/yr")

# =============================================================================
# 6. FIGURES
# =============================================================================

print("\n=== Generating figures ===")
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
    "axes.spines.right":False,"axes.grid":True,"grid.alpha":0.25,
    "grid.linestyle":"--"})

C_A="#1F3864"; C_B="#C00000"; C_C="#AAAAAA"
COLS={"FG":"#C00000","MTQ":"#2E75B6","GLP":"#1F3864",
      "REU":"#1E6B44","MYT":"#B8540A"}

# ── Figure A: stacked bars ────────────────────────────────────────────
plt.rcParams["axes.grid.axis"]="y"
FA=[results[c]["f_a"][0]*100 for c in ORDER]
FB=[results[c]["f_b"][0]*100 for c in ORDER]
FC=[results[c]["f_c"][0]*100 for c in ORDER]
means=[results[c]["f_nb"][0]*100 for c in ORDER]
errs_lo=[results[c]["f_nb"][0]*100-results[c]["f_nb"][1]*100 for c in ORDER]
errs_hi=[results[c]["f_nb"][2]*100-results[c]["f_nb"][0]*100 for c in ORDER]
xlabels=[f"{NAMES[c].replace(' ',chr(10))}\n({PERIODS[c]})" for c in ORDER]
x=np.arange(5)

fig,ax=plt.subplots(figsize=(12,7.5))
ax.bar(x,FA,width=0.60,color=C_A,alpha=0.88,label="A — Non-behavioral (NB)",
       zorder=3,edgecolor="white",lw=0.8)
ax.bar(x,FB,width=0.60,bottom=FA,color=C_B,alpha=0.88,
       label="B — Structurally constrained (SCB)",zorder=3,
       edgecolor="white",lw=0.8)
ax.bar(x,FC,width=0.60,bottom=[a+b for a,b in zip(FA,FB)],
       color=C_C,alpha=0.55,label="C — Genuinely agentic (GA)",
       zorder=3,edgecolor="white",lw=0.8)
ax.errorbar(x,means,yerr=[errs_lo,errs_hi],fmt="none",
            color="#333333",capsize=5,capthick=1.5,lw=1.8,zorder=6)
for xi in range(5):
    ax.text(xi,means[xi]+errs_hi[xi]+1.5,
            f"A+B\n{means[xi]:.1f}%",ha="center",va="bottom",
            fontsize=10,fontweight="bold",
            color=list(COLS.values())[xi])
    if FA[xi]>=6:
        ax.text(xi,FA[xi]/2,f"A={FA[xi]:.0f}%",ha="center",va="center",
                fontsize=9,color="white",fontweight="bold")
    if FB[xi]>=4:
        ax.text(xi,FA[xi]+FB[xi]/2,f"B={FB[xi]:.0f}%",ha="center",
                va="center",fontsize=9,color="white",fontweight="bold")
    if FC[xi]>=6:
        ax.text(xi,FA[xi]+FB[xi]+FC[xi]/2,f"C={FC[xi]:.0f}%",
                ha="center",va="center",fontsize=9,color="#333333",
                fontweight="bold")
ax.axhline(fr_m*100,color="#555555",lw=1.8,ls="--",zorder=4)
ax.text(4.52,fr_m*100+1.2,f"France {fr_m*100:.1f}%\n(A+B reference)",
        ha="left",va="bottom",fontsize=9.5,color="#555555",style="italic")
ax.set_xticks(x); ax.set_xticklabels(xlabels,fontsize=11.5)
ax.set_ylabel("Fraction of avoidable YLL (%)",fontsize=12,labelpad=8)
ax.set_ylim(0,118)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.yaxis.grid(True,alpha=0.22,linestyle="--",zorder=0); ax.set_axisbelow(True)
ax.legend(fontsize=10.5,loc="upper left",framealpha=0.95,edgecolor="#CCCCCC")
ax.text(0.02,0.03,
    "Error bars = 95%CI (Monte Carlo N=10,000, seed=42). "
    "Dashed = France A+B (EUR-B independent parameters).\n"
    "Reference: 2001–2023 (Mayotte: 2011–2023).",
    transform=ax.transAxes,va="bottom",ha="left",fontsize=9,
    color="#444444",style="italic",
    bbox=dict(boxstyle="round,pad=0.4",fc="white",ec="#CCCCCC",
              alpha=0.9,lw=0.8))
plt.tight_layout()
plt.savefig("figA_nba_territories.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close(); print("  Figure A saved.")

# ── Figure B: poverty vs NB+SCB scatter ──────────────────────────────
plt.rcParams["axes.grid.axis"]="both"
fig,ax=plt.subplots(figsize=(9,7))
pov_all=[POV_FR]+[POV[c] for c in ORDER]
nba_all=[fr_m]+[results[c]["f_nb"][0] for c in ORDER]
z_fit=np.polyfit(pov_all,nba_all,1)

for code in ORDER:
    m,lo,hi=results[code]["f_nb"]
    ax.errorbar(POV[code]*100,m*100,
                yerr=[[m*100-lo*100],[hi*100-m*100]],
                fmt="o",color=COLS[code],ms=12,capsize=5,capthick=2,
                lw=2,zorder=5,markeredgecolor="white",markeredgewidth=1.5)
    offsets={"FG":(-6,4),"MTQ":(1.5,-4),
             "GLP":(1.5,2.5),"REU":(-5,4),"MYT":(-5,3.5)}
    ox,oy=offsets[code]
    ax.text(POV[code]*100+ox,m*100+oy,NAMES[code],
            fontsize=11,color=COLS[code],fontweight="bold")

ax.scatter([POV_FR*100],[fr_m*100],marker="s",s=120,color="#555555",
           zorder=5,edgecolors="white",linewidths=1.5)
ax.text(POV_FR*100+1.2,fr_m*100-2.5,"France\n(reference)",
        fontsize=9.5,color="#555555",style="italic")

x_fit=np.linspace(12,82,100)
ax.plot(x_fit,np.poly1d(z_fit)(x_fit)*100,color="#333333",
        lw=1.5,ls="--",zorder=3,alpha=0.7)

ax.set_xlabel("Monetary poverty rate (%)",fontsize=12,labelpad=8)
ax.set_ylabel("NB+SCB fraction of avoidable YLL (%)",fontsize=12,labelpad=8)
ax.set_xlim(8,88); ax.set_ylim(22,85)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.grid(True,alpha=0.22,linestyle="--",zorder=0); ax.set_axisbelow(True)
ax.text(0.05,0.88,
        f"Pearson r={r_p:.3f}, p={p_p:.3f}\n"
        f"Spearman ρ={r_s:.3f}, p={p_s:.3f}\n"
        f"N=5 territories + France (reference)\n"
        f"Note: r=0.977 is structural (poverty enters model directly)",
        transform=ax.transAxes,va="top",ha="left",fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45",fc="white",
                  ec="#CCCCCC",alpha=0.95,lw=0.8))
plt.tight_layout()
plt.savefig("figB_poverty_vs_nba.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close(); print("  Figure B saved.")

# ── Figure C: 6-territory component breakdown ─────────────────────────
plt.rcParams["axes.grid.axis"]="y"
codes6=ORDER+["FR"]
FA6={**{c:results[c]["f_a"][0] for c in ORDER},"FR":fr_res["f_a"][0]}
FB6={**{c:results[c]["f_b"][0] for c in ORDER},"FR":fr_res["f_b"][0]}
FC6={**{c:results[c]["f_c"][0] for c in ORDER},"FR":fr_res["f_c"][0]}
xlabels6=[f"{NAMES.get(c,'France').replace(' ',chr(10))}\n({PERIODS.get(c,'ref')})"
          for c in ORDER]+["France\n(reference)"]
x6=np.arange(6)

fig,ax=plt.subplots(figsize=(13,7))
ax.bar(x6,[FA6[c]*100 for c in codes6],width=0.65,color=C_A,
       alpha=0.85,label="A: Non-behavioral (NB)",zorder=3)
ax.bar(x6,[FB6[c]*100 for c in codes6],width=0.65,
       bottom=[FA6[c]*100 for c in codes6],color=C_B,alpha=0.85,
       label="B: Structurally constrained (SCB)",zorder=3)
ax.bar(x6,[FC6[c]*100 for c in codes6],width=0.65,
       bottom=[(FA6[c]+FB6[c])*100 for c in codes6],
       color=C_C,alpha=0.55,label="C: Genuinely agentic (GA)",zorder=3)
for xi,code in enumerate(codes6):
    nba=(FA6[code]+FB6[code])*100
    col=COLS.get(code,"#555555")
    ax.text(xi,nba+1.5,f"A+B\n{nba:.0f}%",ha="center",va="bottom",
            fontsize=9.5,fontweight="bold",color=col)
ax.set_xticks(x6); ax.set_xticklabels(xlabels6,fontsize=11)
ax.set_ylabel("Fraction of avoidable YLL (%)",fontsize=12,labelpad=8)
ax.set_ylim(0,118)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v)}%"))
ax.yaxis.grid(True,alpha=0.25,linestyle="--",zorder=0); ax.set_axisbelow(True)
ax.legend(fontsize=10.5,loc="upper right",framealpha=0.93,edgecolor="#CCCCCC")
ax.text(0.02,0.03,
    "Reference: 2001–2023 (Mayotte: 2011–2023). N=10,000 MC draws, seed=42.",
    transform=ax.transAxes,va="bottom",ha="left",fontsize=9,
    color="#444444",style="italic",
    bbox=dict(boxstyle="round,pad=0.4",fc="white",ec="#CCCCCC",alpha=0.9,lw=0.8))
plt.tight_layout()
plt.savefig("figC_component_breakdown.png",dpi=600,
            bbox_inches="tight",facecolor="white")
plt.close(); print("  Figure C saved.")

# =============================================================================
# SUMMARY
# =============================================================================

print(f"\n{'='*65}")
print("RESULTS SUMMARY")
print(f"{'='*65}")
print(f"  France 2001–2023: NB+SCB {fr_m:.1%} [{fr_lo:.1%}–{fr_hi:.1%}]  "
      f"YLL {YLL_FR}/100k")
print()
for code in ORDER:
    r=results[code]; m,lo,hi=r["f_nb"]; rm,rlo,rhi=r["ratio"]
    abs_m=m*YLL_MEAN[code]/100_000*POP[code]*VSLY/1e6
    abs_b=r["f_b"][0]*YLL_MEAN[code]/100_000*POP[code]*VSLY/1e6
    print(f"  {NAMES[code]:15s} ({PERIODS[code]}): "
          f"{m:.1%} [{lo:.1%}–{hi:.1%}]  "
          f"×{rm:.2f} [{rlo:.2f}–{rhi:.2f}]  "
          f"€{abs_m:.0f}M  {abs_m/GDP[code]*100:.1f}% GDP")
print(f"\n  Combined NB+SCB cost: €{total_nba:.0f}M/yr")
print(f"  Combined B cost:      €{total_b:.0f}M/yr")
print(f"  Cross-territorial correlation: r={r_p:.3f} (structural, see note)")
