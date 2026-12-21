"""Reconcile the mainland-France NB+SCB fraction across calibrations (30.3% vs 39.8%).
Parameters are those of the corrected French Guiana analysis script (twelve cause groups, GBD 2019 env/occ PAF +-30%,
alpha from CSDH/Marmot); YLL per 100,000 are its pre-computed values. Seed 42, 10,000 draws, same RNG order as that script.
Prints: (a) France with EUR-B baselines, (b) France with FG's AMR-B baselines, (c) EUR-B baselines with FG's cause mix.
"""
import numpy as np
PC={"Infectious":(0.55,0.80,0.25,0.45,0.25,0.55),"Perinatal":(0.42,0.65,0.18,0.38,0.20,0.45),"External":(0.35,0.55,0.22,0.40,0.18,0.38),
"Metabolic":(0.18,0.35,0.12,0.26,0.30,0.60),"Mental":(0.08,0.22,0.06,0.18,0.40,0.75),"Circulatory":(0.22,0.38,0.16,0.30,0.22,0.45),
"Cancers":(0.20,0.35,0.16,0.28,0.10,0.25),"Nervous":(0.38,0.60,0.28,0.48,0.14,0.30),"Respiratory":(0.30,0.50,0.22,0.40,0.16,0.32),
"Digestive":(0.26,0.44,0.18,0.34,0.14,0.30),"Renal":(0.45,0.68,0.32,0.54,0.14,0.28),"COVID19":(0.30,0.50,0.25,0.42,0.18,0.40),
"Congenital":(0.25,0.45,0.20,0.38,0.15,0.30)}   # (fg_lo, fg_hi, fr_lo, fr_hi, alpha_lo, alpha_hi)
FG={"Infectious":875,"Cancers":1461,"Metabolic":559,"Mental":22,"Nervous":145,"Circulatory":1940,"Respiratory":271,"Digestive":278,"Renal":61,"Perinatal":421,"External":2411,"COVID19":274}
FR={"Infectious":163,"Cancers":1892,"Metabolic":213,"Mental":47,"Nervous":181,"Circulatory":1143,"Respiratory":378,"Digestive":282,"Renal":137,"Perinatal":132,"External":890,"COVID19":527}
def run(fr_uses_fg_bounds=False, fr_w=FR, n=10000, seed=42):
    rng=np.random.default_rng(seed); tf=sum(FG.values()); tr=sum(fr_w.values()); a=np.zeros(n); b=np.zeros(n)
    for i in range(n):
        pg=np.clip(rng.normal(0.533,0.030),0,1); pr=np.clip(rng.normal(0.144,0.010),0,1); sg=sr=0.0
        for g,(fl,fh,rl,rh,al,ah) in PC.items():
            bf=rng.uniform(fl,fh); br=rng.uniform(rl,rh); alpha=rng.uniform(al,ah)
            if fr_uses_fg_bounds: br=bf
            sg+=min(1,max(0,bf+alpha*pg))*FG.get(g,0); sr+=min(1,max(0,br+alpha*pr))*fr_w.get(g,0)
        a[i]=sg/tf; b[i]=sr/tr
    f=lambda x:(round(100*x.mean(),1),round(100*np.percentile(x,2.5),1),round(100*np.percentile(x,97.5),1))
    return f(a),f(b)
if __name__=="__main__":
    print("(a) France, EUR-B baselines:",run()[1]); print("(b) France, FG AMR-B baselines:",run(True)[1]); print("(c) EUR-B baselines, FG cause mix:",run(fr_w=FG)[1])
    print("French Guiana (companion paper reports 59.2):",run()[0])
