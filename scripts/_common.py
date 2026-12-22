"""Shared code for the NB / SCB / GA pipeline (version 2, rebuilt from explicit inputs).

Everything the model needs is read from config/ and data/; nothing is hard-coded here except the
model equations. See README.md for what is data, what is an author assumption and what could not be
recomputed.
"""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG, DATA, OUT = ROOT / "config", ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Fixed order of territories; the index is used to seed one independent random stream per territory.
TERRITORIES = ["Martinique", "Guadeloupe", "Reunion", "French Guiana", "Mayotte", "France"]
OVERSEAS = TERRITORIES[:5]


def settings():
    return json.load(open(CFG / "settings.json", encoding="utf-8"))


def cause_groups():
    return pd.read_csv(CFG / "cause_groups.csv")["group"].tolist()


def bounds():
    """parameter_bounds.csv -> {territory: DataFrame indexed by cause group, columns base_lo ... alpha_hi}"""
    b = pd.read_csv(CFG / "parameter_bounds.csv")
    groups = cause_groups()
    return {t: d.set_index("cause_group").loc[groups] for t, d in b.groupby("territory")}


def poverty():
    return pd.read_csv(CFG / "poverty_inputs.csv").set_index("territory")


def territory_inputs():
    return pd.read_csv(CFG / "territory_inputs.csv").set_index("territory")


def simulate(weights, pov, par, n, seed, alpha_scale=1.0, pov_sd_scale=1.0):
    """Monte Carlo of the NB / SCB / GA decomposition.

    weights : {territory: array over cause groups, sums to 1}  (share of standardised YLL)
    pov     : DataFrame with poverty_rate, poverty_sd per territory (incl. 'France')
    par     : {territory: DataFrame of bounds}
    One independent random stream per territory: default_rng([seed, k]), k = position in TERRITORIES.
    Per draw: poverty ~ Normal(mean, sd) clipped to [0, 1]; for each cause group base ~ U(base_lo, base_hi)
    and alpha ~ U(alpha_lo, alpha_hi); f = clip(base + alpha * poverty, 0, 1).
    NB+SCB = sum_g w_g f_g ; A = sum_g w_g base_g ; B = NB+SCB - A (B absorbs any clipping at 1) ; C = 1 - NB+SCB.
    """
    out = {}
    for k, t in enumerate(TERRITORIES):
        rng = np.random.default_rng([seed, k])
        p = par[t]
        g = len(p)
        pv = np.clip(rng.normal(pov.loc[t, "poverty_rate"], pov.loc[t, "poverty_sd"] * pov_sd_scale, n), 0, 1)
        base = rng.uniform(p.base_lo.values, p.base_hi.values, (n, g))
        alpha = alpha_scale * rng.uniform(p.alpha_lo.values, p.alpha_hi.values, (n, g))
        f = np.clip(base + alpha * pv[:, None], 0, 1)
        w = np.asarray(weights[t], float)
        nbscb = f @ w
        a = base @ w
        out[t] = dict(nbscb=nbscb, A=a, B=nbscb - a, C=1 - nbscb)
    return out


def summary(x):
    return float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))
