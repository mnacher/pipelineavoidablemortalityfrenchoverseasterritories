"""Shared code for the NB / SCB / residual pipeline (version 3).

Everything the model needs is read from config/ and data/; nothing is hard-coded here except the model equations.
Version 3 (third review round): the outcome is defined explicitly as chapter-level premature years of life lost (deaths
< 75 years, the twelve cause groups of config/cause_groups.csv), and ONE life-loss definition is used for both the
cause-group weights and the standardised rates that enter the ratios and valuations (primary: years lost to age 75;
sensitivity: GBD 2019 frontier life expectancy). No first-submission YLL level is used any more.
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG, DATA, OUT = ROOT / "config", ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Fixed order of territories; the index is used to seed one independent random stream per territory.
TERRITORIES = ["Martinique", "Guadeloupe", "Reunion", "French Guiana", "Mayotte", "France"]
OVERSEAS = TERRITORIES[:5]
AGE_CLASSES_RATE = ["0-24", "25-34", "35-44", "45-54", "55-64", "65-74"]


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


# ----------------------------------------------------------------------------------------------------------------
# Outcome: age-standardised chapter-level premature YLL
# ----------------------------------------------------------------------------------------------------------------
def std_yll(deaths, pop, life_loss="years_lost_to_75", years=None, territories=None):
    """Age-standardised YLL per 100,000 (ESP 2013, ages < 75) by territory, year and cause group.

    deaths : territory, year, age_class (CepiDc classes '< 1' ... '65-74'), cause_group, deaths
    pop    : territory, year, age_class (INSEE classes '0-24' ... '65-74'), population
    life_loss : column of config/esp2013_cepidc_classes.csv giving the years lost per death in each CepiDc class
    YLL_std(t, y, g) = sum_c [ sum_{c' in c} D_c'(t, y, g) * L_c' / P_c(t, y) * 1e5 ] * ESP_c / sum_c ESP_c
    The CepiDc classes '< 1' and '1-24' are merged for the denominator (INSEE gives 0-4 years); each death keeps its own L.
    Returns the yearly table (territory, year, cause_group, yll_std_per100k).
    """
    esp = pd.read_csv(CFG / "esp2013_cepidc_classes.csv").set_index("age_class")
    d = deaths.copy()
    if years is not None:
        d = d[d.year.isin(list(years))]
    if territories is not None:
        d = d[d.territory.isin(territories)]
    d["yl"] = d.age_class.map(esp[life_loss])
    d["age_class"] = d.age_class.replace({"< 1": "0-24", "1-24": "0-24"})
    d["death_years"] = d.deaths * d.yl
    g = d.groupby(["territory", "year", "age_class", "cause_group"], as_index=False)["death_years"].sum(min_count=1)
    g = g.merge(pop, on=["territory", "year", "age_class"], how="inner")    # keeps only years with a denominator
    g["w"] = g.age_class.map(esp.esp_weight) / esp.loc[AGE_CLASSES_RATE, "esp_weight"].sum()
    g["term"] = g.death_years / g.population * 1e5 * g.w
    y = g.groupby(["territory", "year", "cause_group"], as_index=False)["term"].sum().rename(columns={"term": "yll_std_per100k"})
    assert y.yll_std_per100k.notna().all()
    return y


def period_table(yearly):
    """Period mean by territory and group (wide), total over the 12 groups, first and last year."""
    G = cause_groups()
    mean = yearly.groupby(["territory", "cause_group"], as_index=False)["yll_std_per100k"].mean()
    wide = mean.pivot(index="territory", columns="cause_group", values="yll_std_per100k").reindex(columns=G).fillna(0.0)
    wide = wide.loc[[t for t in TERRITORIES if t in wide.index]]
    wide["total_12_groups"] = wide[G].sum(axis=1)
    yrs = yearly.groupby("territory").year.agg(first="min", last="max")
    return wide.join(yrs)


def weights_from(table):
    G = cause_groups()
    return table[G].div(table["total_12_groups"], axis=0)


# ----------------------------------------------------------------------------------------------------------------
# Scenario model
# ----------------------------------------------------------------------------------------------------------------
def poverty_transform(p, kind, p_ref, p_france):
    """Poverty-response function used in component B (alpha x g(poverty)).
    linear (primary): g(p) = p.  concave / convex: g(p) = p_ref (p / p_ref)^k with k = 0.5 / 2, equal to the linear
    function at p_ref (mean of the six poverty rates).  excess: g(p) = max(p - p_France, 0) x p_ref / (p_ref - p_France),
    i.e. only poverty above the mainland level acts, rescaled to equal the linear function at p_ref."""
    if kind == "linear":
        return p
    if kind == "concave":
        return p_ref * (p / p_ref) ** 0.5
    if kind == "convex":
        return p_ref * (p / p_ref) ** 2
    if kind == "excess":
        return np.maximum(p - p_france, 0) * p_ref / (p_ref - p_france)
    raise ValueError(kind)


def _uniforms(rng, n, g, rho=0.0, comonotone=False):
    """Two (n, g) arrays of U(0,1): for base and alpha. rho = Gaussian-copula correlation between base and alpha within
    each cause group; comonotone = one quantile per draw shared by all cause groups (for base, and separately for alpha)."""
    if comonotone:
        z1 = np.repeat(rng.standard_normal((n, 1)), g, axis=1)
        z2 = np.repeat(rng.standard_normal((n, 1)), g, axis=1)
    else:
        z1 = rng.standard_normal((n, g))
        z2 = rng.standard_normal((n, g))
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * z2
    return norm.cdf(z1), norm.cdf(z2)


def simulate(weights, pov, par, n, seed, alpha_scale=1.0, pov_sd_scale=1.0, pov_fn="linear", rho=None, comonotone=False):
    """Monte Carlo of the NB / SCB / residual allocation.

    weights : {territory: array over cause groups, sums to 1}  (share of standardised premature YLL)
    pov     : DataFrame with poverty_rate, poverty_sd per territory (incl. 'France')
    par     : {territory: DataFrame of bounds}
    One independent random stream per territory: default_rng([seed, k]), k = position in TERRITORIES.
    Per draw: poverty ~ Normal(mean, sd) clipped to [0, 1]; for each cause group g base_g ~ U(base_lo, base_hi) and
    alpha_g ~ U(alpha_lo, alpha_hi) (independent unless rho / comonotone are given).
    CAPPING CONVENTION (explicit, draw level, cause-group level):
        A_g  = base_g                                (base_hi < 1 in every profile, so A_g <= 1)
        B_g  = alpha_g * g(poverty)                  (uncapped)
        B*_g = min(B_g, 1 - A_g)                     (the overflow above 1 is removed from B, A is never changed)
        C_g  = 1 - A_g - B*_g                        (>= 0)
    Territory values are sums over g weighted by w_g: A = sum w A_g, B = sum w B*_g, NB+SCB = A + B, C = 1 - NB+SCB.
    Every ratio, valuation and sensitivity analysis uses these capped quantities. B_uncapped = sum w B_g is returned
    so that the size of the capping can be reported.
    """
    p_ref = float(pov.loc[TERRITORIES, "poverty_rate"].mean())
    p_fr = float(pov.loc["France", "poverty_rate"])
    out = {}
    for k, t in enumerate(TERRITORIES):
        rng = np.random.default_rng([seed, k])
        p = par[t]
        g = len(p)
        pv = np.clip(rng.normal(pov.loc[t, "poverty_rate"], pov.loc[t, "poverty_sd"] * pov_sd_scale, n), 0, 1)
        if rho is None and not comonotone:      # primary: the draw order of versions 2 and 3 (identical numbers)
            base = rng.uniform(p.base_lo.values, p.base_hi.values, (n, g))
            alpha = alpha_scale * rng.uniform(p.alpha_lo.values, p.alpha_hi.values, (n, g))
        else:
            u1, u2 = _uniforms(rng, n, g, rho or 0.0, comonotone)
            base = p.base_lo.values + u1 * (p.base_hi.values - p.base_lo.values)
            alpha = alpha_scale * (p.alpha_lo.values + u2 * (p.alpha_hi.values - p.alpha_lo.values))
        assert (base <= 1).all() and (base >= 0).all()
        b_raw = alpha * poverty_transform(pv, pov_fn, p_ref, p_fr)[:, None]
        b_cap = np.minimum(b_raw, 1 - base)
        w = np.asarray(weights[t], float)
        a = base @ w
        b = b_cap @ w
        out[t] = dict(nbscb=a + b, A=a, B=b, C=1 - a - b, B_uncapped=b_raw @ w,
                      share_capped=float((b_raw > 1 - base).mean()))
    return out


def summary(x):
    return float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))
