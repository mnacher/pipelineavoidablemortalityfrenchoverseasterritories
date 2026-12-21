"""Years of life lost (YLL) and direct age standardisation, as described in Methods.

Crude YLL(t,g,y) = sum_x D_x * e(x)
where D_x are the deaths allocated to age class x. In the manuscript, cause-specific totals were
allocated to the CepiDc age classes in proportion to census population fractions. NOTE: with that
allocation every age class has the same cause-specific death rate by construction (Reviewer 1, 2.3).
"""
import numpy as np
import pandas as pd

AGE_CLASSES = ["<1", "1-24", "25-34", "35-44", "45-54", "55-64", "65-74"]


def allocate_deaths(total_deaths, pop_fraction):
    """Allocate a cause-specific total to age classes in proportion to population fractions."""
    f = pd.Series(pop_fraction, dtype=float)
    return float(total_deaths) * f / f.sum()


def crude_yll(deaths_by_age, e_x):
    """Sum over age classes of deaths x life expectancy (no discounting, no age weighting)."""
    return float((pd.Series(deaths_by_age) * pd.Series(e_x)).sum())


def standardised_yll_rate(deaths_by_age, pop_by_age, e_x, esp_weights, per=100_000, renormalise=True):
    """Directly standardised YLL rate per `per` population.

    rate = sum_x w_x * (D_x e_x / P_x) / sum_x w_x  (renormalise=True: weights sum to 1 over the classes used)
    AUTHORS: confirm whether weights were renormalised over the <75 classes or taken relative to 100,000.
    """
    d, p, e, w = (pd.Series(v, dtype=float) for v in (deaths_by_age, pop_by_age, e_x, esp_weights))
    r = d * e / p * per
    return float((w * r).sum() / (w.sum() if renormalise else 1.0))
