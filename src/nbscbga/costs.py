"""Monetised welfare loss.

As reconstructed from the manuscript's Table 2 (Reviewer 1, 2.9): cost = VSLY x fraction x
(standardised YLL rate per 100,000 x population / 100,000). This multiplies an age-STANDARDISED
rate by the ACTUAL population, so it is a comparative valuation, not actual territory YLL.
To value actual YLL, pass crude YLL totals via `crude_yll_total` instead.
"""

def welfare_cost_eur(fraction, vsly, std_rate_per100k=None, population=None, crude_yll_total=None):
    if crude_yll_total is not None:
        return fraction * crude_yll_total * vsly
    return fraction * (std_rate_per100k / 1e5 * population) * vsly
