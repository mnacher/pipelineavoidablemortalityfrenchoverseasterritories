"""NB/SCB/GA Monte Carlo decomposition, following the manuscript's Methods.

f(g,t) = base(g) + alpha(g) * poverty(t);  A = sum_g w_g base_g;  B = sum_g w_g alpha_g poverty;
NB+SCB = A + B;  C = 1 - (A + B).
base ~ U(lo,hi) (region-specific), alpha ~ U(lo,hi) (common to all territories), poverty ~ N(mu,sd).
w_g are the territory's cause weights (share of its avoidable standardised YLL).

Assumptions that the manuscript does not fully specify are explicit arguments so that you can match
your original code: poverty_handling ('resample' or 'clip'), clip_unit (clip f(g,t) to [0,1] before
weighting), and which alpha draws are shared between a territory and the reference (alpha_draws).
"""
import numpy as np


def draw_alpha(n, alpha_lo, alpha_hi, rng):
    return rng.uniform(alpha_lo, alpha_hi, size=(n, len(alpha_lo)))


def draw_poverty(n, mu, sd, rng, handling="resample"):
    x = rng.normal(mu, sd, size=n)
    if handling == "clip":
        return np.clip(x, 0.0, 1.0)
    bad = (x < 0) | (x > 1)
    while bad.any():
        x[bad] = rng.normal(mu, sd, size=bad.sum())
        bad = (x < 0) | (x > 1)
    return x


def simulate(weights, base_lo, base_hi, alpha_lo, alpha_hi, pov_mu, pov_sd, n=10_000, seed=None,
             alpha_draws=None, alpha_scale=1.0, poverty_handling="resample", clip_unit=True):
    """Return dict with arrays A, B, f (=A+B), C and the alpha draws used (n x G)."""
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, float); w = w / w.sum()
    base = rng.uniform(np.asarray(base_lo), np.asarray(base_hi), size=(n, len(w)))
    alpha_new = draw_alpha(n, np.asarray(alpha_lo), np.asarray(alpha_hi), rng)  # always drawn, so the RNG stream is identical
    alpha = alpha_new if alpha_draws is None else alpha_draws          # with or without supplied (shared) draws
    pov = draw_poverty(n, pov_mu, pov_sd, rng, poverty_handling)
    a = alpha * alpha_scale
    fg = base + a * pov[:, None]
    if clip_unit:
        fg = np.clip(fg, 0.0, 1.0)
        base_c = np.minimum(base, fg)           # keep A <= f when f is clipped
    else:
        base_c = base
    A = (base_c * w).sum(axis=1)
    f = (fg * w).sum(axis=1)
    B = f - A
    return dict(A=A, B=B, f=f, C=1.0 - f, alpha=alpha)


def summary(x, level=95):
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    return dict(mean=float(np.mean(x)), median=float(np.median(x)),
                lo=float(np.percentile(x, lo)), hi=float(np.percentile(x, hi)))
