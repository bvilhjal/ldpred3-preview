"""Case/control sample-size, liability-scale, and PRS-scale helpers."""

from __future__ import annotations

import math
import warnings
from statistics import NormalDist

import numpy as np

# ``4/(1/N_case + 1/N_control)``, scalars or arrays; lives in allelign.
from allelign.sumstats import n_eff_case_control

__all__ = ["n_eff_case_control", "h2_liability", "standardize_prs"]


def h2_liability(h2_observed, prevalence, *, prop_cases=None):
    """Convert observed-scale SNP h² to the liability scale (Lee et al. 2011).

    For population prevalence ``K``, study case fraction ``P``, threshold
    ``t = Phi^-1(1-K)``, and ``z = phi(t)``::

        h²_liab = h²_obs · [K(1−K)]² / (z² · P(1−P))

    Parameters
    ----------
    h2_observed : float or array_like
        Heritability on the observed 0/1 scale. An estimate from log-odds effects
        and ``n_eff_case_control`` is approximately balanced-case/control scale;
        use ``prop_cases=0.5`` or first multiply by ``4*P*(1-P)``.
    prevalence : float
        Population disease prevalence ``K`` in ``(0, 1)``.
    prop_cases : float, optional
        GWAS case fraction ``P``; defaults to ``K`` **with a warning**, because
        that default is correct only when the study sample mirrors the
        population case fraction. A balanced case/control GWAS of a 1% trait
        must pass ``prop_cases=0.5``; the silent default overstates h² there
        by ``P(1−P)/(K(1−K))`` (about 25x).
    """
    K = float(prevalence)
    if not 0.0 < K < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    if prop_cases is None:
        warnings.warn(
            "h2_liability(prop_cases=None) assumes the study sample mirrors the "
            "population case fraction (P=K). For an ascertained case/control "
            "study pass the GWAS case fraction explicitly (balanced: "
            "prop_cases=0.5); the silent default overstates liability h2 by "
            "P(1-P)/(K(1-K)) there.", UserWarning, stacklevel=2)
    P = K if prop_cases is None else float(prop_cases)
    if not 0.0 < P < 1.0:
        raise ValueError("prop_cases must be in (0, 1)")
    nd = NormalDist()
    # Avoid forming 1-K: Phi^-1(1-K) = -Phi^-1(K), including tiny K.
    t = -nd.inv_cdf(K)
    z = nd.pdf(t)
    numerator = (K * (1.0 - K)) ** 2
    denominator = z * z * P * (1.0 - P)
    h2 = np.asarray(h2_observed, dtype=float)
    if min(numerator, denominator) >= np.finfo(float).tiny:
        # Keep the original operation order on the ordinary scale.
        h2 = h2 * (numerator / denominator)
    else:
        # Recover K / phi(t) in log space before either square underflows.
        # Apply the scale twice so its square need never be representable.
        ratio = math.exp(math.log(K) + 0.5 * t * t) * math.sqrt(2 * math.pi)
        scale = ratio * (1.0 - K) / math.sqrt(P * (1.0 - P))
        h2 = h2 * scale * scale
    return float(h2) if h2.ndim == 0 else h2


def standardize_prs(scores, *, ref_mean=None, ref_sd=None):
    """Put a PRS on an interpretable scale: z-scores and percentiles.

    Returns ``(z, percentile)``. By default, both use the input cohort; pass a
    reference mean and SD to share the z-score scale across cohorts. Supplied
    reference means must be finite and reference SDs positive and finite. A
    zero SD computed from a constant cohort yields zero z-scores. Ties use
    midranks, so identical scores have identical percentiles (0.5 for a
    constant cohort).
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or not np.all(np.isfinite(s)):
        raise ValueError("scores must be a finite one-dimensional array")
    mu = None if ref_mean is None else float(ref_mean)
    sd = None if ref_sd is None else float(ref_sd)
    if mu is not None and not np.isfinite(mu):
        raise ValueError("ref_mean must be finite")
    if sd is not None and (not np.isfinite(sd) or sd <= 0):
        raise ValueError("ref_sd must be positive and finite")
    if not s.size:
        return s.copy(), s.copy()
    mu = float(np.mean(s)) if mu is None else mu
    if sd is None:
        # np.std of a constant like 0.1 is ~1e-17, not 0, and would give z = ±1.
        sd = 0.0 if np.ptp(s) == 0 else float(np.std(s))
    z = (s - mu) / sd if sd > 0 else np.zeros_like(s)
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    percentile = (np.cumsum(counts) - 0.5 * counts)[inverse] / s.size
    return z, percentile
