"""Bayesian-lasso posterior means for dense or low-rank LD.

The sampler uses the normal/exponential representation (Andrews & Mallows,
1974; Park & Casella, 2008)::

    beta_j | tau_j^2 ~ N(0, tau_j^2)
    tau_j^2 ~ Exponential(lambda^2 / 2)

so marginally ``beta_j`` has density ``(lambda/2) exp(-lambda |beta_j|)`` and
variance ``2/lambda^2``.  Each coordinate draws ``beta_j`` from its Gaussian
conditional and then ``1/tau_j^2 ~ InvGauss(lambda/|beta_j|, lambda^2)``
(Michael et al., 1976).  The default ``lambda = sqrt(2k / h2)`` matches the
total prior variance ``2k/lambda^2`` to ``h2``;
per-sweep empirical-Bayes updates are optional and can overfit weak signals.
This dense posterior-mean estimator is distinct from penalised ``lassosum2``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._numba import (_jit, _jit_nogil, _preserve_legacy_rng_state,
                     _source_token, _jit_with_dependencies)
from ._point_normal import _factor_dot_jit
from ._common import (
    _as_n_vector, _check_h2_p, _finite_control, _validate_beta_hat,
    _validate_boolean_controls, _validate_iterations, _validate_ld_shape,
    _validate_seed, _validate_fitted_effects,
)
from .ld_repr import LowRankLD, dequantize_ld, _d8_row_spans, _Q8

__all__ = ["ldpred3_laplace"]

# The low-rank sweep embeds _point_normal's fast-math factor dot. Numba's cache
# checks only the caller's own source, so bind its cache identity to the
# helper's bytes and the process's FAST_MATH policy, as lassosum does.
_LOWRANK_SOURCE_TOKEN = _source_token(
    __file__, Path(__file__).with_name("_point_normal.py"),
    Path(__file__).with_name("_common.py"), Path(__file__).with_name("_numba.py"))


def _rand_invgauss(mu, lam):
    """Draw ``InvGauss(mu, lam)`` by the Numba-safe Michael et al. method."""
    v = np.random.normal(0.0, 1.0)
    y = v * v
    # Rationalise the subtractive root; the textbook expression cancels to
    # zero precisely at the large mu needed for small genome-wide effects.
    a = mu * y / (2.0 * lam)
    x = mu / (1.0 + a + np.sqrt(a) * np.sqrt(a + 2.0))
    if np.random.random() <= mu / (mu + x):
        return x
    return mu * (mu / x)


_rand_invgauss = _jit(_rand_invgauss)


def _laplace_tau_update(new, lam):
    """Draw ``tau_j^2`` from ``1/tau_j^2 ~ InvGauss(lambda/|beta_j|, lambda^2)``."""
    ab = new if new >= 0.0 else -new
    if ab == 0.0:
        # Limit at beta=0: tau^2 ~ Gamma(1/2, rate=lambda^2/2).
        v = np.random.normal(0.0, 1.0) / lam
        return v * v
    mu = lam / ab
    w = _rand_invgauss(mu, lam * lam)
    return 1.0 / w


_laplace_tau_update = _jit(_laplace_tau_update)


@_jit
def _laplace_effect_draw(residual, n, tau2):
    """Draw a standardized effect, stopping before a runaway draw enters LD state."""
    variance = tau2 / (n * tau2 + 1.0)
    mean = n * variance * residual
    new = mean + np.random.normal(0.0, 1.0) * np.sqrt(variance)
    # A singular block can hide arbitrarily large, opposing effects from
    # the final genetic-variance check. This is a numerical stopping rule.
    if not (-10.0 <= new <= 10.0):
        raise FloatingPointError("Laplace chain diverged: nonfinite standardized effect or "
                                 "|beta| > 10; check the LD and marginal effects in this block")
    return mean, new


def _laplace_sweep(R, r, beta, Rb, n, tau2, lam, post_sum, accumulate,
                   ld_scale=None, row_spans=None):
    """Sweep a dense block and return ``sum(tau_j^2)`` for the lambda update.

    Per coordinate: ``pv = tau2/(n*tau2+1)``, ``mu = n*pv*r_j`` with ``r_j``
    the residualised marginal, draw ``beta_j ~ N(mu, pv)``, update the
    maintained ``Rb = R@beta``, add the Rao-Blackwellised ``mu`` when
    accumulating, then redraw ``tau_j^2`` from the new ``beta_j``.
    ``ld_scale`` is D8's float32 ``1/127``, so the int8 codes are never
    widened; float32 LD passes ``None``.
    """
    k = beta.shape[0]
    tau_total = 0.0
    for j in range(k):
        old = beta[j]
        res = r[j] - (Rb[j] - old)          # residualised marginal (R_jj = 1)
        mean, new = _laplace_effect_draw(res, n[j], tau2[j])
        d = new - old
        if d != 0.0:
            cj = R[j]
            fitted = Rb
            if row_spans is not None:
                start, stop = row_spans[j]
                cj = cj[start:stop]
                fitted = Rb[start:stop]
            if ld_scale is None:
                for i in range(cj.size):
                    fitted[i] += cj[i] * d
            else:
                # D8 stays int8, as in lassosum2: code * float32(1/127) is
                # exactly dequantize_ld's float32 value, so this is bit-identical
                # at a quarter of the bytes per entry read.
                # Float32 LD takes the branch above (pruned at compile time; None
                # is a type) rather than multiplying by 1.0, which measured 2x
                # slower on a block with float32 subnormals in its tail.
                for i in range(cj.size):
                    fitted[i] += (cj[i] * ld_scale) * d
            beta[j] = new
        if accumulate:
            post_sum[j] += mean             # Rao-Blackwellised estimate
        nt2 = _laplace_tau_update(new, lam)
        tau2[j] = nt2
        tau_total += nt2
    return tau_total


_laplace_sweep = _jit_nogil(_laplace_sweep)


def _laplace_sweep_lowrank(U, residual_diag, r, beta, s, n, tau2, lam,
                           post_sum, accumulate):
    """Sweep ``R ~= U U.T + diag(D)`` via ``s = U.T beta`` in O(k rank)."""
    k = beta.shape[0]
    rank = U.shape[1]
    tau_total = 0.0
    for j in range(k):
        old = beta[j]
        rbj = _factor_dot_jit(U[j], s)
        rbj += residual_diag[j] * old
        res = r[j] - (rbj - old)            # full R_jj = 1
        mean, new = _laplace_effect_draw(res, n[j], tau2[j])
        d = new - old
        if d != 0.0:
            for c in range(rank):
                s[c] += U[j, c] * d
            beta[j] = new
        if accumulate:
            post_sum[j] += mean
        nt2 = _laplace_tau_update(new, lam)
        tau2[j] = nt2
        tau_total += nt2
    return tau_total


# Only the O(rank) factor dot, which dominates this sweep, is fast math (100
# sweeps of a k=4000, rank-256 LR32 block: 0.234 -> 0.109 s, ~1e-14 relative
# drift in the posterior mean); the draws, tau and score updates stay strict.
# LowRankLD validates its factors and residuals finite.
_laplace_sweep_lowrank = _jit_with_dependencies(
    _laplace_sweep_lowrank, _LOWRANK_SOURCE_TOKEN)


def _seed(s):
    np.random.seed(s)


_seed = _jit(_seed)


#: Smallest D8 block swept as int8 codes rather than a widened float32 copy.
#: The int8 route reads a quarter of the bytes but adds a convert and a
#: multiply per element, so it pays only once the float32 copy outgrows the
#: last-level cache: 100 sweeps of an AR(1) D8 block (33 MiB L3, one thread),
#: widened -> int8, k=2000 170 -> 182 ms, k=3000 465 -> 388 ms. Both routes
#: give identical bits, so this is a pure performance gate.
_D8_INT8_SWEEP_MIN_K = 2048


def ldpred3_laplace(corr, beta_hat, n_eff, *, h2=0.1, burn_in=100, num_iter=400,
                    seed=None, sample_lambda=False, lam=None, _by_blocks=None):
    """Fit the Bayesian-lasso model to one dense or low-rank LD block.

    Parameters
    ----------
    corr : ndarray (k, k) or LowRankLD
        Block LD; low-rank input uses O(k rank) memory (an LR8 factor is
        widened once to float32 with its scale folded in). D8 blocks with
        ``k >= _D8_INT8_SWEEP_MIN_K`` sweep the int8 codes directly; smaller
        ones are widened once to float32. Both routes give identical bits.
    beta_hat : array_like (k,)
        Standardized marginal effects.
    n_eff : array_like or float
        GWAS sample size (per variant or scalar). Unequal N on correlated
        variants uses approximate coordinate updates; overlap is not modelled.
    h2 : float, default 0.1
        Block heritability; sets ``lambda = sqrt(2k/h2)`` by default.
    burn_in, num_iter : int
        Discarded warm-up sweeps, then averaged sweeps.
    seed : int, optional
        RNG seed (reproducible fit).
    sample_lambda : bool, default False
        Apply ``lambda^2 = 2k / sum(tau_j^2)`` each sweep. This empirical-Bayes
        option can overfit at low signal-to-noise; the fixed plug-in is safer.
    lam : float, optional
        Fixed / initial Laplace rate. Defaults to ``√(2k/h2)``.

    Returns
    -------
    ndarray (k,)
        Posterior-mean effects. A nonfinite draw or an absolute standardized
        effect above 10 stops the fit with a FloatingPointError before accumulation.
    """
    _check_h2_p(h2=h2)
    burn_in, num_iter = _validate_iterations(burn_in, num_iter)
    _validate_boolean_controls(sample_lambda=sample_lambda)
    seed = _validate_seed(seed)
    if lam is not None:
        lam = _finite_control("lam", lam)
        if lam <= 0.0:
            raise ValueError("lam must be a finite value > 0")
    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    # ``_by_blocks`` is ldpred3_by_blocks' private flag: it has validated this
    # block already and collects the accepted variance (see _by_blocks_sink).
    if _by_blocks is None:
        _validate_ld_shape(corr, beta_hat.size)
    corr_in = corr
    # Low-rank LD stays factored (O(k rank) sweeps, no dense LD). Effects and
    # accumulators stay float64; the LD payload is float32 (or, for a large D8
    # block, int8 codes, which skip a 4*k^2-byte temporary).
    is_lowrank = isinstance(corr, LowRankLD)
    ld_scale = None
    row_spans = None
    if is_lowrank:
        corr = dequantize_ld(corr)
        k = int(corr.m)
    else:
        corr = np.asarray(corr)
        if corr.dtype == np.int8 and corr.shape[0] >= _D8_INT8_SWEEP_MIN_K:
            corr = np.ascontiguousarray(corr)
            ld_scale = np.float32(1.0 / _Q8)
            row_spans = _d8_row_spans(corr)
        else:
            corr = np.ascontiguousarray(dequantize_ld(corr), dtype=np.float32)
        k = corr.shape[0]
    beta_hat = np.ascontiguousarray(beta_hat, dtype=np.float64)
    if k == 0:
        return np.zeros(0)
    n = _as_n_vector(n_eff, k)
    h2 = float(h2)

    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])

    with _preserve_legacy_rng_state():
        _seed(seed)                                # sampler RNG (Numba's or NumPy's)

        tau2 = np.full(k, h2 / k)
        if lam is None:                            # finite and > 0 as h2 > 0
            lam = _finite_control("lam", np.sqrt(2.0 * k / h2))

        beta = np.zeros(k)
        post_sum = np.zeros(k)
        if is_lowrank:
            U = np.ascontiguousarray(corr.U, dtype=np.float32)
            residual_diag = np.ascontiguousarray(
                corr.residual_diag, dtype=np.float32)
            s = np.zeros(U.shape[1], dtype=np.float64)     # s = U^T beta
        else:
            Rb = np.zeros(k, dtype=np.float64)             # Rb = R @ beta
        for it in range(burn_in + num_iter):
            accumulate = it >= burn_in
            if is_lowrank:
                tau_total = _laplace_sweep_lowrank(
                    U, residual_diag, beta_hat, beta, s, n, tau2, lam, post_sum,
                    accumulate)
            else:
                tau_total = _laplace_sweep(corr, beta_hat, beta, Rb, n, tau2,
                                           lam, post_sum, accumulate, ld_scale,
                                           row_spans)
            if sample_lambda and tau_total > 1e-12:
                # Park & Casella's EM update lambda^2 = 2k / sum E[tau_j^2],
                # plugged in with the current draws: deterministic given tau2,
                # with no hyperprior on lambda.
                lam = float(np.sqrt(2.0 * k / tau_total))
    out = post_sum / num_iter
    return _validate_fitted_effects(
        corr, out, "ldpred3_laplace",
        _variances_out=_by_blocks if corr is corr_in else None)
