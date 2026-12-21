"""Numeric core of the LDpred3 samplers (JIT-compiled when Numba is available).

The point-normal Gibbs kernels, the per-representation single-sweep kernels and
the block drivers behind :mod:`ldpred3.ldpred3`. They take only plain numeric /
array arguments so they compile under ``numba.njit``. The model and its
numerical contracts are docs/algorithm.md sections 2 and 5. Private.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
from functools import partial
import heapq
import math
from pathlib import Path
import platform
import time as _time
import warnings

import numpy as np

from ._numba import (HAVE_NUMBA, _get_thread_id, prange, FAST_MATH,
                     _legacy_rng, _source_token, _jit_with_dependencies,
                     _int8_row_scratch, _thread_scratch, _widened_row, _env_switch_on,
                     _pinned_threads)
from ._common import _stable_postp, _warn_at_caller
from ._env import env_flag
from ._inf import ldpred3_inf
from .ld_repr import LowRankLD, _Q8, _d8_row_spans
from ._point_normal import _block_row_spans_jit, _dense_row_bounds_jit

# A helper edit, or a math-policy switch, must invalidate every embedded
# transition up to the block dispatcher, including unchanged cached callers.
_KERNEL_SOURCE_TOKEN = _source_token(
    __file__, Path(__file__).with_name("_common.py"),
    Path(__file__).with_name("_numba.py"), Path(__file__).with_name("ld_repr.py"),
    Path(__file__).with_name("_point_normal.py"))
_jit = partial(_jit_with_dependencies, token=_KERNEL_SOURCE_TOKEN, nogil=False)
_jit_nogil = partial(_jit_with_dependencies, token=_KERNEL_SOURCE_TOKEN)
_jit_fastmath_nogil = partial(_jit_with_dependencies, token=_KERNEL_SOURCE_TOKEN, fastmath=True)
_jit_parallel = partial(_jit_with_dependencies, token=_KERNEL_SOURCE_TOKEN, parallel=True)

# Shared message used by inference to drop one runaway chain without failing
# the complete multi-chain fit.
_DIVERGED_MSG = "LDpred3 Gibbs chain diverged"
_LDPRED2_MIN_H2 = 1e-3


class _LegacyBetaError(FloatingPointError):
    """Format the compiled kernel's numeric arguments back in Python."""

    def __str__(self):
        p, a, b, k = self.args
        reason = ("underflowed to zero" if p == 0 else
                  "rounded to one" if p == 1 else "was non-finite")
        return (f"legacy Beta draw for p {reason} in float64 with "
                f"p_prior=({a:g}, {b:g}) and causal count K={k}.")


def _check_legacy_p(p, a, b, k):
    # Reject at the draw. Dropping this chain at the next sweep selects on p.
    if not 0.0 < p < 1.0:
        raise _LegacyBetaError(p, a, b, k)


_check_legacy_p_jit = _jit(_check_legacy_p)


class UnderdispersedZWarning(UserWarning):
    """ldpred2-mle saw a low mean chi^2 at the fitting sample sizes."""


# True while a caller that has already issued the under-dispersion warning for
# its input runs the chains. ldpred3_auto_infer starts chains on worker
# threads, where each chain would warn again and be attributed to
# concurrent/futures/thread.py rather than to the user's call.
_UNDERDISPERSION_REPORTED = contextvars.ContextVar(
    "ldpred3_underdispersion_reported", default=False)


def _ldpred2_mle_norm_limit(beta_hat, n):
    """Return the effect-norm limit, mean χ², warning flag and floor flag.

    Below mean χ² of one, null draws can exceed bigsnpr's 2∑β̂², so
    floor it at its null expectation 2∑(1/N). The warning alone uses
    the independent-variant variance 2/m. Under LD this becomes
    2∑rᵢⱼ²/m², so the warning can be miscalibrated.
    """
    m = beta_hat.shape[0]
    limit = original = 2.0 * float(beta_hat @ beta_hat)
    mean_chi2 = float(np.mean(n * beta_hat * beta_hat)) if m else 1.0
    if mean_chi2 < 1.0:
        limit = max(limit, 2.0 * float(np.sum(1.0 / n)))
    warn = bool(m) and mean_chi2 < 1.0 - 3.0 * math.sqrt(2.0 / m)
    return limit, mean_chi2, warn, limit > original


def _warn_underdispersed(mean_chi2, floored, input_chi2=None):
    if input_chi2 is None:
        detail = (f"z is under-dispersed (mean chi^2 = {mean_chi2:.3g} < 1). "
                  "Check summary-statistic scaling and N.")
    else:
        detail = (f"after finite-reference adjustment, fitting mean chi^2 = "
                  f"{mean_chi2:.3g} < 1 (input GWAS mean chi^2 = {input_chi2:.3g}). "
                  "The guard uses the adjusted N.")
    action = ("raised to its null expectation 2*sum(1/N)" if floored
              else "unchanged at 2*sum(beta_hat^2)")
    _warn_at_caller(
        f"auto_update='ldpred2-mle': {detail} The LDpred2 effect-norm limit is {action}.",
        UnderdispersedZWarning,
    )


def _report_underdispersion(beta_hat, n, n_input=None):
    """Issue the under-dispersion warning for one input, from this thread.

    Pair with :func:`_underdispersion_reported` around the chains so they do
    not warn again.
    """
    _, mean_chi2, warn, floored = _ldpred2_mle_norm_limit(
        np.asarray(beta_hat, dtype=np.float64), np.asarray(n, dtype=np.float64))
    if warn:
        input_chi2 = (None if n_input is None else
                      float(np.mean(n_input * beta_hat * beta_hat)))
        _warn_underdispersed(mean_chi2, floored, input_chi2)


@contextlib.contextmanager
def _underdispersion_reported():
    """Silence the per-chain under-dispersion warning inside this block."""
    token = _UNDERDISPERSION_REPORTED.set(True)
    try:
        yield
    finally:
        _UNDERDISPERSION_REPORTED.reset(token)


# What a degenerate conditional raises inside a sweep kernel.
_ARITHMETIC_ERRORS = (FloatingPointError, ZeroDivisionError, OverflowError)


def _effect_diverged(curr_beta):
    """True when a sampled effect is non-finite or ``|beta_j| > 1e3``."""
    lim = 1e3
    for j in range(curr_beta.shape[0]):
        v = curr_beta[j]
        if v != v:                                  # NaN
            return True
        if v > lim or v < -lim:
            return True
    return False


_effect_diverged = _jit_nogil(_effect_diverged)


def _screened_sum_squares(x):
    """Divergence and ``x @ x`` in one strict pass, without calling BLAS.

    Sampler loops run in inference's chain threads, where a BLAS ``ddot``
    wakes the BLAS pool from every chain on every sweep; a multithreaded
    OpenBLAS then oversubscribes the Numba sweeps (1.7-1.9x slower multi-chain
    inference, 4 chains on 3 cores).
    """
    total = 0.0
    for j in range(x.shape[0]):
        v = x[j]
        if v != v or v > 1e3 or v < -1e3:
            return True, np.nan
        total += v * v
    return False, total


_screened_sum_squares = _jit_nogil(_screened_sum_squares)


def _strict_dot(x, y):
    """``x @ y`` without calling BLAS, for :func:`_screened_sum_squares`'s reason.

    Eight running sums combined in a fixed order, in strict arithmetic, so the
    value is the same with and without Numba and under any BLAS build. It
    differs from ``np.dot`` in the last bits only.
    """
    m = x.shape[0]
    stop = m - m % 8
    s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
    for j in range(0, stop, 8):
        s0 += x[j] * y[j]
        s1 += x[j + 1] * y[j + 1]
        s2 += x[j + 2] * y[j + 2]
        s3 += x[j + 3] * y[j + 3]
        s4 += x[j + 4] * y[j + 4]
        s5 += x[j + 5] * y[j + 5]
        s6 += x[j + 6] * y[j + 6]
        s7 += x[j + 7] * y[j + 7]
    for j in range(stop, m):
        s0 += x[j] * y[j]
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))


_strict_dot = _jit_nogil(_strict_dot)


def _diverged_effect_error():
    """The ``FloatingPointError`` for a runaway standardized effect."""
    return FloatingPointError(
        _DIVERGED_MSG + ": a standardized effect exceeded 1e3")


def _degenerate_conditional_error():
    """The ``FloatingPointError`` for an overflowed or underflowed conditional."""
    return FloatingPointError(
        _DIVERGED_MSG
        + ": degenerate normal conditional (numeric overflow/underflow)")


def _count_diverged(curr_beta):
    """How many effects :func:`_effect_diverged` would flag; parallel, strict."""
    bad = 0
    for j in prange(curr_beta.shape[0]):
        v = curr_beta[j]
        if v != v or v > 1e3 or v < -1e3:
            bad += 1
    return bad


# Strict (no fast math), so the NaN test stands. An integer count is
# order-free, so the verdict is the serial scan's at any thread count.
_count_diverged_par_jit = _jit_parallel(_count_diverged)


def _abort_if_diverged(curr_beta, parallel=False):
    """Raise ``FloatingPointError`` for runaway standardized effects.

    ``parallel`` (a pinned multi-thread block sweep) splits the O(m) scan
    over the pinned threads: serially it was 6-7% of a four-thread D8 sweep.
    """
    if parallel and HAVE_NUMBA:
        if _count_diverged_par_jit(curr_beta) > 0:
            raise _diverged_effect_error()
    elif _effect_diverged(curr_beta):
        raise _diverged_effect_error()


def _gibbs_kernel(corr, beta_hat, n, h2, p, burn_in, num_iter, sparse,
                  estimate_hyper, h2_min, h2_max, seed, init_beta, tol,
                  check_every, allow_jump_sign, prior_w, slab_w):
    """Dense point-normal Gibbs kernel (single-block grid / legacy auto).

    Maintains ``Rb = R @ curr_beta`` by rank-1 updates, rebuilt every 100
    sweeps to bound drift. Legacy ``np.random`` draws (not the counter
    stream); compiled and Python paths agree to tolerance, not bitwise.
    ``init_beta`` warm-starts; ``tol > 0`` enables adaptive stopping.
    Returns ``(avg_beta, h2_path, p_path, count)``.
    """
    rng = _legacy_rng(seed)
    m = beta_hat.shape[0]

    # Constant N with a uniform slab hoists the posterior scalars once per sweep,
    # and a uniform prior_w makes the prior log-odds a scalar; otherwise the exact
    # per-SNP path runs.
    n_const = m > 0 and n.min() == n.max()
    n0 = n[0] if m > 0 else 0.0
    slab0 = slab_w[0] if m > 0 else 1.0
    pw0 = prior_w[0] if m > 0 else 1.0
    slab_uniform = m > 0 and np.all(slab_w == slab0)
    prior_uniform = m > 0 and np.all(prior_w == pw0)
    fast = n_const and slab_uniform
    log_prior_odds_v = np.zeros(1)               # placeholder when prior is uniform

    curr_beta = init_beta.copy()                 # warm start (zeros = cold start)
    avg_beta = np.zeros(m)
    # Rb = R @ curr_beta by rank-1 updates, built by the resync at it == 0.
    Rb = np.zeros(m)
    prev_mean = (np.zeros(m) if tol > 0.0 else np.empty(0))

    h2_path = np.empty(num_iter)
    p_path = np.empty(num_iter)
    n_iter_total = burn_in + num_iter
    count = 0
    if _effect_diverged(curr_beta):
        raise ValueError("LDpred3 Gibbs chain diverged")

    for it in range(n_iter_total):
        # ``slab_w`` scales the slab per SNP (MAF prior); ``prior_w`` re-weights
        # inclusion, p_j = p * prior_w[j].
        c1 = h2 / (m * p)
        if prior_uniform:
            pj0 = min(max(p * pw0, 1e-9), 1.0 - 1e-9)
            lpo_scalar = np.log1p(-pj0) - np.log(pj0)
        else:
            # Only legacy auto changes p between sweeps.
            if it == 0 or estimate_hyper:
                pj = np.minimum(np.maximum(p * prior_w, 1e-9), 1.0 - 1e-9)
                log_prior_odds_v = np.log1p(-pj) - np.log(pj)
            lpo_scalar = 0.0
        pv0, psd0, half0, npv0 = _pn_const_scalars(fast, n0, c1 * slab0)
        nb_causal = 0
        # Burn-in and sparse sweeps never read the conditional mean, so a
        # certainly-null variant may skip the exp (_certainly_null).
        screen = fast and (it < burn_in or sparse)

        # Resync every 100 sweeps to bound floating-point drift.
        if it % 100 == 0:
            Rb[:] = 0.0
            for k in range(m):
                bk = curr_beta[k]
                if bk != 0.0:
                    ck = corr[k]
                    for i in range(m):
                        Rb[i] += ck[i] * bk

        unif = rng.random(m)
        gauss = rng.standard_normal(m)

        for j in range(m):
            old = curr_beta[j]
            # Rb[j] includes this SNP's own term (corr[j, j] == 1).
            res_beta_j = beta_hat[j] - Rb[j] + old
            # ``fast`` passes the hoisted scalars (bit-identical arithmetic).
            lpo_j = lpo_scalar if prior_uniform else log_prior_odds_v[j]
            if screen and _certainly_null(res_beta_j, unif[j], npv0, pv0,
                                          half0, lpo_j):
                new, pm, dc = 0.0, 0.0, 0
            elif fast:
                new, pm, dc, _ = _pn_step(res_beta_j, old, n[j], c1 * slab0, True,
                                       pv0, psd0, half0, npv0, lpo_j,
                                       unif[j], gauss[j], sparse, allow_jump_sign)
            else:
                new, pm, dc, _ = _pn_step(res_beta_j, old, n[j], c1 * slab_w[j], False,
                                       0.0, 0.0, 0.0, 0.0, lpo_j,
                                       unif[j], gauss[j], sparse, allow_jump_sign)
            if it >= burn_in and not sparse:
                avg_beta[j] += pm
            nb_causal += dc

            delta = new - old
            if delta != 0.0:
                # Rank-1 update over a float32 row: the bandwidth-bound hot path.
                cj = corr[j]
                for i in range(m):
                    Rb[i] += cj[i] * delta
                curr_beta[j] = new

        if _effect_diverged(curr_beta):
            raise ValueError("LDpred3 Gibbs chain diverged")

        if estimate_hyper:
            # p: genuine Gibbs draw from its Beta full-conditional given the count.
            # This is the LDpred2 2020 form Beta(1 + Mc, 1 + M - Mc), unclamped.
            # NOTE (fidelity): current bigsnpr / the 2023 LDpred2-auto paper instead
            # temper the counts by the mean LD score and clamp p to [1e-5, 1]; that
            # form is auto_update="ldpred2-mle" (AutoUpdater.update:
            # Beta(1 + Mc/l_bar, 1 + (M - Mc)/l_bar)). This legacy kernel keeps the
            # 2020 form deliberately; the difference is documented, not a bug.
            p = rng.beta(1.0 + nb_causal, 1.0 + m - nb_causal)
            _check_legacy_p_jit(p, 1.0, 1.0, nb_causal)
            # h2: empirical-Bayes plug-in (realized genetic variance beta^T R beta,
            # reusing the maintained Rb), also reused as the prior slab scale -- not
            # a conditional draw. See _bt_R_b_clamped.
            h2 = _bt_R_b_clamped(curr_beta, Rb, m, h2_min, h2_max)

        if it >= burn_in:
            # Dense conditional means were accumulated in the coordinate loop.
            # The sparse variant instead retains the hard-thresholded draw.
            if sparse:
                avg_beta += curr_beta
            h2_path[count] = h2
            p_path[count] = p
            count += 1

            # Adaptive stopping: relative RMS change of the running mean.
            if tol > 0.0 and count % check_every == 0:
                # (updates prev_mean every checkpoint; only breaks after the first)
                conv = _rms_converged(avg_beta, prev_mean, count, m, tol)
                if count > check_every and conv:
                    break

    if count == 0:
        count = 1
    avg_beta /= count
    return avg_beta, h2_path[:count], p_path[:count], count


# nogil, so per-block ``inf``/``grid``/``auto`` fits can run from a thread pool;
# it does not change the nopython codegen (the goldens pin the bits).
_gibbs_kernel_jit = _jit_nogil(_gibbs_kernel)


def _gibbs_kernel_sample(corr, beta_hat, n, h2, p, burn_in, num_iter,
                         h2_min, h2_max, seed, sample_every, allow_jump_sign,
                         p_a, p_b, slab_w, loghet, estimate_alpha, alpha0,
                         retain_samples=True, alpha_skips=None):
    """Auto Gibbs kernel that also retains thinned *sampled* effect vectors.

    A trimmed copy of :func:`_gibbs_kernel` (dense, ``estimate_hyper`` always on,
    no sparse / warm-start / adaptive-stop branches) that, in addition to the
    Rao-Blackwellized posterior mean and the ``h2``/``p`` paths, stores the
    sampled ``curr_beta`` every ``sample_every`` post-burn-in sweeps. Those
    samples drive the LDpred2-auto predictive-r2 estimator (Privé et al. 2023).

    Returns ``(avg_beta, h2_path, p_path, beta_samples, alpha_path)`` where
    the paths cover every sweep (burn-in then sampling). Estimates still
    average only post-burn-in.
    """
    rng = _legacy_rng(seed)
    m = beta_hat.shape[0]
    # Constant N (the usual scalar-N inference case) lets the
    # posterior scalars be computed once a sweep instead of per SNP.
    n_const = m > 0 and n.min() == n.max()
    n0 = n[0] if m > 0 else 0.0
    curr_beta = np.zeros(m)
    avg_beta = np.zeros(m)
    Rb = np.zeros(m)

    n_iter_total = burn_in + num_iter
    h2_path = np.empty(n_iter_total)
    p_path = np.empty(n_iter_total)
    max_saved = ((num_iter + sample_every - 1) // sample_every
                 if retain_samples else 0)
    # Samples feed diagnostics only: float32, as in the streamed sampler, halves
    # the buffer and its scratch file; chain state and estimates stay float64.
    beta_samples = np.empty((max_saved, m), dtype=np.float32)
    count = 0
    n_saved = 0
    # ``slab_w`` scales the causal slab per SNP (MAF prior; all-ones is flat). As
    # in _gibbs_kernel the constant-N fast path also needs a uniform slab, since
    # its scalars fold c1 in. Estimating the exponent (bigsnpr's use_MLE)
    # rebuilds the weights each sweep, so work on a private copy and re-derive
    # the uniform-slab shortcut inside the loop.
    alpha_cur = float(alpha0)
    alpha_path = np.empty(n_iter_total)
    alpha_weights = np.empty(m if estimate_alpha else 0)
    # Per-sweep alpha-refit scratch, allocated once: the causal gather
    # reuses it instead of masking/allocating three arrays every sweep.
    alpha_b2 = np.empty(m if estimate_alpha else 0)
    alpha_lh = np.empty(m if estimate_alpha else 0)
    if estimate_alpha:
        slab_w = _slab_from_alpha(loghet, alpha_cur, alpha_weights)
    slab0 = slab_w[0] if m > 0 else 1.0
    slab_uniform = m > 0 and np.all(slab_w == slab0)
    fast = n_const and slab_uniform

    for it in range(n_iter_total):
        c1 = h2 / (m * p)
        if p < 1.0:
            log_prior_odds = np.log1p(-p) - np.log(p)
        else:
            log_prior_odds = -np.inf    # every variant causal; see _log_prior_odds
        pv0, psd0, half0, npv0 = _pn_const_scalars(fast, n0, c1 * slab0)
        nb_causal = 0
        acc = it >= burn_in            # average effects only post burn-in

        if it % 100 == 0:
            Rb[:] = 0.0
            for k in range(m):
                bk = curr_beta[k]
                if bk != 0.0:
                    ck = corr[k]
                    for i in range(m):
                        Rb[i] += ck[i] * bk

        unif = rng.random(m)
        gauss = rng.standard_normal(m)

        for j in range(m):
            old = curr_beta[j]
            res_beta_j = beta_hat[j] - Rb[j] + old
            if (fast and not acc
                    and _certainly_null(res_beta_j, unif[j], npv0, pv0, half0,
                                        log_prior_odds)):
                # Burn-in never reads the conditional mean (_certainly_null).
                new, pm, dc = 0.0, 0.0, 0
            elif fast:
                new, pm, dc, _postp = _pn_step(
                    res_beta_j, old, n[j], c1 * slab0, True,
                    pv0, psd0, half0, npv0, log_prior_odds,
                    unif[j], gauss[j], False, allow_jump_sign)
            else:
                new, pm, dc, _postp = _pn_step(
                    res_beta_j, old, n[j], c1 * slab_w[j], False,
                    0.0, 0.0, 0.0, 0.0, log_prior_odds,
                    unif[j], gauss[j], False, allow_jump_sign)
            nb_causal += dc
            if acc:
                avg_beta[j] += pm
            delta = new - old
            if delta != 0.0:
                cj = corr[j]
                for i in range(m):
                    Rb[i] += cj[i] * delta
                curr_beta[j] = new

        if _effect_diverged(curr_beta):
            raise ValueError("LDpred3 Gibbs chain diverged")

        p = rng.beta(p_a + nb_causal, p_b + (m - nb_causal))
        _check_legacy_p_jit(p, p_a, p_b, nb_causal)
        h2 = _bt_R_b_clamped(curr_beta, Rb, m, h2_min, h2_max)

        if estimate_alpha:
            mc = _gather_causal_sq(curr_beta, loghet, alpha_b2, alpha_lh)
            new_alpha = _mle_alpha(alpha_b2[:mc], alpha_lh[:mc],
                                   _ALPHA_MLE_LO, _ALPHA_MLE_HI, alpha_cur,
                                   alpha_skips if acc else None)
            if new_alpha != alpha_cur:
                alpha_cur = new_alpha
                _slab_from_alpha(loghet, alpha_cur, alpha_weights)
                slab0 = slab_w[0] if m > 0 else 1.0
                slab_uniform = m > 0 and np.all(slab_w == slab0)
                fast = n_const and slab_uniform
        alpha_path[it] = alpha_cur
        h2_path[it] = h2
        p_path[it] = p
        if it >= burn_in:
            if retain_samples and count % sample_every == 0:
                for i in range(m):
                    beta_samples[n_saved, i] = curr_beta[i]
                n_saved += 1
            count += 1

    if count == 0:
        count = 1
    avg_beta /= count
    return avg_beta, h2_path, p_path, beta_samples[:n_saved], alpha_path


# Dense inference chains run concurrently in threads
# (infer._infer_threads_available). Releasing the GIL lets those workers
# share read-only LD; each call seeds Numba's thread-local RNG.
_gibbs_kernel_sample_jit = _jit_nogil(_gibbs_kernel_sample)


def _active_nogil_dispatcher(func):
    """Whether ``func`` is a compiled nogil dispatcher; ``NUMBA_DISABLE_JIT=1`` keeps ``HAVE_NUMBA`` true but returns plain functions."""
    options = getattr(func, "targetoptions", None)
    return bool(HAVE_NUMBA and options and options.get("nogil") is True)


#: Full-square int8 blocks held consecutively in one flat payload: a private,
#: zero-copy descriptor built only by :func:`_flat_d8_from_blocks`.
_FlatDenseBlocks = collections.namedtuple(
    "_FlatDenseBlocks", "payload block_offsets snp_offsets sizes m scale")


def _array_storage_root(array):
    """Return the deepest contiguous ndarray owner/view behind ``array``."""
    root = np.asarray(array)
    while isinstance(getattr(root, "base", None), np.ndarray):
        parent = root.base
        if (parent.dtype != root.dtype or not parent.flags.c_contiguous):
            break
        root = parent
    return root


def _flat_d8_from_blocks(blocks):
    """Return a zero-copy flat descriptor when D8 blocks share one payload.

    The mmap cache stores all homogeneous D8 blocks consecutively in one int8
    sidecar.  Its returned 2-D blocks are disjoint views, for which
    ``np.shares_memory(block_i, block_j)`` is correctly false; the common base
    allocation and pointer offsets, rather than pairwise overlap, establish the
    flat-layout contract.  Separately allocated blocks return ``None`` and take
    the zero-copy typed-list path.
    """
    ordered = sorted(blocks, key=lambda bi: int(np.asarray(bi[1])[0]))
    if not ordered:
        return None
    arrays = []
    sizes = []
    starts = []
    roots = []
    expected_start = 0
    for block, idx in ordered:
        arr = np.asarray(block)
        idx = np.asarray(idx)
        k = int(idx.size)
        if (arr.dtype != np.int8 or arr.shape != (k, k)
                or not arr.flags.c_contiguous or k == 0
                or not np.array_equal(idx, np.arange(expected_start,
                                                      expected_start + k))):
            return None
        arrays.append(arr)
        sizes.append(k)
        starts.append(expected_start)
        roots.append(_array_storage_root(arr))
        expected_start += k
    root = roots[0]
    if (not root.flags.c_contiguous or root.dtype != np.int8
            or any(other is not root for other in roots[1:])):
        return None

    root_flat = root.reshape(-1)
    root_ptr = int(root_flat.__array_interface__["data"][0])
    first_ptr = int(arrays[0].__array_interface__["data"][0])
    itemsize = int(root.dtype.itemsize)
    delta = first_ptr - root_ptr
    if delta < 0 or delta % itemsize:
        return None
    root_start = delta // itemsize
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    block_offsets = np.zeros(sizes_arr.size, dtype=np.int64)
    if sizes_arr.size > 1:
        np.cumsum(sizes_arr[:-1] * sizes_arr[:-1], out=block_offsets[1:])
    total = int(np.sum(sizes_arr * sizes_arr, dtype=np.int64))
    if root_start + total > root_flat.size:
        return None
    for arr, off in zip(arrays, block_offsets):
        expected_ptr = first_ptr + int(off) * itemsize
        if int(arr.__array_interface__["data"][0]) != expected_ptr:
            return None

    # A read-only view protects the sampler contract without changing the mmap
    # or caller-owned allocation's writeability.
    payload = root_flat[root_start:root_start + total].view()
    payload.setflags(write=False)
    return _FlatDenseBlocks(
        payload, block_offsets, np.asarray(starts, dtype=np.int64), sizes_arr,
        expected_start, 1.0 / _Q8)


# Counter-based per-variant draws: defined in _common (funct's shared sweeps
# draw from them too, without importing this module); docs/algorithm.md
# section 5, "Random streams".
from ._common import _sweep_rng_key, _new_stream_key, _ctr_sweep_key, _ctr_uniform, _ctr_normal


def _pn_step(res, old, nj, c1, n_const, pv0, psd0, half0, npv0,
             lpo, u, g, sparse, allow_jump_sign, gkey=0, gj=-1):
    """Per-SNP point-normal update shared by every Gibbs sweep kernel.

    Returns ``(new, pm_rb, dc, postp)`` for residual ``res`` and current
    effect ``old``; see docs/algorithm.md Equation (6). ``pm_rb`` is formed
    before the sparse/sign rules, which alter only ``new``/``dc``.
    ``n_const`` selects precomputed constant-N scalars. With
    ``allow_jump_sign=False`` a sign-flipping proposal is zeroed.
    ``gj >= 0`` draws the normal lazily from the counter stream.
    """
    if n_const:
        pv = pv0
        psd = psd0
        half = half0
        post_mean = npv0 * res
    else:
        nc1 = nj * c1
        pv = c1 / (nc1 + 1.0)
        psd = np.sqrt(pv)
        half = 0.5 * np.log1p(nc1)
        post_mean = nj * pv * res
    log_odds = lpo + half - 0.5 * post_mean * post_mean / pv
    postp = _stable_postp(log_odds)
    pm_rb = postp * post_mean

    # NOTE (fidelity): the sparse estimator zeros effects with postp < 0.5 (a
    # majority-vote threshold). bigsnpr's `sparse` option zeros with post_p < p
    # (the causal fraction) instead -- a different, generally sparser estimator.
    # ldpred3 uses the 0.5 rule deliberately; the difference is documented.
    if sparse and postp < 0.5:
        new = 0.0
        dc = 0
    elif u < postp:
        if gj >= 0:
            g = _ctr_normal(gkey, gj)
        new = post_mean + g * psd
        dc = 1
    else:
        new = 0.0
        dc = 0

    # Forbid a within-step sign flip (a major source of divergence on noisy /
    # ill-conditioned LD); a flipped proposal is zeroed (and uncounted).
    if (not allow_jump_sign and old != 0.0 and new != 0.0
            and (new > 0.0) != (old > 0.0)):
        new = 0.0
        dc = 0
    return new, pm_rb, dc, postp


_pn_step = _jit(_pn_step)


#: ``2.0 ** -k`` for ``k = 0..1022``: the exponent-only upper bounds that
#: :func:`_certainly_null` compares a uniform against.
_POW2_NEG = np.ldexp(1.0, -np.arange(1023))


def _certainly_null(res, u, npv0, pv0, half0, lpo):
    """Skip the conditional only when the draw is certainly zero and no mean is needed.

    For log odds L > 2 and t = L log₂(e), postp < exp(-L) = 2**(-t).
    The threshold 2**(1-floor(t)) leaves at least a factor of two for
    rounding. False is inconclusive. Keep the same division by pv0 as
    _pn_step, including its error at zero.
    """
    post_mean = npv0 * res
    log_odds = lpo + half0 - 0.5 * post_mean * post_mean / pv0
    if not (log_odds > 2.0):
        return False
    t = log_odds * 1.4426950408889634
    # Clamp before the integer conversion: 2**-1022 already bounds exp(-L)
    # from t >= 1023 (including L = +inf), and int64(inf) is undefined.
    if t >= 1023.0:
        return u >= _POW2_NEG[1022]
    return u >= _POW2_NEG[np.int64(t) - 1]


_certainly_null = _jit(_certainly_null)


#: Bounds on an estimated MAF exponent, matching bigsnpr's `use_MLE` range:
#: wide enough for every published estimate (docs/algorithm.md, "MAF-dependent
#: variance"), narrow enough that the slab weights stay well conditioned at
#: HapMap3 frequencies.
_ALPHA_MLE_LO = -1.5
_ALPHA_MLE_HI = 0.5


@_jit
def _flat_loghet(low, high):
    # Complementary allele frequencies can differ by a few ulps after log(2f(1-f)).
    return high - low <= 32 * np.finfo(np.float64).eps * max(1., abs(low), abs(high))


def _mle_alpha(b2, loghet, lo, hi, alpha0, skipped=None):
    """Profile-likelihood MLE of the MAF exponent from the causal effects.

    With ``beta_j ~ N(0, s2 * het_j**(1+alpha))`` over the causal set C, the
    scale ``s2`` profiles out as ``mean_C[beta^2 het^-(1+alpha)]``, leaving

        l(alpha) = -(Mc/2) log mean_C[b2 * exp(-(1+alpha) loghet)]
                   - ((1+alpha)/2) sum_C loghet

    which depends on the *shape* of the frequency spectrum only -- the same
    quantity bigsnpr maximises each sweep under ``use_MLE=TRUE``. ``loghet`` is
    passed already centred: shifting it by a constant cancels exactly between
    the two terms, and centring keeps ``exp`` far from overflow.

    A golden-section search on a unimodal profile; ``alpha0`` is returned
    unchanged when the scale or slope is unidentified. With constant
    heterozygosity the two alpha terms cancel, even for many causal variants.
    """
    mc = b2.shape[0]
    total = 0.0
    low, high = np.inf, -np.inf
    for i in range(mc):
        total += b2[i]
        low, high = min(low, loghet[i]), max(high, loghet[i])
    if not (total > 0.0) or _flat_loghet(low, high):
        if skipped is not None:
            skipped[0] += 1
        return alpha0

    # The profile's linear term does not depend on alpha; sum it once here
    # instead of on every golden-section evaluation (same index order, so
    # the value is bit-identical).
    lin = 0.0
    for i in range(mc):
        lin += loghet[i]
    inv_phi = 0.6180339887498949
    a, b = lo, hi
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = _alpha_profile_ll(c, b2, loghet, mc, lin)
    fd = _alpha_profile_ll(d, b2, loghet, mc, lin)
    for _ in range(60):
        if b - a < 1e-4:
            break
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _alpha_profile_ll(c, b2, loghet, mc, lin)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _alpha_profile_ll(d, b2, loghet, mc, lin)
    best = 0.5 * (a + b)
    if not np.isfinite(_alpha_profile_ll(best, b2, loghet, mc, lin)):
        return alpha0
    return best


def _alpha_profile_ll(alpha, b2, loghet, mc, lin):
    """Profile log-likelihood of ``alpha``, up to an additive constant.

    ``lin`` is ``sum(loghet)``, precomputed by the caller: it does not
    depend on ``alpha``.
    """
    acc = 0.0
    for i in range(mc):
        acc += b2[i] * np.exp(-(1.0 + alpha) * loghet[i])
    mean = acc / mc
    if not (mean > 0.0) or not np.isfinite(mean):
        return -np.inf
    return -(0.5 * mc) * np.log(mean) - 0.5 * (1.0 + alpha) * lin


_alpha_profile_ll = _jit(_alpha_profile_ll)
_mle_alpha = _jit(_mle_alpha)


def _slab_from_alpha(loghet, alpha, out):
    """Fill ``out`` with mean-one ``exp((1+alpha)*loghet)`` weights.

    ``loghet`` is the centred log heterozygosity, so the exponent stays near
    zero and the normalisation is numerically quiet. Equivalent to
    :func:`ldpred3.maf_slab_weights` on the uncentred frequencies -- a constant
    shift in ``loghet`` is absorbed by the mean-one normalisation.
    """
    m = out.shape[0]
    total = 0.0
    for i in range(m):
        w = np.exp((1.0 + alpha) * loghet[i])
        out[i] = w
        total += w
    if total > 0.0:
        mean = total / m
        for i in range(m):
            out[i] = out[i] / mean
    return out


_slab_from_alpha = _jit(_slab_from_alpha)


def _gather_causal_sq(beta, loghet, b2_out, lh_out):
    """Fill the scratch with ``beta_j**2`` and ``loghet_j`` over causal ``j``.

    Returns the causal count. Index order matches boolean-mask gathering,
    so the gathered values are bit-identical to ``beta[beta != 0]**2``.
    """
    mc = 0
    for i in range(beta.shape[0]):
        bi = beta[i]
        if bi != 0.0:
            b2_out[mc] = bi * bi
            lh_out[mc] = loghet[i]
            mc += 1
    return mc


_gather_causal_sq = _jit(_gather_causal_sq)


def _pn_const_scalars(n_const, n0, c1):
    """Precompute the constant-N posterior scalars (pv, sd, half-log, n·pv)."""
    if n_const:
        nc1 = n0 * c1
        pv0 = c1 / (nc1 + 1.0)
        return pv0, np.sqrt(pv0), 0.5 * np.log1p(nc1), n0 * pv0
    return 0.0, 0.0, 0.0, 0.0


_pn_const_scalars = _jit(_pn_const_scalars)


def _bt_R_b_clamped(curr_beta, Rb, m, h2_min, h2_max):
    """h2 = beta^T R beta (from the maintained Rb, no extra matvec), clamped to
    ``[h2_min, h2_max]``. The per-sweep heritability update shared by every
    ``estimate_hyper`` kernel. This is the realized genetic variance of the current
    effects -- an empirical-Bayes / plug-in update reused as the prior slab scale
    ``h2/(m*p)``, *not* a conditional draw from a heritability posterior (see
    ``auto_update="independent-gibbs"`` for an independent slab-variance draw)."""
    h2 = 0.0
    for i in range(m):
        h2 += curr_beta[i] * Rb[i]
    if h2 < h2_min:
        h2 = h2_min
    elif h2 > h2_max:
        h2 = h2_max
    return h2


_bt_R_b_clamped = _jit(_bt_R_b_clamped)


def _rms_converged(avg_beta, prev_mean, count, m, tol):
    """Adaptive-stopping test: relative RMS change of the running posterior mean.

    Compares ``avg_beta / count`` to the previous snapshot ``prev_mean`` (updated
    in place), returning ``True`` when ``sum(delta^2) <= tol^2 * sum(mean^2)``.
    Shared by the full-chain kernels' convergence check."""
    num = 0.0
    den = 0.0
    for i in range(m):
        cm = avg_beta[i] / count
        d = cm - prev_mean[i]
        num += d * d
        den += cm * cm
        prev_mean[i] = cm
    return num <= tol * tol * den


_rms_converged = _jit(_rms_converged)


def _gibbs_one_sweep(corr, beta_hat, n, curr_beta, Rb, post_means, rkey, j0,
                     c1, log_prior_odds, sparse, allow_jump_sign,
                     n_const, n0, resync, scale, slab_w, mean_mode=-1,
                     slab_uniform_hint=-1, row_scratch=None,
                     prior_odds=None, row_spans=None):
    """One point-normal Gibbs sweep over a single dense block, in place.

    Invariant: on entry ``Rb == R @ curr_beta`` unless ``resync`` rebuilds it
    (drivers resync every 100 sweeps). Residual
    ``res = beta_hat_j - Rb_j + beta_j``; update by :func:`_pn_step`; effect
    changes cost one rank-1 update. ``corr`` is float32 (``scale == 1``) or
    int8 (``scale == 1/127``); state stays float64. Returns
    ``(nb_causal, beta^T R beta)``. ``mean_mode`` -1/0/1 writes, skips, or
    accumulates conditional means. Draws use sweep key ``rkey`` and the
    global variant index (block start ``j0`` plus local offset).
    ``row_scratch`` widens int8 rows exactly (``False`` = direct update).
    """
    k = beta_hat.shape[0]
    row32 = _int8_row_scratch(corr, row_scratch)
    if resync:
        for li in range(k):
            Rb[li] = 0.0
        for lj in range(k):
            bj = curr_beta[lj]
            if bj != 0.0:
                lo, hi = _dense_row_bounds_jit(row_spans, lj, k, bj)
                cj = _widened_row(corr[lj] if row_spans is None else corr[lj, lo:hi], row32)
                target = Rb if row_spans is None else Rb[lo:hi]
                for li in range(target.size):
                    target[li] += cj[li] * scale * bj

    slab0 = slab_w[0] if k > 0 else 1.0
    slab_uniform = slab_uniform_hint != 0
    if slab_uniform_hint < 0:
        for i in range(1, k):
            if slab_w[i] != slab0:
                slab_uniform = False
                break
    n_const_use = n_const and slab_uniform
    c1_use = c1 * slab0 if slab_uniform else c1
    pv0, psd0, half0, npv0 = _pn_const_scalars(n_const_use, n0, c1_use)
    # N is often constant over runs of adjacent variants: reuse the conditional
    # scalars until N or the effective slab c1j changes (MAF weights can vary
    # within a constant-N run).
    last_n = n[0] if k else n0
    last_c1 = c1_use if slab_uniform else c1 * (slab_w[0] if k else 1.0)
    if not n_const_use and k:
        pv0, psd0, half0, npv0 = _pn_const_scalars(True, last_n, last_c1)
    nb_causal = 0
    for lj in range(k):
        old = curr_beta[lj]
        lpo = log_prior_odds if prior_odds is None else prior_odds[lj]
        res_beta_j = beta_hat[lj] - Rb[lj] + old
        c1j = c1_use if slab_uniform else c1 * slab_w[lj]
        if not n_const_use and (n[lj] != last_n or c1j != last_c1):
            last_n, last_c1 = n[lj], c1j
            pv0, psd0, half0, npv0 = _pn_const_scalars(True, last_n, last_c1)
        u = _ctr_uniform(rkey, j0 + lj)
        if mean_mode == 0 and _certainly_null(res_beta_j, u, npv0, pv0, half0, lpo):
            new, pm, dc = 0.0, 0.0, 0
        else:
            new, pm, dc, _ = _pn_step(res_beta_j, old, n[lj], c1j, True,
                                       pv0, psd0, half0, npv0, lpo, u, 0.0,
                                       sparse, allow_jump_sign, rkey, j0 + lj)
        if mean_mode < 0:
            post_means[lj] = pm
        elif mean_mode > 0:
            post_means[lj] += pm
        nb_causal += dc
        delta = new - old
        if delta != 0.0:
            lo, hi = _dense_row_bounds_jit(row_spans, lj, k, delta)
            cj = _widened_row(corr[lj] if row_spans is None else corr[lj, lo:hi], row32)
            target = Rb if row_spans is None else Rb[lo:hi]
            for li in range(target.size):
                target[li] += cj[li] * scale * delta
            curr_beta[lj] = new

    gv = 0.0
    for i in range(k):
        gv += curr_beta[i] * Rb[i]
    return nb_causal, gv


# Chains share read-only LD without the GIL. Inputs are finite at entry,
# and the divergence check still runs under strict arithmetic after each sweep.
_gibbs_one_sweep_jit = (
    _jit_fastmath_nogil if FAST_MATH else _jit_nogil)(_gibbs_one_sweep)


@_jit_nogil
def _fixed_d8_grid(corr, beta_hat, n, curr_beta, Rb, avg_beta, stream_key,
                   c1, log_prior_odds, sparse, allow_jump_sign, n_const, n0,
                   scale, slab_w, slab_uniform, row, prior_odds, spans, burn_in, num_iter):
    """Run one fixed grid cell without returning unused sweep totals to Python."""
    for it in range(burn_in + num_iter):
        _gibbs_one_sweep_jit(
            corr, beta_hat, n, curr_beta, Rb, avg_beta,
            _ctr_sweep_key(stream_key, np.uint64(it)), 0, c1, log_prior_odds,
            sparse, allow_jump_sign, n_const, n0, it % 100 == 0, scale, slab_w,
            1 if it >= burn_in and not sparse else 0, slab_uniform, row, prior_odds, spans)
        if _effect_diverged(curr_beta):
            return False
        if it >= burn_in and sparse:
            for j in range(curr_beta.size):
                avg_beta[j] += curr_beta[j]
    return True


def _block_schedule(order, bounds, n_blocks):
    """``(order, bounds)`` for a block driver; one block per bin by default.

    Bin ``t`` sweeps blocks ``order[bounds[t]:bounds[t + 1]]``. Without a
    schedule every block is its own bin in genomic order, a plain ``prange``
    over blocks.
    """
    if order is None:
        return (np.arange(n_blocks, dtype=np.int64),
                np.arange(n_blocks + 1, dtype=np.int64))
    return order, bounds


_block_schedule = _jit_nogil(_block_schedule)


def _d8_sweep_all(blocks, starts, sizes, beta_hat, n, curr_beta, Rb,
                  post_means, rkey, c1, log_prior_odds, sparse,
                  allow_jump_sign, n_const, n0, resync, scale,
                  nb_by_block, gv_by_block, slab_w, mean_mode=-1,
                  slab_uniform_flags=None,
                  row_scratch=None, row_stride=0, order=None, bounds=None,
                  block_spans=None):
    """Sweep independent dense LD blocks (D8, or D32 at ``scale=1``) without packing a second copy.

    The sweep key and global variant index determine each draw,
    independently of which thread sweeps the block.

    ``row_scratch`` holds one ``row_stride``-long float32 row per thread for
    the int8 row widening of :func:`_gibbs_one_sweep`; ``None`` lets each call
    allocate its own and ``False`` keeps the direct int8 update. ``order`` and
    ``bounds`` (see :func:`_block_schedule`, :func:`_balanced_bins`) set which
    blocks each ``prange`` iteration sweeps. Every block writes only its own
    slices and slot, so neither changes a result.
    """
    order, bounds = _block_schedule(order, bounds, len(blocks))
    for t in prange(bounds.shape[0] - 1):
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            start = starts[b]
            stop = start + sizes[b]
            sl = slice(start, stop)
            nb_by_block[b], gv_by_block[b] = _gibbs_one_sweep_jit(
                blocks[b], beta_hat[sl], n[sl], curr_beta[sl], Rb[sl],
                post_means[sl], rkey, start, c1, log_prior_odds,
                sparse, allow_jump_sign, n_const, n0, resync, scale, slab_w[sl],
                mean_mode, -1 if slab_uniform_flags is None else slab_uniform_flags[b],
                _thread_scratch(row_scratch, row_stride), None,
                _block_row_spans_jit(block_spans, b))


_d8_sweep_all_par_jit = _jit_parallel(_d8_sweep_all)
# Serial twin of the same source. Outside a parallel=True compilation
# ``numba.prange`` is ``range``, so this stays bit-identical while avoiding
# OpenMP startup for one-core fits.
_d8_sweep_all_jit = _jit_nogil(_d8_sweep_all)


def _dense_flat_sweep_all(payload, block_offsets, starts, sizes, beta_hat, n,
                          curr_beta, Rb, post_means, rkey, c1,
                          log_prior_odds, sparse, allow_jump_sign, n_const, n0,
                          resync, scale, nb_by_block, gv_by_block, slab_w,
                          mean_mode=-1, slab_uniform_flags=None,
                          row_scratch=None, row_stride=0,
                          order=None, bounds=None, block_spans=None):
    """Sweep full-square dense blocks held consecutively in one flat payload.

    This is the offset-based twin of :func:`_d8_sweep_all`.  It performs the
    same per-SNP arithmetic and writes per-block reductions into fixed slots, so
    the Python driver can combine them in genomic order.  The
    payload is int8 D8 with ``scale=1/127``; :func:`_flat_d8_from_blocks` is
    its only producer. ``row_scratch``,
    ``row_stride``, ``order`` and ``bounds`` are as in :func:`_d8_sweep_all`.
    """
    order, bounds = _block_schedule(order, bounds, sizes.shape[0])
    for t in prange(bounds.shape[0] - 1):
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            start = starts[b]
            stop = start + sizes[b]
            k = sizes[b]
            boff = block_offsets[b]
            # One 2-D view per block lets LLVM hoist the block base/stride as in
            # the typed-list kernel; recomputing ``boff + row*k + col`` per LD
            # entry is markedly slower.
            corr = payload[boff:boff + k * k].reshape((k, k))
            sl = slice(start, stop)
            nb_by_block[b], gv_by_block[b] = _gibbs_one_sweep_jit(
                corr, beta_hat[sl], n[sl], curr_beta[sl], Rb[sl],
                post_means[sl], rkey, start, c1, log_prior_odds,
                sparse, allow_jump_sign, n_const, n0, resync, scale, slab_w[sl],
                mean_mode, -1 if slab_uniform_flags is None else slab_uniform_flags[b],
                _thread_scratch(row_scratch, row_stride), None,
                _block_row_spans_jit(block_spans, b))


_dense_flat_sweep_all_par_jit = _jit_parallel(_dense_flat_sweep_all)
_dense_flat_sweep_all_jit = _jit_nogil(_dense_flat_sweep_all)


def _score32_scratch(buf, n):
    """The first ``n`` floats of ``buf``, or a private buffer if it is missing or short."""
    if buf is None:
        return np.empty(n, dtype=np.float32)
    if buf.shape[0] < n:
        return np.empty(n, dtype=np.float32)
    return buf[:n]


_score32_scratch = _jit_nogil(_score32_scratch)


def _gibbs_one_sweep_lowrank(U, beta_hat, n, curr_beta, s, post_means, rkey,
                             j0, c1, log_prior_odds, sparse, allow_jump_sign,
                             n_const, n0, resync, factor_scale, residual_diag,
                             slab_w, mean_mode=-1, slab_uniform_hint=-1,
                             dequant_row=None, f32_dot=False,
                             score32=None, prior_odds=None):
    """Low-rank counterpart of :func:`_gibbs_one_sweep`.

    With ``V = factor_scale * U``, ``R ~= V V^T + diag(d)`` and score
    ``s = V^T beta``: projections and updates are O(r) per SNP, and
    ``beta^T R beta = ||s||^2 + sum_j d_j beta_j^2``. Relies on
    ``||V_j||^2 + d_j == 1``; ``s`` must equal ``V^T curr_beta`` on entry
    unless ``resync`` rebuilds it. ``f32_dot`` forms the projection against a
    float32 score copy; state stays float64.
    """
    k = beta_hat.shape[0]
    r = U.shape[1]
    if resync:
        for c in range(r):
            s[c] = 0.0
        for j in range(k):
            bj = curr_beta[j]
            if bj != 0.0:
                fb = factor_scale * bj
                for c in range(r):
                    s[c] += U[j, c] * fb

    slab0 = slab_w[0] if k > 0 else 1.0
    slab_uniform = slab_uniform_hint != 0
    if slab_uniform_hint < 0:
        for i in range(1, k):
            if slab_w[i] != slab0:
                slab_uniform = False
                break
    n_const_use = n_const and slab_uniform
    c1_use = c1 * slab0 if slab_uniform else c1
    pv0, psd0, half0, npv0 = _pn_const_scalars(n_const_use, n0, c1_use)
    # Match the dense sweep's cache of adjacent (N, effective slab) pairs.
    last_n = n[0] if k else n0
    last_c1 = c1_use if slab_uniform else c1 * (slab_w[0] if k else 1.0)
    if not n_const_use and k:
        pv0, psd0, half0, npv0 = _pn_const_scalars(True, last_n, last_c1)
    # Rounded from the float64 score on entry and after every update, so the
    # copy never drifts from ``s``: each projection sees float32(s) exactly.
    n32 = r if f32_dot else 0
    s32 = _score32_scratch(score32, n32)
    for c in range(n32):
        s32[c] = s[c]
    nb_causal = 0
    for j in range(k):
        old = curr_beta[j]
        lpo = log_prior_odds if prior_odds is None else prior_odds[j]
        # Canonical single-accumulator reductions, deliberately: fastmath lets
        # LLVM reassociate and vectorise this shape. A manual unroll is a
        # pessimisation here.
        if f32_dot:
            # int8 straight into the float32 dot, which vectorises with twice the
            # accumulators of the widened-row dot (latency-bound at four).
            acc32 = np.float32(0.0)
            for c in range(r):
                acc32 += np.float32(U[j, c]) * s32[c]
            rbj = np.float64(acc32)
        else:
            if dequant_row is not None:
                for c in range(r):
                    dequant_row[c] = U[j, c]
            rbj = 0.0
            for c in range(r):
                ujc = U[j, c] if dequant_row is None else dequant_row[c]
                rbj += ujc * s[c]
        rbj = rbj * factor_scale
        rbj += residual_diag[j] * old
        res_beta_j = beta_hat[j] - rbj + old        # full R_jj = 1
        c1j = c1_use if slab_uniform else c1 * slab_w[j]
        if not n_const_use and (n[j] != last_n or c1j != last_c1):
            last_n, last_c1 = n[j], c1j
            pv0, psd0, half0, npv0 = _pn_const_scalars(True, last_n, last_c1)
        u = _ctr_uniform(rkey, j0 + j)
        if mean_mode == 0 and _certainly_null(res_beta_j, u, npv0, pv0, half0, lpo):
            new, pm, dc = 0.0, 0.0, 0
        else:
            new, pm, dc, _ = _pn_step(res_beta_j, old, n[j], c1j, True,
                                       pv0, psd0, half0, npv0, lpo, u, 0.0,
                                       sparse, allow_jump_sign, rkey, j0 + j)
        if mean_mode < 0:
            post_means[j] = pm
        elif mean_mode > 0:
            post_means[j] += pm
        nb_causal += dc
        delta = new - old
        if delta != 0.0:
            fd = factor_scale * delta
            if f32_dot:
                # Widen only changed rows, just before the float64 update: faster
                # than the int8-direct update, and exact.
                if dequant_row is not None:
                    for c in range(r):
                        dequant_row[c] = U[j, c]
                for c in range(r):
                    ujc = U[j, c] if dequant_row is None else dequant_row[c]
                    s[c] += ujc * fd
                    s32[c] = s[c]
            else:
                for c in range(r):
                    ujc = U[j, c] if dequant_row is None else dequant_row[c]
                    s[c] += ujc * fd
            curr_beta[j] = new

    gv = 0.0
    for c in range(r):
        gv += s[c] * s[c]
    for j in range(k):
        gv += residual_diag[j] * curr_beta[j] * curr_beta[j]
    return nb_causal, gv


# Fast math: the O(r) dot is 89-95% of an LR8 sweep and add-latency-bound.
# Inputs are finite (LowRankLD.__post_init__ validates the factor).
_gibbs_one_sweep_lowrank_jit = (
    _jit_fastmath_nogil if FAST_MATH else _jit_nogil)(_gibbs_one_sweep_lowrank)


# LR8 dequantise-to-scratch. Unlike dense int8 (only changed rows are read), the
# low-rank dot ``U[j, c] * s[c]`` reads the whole factor every sweep, re-paying
# the int8 convert each time. So widen to float32 first: per row just before its
# dot and score update at large rank (O(rank) scratch per thread), the whole
# factor at small rank, where that is faster.
#
# The conversion is exact (int8 fits float32, and ``float32 * float64`` promotes
# like ``int8 * float64``) and the scale is NOT folded in: folding would round
# every element first (~1e-7 on the fitted posterior, against ~1e-15 for the
# reduction-order change below) to save one scalar multiply per variant. Under
# fastmath LLVM vectorises the widened reduction differently from the int8 one
# (ulp-level differences); the serial and parallel drivers both widen and stay
# bit-identical to each other.
def _dequantise_lr8_factor(U, out):
    """Widen an int8 block factor into a float32 scratch buffer, exactly."""
    flat_in = U.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.shape[0]):
        flat_out[i] = flat_in[i]


_dequantise_lr8_factor_jit = _jit_nogil(_dequantise_lr8_factor)


#: Smallest LR8 rank that widens; smaller factors keep the direct-int8 route
#: (no small-rank crossover has been measured).
_LR8_DEQUANTISE_MIN_RANK = 64

#: For float64 dots, row widening lost at rank 128 and won at 512 and
#: 2048. Float32 dots read int8 directly and use rows at every widened rank.
_LR8_ROW_MIN_RANK = 512

#: Maximum float32 workspace on one sampler thread; larger factors keep the
#: direct-int8 route.
_LR8_DEQUANTISE_MAX_BYTES = 256 * 1024 ** 2

#: Complete scratch ceiling for one sampler invocation. Fused LR8 paths cap
#: their active thread count when the combined row arenas would exceed it.
_LR8_DEQUANTISE_MAX_TOTAL_BYTES = 512 * 1024 ** 2

#: Private tuning/bisection switch; direct-int8 remains the reference route.
_LR8_DEQUANTISE = True

#: On by default (``LDPRED3_LR8_F32_DOT=0`` restores the float64
#: dot; needs fast math and Numba): LR8 projections ``U[j].s`` against a
#: float32 copy of the score, re-rounded after every update, while ``s``, its
#: updates and ``beta'R beta`` stay float64; LR32 always keeps the float64 dot.
#: Read by the Python drivers at each sweep, so it needs no separate kernel
#: cache. On real HapMap3+ LR8 blocks (chr1-3, M2 Pro) a fit runs 2.0x the
#: float64 dot at one thread and 2.3x at four at p=0.01, 1.2-1.3x at p=0.2.
#: On chr22 of the 11.35M LR8 reference at N=1e6-1e7 the projection error
#: stays below 0.001 posterior SDs and fitted effects differ from the float64
#: dot far less than between seeds; chains that flip one inclusion decision
#: decorrelate as a seed change does, so fits are not bit-reproducible against
#: LDPRED3_LR8_F32_DOT=0. Evidence: benchmarks/results/manual/lr8_f32_default_20261012.
_LR8_F32_DOT = FAST_MATH and HAVE_NUMBA


def _lr8_f32_dot_enabled():
    """Read the environment in Python, including changes made after import."""
    return bool(_LR8_F32_DOT and _env_switch_on("LDPRED3_LR8_F32_DOT"))


def _lr8_dequantise_enabled(dtype, rank):
    """Whether an int8 factor of this rank widens to float32 (Numba only: in pure Python the pass costs more than it saves)."""
    return bool(HAVE_NUMBA and _LR8_DEQUANTISE and dtype == np.int8
                and rank >= _LR8_DEQUANTISE_MIN_RANK)


def _lr8_dequant_elements(U):
    """Float32 elements needed by the selected row or whole-factor route."""
    return U.shape[1] if _lr8_f32_dot_enabled() or U.shape[1] >= _LR8_ROW_MIN_RANK else U.size


def _lr8_dequantise_fits(U):
    """Whether one contiguous factor's workspace fits the per-thread cap."""
    U = np.asarray(U)
    # Strided factors keep the direct-int8 route.
    return (U.flags.c_contiguous
            and _lr8_dequant_elements(U) * np.dtype(np.float32).itemsize
            <= _LR8_DEQUANTISE_MAX_BYTES)


def _lr8_budget(max_total_bytes):
    """The process-wide LR8 widening budget, in bytes."""
    return (_LR8_DEQUANTISE_MAX_TOTAL_BYTES if max_total_bytes is None
            else max(0, int(max_total_bytes)))


def _lr8_qualifies(fblock):
    """Whether one sweep block is an LR8 factor that widening applies to."""
    kind, obj = fblock[0], fblock[1]
    return bool(kind == 2
                and _lr8_dequantise_enabled(np.asarray(obj.U).dtype,
                                            obj.U.shape[1])
                and _lr8_dequantise_fits(obj.U))


def _lr8_dequant_stride(fblocks, indices=None):
    """Largest qualifying LR8 workspace, in float32 elements."""
    candidates = (range(len(fblocks)) if indices is None else indices)
    stride = 0
    for i in candidates:
        if _lr8_qualifies(fblocks[i]):
            stride = max(stride, int(_lr8_dequant_elements(fblocks[i][1].U)))
    return stride


def _lr8_dequant_thread_limit(fblocks, requested, indices=None,
                              max_total_bytes=None):
    """Cap active threads so the complete LR8 scratch fits its fixed budget."""
    requested = max(1, int(requested))
    budget = _lr8_budget(max_total_bytes)
    stride = _lr8_dequant_stride(fblocks, indices=indices)
    bytes_per_thread = stride * np.dtype(np.float32).itemsize
    if not bytes_per_thread:
        return requested
    allowed = budget // bytes_per_thread
    # If even one stride exceeds the total cap, _lr8_dequant_scratch disables
    # widening. Keep the requested pool for the exact direct-int8 kernel.
    if allowed < 1:
        return requested
    return min(requested, int(allowed))


def _lr8_dequant_scratch(fblocks, indices=None, max_total_bytes=None):
    """Per-thread float32 scratch for the fused low-rank sweep, plus gate.

    Returns ``(scratch, stride, min_rank)``: one stride per *thread*, not per
    block. Large ranks widen only the current row; smaller ranks retain a
    whole-factor workspace. ``min_rank`` is 0 when no block qualifies
    (float32 factors included), which disables the branch inside the kernel:
    nothing is copied and every block takes the direct-int8 route.
    """
    stride = _lr8_dequant_stride(fblocks, indices=indices)
    if not stride:
        return np.empty(0, dtype=np.float32), 0, 0
    from numba import get_num_threads
    nthreads = get_num_threads()
    total_bytes = nthreads * stride * np.dtype(np.float32).itemsize
    budget = _lr8_budget(max_total_bytes)
    if total_bytes > budget:
        return np.empty(0, dtype=np.float32), 0, 0
    try:
        scratch = np.empty(nthreads * stride, dtype=np.float32)
    except MemoryError:
        return np.empty(0, dtype=np.float32), 0, 0
    return scratch, stride, _LR8_DEQUANTISE_MIN_RANK


def _lr8_sweep_all(factors, factor_scales, residual_diags, scores, starts, sizes,
                   beta_hat, n,
                   curr_beta, post_means, rkey, c1, log_prior_odds,
                   sparse, allow_jump_sign, n_const, n0, resync,
                   nb_by_block, gv_by_block,
                   dequant_scratch, dequant_stride, dequant_min_rank, slab_w,
                   mean_mode=-1, slab_uniform_flags=None,
                   f32_dot=False, order=None, bounds=None):
    """Sweep independent low-rank blocks in one parallel native call.

    Each block writes only its own slices and result slot; with counter draws
    the result is independent of thread count. Int8 widening to float32 is
    exact (scale kept separate); ``dequant_min_rank == 0`` disables it.
    Scratch is per thread.
    """
    order, bounds = _block_schedule(order, bounds, len(factors))
    nbins = bounds.shape[0] - 1
    r32 = 0
    if f32_dot:
        for b in range(len(factors)):
            r32 = max(r32, factors[b].shape[1])
    score32 = np.empty(nbins * r32, dtype=np.float32)
    for t in prange(nbins):
        s32 = score32[t * r32:(t + 1) * r32]
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            start = starts[b]
            stop = start + sizes[b]
            sl = slice(start, stop)
            rank = factors[b].shape[1]
            # Float32 dots consume int8 directly. Widen only rows that change.
            by_row = f32_dot or rank >= _LR8_ROW_MIN_RANK
            elements = rank if by_row else factors[b].size
            if (0 < dequant_min_rank <= rank
                    and elements <= dequant_stride):
                # Block-level branch, not per-coordinate: the gate is loop-invariant.
                base = _get_thread_id() * dequant_stride
                if by_row:
                    row = dequant_scratch[base:base + rank]
                    nb_by_block[b], gv_by_block[b] = _gibbs_one_sweep_lowrank_jit(
                        factors[b], beta_hat[sl], n[sl], curr_beta[sl], scores[b],
                        post_means[sl], rkey, start, c1, log_prior_odds,
                        sparse, allow_jump_sign, n_const, n0, resync, factor_scales[b],
                        residual_diags[b], slab_w[sl], mean_mode,
                        -1 if slab_uniform_flags is None else slab_uniform_flags[b], row,
                        f32_dot, s32)
                else:
                    widened = dequant_scratch[base:base + elements].reshape(factors[b].shape)
                    _dequantise_lr8_factor_jit(factors[b], widened)
                    nb_by_block[b], gv_by_block[b] = _gibbs_one_sweep_lowrank_jit(
                        widened, beta_hat[sl], n[sl], curr_beta[sl], scores[b],
                        post_means[sl], rkey, start, c1, log_prior_odds,
                        sparse, allow_jump_sign, n_const, n0, resync, factor_scales[b],
                        residual_diags[b], slab_w[sl], mean_mode,
                        -1 if slab_uniform_flags is None else slab_uniform_flags[b],
                        None, f32_dot, s32)
            else:
                nb_by_block[b], gv_by_block[b] = _gibbs_one_sweep_lowrank_jit(
                    factors[b], beta_hat[sl], n[sl], curr_beta[sl], scores[b],
                    post_means[sl], rkey, start, c1, log_prior_odds,
                    sparse, allow_jump_sign, n_const, n0, resync, factor_scales[b],
                    residual_diags[b], slab_w[sl], mean_mode,
                    -1 if slab_uniform_flags is None else slab_uniform_flags[b],
                    None, f32_dot, s32)


_lr8_sweep_all_par_jit = _jit_parallel(_lr8_sweep_all)
# Serial twin; see the note on _d8_sweep_all_jit.
_lr8_sweep_all_jit = _jit_nogil(_lr8_sweep_all)


def _as_slab_weights(slab_w, m):
    """Length-m positive slab scales; ones when the MAF prior is flat."""
    if slab_w is None:
        # Fixed weights are read-only. The sweeps index/slice this zero-stride
        # view normally; only estimated alpha builds a private writable copy.
        return np.broadcast_to(np.ones(1, dtype=np.float64), (m,))
    slab_w = np.ascontiguousarray(slab_w, dtype=np.float64)
    if slab_w.shape != (m,):
        raise ValueError("slab_weights must be a length-m vector")
    if not np.all(np.isfinite(slab_w)) or np.any(slab_w <= 0):
        raise ValueError("slab_weights must contain only finite positive values")
    return slab_w


def _block_slab_uniform_flags(slab_w, starts, sizes):
    """Cache each block's fixed-prior shortcut without length-m temporaries."""
    flags = np.ones(starts.size, dtype=np.int8)
    for b in range(starts.size):
        start = starts[b]
        for j in range(start + 1, start + sizes[b]):
            if slab_w[j] != slab_w[start]:
                flags[b] = 0
                break
    return flags


_block_slab_uniform_flags = _jit_nogil(_block_slab_uniform_flags)


if HAVE_NUMBA:
    from numba.typed import List as _NumbaList


@_jit
def _append_block_array(arrays, array):
    """Keep list construction in the disk cache, including the first append.

    Python's typed-list methods compile afresh in every process. A singleton
    tuple seeds the native list without specializing sweeps on block count.
    """
    if arrays is None:
        return _NumbaList((array,))
    arrays.append(array)
    return arrays


def _mixed_sweep_groups(fblocks, excluded=()):
    """Zero-copy groups shared by fitting and sampled-inference drivers.

    One group per representation -- D8, D32, and C-contiguous LR8 and LR32 --
    each swept by one fused Numba call. Groups may execute out of genomic order
    because blocks are independent. Their reductions are written into original
    block slots; callers still sum those slots in genomic order before drawing
    global hyperparameters. Returns ``(groups, serial, lr8_indices)`` where
    ``serial`` lists the ``(index, block)`` pairs no group takes.
    """
    if not HAVE_NUMBA:
        return [], [(i, b) for i, b in enumerate(fblocks) if i not in excluded], ()
    d8, d32, lr8, lr32 = [], [], [], []
    for i, (kind, obj, *_rest) in enumerate(fblocks):
        if i in excluded:
            continue
        if kind == 1:
            d8.append(i)
        elif kind == 0:
            d32.append(i)
        elif kind == 2 and np.asarray(obj.U).flags.c_contiguous:
            dtype = np.asarray(obj.U).dtype
            if dtype == np.int8:
                lr8.append(i)
            elif dtype == np.float32:
                lr32.append(i)
    groups = []
    # (indices, dense scale or None for low-rank, whether LR8 widening applies)
    for indices, scale, widen in ((d8, 1.0 / _Q8, False), (d32, 1.0, False),
                                  (lr8, None, True), (lr32, None, False)):
        if not indices:
            continue
        payloads = residuals = scores = None
        for i in indices:
            obj = fblocks[i][1]
            view = np.asarray(obj.U if scale is None else obj).view()
            view.setflags(write=False)
            payloads = _append_block_array(payloads, view)
            if scale is None:
                residual = np.asarray(obj.residual_diag).view()
                residual.setflags(write=False)
                residuals = _append_block_array(residuals, residual)
                scores = _append_block_array(scores, fblocks[i][4])
        groups.append((
            scale, payloads,
            np.asarray([fblocks[i][2] for i in indices], dtype=np.int64),
            np.asarray([fblocks[i][3] for i in indices], dtype=np.int64),
            np.asarray(indices, dtype=np.int64),
            (np.asarray([fblocks[i][5] for i in indices], dtype=np.float64)
             if scale is None else None), residuals, scores, widen))
    fused = set(d8) | set(d32) | set(lr8) | set(lr32) | set(excluded)
    serial = [(i, block) for i, block in enumerate(fblocks) if i not in fused]
    return groups, serial, tuple(lr8)


# The disabled LR8 widening scratch: ``dequant_min_rank == 0`` skips the branch.
_NO_SCRATCH = np.empty(0, dtype=np.float32)

#: Private override of the dense int8 row widening in :func:`_gibbs_one_sweep`
#: (``True``/``False``); ``None`` defers to :func:`_d8_widen_enabled`. The direct
#: int8 update remains the reference route. Read at each sweep.
_D8_WIDEN = None

#: Direct int8 updates won on Zen 3, widening on Apple silicon. The two
#: routes are bit-identical (tests/test_d8_row_widening.py).
_D8_DIRECT_MACHINES = frozenset({"x86_64", "amd64", "x64", "i386", "i686", "x86"})


def _d8_widen_enabled():
    """Whether the fused dense drivers widen changed int8 rows to float32.

    The private :data:`_D8_WIDEN` wins, then ``LDPRED3_D8_WIDEN`` (``1`` or
    ``0``; read at call time), then the platform default: direct on x86, widened
    elsewhere. The choice never changes a result.
    """
    if _D8_WIDEN is not None:
        return bool(_D8_WIDEN)
    return env_flag("LDPRED3_D8_WIDEN",
                    default=platform.machine().strip().lower() not in _D8_DIRECT_MACHINES)

#: Per-variant sweep overhead in units of one LD element's update cost: about
#: 12 ns against 0.2-0.3 ns per dense element changed at typical change rates,
#: and against about 0.19 ns per factor element (every LR8 variant pays its
#: O(rank) dot). Only the relative costs within one group matter.
_DENSE_COST_K0 = 1024
_LOWRANK_COST_R0 = 64


def _balanced_bins(costs, nbins):
    """Longest-processing-time assignment of blocks to ``nbins`` bins.

    Returns ``(order, bounds)``: bin ``t`` holds blocks
    ``order[bounds[t]:bounds[t + 1]]``, in ascending (genomic) order. Numba
    splits ``prange`` into equal-count contiguous chunks, one per thread, and
    ignores chunk-size and schedule settings on the omp and workqueue layers;
    over blocks in genomic order the thread holding the first chromosomes,
    whose blocks are widest, gets about half of all the work. With one bin per
    pinned thread each thread instead takes one balanced bin. Greedy:
    the costliest remaining block joins the lightest bin, ties to the lower
    index, so the schedule is deterministic.
    """
    costs = np.asarray(costs, dtype=np.float64)
    nbins = max(1, min(int(nbins), costs.size))
    loads = [(0.0, t) for t in range(nbins)]
    members = [[] for _ in range(nbins)]
    for i in np.argsort(-costs, kind="stable"):
        load, t = heapq.heappop(loads)
        members[t].append(int(i))
        heapq.heappush(loads, (load + float(costs[i]), t))
    order = np.empty(costs.size, dtype=np.int64)
    bounds = np.zeros(nbins + 1, dtype=np.int64)
    at = 0
    for t, member in enumerate(members):
        member.sort()
        order[at:at + len(member)] = member
        at += len(member)
        bounds[t + 1] = at
    return order, bounds


def _block_costs(sizes, ranks=None):
    """Relative sweep cost per block: ``k(k + k0)`` dense, ``k(r + r0)`` low rank."""
    sizes = np.asarray(sizes, dtype=np.float64)
    if ranks is None:
        return sizes * (sizes + _DENSE_COST_K0)
    return sizes * (np.asarray(ranks, dtype=np.float64) + _LOWRANK_COST_R0)


def _raise_if_block_skipped(counts):
    """A Numba workqueue worker can drop a division error inside prange.

    Counts start at -1, so a missing result exposes the interrupted sweep
    before stale effects can be reused. Other backends raise SystemError.
    """
    if counts.size and counts.min() < 0:
        raise ZeroDivisionError("division by zero")


def _sweep_mixed_groups(groups, group_nb, group_gv, group_slab_flags,
                        beta_hat, n, curr_beta, Rb, avg_beta, rkey,
                        c1, log_prior_odds, sparse, allow_jump_sign, n_const,
                        n0, resync, mean_mode, parallel, dequant_scratch,
                        dequant_stride, dequant_min_rank, slab_w,
                        nb_by_block, gv_by_block,
                        rows=None, schedules=None, group_spans=None):
    """Dispatch each representation once, without reordering the reduction.

    ``rows`` holds each group's ``(row_scratch, row_stride)`` for the dense
    driver (see :func:`_d8_sweep_all`) and ``schedules`` its
    ``(order, bounds)``; ``None`` keeps the drivers' defaults.
    """
    dense = _d8_sweep_all_par_jit if parallel else _d8_sweep_all_jit
    lowrank = _lr8_sweep_all_par_jit if parallel else _lr8_sweep_all_jit
    for gi, (scale, payloads, starts, sizes, slots,
             factor_scales, residuals, scores, widen) in enumerate(groups):
        nb, gv = group_nb[gi], group_gv[gi]
        if parallel:
            nb.fill(-1)
        order, bounds = (None, None) if schedules is None else schedules[gi]
        if factor_scales is None:
            row, stride = (None, 0) if rows is None else rows[gi]
            dense(payloads, starts, sizes, beta_hat, n, curr_beta, Rb,
                  avg_beta, rkey, c1, log_prior_odds, sparse,
                  allow_jump_sign, n_const, n0, resync, scale, nb, gv,
                  slab_w, mean_mode, group_slab_flags[gi],
                  row, stride, order, bounds,
                  None if group_spans is None else group_spans[gi])
        else:
            lowrank(payloads, factor_scales, residuals, scores, starts, sizes,
                    beta_hat, n, curr_beta, avg_beta, rkey, c1,
                    log_prior_odds, sparse, allow_jump_sign, n_const, n0,
                    resync, nb, gv,
                    dequant_scratch if widen else _NO_SCRATCH,
                    dequant_stride if widen else 0,
                    dequant_min_rank if widen else 0,
                    slab_w, mean_mode, group_slab_flags[gi],
                    widen and _lr8_f32_dot_enabled(), order, bounds)
        if parallel:
            _raise_if_block_skipped(nb)
        nb_by_block[slots] = nb
        gv_by_block[slots] = gv


def _native_blocks(ordered_blocks):
    """Per-block sweep payloads, de-duplicated by object identity.

    Entries are ``(kind, payload, start, k, score, factor_scale)``: kind 0 is
    dense float32, 1 dense int8 (kept int8 -- a quarter of the memory -- and
    dequantised in the sweep by ``factor_scale``), 2 :class:`LowRankLD`, which
    carries O(k*rank) memory and a persistent score buffer ``s = U^T beta``.
    """
    cache = {}
    fblocks = []
    for cb, idx in ordered_blocks:
        idx = np.asarray(idx)
        start, k = int(idx[0]), int(idx.shape[0])
        if isinstance(cb, LowRankLD):
            fblocks.append((2, cb, start, k, np.zeros(cb.U.shape[1]),
                            float(cb.scale)))
            continue
        kind, dtype, scale = ((1, np.int8, 1.0 / _Q8)
                              if np.asarray(cb).dtype == np.int8
                              else (0, np.float32, 1.0))
        if id(cb) not in cache:
            cache[id(cb)] = np.ascontiguousarray(cb, dtype=dtype)
        fblocks.append((kind, cache[id(cb)], start, k, None, scale))
    return fblocks


def _log_prior_odds(p):
    """Prior log-odds of null versus causal for inclusion probability ``p``."""
    if p < 1.0:
        return np.log1p(-p) - np.log(p)
    # Every variant causal: the log-odds are genuinely -inf, which
    # _stable_postp maps to an inclusion probability of exactly 1. Named
    # rather than computed, because log1p(0) warns and np.errstate cannot
    # cross into Numba.
    return -np.inf


@_jit_nogil
def _sum_sweep_blocks(nb, gv):
    """Strict source-order reduction, identical to the Python driver."""
    n_causal = 0
    total = 0.0
    for b in range(nb.size):
        n_causal += int(nb[b])
        total += float(gv[b])
    return n_causal, total


@_jit_nogil
def _block_scale_terms(beta_hat, beta, n, starts, sizes, gv):
    """Weight each block's signal and sweep quadratic by its own N."""
    signal = quad = 0.0
    for b in range(starts.size):
        start = starts[b]
        stop = start + sizes[b]
        signal += n[start] * _strict_dot(beta_hat[start:stop], beta[start:stop])
        quad += n[start] * gv[b]
    return signal, quad


_warned_thread_cap = False


def _warn_thread_cap(ncores):
    """Warn once per process when ``NUMBA_NUM_THREADS`` caps ``ncores``.

    Numba fixes that ceiling at import (see :func:`ldpred3._numba._set_threads`),
    so a larger request would silently run on fewer cores. Raising the variable
    helps only when configuration set it below the cores Numba found; at that
    default it would oversubscribe.
    """
    global _warned_thread_cap
    if _warned_thread_cap or not HAVE_NUMBA:
        return
    from numba import config
    cap = int(config.NUMBA_NUM_THREADS)
    if int(ncores) <= cap:
        return
    _warned_thread_cap = True
    found = int(getattr(config, "NUMBA_DEFAULT_NUM_THREADS", cap))
    if cap < found:
        advice = (f"NUMBA_NUM_THREADS={cap} is set below the {found} cores "
                  "Numba found; raise it in the environment before starting "
                  "Python to use more.")
    else:
        advice = (f"This machine exposes {cap} cores to Numba, so ncores above "
                  f"{cap} has no effect.")
    warnings.warn(
        f"ncores={ncores} was requested but the block sampler can use at most "
        f"{cap} threads, so it runs on {cap}. {advice}", RuntimeWarning,
        stacklevel=4)


def _prepare_d8_spans(payloads, n_sweeps=None):
    """One fit-scoped scan per distinct D8 matrix, shared by all its chains.

    Keep very short fits on full rows: the initial scan can cost several
    sparse sweeps before the shorter rank-1 updates amortize it.
    """
    if n_sweeps is not None and n_sweeps < 8:
        return {}
    spans = {}
    seen = set()
    for payload in payloads:
        key = id(payload)
        if (key in seen or not isinstance(payload, np.ndarray)
                or payload.dtype != np.int8):
            continue
        seen.add(key)
        bounds = _d8_row_spans(payload)
        if bounds is not None:
            spans[key] = bounds
    return spans


def _group_d8_spans(bounds):
    """A compiled group needs one homogeneous list. Empty entries use full rows."""
    if not any(value is not None for value in bounds):
        return None
    empty = np.empty((0, 2), dtype=np.intp)
    spans = None
    for value in bounds:
        spans = _append_block_array(spans, empty if value is None else value)
    return spans


class _BlockSweep:
    """One Gibbs effect sweep over native LD blocks, shared by both drivers.

    A mmap cache whose D8 blocks share one payload is swept flat; otherwise
    each representation group of :func:`_mixed_sweep_groups` is swept by one
    fused Numba call (zero-copy, block-parallel when more than one thread is
    pinned; at one thread the fused call still saves a Python->Numba crossing
    per block per sweep) and anything left takes the per-block loop. Every
    route writes per-block reductions that :meth:`sweep` sums in genomic
    order, and the counter draws depend only on the variant index, so neither
    the grouping nor the thread schedule can reach the result.
    """

    def __init__(self, blocks, ncores, max_total_bytes=None, prior_odds=None, d8_spans=None,
                 lr8_score_bits=None):
        self.ordered = sorted(blocks, key=lambda bi: int(np.asarray(bi[1])[0]))
        self.flat = _flat_d8_from_blocks(self.ordered) if lr8_score_bits is None else None
        self.fblocks = fblocks = _native_blocks(self.ordered)
        if d8_spans is None:
            d8_spans = _prepare_d8_spans(R for R, _ in self.ordered)
        self.row_spans = [d8_spans.get(id(R)) for R, _ in self.ordered]
        self.rust = None
        excluded = ()
        if lr8_score_bits is not None:
            from ._rust import RustBlocks
            self.rust = RustBlocks(fblocks, self.row_spans, ncores, lr8_score_bits)
            excluded = frozenset(self.rust.slots)
        if self.flat is not None:
            self.groups, self.serial, self._lr8 = [], [], ()
            self.starts, self.sizes = self.flat.snp_offsets, self.flat.sizes
        else:
            self.groups, self.serial, self._lr8 = _mixed_sweep_groups(fblocks, excluded)
            self.starts = np.asarray([b[2] for b in fblocks], dtype=np.int64)
            self.sizes = np.asarray([b[3] for b in fblocks], dtype=np.int64)
        self.prior_odds = prior_odds
        if prior_odds is not None:
            # Fixed weighted grid cells use per-coordinate odds. Keep their
            # native payloads and the same sweep; the fused auto drivers carry
            # one shared prior and retain their unchanged specialisations.
            self.flat = None
            self.groups, self.serial, self._lr8 = [], list(enumerate(fblocks)), ()
        self.flat_spans = _group_d8_spans(self.row_spans) if self.flat is not None else None
        self.group_spans = [_group_d8_spans([self.row_spans[i] for i in group[4]])
                            if group[0] is not None else None for group in self.groups]
        self.nb = np.zeros(len(fblocks), dtype=np.int64)
        self.gv = np.zeros(len(fblocks), dtype=np.float64)
        self.group_nb = [np.empty(g[4].size, dtype=np.int64) for g in self.groups]
        self.group_gv = [np.empty(g[4].size, dtype=np.float64) for g in self.groups]
        # Pin whenever a fused call runs, ncores == 1 included: unpinned, Numba
        # keeps its default pool, and _lr8_dequant_scratch (one stride per thread)
        # would size a serial chain's scratch for every core (872 MiB against
        # 109 MiB touched at k=12,169, r=2,349, 8 threads). LR8 widening then
        # caps the pool so the per-thread workspace fits the process budget.
        self.ncores = None
        if HAVE_NUMBA and (self.flat is not None or self.groups):
            self.ncores = max(1, int(ncores or 1))
            _warn_thread_cap(self.ncores)
            if self._lr8:
                self.ncores = _lr8_dequant_thread_limit(
                    fblocks, self.ncores, indices=self._lr8,
                    max_total_bytes=max_total_bytes)
        self.parallel = bool(self.ncores and self.ncores > 1)
        self._max_total_bytes = max_total_bytes
        # No low-rank kernel reads Rb -- the factor score stands in for it --
        # so an all-low-rank genome need not carry the length-m accumulator.
        self.all_lowrank = bool(fblocks) and all(b[0] == 2 for b in fblocks)
        self.scratch = (_NO_SCRATCH, 0, 0)
        # Filled by allocate_scratch: each fused call's dense row scratch and
        # block schedule (flat payload, or one entry per group).
        self.flat_row = (None, 0)
        self.flat_schedule = (None, None)
        self.group_rows = None
        self.schedules = None

    def allocate_scratch(self):
        """Size the fused scratch and block schedules; call once pinned.

        LR8 widening scratch; one float32 row per thread for the int8
        dense rows (the widest D8 block's k floats, a few tens of KB); and, for
        a parallel sweep, a cost-balanced bin per pinned thread in each fused
        call (see :func:`_balanced_bins`). A serial sweep keeps genomic order.
        """
        if self._lr8:
            self.scratch = _lr8_dequant_scratch(
                self.fblocks, indices=self._lr8,
                max_total_bytes=self._max_total_bytes)
        if self.ncores is None:
            return
        from numba import get_num_threads
        nthreads = get_num_threads()
        nbins = nthreads if self.parallel else 1

        def schedule(costs):
            if nbins > 1:
                return _balanced_bins(costs, nbins)
            return (np.arange(costs.size, dtype=np.int64),
                    np.array([0, costs.size], dtype=np.int64))

        def rows(int8, sizes):
            if not (int8 and sizes.size):
                return (None, 0)
            stride = int(sizes.max())
            return (np.empty(nthreads * stride, dtype=np.float32), stride)

        if self.flat is not None:
            self.flat_row = rows(True, self.sizes)
            self.flat_schedule = schedule(_block_costs(self.sizes))
            return
        self.group_rows, self.schedules = [], []
        for _scale, _payloads, _starts, sizes, slots, factor_scales, *_ in self.groups:
            if factor_scales is None:
                int8 = self.fblocks[int(slots[0])][0] == 1
                self.group_rows.append(rows(int8, sizes))
                self.schedules.append(schedule(_block_costs(sizes)))
            else:
                ranks = [self.fblocks[int(i)][1].U.shape[1] for i in slots]
                self.group_rows.append((None, 0))
                self.schedules.append(schedule(_block_costs(sizes, ranks)))

    def rescale(self, g):
        """Scale the low-rank factor scores after the chain scaled ``beta``.

        The groups hold the same score arrays, so in-place scaling reaches
        them too. The chain scales its own ``Rb``.
        """
        for kind, _obj, _start, _k, score, _scale in self.fblocks:
            if kind == 2:
                score *= g

    def slab_flags(self, slab_w):
        """Per-block fixed-prior shortcut flags, and their per-group slices."""
        flags = _block_slab_uniform_flags(slab_w, self.starts, self.sizes)
        return flags, [flags[group[4]] for group in self.groups]

    def warm_start(self, beta_hat, n, h2, m):
        """Per-block LDpred3-inf solutions, the fit driver's warm start."""
        beta = np.zeros(m)
        for kind, obj, start, k, _s, _scale in self.fblocks:
            sl = slice(start, start + k)
            solve_obj = np.asarray(obj, np.float32) / _Q8 if kind == 1 else obj
            beta[sl] = ldpred3_inf(solve_obj, beta_hat[sl], n[sl], h2 * k / m,
                                   _warm_start=True)
        return beta

    def sweep(self, *args):
        """Update the effects in place; return ``(n_causal, beta'R beta)``.

        Numba's parallel wrapper can report an arithmetic error inside a
        kernel as a ``SystemError`` caused by it. Raise the cause, as the
        serial kernels do, so callers handle one exception at any ``ncores``.
        """
        try:
            return self._sweep(*args)
        except SystemError as exc:
            if isinstance(exc.__cause__, _ARITHMETIC_ERRORS):
                raise exc.__cause__ from None
            raise

    def _sweep(self, beta_hat, n, curr_beta, Rb, avg_beta, c1, log_prior_odds,
               sparse, allow_jump_sign, n_const, n0, resync, mean_mode, slab_w,
               slab_flags, rkey):
        flags, group_flags = slab_flags
        nb, gv = self.nb, self.gv
        if self.flat is not None:
            row, row_stride = self.flat_row
            order, bounds = self.flat_schedule
            if row is not None and not _d8_widen_enabled():
                row, row_stride = False, 0
            if self.parallel:
                nb.fill(-1)
            (_dense_flat_sweep_all_par_jit if self.parallel
             else _dense_flat_sweep_all_jit)(
                self.flat.payload, self.flat.block_offsets, self.starts,
                self.sizes, beta_hat, n, curr_beta, Rb, avg_beta, rkey,
                c1, log_prior_odds, sparse, allow_jump_sign, n_const, n0,
                resync, self.flat.scale, nb, gv, slab_w, mean_mode, flags,
                row, row_stride, order, bounds, self.flat_spans)
            if self.parallel:
                _raise_if_block_skipped(nb)
        elif self.groups:
            # Every thread reads its block's LD through a read-only view and
            # writes only that block's disjoint slices and reduction slot:
            # shared reads, split writes, which is what makes the prange safe.
            scratch, stride, min_rank = self.scratch
            rows = self.group_rows
            if rows is not None and not _d8_widen_enabled():
                rows = [(None, 0) if row is None else (False, 0)
                        for row, _stride in rows]
            _sweep_mixed_groups(
                self.groups, self.group_nb, self.group_gv, group_flags,
                beta_hat, n, curr_beta, Rb, avg_beta, rkey, c1,
                log_prior_odds, sparse, allow_jump_sign, n_const, n0, resync,
                mean_mode, self.parallel, scratch, stride, min_rank, slab_w,
                nb, gv, rows, self.schedules, self.group_spans)
        if self.rust is not None:
            self.rust.sweep(beta_hat, n, curr_beta, Rb, avg_beta, c1, log_prior_odds,
                            allow_jump_sign, n_const, resync, mean_mode, slab_w, rkey, nb, gv)
        for bi, (kind, obj, start, k, s, scale) in self.serial:
            sl = slice(start, start + k)
            odds = None if self.prior_odds is None else self.prior_odds[sl]
            if kind == 2:
                # Non-contiguous factors, weighted grid cells and NumPy-only
                # execution use this direct-factor route.
                nb[bi], gv[bi] = _gibbs_one_sweep_lowrank_jit(
                    obj.U, beta_hat[sl], n[sl], curr_beta[sl], s,
                    avg_beta[sl], rkey, start, c1, log_prior_odds,
                    sparse, allow_jump_sign, n_const, n0, resync, scale,
                    obj.residual_diag, slab_w[sl], mean_mode, flags[bi], None,
                    _lr8_f32_dot_enabled() and np.asarray(obj.U).dtype == np.int8,
                    None, odds)
            else:
                nb[bi], gv[bi] = _gibbs_one_sweep_jit(
                    obj, beta_hat[sl], n[sl], curr_beta[sl], Rb[sl],
                    avg_beta[sl], rkey, start, c1, log_prior_odds,
                    sparse, allow_jump_sign, n_const, n0, resync, scale,
                    slab_w[sl], mean_mode, flags[bi], None, odds, self.row_spans[bi])
        return _sum_sweep_blocks(nb, gv)


def _record_sweep_execution(log, plan, requested):
    """Record the resolved Numba mask while it is pinned for this sweep."""
    if log is None:
        return
    limits = {}
    threads = 1
    if not HAVE_NUMBA:
        limits["numba_unavailable"] = True
    elif plan.ncores is None:
        limits["unfused_blocks"] = True
    else:
        from numba import config, get_num_threads
        threads = int(get_num_threads())
        cap = int(config.NUMBA_NUM_THREADS)
        if requested > cap:
            limits["numba_thread_cap"] = cap
        if plan.ncores < min(requested, cap):
            limits["lr8_scratch_bytes"] = _lr8_budget(plan._max_total_bytes)
    rust = getattr(plan, "rust", None)
    if rust is not None:
        log["rust"] = rust.metadata.copy()
        threads = max(threads, rust.metadata["threads"])
        if rust.metadata["blocks"] == rust.metadata["total_blocks"]:
            limits.pop("unfused_blocks", None)
            limits.pop("numba_unavailable", None)
    log.update(ncores_requested=int(requested), block_threads=threads,
               limits=limits)


def _gibbs_blocks_stream(blocks, beta_hat, n, h2, p, *, burn_in, num_iter,
                         sparse, seed, estimate_hyper, h2_bounds,
                         warm_start=False, tol=0.0, check_every=50,
                         allow_jump_sign=True, ncores=1, slab_w=None,
                         execution_log=None, prior_w=None, initial_beta=None,
                         lr8_score_bits=None):
    """Streaming global-hyper sampler: process blocks one at a time.

    Keeps native contiguous LD blocks in place; only unsupported layouts are
    converted per block. It does not allocate a second genome-wide dense
    payload. h2/p are pooled across all blocks each sweep (global
    hyper-parameters); see :class:`_BlockSweep` for the fused dispatch.
    Fixed ``(h2, p)`` is ``grid``; ``estimate_hyper`` is legacy ``auto``:
    after each sweep ``p ~ Beta(1+K, 1+m-K)`` and
    ``h2 = clip(sum_b beta_b'R_b beta_b, *h2_bounds)``, with slab
    ``c1 = h2/(m p)`` for the next sweep. Effect draws come from the counter
    stream and ``p`` from the seeded Generator.
    Returns ``(avg_beta, h2_path, p_path, count)``.
    """
    beta_hat = np.ascontiguousarray(beta_hat, dtype=np.float64)
    n = np.ascontiguousarray(n, dtype=np.float64)
    m = beta_hat.shape[0]
    slab_w = _as_slab_weights(slab_w, m)
    h2_min, h2_max = h2_bounds
    prior_odds = None
    # Fixed-grid fits clip every inclusion probability, including p itself
    # when the implicit inclusion weights are one. The slab still uses p.
    grid_log_odds = _log_prior_odds(min(max(p, 1e-9), 1.0 - 1e-9)) if not estimate_hyper else None
    if prior_w is not None:
        if estimate_hyper:
            raise ValueError("weighted inclusion priors require fixed h2 and p")
        pj = np.clip(p * np.asarray(prior_w), 1e-9, 1.0 - 1e-9)
        prior_odds = np.log1p(-pj) - np.log(pj)
    d8_spans = _prepare_d8_spans((R for R, _ in blocks), burn_in + num_iter)
    plan = _BlockSweep(blocks, ncores, prior_odds=prior_odds, d8_spans=d8_spans,
                       lr8_score_bits=lr8_score_bits)
    if plan.flat is not None and plan.flat.m != m:
        raise ValueError("flat dense LD blocks do not tile beta_hat")
    rng = np.random.default_rng(seed)
    stream_key = _new_stream_key(rng)
    n_const = bool(n.size > 0 and n.min() == n.max())
    n0 = float(n[0]) if n_const else 0.0
    slab_flags = plan.slab_flags(slab_w)
    # The public shrinkage control warms from the unshrunk LD.
    # A supplied start preserves that convention while the sweep keeps the
    # compact shrunk operator. Caller-owned state is never updated in place.
    curr_beta = (np.array(initial_beta, dtype=np.float64, copy=True)
                 if initial_beta is not None else
                 plan.warm_start(beta_hat, n, h2, m) if warm_start else np.zeros(m))
    Rb = np.zeros(0 if plan.all_lowrank else m)
    avg_beta = np.zeros(m)
    # The float64 checkpoint (64 MB at 8M variants) exists only when adaptive
    # stopping is on (tol > 0).
    prev_mean = np.zeros(m) if tol > 0.0 else np.empty(0)
    h2_path = np.empty(num_iter)
    p_path = np.empty(num_iter)
    count = 0

    with _pinned_threads(plan.ncores):
        _record_sweep_execution(execution_log, plan, ncores)
        if (not estimate_hyper and tol == 0.0 and plan.rust is None and not plan.parallel
                and len(plan.fblocks) == 1 and plan.fblocks[0][0] == 1
                and plan.fblocks[0][2:4] == (0, m) and _active_nogil_dispatcher(_fixed_d8_grid)):
            _, corr, _, _, _, scale = plan.fblocks[0]
            corr = corr.view()
            corr.setflags(write=False)
            row = (np.empty(m, np.float32) if prior_odds is not None or _d8_widen_enabled()
                   else False)
            if not _fixed_d8_grid(
                    corr, beta_hat, n, curr_beta, Rb, avg_beta, np.uint64(stream_key),
                    h2 / (m * p), grid_log_odds, bool(sparse), bool(allow_jump_sign),
                    n_const, n0, scale, slab_w, slab_flags[0][0], row, prior_odds,
                    plan.row_spans[0], burn_in, num_iter):
                raise _diverged_effect_error()
            count = max(1, num_iter)
            avg_beta /= count
            h2_path.fill(h2)
            p_path.fill(p)
            return avg_beta, h2_path, p_path, count
        plan.allocate_scratch()
        for it in range(burn_in + num_iter):
            nb_causal, gv = plan.sweep(
                beta_hat, n, curr_beta, Rb, avg_beta, h2 / (m * p),
                _log_prior_odds(p) if estimate_hyper else grid_log_odds,
                bool(sparse), bool(allow_jump_sign),
                n_const, n0, it % 100 == 0, int(it >= burn_in and not sparse),
                slab_w, slab_flags, _sweep_rng_key(stream_key, it))
            if estimate_hyper:
                p = float(rng.beta(1.0 + nb_causal, 1.0 + m - nb_causal))
                _check_legacy_p(p, 1.0, 1.0, nb_causal)
                h2 = min(max(gv, h2_min), h2_max)
            _abort_if_diverged(curr_beta, plan.parallel)

            if it >= burn_in:
                if sparse:
                    avg_beta += curr_beta
                h2_path[count] = h2
                p_path[count] = p
                count += 1
                if tol > 0.0 and count % check_every == 0:
                    cm = avg_beta / count
                    num = float(np.sum((cm - prev_mean) ** 2))
                    den = float(np.sum(cm * cm))
                    prev_mean[:] = cm
                    if count > check_every and num <= tol * tol * den:
                        break

    if count == 0:
        count = 1
    avg_beta /= count
    return avg_beta, h2_path[:count], p_path[:count], count


class _SampledChain:
    """One sampled-inference chain: its state and everything after the LD sweep.

    The effect sweep itself belongs to the caller, so the single-chain driver
    (:func:`_gibbs_blocks_stream_sample`) and the lockstep group driver
    (:func:`_gibbs_blocks_stream_sample_group`) share one definition of the
    hyperparameter updates, divergence screens, retained paths and samples.
    See :func:`_gibbs_blocks_stream_sample` for the parameters.
    """

    def __init__(self, beta_hat, n, h2, p, *, all_lowrank, burn_in, num_iter,
                 seed, h2_bounds, sample_every, allow_jump_sign=True, p_a=1.0,
                 p_b=1.0, retain_samples=True, sample_sink=None,
                 sweep_counter=None, sweep_slot=0, burnin_sample_every=0,
                 slab_w=None, loghet=None, alpha0=-1.0, auto_update="legacy",
                 variance_prior=None, mean_ld=1.0, update_info=None,
                 allowed_until=None, halt=None, live_h2=None, live_p=None,
                 live_k=None, curr_beta=None, avg_beta=None,
                 scale_move=True, scale_groups=(), alpha_skips=None):
        self.alpha_skips = alpha_skips
        beta_hat = np.ascontiguousarray(beta_hat, dtype=np.float64)
        n = np.ascontiguousarray(n, dtype=np.float64)
        m = beta_hat.shape[0]
        # Per-SNP MAF-prior slab scale (None is flat), already normalised
        # genome-wide (see ldpred3._resolve_slab_weights); the sweeps slice it
        # per block.
        slab_w = _as_slab_weights(slab_w, m)
        # Estimating the exponent (bigsnpr's use_MLE): given centred log
        # heterozygosity, alpha is re-fitted from the current causal effects
        # each sweep and the weights rebuilt from it, exactly as h2 and p are
        # re-drawn. Without loghet the weights stay whatever the caller fixed.
        self.estimate_alpha = estimate_alpha = loghet is not None
        self.alpha_cur = float(alpha0)
        if estimate_alpha:
            loghet = np.ascontiguousarray(loghet, dtype=np.float64)
            if loghet.shape != (m,):
                raise ValueError("loghet must be a length-m vector")
            slab_w = _slab_from_alpha(loghet, self.alpha_cur,
                                      np.empty(m, dtype=np.float64))
        # Only the hyperparameter step changes. Every LD representation still
        # uses the same effect sweep, residual updates and posterior accumulator.
        updater = None
        requested_p, requested_h2 = float(p), float(h2)
        if auto_update == "ldpred2-mle":
            from ._auto_updates import _P_BOUNDS
            p = min(max(p, _P_BOUNDS[0]), _P_BOUNDS[1])
            h2 = max(h2, _LDPRED2_MIN_H2)
        n_const = bool(n.size > 0 and n.min() == n.max())
        if auto_update != "legacy":
            from ._auto_updates import AutoUpdater
            scale_move = bool(scale_move) and auto_update == "independent-gibbs"
            # Each (plan, slot) supplies its own block quadratics. Reuse the
            # exact within-block equality check without changing the sweep's
            # genome-wide constant-N shortcut.
            self.scale_groups = ()
            if scale_move and not n_const and all(
                    _block_slab_uniform_flags(n, plan.starts, plan.sizes).all()
                    for plan, _ in scale_groups):
                self.scale_groups = scale_groups
            updater = AutoUpdater(
                auto_update, m, p_a=p_a, p_b=p_b, mean_ld=mean_ld,
                variance_prior=variance_prior, slab_w=slab_w, loghet=loghet,
                alpha0=self.alpha_cur, estimate_alpha=estimate_alpha,
                scale_move=scale_move, scale_move_block_n=bool(self.scale_groups),
                scale_move_off=("per_variant_n" if scale_move and not n_const
                                and not self.scale_groups else None))
        self.updater = updater
        self.p, self.h2 = p, h2
        self.variance = h2 / (m * p)
        # The ldpred2-mle effect-norm heuristic, not a posterior draw bound:
        # even positive-definite LD with eigenvalue 0.09 legitimately produces
        # independent-Gibbs draws with large norms and small Rayleigh quotients.
        # Floored on under-dispersed z; see _ldpred2_mle_norm_limit.
        self.divergence_limit = np.inf
        self._norm_floored = False
        if auto_update == "ldpred2-mle":
            self.divergence_limit, mean_chi2, warn, self._norm_floored = (
                _ldpred2_mle_norm_limit(beta_hat, n))
            # An input property, even if this chain later diverges.
            if update_info is not None:
                update_info["effect_norm_floor"] = self._norm_floored
            if warn and not _UNDERDISPERSION_REPORTED.get():
                _warn_underdispersed(mean_chi2, self._norm_floored)
        self.h2_min, self.h2_max = h2_bounds
        self.rng = np.random.default_rng(seed)
        self.stream_key = _new_stream_key(self.rng)
        self.n_const = n_const
        self.n0 = float(n[0]) if self.n_const else 0.0
        self.beta_hat, self.n, self.m = beta_hat, n, m
        self.slab_w, self.loghet = slab_w, loghet
        self.auto_update, self.p_a, self.p_b = auto_update, p_a, p_b
        self.burn_in = int(burn_in)
        self.allow_jump_sign = bool(allow_jump_sign)
        # Lockstep supplies zero-filled rows of its group matrices directly.
        self.curr_beta = np.zeros(m) if curr_beta is None else curr_beta
        # No low-rank kernel reads Rb, so an all-low-rank genome skips it
        # (8 bytes/variant, ~128 MB at 16M variants, per chain).
        self.Rb = np.zeros(0 if all_lowrank else m)
        self.avg_beta = np.zeros(m) if avg_beta is None else avg_beta
        self.n_iter_total = n_iter_total = int(burn_in) + int(num_iter)
        self.h2_path = np.empty(n_iter_total)
        self.alpha_path = np.empty(n_iter_total)
        self.p_path = np.empty(n_iter_total)
        self.variance_path = (np.empty(n_iter_total) if updater is not None
                              else None)
        # Rao-Blackwellisation needs only the sufficient statistic of the p full
        # conditional. Keep the sampled p path unchanged: those draws remain the
        # state used by the next effect sweep and preserve the exact RNG stream.
        self.causal_count_path = (np.empty(n_iter_total, dtype=np.int64)
                                  if (update_info is not None
                                      and auto_update == "independent-gibbs")
                                  else None)
        self.retain_samples = bool(retain_samples)
        self.sample_every = int(sample_every)
        self.burnin_sample_every = int(burnin_sample_every or 0)
        n_burnin_saved = (int(burn_in) // self.burnin_sample_every
                          if retain_samples and self.burnin_sample_every else 0)
        max_saved = (((num_iter + sample_every - 1) // sample_every)
                     + n_burnin_saved if retain_samples else 0)
        if sample_sink is None:
            # Every scheduled row is written exactly once below; zero-filling
            # a potentially large diagnostic buffer first is pure memory traffic.
            samples = np.empty((max_saved, m), dtype=np.float32)
        else:
            samples = np.asarray(sample_sink)
            if (not retain_samples or samples.shape != (max_saved, m)
                    or samples.dtype != np.float32
                    or not samples.flags.c_contiguous
                    or not samples.flags.writeable):
                raise ValueError(
                    "sample_sink must be a writable C-contiguous float32 array "
                    f"with shape ({max_saved}, {m})")
        self.samples = samples
        self.count = 0
        self.n_saved = 0
        self.sweep_counter, self.sweep_slot = sweep_counter, int(sweep_slot)
        if sweep_counter is not None:
            sweep_counter[self.sweep_slot] = 0
        self.n_done = n_iter_total
        self.allowed_until, self.halt = allowed_until, halt
        self.live_h2, self.live_p, self.live_k = live_h2, live_p, live_k
        self.update_info = update_info
        if update_info is not None and updater is not None:
            update_info.update(updater.metadata())
            update_info["status"] = "running"
            update_info.update(p_init_requested=requested_p,
                               p_init_effective=float(p),
                               h2_init_requested=requested_h2,
                               h2_init_effective=float(h2),
                               alpha_start=float(self.alpha_cur),
                               initial_variance=float(self.variance))

    def proceed(self, it):
        """Whether sweep ``it`` may run; ``False`` ends the chain there.

        Cooperative barrier: park at the checkpoint until the dispatcher
        advances ``allowed_until`` or raises ``halt``. The dispatcher also raises
        ``halt`` when another chain fails or it is interrupted, so this wait
        ends whenever it stops.
        """
        while self.halt is None or int(self.halt[0]) == 0:
            if self.allowed_until is None or it < int(self.allowed_until[0]):
                return True
            _time.sleep(0.01)
        self.n_done = it
        return False

    def prior(self, it):
        """This sweep's ``(c1, log prior odds, counter key)``."""
        c1 = (self.h2 / (self.m * self.p) if self.updater is None
              else self.variance)
        return c1, _log_prior_odds(self.p), _sweep_rng_key(self.stream_key, it)

    def after_sweep(self, it, nb_causal, gv, plan=None, rescale=None):
        """Every update that follows sweep ``it``'s effect pass.

        ``plan`` refreshes its slab flags when alpha is estimated (and is
        then required), and a parallel plan splits the legacy update's
        divergence scan over its pinned threads. ``rescale(g)`` multiplies
        the sweep's LD accumulators (``R beta``, factor scores) by ``g``
        after an accepted scale move; it is required when the move is on.
        Returns the possibly refreshed flags, else ``None``.
        """
        curr_beta, m = self.curr_beta, self.m
        updater = self.updater
        p, h2, variance = self.p, self.h2, self.variance
        if updater is None:
            p = float(self.rng.beta(self.p_a + nb_causal,
                                    self.p_b + (m - nb_causal)))
            _check_legacy_p(p, self.p_a, self.p_b, nb_causal)
            h2 = min(max(gv, self.h2_min), self.h2_max)
            _abort_if_diverged(curr_beta,
                               plan is not None and plan.parallel)
        else:
            # independent-gibbs: the divergence test and the update's
            # (K, Q_w) in one pass, still raising divergence first.
            stats = None
            effect_norm2 = 0.0
            if self.auto_update == "independent-gibbs":
                stats = updater.screen(curr_beta)
                if stats is None:
                    raise _diverged_effect_error()
            else:
                diverged, effect_norm2 = _screened_sum_squares(curr_beta)
                if diverged:
                    raise _diverged_effect_error()
            if not np.isfinite(gv):
                raise FloatingPointError(
                    _DIVERGED_MSG + ": non-finite realized genetic variance")
            if gv < -1e-10:
                raise FloatingPointError(
                    _DIVERGED_MSG + ": negative genetic variance "
                    f"(realized beta'R beta = {gv:.6g} at sweep {it}); "
                    "the working LD matrix is likely indefinite, which "
                    "makes the joint posterior improper. Rebuild LD "
                    "from a larger reference, use a smaller block size "
                    "or a positive ld_ridge, or select "
                    "auto_update='legacy'.")
            if effect_norm2 > self.divergence_limit:
                raise FloatingPointError(
                    _DIVERGED_MSG + ": LDpred2 effect-norm guard "
                    f"at sweep {it + 1} (auto_update={self.auto_update}, "
                    f"sum(beta^2)={effect_norm2:.6g}, "
                    f"limit={self.divergence_limit:.6g}, "
                    f"max(abs(beta))={np.max(np.abs(curr_beta)):.6g}, "
                    f"beta'R beta={gv:.6g}, slab_variance={variance:.6g}, "
                    f"p={p:.6g}, alpha={self.alpha_cur:.6g}); "
                    "inspect LD/summary-statistic mismatch (allele flips, "
                    "wrong reference), singular or indefinite LD, and "
                    "consider shrink_corr=0.99")
            h2 = (max(gv, _LDPRED2_MIN_H2)
                  if self.auto_update == "ldpred2-mle" else gv)
            if (self.auto_update == "ldpred2-mle"
                    and gv < _LDPRED2_MIN_H2):
                # Including when the effect-norm guard did not trip.
                self._h2_at_floor = True
            p, variance, self.alpha_cur = updater.update(
                self.rng, curr_beta, nb_causal, p, h2, variance,
                self.alpha_cur, stats,
                _effects_screened=self.auto_update == "ldpred2-mle")
            if updater.scale_move and nb_causal > 0:
                if rescale is None:
                    raise ValueError("the scale move needs the plan's rescale hook")
                # Only the likelihood terms are N-weighted. Reported h2
                # remains beta'R beta. Neither branch calls BLAS.
                if self.n_const:
                    signal = float(_strict_dot(self.beta_hat, curr_beta))
                    quad, n0 = h2, self.n0
                else:
                    signal = quad = 0.0
                    n0 = 1.0
                    for group, slot in self.scale_groups:
                        block_gv = group.gv if slot is None else group.gv[slot]
                        s, q = _block_scale_terms(self.beta_hat, curr_beta, self.n,
                                                  group.starts, group.sizes, block_gv)
                        signal += s
                        quad += q
                g, variance = updater.try_scale_move(
                    self.rng, signal, quad, n0, variance)
                if g != 1.0:
                    curr_beta *= g
                    if self.Rb.size:
                        self.Rb *= g
                    rescale(g)
                    h2 *= g * g
            self.variance_path[it] = variance
        self.p, self.h2, self.variance = p, h2, variance
        flags = None
        if self.estimate_alpha and updater is None:
            causal = curr_beta != 0.0
            new_alpha = _mle_alpha(
                np.ascontiguousarray(curr_beta[causal] ** 2),
                np.ascontiguousarray(self.loghet[causal]),
                _ALPHA_MLE_LO, _ALPHA_MLE_HI, self.alpha_cur,
                self.alpha_skips if it >= self.burn_in else None)
            if new_alpha != self.alpha_cur:
                self.alpha_cur = new_alpha
                _slab_from_alpha(self.loghet, self.alpha_cur, self.slab_w)
                flags = plan.slab_flags(self.slab_w)
        elif self.estimate_alpha:
            # The updater rewrote the normalized weights in place.
            flags = plan.slab_flags(self.slab_w)

        self.h2_path[it] = h2
        self.p_path[it] = p
        self.alpha_path[it] = self.alpha_cur
        if self.causal_count_path is not None:
            self.causal_count_path[it] = nb_causal
        if (self.retain_samples and self.burnin_sample_every
                and it < self.burn_in
                and (it + 1) % self.burnin_sample_every == 0):
            self.samples[self.n_saved] = curr_beta
            self.n_saved += 1
        if it >= self.burn_in:
            if self.retain_samples and self.count % self.sample_every == 0:
                self.samples[self.n_saved] = curr_beta
                self.n_saved += 1
            self.count += 1

        if self.live_h2 is not None:
            self.live_h2[it] = h2
            self.live_p[it] = p
            if self.live_k is not None:
                self.live_k[it] = nb_causal
        if self.sweep_counter is not None:
            self.sweep_counter[self.sweep_slot] = it + 1
        return flags

    def failure(self, exc):
        """The exception a failed sweep raises: overflow becomes divergence."""
        if not isinstance(exc, FloatingPointError):
            # A proper unbounded variance prior can draw a finite scale whose
            # products exceed machine range, and a legacy p small enough
            # underflows the conditional variance. Reject, never truncate that
            # draw or switch models, and retain the same multichain failure
            # path: the chain is dropped, not the fit.
            error = _degenerate_conditional_error()
            if self.update_info is not None:
                self.update_info.update(status="failed", error=str(error))
            return error
        if self.update_info is not None:
            self.update_info.update(status="failed", error=str(exc))
        return exc

    def result(self):
        """``(avg_beta, h2_path, p_path, samples[, alpha_path])``, as returned."""
        count = self.count or 1
        self.avg_beta /= count
        n_done = self.n_done
        h2_path = self.h2_path[:n_done]
        p_path = self.p_path[:n_done]
        alpha_path = self.alpha_path[:n_done]
        variance_path = (None if self.variance_path is None
                         else self.variance_path[:n_done])
        causal_count_path = (None if self.causal_count_path is None
                             else self.causal_count_path[:n_done])
        update_info = self.update_info
        if update_info is not None and self.updater is not None:
            update_info.update(self.updater.metadata())
            update_info["variance_path"] = variance_path
            update_info["expected_h2_path"] = self.m * p_path * variance_path
            if causal_count_path is not None:
                update_info["causal_count_path"] = causal_count_path
            update_info["status"] = "completed"
            if self.auto_update == "ldpred2-mle":
                # True when any sweep applied h2 <- max(G, 1e-3), including
                # sweeps that did not trip the effect-norm guard.
                update_info["h2_at_floor"] = bool(
                    getattr(self, "_h2_at_floor", False))
        samples = self.samples[:self.n_saved]
        if self.estimate_alpha:
            return self.avg_beta, h2_path, p_path, samples, alpha_path
        return self.avg_beta, h2_path, p_path, samples


def _gibbs_blocks_stream_sample(blocks, beta_hat, n, h2, p, *, burn_in, num_iter,
                                seed, h2_bounds, sample_every,
                                allow_jump_sign=True, p_a=1.0, p_b=1.0,
                                retain_samples=True, sample_sink=None,
                                ncores=1, sweep_counter=None, sweep_slot=0,
                                dequant_max_total_bytes=None,
                                burnin_sample_every=0, slab_w=None,
                                loghet=None, alpha0=-1.0, alpha_skips=None,
                                auto_update="legacy", variance_prior=None,
                                mean_ld=1.0, update_info=None,
                                allowed_until=None, halt=None,
                                live_h2=None, live_p=None, live_k=None,
                                execution_log=None, scale_move=True,
                                d8_spans=None, lr8_score_bits=None):
    """Streaming auto sampler retaining thinned sampled effect vectors.

    Block-diagonal counterpart of :func:`_gibbs_kernel_sample`: global h2/p
    per sweep, ``curr_beta`` stored every ``sample_every`` post-burn-in
    sweeps, no genome-wide LD matrix. Returns
    ``(avg_beta, h2_path, p_path, samples)`` plus ``alpha_path`` when
    ``loghet`` is given. ``burnin_sample_every > 0`` prepends burn-in rows
    (diagnostics only). ``sweep_counter``/``allowed_until``/``halt`` support
    progress and cooperative stopping; unused on the fixed schedule.
    ``scale_move`` adds the joint ``(beta, v)`` scale move after each
    independent-Gibbs update when N is constant within each block (see
    :meth:`ldpred3._auto_updates.AutoUpdater.try_scale_move`).
    """
    if d8_spans is None:
        d8_spans = _prepare_d8_spans((R for R, _ in blocks), burn_in + num_iter)
    plan = _BlockSweep(blocks, ncores, max_total_bytes=dequant_max_total_bytes,
                       d8_spans=d8_spans, lr8_score_bits=lr8_score_bits)
    chain = _SampledChain(
        beta_hat, n, h2, p, all_lowrank=plan.all_lowrank, burn_in=burn_in,
        num_iter=num_iter, seed=seed, h2_bounds=h2_bounds,
        sample_every=sample_every, allow_jump_sign=allow_jump_sign, p_a=p_a,
        p_b=p_b, retain_samples=retain_samples, sample_sink=sample_sink,
        sweep_counter=sweep_counter, sweep_slot=sweep_slot,
        burnin_sample_every=burnin_sample_every, slab_w=slab_w, loghet=loghet,
        alpha0=alpha0, alpha_skips=alpha_skips, auto_update=auto_update, variance_prior=variance_prior,
        mean_ld=mean_ld, update_info=update_info, allowed_until=allowed_until,
        halt=halt, live_h2=live_h2, live_p=live_p, live_k=live_k,
        scale_move=scale_move, scale_groups=((plan, None),))
    beta_hat, n = chain.beta_hat, chain.n
    slab_flags = plan.slab_flags(chain.slab_w)
    try:
        # Pin only after every user-supplied output has been validated, and
        # keep both pinning and scratch allocation inside the try scope.
        # Otherwise an invalid sample_sink (or allocation error) leaks this
        # worker thread's Numba mask into the next chain.
        with _pinned_threads(plan.ncores):
            plan.allocate_scratch()
            _record_sweep_execution(execution_log, plan, ncores)
            for it in range(chain.n_iter_total):
                if not chain.proceed(it):
                    break
                c1, lpo, rkey = chain.prior(it)
                nb_causal, gv = plan.sweep(
                    beta_hat, n, chain.curr_beta, chain.Rb, chain.avg_beta, c1,
                    lpo, False, chain.allow_jump_sign, chain.n_const, chain.n0,
                    it % 100 == 0, int(it >= chain.burn_in),
                    chain.slab_w, slab_flags, rkey)
                flags = chain.after_sweep(it, nb_causal, gv, plan,
                                          plan.rescale)
                if flags is not None:
                    slab_flags = flags
    except _ARITHMETIC_ERRORS as exc:
        error = chain.failure(exc)
        if error is exc:
            raise
        raise error from exc
    return chain.result()


#: Chains per lockstep group. Inference assigns chain ``c`` to slot ``c % 4``
#: of group ``c // 4``; partial groups preserve the full group's slot order.
_LOCKSTEP_SLOTS = 4

#: On by default; ``LDPRED3_INFER_LOCKSTEP=0`` sends inference
#: back to one kernel call per chain. Lockstep and per-chain fits of the same
#: chain differ in float32 rounding, as LDPRED3_LR8_F32_DOT=0 does. On HapMap3+
#: chr1-3 (M2 Pro) four chains run 1.44x the per-chain float32 path at one
#: thread and 1.41x at four; a 16-chain fit on four cores 1.38x. Evidence:
#: benchmarks/results/manual/infer_lockstep_20261012.
_INFER_LOCKSTEP = True


def _gibbs_lockstep_sweep_lr8(U, beta_hat, n, betas, scores, means, c1, lpo,
                              active, sparse, allow_jump_sign, n_const, n0,
                              resync, factor_scale, residual_diag, slab_w,
                              mean_mode, slab_uniform_hint, rkeys, j0, s32,
                              row, nb_out, gv_out, failed, traits=None, slots=(0, 1, 2, 3)):
    """One LR8 block swept for up to four chains at once (float32 projection).

    Row ``ch`` of ``betas``/``means`` (length-k slices of each chain's state),
    of ``scores`` (``factor_scale * U.T @ betas[ch]``) and entries ``ch`` of
    ``c1``, ``lpo``, ``active`` and ``rkeys`` belong to chain slot ``ch``. Each
    int8 row is converted to float32 once and feeds three or four interleaved float32
    projections against the chains' float32 score copies in ``s32`` (a
    ``(len(slots), >= r)`` scratch; unused slots stay zero), so the conversion is
    shared by independent accumulators. Everything else is
    :func:`_gibbs_one_sweep_lowrank` under ``f32_dot`` per chain: the same
    conditional, counter draws, float64 score updates (a changed row widened
    once into ``row``) and genetic variance. A slot's reduction never reads
    another slot, so its value depends on its slot and inputs only, never on
    which other slots are filled. ``nb_out``/``gv_out`` receive each active
    slot's causal count and ``beta' R beta``. A slot whose conditional
    variance underflows to zero (where the per-chain kernel raises
    ``ZeroDivisionError``) is marked in ``failed`` and skipped from then on,
    so it cannot take the other slots down with it.
    """
    # Single-GWAS groups use 1-D arrays. In a mixed group a slot reads
    # its own GWAS row. Numba specializes on ndim outside the hot loop.
    k = betas.shape[1]
    r = U.shape[1]
    C = betas.shape[0]
    if resync:
        for ch in range(C):
            if not active[ch]:
                continue            # a stopped or failed slot is never read
            for c in range(r):
                scores[ch, c] = 0.0
            for j in range(k):
                bj = betas[ch, j]
                if bj != 0.0:
                    fb = factor_scale * bj
                    for c in range(r):
                        scores[ch, c] += U[j, c] * fb
    slab0 = slab_w[0] if k > 0 else 1.0
    slab_uniform = slab_uniform_hint != 0
    if slab_uniform_hint < 0:
        for i in range(1, k):
            if slab_w[i] != slab0:
                slab_uniform = False
                break
    n_const_use = n_const and slab_uniform
    consts = np.empty((4, 4))
    c1_use = np.empty(4)
    last_n = np.empty(4)
    last_c1 = np.empty(4)
    for ch in range(C):
        c1_use[ch] = c1[ch] * slab0 if slab_uniform else c1[ch]
        first_n = (n[0] if n.ndim == 1 else n[traits[ch], 0]) if k else n0
        constant_n = n0 if n.ndim == 1 else first_n
        pv0, psd0, half0, npv0 = _pn_const_scalars(n_const_use, constant_n, c1_use[ch])
        last_n[ch] = first_n
        last_c1[ch] = c1_use[ch] if slab_uniform else c1[ch] * (slab_w[0] if k else 1.0)
        if not n_const_use and k:
            pv0, psd0, half0, npv0 = _pn_const_scalars(True, last_n[ch], last_c1[ch])
        consts[ch, 0] = pv0
        consts[ch, 1] = psd0
        consts[ch, 2] = half0
        consts[ch, 3] = npv0
    for ch in slots:
        live = ch < C and active[ch]
        for c in range(r):
            s32[ch, c] = scores[ch, c] if live else 0.0
    for ch in range(C):
        nb_out[ch] = 0
    # Contiguous 1-D rows keep the interleaved reduction vectorised.
    s0 = s32[0]
    s1 = s32[1]
    s2 = s32[2]
    s3 = s32[3] if len(slots) == 4 else None
    for j in range(k):
        a0 = np.float32(0.0)
        a1 = np.float32(0.0)
        a2 = np.float32(0.0)
        a3 = np.float32(0.0)
        if s3 is None:
            for c in range(r):
                x = np.float32(U[j, c])
                a0 += x * s0[c]
                a1 += x * s1[c]
                a2 += x * s2[c]
        else:
            for c in range(r):
                x = np.float32(U[j, c])
                a0 += x * s0[c]
                a1 += x * s1[c]
                a2 += x * s2[c]
                a3 += x * s3[c]
        widened = False
        for ch in range(C):
            if not active[ch] or failed[ch]:
                continue
            acc32 = a0 if ch == 0 else a1 if ch == 1 else a2 if ch == 2 else a3
            old = betas[ch, j]
            rbj = np.float64(acc32)
            rbj = rbj * factor_scale
            rbj += residual_diag[j] * old
            if beta_hat.ndim == 1:
                bj, nj = beta_hat[j], n[j]
            else:
                trait = traits[ch]
                bj, nj = beta_hat[trait, j], n[trait, j]
            res_beta_j = bj - rbj + old        # full R_jj = 1
            c1j = c1_use[ch] if slab_uniform else c1[ch] * slab_w[j]
            if not n_const_use and (nj != last_n[ch] or c1j != last_c1[ch]):
                last_n[ch] = nj
                last_c1[ch] = c1j
                pv0, psd0, half0, npv0 = _pn_const_scalars(True, nj, c1j)
                consts[ch, 0] = pv0
                consts[ch, 1] = psd0
                consts[ch, 2] = half0
                consts[ch, 3] = npv0
            if consts[ch, 0] == 0.0:
                failed[ch] = 1
                continue
            u = _ctr_uniform(rkeys[ch], j0 + j)
            if mean_mode == 0 and _certainly_null(
                    res_beta_j, u, consts[ch, 3], consts[ch, 0], consts[ch, 2],
                    lpo[ch]):
                new, pm, dc = 0.0, 0.0, 0
            else:
                new, pm, dc, _ = _pn_step(res_beta_j, old, nj, c1j, True,
                                          consts[ch, 0], consts[ch, 1],
                                          consts[ch, 2], consts[ch, 3], lpo[ch],
                                          u, 0.0, sparse, allow_jump_sign,
                                          rkeys[ch], j0 + j)
            if mean_mode < 0:
                means[ch, j] = pm
            elif mean_mode > 0:
                means[ch, j] += pm
            nb_out[ch] += dc
            delta = new - old
            if delta != 0.0:
                if not widened:
                    for c in range(r):
                        row[c] = U[j, c]
                    widened = True
                fd = factor_scale * delta
                for c in range(r):
                    scores[ch, c] += row[c] * fd
                    s32[ch, c] = scores[ch, c]
                betas[ch, j] = new
    for ch in range(C):
        if not active[ch]:
            continue
        gv = 0.0
        for c in range(r):
            gv += scores[ch, c] * scores[ch, c]
        for j in range(k):
            gv += residual_diag[j] * betas[ch, j] * betas[ch, j]
        gv_out[ch] = gv


# Fast math, as for _gibbs_one_sweep_lowrank: the interleaved float32
# projections are the sweep. Inputs are finite (validated factors and states).
_gibbs_lockstep_sweep_lr8_jit = (
    _jit_fastmath_nogil if FAST_MATH else _jit_nogil)(_gibbs_lockstep_sweep_lr8)


def _lockstep_sweep_lr8_all(factors, factor_scales, residual_diags, scores,
                            starts, sizes, beta_hat, n, betas, means, c1, lpo,
                            active, sparse, allow_jump_sign, n_const, n0,
                            resync, nb_by_block, gv_by_block, slab_w,
                            mean_mode, slab_uniform_flags, rkeys, order,
                            bounds, s32_arena, row_arena, failed, traits, slots):
    """Every LR8 block of one lockstep group, one bin of blocks per ``prange`` step.

    ``scores[b]`` is block ``b``'s ``(chains, rank)`` score array and
    ``nb_by_block``/``gv_by_block`` are ``(chains, blocks)``; bin ``t`` owns
    ``s32_arena[t]`` and ``row_arena[t]``, C-contiguous and as wide as the
    widest rank (a block uses the leading columns). Blocks write disjoint
    slices, so the schedule never changes a result.
    """
    for t in prange(bounds.shape[0] - 1):
        s32 = s32_arena[t]
        row = row_arena[t]
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            start = starts[b]
            stop = start + sizes[b]
            _gibbs_lockstep_sweep_lr8_jit(
                factors[b], beta_hat[..., start:stop], n[..., start:stop],
                betas[:, start:stop], scores[b], means[:, start:stop], c1, lpo,
                active, sparse, allow_jump_sign, n_const, n0, resync,
                factor_scales[b], residual_diags[b], slab_w[start:stop],
                mean_mode, slab_uniform_flags[b], rkeys, start, s32, row,
                nb_by_block[:, b], gv_by_block[:, b], failed[t], traits, slots)


_lockstep_sweep_lr8_all_par_jit = _jit_parallel(_lockstep_sweep_lr8_all)
_lockstep_sweep_lr8_all_jit = _jit_nogil(_lockstep_sweep_lr8_all)


def _lockstep_eligible(blocks):
    """Whether inference can run its chains in lockstep on these blocks.

    Needs the default float32 LR8 projection (compiled Numba, fast math), at
    least one C-contiguous int8 factor, and no other low-rank storage; dense
    D8/D32 blocks are swept per chain beside it.
    """
    if not (_INFER_LOCKSTEP and _env_switch_on("LDPRED3_INFER_LOCKSTEP")
            and _lr8_f32_dot_enabled()
            and _active_nogil_dispatcher(_lockstep_sweep_lr8_all_jit)):
        return False
    lr8 = False
    for R, _idx in blocks:
        if isinstance(R, LowRankLD):
            U = np.asarray(R.U)
            if U.dtype != np.int8 or not U.flags.c_contiguous:
                return False
            lr8 = True
    return lr8


class _LockstepBlockSweep:
    """Effect sweeps of one lockstep group: LR8 blocks together, dense per chain."""

    def __init__(self, blocks, ncores, n_chains, d8_spans=None):
        if not _lockstep_eligible(blocks):
            raise ValueError("lockstep needs compiled float32 LR8 projections, "
                             "at least one contiguous LR8 block and no LR32 blocks")
        ordered = sorted(blocks, key=lambda bi: int(np.asarray(bi[1])[0]))
        lr8 = [(R, np.asarray(idx)) for R, idx in ordered
               if isinstance(R, LowRankLD)]
        dense = [(R, idx) for R, idx in ordered if not isinstance(R, LowRankLD)]
        self.n_chains = int(n_chains)
        self.ncores = max(1, int(ncores or 1))
        _warn_thread_cap(self.ncores)
        # Dense blocks keep the per-chain kernels and their own scratch.
        if d8_spans is None:
            d8_spans = _prepare_d8_spans(R for R, _ in dense)
        self.dense = [_BlockSweep(dense, self.ncores, d8_spans=d8_spans)
                      for _ in range(n_chains)] if dense else []
        self.factors = self.residuals = self.scores = None
        self._score_views = []  # Python rescaling must not JIT typed-list iteration.
        for R, _idx in lr8:
            U = np.asarray(R.U).view()
            U.setflags(write=False)
            self.factors = _append_block_array(self.factors, U)
            residual = np.asarray(R.residual_diag).view()
            residual.setflags(write=False)
            self.residuals = _append_block_array(self.residuals, residual)
            score = np.zeros((n_chains, U.shape[1]))
            self._score_views.append(score)
            self.scores = _append_block_array(self.scores, score)
        self.factor_scales = np.asarray([float(R.scale) for R, _ in lr8])
        self.starts = np.asarray([int(idx[0]) for _, idx in lr8], dtype=np.int64)
        self.sizes = np.asarray([int(idx.shape[0]) for _, idx in lr8], dtype=np.int64)
        ranks = np.asarray([R.U.shape[1] for R, _ in lr8], dtype=np.int64)
        self.nb = np.zeros((n_chains, len(lr8)), dtype=np.int64)
        self.gv = np.zeros((n_chains, len(lr8)))
        self.all_lowrank = not dense
        self.parallel = HAVE_NUMBA and self.ncores > 1
        nbins = min(self.ncores, len(lr8)) if self.parallel else 1
        if nbins > 1:
            self.order, self.bounds = _balanced_bins(
                _block_costs(self.sizes, ranks), nbins)
        else:
            self.order = np.arange(len(lr8), dtype=np.int64)
            self.bounds = np.array([0, len(lr8)], dtype=np.int64)
        # Start each bin's next sweep at the blocks most likely still in RAM.
        # Only independent blocks change order. SNPs within a block and the
        # final reduction over block indices keep their original order.
        self._next_order = np.empty_like(self.order)
        for a, b in zip(self.bounds[:-1], self.bounds[1:]):
            self._next_order[a:b] = self.order[a:b][::-1]
        r_max = int(ranks.max())
        nbins = self.bounds.shape[0] - 1
        # Each parallel bin owns its failure flags; reduce after all bins join.
        self.failed = np.zeros((nbins, n_chains), dtype=np.int8)
        # Tuple length specializes the projection loop outside the sweep.
        # Keep a third zero dot for two chains: two dots change float32 rounding.
        self.slots = (0, 1, 2) if n_chains in (2, 3) else (0, 1, 2, 3)
        self.s32_arena = np.zeros((nbins, len(self.slots), r_max), dtype=np.float32)
        self.row_arena = np.zeros((nbins, r_max), dtype=np.float32)

    def slab_flags(self, slab_w):
        """LR8 per-block fixed-prior flags, plus each dense plan's."""
        lr8 = _block_slab_uniform_flags(slab_w, self.starts, self.sizes)
        return lr8, [plan.slab_flags(slab_w) for plan in self.dense]

    def allocate_scratch(self):
        for plan in self.dense:
            plan.allocate_scratch()

    def rescale(self, ch, g):
        """Scale chain ``ch``'s LR8 scores and dense-plan scores by ``g``."""
        for scores in self._score_views:
            scores[ch] *= g
        if self.dense:
            self.dense[ch].rescale(g)

    def sweep(self, beta_hat, n, betas, Rbs, means, c1, lpo, active, sparse,
              allow_jump_sign, n_const, n0, resync, mean_mode, slab_w,
              slab_flags, rkeys, traits=None):
        """Sweep every block for the active chains.

        Returns per-chain ``(K, beta'R beta, error)``: ``error`` is the
        exception that chain's own sweep would have raised, else None.
        """
        lr8_flags, dense_flags = slab_flags
        nb = np.zeros(self.n_chains, dtype=np.int64)
        gv = np.zeros(self.n_chains)
        errors = [None] * self.n_chains
        for ch, plan in enumerate(self.dense):
            if active[ch]:
                try:
                    b_ch = beta_hat if traits is None else beta_hat[traits[ch]]
                    n_ch = n if traits is None else n[traits[ch]]
                    constant_n = n0 if traits is None else n_ch[0]
                    nb[ch], gv[ch] = plan.sweep(
                        b_ch, n_ch, betas[ch], Rbs[ch], means[ch], c1[ch],
                        lpo[ch], sparse, allow_jump_sign, n_const, constant_n, resync,
                        mean_mode, slab_w, dense_flags[ch], rkeys[ch])
                except _ARITHMETIC_ERRORS as exc:
                    errors[ch] = exc
        failed = self.failed
        failed[:] = 0
        driver = (_lockstep_sweep_lr8_all_par_jit if self.parallel
                  else _lockstep_sweep_lr8_all_jit)
        driver(self.factors, self.factor_scales, self.residuals, self.scores,
               self.starts, self.sizes, beta_hat, n, betas, means, c1, lpo,
               active, sparse, allow_jump_sign, n_const, n0, resync, self.nb,
               self.gv, slab_w, mean_mode, lr8_flags, rkeys, self.order,
               self.bounds, self.s32_arena, self.row_arena, failed, traits, self.slots)
        self.order, self._next_order = self._next_order, self.order
        failed = np.any(failed, axis=0)
        for ch in range(self.n_chains):
            if not active[ch] or errors[ch] is not None:
                continue
            if failed[ch]:
                errors[ch] = ZeroDivisionError("division by zero")
                continue
            count, total = _sum_sweep_blocks(self.nb[ch], self.gv[ch])
            nb[ch] += count
            gv[ch] += total
        return nb, gv, errors


def _group_sweep(group, plan, it, beta_hat, n, betas, Rbs, means, c1, lpo,
                 active, allow_jump_sign, n_const, n0, burn_in, slab_w,
                 slab_flags, rkeys, outcomes, chain_failed, traits):
    """Sweep ``it`` of a lockstep group; a failing chain leaves ``active``."""
    for ch, chain in enumerate(group):
        if active[ch]:
            c1[ch], lpo[ch], rkeys[ch] = chain.prior(it)
    nb, gv, errors = plan.sweep(
        beta_hat, n, betas, Rbs, means, c1, lpo, active, False,
        allow_jump_sign, n_const, n0, it % 100 == 0, int(it >= burn_in),
        slab_w, slab_flags, rkeys, traits)
    for ch, chain in enumerate(group):
        if not active[ch]:
            continue
        try:
            if errors[ch] is not None:
                raise errors[ch]
            chain.after_sweep(it, int(nb[ch]), float(gv[ch]),
                              rescale=partial(plan.rescale, ch))
        except _ARITHMETIC_ERRORS as exc:
            error = chain.failure(exc)
            if error is not exc:
                error.__cause__ = exc
            active[ch] = False
            outcomes[ch] = error
            # Publish before the survivors can park at the next checkpoint.
            # Legacy has no update_info record for the dispatcher to inspect.
            if chain_failed is not None:
                chain_failed[chain.sweep_slot] = 1
            # Only divergence drops a chain; any other failure (a Beta draw at
            # its boundary) stops the fit, so stop the group now, not at its end.
            if "diverged" not in str(error):
                raise error


def _gibbs_blocks_stream_sample_group(blocks, beta_hat, n, h2, chains, *,
                                      ncores=1, sweep_gate=None,
                                      chain_failed=None, execution_logs=None, traits=None,
                                      **shared):
    """Run up to four inference chains in lockstep; one outcome per chain.

    ``chains`` holds one dict of per-chain keywords of
    :func:`_gibbs_blocks_stream_sample` each (``p``, ``seed``,
    ``sample_sink``, ``sweep_slot``, ``update_info``, ``live_*``); ``shared``
    holds the rest (fixed slab weights only: no ``loghet``). Each outcome is
    that function's return value, or the exception that ended the chain. A
    diverged chain leaves the others running, as separate chains would; any
    other failure raises at once.
    A mixed group supplies effects and sample sizes as GWAS-by-variant
    matrices and ``traits[ch]`` selects the GWAS for each chain.
    ``sweep_gate``, when given, is held for each group sweep: ``acquire()``
    returns False once the run is halted, which ends every chain there.
    """
    if len(chains) > _LOCKSTEP_SLOTS or not chains:
        raise ValueError(f"a lockstep group holds 1 to {_LOCKSTEP_SLOTS} chains")
    if shared.get("loghet") is not None:
        raise ValueError("lockstep chains need fixed slab weights")
    per_chain = {"p", "seed", "sample_sink", "sweep_slot", "sweep_counter", "update_info",
                 "live_h2", "live_p", "live_k"}
    for spec in chains:
        unsupported = set(spec) - per_chain
        if unsupported:
            raise ValueError("lockstep per-chain options must not override shared "
                             f"settings: {sorted(unsupported)}")
    d8_spans = shared.pop("d8_spans", None)
    if d8_spans is None:
        d8_spans = _prepare_d8_spans((R for R, _ in blocks),
                                     shared["burn_in"] + shared["num_iter"])
    bits = shared.pop("lr8_score_bits", None)
    if bits is None:
        plan = _LockstepBlockSweep(blocks, ncores, len(chains), d8_spans=d8_spans)
    else:
        from ._rust import RustGroupSweep
        plan = RustGroupSweep(blocks, ncores, len(chains), d8_spans, bits)
    beta_hat = np.ascontiguousarray(beta_hat, dtype=np.float64)
    C = len(chains)
    n = np.ascontiguousarray(n, dtype=np.float64)
    if traits is not None:
        traits = np.asarray(traits)
        if (beta_hat.ndim != 2 or n.shape != beta_hat.shape or traits.shape != (C,)
                or traits.dtype.kind not in "iu" or np.any(traits < 0)
                or np.any(traits >= beta_hat.shape[0])):
            raise ValueError("mixed lockstep requires a valid GWAS row per chain for effects and N")
    betas = np.zeros((C, beta_hat.shape[-1]))
    means = np.zeros_like(betas)
    group = []
    for ch, spec in enumerate(chains):
        b_ch = beta_hat if traits is None else beta_hat[traits[ch]]
        n_ch = n if traits is None else n[traits[ch]]
        # Numba lockstep stores dense reductions in a separate per-chain plan.
        scale_groups = ((plan, ch),)
        if bits is None and plan.dense:
            scale_groups += ((plan.dense[ch], None),)
        group.append(_SampledChain(b_ch, n_ch, h2, all_lowrank=plan.all_lowrank,
                                   scale_groups=scale_groups,
                                   curr_beta=betas[ch], avg_beta=means[ch], **(shared | spec)))
    slab_w = group[0].slab_w
    Rbs = [chain.Rb for chain in group]
    outcomes = [None] * C
    active = np.ones(C, dtype=np.bool_)
    slab_flags = plan.slab_flags(slab_w)
    c1 = np.zeros(C)
    lpo = np.zeros(C)
    rkeys = np.zeros(C, dtype=np.uint64)
    n_const, n0 = all(chain.n_const for chain in group), group[0].n0
    allow_jump_sign = group[0].allow_jump_sign
    burn_in = group[0].burn_in
    with _pinned_threads(plan.ncores if HAVE_NUMBA else None):
        plan.allocate_scratch()
        for log in execution_logs or ():
            _record_sweep_execution(log, plan, ncores)
        for it in range(group[0].n_iter_total):
            for ch, chain in enumerate(group):
                if active[ch] and not chain.proceed(it):
                    active[ch] = False
                    outcomes[ch] = chain.result()
            if active.any() and sweep_gate is not None and not sweep_gate.acquire():
                for ch, chain in enumerate(group):
                    if active[ch]:
                        chain.n_done = it       # halted: as at the barrier
                        active[ch] = False
                        outcomes[ch] = chain.result()
            if not active.any():
                break
            try:
                _group_sweep(group, plan, it, beta_hat, n, betas, Rbs, means,
                             c1, lpo, active, allow_jump_sign, n_const, n0,
                             burn_in, slab_w, slab_flags, rkeys, outcomes,
                             chain_failed, traits)
            finally:
                if sweep_gate is not None:
                    sweep_gate.release()
    for ch, chain in enumerate(group):
        if active[ch]:
            outcomes[ch] = chain.result()
    return outcomes


def _gibbs_sampler(corr, beta_hat, n, h2, p, *, burn_in, num_iter, sparse,
                   seed, estimate_hyper, h2_bounds, shrink_corr,
                   warm_start=False, tol=0.0, check_every=50,
                   allow_jump_sign=True, prior_w=None, slab_w=None,
                   _working_ld_out=None, _warm_start_corr=None):
    """Prepare arguments and dispatch to the (optionally JIT-compiled) kernel.

    ``corr`` is dense; callers supply validated, contiguous ``prior_w``.
    With ``warm_start`` the chain is initialised
    from the LDpred3-inf solution; with ``tol`` > 0 the sampler stops early once
    the running estimate converges. Returns ``(avg_beta, h2_path, p_path, count)``.
    """
    beta_hat = np.ascontiguousarray(beta_hat, dtype=np.float64)
    n = np.ascontiguousarray(n, dtype=np.float64)
    h2_min, h2_max = h2_bounds
    if seed is None:
        seed = np.random.SeedSequence().generate_state(1)[0]

    m = beta_hat.shape[0]
    if prior_w is None:
        prior_w = np.ones(m)
    slab_w = _as_slab_weights(slab_w, m)

    if warm_start:
        warm_ld = corr if _warm_start_corr is None else _warm_start_corr
        init_beta = np.ascontiguousarray(
            ldpred3_inf(warm_ld, beta_hat, n, h2, _warm_start=True), dtype=np.float64)
    else:
        init_beta = np.zeros(beta_hat.shape[0])

    # Contiguous float32 LD: row j is column j (symmetric) for the rank-1 update,
    # at half the memory traffic; Rb and the effects stay float64.
    corr = np.ascontiguousarray(corr, dtype=np.float32)

    # Shrink off-diagonal LD (1.0 = none) into a new array, never the caller's.
    if shrink_corr != 1.0:
        corr = corr * np.float32(shrink_corr)
        np.fill_diagonal(corr, np.float32(1.0))
    if _working_ld_out is not None:
        _working_ld_out.append(corr)

    try:
        return _gibbs_kernel_jit(
            corr, beta_hat, n, float(h2), float(p), int(burn_in),
            int(num_iter), bool(sparse), bool(estimate_hyper),
            float(h2_min), float(h2_max), int(seed), init_beta, float(tol),
            int(check_every), bool(allow_jump_sign), prior_w, slab_w,
        )
    except Exception as exc:
        if _DIVERGED_MSG in str(exc):
            raise FloatingPointError(
                _DIVERGED_MSG + ": a standardized effect exceeded 1e3") from exc
        raise
