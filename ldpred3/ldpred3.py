"""LDpred3 samplers for standardized GWAS effects and LD.

The working model is ``beta_hat = R @ beta + noise`` with
``noise ~ N(0, R/N)``. This module provides infinitesimal, fixed point-normal,
auto point-normal, and Laplace-prior fits. Single-block functions take one LD
matrix; :func:`ldpred3_by_blocks` applies them genome-wide. Theory and
references live in ``docs/algorithm.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np

from ._numba import warn_no_numba
from .methods import DEFAULT_AUTO_BURN_IN, DEFAULT_AUTO_NUM_ITER, DEFAULT_AUTO_UPDATE
from .ld_repr import (LowRankLD as _LowRankLD, dense_ld as _dense_ld,
                      _ridge_lowrank)
from ._common import (
    _as_n_vector, _check_h2_p, _finite_control,
    _integer_at_least, _validate_boolean_controls, _validate_seed,
    _validate_iterations, _validate_beta_hat, _validate_ld_shape,
    _validate_blocks, _quantize_dense, _validate_fitted_effects,
    _validate_h2_bounds, validate_block_fitted_effects, genetic_variance,
    _prep_blocks, _prep_corr,
)
from .laplace import ldpred3_laplace
from ._inf import _inf_summary_support, ldpred3_inf
from .diagnostics import deterministic_chain_seeds
from ._sample_size import _sample_size_policy


__all__ = [
    "standardize_betas",
    "ldpred3_inf",
    "ldpred3_grid",
    "ldpred3_auto",
    "ldpred3_laplace",
    "ldpred3_by_blocks",
    "maf_slab_weights",
    "AutoResult",
]


def standardize_betas(beta, beta_se, n_eff):
    """Return standardized marginal effects and their input-scale factors.

    ``beta_std = beta / sqrt(n_eff * beta_se**2 + beta**2)``. ``n_eff`` may be
    scalar or per variant; the second return value maps adjusted effects back
    to the original scale.
    """
    beta = _validate_beta_hat(beta)
    beta_se = np.asarray(beta_se, dtype=float)
    if beta_se.shape != beta.shape or not np.all(np.isfinite(beta_se)):
        raise ValueError("beta_se must be a finite vector matching beta")
    if np.any(beta_se < 0):
        raise ValueError("beta_se must be non-negative")
    n_eff = _as_n_vector(n_eff, beta.size)
    with np.errstate(over="ignore"):
        scale = np.hypot(np.sqrt(n_eff) * beta_se, beta)
    if not np.all(np.isfinite(scale)):
        raise ValueError("beta/SE standardization scale exceeds float64 range")
    # Guard the degenerate beta == 0 and beta_se == 0 case (scale == 0) -> 0.
    beta_std = np.divide(beta, scale, out=np.zeros_like(beta, dtype=float),
                         where=scale > 0)
    return beta_std, scale


def _validate_prior_weights(prior_weights, m, *, allow_all_zero=False):
    """Validate a per-variant inclusion-prior vector before sampler dispatch."""
    if prior_weights is None:
        return None
    try:
        prior_weights = np.asarray(prior_weights, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("prior_weights must be a finite length-m vector") from None
    if prior_weights.shape != (m,):
        raise ValueError("prior_weights must be a length-m vector")
    if not np.all(np.isfinite(prior_weights)):
        raise ValueError("prior_weights must contain only finite values")
    if np.any(prior_weights < 0.0):
        raise ValueError("prior_weights must be non-negative")
    if not allow_all_zero and not np.any(prior_weights > 0.0):
        raise ValueError("prior_weights must contain at least one positive value")
    return np.ascontiguousarray(prior_weights)


def _checked_af(af):
    """``af`` as a float vector, or ``ValueError`` if it is not frequencies."""
    try:
        af = np.asarray(af, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("af must be a finite one-dimensional vector") from None
    if af.ndim != 1 or af.size == 0 or not np.all(np.isfinite(af)):
        raise ValueError("af must be a non-empty finite one-dimensional vector")
    if np.any((af < 0.0) | (af > 1.0)):
        raise ValueError("af must contain values in [0, 1]")
    return af


def maf_slab_weights(af, alpha):
    """Return mean-one weights ``[2f(1-f)]**(1+alpha)``.

    ``alpha=-1`` is uniform. A non-flat prior requires ``0 < af < 1``.
    """
    alpha = _finite_control("alpha", alpha)
    af = _checked_af(af)
    if alpha == -1.0:
        return np.ones_like(af)
    if np.any((af <= 0.0) | (af >= 1.0)):
        raise ValueError("MAF-dependent slab weights require 0 < af < 1")

    # Work on the log scale so ordinary, useful alpha values do not overflow.
    # An extreme alpha/AF combination can still underflow some relative weights
    # to exactly zero; reject that numerical degeneracy instead of silently
    # replacing affected variants with the flat prior.
    het = 2.0 * af * (1.0 - af)
    with np.errstate(over="ignore", invalid="ignore"):
        log_w = (1.0 + alpha) * np.log(het)
    if not np.all(np.isfinite(log_w)):
        raise ValueError("alpha and af produce non-finite slab weights")
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    mean_w = float(np.mean(w))
    if (not np.all(np.isfinite(w)) or np.any(w <= 0.0)
            or not np.isfinite(mean_w) or mean_w <= 0.0):
        raise ValueError("alpha and af produce numerically degenerate slab weights")
    return w / mean_w


from ._kernels import (
    _gibbs_sampler, _gibbs_blocks_stream,
    _gibbs_kernel_jit, _active_nogil_dispatcher,
)


def _single_block_inputs(corr, beta_hat, shrink_corr, by_blocks):
    """Validate one grid or auto block and decide whether LD can stay compact."""
    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    m = beta_hat.shape[0]
    if m == 0:
        raise ValueError("beta_hat must contain at least one variant")
    if by_blocks is None:
        _validate_ld_shape(corr, m)
    lowrank = isinstance(corr, _LowRankLD)
    compact = lowrank or np.asarray(corr).dtype == np.int8
    # A shrunk D8 matrix cannot retain its fixed 1/127 scale.
    return beta_hat, m, compact and (shrink_corr == 1.0 or lowrank)


def _by_blocks_sink(sink, corr, corr_in, *, shrunk=False):
    """Reuse a variance only for the same LD or an explicitly shrunk fit.

    Expanding or dequantising a block changes the matrix checked. A shrunk
    fit must report even near-zero variances so the driver never rechecks
    them against the original LD.
    """
    return sink if sink is not None and (corr is corr_in or shrunk) else None


def _resolve_slab_weights(m, af, alpha, precomputed=None):
    """Per-variant slab scales for the MAF prior; ``None`` when it is flat.

    ``precomputed`` is the genome-wide slice ldpred3_by_blocks passes down.
    Deriving it here from ``af[idx]`` would re-normalise maf_slab_weights to
    mean one over *this block*, cancelling the between-block half of the
    alpha prior.
    """
    if precomputed is not None:
        slab_w = np.ascontiguousarray(precomputed, dtype=float)
        if slab_w.shape != (m,):
            raise ValueError(f"_slab_weights must be a length-{m} vector")
        return slab_w
    if af is None:
        if alpha != -1.0:
            raise ValueError("alpha != -1 requires af")
        return None
    if _finite_control("alpha", alpha) == -1.0:
        # Flat prior: validate af, but build no all-ones vector to discard.
        if _checked_af(af).shape != (m,):
            raise ValueError(f"af must be a length-{m} vector")
        return None
    slab_w = maf_slab_weights(af, alpha)
    if slab_w.shape != (m,):
        raise ValueError(f"af must be a length-{m} vector")
    return slab_w


def _record_grid_support(audits, execution_log):
    """Combine per-block grid support audits; record them or warn once."""
    unassessed = sum(a["n_blocks_unassessed"] for a in audits)
    varying = sum(a["n_blocks_heterogeneous_n"] for a in audits)
    summary = {
        "status": "unverified" if unassessed else "compatible",
        "n_blocks_checked": sum(a["n_blocks_checked"] for a in audits),
        "n_blocks_unassessed": unassessed,
        "n_blocks_heterogeneous_n": varying,
        "max_null_residual": max(a["max_null_residual"] for a in audits),
        "max_dense_size": audits[0]["max_dense_size"],
    }
    if execution_log is not None:
        execution_log["summary_support"] = summary
    elif unassessed > varying:
        warnings.warn(
            "ldpred3_grid: summary support was not assessed for "
            f"{unassessed - varying} of {len(audits)} constant-N LD blocks "
            "(the bounded check covers dense blocks of at most "
            f"{summary['max_dense_size']} variants). A singular block can be "
            "incompatible with the summaries, and indefinite LD can give an "
            "improper posterior.", RuntimeWarning, stacklevel=3)


def ldpred3_grid(corr, beta_hat, n_eff, h2, p, *, burn_in=100, num_iter=400,
                 sparse=False, shrink_corr=1.0, warm_start=False, tol=0.0,
                 check_every=50, allow_jump_sign=True, prior_weights=None,
                 af=None, alpha=-1.0, seed=None, _slab_weights=None,
                 _by_blocks=None, _support_out=None, _block_index=0):
    """Fit one fixed-``(h2, p)`` point-normal grid cell.

    ``corr`` is an ``m x m`` LD matrix; ``beta_hat`` contains standardized
    marginal effects; ``n_eff`` is scalar or per variant. Unequal N on
    correlated variants uses approximate coordinate updates, not exact joint
    posterior conditionals. Pairwise sample overlap is not modelled. The causal slab is
    ``N(0, h2/(m*p) * w_j)`` with the mean-one weights ``w`` of
    :func:`maf_slab_weights` (all ones for the default ``alpha=-1``), so
    ``af`` and ``alpha`` modify slab variance without changing its mean.
    Optional ``prior_weights`` modify inclusion probabilities. The return
    value is the Rao-Blackwellized posterior-mean standardized effect vector;
    with ``sparse`` each draw instead zeros effects whose conditional
    inclusion probability is below 0.5, and the draws are averaged.
    ``allow_jump_sign=True`` (default) permits ordinary conditional draws.
    False opts into zeroing sign-flipping draws: a stability heuristic for
    problematic LD that changes the sampling distribution.

    The chain discards ``burn_in`` sweeps and averages the next ``num_iter``.
    ``warm_start`` starts it from :func:`ldpred3_inf`; ``tol > 0`` stops once
    the running mean's relative RMS change over ``check_every`` retained
    sweeps falls below ``tol``. ``shrink_corr < 1`` scales off-diagonal LD;
    on dense float32 LD it does so on a copy of every block.
    Compact LD (D8, :class:`LowRankLD`) is read in place, including weighted
    priors; low-rank shrinkage stays compact. D8 shrinkage still needs a dense
    float32 copy. Shrinkage warm starts still use the original LD.
    ``seed=None`` draws fresh entropy.

    Dense working LD blocks of at most 128 variants are checked for negative
    eigenvalues after shrinkage. For constant N, summaries outside the column
    space of an assessed singular block are also rejected. A warning reports
    unassessed constant-N blocks (:func:`ldpred3_by_blocks` records these in
    ``execution_log``).
    """
    warn_no_numba()
    _check_h2_p(h2=h2, p=p)
    h2, p = float(h2), float(p)
    burn_in, num_iter, check_every = _validate_iterations(
        burn_in, num_iter, check_every=check_every)
    shrink_corr = _finite_control("shrink_corr", shrink_corr, lower=0.0,
                                  upper=1.0)
    tol = _finite_control("tol", tol, lower=0.0)
    _validate_boolean_controls(sparse=sparse, warm_start=warm_start,
                               allow_jump_sign=allow_jump_sign)
    seed = _validate_seed(seed)
    beta_hat, m, stream_ld = _single_block_inputs(corr, beta_hat, shrink_corr, _by_blocks)
    corr_in = corr
    warm_start_corr = None
    if stream_ld:
        if isinstance(corr, _LowRankLD):
            corr = _ridge_lowrank(corr, 1.0 - shrink_corr)
    else:
        corr = _dense_ld(corr, dtype=np.float32)
        if warm_start:
            warm_start_corr = corr
        corr = _prep_corr(corr, shrink_corr)
    n = _as_n_vector(n_eff, m)
    # The block driver has validated the complete vector; a block may contain
    # only zero weights (the kernel still applies its documented p_j floor).
    prior_weights = _validate_prior_weights(
        prior_weights, m, allow_all_zero=_by_blocks is not None)
    alpha = _finite_control("alpha", alpha)
    slab_w = _resolve_slab_weights(m, af, alpha, _slab_weights)
    # Quantization can make a covariance indefinite, and weak shrinkage can
    # leave it that way. Audit the representation actually read by the kernel.
    from ._likelihood import _check_summary_support
    support = _check_summary_support(
        [(corr, np.arange(m, dtype=np.int64))], beta_hat, n=n,
        model="ldpred3_grid", first_block=_block_index)
    if _support_out is not None:
        _support_out.append(support)
    elif support["n_blocks_unassessed"] > support["n_blocks_heterogeneous_n"]:
        warnings.warn(
            "ldpred3_grid: summary support was not assessed for this "
            f"{m}-variant LD block (the bounded check covers dense blocks "
            f"of at most {support['max_dense_size']} variants). A singular "
            "block can be incompatible with the summaries, and indefinite LD "
            "can give an improper posterior.", RuntimeWarning, stacklevel=2)
    if stream_ld:
        # One block through the legacy global-auto driver: fixed hyper-parameters are
        # just estimate_hyper=False, so h2_bounds is never read.
        avg_beta, _, _, _ = _gibbs_blocks_stream(
            [(corr, np.arange(m, dtype=np.int64))], beta_hat, n, h2, p,
            burn_in=burn_in, num_iter=num_iter, sparse=sparse, seed=seed,
            estimate_hyper=False, h2_bounds=(1e-6, 1.0),
            warm_start=warm_start, tol=tol, check_every=check_every,
            allow_jump_sign=allow_jump_sign, slab_w=slab_w,
            prior_w=prior_weights,
            initial_beta=(ldpred3_inf(corr_in, beta_hat, n, h2, _warm_start=True)
                          if warm_start and corr is not corr_in else None),
        )
    else:
        avg_beta, _, _, _ = _gibbs_sampler(
            corr, beta_hat, n, h2, p,
            burn_in=burn_in, num_iter=num_iter, sparse=sparse, seed=seed,
            estimate_hyper=False, h2_bounds=(1e-6, 1.0), shrink_corr=1.0,
            warm_start=warm_start, tol=tol, check_every=check_every,
            allow_jump_sign=allow_jump_sign, prior_w=prior_weights, slab_w=slab_w,
            _warm_start_corr=warm_start_corr,
        )
    return _validate_fitted_effects(
        corr, avg_beta, "ldpred3_grid",
        _variances_out=_by_blocks_sink(_by_blocks, corr, corr_in,
                                       shrunk=shrink_corr != 1.0),
        _include_near_zero=shrink_corr != 1.0)


@dataclass
class AutoResult:
    """Posterior effects plus sampled ``h2`` and ``p`` summaries.

    For ``independent-gibbs``, ``p_path`` remains the sampled Gibbs-state path
    while ``p_rao_blackwell_path`` is ``E[p | causal indicators]`` and its mean
    is reported as ``p_est``.
    """

    beta_est: np.ndarray = field(repr=False)
    h2_est: float = 0.0
    p_est: float = 0.0
    n_iter: int = 0
    h2_path: np.ndarray = field(default=None, repr=False)
    p_path: np.ndarray = field(default=None, repr=False)
    auto_update: dict = field(default=None, repr=False)
    p_rao_blackwell_path: np.ndarray = field(default=None, repr=False)

    def __repr__(self):
        return (f"AutoResult(h2_est={self.h2_est:.3f}, p_est={self.p_est:.4g}, "
                f"n_iter={self.n_iter}, n_variants={len(self.beta_est)})")


def ldpred3_auto(corr, beta_hat, n_eff, *, h2_init=0.1, p_init=0.02,
                 burn_in=DEFAULT_AUTO_BURN_IN, num_iter=DEFAULT_AUTO_NUM_ITER, shrink_corr=1.0,
                 h2_bounds=(1e-4, 1.0), warm_start=False, tol=0.0,
                 check_every=50, allow_jump_sign=True, prior_weights=None,
                 af=None, alpha=-1.0,
                 seed=None, auto_update=DEFAULT_AUTO_UPDATE, variance_prior=None,
                 scale_move=True, _slab_weights=None,
                 _by_blocks=None):
    """Fit point-normal effects while updating ``h2`` and causal fraction ``p``.

    ``corr``, ``beta_hat`` and ``n_eff`` use the same standardized contract as
    :func:`ldpred3_grid`. Explicit ``auto_update="legacy"`` sets ``h2``
    from realized ``beta.T @ R @ beta`` clipped to ``h2_bounds``. Only uniform
    ``prior_weights`` are valid because the ``p`` update is conjugate for a
    shared inclusion probability. ``af`` and ``alpha`` set MAF-dependent slab
    weights. Returns :class:`AutoResult` with posterior effects and paths.
    ``allow_jump_sign=True`` (default) permits ordinary conditional draws.
    False opts into zeroing sign-flipping draws: a stability heuristic that
    changes the sampling distribution and the causal count used to update p.

    ``h2_init`` and ``p_init`` start the chain. ``burn_in``, ``num_iter``,
    ``shrink_corr``, ``warm_start``, ``tol``, ``check_every`` and ``seed``
    behave as in :func:`ldpred3_grid`.

    Explicit ``auto_update="ldpred2-mle"`` selects tempered causal counts and a
    bootstrapped bounded variance MLE; the default ``"independent-gibbs"`` samples an
    independent slab variance with inverse-gamma ``variance_prior=(shape,
    rate)`` (default ``(2, 0.01/m)``). Both share the streaming effect kernel.
    These modes require fixed alpha here, reject warm starts, early
    stopping and custom h2_bounds, and report their effective controls and
    slab-scale paths in ``AutoResult.auto_update``. MLE is a hybrid estimator,
    not a joint posterior sampler. Independent Gibbs still requires broader calibration beyond the
    known-truth suite.

    ``scale_move=True`` (default) ends each independent-Gibbs sweep with a
    Metropolis-Hastings move ``(beta, v) -> (g beta, g^2 v)``, which keeps
    the posterior invariant and can improve h2 mixing at low
    power. It requires constant N within each LD block. The effective
    setting and acceptance counts are in ``AutoResult.auto_update``.
    """
    warn_no_numba()
    from ._auto_updates import validate_auto_update
    validate_auto_update(auto_update, variance_prior)
    _check_h2_p(h2=h2_init, p=p_init)
    h2_init, p_init = float(h2_init), float(p_init)
    burn_in, num_iter, check_every = _validate_iterations(
        burn_in, num_iter, check_every=check_every)
    shrink_corr = _finite_control("shrink_corr", shrink_corr, lower=0.0,
                                  upper=1.0)
    tol = _finite_control("tol", tol, lower=0.0)
    _validate_boolean_controls(warm_start=warm_start,
                               allow_jump_sign=allow_jump_sign,
                               scale_move=scale_move)
    seed = _validate_seed(seed)
    h2_bounds = _validate_h2_bounds(h2_bounds, h2_init)
    beta_hat, m, stream_ld = _single_block_inputs(corr, beta_hat, shrink_corr, _by_blocks)
    corr_in = corr
    if not stream_ld:
        # Kernels use float32; ``ldpred3_inf`` owns its float64 warm-start copy.
        corr = _dense_ld(corr, dtype=np.float32)
    n = _as_n_vector(n_eff, m)
    # The Beta update for p requires one shared inclusion probability.
    prior_weights = _validate_prior_weights(prior_weights, m)
    if prior_weights is not None:
        if not np.all(prior_weights == prior_weights[0]):
            raise ValueError(
                "non-uniform prior_weights are not supported with ldpred3_auto "
                "(its p-update assumes a shared inclusion probability); use "
                "ldpred3_grid with fixed p, or ldpred3_auto_funct for a learned "
                "per-SNP inclusion prior")
        # Relative weights are scale-free; normalize the uniform case.
        prior_weights = np.ones(m, dtype=np.float64)
    alpha = _finite_control("alpha", alpha)
    slab_w = _resolve_slab_weights(m, af, alpha, _slab_weights)

    if auto_update != "legacy":
        return _auto_sample_result(
            [(corr, np.arange(m))], beta_hat, n, h2_init, p_init,
            burn_in=burn_in, num_iter=num_iter, seed=seed,
            h2_bounds=h2_bounds, allow_jump_sign=allow_jump_sign,
            slab_w=slab_w, alpha=alpha, auto_update=auto_update,
            variance_prior=variance_prior, warm_start=warm_start, tol=tol,
            shrink_corr=shrink_corr, scale_move=scale_move)

    if stream_ld:
        if isinstance(corr, _LowRankLD):
            corr = _ridge_lowrank(corr, 1.0 - shrink_corr)
        # prior_weights is already forced uniform above, i.e. absorbed into p,
        # so the streaming driver's single shared inclusion prior is the same
        # model the dense kernel would fit.
        avg_beta, h2_path, p_path, count = _gibbs_blocks_stream(
            [(corr, np.arange(m, dtype=np.int64))], beta_hat, n, h2_init, p_init,
            burn_in=burn_in, num_iter=num_iter, sparse=False, seed=seed,
            estimate_hyper=True, h2_bounds=h2_bounds,
            warm_start=warm_start, tol=tol, check_every=check_every,
            allow_jump_sign=allow_jump_sign, slab_w=slab_w,
            initial_beta=(ldpred3_inf(corr_in, beta_hat, n, h2_init, _warm_start=True)
                          if warm_start and corr is not corr_in else None),
        )
    else:
        working_ld = [] if shrink_corr != 1.0 else None
        avg_beta, h2_path, p_path, count = _gibbs_sampler(
            corr, beta_hat, n, h2_init, p_init,
            burn_in=burn_in, num_iter=num_iter, sparse=False, seed=seed,
            estimate_hyper=True, h2_bounds=h2_bounds, shrink_corr=shrink_corr,
            warm_start=warm_start, tol=tol, check_every=check_every,
            allow_jump_sign=allow_jump_sign, prior_w=prior_weights, slab_w=slab_w,
            _working_ld_out=working_ld,
        )
        if working_ld is not None:
            corr = working_ld[0]
    avg_beta = _validate_fitted_effects(
        corr, avg_beta, "ldpred3_auto",
        _variances_out=_by_blocks_sink(_by_blocks, corr, corr_in,
                                       shrunk=shrink_corr != 1.0),
        _include_near_zero=shrink_corr != 1.0)
    return AutoResult(
        beta_est=avg_beta,
        h2_est=float(np.mean(h2_path)),
        p_est=float(np.mean(p_path)),
        n_iter=int(count),
        h2_path=h2_path,
        p_path=p_path,
        auto_update={"method": "legacy", "point_summary": "post_burn_in_mean",
                     "h2_bounds": h2_bounds,
                     "n_eff_policy": _sample_size_policy(n, [(corr, np.arange(m))]),
                     "allow_jump_sign": allow_jump_sign,
                     "shrink_corr": shrink_corr},
    )


def _auto_sample_result(blocks, beta_hat, n, h2_init, p_init, *, burn_in,
                        num_iter, seed, h2_bounds, allow_jump_sign, slab_w,
                        alpha, auto_update, variance_prior, warm_start=False,
                        tol=0.0, shrink_corr=1.0, ncores=1, execution_log=None,
                        scale_move=True, lr8_score_bits=None):
    """One auto chain through the shared sampled-inference effect engine."""
    from ._kernels import _gibbs_blocks_stream_sample
    from ._auto_updates import _rao_blackwell_p_path
    from .diagnostics import (_effect_geometry, _ld_psd_status,
                              _single_chain_mixing, _warn_indefinite_gibbs_ld)
    from .ldsc import _mean_ld_score
    if warm_start or tol != 0.0:
        raise ValueError("new auto_update methods do not support warm_start or tol")
    if tuple(h2_bounds) != (1e-4, 1.0):
        raise ValueError("h2_bounds only applies to auto_update='legacy'; new "
                         "methods estimate slab variance independently of realized h2")
    mean_ld = _mean_ld_score(blocks) if auto_update == "ldpred2-mle" else 1.0
    working = _prep_blocks(blocks, shrink_corr)
    info = {"n_eff_policy": _sample_size_policy(n, working)}
    if auto_update == "independent-gibbs":
        from ._likelihood import _check_summary_support
        minima = {}
        info["summary_support"] = _check_summary_support(working, beta_hat, n=n,
                                                         dense_minima=minima)
        info["ld_validity"] = _ld_psd_status(working, support_minima=minima,
                                             max_new_dense_blocks=1)
        _warn_indefinite_gibbs_ld(info["ld_validity"])
    avg, h2p, pp, _ = _gibbs_blocks_stream_sample(
        working, beta_hat, n, h2_init, p_init, burn_in=burn_in,
        num_iter=num_iter, seed=seed, h2_bounds=h2_bounds, sample_every=1,
        allow_jump_sign=allow_jump_sign, retain_samples=False, ncores=ncores,
        slab_w=slab_w, alpha0=alpha, auto_update=auto_update,
        variance_prior=variance_prior, mean_ld=mean_ld, update_info=info,
        execution_log=execution_log, scale_move=scale_move,
        lr8_score_bits=lr8_score_bits)
    variances = genetic_variance(working, avg, ncores=ncores)
    avg = validate_block_fitted_effects(
        working, avg, "ldpred3_auto", _block_variances=variances)
    info["effect_geometry"] = _effect_geometry(avg, beta_hat, float(np.sum(variances)))
    for key in ("variance_path", "expected_h2_path"):
        info[key] = info[key][burn_in:]
    p_post = pp[burn_in:]
    p_rb = None
    if auto_update == "independent-gibbs":
        info["causal_count_path"] = info["causal_count_path"][burn_in:]
        p_rb = _rao_blackwell_p_path(
            info["causal_count_path"], len(beta_hat), *info["p_prior"])
        info["p_rao_blackwell_path"] = p_rb
        info["p_rao_blackwell_path_kind"] = "conditional_mean_given_causal_count"
    p_summary = p_rb if p_rb is not None else p_post
    # The paths the two point estimates average: a single chain's only
    # mixing read (multi-chain fits report rank-normalized diagnostics).
    info["single_chain_mixing"] = _single_chain_mixing(
        {"h2": h2p[burn_in:], "p": p_summary})
    info.update(point_summary="post_burn_in_mean",
                p_point_summary=("rao_blackwellized_post_burn_in_mean"
                                 if p_rb is not None else "post_burn_in_mean"),
                p_path_kind=("sampled_full_conditional"
                             if p_rb is not None else "sampled_update"),
                alpha=float(alpha),
                allow_jump_sign=bool(allow_jump_sign),
                shrink_corr=float(shrink_corr), n_failed=0)
    return AutoResult(beta_est=avg, h2_est=float(np.mean(h2p[burn_in:])),
                      p_est=float(np.mean(p_summary)), n_iter=num_iter,
                      h2_path=h2p[burn_in:], p_path=p_post,
                      p_rao_blackwell_path=p_rb,
                      auto_update=info)


def _quantize_dense_blocks(blocks):
    """Copy float dense blocks onto the int8 grid; leave D8 and LowRank as-is."""
    out = []
    for cb, idx in blocks:
        if isinstance(cb, _LowRankLD) or np.asarray(cb).dtype == np.int8:
            out.append((cb, idx))
            continue
        R = _quantize_dense(cb)
        if R is None:
            raise ValueError(
                "ld_int8=True received malformed LD; keep a valid float32 "
                "block instead")
        out.append((R, idx))
    return out


def ldpred3_by_blocks(blocks, beta_hat, n_eff, method="auto",
                      global_hyper=True, ncores=1, return_result=False,
                      execution_log=None, lr8_score_bits=None, *, fixed_effects=None, **kwargs):
    """Fit indexed LD blocks and return one genome-wide effect vector.

    Each ``(corr, idx)`` block must tile ``beta_hat`` exactly and may use D32,
    D8, LR32 or LR8 storage. ``method`` is ``"auto"``, ``"grid"``, ``"inf"``,
    or ``"laplace"``. Global-auto shares hyperparameters across blocks;
    otherwise each block is fitted separately. ``ncores`` enables safe
    block-level parallelism. Extra keywords pass to the selected model.
    ``execution_log``, when supplied, is filled with resolved workers (or the
    global sampler's pinned block-thread count) and any execution limits.
    Without ``h2``, laplace estimates it once by genome-wide LDSC over every
    row (no chi-square cap), clamps it to the supported range and records the
    value in ``execution_log``. Pass ``h2`` to choose another initialization.
    Per-block fits spawn one deterministic child seed per block from ``seed``,
    so same-size blocks never share an RNG stream. ``method='inf'`` ignores ``seed`` (it is deterministic) and warns if one is passed. ``allow_jump_sign``
    defaults to True for auto/grid. False opts into zeroing sign-flipping
    draws, a stability heuristic that changes the sampling distribution and
    can bias polygenicity; it is not a convergence remedy. ``shrink_corr < 1``
    copies dense float32 LD blocks. Applying the corresponding ridge when
    building the blocks gives the same working LD without the copy. MLE
    count tempering and grid warm starts use the input LD before fit-time
    shrinkage, so their results can differ.

    ``auto_update`` and ``variance_prior`` select the global auto update
    documented by :func:`ldpred3_auto`. ``return_result=True`` returns its
    :class:`AutoResult`, including scalar paths and update provenance, instead
    of the effects alone; it requires ``global_hyper=True`` and ``method``
    ``"auto"``. Pass ``lr8_score_bits=16`` or ``8`` to use the optional Rust
    sweeps on D8, D32 and contiguous LR8. Precision applies to LR8 projections.
    For experimental global Auto with flat-prior leads, see
    :func:`ldpred3_auto_fixed`. With ``fixed_effects`` set, ``return_result=True``
    returns its ``FixedEffectsResult``.
    """
    warn_no_numba()
    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    m = beta_hat.shape[0]
    n = _as_n_vector(n_eff, m)
    _validate_boolean_controls(global_hyper=global_hyper, return_result=return_result)
    if fixed_effects is not None and (method != "auto" or not global_hyper):
        raise ValueError("fixed_effects requires method='auto' and global_hyper=True")
    ncores = _integer_at_least("ncores", ncores, 1)

    if lr8_score_bits is not None:
        from ._rust import require_rust
        require_rust(lr8_score_bits, method, global_hyper)
        if execution_log is None:
            execution_log = {}

    # Validate the complete tiling before any sampler writes a partial result.
    blocks = _validate_blocks(blocks, m, ncores=ncores)

    funcs = {"inf": ldpred3_inf, "grid": ldpred3_grid, "auto": ldpred3_auto,
             "laplace": ldpred3_laplace}
    if method not in funcs:
        raise ValueError(f"method must be one of {sorted(funcs)}")
    if return_result and not (method == "auto" and global_hyper):
        raise ValueError("return_result=True requires global_hyper=True and method='auto'")
    if "auto_update" in kwargs and method != "auto":
        raise ValueError("auto_update requires method='auto'")
    if (method == "auto"
            and kwargs.get("auto_update", DEFAULT_AUTO_UPDATE) != "legacy"
            and not global_hyper):
        raise ValueError("new auto_update methods require global_hyper=True")

    # MAF and inclusion priors are prepared once on the genome-wide scale.
    af = kwargs.pop("af", None)
    alpha = _finite_control("alpha", kwargs.pop("alpha", -1.0))
    prior_weights = kwargs.pop("prior_weights", None)
    if method not in ("auto", "grid") and (af is not None or alpha != -1.0):
        raise ValueError("af/alpha apply only to method='auto' or 'grid'")
    if method not in ("auto", "grid") and prior_weights is not None:
        raise ValueError("prior_weights apply only to method='auto' or method='grid'")
    if af is not None:
        try:
            af = np.asarray(af, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"af must be a finite length-{m} vector") from None
        if (af.shape != (m,) or not np.all(np.isfinite(af))
                or np.any((af < 0.0) | (af > 1.0))):
            raise ValueError(f"af must be a finite length-{m} vector")
    # Validate the numeric combination once before any block can be fitted.
    precomputed = kwargs.pop("_slab_weights", None) if method == "auto" and global_hyper else None
    slab_w = _resolve_slab_weights(m, af, alpha, precomputed)
    prior_weights = _validate_prior_weights(prior_weights, m)

    # Global auto: one fit streams every block in place, so h2 and p are
    # estimated jointly across all variants (as bigsnpr does), not per block.
    if method == "auto" and global_hyper:
        if "h2" in kwargs:
            raise TypeError("method='auto' estimates h2; use h2_init, not h2")
        if prior_weights is not None:
            raise TypeError(
                "unsupported keyword(s) for global_hyper auto: "
                "['prior_weights']. Auto does not support non-uniform inclusion "
                "weights; use method='grid' for prior_weights, or af/alpha for "
                "MAF-dependent auto slab variances")
        blk = list(blocks)
        # The streaming global path needs each block contiguous; _validate_blocks
        # has already proved the blocks are non-empty and cover 0..m-1 exactly.
        for _, idx in blk:
            if not np.array_equal(idx, np.arange(idx[0], idx[0] + idx.shape[0])):
                raise ValueError("global_hyper=True requires contiguous blocks "
                                 "tiling 0..m-1; use global_hyper=False otherwise")
        if fixed_effects is not None:
            from .fixed_effects import _fit_fixed
            controls = {key: kwargs.pop(key) for key in
                        ("c", "c_screen", "p_threshold", "r2_max", "max_per_block", "max_total", "n_ref")
                        if key in kwargs}
            sampler = dict(kwargs, alpha=alpha, ncores=ncores, execution_log=execution_log,
                           lr8_score_bits=lr8_score_bits)
        common = dict(
            burn_in=kwargs.pop("burn_in", DEFAULT_AUTO_BURN_IN),
            num_iter=kwargs.pop("num_iter", DEFAULT_AUTO_NUM_ITER), sparse=False,
            seed=kwargs.pop("seed", None), estimate_hyper=True,
            h2_bounds=kwargs.pop("h2_bounds", (1e-4, 1.0)),
            warm_start=kwargs.pop("warm_start", False),
            tol=kwargs.pop("tol", 0.0), check_every=kwargs.pop("check_every", 50))
        h2_init = kwargs.pop("h2_init", 0.1)
        p_init = kwargs.pop("p_init", 0.02)
        allow_jump_sign = kwargs.pop("allow_jump_sign", True)
        ld_int8 = kwargs.pop("ld_int8", False)
        auto_update = kwargs.pop("auto_update", DEFAULT_AUTO_UPDATE)
        variance_prior = kwargs.pop("variance_prior", None)
        scale_move = kwargs.pop("scale_move", True)
        from ._auto_updates import validate_auto_update
        validate_auto_update(auto_update, variance_prior)
        shrink_corr = _finite_control("shrink_corr", kwargs.pop("shrink_corr", 1.0),
                                      lower=0.0, upper=1.0)
        unsupported = sorted(kwargs)
        if auto_update == "legacy" and shrink_corr != 1.0:
            # Only the no-op value is accepted here.
            unsupported = sorted(unsupported + ["shrink_corr"])
        if unsupported:
            hint = (" shrink_corr is supported globally by independent-gibbs "
                    "and ldpred2-mle, but legacy only honours it with "
                    "global_hyper=False (per-block)."
                    if "shrink_corr" in unsupported else "")
            raise TypeError(
                f"unsupported keyword(s) for global_hyper auto: {unsupported}."
                f"{hint}")
        common["burn_in"], common["num_iter"], common["check_every"] = (
            _validate_iterations(common["burn_in"], common["num_iter"],
                                 check_every=common["check_every"]))
        _check_h2_p(h2=h2_init, p=p_init)
        h2_init, p_init = float(h2_init), float(p_init)
        common["tol"] = _finite_control("tol", common["tol"], lower=0.0)
        _validate_boolean_controls(
            warm_start=common["warm_start"],
            allow_jump_sign=allow_jump_sign,
            ld_int8=ld_int8,
            scale_move=scale_move,
        )
        common["seed"] = _validate_seed(common["seed"])
        common["h2_bounds"] = _validate_h2_bounds(common["h2_bounds"], h2_init)
        # Mixed D8+D32+LR sets fuse by kind in the streaming driver;
        # ld_int8=True on float32 is a one-time quantisation followed by the
        # same in-place path.
        if ld_int8:
            blk = _quantize_dense_blocks(blk)
        if fixed_effects is not None:
            sampler.pop("ld_int8", None)  # quantize the input once, never the Schur complement
            result = _fit_fixed(blk, beta_hat, n, fixed_effects, slab_w, sampler, **controls)
            return result if return_result else result.beta_est
        if auto_update != "legacy":
            result = _auto_sample_result(
                blk, beta_hat, n, h2_init, p_init,
                burn_in=common["burn_in"], num_iter=common["num_iter"],
                seed=common["seed"], h2_bounds=common["h2_bounds"],
                allow_jump_sign=allow_jump_sign, slab_w=slab_w, alpha=alpha,
                auto_update=auto_update, variance_prior=variance_prior,
                warm_start=common["warm_start"], tol=common["tol"],
                shrink_corr=shrink_corr, ncores=ncores,
                execution_log=execution_log, scale_move=scale_move,
                lr8_score_bits=lr8_score_bits)
            if lr8_score_bits is not None:
                result.auto_update["rust"] = execution_log["rust"]
            return result if return_result else result.beta_est
        avg_beta, h2_path, p_path, count = _gibbs_blocks_stream(
            blk, beta_hat, n, h2_init, p_init,
            allow_jump_sign=allow_jump_sign, ncores=ncores,
            slab_w=slab_w, execution_log=execution_log, lr8_score_bits=lr8_score_bits, **common)
        avg_beta = validate_block_fitted_effects(
            blk, avg_beta, "ldpred3_auto", ncores=ncores)
        if return_result:
            return AutoResult(
                beta_est=avg_beta, h2_est=float(np.mean(h2_path)),
                p_est=float(np.mean(p_path)), n_iter=count,
                h2_path=h2_path, p_path=p_path,
                auto_update={"method": "legacy", "point_summary": "post_burn_in_mean",
                             **({"rust": execution_log["rust"]}
                                if lr8_score_bits is not None else {}),
                             "h2_bounds": common["h2_bounds"],
                             "n_eff_policy": _sample_size_policy(n, blk),
                             "allow_jump_sign": bool(allow_jump_sign),
                             "shrink_corr": shrink_corr})
        return avg_beta

    # Total h2 (if given) is split across blocks proportionally to block size.
    total_h2 = kwargs.pop("h2", None)
    if method == "auto" and total_h2 is not None:
        raise TypeError("method='auto' estimates h2; use h2_init, not h2")
    if total_h2 is not None:
        _check_h2_p(h2=total_h2)
        total_h2 = float(total_h2)

    # Fixed-h2 methods require a genome-wide value. Fail before dispatch rather
    # than inventing a per-block default whose implied total scales with the
    # number of blocks.
    if method == "inf" and total_h2 is None:
        raise ValueError(
            "method='inf' needs genome-wide h2: pass h2=..., or estimate it "
            "beforehand (the pipeline/CLI can use ldsc_init=True/--ldsc-init).")
    if method == "grid" and "p" not in kwargs:
        raise ValueError(
            "method='grid' needs the causal fraction p (fixed-hyper-parameter fit): "
            "pass p=..., or use method='auto' to estimate it from the data.")
    if method == "grid" and total_h2 is None:
        raise ValueError(
            "method='grid' needs h2 (fixed-hyper-parameter fit): pass h2=..., "
            "or use method='auto' to estimate it from the data.")

    # laplace's lambda is a plug-in from h2 and per-block guesses are too noisy,
    # so without h2 estimate it once, genome-wide, by LD Score regression.
    if method == "laplace" and total_h2 is None:
        from .ldsc import (LDSC_H2_FLOOR, ld_scores, ldsc_h2,
                           _chisq_from_standardized)
        try:
            ell = ld_scores(blocks)
            chisq = _chisq_from_standardized(beta_hat, n)
            total_h2 = float(ldsc_h2(chisq, ell, n, m_snps=m).h2)
        except Exception as exc:
            raise ValueError(
                "could not estimate a genome-wide h2 for method='laplace' "
                f"({exc}); pass h2=... explicitly") from exc
        if not np.isfinite(total_h2):
            raise ValueError(
                "LD Score regression returned a non-finite h2 for "
                "method='laplace'; pass h2=... explicitly")
        total_h2 = min(max(total_h2, LDSC_H2_FLOOR), 1.0)
        if execution_log is not None:
            execution_log["h2_initialization"] = {
                "source": "genome_wide_ldsc", "chi2_cap": False, "h2": total_h2}

    # method='inf' is a closed-form solver: a seed would otherwise be
    # forwarded as an unexpected keyword and raise TypeError.
    if method == "inf" and (seed := kwargs.pop("seed", None)) is not None:
        _validate_seed(seed)
        warnings.warn(
            "method='inf' is a deterministic closed-form solver and ignores "
            "seed; the same inputs always give the same effects",
            UserWarning,
            stacklevel=2,
        )

    # One child seed per block, in block order: a shared seed would put
    # same-size blocks on bit-identical RNG streams. None keeps random seeding.
    child_seeds = None
    if kwargs.get("seed") is not None:
        child_seeds = deterministic_chain_seeds(
            _validate_seed(kwargs["seed"]), len(blocks))

    # Per-block grid support audits (list.append is atomic across workers).
    grid_support = []

    def _fit_one(i_item):
        i, item = i_item
        corr_block, idx = item
        idx = np.asarray(idx)
        k = idx.shape[0]
        block_kwargs = dict(kwargs)
        if child_seeds is not None:
            block_kwargs["seed"] = int(child_seeds[i])
        if method in ("inf", "grid", "laplace"):
            block_kwargs["h2"] = total_h2 * k / m
        if slab_w is not None and method in ("auto", "grid"):
            # Genome-wide normalised slice, not af[idx] (see _resolve_slab_weights).
            block_kwargs["_slab_weights"] = slab_w[idx]
        if prior_weights is not None and method in ("auto", "grid"):
            block_kwargs["prior_weights"] = prior_weights[idx]
        if method == "grid":
            block_kwargs["_support_out"] = grid_support
            block_kwargs["_block_index"] = i
        # _validate_blocks has already checked this block's LD exactly as the
        # fitter would; the sink collects the fitter's accepted variance.
        variance = []
        try:
            res = funcs[method](corr_block, beta_hat[idx], n[idx],
                                _by_blocks=variance, **block_kwargs)
        except FloatingPointError as exc:
            if method == "laplace":
                raise FloatingPointError(f"LD block {i} (zero-based): {exc}") from exc
            raise
        fitted = res.beta_est if isinstance(res, AutoResult) else res
        return idx, fitted, (variance[0] if variance else None)

    n_blocks = len(blocks)
    parallel = ncores > 1 and n_blocks > 1
    if parallel and method == "inf":
        from .ld import _blas_pool_safe
        parallel = _blas_pool_safe(lowrank=False)
    elif parallel and method in ("grid", "auto"):
        parallel = _active_nogil_dispatcher(_gibbs_kernel_jit)
    elif parallel and method == "laplace":
        from .laplace import _laplace_sweep
        parallel = _active_nogil_dispatcher(_laplace_sweep)
    if ncores > 1 and n_blocks > 1 and not parallel:
        warnings.warn(
            f"ncores={ncores} is unused for method={method!r} per-block fits "
            f"on this runtime (need Numba with a GIL-releasing kernel, or a "
            f"single-thread reentrant BLAS for method='inf'); running "
            f"{n_blocks} blocks serially",
            UserWarning, stacklevel=2)
    if execution_log is not None:
        limits = {}
        if n_blocks < ncores:
            limits["block_count"] = n_blocks
        if ncores > 1 and n_blocks > 1 and not parallel:
            if method == "inf":
                from .ld import _blas_pool_refusal
                limits["blas_safety"] = _blas_pool_refusal(False, honours_pinned=False)[0]
            else:
                limits["nogil_kernel_unavailable"] = True
        execution_log.update(ncores_requested=ncores,
                             ncores_used=min(ncores, n_blocks) if parallel else 1,
                             limits=limits)
    if parallel:
        from concurrent.futures import ThreadPoolExecutor
        workers = min(int(ncores), n_blocks)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            fitted_blocks = list(executor.map(_fit_one, enumerate(blocks)))
    else:
        fitted_blocks = [_fit_one(item) for item in enumerate(blocks)]
    out = np.zeros(m)
    for idx, fitted, _ in fitted_blocks:
        out[idx] = fitted
    if method == "inf":
        _inf_summary_support(blocks, beta_hat, n, out, total_h2, execution_log)
    elif grid_support:
        _record_grid_support(grid_support, execution_log)
    # Every block passed its fitter's postcondition, so ``out`` is finite.
    # Reduce only blocks whose fitter checked a different matrix or offered no
    # value; reusing the rest is sound (see validate_block_fitted_effects).
    # Explicitly shrunk fits always report their working-LD value, including
    # near-zero ones; their original LD must not enter this reduction.
    variances = [variance for _, _, variance in fitted_blocks]
    missing = [i for i, variance in enumerate(variances) if variance is None]
    if missing:
        reduced = genetic_variance(
            [blocks[i] for i in missing], out, ncores=ncores)
        for i, variance in zip(missing, reduced):
            variances[i] = variance
    return validate_block_fitted_effects(
        blocks, out, f"ldpred3_{method}", _block_variances=variances)
