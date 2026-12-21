"""Annotation-informed LDpred3-auto (docs/algorithm.md Equations (11)-(12), Algorithm 3).

``p_j = link(a_j @ theta)`` over standardized annotations, learned by
ridge-logistic IRLS (``learn="eb"``) or an Albert-Chib update
(``learn="probit"``). Both are empirical-Bayes, one-slab models inspired by
SBayesRC (Zheng et al. 2024, Nat Genet), not SBayesRC fits; coefficients
describe the fitted conditional prior, not calibrated biological enrichment.
This is not LDpred-funct (Marquez-Luna et al. 2021, Nat Commun): LDpred-funct
fits its annotation priors with the baseline-LD model outside the sampler,
takes an analytic posterior mean and regularises it by cross-validation,
whereas here the annotation maps are learned inside the Gibbs chain from its
averaged inclusion probabilities. Each LD block is sampled in its
native representation (dense, low-rank, D8, LR8); invalid represented LD or
summaries outside singular LD's support are rejected before sampling.

Annotation storage, the wide-design cache and sparse moments: docs/algorithm.md,
Functional execution and numerical precision.
"""

from __future__ import annotations

from collections import OrderedDict, namedtuple
from dataclasses import dataclass, fields, replace
from contextlib import nullcontext
from hashlib import sha256
from threading import Lock
import inspect
import warnings

import numpy as np

try:
    from scipy.linalg import solve_triangular as _solve_triangular
except ImportError:
    _solve_triangular = None

from ._numba import (HAVE_NUMBA, _jit, _jit_nogil, _jit_parallel, prange,
                     warn_no_numba)
from ._common import (
    norm_cdf as _Phi, norm_ppf as _Phi_inv, _as_n_vector,
    _block_indexer, _validate_beta_hat,
    _validate_iterations, _integer_at_least, _check_h2_p,
    _validate_blocks, _validate_boolean_controls, _validate_funct_chains,
    validate_block_fitted_effects,
    _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D,
)
from .diagnostics import (
    PIPBasicSplitRHat, deterministic_chain_seeds, scalar_mixing,
)
from .ld_repr import LowRankLD, dequantize_ld, _Q8
from .methods import DEFAULT_AUTO_BURN_IN, DEFAULT_AUTO_NUM_ITER
from ._funct_sweep import (
    _make_funct_workspace, _funct_chunk as _funct_chunk_jit,
    _funct_chunk_lowrank as _funct_chunk_lowrank_jit,
    _prepare_funct_groups, _run_funct_groups, _funct_execution, _funct_thread_mask,
    _prepare_funct_spans,
    _schedule_funct_groups, _LOCKSTEP_SLOTS, _make_lockstep_workspace,
    _lockstep_lr8_blocks_jit, _lockstep_lr8_blocks_parallel,
    _sum_block_paths_jit,
    _funct_factor_size,
)
from ._annotation_ops import (
    _can_fuse_annotations, _standardized_rows_jit,
    _annotation_matvec_jit, _annotation_rmatvec_jit,
    _standardized_rows_parallel_jit, _annotation_matvec_parallel_jit,
    _annotation_matvec_rows4_jit, _annotation_matvec_rows4_parallel_jit,
    _row_linear_jit, _rows4_linear_jit, _rows4_linear2_jit,
)
from ._sample_size import block_constant_n
from ._kernels import _effect_diverged, _lr8_f32_dot_enabled
from ._point_normal import _jit_point_normal_dependency
from ._progress import report as _report_progress, validate as _validate_progress
from .rss import validate_dense_psd, validate_summary_support
from ._funct_execution import (DEFAULT_LOCKSTEP_MAX_BYTES, _PIP_TRACE_MAX_SWEEPS,
                               bound_lockstep)
from ._funct_curvature import (SparseAnnotations, _binary_columns, compact_rows,
                               _FitRows, _row_values)

__all__ = ["FunctResult", "ldpred3_auto_funct", "ldpred3_auto_funct_blocks",
           "read_annotations", "read_annotation_panel", "is_annotation_panel",
           "block_constant_n"]

from .annotations import (
    read_annotations, read_annotation_panel, is_annotation_panel,
)


_EMPTY_TRACE = np.empty((0, 1), dtype=np.float32)   # pip_trace disabled sentinel


_DENSE_PSD_MAX_BLOCKS = 4096
_dense_psd_results = OrderedDict()
_dense_psd_lock = Lock()


def _dense_psd_key(payload, scale):
    return (payload.shape, payload.dtype.str, scale, sha256(payload).digest())


def _cached_dense_psd(payload, scale, start):
    """Reuse a successful spectrum check on the exact contiguous D32/D8 block."""
    key = _dense_psd_key(payload, scale)
    with _dense_psd_lock:
        singular = _dense_psd_results.get(key)
        if singular is not None:
            _dense_psd_results.move_to_end(key)
            return singular

    # On a miss, bind the stored digest and eigensolve to one snapshot, even
    # if the caller holds a writable alias. Drop it before LAPACK's workspace.
    snapshot = payload.copy()
    key = _dense_psd_key(snapshot, scale)
    matrix = np.asarray(snapshot, dtype=np.float64)
    del snapshot
    singular = validate_dense_psd(matrix, scale, start)
    with _dense_psd_lock:
        _dense_psd_results[key] = singular
        _dense_psd_results.move_to_end(key)
        if len(_dense_psd_results) > _DENSE_PSD_MAX_BLOCKS:
            _dense_psd_results.popitem(last=False)
    return singular


def _resync_now(done, ns):
    """Resync when ``[done, done+ns)`` crosses a 100-sweep drift boundary.

    The interval test works for any ``theta_every``; ``done % 100`` does not.
    """
    return ((done + ns - 1) // 100) != ((done - 1) // 100)


def _robert_excess(a, rng):
    """Robert's rejection draw of ``Z - a`` for ``Z ~ N(0, 1)`` given ``Z > a``.

    The proposal is ``a + excess`` with ``excess ~ Exp(alpha)`` and
    ``alpha = (a + sqrt(a^2 + 4)) / 2``. Since ``alpha - a = 1 / alpha``, the
    acceptance test and the result use ``excess`` alone: forming
    ``a + excess`` would round the excess away once ``a`` is large. Halving
    each term keeps ``alpha`` finite near max-float. Two uniforms per attempt;
    a NaN bound returns NaN without drawing.
    """
    if a != a:
        return np.nan
    tiny = np.finfo(np.float64).tiny
    alpha = .5 * a + .5 * np.hypot(a, 2.)
    while True:
        excess = -np.log(max(rng.random(), tiny)) / alpha
        if np.log(max(rng.random(), tiny)) <= -.5 * (excess - 1. / alpha) ** 2:
            return max(excess, np.nextafter(0., 1.))


_robert_excess_jit = _jit_point_normal_dependency(_robert_excess)


def _truncnorm_numpy(mu, gamma, rng):
    """Sample N(mu, 1) truncated to (0, inf) where gamma==1, else (-inf, 0).

    A sign fold unifies both tails. Bounds up to five use one inverse-CDF
    uniform each. The approximate CDF and inverse are not exact inverses, so
    a draw on the wrong side of zero is redrawn, not clamped, by the Robert
    rejection sampler that serves the bounds above five. Redraws follow every
    inverse-CDF draw, in row order.
    """
    mu = np.asarray(mu, dtype=np.float64)
    sign = np.where(gamma > 0, 1.0, -1.0)
    centre = sign * mu
    # ``lower=-centre`` makes the inverse-CDF draw truncate at zero.
    lower = -centre
    z = np.empty(mu.shape, dtype=np.float64)
    regular = lower <= 5.0
    redraw = ~regular
    if np.any(regular):
        a = lower[regular]
        lower_cdf = _Phi(a)
        u = rng.random(a.size)
        probability = np.clip(lower_cdf + u * (1.0 - lower_cdf), 1e-12,
                              1.0 - 1e-12)
        value = centre[regular] + _Phi_inv(probability)
        z[regular] = value
        redraw[regular] = ~(value > 0.0)
    for index in np.flatnonzero(redraw):
        z[index] = _robert_excess(lower[index], rng)
    return sign * z


def _truncnorm(mu, gamma, rng, out=None):
    """Albert-Chib truncated normals: the fused kernel on the ordinary vector
    path, else the NumPy oracle, in the same RNG order.

    ``out`` (float64, ``mu.shape``) receives the draws when given. It must not
    alias ``mu``, which both fused passes re-read.
    """
    mu = np.asarray(mu, dtype=np.float64)
    gamma = np.asarray(gamma)
    if (mu.ndim == 1 and gamma.shape == mu.shape
            and isinstance(rng, np.random.Generator)
            and hasattr(_truncnorm_jit, "py_func")):
        return _truncnorm_jit(mu, gamma, rng,
                              np.empty(mu.size) if out is None else out)
    z = _truncnorm_numpy(mu, gamma, rng)
    if out is None:
        return z
    out[...] = z
    return out


@dataclass
class FunctResult:
    """Functional-fit output.

    ``theta`` is per annotation SD, including the intercept. ``theta_sd`` is
    the uncorrected retained-draw SD in learned probit fits. Constant columns
    appear in ``constant_names`` with coefficient zero. ``pip`` is the mean
    conditional inclusion probability over retained sweeps (funct's one-slab
    conditional PIP is already the non-null mass, so it is summed directly,
    never derived as ``1 - null``). PIPs are not calibrated for discovery.
    With the default ``learn="eb"``, PIP-based false discovery rates were
    anti-conservative in simulation. ``posterior_sd`` comes from the first
    two retained effect moments. ``scalar_paths`` retains per-chain post-
    burn-in paths (``h2`` per sweep; ``theta``/``phi`` per update), with
    ``burnin_scalar_paths`` their burn-in companion (``h2`` per burn-in
    sweep, ``theta``/``phi`` per burn-in update; reporting only, never used
    in any estimate), and
    ``mixing`` the rank-R-hat/ESS/MCSE diagnostics over them when
    ``n_chains >= 2``. For empirical-Bayes updates cross-chain agreement on a
    trajectory is stability, not posterior uncertainty. ``diagnostics``
    counts prior-clip bindings, coefficient holds, trust-region step clips,
    float64 curvature retries and all-negative label draws. It also carries
    the collapse screen. ``update_scheme`` records the effective EB scheme.
    """

    beta_est: np.ndarray            # posterior-mean effects
    h2_est: float                   # post-burn-in mean realized SNP heritability
    theta: np.ndarray               # inclusion-map coefficients (incl intercept)
    phi: np.ndarray = None          # variance-map coefficients (if learn_variance)
    annotation_names: list = None   # column labels (incl "intercept")
    theta_sd: np.ndarray = None     # empirical SD of the retained theta draws (probit mode only)
    constant_names: list = None     # constant columns dropped from the design
    basic_split_rhat: object = None # BasicSplitRHatResult when n_chains >= 2
    n_chains: int = 1               # chains the result is pooled over
    pip: np.ndarray = None          # mean conditional PIP over retained sweeps
    posterior_sd: np.ndarray = None # sqrt(max(E[beta^2] - E[beta]^2, 0))
    scalar_paths: dict = None       # {"h2": (C, T), "theta"/"phi": (C, U, K)}
    mixing: dict = None             # {"h2"/"theta"/"phi": ScalarMixing}, n_chains >= 2
    diagnostics: dict = None        # clip/hold/empty-label/update counts
    update_scheme: dict = None      # effective empirical-Bayes scheme record
    burnin_scalar_paths: dict = None  # {"h2": (C, B), "theta"/"phi": (C, U_burn, K)}; reporting only
    burn_in: int = 0                # burn-in sweeps per chain (0 -> no burn-in paths)

    @property
    def sum_pip(self):
        """Total fitted inclusion mass, not a validated causal-variant count."""
        return None if self.pip is None else float(np.sum(self.pip))

    @property
    def mean_pip(self):
        """Fitted inclusion mass per variant."""
        return None if self.pip is None else float(np.mean(self.pip))

    @property
    def enrichment(self):
        """``{name: coefficient}`` for the non-intercept inclusion coefficients.

        Raw link-scale coefficients per annotation SD of the fitted
        conditional prior -- associations, not calibrated biological
        enrichment.
        """
        return self._named(self.theta)

    @property
    def enrichment_sd(self):
        """``{name: draw SD}`` for the inclusion coefficients, or None."""
        return None if self.theta_sd is None else self._named(self.theta_sd)

    def _named(self, values, constants=True):
        names = self.annotation_names or [f"annot_{i}" for i in range(len(values))]
        out = {nm: float(v) for nm, v in zip(names[1:], values[1:])}
        if constants:
            out.update(dict.fromkeys(self.constant_names or (), 0.0))
        return out

    @property
    def annotation_coefficients(self):
        """Named inclusion coefficients; ``enrichment`` is the legacy alias."""
        return self.enrichment

    @property
    def annotation_coefficient_sd(self):
        """Empirical conditional-draw SDs, not calibrated uncertainty intervals."""
        return self.enrichment_sd

    @property
    def annotation_metadata(self):
        """Interpretation required when displaying or comparing coefficients."""
        scheme = self.update_scheme or {}
        return dict(link=scheme.get("inclusion_link"), target="inclusion",
                    scheme="empirical_bayes", units="per_annotation_sd",
                    uncertainty_kind="conditional_draw_sd" if self.theta_sd is not None
                    else "unavailable", biological_enrichment=False)

    @property
    def variance_enrichment(self):
        """``{name: coefficient}`` for the effect-variance map (or None)."""
        return None if self.phi is None else self._named(self.phi, constants=False)

    def __repr__(self):
        items = sorted(self.enrichment.items(), key=lambda kv: -abs(kv[1]))
        top = ", ".join(f"{nm}={c:+.2f}" for nm, c in items[:6])
        more = "" if len(items) <= 6 else f", (+{len(items) - 6} more)"
        out = (f"FunctResult(h2_est={self.h2_est:.3f}, n_variants="
               f"{len(self.beta_est)}, enrichment[{top}{more}]")
        if self.basic_split_rhat is not None:
            r = np.asarray(self.basic_split_rhat.rhat)
            valid = r[~np.isnan(r)]
            frac = float(np.mean(valid > 1.05)) if valid.size else float("nan")
            out += f", rhat>1.05[{frac:.1%} of {valid.size}]"
        return out + ")"


def _sigmoid(x):
    """Vectorised logistic function that stays finite for extreme predictors."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def _sigmoid1(x):
    """Scalar twin of :func:`_sigmoid` for the fused kernels (same formula)."""
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    ex = np.exp(x)
    return ex / (1.0 + ex)


_sigmoid1_jit = _jit(_sigmoid1)


def _phi1(x):
    """Scalar twin of ``_common.norm_cdf`` for the fused kernels (A&S 7.1.26)."""
    z = x / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * abs(z))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
            + t * (-1.453152027 + t * 1.061405429))))
    sign = 1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0)
    erf = sign * (1.0 - poly * np.exp(-z * z))
    return 0.5 * (1.0 + erf)


_phi1_jit = _jit(_phi1)


def _ppf1(p):
    """Scalar Acklam polynomial with the same associations as norm_ppf."""
    a, b, c, d = _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D
    if p < .02425 or p > 1 - .02425:
        q = np.sqrt(-2 * np.log(p if p < .02425 else 1 - p))
        z = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        return z if p < .02425 else -z
    q = p - .5
    r = q*q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


_ppf1_jit = _jit_point_normal_dependency(_ppf1)


def _truncnorm_fused(mu, gamma, rng, out):
    """Fill ``out``; inverse-CDF draws precede the rejection redraws.

    Two passes reproduce :func:`_truncnorm_numpy`'s Generator consumption even
    when inverse-CDF and rejection rows interleave; NaN marks a pending row.
    Each chain owns its RNG; this routine is deliberately serial and uses
    strict arithmetic.
    """
    for j in range(mu.size):
        sign = 1. if gamma[j] > 0 else -1.
        centre = sign * mu[j]
        out[j] = np.nan
        if -centre <= 5.:
            lower_cdf = _phi1_jit(-centre)
            probability = min(max(lower_cdf + rng.random() * (1. - lower_cdf),
                                  1e-12), 1. - 1e-12)
            value = centre + _ppf1_jit(probability)
            if value > 0.:
                out[j] = sign * value
    for j in range(mu.size):
        if out[j] != out[j]:
            sign = 1. if gamma[j] > 0 else -1.
            out[j] = sign * _robert_excess_jit(-sign * mu[j], rng)
    return out


_truncnorm_jit = _jit_point_normal_dependency(_truncnorm_fused)


def _refresh_priors(raw, active_idx, means, scales, theta, phi, h2,
                    learn_variance, use_probit, p_out, slab_out, clip_counts,
                    eta_out=None, s_out=None):
    """Fill ``p_out``/``slab_out`` by docs/algorithm.md Equations (11)-(12).

    ``raw`` is standardized inline, so no genome-length temporary exists.
    Only the sampler sees the clipped ``p``; the coefficient updates use the
    unclipped link. Floor/ceiling bindings of ``p`` are counted in
    ``clip_counts``. Returns the floored normaliser ``max(sum(p*rel), 1e-12)``.
    """
    m = raw.shape[0]
    n_active = active_idx.shape[0]
    total = 0.0
    for j in range(m):
        eta = theta[0]
        for c in range(n_active):
            z = (raw[j, active_idx[c]] - means[c]) / scales[c]
            eta += z * theta[c + 1]
        if eta_out is not None:
            eta_out[j] = eta
        if use_probit:
            p = _phi1_jit(eta)
        else:
            p = _sigmoid1_jit(eta)
        if s_out is not None:
            s_out[j] = p
        if p < 1e-5:
            p = 1e-5
            clip_counts[0] += 1
        elif p > 0.99:
            p = 0.99
            clip_counts[1] += 1
        rel = 1.0
        if learn_variance:
            zeta = phi[0]
            for c in range(n_active):
                z = (raw[j, active_idx[c]] - means[c]) / scales[c]
                zeta += z * phi[c + 1]
            # Clip the centred exponent: phi0 cancels in the normaliser
            # below, and at genome scale it sits under -10, where clipping
            # the absolute log-variance flattened every rel to one value.
            zeta -= phi[0]
            if zeta > 10.0:
                zeta = 10.0
            elif zeta < -10.0:
                zeta = -10.0
            rel = np.exp(zeta)
        p_out[j] = p
        if learn_variance or slab_out.size != 1:
            slab_out[j] = rel
        total += p * rel
    if total <= 1e-12:
        total = 1e-12
    if not learn_variance and slab_out.size == 1:
        slab_out[0] = h2 / total
    else:
        for j in range(m):
            slab_out[j] = h2 * slab_out[j] / total
    return total


_refresh_priors_jit = _jit_nogil(_refresh_priors)


def _refresh_prior_row(j, eta, zeta, learn_variance, use_probit, p_out,
                       rel_out, s_out, eta_out=None):
    """Row ``j`` of :func:`_refresh_priors` from its linear predictors:
    writes the clipped ``p`` and the unnormalised ``rel`` (and, when
    ``s_out`` is genome-length, the unclipped link) and returns the
    (floor, ceiling) clip flags. Same operations as the 1-row kernel.
    ``zeta`` is the centred variance predictor (intercept removed, as in
    the 1-row kernel); callers subtract ``phi[0]``."""
    if use_probit:
        s = _phi1_jit(eta)
    else:
        s = _sigmoid1_jit(eta)
    if s_out.shape[0] > 0:
        s_out[j] = s
    if eta_out is not None:
        eta_out[j] = eta
    p = s
    lo = 0
    hi = 0
    if p < 1e-5:
        p = 1e-5
        lo = 1
    elif p > 0.99:
        p = 0.99
        hi = 1
    rel = 1.0
    if learn_variance:
        if zeta > 10.0:
            zeta = 10.0
        elif zeta < -10.0:
            zeta = -10.0
        rel = np.exp(zeta)
    p_out[j] = p
    if learn_variance or rel_out.size != 1:
        rel_out[j] = rel
    return lo, hi


_refresh_prior_row_jit = _jit_nogil(_refresh_prior_row)


def _refresh_prior_rows4(raw, active_idx, means, scales, theta, phi,
                         learn_variance, use_probit, p_out, slab_out, s_out, j,
                         eta_out=None):
    """Rows ``j..j+3`` of the refresh; returns their clip-flag counts."""
    if learn_variance:
        # One standardization serves both predictors; each retains the strict
        # column order of two separate _rows4_linear calls.
        e0, e1, e2, e3, z0, z1, z2, z3 = _rows4_linear2_jit(
            raw, active_idx, means, scales, theta, phi, j)
    else:
        e0, e1, e2, e3 = _rows4_linear_jit(
            raw, active_idx, means, scales, theta, j)
        z0 = z1 = z2 = z3 = 0.0
    lo0, hi0 = _refresh_prior_row_jit(j, e0, z0 - phi[0], learn_variance, use_probit,
                                      p_out, slab_out, s_out, eta_out)
    lo1, hi1 = _refresh_prior_row_jit(j + 1, e1, z1 - phi[0], learn_variance,
                                      use_probit, p_out, slab_out, s_out, eta_out)
    lo2, hi2 = _refresh_prior_row_jit(j + 2, e2, z2 - phi[0], learn_variance,
                                      use_probit, p_out, slab_out, s_out, eta_out)
    lo3, hi3 = _refresh_prior_row_jit(j + 3, e3, z3 - phi[0], learn_variance,
                                      use_probit, p_out, slab_out, s_out, eta_out)
    return lo0 + lo1 + lo2 + lo3, hi0 + hi1 + hi2 + hi3


_refresh_prior_rows4_jit = _jit_nogil(_refresh_prior_rows4)


def _refresh_prior_tail(raw, active_idx, means, scales, theta, phi, h2,
                        learn_variance, use_probit, p_out, slab_out, s_out,
                        clip_counts, start, eta_out=None):
    """Rows ``start..m-1`` one at a time, then the serial normaliser in row
    order and the slab scaling: the 1-row kernel's closing arithmetic."""
    m = raw.shape[0]
    for j in range(start, m):
        eta = _row_linear_jit(raw, active_idx, means, scales, theta, j)
        zeta = 0.0
        if learn_variance:
            zeta = _row_linear_jit(raw, active_idx, means, scales, phi, j) - phi[0]
        lo, hi = _refresh_prior_row_jit(j, eta, zeta, learn_variance,
                                        use_probit, p_out, slab_out, s_out, eta_out)
        clip_counts[0] += lo
        clip_counts[1] += hi
    total = 0.0
    compact_slab = not learn_variance and slab_out.size == 1
    for j in range(m):
        total += p_out[j] * (1.0 if compact_slab else slab_out[j])
    if total <= 1e-12:
        total = 1e-12
    if compact_slab:
        slab_out[0] = h2 / total
    else:
        for j in range(m):
            slab_out[j] = h2 * slab_out[j] / total
    return total


_refresh_prior_tail_jit = _jit_nogil(_refresh_prior_tail)


def _refresh_priors_rows4(raw, active_idx, means, scales, theta, phi, h2,
                          learn_variance, use_probit, p_out, slab_out, s_out,
                          clip_counts, eta_out=None):
    """Four-row-blocked twin of :func:`_refresh_priors`, bit for bit.

    Each row keeps the 1-row kernel's strict column order
    (``_annotation_ops._rows4_linear``) and the normaliser is the same serial
    row-order sum. A genome-length ``s_out`` also receives the unclipped link,
    which the wide EB Gram reuses for the same theta; length 0 stores nothing.
    """
    m = raw.shape[0]
    end4 = m - m % 4
    for j in range(0, end4, 4):
        lo, hi = _refresh_prior_rows4_jit(
            raw, active_idx, means, scales, theta, phi, learn_variance,
            use_probit, p_out, slab_out, s_out, j, eta_out)
        clip_counts[0] += lo
        clip_counts[1] += hi
    return _refresh_prior_tail_jit(
        raw, active_idx, means, scales, theta, phi, h2, learn_variance,
        use_probit, p_out, slab_out, s_out, clip_counts, end4, eta_out)


_refresh_priors_rows4_jit = _jit_nogil(_refresh_priors_rows4)


def _refresh_priors_rows4_parallel(raw, active_idx, means, scales, theta, phi,
                                   h2, learn_variance, use_probit, p_out,
                                   slab_out, s_out, clip_counts, eta_out=None):
    """Row-parallel twin of :func:`_refresh_priors_rows4` for a chain's idle
    block threads: rows are independent, the clip counts are integer sums and
    the normaliser stays one serial row-order pass, so every output equals
    the serial kernel's for any thread count."""
    m = raw.shape[0]
    end4 = m - m % 4
    n_lo = 0
    n_hi = 0
    for g in prange(end4 // 4):
        lo, hi = _refresh_prior_rows4_jit(
            raw, active_idx, means, scales, theta, phi, learn_variance,
            use_probit, p_out, slab_out, s_out, 4 * g, eta_out)
        n_lo += lo
        n_hi += hi
    clip_counts[0] += n_lo
    clip_counts[1] += n_hi
    return _refresh_prior_tail_jit(
        raw, active_idx, means, scales, theta, phi, h2, learn_variance,
        use_probit, p_out, slab_out, s_out, clip_counts, end4, eta_out)


_refresh_priors_rows4_parallel_jit = _jit_parallel(
    _refresh_priors_rows4_parallel, nogil=True)

_NO_LINK = np.empty(0)          # s_out sentinel: the refresh stores no link


# Rows per partial sum in the fused wide Gram: a fixed partition, so the
# serial and row-parallel kernels add the same partials in the same order
# whatever the thread count.
_GRAM_SUB_ROWS = 4096


def _theta_gram_link(raw, active, means, scales, theta, s, j):
    """``(s_j, W_j)`` of design row ``j`` (the caller forms ``pip_j - s_j``):
    the stored link ``s[j]``, or (``s`` of length 0) the same strict-order
    link recomputed, with ``W_j = max(s_j (1 - s_j), 1e-6)``."""
    if s.shape[0] > 0:
        sj = s[j]
    else:
        sj = _sigmoid1_jit(_row_linear_jit(raw, active, means, scales, theta,
                                           j))
    W = sj * (1.0 - sj)
    if W < 1e-6:
        W = 1e-6
    return sj, W


_theta_gram_link_jit = _jit_nogil(_theta_gram_link)


def _theta_gram_row_range(raw, active, means, scales, theta, lo, r0, r1, s,
                          pip, acc, x32, w32, x64):
    """IRLS row terms of chunk rows ``[r0, r1)`` (design rows ``lo + i``).

    ``acc`` (``2*n_active + 2``) gathers the float64 gradient ``[sum r, X'r]``
    and intercept row ``[sum W, W@X]``, ``r = pip - s``,
    ``W = max(s*(1-s), 1e-6)``; ``x32``/``w32`` receive the float32
    standardized row and ``float32(W)*x32`` for the sgemm, and a non-empty
    ``x64`` the float64 row. ``s`` is the refresh's stored link, or (length 0)
    recomputed in the same strict order, same bits. Rows go four at a time but
    each accumulator adds them in row order, so the sums equal a 1-row loop's.
    """
    n = active.shape[0]
    keep64 = x64.shape[0] > 0
    end4 = r1 - (r1 - r0) % 4
    for i in range(r0, end4, 4):
        j = lo + i
        s0, W0 = _theta_gram_link_jit(raw, active, means, scales, theta, s, j)
        s1, W1 = _theta_gram_link_jit(raw, active, means, scales, theta, s,
                                      j + 1)
        s2, W2 = _theta_gram_link_jit(raw, active, means, scales, theta, s,
                                      j + 2)
        s3, W3 = _theta_gram_link_jit(raw, active, means, scales, theta, s,
                                      j + 3)
        q0 = pip[j] - s0
        q1 = pip[j + 1] - s1
        q2 = pip[j + 2] - s2
        q3 = pip[j + 3] - s3
        f0 = np.float32(W0)
        f1 = np.float32(W1)
        f2 = np.float32(W2)
        f3 = np.float32(W3)
        a = acc[0]
        a += q0
        a += q1
        a += q2
        a += q3
        acc[0] = a
        a = acc[n + 1]
        a += W0
        a += W1
        a += W2
        a += W3
        acc[n + 1] = a
        for c in range(n):
            col = active[c]
            mean = means[c]
            scale = scales[c]
            x0 = (float(raw[j, col]) - mean) / scale
            x1 = (float(raw[j + 1, col]) - mean) / scale
            x2 = (float(raw[j + 2, col]) - mean) / scale
            x3 = (float(raw[j + 3, col]) - mean) / scale
            g = acc[1 + c]
            g += x0 * q0
            g += x1 * q1
            g += x2 * q2
            g += x3 * q3
            acc[1 + c] = g
            h = acc[n + 2 + c]
            h += W0 * x0
            h += W1 * x1
            h += W2 * x2
            h += W3 * x3
            acc[n + 2 + c] = h
            y0 = np.float32(x0)
            y1 = np.float32(x1)
            y2 = np.float32(x2)
            y3 = np.float32(x3)
            x32[i, c] = y0
            x32[i + 1, c] = y1
            x32[i + 2, c] = y2
            x32[i + 3, c] = y3
            w32[i, c] = f0 * y0
            w32[i + 1, c] = f1 * y1
            w32[i + 2, c] = f2 * y2
            w32[i + 3, c] = f3 * y3
            if keep64:
                x64[i, c] = x0
                x64[i + 1, c] = x1
                x64[i + 2, c] = x2
                x64[i + 3, c] = x3
    for i in range(end4, r1):
        j = lo + i
        sj, W = _theta_gram_link_jit(raw, active, means, scales, theta, s, j)
        q = pip[j] - sj
        f = np.float32(W)
        acc[0] += q
        acc[n + 1] += W
        for c in range(n):
            x = (float(raw[j, active[c]]) - means[c]) / scales[c]
            acc[1 + c] += x * q
            acc[n + 2 + c] += W * x
            y = np.float32(x)
            x32[i, c] = y
            w32[i, c] = f * y
            if keep64:
                x64[i, c] = x


_theta_gram_row_range_jit = _jit_nogil(_theta_gram_row_range)


def _theta_gram_fold(part, grad, H):
    """Add the per-sub-block partials into ``grad`` and ``H[0]`` in order."""
    n = grad.shape[0] - 1
    for b in range(part.shape[0]):
        grad[0] += part[b, 0]
        H[0, 0] += part[b, n + 1]
        for c in range(n):
            grad[1 + c] += part[b, 1 + c]
            H[0, 1 + c] += part[b, n + 2 + c]


_theta_gram_fold_jit = _jit_nogil(_theta_gram_fold)


def _theta_gram_rows(raw, active, means, scales, theta, lo, rows, s, pip,
                     grad, H, x32, w32, x64):
    """One raw-row pass of a wide EB Gram chunk (rows ``lo..lo+rows-1``):
    float64 ``grad`` and ``H[0]`` terms plus the float32 sgemm halves, from
    fixed ``_GRAM_SUB_ROWS`` partials folded in order."""
    n = active.shape[0]
    n_sub = (rows + _GRAM_SUB_ROWS - 1) // _GRAM_SUB_ROWS
    part = np.zeros((n_sub, 2 * n + 2))
    for b in prange(n_sub):
        _theta_gram_row_range_jit(
            raw, active, means, scales, theta, lo, b * _GRAM_SUB_ROWS,
            min(rows, (b + 1) * _GRAM_SUB_ROWS), s, pip, part[b], x32, w32,
            x64)
    _theta_gram_fold_jit(part, grad, H)


_theta_gram_rows_jit = _jit_nogil(_theta_gram_rows)
_theta_gram_rows_parallel_jit = _jit_parallel(_theta_gram_rows, nogil=True)

_NO_ROWS64 = np.empty((0, 0))   # x64 sentinel: keep no float64 chunk


# --------------------------------------------------------------------------- #
# A lockstep group's EB map updates in one pass over the design
# --------------------------------------------------------------------------- #
# On the wide streamed EB route the refresh and the Gram row pass mostly read
# and standardize the raw design. A lockstep group's chains share that: each
# element is standardized once and feeds one accumulator per chain, every
# accumulator taking the per-chain kernels' terms in the same order, so each
# chain's p, slab, link, normaliser, gradient and curvature equal those of
# _refresh_priors_rows4 and _theta_gram_rows bit for bit. On 1M x 96 float32
# rows (one thread) the refresh fell 65 -> 33 ns per variant and chain and the
# Gram 134 -> 115.

def _lockstep_refresh_rows(raw, active, means, scales, thetas, live, j0, j1,
                           p_out, slab_out, s_out, clips):
    """Rows ``[j0, j1)`` of the EB refresh (no variance map) for every live slot."""
    n = active.shape[0]
    for j in range(j0, j1):
        e0 = thetas[0, 0]
        e1 = thetas[1, 0]
        e2 = thetas[2, 0]
        e3 = thetas[3, 0]
        for c in range(n):
            x = (float(raw[j, active[c]]) - means[c]) / scales[c]
            e0 += x * thetas[0, c + 1]
            e1 += x * thetas[1, c + 1]
            e2 += x * thetas[2, c + 1]
            e3 += x * thetas[3, c + 1]
        for ch in range(_LOCKSTEP_SLOTS):
            if not live[ch]:
                continue
            # _refresh_prior_row for EB without a variance map, inlined.
            eta = e0 if ch == 0 else e1 if ch == 1 else e2 if ch == 2 else e3
            sj = _sigmoid1_jit(eta)
            s_out[ch, j] = sj
            if sj < 1e-5:
                sj = 1e-5
                clips[ch, 0] += 1
            elif sj > 0.99:
                sj = 0.99
                clips[ch, 1] += 1
            p_out[ch, j] = sj
            if slab_out.shape[1] != 1:
                slab_out[ch, j] = 1.0


_lockstep_refresh_rows_jit = _jit_nogil(_lockstep_refresh_rows)


def _lockstep_refresh(raw, active, means, scales, thetas, h2s, live, p_out,
                      slab_out, s_out, clip_counts, totals):
    """The live slots' EB refresh in one pass over the rows (row blocks under
    ``prange``), then each slot's serial row-order normaliser and slab scale."""
    m = raw.shape[0]
    n_sub = (m + _GRAM_SUB_ROWS - 1) // _GRAM_SUB_ROWS
    clips = np.zeros((n_sub, _LOCKSTEP_SLOTS, 2), dtype=np.int64)
    for b in prange(n_sub):
        _lockstep_refresh_rows_jit(raw, active, means, scales, thetas, live,
                                   b * _GRAM_SUB_ROWS,
                                   min(m, (b + 1) * _GRAM_SUB_ROWS),
                                   p_out, slab_out, s_out, clips[b])
    for ch in range(_LOCKSTEP_SLOTS):
        if not live[ch]:
            continue
        for b in range(n_sub):
            clip_counts[ch, 0] += clips[b, ch, 0]
            clip_counts[ch, 1] += clips[b, ch, 1]
        total = 0.0
        for j in range(m):
            total += p_out[ch, j] * (1.0 if slab_out.shape[1] == 1
                                    else slab_out[ch, j])
        if total <= 1e-12:
            total = 1e-12
        if slab_out.shape[1] == 1:
            slab_out[ch, 0] = h2s[ch] / total
        else:
            for j in range(m):
                slab_out[ch, j] = h2s[ch] * slab_out[ch, j] / total
        totals[ch] = total


_lockstep_refresh_jit = _jit_nogil(_lockstep_refresh)
_lockstep_refresh_parallel_jit = _jit_parallel(_lockstep_refresh, nogil=True)


@_jit_nogil
def _sparse_intercept(centre, theta):
    """Intercept for the uncentered CSR rows Z, where X = Z - 1c'."""
    intercept = theta[0]
    for j in range(centre.size):
        intercept -= centre[j] * theta[j + 1]
    return intercept


@_jit_nogil
def _sparse_refresh_rows(offsets, columns, values, thetas, intercepts, slots,
                         lo, hi, p_out, s_out, eta_out, clips):
    chains = len(slots)
    eta = np.empty(chains)
    scratch = np.empty(256) if hasattr(values, "implicit") else values
    for i in range(lo, hi):
        for c in range(chains):
            eta[c] = intercepts[c]
        start, end = offsets[i], offsets[i + 1]
        data, base = _row_values(values, columns, i, start, end, scratch)
        for pos in range(start, end):
            j = int(columns[pos]) + 1
            x = data[base + (pos - start)]
            for c in range(chains):
                eta[c] += x * thetas[slots[c], j]
        for c in range(chains):
            slot = slots[c]
            s = _sigmoid1_jit(eta[c])
            if eta_out.shape[1]:
                eta_out[slot, i] = eta[c]
            if s_out.shape[1]:
                s_out[slot, i] = s
            p = s
            if p < 1e-5:
                p = 1e-5
                clips[c, 0] += 1
            elif p > 0.99:
                p = 0.99
                clips[c, 1] += 1
            p_out[slot, i] = p


def _sparse_refresh(offsets, columns, values, centre, thetas, h2s, slots,
                    p_out, slab_out, s_out, eta_out, clip_counts, totals):
    """One CSR pass for the live EB maps, then row-order slab normalisers."""
    m = offsets.size - 1
    chains = len(slots)
    intercepts = np.empty(chains)
    for c in range(chains):
        intercepts[c] = _sparse_intercept(centre, thetas[slots[c]])
    parts = (m + _GRAM_SUB_ROWS - 1) // _GRAM_SUB_ROWS
    clips = np.zeros((parts, chains, 2), dtype=np.int64)
    for b in prange(parts):
        lo = b * _GRAM_SUB_ROWS
        _sparse_refresh_rows(offsets, columns, values, thetas, intercepts, slots,
                             lo, min(m, lo + _GRAM_SUB_ROWS), p_out, s_out,
                             eta_out, clips[b])
    for c in range(chains):
        slot = slots[c]
        for b in range(parts):
            clip_counts[slot, 0] += clips[b, c, 0]
            clip_counts[slot, 1] += clips[b, c, 1]
        total = 0.
        for i in range(m):
            total += p_out[slot, i]
        total = max(total, 1e-12)
        slab = h2s[slot] / total
        for i in range(slab_out.shape[1]):
            slab_out[slot, i] = slab
        totals[slot] = total


_sparse_refresh_jit = _jit_nogil(_sparse_refresh)
_sparse_refresh_parallel_jit = _jit_parallel(_sparse_refresh, nogil=True)
_NO_PREDICTORS = _NO_LINK.reshape(1, 0)


def _lockstep_gram_row_range(raw, active, means, scales, lo, r0, r1, s, pip,
                             acc, x32, w32):
    """:func:`_theta_gram_row_range` (stored link, no float64 chunk) for all
    four slots: ``acc[ch]`` takes slot ``ch``'s terms row by row, ``x32`` is
    written once and ``w32[ch]`` per slot. Every slot is computed (an idle
    slot's finite placeholder rows are cheaper than branching); the caller
    folds only the waiting ones."""
    n = active.shape[0]
    for i in range(r0, r1):
        j = lo + i
        s0 = s[0, j]
        s1 = s[1, j]
        s2 = s[2, j]
        s3 = s[3, j]
        W0 = s0 * (1.0 - s0)
        W1 = s1 * (1.0 - s1)
        W2 = s2 * (1.0 - s2)
        W3 = s3 * (1.0 - s3)
        if W0 < 1e-6:
            W0 = 1e-6
        if W1 < 1e-6:
            W1 = 1e-6
        if W2 < 1e-6:
            W2 = 1e-6
        if W3 < 1e-6:
            W3 = 1e-6
        q0 = pip[0, j] - s0
        q1 = pip[1, j] - s1
        q2 = pip[2, j] - s2
        q3 = pip[3, j] - s3
        f0 = np.float32(W0)
        f1 = np.float32(W1)
        f2 = np.float32(W2)
        f3 = np.float32(W3)
        acc[0, 0] += q0
        acc[1, 0] += q1
        acc[2, 0] += q2
        acc[3, 0] += q3
        acc[0, n + 1] += W0
        acc[1, n + 1] += W1
        acc[2, n + 1] += W2
        acc[3, n + 1] += W3
        for c in range(n):
            x = (float(raw[j, active[c]]) - means[c]) / scales[c]
            y = np.float32(x)
            x32[i, c] = y
            acc[0, 1 + c] += x * q0
            acc[1, 1 + c] += x * q1
            acc[2, 1 + c] += x * q2
            acc[3, 1 + c] += x * q3
            acc[0, n + 2 + c] += W0 * x
            acc[1, n + 2 + c] += W1 * x
            acc[2, n + 2 + c] += W2 * x
            acc[3, n + 2 + c] += W3 * x
            w32[0, i, c] = f0 * y
            w32[1, i, c] = f1 * y
            w32[2, i, c] = f2 * y
            w32[3, i, c] = f3 * y


_lockstep_gram_row_range_jit = _jit_nogil(_lockstep_gram_row_range)


def _lockstep_gram_rows(raw, active, means, scales, lo, rows, s, pip, live,
                        grads, H0, x32, w32):
    """One chunk of :func:`_theta_gram_rows` for every live slot, from the same
    fixed ``_GRAM_SUB_ROWS`` partials folded in order; ``H0[ch]`` is row 0 of
    slot ``ch``'s curvature matrix."""
    n = active.shape[0]
    n_sub = (rows + _GRAM_SUB_ROWS - 1) // _GRAM_SUB_ROWS
    part = np.zeros((n_sub, _LOCKSTEP_SLOTS, 2 * n + 2))
    for b in prange(n_sub):
        _lockstep_gram_row_range_jit(
            raw, active, means, scales, lo, b * _GRAM_SUB_ROWS,
            min(rows, (b + 1) * _GRAM_SUB_ROWS), s, pip, part[b], x32, w32)
    for ch in range(_LOCKSTEP_SLOTS):
        if not live[ch]:
            continue
        for b in range(n_sub):
            grads[ch, 0] += part[b, ch, 0]
            H0[ch, 0] += part[b, ch, n + 1]
            for c in range(n):
                grads[ch, 1 + c] += part[b, ch, 1 + c]
                H0[ch, 1 + c] += part[b, ch, n + 2 + c]


_lockstep_gram_rows_jit = _jit_nogil(_lockstep_gram_rows)
_lockstep_gram_rows_parallel_jit = _jit_parallel(_lockstep_gram_rows, nogil=True)


def _refresh_priors_numpy(prep, theta, phi, h2, learn_variance, use_probit,
                          p_out, slab_out, clip_counts, buf, eta_out=None, s_out=None):
    """Chunked-BLAS twin of the fused refresh, for wide designs read from the
    standardized design cache (or a dtype the kernels cannot read); returns
    the floored normaliser like the fused kernel."""
    link = _Phi if use_probit else _sigmoid
    total = 0.0
    compact_slab = not learn_variance and slab_out.size == 1
    # Same reduction order as a genome-length all-ones slab, from one bounded tile.
    ones = np.ones(min(prep.m, _GRAM_CHUNK)) if compact_slab else None
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        eta = Xc @ theta[1:] + theta[0]
        if eta_out is not None:
            eta_out[lo:hi] = eta
        raw_p = link(eta)
        if s_out is not None:
            s_out[lo:hi] = raw_p
        clip_counts[0] += int(np.count_nonzero(raw_p < 1e-5))
        clip_counts[1] += int(np.count_nonzero(raw_p > 0.99))
        p_out[lo:hi] = np.clip(raw_p, 1e-5, 0.99)
        if learn_variance:
            # Centred exponent, as in the fused kernels: phi[0] cancels in
            # the normaliser and must not move the clip window.
            slab_out[lo:hi] = np.exp(np.clip(Xc @ phi[1:], -10, 10))
        elif not compact_slab:
            slab_out[lo:hi] = 1.0
        rel = ones[:hi - lo] if compact_slab else slab_out[lo:hi]
        total += float(p_out[lo:hi] @ rel)
    total = max(total, 1e-12)
    if compact_slab:
        slab_out[0] = h2 / total
    else:
        slab_out *= h2 / total
    return total


def _phi_clip_fraction(prep, phi):
    """Fraction of variants at the ±10 centred-exponent clip under ``phi``.

    One chunked pass at the reported coefficients; the refresh itself does
    not count bindings, and a map clipped flat here is the failure this
    diagnostic exists to make visible.
    """
    if prep.n_active == 0:
        return 0.0  # The intercept cancels, leaving a zero exponent.
    buf = np.empty((min(prep.m, _GRAM_CHUNK), prep.n_active))
    clipped = 0
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        clipped += int(np.count_nonzero(np.abs(Xc @ phi[1:]) >= 10.0))
    return clipped / max(1, prep.m)


def _refresh_priors_dispatch(prep, theta, phi, h2, learn_variance, learn,
                             p_out, slab_out, clip_counts, buf, s_out=None,
                             eta_out=None):
    """Pick the prior-refresh path; returns the floored normaliser
    ``max(sum(p*rel), 1e-12)`` every path divides ``h2`` by.

    Inclusion-only sparse EB uses the CSR design. Narrow designs take the
    1-row fused kernel, wide streamed ones its 4-row twin, and cached wide
    designs or a dtype the kernels cannot read the chunked-BLAS refresh.
    """
    sparse = prep.sparse
    if sparse is not None and learn == "eb" and not learn_variance:
        totals = np.empty(1)
        kernel = (_sparse_refresh_parallel_jit if _use_row_threads(prep, prep.m)
                  else _sparse_refresh_jit)
        kernel(sparse.offsets, sparse.columns, sparse.values, sparse.centre,
               theta[None, :], np.asarray([h2]), (0,), p_out[None, :],
               slab_out[None, :], _NO_PREDICTORS if s_out is None else s_out[None, :],
               _NO_PREDICTORS if eta_out is None else eta_out[None, :],
               clip_counts[None, :], totals)
        return totals[0]
    if not _is_wide(prep) and _can_fuse_annotations(prep.raw):
        return _refresh_priors_jit(
            prep.raw, prep.active_idx, prep.means, prep.scales, theta, phi,
            h2, learn_variance, learn == "probit", p_out, slab_out,
            clip_counts, eta_out, s_out)
    if _streams_raw_rows(prep):
        kernel = (_refresh_priors_rows4_parallel_jit
                  if _use_row_threads(prep, prep.m)
                  else _refresh_priors_rows4_jit)
        return kernel(
            prep.raw, prep.active_idx, prep.means, prep.scales, theta, phi,
            h2, learn_variance, learn == "probit", p_out, slab_out,
            _NO_LINK if s_out is None else s_out, clip_counts, eta_out)
    return _refresh_priors_numpy(prep, theta, phi, h2, learn_variance,
                                 learn == "probit", p_out, slab_out,
                                 clip_counts, buf, eta_out, s_out)


def _standardized_chunk(prep, lo, hi, out):
    """Standardized active columns for rows ``[lo, hi)``.

    Standardization subtracts then divides in float64, elementwise; only
    cross-chunk reduction orders depend on the chunking. With a
    fit-scoped design cache (:func:`_attach_design_cache`) the cached rows
    are returned as a read-only view and ``out`` is left untouched; callers
    use the return value. Otherwise ``out`` is filled and returned.
    """
    if prep.design is not None:
        return prep.design[lo:hi]
    if _can_fuse_annotations(prep.raw):
        kernel = (_standardized_rows_parallel_jit
                  if _use_row_threads(prep, hi - lo) else _standardized_rows_jit)
        kernel(prep.raw, prep.active_idx, prep.means, prep.scales, lo, out)
        return out
    cols = prep.raw[lo:hi, prep.active_idx]
    np.subtract(cols, prep.means, out=out)
    out /= prep.scales
    return out


def _use_row_threads(prep, rows):
    """Whether a row-parallel twin runs: the fit gave this chain more than
    one block thread (``prep.parallel``) and the pass is large enough to
    amortise the launch. The twins are elementwise or row-independent, so
    the choice never changes a bit of output."""
    return prep.parallel and rows * prep.n_active >= _ROW_THREADS_MIN_ELEMENTS


def _design_matvec(prep, coef, out, buf):
    """``out = intercept + X @ coef[1:]`` over standardized chunks."""
    if prep.design is None and _can_fuse_annotations(prep.raw):
        threads = _use_row_threads(prep, prep.m)
        if _is_wide(prep):              # the 4-row twins: same bits per row
            kernel = (_annotation_matvec_rows4_parallel_jit if threads
                      else _annotation_matvec_rows4_jit)
        else:
            kernel = (_annotation_matvec_parallel_jit if threads
                      else _annotation_matvec_jit)
        kernel(prep.raw, prep.active_idx, prep.means, prep.scales, coef, out)
        return out
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        out[lo:hi] = Xc @ coef[1:] + coef[0]
    return out


def _design_rmatvec(prep, vec, out, buf):
    """``out[0] = sum(vec)`` and ``out[1:] = X' vec`` over standardized chunks."""
    if (prep.design is None and _can_fuse_annotations(prep.raw)
            and (not _is_wide(prep) or _WIDE_ROWS_FUSED)):
        _annotation_rmatvec_jit(
            prep.raw, prep.active_idx, prep.means, prep.scales, vec, out)
        return out
    out[:] = 0.0
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        out[0] += float(np.sum(vec[lo:hi]))
        out[1:] += Xc.T @ vec[lo:hi]
    return out


def _design_gram(prep, buf):
    """``G = X'X`` of the standardized active design, accumulated in tiles."""
    n_active = prep.n_active
    gram = np.zeros((n_active, n_active))
    col_sum = np.zeros(n_active)
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        gram += Xc.T @ Xc
        col_sum += np.sum(Xc, axis=0)
    return gram, col_sum


def _gram_float32_halves(prep, wbuf):
    """Two float32 ``(chunk, n_active)`` halves carved from the float64
    ``wbuf`` for the wide EB curvature block, or ``(None, None)``."""
    if not (_GRAM_FLOAT32 and _is_wide(prep)):
        return None, None
    rows = wbuf.shape[0]
    flat = wbuf.reshape(-1).view(np.float32)
    return (flat[:rows * prep.n_active].reshape(rows, prep.n_active),
            flat[rows * prep.n_active:].reshape(rows, prep.n_active))


def _theta_gram_terms(Xc, lo, hi, theta, pip, grad, H, wbuf, x32, w32, link=None):
    """Add rows ``[lo, hi)`` of :func:`_theta_gram_chunked`'s gradient/Hessian."""
    s = _sigmoid(Xc @ theta[1:] + theta[0]) if link is None else link[lo:hi]
    W = np.maximum(s * (1 - s), 1e-6)
    r = pip[lo:hi] - s
    grad[0] += float(np.sum(r))
    grad[1:] += Xc.T @ r
    H[0, 0] += float(np.sum(W))
    if x32 is not None:
        # float32 curvature block: see _GRAM_FLOAT32.
        H[0, 1:] += W @ Xc
        xc32 = x32[:hi - lo]
        np.copyto(xc32, Xc, casting="same_kind")
        WX32 = np.multiply(W.astype(np.float32)[:, None], xc32,
                           out=w32[:hi - lo])
        H[1:, 1:] += xc32.T @ WX32
        return
    WX = np.multiply(W[:, None], Xc, out=wbuf[:hi - lo])
    H[0, 1:] += np.sum(WX, axis=0)
    H[1:, 1:] += Xc.T @ WX


def _phi_gram_terms(Xc, lo, hi, pip, y, gphi, Hphi, wbuf):
    """Add rows ``[lo, hi)`` of the variance map's gradient/Hessian."""
    # The direct weighted-ridge RHS does not need A @ phi: the old
    # coefficient enters only as the damping term in the solve below.
    r = pip[lo:hi] * y[lo:hi]
    gphi[0] += float(np.sum(r))
    gphi[1:] += Xc.T @ r
    PX = np.multiply(pip[lo:hi, None], Xc, out=wbuf[:hi - lo])
    Hphi[0, 0] += float(np.sum(pip[lo:hi]))
    Hphi[0, 1:] += np.sum(PX, axis=0)
    Hphi[1:, 1:] += Xc.T @ PX


def _theta_gram_fused_chunk(prep, lo, hi, theta, pip, grad, H, x32, w32, s,
                            x64, worker=None):
    """Rows ``[lo, hi)`` of the wide streamed EB Gram in one raw-row pass
    plus the chunk's sgemm (see ``_WIDE_ROWS_FUSED``)."""
    rows = hi - lo
    kernel = (_theta_gram_rows_parallel_jit if _use_row_threads(prep, rows)
              else _theta_gram_rows_jit)
    xc32, wc32 = x32[:rows], w32[:rows]
    kernel(prep.raw, prep.active_idx, prep.means, prep.scales, theta, lo,
           rows, _NO_LINK if s is None else s, pip, grad, H, xc32, wc32,
           _NO_ROWS64 if x64 is None else x64[:rows])
    if worker is not None:
        return worker.submit(np.matmul, xc32.T, wc32)
    H[1:, 1:] += xc32.T @ wc32


_GRAM_PIPELINE_MIN_K = 96
_GRAM_PIPELINE_MIN_TILES = 8
_GRAM_PIPELINE_MAX_BYTES = 128 * 1024**2


def _theta_gram_pipelined(prep, theta, pip, grad, H, wbuf, s):
    """Overlap one tile's BLAS product with preparation of the next.

    Reserve one of the chain's threads for BLAS. The caller folds the
    products in order, waiting before either of the two tiles is reused.
    """
    if (not prep.parallel or prep.n_active < _GRAM_PIPELINE_MIN_K
            or prep.m < _GRAM_PIPELINE_MIN_TILES * _GRAM_CHUNK
            or wbuf.nbytes > _GRAM_PIPELINE_MAX_BYTES):
        return False
    import numba
    from concurrent.futures import ThreadPoolExecutor
    threads = numba.get_num_threads()
    if threads < 4:
        return False
    try:
        spare = np.empty_like(wbuf)
    except MemoryError:
        return False
    current = _gram_float32_halves(prep, wbuf)
    other = _gram_float32_halves(prep, spare)
    pending = None
    with _funct_thread_mask(threads - 1), ThreadPoolExecutor(max_workers=1) as worker:
        for lo in range(0, prep.m, _GRAM_CHUNK):
            hi = min(lo + _GRAM_CHUNK, prep.m)
            task = _theta_gram_fused_chunk(prep, lo, hi, theta, pip, grad, H,
                                           *current, s, None, worker)
            if pending is not None:
                H[1:, 1:] += pending.result()
            pending = task
            current, other = other, current
        H[1:, 1:] += pending.result()
    return True


def _theta_gram_chunked(prep, theta, pip, grad, H, buf, wbuf, s=None):
    """Unpenalised IRLS ``grad=A.T@(pip-s)`` and ``H=A.T@diag(W)@A``.

    ``A`` is the intercept-augmented design, ``s=sigmoid(A@theta)`` unclipped
    and ``W=max(s*(1-s), 1e-6)``; the ridge is added by
    :func:`_ridge_newton_step`. Every term is float64 except the wide
    ``X.T@W@X`` block (``_GRAM_FLOAT32``). ``buf``/``wbuf`` are caller-owned
    ``(chunk, n_active)`` scratch. Pipelining adds at most one spare tile. A wide
    streamed design takes one fused row pass per chunk (``_WIDE_ROWS_FUSED``;
    ``buf`` unused), reading the refresh's stored link ``s`` when given.
    """
    grad[:] = 0.0
    H[:] = 0.0
    x32, w32 = _gram_float32_halves(prep, wbuf)
    if x32 is not None and _streams_raw_rows(prep):
        if not _theta_gram_pipelined(prep, theta, pip, grad, H, wbuf, s):
            for lo in range(0, prep.m, _GRAM_CHUNK):
                hi = min(lo + _GRAM_CHUNK, prep.m)
                _theta_gram_fused_chunk(prep, lo, hi, theta, pip, grad, H, x32,
                                        w32, s, None)
        H[1:, 0] = H[0, 1:]
        return
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        _theta_gram_terms(Xc, lo, hi, theta, pip, grad, H, wbuf, x32, w32,
                          s if prep.design is not None else None)
    H[1:, 0] = H[0, 1:]


def _phi_gram_chunked(prep, pip, y, gphi, Hphi, buf, wbuf):
    """The variance map's weighted ridge gradient/Hessian, chunked as above.

    ``gphi=A.T@(pip*y)`` and ``Hphi=A.T@diag(pip)@A``, all float64.
    """
    gphi[:] = 0.0
    Hphi[:] = 0.0
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        _phi_gram_terms(Xc, lo, hi, pip, y, gphi, Hphi, wbuf)
    Hphi[1:, 0] = Hphi[0, 1:]


def _theta_phi_gram_chunked(prep, theta, pip, grad, H, y, gphi, Hphi,
                            buf, wbuf, s=None):
    """Both maps' Grams from one standardized pass over the design.

    Every accumulator receives its per-chunk terms in chunk order with the
    same operations, buffers and shapes, so the outputs equal
    :func:`_theta_gram_chunked` then :func:`_phi_gram_chunked` bit for bit.
    The phi terms overwrite ``wbuf`` (home of the wide float32 halves) only
    after the chunk's theta terms. On the wide streamed route the fused theta
    pass also writes the float64 standardized chunk into ``buf`` for phi.
    """
    grad[:] = 0.0
    H[:] = 0.0
    gphi[:] = 0.0
    Hphi[:] = 0.0
    x32, w32 = _gram_float32_halves(prep, wbuf)
    fused = x32 is not None and _streams_raw_rows(prep)
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        if fused:
            _theta_gram_fused_chunk(prep, lo, hi, theta, pip, grad, H, x32,
                                    w32, s, buf)
            Xc = buf[:hi - lo]
        else:
            Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
            _theta_gram_terms(Xc, lo, hi, theta, pip, grad, H, wbuf, x32, w32,
                              s if prep.design is not None else None)
        _phi_gram_terms(Xc, lo, hi, pip, y, gphi, Hphi, wbuf)
    H[1:, 0] = H[0, 1:]
    Hphi[1:, 0] = Hphi[0, 1:]


# Wide designs (more than _FUSED_REFRESH_MAX_K columns) form the EB curvature
# block X'WX in float32 (one sgemm per chunk, float64 accumulation); gradient,
# intercept row and solve stay float64. _eb_step checks that the damped
# curvature is positive definite. In a test at m=100k, K=60 the float32
# and float64 fixed points agreed to ~1e-14 relative. At m=200k, K=60
# the fit went 11.19 -> 8.54 s;
# across 40 seeded fits theta/h2/PIP/r2 moved by <= 1e-8. Not bit-identical,
# so narrow designs keep the float64 Gram.
_GRAM_FLOAT32 = True

# Wide designs streamed from the raw block (no design cache, e.g. every HM3+
# fit: 1.3M x 97 is 1.0 GB) refresh priors with the 4-row fused twin, which
# also stores the unclipped link s, and build the EB Gram in one raw-row pass
# (fixed _GRAM_SUB_ROWS float64 partials plus the float32 sgemm halves) that
# reads s instead of recomputing X @ theta. This differs from the chunked-BLAS
# route at rounding level only (<= 1e-13 relative on whole fits); the 4-row
# kernels equal the 1-row ones bit for bit, and the row-parallel twins equal
# the serial ones for any thread count.
_WIDE_ROWS_FUSED = True

# A design is wide above this many non-intercept columns (an empirical
# crossover).
_FUSED_REFRESH_MAX_K = 16


def _is_wide(prep):
    """Whether ``prep`` takes the wide paths: the standardized-design cache,
    the float32 Gram and a wide prior refresh (chunked BLAS over the cache,
    else the 4-row fused kernels). One definition, so they switch together
    at more than 16 annotation columns."""
    return prep.n_active > _FUSED_REFRESH_MAX_K


def _streams_raw_rows(prep):
    """Whether a wide ``prep`` streams its raw block through the fused
    4-row refresh and one-pass Gram (no design cache, readable dtype)."""
    return (_WIDE_ROWS_FUSED and prep.design is None
            and _can_fuse_annotations(prep.raw))


def _cached_eb_predictors(prep):
    """Store the current predictor/link within the price of one design tile.

    Cached rows need no standardization scratch. Two float64 vectors may
    use that budget; larger pairs fall back to recomputing in chunks.
    """
    tile_size = min(prep.m, _GRAM_CHUNK) * prep.n_active
    if prep.design is not None and 2 * prep.m <= tile_size:
        try:
            return np.empty((2, prep.m))
        except MemoryError:
            pass
    return None, None


def _needs_design_chunk(prep, learn, learn_theta, learn_variance):
    """Whether a chain needs the float64 ``(chunk, n_active)`` design buffer.

    The wide streamed EB route standardizes inside its fused kernels; only
    the phi Gram, the probit precision Gram and the float64 (non-
    ``_GRAM_FLOAT32``) EB Gram still read a standardized float64 chunk.
    """
    if prep.sparse is not None:
        return False
    if not (_is_wide(prep) and _streams_raw_rows(prep)):
        return True
    if learn_variance:
        return True
    return learn_theta and (learn == "probit" or not _GRAM_FLOAT32)


_GRAM_CHUNK = 65_536

# Smallest standardize/matvec pass (rows x active columns) handed to the
# row-parallel twins: on 4 threads the standardize twin broke even at 65,536
# elements (0.92x) and won 2.8x at 262,144.
_ROW_THREADS_MIN_ELEMENTS = 1 << 17


_PROBIT_GRAM_MAX_BYTES = 8 * 1024 * 1024
_PROBIT_GRAM_MIN_WORK = 250_000
_PROBIT_GRAM_MIN_UPDATES = 2
# Small general solves beat SciPy call overhead; use triangular solves for
# wider maps (the solve-only crossover was K=24 on single-threaded Accelerate).
_PROBIT_TRIANGULAR_MIN_K = 32


class _ProbitGramCache:
    """Mutable decision holder riding on the frozen prepared annotations."""

    __slots__ = ("decided", "chol", "lock")

    def __init__(self):
        self.decided = False
        self.chol = None
        self.lock = Lock()


def _probit_gram_is_worthwhile(m, k, n_updates):
    """Share the fixed factor when more than one update can use it."""
    return (m > 0 and k > 0 and 8 * k * k <= _PROBIT_GRAM_MAX_BYTES
            and n_updates >= _PROBIT_GRAM_MIN_UPDATES)


def _build_probit_cholesky(prep, ridge, pen, buf):
    """Cholesky of the probit precision ``A'A + ridge*diag(pen) + jitter``.

    ``A'A`` is the intercept-augmented Gram: ``m`` on the intercept diagonal,
    the standardized column sums on the intercept row/column, and the tiled
    ``X'X`` on the active block.
    """
    gram, col_sum = _design_gram(prep, buf)
    K = prep.K
    prec = np.zeros((K, K))
    prec[0, 0] = float(prep.m)
    prec[0, 1:] = col_sum
    prec[1:, 0] = col_sum
    prec[1:, 1:] = gram
    prec += ridge * np.diag(pen) + 1e-6 * np.eye(K)
    return np.linalg.cholesky(prec)


def _probit_precision_cholesky(prep, ridge, pen, buf):
    """Frozen-precision Cholesky, cached once behind the worthwhileness gate.

    The design, ridge and penalty are fixed for the whole fit, so the
    precision and its Cholesky are identical at every update; when the gate
    passes, the O(M K^2) Gram and the O(K^3) factorization are built once.
    The EB IRLS Hessian depends on the current PIPs and is never cached.
    """
    cache = prep.gram_cache
    if cache is None:
        return _build_probit_cholesky(prep, ridge, pen, buf)
    if not cache.decided:
        with cache.lock:
            if not cache.decided and _probit_gram_is_worthwhile(
                    prep.m, prep.K, prep.planned_theta_updates):
                try:
                    cache.chol = _build_probit_cholesky(prep, ridge, pen, buf)
                except MemoryError:
                    cache.chol = None
            cache.decided = True
    if cache.chol is not None:
        return cache.chol
    return _build_probit_cholesky(prep, ridge, pen, buf)


@_jit_nogil
def _eb_objective_rows(raw, active, means, scales, pip, theta):
    """Stream the Bernoulli objective without a standardized design buffer."""
    total = 0.0
    for j in range(raw.shape[0]):
        eta = _row_linear_jit(raw, active, means, scales, theta, j)
        total += pip[j] * eta - np.logaddexp(0.0, eta)
    return total


@_jit_nogil
def _eb_objective_pair_rows(raw, active, means, scales, pip, first, second):
    """Two objective values from one standardized pass, in the original sum order.

    The base and first trial share every annotation value. Four rows in
    flight hide the predictor's accumulation latency; each predictor and
    each objective still use exactly the scalar oracle's operations.
    """
    total0, total1 = 0.0, 0.0
    end = raw.shape[0] // 4 * 4
    for j in range(0, end, 4):
        a, b, c, d, e, f, g, h = _rows4_linear2_jit(
            raw, active, means, scales, first, second, j)
        for offset, eta0, eta1 in ((0, a, e), (1, b, f), (2, c, g), (3, d, h)):
            total0 += pip[j + offset] * eta0 - np.logaddexp(0.0, eta0)
            total1 += pip[j + offset] * eta1 - np.logaddexp(0.0, eta1)
    for j in range(end, raw.shape[0]):
        eta0 = _row_linear_jit(raw, active, means, scales, first, j)
        eta1 = _row_linear_jit(raw, active, means, scales, second, j)
        total0 += pip[j] * eta0 - np.logaddexp(0.0, eta0)
        total1 += pip[j] * eta1 - np.logaddexp(0.0, eta1)
    return total0, total1


def _eb_objective_tiles(raw, active, means, scales, pip, first, second):
    """Evaluate the terms in parallel, then add them in the serial scan's order.

    Armijo can turn on the last bit. Carry both sums across tiles, retaining
    at most 1 MiB of terms per chain. A backtrack needs only one predictor.
    """
    m = raw.shape[0]
    n = min(m, _GRAM_CHUNK)
    left = np.empty(n)
    right = np.empty(0 if second is None else n)
    total0, total1 = 0., 0.
    for lo in range(0, m, _GRAM_CHUNK):
        rows = min(m - lo, _GRAM_CHUNK)
        for g in prange(rows // 4):
            i = 4 * np.int64(g)
            j = lo + i
            if second is None:
                eta = _rows4_linear_jit(raw, active, means, scales, first, j)
                for t in range(4):
                    left[i+t] = pip[j+t] * eta[t] - np.logaddexp(0., eta[t])
            else:
                pair = _rows4_linear2_jit(raw, active, means, scales, first, second, j)
                for t in range(4):
                    left[i+t] = pip[j+t] * pair[t] - np.logaddexp(0., pair[t])
                    right[i+t] = pip[j+t] * pair[t+4] - np.logaddexp(0., pair[t+4])
        for i in range(rows // 4 * 4):
            total0 += left[i]
            if second is not None:
                total1 += right[i]
        for j in range(lo + rows // 4 * 4, lo + rows):
            a = _row_linear_jit(raw, active, means, scales, first, j)
            total0 += pip[j] * a - np.logaddexp(0., a)
            if second is not None:
                b = _row_linear_jit(raw, active, means, scales, second, j)
                total1 += pip[j] * b - np.logaddexp(0., b)
    return total0, total1


_eb_parallel_objectives = _jit_parallel(_eb_objective_tiles, nogil=True)


@_jit_nogil
def _compact_objective_rows(offsets, columns, implicit, starts, source, pip, first,
                            second, intercept0, intercept1, lo, hi, next_link):
    """:func:`_sparse_objective_rows` decoding each value into both predictors.

    ``source`` is the continuous array, or any valid stand-in when it is empty;
    the speculative read is clamped in bounds and kept only for a zero
    implicit value.
    """
    total0, total1 = 0., 0.
    last = source.size - 1
    for i in range(lo, hi):
        eta0, eta1 = intercept0, intercept1
        nc = starts[i]
        for pos in range(offsets[i], offsets[i + 1]):
            j = int(columns[pos]) + 1
            x = implicit[j - 1]
            take = x == 0.
            v = source[min(nc, last)]
            x = v if take else x
            nc += take
            eta0 += x * first[j]
            if second is not None:
                eta1 += x * second[j]
        total0 += pip[i] * eta0 - np.logaddexp(0., eta0)
        if second is not None:
            total1 += pip[i] * eta1 - np.logaddexp(0., eta1)
            if next_link is not None:
                next_link[i] = _sigmoid1_jit(eta1)
    return total0, total1


@_jit_nogil
def _sparse_objective_rows(offsets, columns, values, pip, first, second,
                           intercept0, intercept1, lo, hi, next_link=None):
    if hasattr(values, "implicit"):
        if values.continuous.size:
            return _compact_objective_rows(
                offsets, columns, values.implicit, values.starts, values.continuous, pip,
                first, second, intercept0, intercept1, lo, hi, next_link)
        return _compact_objective_rows(
            offsets, columns, values.implicit, values.starts, values.implicit, pip,
            first, second, intercept0, intercept1, lo, hi, next_link)
    total0, total1 = 0., 0.
    for i in range(lo, hi):
        eta0, eta1 = intercept0, intercept1
        for pos in range(offsets[i], offsets[i + 1]):
            j = int(columns[pos]) + 1
            x = values[pos]
            eta0 += x * first[j]
            if second is not None:
                eta1 += x * second[j]
        total0 += pip[i] * eta0 - np.logaddexp(0., eta0)
        if second is not None:
            total1 += pip[i] * eta1 - np.logaddexp(0., eta1)
            if next_link is not None:
                next_link[i] = _sigmoid1_jit(eta1)
    return total0, total1


@_jit_nogil
def _replay_link(link, prior):
    """Match the sparse refresh's clipping and serial normaliser exactly."""
    total = 0.
    lo = hi = 0
    for i in range(len(link)):
        p = link[i]
        if p < 1e-5:
            lo += 1
            p = 1e-5
        elif p > 0.99:
            hi += 1
            p = 0.99
        prior[i] = p
        total += p
    return max(total, 1e-12), np.array([lo, hi], dtype=np.int64)


def _sparse_objectives(offsets, columns, values, centre, pip, first, second, next_link=None):
    """One or two full objectives, with the same reduction on all threads."""
    intercept0 = _sparse_intercept(centre, first)
    intercept1 = 0. if second is None else _sparse_intercept(centre, second)
    parts = (pip.size + _GRAM_SUB_ROWS - 1) // _GRAM_SUB_ROWS
    totals = np.empty((parts, 2))
    for b in prange(parts):
        lo = b * _GRAM_SUB_ROWS
        t0, t1 = _sparse_objective_rows(
            offsets, columns, values, pip, first, second, intercept0, intercept1,
            lo, min(pip.size, lo + _GRAM_SUB_ROWS), next_link)
        totals[b, 0], totals[b, 1] = t0, t1
    total0, total1 = 0., 0.
    for b in range(parts):
        total0 += totals[b, 0]
        total1 += totals[b, 1]
    return total0, total1


_sparse_objectives_jit = _jit_nogil(_sparse_objectives)
_sparse_objectives_parallel_jit = _jit_parallel(_sparse_objectives, nogil=True)


def _eb_sparse_objectives(prep, pip, first, second=None, next_link=None):
    sparse = prep.sparse
    kernel = (_sparse_objectives_parallel_jit if _use_row_threads(prep, prep.m)
              else _sparse_objectives_jit)
    return kernel(sparse.offsets, sparse.columns, sparse.values, sparse.centre,
                  pip, first, second, next_link)


def _eb_objective(prep, pip, theta, ridge, pen, buf, predictor=None):
    """The penalised Equation (11a) objective at ``theta``, chunked.

    ``sum_j [pip_j*eta_j - log(1 + exp(eta_j))] - (ridge/2)*sum(pen*theta^2)``
    with ``eta = A@theta``: the function whose gradient and curvature
    :func:`_theta_gram_chunked` forms, used to accept or shrink every step.
    """
    total = -0.5 * ridge * float(np.sum(pen * theta * theta))
    if prep.sparse is not None:
        return total + _eb_sparse_objectives(prep, pip, theta)[0]
    if buf is None:
        if _use_row_threads(prep, prep.m):
            return total + _eb_parallel_objectives(
                prep.raw, prep.active_idx, prep.means, prep.scales, pip, theta, None)[0]
        return total + _eb_objective_rows(
            prep.raw, prep.active_idx, prep.means, prep.scales, pip, theta)
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        if predictor is None:
            Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
            eta = Xc @ theta[1:] + theta[0]
        else:
            eta = predictor[lo:hi]
        total += float(np.sum(pip[lo:hi] * eta - np.logaddexp(0.0, eta)))
    return total


def _eb_float64_gram(prep, pip, theta, grad, H):
    """Rebuild a suspect dense Gram, including for chains without private tiles."""
    # Lockstep chains can retry concurrently. Bound the two scratch tiles
    # together to 8 MiB per chain (or one row each for very wide inputs).
    rows = min(prep.m, _GRAM_CHUNK, max(1, (8 << 20) // (16 * prep.n_active)))
    wbuf = np.empty((rows, prep.n_active))
    buf = np.empty_like(wbuf) if prep.design is None else _NO_ROWS64
    grad.fill(0.)
    H.fill(0.)
    for lo in range(0, prep.m, rows):
        hi = min(lo + rows, prep.m)
        Xc = _standardized_chunk(prep, lo, hi, buf[:hi - lo])
        _theta_gram_terms(Xc, lo, hi, theta, pip, grad, H, wbuf, None, None)
    H[1:, 0] = H[0, 1:]


def _eb_step(prep, pip, theta, grad, H, ridge, pen, buf, tele, eta=None, ahead=None):
    """Retry a failed wide dense Newton step once with float64 curvature."""
    mixed = _GRAM_FLOAT32 and _is_wide(prep) and prep.sparse is None
    for attempt in range(2):
        if attempt:
            tele.theta_float64_retries += 1
            _eb_float64_gram(prep, pip, theta, grad, H)
        check = mixed and not attempt
        try:
            stepped, capped = _ridge_newton_step(theta, grad, H, ridge, pen,
                                                 _EB_THETA_MAX_STEP, check_pd=check)
        except np.linalg.LinAlgError:
            if check:
                continue
            raise
        # The solve leaves the penalised score in grad.
        trial = _eb_line_search(prep, pip, theta, stepped, grad, ridge, pen, buf, eta, ahead)
        if trial is None and check and np.any(grad):
            continue
        if capped:
            tele.theta_step_clips += 1
        return theta.copy() if trial is None else trial


def _eb_line_search(prep, pip, theta, stepped, grad, ridge, pen, buf, eta, ahead):
    """Even a small step can overshoot on a rare annotation. Require ascent."""
    step = stepped - theta
    slope = float(grad @ step)
    if not np.isfinite(slope) or slope <= 0.0:
        return None
    if prep.sparse is not None or buf is None:
        if prep.sparse is not None:
            # The gradient has consumed the current link. Overwrite it only
            # when the caller can invalidate its cache on a rejected trial.
            link = None if ahead is None else ahead[0]
            base, proposed = _eb_sparse_objectives(prep, pip, theta, stepped, link)
        else:
            kernel = (_eb_parallel_objectives if _use_row_threads(prep, prep.m)
                      else _eb_objective_pair_rows)
            base, proposed = kernel(
                prep.raw, prep.active_idx, prep.means, prep.scales, pip, theta, stepped)
        base += -0.5 * ridge * float(np.sum(pen * theta * theta))
        proposed += -0.5 * ridge * float(np.sum(pen * stepped * stepped))
    else:
        base = _eb_objective(prep, pip, theta, ridge, pen, buf, eta)
        proposed = _eb_objective(prep, pip, stepped, ridge, pen, buf)
    t = 1.0
    trial = stepped
    for attempt in range(50):
        if attempt:
            proposed = _eb_objective(prep, pip, trial, ridge, pen, buf)
        if proposed >= base + 1e-4 * t * slope:
            if ahead is not None and not attempt:
                ahead[1] = True
            return trial
        t *= 0.5
        trial = theta + t * step
    return None


def _update_theta_eb(prep, pip, theta, ridge, pen, buf, wbuf, tele, s=None, eta=None,
                     mass=None, ahead=None):
    """One ridge-IRLS step of the inclusion-map coefficients (EB).

    One Newton step of docs/algorithm.md Equation (11a), not iterated to
    convergence, with ``s=sigmoid(A@theta)`` unclipped and the correction
    capped as in :func:`_eb_step`. ``s``, when given, is
    the refresh's stored link for this ``theta``. With a cached design, ``eta``
    also supplies the current predictor for the baseline objective. ``mass``
    is the inclusion mass before ``pip`` was floored (see :func:`_eb_holds`).
    """
    if _eb_holds(pip, tele, mass):
        return theta
    K = prep.K
    grad = np.empty(K)
    H = np.empty((K, K))
    if prep.sparse is not None and s is not None:
        prep.sparse.moments(pip, s, grad, H, parallel=prep.parallel)
    else:
        _theta_gram_chunked(prep, theta, pip, grad, H, buf, wbuf, s)
    return _eb_step(prep, pip, theta, grad, H, ridge, pen, buf, tele, eta, ahead)


def _eb_holds(pip, tele, mass=None):
    """Under half an expected causal the regression would fit noise: hold the
    coefficients (counted in telemetry).

    ``mass`` is the sum of the responses before their ``1e-6`` floor; the
    sampler passes it because at 500,000 variants the floor alone sums to
    0.5. Without it the sum of ``pip`` is used.
    """
    if mass is None:
        mass = float(np.sum(pip))
    if mass < 0.5:
        tele.theta_holds += 1
        return True
    return False


# Trust-region radius for one EB theta update, in coefficient units (per
# annotation SD -- not link units: a rare binary annotation's standardized
# rows reach about 1/sqrt(prevalence), so one radius here can move a link
# by far more). A prior that has saturated (s pinned at 0 or 1, so W sits
# on its 1e-6 floor) makes the raw Newton step O(1/W) ~ 1e5+, and the
# iteration then flips between saturations for the rest of the run -- rare
# or strongly enriched binary annotations reach that from the default
# p_init. Two units is far above any well-conditioned step. Every step is
# then Armijo-backtracked in _eb_step: even an uncapped coefficient change
# can overshoot when a rare annotation has large standardized values.
_EB_THETA_MAX_STEP = 2.0


def _ridge_newton_step(coef, grad, H, ridge, pen, max_step=None, *, check_pd=False):
    """``coef + (H + ridge*diag(pen) + 1e-6*I)^-1 (grad - ridge*pen*coef)``;
    ``grad`` and ``H`` are updated in place.

    Returns ``(new_coef, capped)``. With ``max_step`` given, the Newton
    correction is rescaled to an infinity norm of at most ``max_step``
    (direction preserved) and ``capped`` reports that the bound held; the
    exact-quadratic phi step passes ``None`` and is never rescaled.
    """
    grad -= ridge * pen * coef
    H += ridge * np.diag(pen) + 1e-6 * np.eye(coef.shape[0])
    if check_pd:
        # Rounded X'WX need not be symmetric. Test its quadratic form, but
        # keep the original solve bit-identical on well-conditioned panels.
        np.linalg.cholesky((H + H.T) * 0.5)
    step = np.linalg.solve(H, grad)
    capped = False
    if max_step is not None:
        biggest = float(np.max(np.abs(step)))
        if biggest > max_step:
            step *= max_step / biggest
            capped = True
    return coef + step, capped


def _ridge_quadratic_solve(coef, grad, H, ridge, pen):
    """Solve the variance map's exact damped weighted-ridge system.

    ``grad`` is the direct ``A.T @ (pip * y)`` right-hand side. With
    ``R = ridge * diag(pen)`` and ``J = 1e-6 * I``, this is
    ``(A.T @ W @ A + R + J)^-1 (A.T @ W @ y + J @ coef)``,
    algebraically the Newton step, without evaluating ``A @ coef``.
    """
    H += ridge * np.diag(pen) + 1e-6 * np.eye(coef.shape[0])
    return np.linalg.solve(H, grad + 1e-6 * coef)


def _update_theta_probit(prep, pip, theta, ridge, pen, rng, buf, zbuf, tele,
                         eta=None):
    """One Albert-Chib update of the inclusion-map coefficients.

    Draws ``gamma_j ~ Bernoulli(pip_j)``, then ``z_j ~ N(A_j@theta, 1)``
    truncated to ``z_j > 0`` iff ``gamma_j``, then
    ``theta | z ~ N(M^-1 A.T z, M^-1)`` with frozen precision
    ``M = A.T@A + ridge*diag(pen) + 1e-6*I``: the same ``N(0, 1/ridge)``
    non-intercept prior and flat intercept as the EB step.

    ``zbuf`` is caller-owned ``(2, m)`` scratch: row 0 takes the latent means,
    row 1 the label uniforms and then the truncated-normal draws, so the
    update allocates no genome-length float64 temporary. ``eta`` optionally
    supplies the refresh's identical linear predictor for this same theta.
    """
    mu, z = zbuf[0], zbuf[1]
    # Sample Bernoulli(pip), preserving uncertainty; a hard threshold biases theta.
    gamma = rng.random(out=z) < pip
    if not np.any(gamma):
        # An all-negative label vector is not an empty risk set: every variant
        # is still an observation, so the conditional stays proper and
        # data-dependent and the standard update runs unchanged, as in gwfm.
        # Counted, not silent.
        tele.theta_empty += 1
    L = _probit_precision_cholesky(prep, ridge, pen, buf)
    if eta is None:
        eta = _design_matvec(prep, theta, mu, buf)
    z = _truncnorm(eta, gamma, rng, out=z)
    rhs = _design_rmatvec(prep, z, np.empty(prep.K), buf)
    # One Cholesky factorisation of the precision M = V^-1 serves both the
    # posterior mean and the draw: with M = L L.T, the mean M^-1 A.T z comes
    # from two triangular solves, and solve(L.T, eps) has covariance
    # L^-T (L^-T).T = (L L.T)^-1 = M^-1 = V. The 1e-6 jitter keeps the
    # precision safely positive definite, as in the EB update above.
    if _solve_triangular is None or prep.K < _PROBIT_TRIANGULAR_MIN_K:
        mean = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        return mean + np.linalg.solve(L.T, rng.standard_normal(prep.K))
    mean = _solve_triangular(L, rhs, lower=True, check_finite=False)
    mean = _solve_triangular(L, mean, lower=True, trans="T", check_finite=False)
    return mean + _solve_triangular(
        L, rng.standard_normal(prep.K), lower=True, trans="T", check_finite=False)


def _update_theta(prep, pip, theta, learn, ridge, pen, rng, buf, wbuf, zbuf,
                  tele, s=None, eta=None, mass=None):
    """One update of the inclusion-map coefficients (EB IRLS or probit).

    ``buf``/``wbuf`` are the ``(chunk, n_active)`` design scratch pair of the
    EB Gram and ``zbuf`` the ``(2, m)`` probit latent scratch; each learner
    touches only its own, so the other may be ``None``. ``s`` is the EB
    route's stored link (see :func:`_update_theta_eb`).
    """
    if learn == "eb":
        return _update_theta_eb(prep, pip, theta, ridge, pen, buf, wbuf, tele,
                                s, eta, mass)
    return _update_theta_probit(prep, pip, theta, ridge, pen, rng, buf, zbuf,
                                tele, eta)


def _update_phi(prep, m2_sum, pip_sum, pip, phi, ridge, pen, buf, wbuf):
    """One ridge-regression update of the effect-variance-map coefficients.

    Response ``y_j = log(clip(m2_sum_j/max(pip_sum_j, 1e-8), 1e-12, inf))``,
    the log chunk-averaged conditional second moment given inclusion, is
    fitted by ``pip``-weighted ridge least squares (same penalty as theta).
    The objective is quadratic, so the direct solve is the exact weighted
    ridge solution up to the 1e-6 jitter, whatever the current ``phi`` --
    and therefore never capped, unlike the theta step. The direct right-hand
    side avoids evaluating ``A @ phi`` merely to cancel it again.
    """
    K = prep.K
    y = _phi_response(m2_sum, pip_sum)
    gphi = np.empty(K)
    Hphi = np.empty((K, K))
    _phi_gram_chunked(prep, pip, y, gphi, Hphi, buf, wbuf)
    return _ridge_quadratic_solve(phi, gphi, Hphi, ridge, pen)


def _phi_response(m2_sum, pip_sum):
    """Log chunk-averaged conditional second moment, the phi response."""
    e2 = np.clip(m2_sum / np.maximum(pip_sum, 1e-8), 1e-12, None)
    return np.log(e2)


def _update_theta_phi_eb(prep, pip, theta, m2_sum, pip_sum, phi, ridge, pen,
                         buf, wbuf, tele, s=None, eta=None, mass=None):
    """The EB theta step and the phi step of one chunk end, sharing one pass.

    Equal to :func:`_update_theta_eb` then :func:`_update_phi` bit for bit:
    the phi step never reads theta, and :func:`_theta_phi_gram_chunked`
    keeps each map's chunk order, so only the second standardization of the
    design is saved. An EB hold leaves theta and updates phi alone.
    """
    if _eb_holds(pip, tele, mass):
        return theta, _update_phi(prep, m2_sum, pip_sum, pip, phi, ridge,
                                  pen, buf, wbuf)
    K = prep.K
    y = _phi_response(m2_sum, pip_sum)
    grad, gphi = np.empty(K), np.empty(K)
    H, Hphi = np.empty((K, K)), np.empty((K, K))
    _theta_phi_gram_chunked(prep, theta, pip, grad, H, y, gphi, Hphi,
                            buf, wbuf, s)
    theta = _eb_step(prep, pip, theta, grad, H, ridge, pen, buf,
                     tele, eta)       # the same step as _update_theta_eb
    return theta, _ridge_quadratic_solve(phi, gphi, Hphi, ridge, pen)


@dataclass(frozen=True)
class _PreparedFunctAnnotations:
    """Annotation design held as moments over the input array.

    ``raw`` shares the caller's storage when its representation is supported.
    Standardization is applied chunk-by-chunk from O(K) moments.
    ``design`` is the optional fit-scoped standardized cache
    (``_attach_design_cache``). Coefficient 0 is always the implicit
    intercept; constant columns are dropped by index.
    """

    raw: np.ndarray | None              # absent for a directly compressed panel
    active_idx: np.ndarray              # int64 indices of non-constant columns
    means: np.ndarray                   # (n_active,) float64 column means
    scales: np.ndarray                  # (n_active,) float64 population SDs
    names: list                         # coefficient labels, incl "intercept"
    dropped: list                       # constant columns, by name
    planned_theta_updates: int = 0      # update budget for the Gram-cache gate
    gram_cache: object = None           # _ProbitGramCache
    design: object = None               # fit-scoped standardized cache or None
    parallel: bool = False              # chains own > 1 block thread (row twins)
    sparse: object = None               # shared CSR design for sparse streamed EB

    @property
    def m(self):
        return self.raw.shape[0] if self.raw is not None else self.sparse.offsets.size - 1

    @property
    def n_active(self):
        return self.active_idx.shape[0]

    @property
    def K(self):
        return 1 + self.n_active


_CONSTANT_RTOL = 1e-12


def _prepare_funct_annotations(annotations, m, annotation_names,
                               planned_theta_updates=0):
    """Validate annotations and keep standardization moments.

    An explicit all-ones first column is the intercept. The caller's array is
    never modified or standardized in place. Supported native dtypes are
    referenced; float16, byte-swapped and noncanonical Boolean values are
    normalized once.
    """
    A = np.asarray(annotations)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2 or A.shape[1] == 0:
        raise ValueError("annotations must be a non-empty 1D or 2D matrix")
    if A.shape[0] != m:
        raise ValueError(f"annotations must have one row per variant ({m}); "
                         f"got {A.shape[0]}")
    if A.dtype == np.bool_:
        # Numba needs numeric bytes, but every nonzero byte means True.
        A = A.view(np.uint8)
        if A.max(initial=0) > 1:
            A = (A != 0).view(np.uint8)
    elif not np.issubdtype(A.dtype, np.number):
        raise ValueError("annotations must be finite (no NaN/inf)")
    elif A.dtype.kind in "fc":
        for lo in range(0, m, _GRAM_CHUNK):
            if not np.all(np.isfinite(A[lo:lo + _GRAM_CHUNK])):
                raise ValueError("annotations must be finite (no NaN/inf)")
    # Numba cannot read float16 or non-native endian arrays. Normalize once,
    # before the shared moments, instead of converting on every design pass.
    if A.dtype == np.dtype(np.float16):
        A = A.astype(np.float32)
    elif not A.dtype.isnative:
        dtype = (np.dtype(np.float32) if A.dtype.kind == "f" and A.dtype.itemsize == 2
                 else A.dtype.newbyteorder("="))
        A = A.astype(dtype)
    # Explicit name count overrides the all-ones intercept heuristic.
    n_cols = A.shape[1]
    # A small but real variation is an annotation after standardization,
    # not an intercept; constant-column tolerance is applied below.
    col0_is_ones = np.all(A[:, 0] == 1.0)
    if annotation_names is not None:
        if isinstance(annotation_names, (str, bytes)):
            raise ValueError(
                "annotation_names must be a sequence of unique strings, not "
                "one string")
        user_names = list(annotation_names)
        if len(user_names) == n_cols:
            had = False
        elif len(user_names) == n_cols - 1 and col0_is_ones:
            had = True
        else:
            raise ValueError(
                f"annotation_names must have {n_cols} entries (one per annotation "
                f"column), or {n_cols - 1} if column 0 is an explicit all-ones "
                f"intercept; got {len(user_names)}")
        if any(not isinstance(name, str) for name in user_names):
            raise ValueError("annotation_names must contain only strings")
        if len(set(user_names)) != len(user_names):
            raise ValueError("annotation_names must be unique")
        if "intercept" in user_names:
            raise ValueError(
                "annotation_names cannot contain the reserved name 'intercept'")
    else:
        had = col0_is_ones
        n_user = n_cols - 1 if had else n_cols
        user_names = [f"annot_{i}" for i in range(n_user)]
    # The design columns are the user columns without any explicit intercept;
    # a view, so the caller's storage is shared rather than copied.
    X = A[:, 1:] if had else A
    n_user_cols = X.shape[1]
    # Two-pass moments in float64 over the caller's block; centred squares
    # accumulate per chunk.
    means_all = X.mean(axis=0, dtype=np.float64)
    sq = np.zeros(n_user_cols)
    for lo in range(0, m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, m)
        # np.array, not asarray: a float64 input must be copied, never
        # centred in place -- the caller's storage is read-only here.
        centred = np.array(X[lo:hi], dtype=np.float64)
        centred -= means_all
        sq += np.einsum("ij,ij->j", centred, centred, optimize=True)
    scales_all = np.sqrt(np.maximum(sq / X.shape[0], 0.0))
    # A strided sum of m copies of a decimal can move the mean by O(m*eps)
    # relative to its value. Near the cutoff, sum offsets from a fixed row
    # instead, in the same contiguous tiles for every input layout.
    if X.dtype.kind == "f":
        bound = (_CONSTANT_RTOL + m * np.finfo(float).eps) * np.maximum(1., np.abs(means_all))
        for j in np.flatnonzero((scales_all > 0) & (scales_all <= bound)):
            origin = float(X[0, j])
            shift = sum(np.subtract(X[lo:lo + _GRAM_CHUNK, j], origin, dtype=float).sum()
                        for lo in range(0, m, _GRAM_CHUNK)) / m
            means_all[j] = origin + shift
            total = 0.
            for lo in range(0, m, _GRAM_CHUNK):
                delta = np.subtract(X[lo:lo + _GRAM_CHUNK, j], means_all[j], dtype=float)
                total += delta @ delta
            scales_all[j] = np.sqrt(total / m)
    return _prepared_columns(X, user_names, means_all, scales_all, planned_theta_updates)


def _prepared_columns(X, user_names, means_all, scales_all, planned_theta_updates):
    # Drop columns with population SD below the relative 1e-12 tolerance.
    active = scales_all > _CONSTANT_RTOL * np.maximum(1.0, np.abs(means_all))
    dropped = [nm for nm, keep in zip(user_names, active) if not keep]
    if not np.all(active):
        user_names = [nm for nm, keep in zip(user_names, active) if keep]
    active_idx = np.flatnonzero(active).astype(np.int64)
    return _PreparedFunctAnnotations(
        raw=X, active_idx=active_idx,
        means=means_all[active_idx].copy(),
        scales=scales_all[active_idx].copy(),
        names=["intercept"] + user_names, dropped=dropped,
        planned_theta_updates=int(planned_theta_updates),
        gram_cache=_ProbitGramCache())


# Only large wide fits pay for decoding binary deviations. At 64M
# elements even a one-third-full ordinary CSR still fits its 256 MiB cap.
_COMPACT_MIN_ELEMENTS = 64 * 1024**2


def _compact_candidate(m, d):
    return (_FUSED_REFRESH_MAX_K < d <= 256 and m * d >= _COMPACT_MIN_ELEMENTS
            and m * d * 8 > _DESIGN_CACHE_MAX_BYTES)


@_jit_nogil
def _sum_panel_rows(raw, sums, binary):
    # Keep one running sum in input order, including across tile boundaries.
    for i in range(len(raw)):
        for j in range(len(sums)):
            x = raw[i, j]
            sums[j] += x
            if x != 0 and x != 1:
                binary[j] = False


def _prepare_compact_panel(panel, rows, names):
    """Compress validated panel tiles without a genome-sized float32 copy."""
    m, d = len(rows), len(names)
    if (not _compact_candidate(m, d) or not _can_fuse_annotations(panel._continuous)
            or len(set(names)) != d or "intercept" in names):
        return None
    extra = d > len(panel.names)

    def chunks():
        for lo in range(0, m, _GRAM_CHUNK):
            yield lo, panel._matrix(rows[lo:lo + _GRAM_CHUNK], extra)

    sums, binary = np.zeros(d), np.ones(d, dtype=bool)
    for _, raw in chunks():
        _sum_panel_rows(raw, sums, binary)
        del raw
    means = sums / m
    sq = np.zeros(d)
    for _, raw in chunks():
        centred = raw - means
        sq += np.einsum("ij,ij->j", centred, centred, optimize=True)
        del raw, centred
    prep = _prepared_columns(None, names, means, np.sqrt(np.maximum(sq / m, 0.)), 0)
    if not _compact_candidate(m, prep.n_active):
        return None
    try:
        sparse = compact_rows(m, prep.active_idx, prep.means, prep.scales,
                              binary[prep.active_idx], chunks)
    except MemoryError:
        sparse = None
    if sparse is None:
        # The aligned design is dense or beyond the budget. Retain the
        # moments already computed and do not try compressing it again.
        return replace(prep, raw=panel._matrix(rows, extra))
    return replace(prep, sparse=sparse)


# Fit-scoped standardized-design cache for wide designs, whose NumPy refresh,
# EB/phi Grams and probit fallbacks would otherwise re-standardize the block
# two to three times per sweep per chain. Cached rows equal the recomputed
# ones element for element (same kernel, chunk shapes and C layout); a cached
# fit still differs from a streamed one at rounding level (_WIDE_ROWS_FUSED).
# The budget keeps genome-wide designs streaming (1.3M x 96 would be 1.0 GB);
# the cache is dropped with the fit, never retained in results.
_DESIGN_CACHE_MAX_BYTES = 256 * 1024 ** 2
_DESIGN_CACHE_ENABLED = True
# Below _DESIGN_CACHE_MAX_BYTES, CSR competes with cached BLAS SGEMM rather
# than streamed raw rows. Measured on M2 Pro (1c, d=50..187): CSR wins 1.75-5.41x
# at density <= 0.15 (plus ~3x across 4 cores) and loses at 0.25 for d=187.
_SPARSE_OVER_CACHE_MAX_DENSITY = 1.0 / 6.0


def _attach_design_cache(prep):
    """``prep`` with the standardized design cache when it is wide and fits
    ``_DESIGN_CACHE_MAX_BYTES``; otherwise (or on MemoryError) ``prep``."""
    if (not _DESIGN_CACHE_ENABLED or not _is_wide(prep)
            or prep.m * prep.n_active * 8 > _DESIGN_CACHE_MAX_BYTES):
        return prep
    try:
        design = np.empty((prep.m, prep.n_active))
    except MemoryError:
        return prep
    for lo in range(0, prep.m, _GRAM_CHUNK):
        hi = min(lo + _GRAM_CHUNK, prep.m)
        _standardized_chunk(prep, lo, hi, design[lo:hi])
    design.flags.writeable = False
    return replace(prep, design=design)


def _validate_funct_controls(learn, h2_init, p_init, burn_in, num_iter,
                             theta_every, ridge, h2_bounds):
    if learn not in ("eb", "probit"):
        raise ValueError("learn must be 'eb' or 'probit'")
    burn_in, num_iter = _validate_iterations(burn_in, num_iter)
    theta_every = _integer_at_least("theta_every", theta_every, 1)
    if isinstance(h2_init, (bool, np.bool_)) or isinstance(p_init, (bool, np.bool_)):
        raise ValueError("h2_init and p_init must be finite numeric values")
    try:
        h2_init, p_init = float(h2_init), float(p_init)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("h2_init and p_init must be finite numeric values") from None
    _check_h2_p(h2=h2_init)
    if not np.isfinite(p_init) or not 0 < p_init < 1:
        raise ValueError("p_init must be in (0, 1)")
    try:
        ridge = float(ridge)
        lo, hi = (float(x) for x in h2_bounds)
    except (TypeError, ValueError):
        raise ValueError("ridge and h2_bounds must contain finite numbers") from None
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and >= 0")
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo <= h2_init <= hi):
        raise ValueError(
            "h2_bounds must satisfy 0 < lower <= h2_init <= upper")
    return burn_in, num_iter, theta_every, ridge, lo, hi, h2_init, p_init


def _check_diverged(beta, context):
    """Reject nonfinite or finite-runaway chains caused by indefinite LD.

    Use auto's heuristic threshold; joint effects are not bounded marginal
    correlations and can exceed one along nearly-null LD eigendirections.
    """
    if _effect_diverged(beta):
        extreme = float(np.max(np.abs(beta))) if beta.size else 0.0
        raise FloatingPointError(
            f"ldpred3_auto_funct diverged ({context}): largest |effect| is "
            f"{extreme:.3e}. The LD "
            "is almost certainly not positive definite -- int8 quantisation "
            "and thresholded reference panels both produce indefinite blocks. "
            "Add a ridge when building the LD, or floor its spectrum, and "
            "retry.")


@dataclass(frozen=True)
class _FunctSetup:
    """Pre-fit state prepared once per fit by the block driver, which
    :func:`ldpred3_auto_funct` also uses."""
    n: np.ndarray                       # one sample size per LD block
    lo: float
    hi: float
    h2_init: float
    burn_in: int
    num_iter: int
    theta_every: int
    ridge: float
    A: object                           # _PreparedFunctAnnotations
    theta0: np.ndarray
    pen: np.ndarray
    n_chains: int
    seed: object
    annotation_start: int
    ncores: int
    scheme: dict


def _funct_setup(m, n_eff, annotations, *, block_indexers, learn, learn_variance, h2_init,
                 p_init, burn_in, num_iter, theta_every, ridge, h2_bounds,
                 annotation_names, theta_init, learn_theta, n_chains, seed,
                 annotation_start, ncores):
    """Validate controls and build the block driver's pre-fit state."""
    (burn_in, num_iter, theta_every, ridge, lo, hi,
     h2_init, p_init) = _validate_funct_controls(
        learn, h2_init, p_init, burn_in, num_iter, theta_every, ridge, h2_bounds)
    _validate_boolean_controls(learn_variance=learn_variance,
                               learn_theta=learn_theta)
    n_chains, seed = _validate_funct_chains(n_chains, num_iter, seed)
    ncores = _integer_at_least("ncores", ncores, 1)
    if annotation_start is None:
        # Warm the effects up before the first map update (gwfm's default):
        # zero-initialized effects make early theta steps fit noise.
        annotation_start = max(1, burn_in // 2)
    else:
        annotation_start = _integer_at_least(
            "annotation_start", annotation_start, 1)
    if (learn_theta or learn_variance) and annotation_start > burn_in + num_iter:
        raise ValueError(
            "annotation_start must not exceed burn_in + num_iter when a map "
            "is learned")
    n = _as_n_vector(n_eff, 1 if np.ndim(n_eff) == 0 else m)
    n = _enforce_block_constant_n(n, block_indexers)
    # Chunk ends can include a partial chunk at burn-in and at the final
    # sweep. Count exactly the ends at or past annotation_start in each phase.
    planned_updates = 0
    for start, end in ((0, burn_in), (burn_in, burn_in + num_iter)):
        if end >= annotation_start and end > start:
            chunks = (end - start + theta_every - 1) // theta_every
            before = max(0, (annotation_start - 1 - start) // theta_every)
            planned_updates += n_chains * (chunks - before)
    sparse_moments = bool(learn_theta and learn == "eb" and not learn_variance)
    if isinstance(annotations, _PreparedFunctAnnotations):
        A = annotations
        if (not sparse_moments or A.m != m or annotation_names is None
                or len(annotation_names) != A.n_active + len(A.dropped)
                or A.names[1:] != [annotation_names[i] for i in A.active_idx]):
            raise ValueError("incompatible compact annotation panel")
    else:
        A = _prepare_funct_annotations(annotations, m, annotation_names,
                                       planned_theta_updates=planned_updates)
        if (sparse_moments and _is_wide(A)
                and A.m * A.n_active * 8 <= _DESIGN_CACHE_MAX_BYTES):
            try:
                sparse = SparseAnnotations.from_prepared(
                    A, max_density=_SPARSE_OVER_CACHE_MAX_DENSITY)
            except MemoryError:
                sparse = None
            if sparse is not None:
                A = replace(A, sparse=sparse)
        if A.sparse is None:
            A = _attach_design_cache(A)
        if sparse_moments and A.design is None and A.sparse is None and _is_wide(A):
            try:
                if _compact_candidate(m, A.n_active) and _can_fuse_annotations(A.raw):
                    sparse = compact_rows(m, A.active_idx, A.means, A.scales,
                                          _binary_columns(A.raw, A.active_idx), lambda: [(0, A.raw)])
                else:
                    sparse = SparseAnnotations.from_prepared(A)
            except MemoryError:
                sparse = None              # full streamed moments remain available
            if sparse is not None:
                A = replace(A, sparse=sparse)
    K = A.K
    theta = np.zeros(K)
    theta[0] = (float(_Phi_inv(np.atleast_1d(p_init))[0]) if learn == "probit"
                else np.log(p_init / (1 - p_init)))
    if theta_init is not None:                     # known enrichment map
        theta_init = np.ascontiguousarray(theta_init, dtype=float)
        if theta_init.shape != (K,):
            raise ValueError(f"theta_init must have length {K} (intercept + "
                             f"{K - 1} annotations)")
        if not np.all(np.isfinite(theta_init)):
            raise ValueError("theta_init must contain only finite values")
        theta = theta_init.copy()
    pen = np.ones(K); pen[0] = 0.0
    if (learn == "probit" and learn_theta
            and (m * K >= _PROBIT_GRAM_MIN_WORK
                 or not _probit_gram_is_worthwhile(m, K, planned_updates))):
        # Keep the original preflight for large or uncached designs. A newly
        # cached regional factor is built at its first chain update, under
        # the same BLAS and Numba thread settings as its uncached solve.
        buf = np.empty((min(m, _GRAM_CHUNK), A.n_active))
        _probit_precision_cholesky(A, ridge, pen, buf)
    scheme = {
        "scheme": "empirical_bayes",
        "inclusion_link": "probit" if learn == "probit" else "logistic",
        "inclusion_update": (
            "albert_chib_from_chunk_averaged_pip_bernoulli"
            if learn == "probit" else "ridge_logistic_irls"),
        "annotation_moments": ("compact_float64" if isinstance(A.sparse, _FitRows) and A.sparse.compact
                               else "sparse_float64" if A.sparse is not None else "standard"),
        "sparse_annotation_bytes": 0 if A.sparse is None else A.sparse.nbytes,
        "scale_scheme": (
            "clamped_realized_h2_fed_back_at_theta_every; "
            "v=h2/sum(p_j*rel_j)"),
        "realized_h2_feedback": True,
        "learn_variance": bool(learn_variance),
        "theta_every": theta_every,
        "annotation_start": annotation_start,
        "ridge": ridge,
        "h2_bounds": (lo, hi),
        "learn_theta": bool(learn_theta),
        "n_chains": n_chains,
        "burn_in": burn_in,
        "num_iter": num_iter,
        "h2_init": h2_init,
        "p_init": p_init,
        "theta_init": theta.tolist(),
        "seed": seed,
        "ncores": ncores,
    }
    return _FunctSetup(n=n, lo=lo, hi=hi, h2_init=h2_init,
                       burn_in=burn_in, num_iter=num_iter,
                       theta_every=theta_every, ridge=ridge, A=A,
                       theta0=theta, pen=pen,
                       n_chains=n_chains, seed=seed,
                       annotation_start=annotation_start, ncores=ncores,
                       scheme=scheme)


@dataclass
class _FunctTelemetry:
    """Per-chain update/prior telemetry, pooled additively across chains."""
    prior_clip_lo: int = 0
    prior_clip_hi: int = 0
    theta_holds: int = 0
    theta_empty: int = 0
    theta_step_clips: int = 0
    theta_float64_retries: int = 0
    n_theta_updates: int = 0

    def as_dict(self):
        return {
            "prior_clip_lo_count": self.prior_clip_lo,
            "prior_clip_hi_count": self.prior_clip_hi,
            "theta_hold_count": self.theta_holds,
            "theta_empty_label_count": self.theta_empty,
            "theta_step_clip_count": self.theta_step_clips,
            "theta_float64_retry_count": self.theta_float64_retries,
            "n_theta_updates": self.n_theta_updates,
        }


#: One chain's block-sweep request to its lockstep group driver: the chunk's
#: sweep count and flags, and ``sweep(groups)`` for the chain's other blocks.
_LockstepStep = namedtuple("_LockstepStep", "ns resync traced retain sweep")
#: A chain's EB prior refresh for ``theta`` (sent back: the normaliser) and
#: its EB Gram request (sent back: ``(grad, H)``), served for every waiting
#: chain of the group in one pass over the design.
_RefreshStep = namedtuple("_RefreshStep", "theta h2 clip_counts")
_GramStep = namedtuple("_GramStep", "theta")

#: Lockstep groups serve their chains' wide streamed EB refreshes and Grams
#: in one pass over the design (bit for bit the per-chain values). A switch
#: for tests and bisection, not API.
_LOCKSTEP_BATCHED_UPDATES = True


@dataclass
class _LockstepSlot:
    """A chain's views into its lockstep group's arrays (rows of ``(4, ...)``)."""
    curr: np.ndarray
    p: np.ndarray
    slab: np.ndarray
    pip: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    h2: np.ndarray
    seeds: np.ndarray
    states: dict
    traces: dict
    workspaces: object
    batched_updates: bool = False
    link: np.ndarray = None


def _funct_lockstep_eligible(groups, n_chains):
    """Whether chains run in lockstep groups of four on the LR8 blocks.

    On by default (``LDPRED3_FUNCT_LOCKSTEP=0`` runs one kernel call per
    chain) for three or more chains with compiled native block groups, an
    int8 LR8 group and the float32 projection. Lockstep and per-chain fits of
    a chain draw the same numbers and differ in float32 rounding.
    """
    return (groups is not None and _funct_lockstep_available(n_chains)
            and any(g["lowrank"] and g["int8"] for g in groups))


def _funct_lockstep_available(n_chains, *, rust=False):
    from ._numba import _env_switch_on
    from ._funct_sweep import _lockstep_lr8_chunk_jit
    return bool(n_chains >= 3 and _env_switch_on("LDPRED3_FUNCT_LOCKSTEP")
                and (rust or (hasattr(_lockstep_lr8_chunk_jit, "py_func")
                              and _lr8_f32_dot_enabled())))


# Block seeds. Every block sweep call of a fit has an address
# ``chain * stride + chunk_offset + block`` below 2**32, and its uint32 seed
# is a keyed bijection of that address (lowbias32 rounds between key words),
# so no two calls of a fit share a seed. The kernels key sweep ``s`` of a
# chunk with ``mix64(seed + (s+1)*M2)``, and no offset of up to two million
# sweeps maps one 32-bit seed onto another, so sweep keys never repeat
# either. Version 0.11.8 drew the seeds from ``SeedSequence.generate_state``,
# whose words repeat: 11,973 of 1.7 million calls reused a seed at 431
# blocks, 1,000 sweeps and four chains.
_BLOCK_SEED_DOMAIN = 0xB10C5EED


def _block_seed_key(seed):
    """Two uint32 key words shared by every chain of a fit."""
    root = np.random.SeedSequence(seed)
    return np.random.SeedSequence(root.entropy, spawn_key=(_BLOCK_SEED_DOMAIN,)
                                  ).generate_state(2, dtype=np.uint32)


def _block_seed_stride(n_blocks, sweeps, n_chains):
    """Addresses per chain: one per block and sweep bounds every schedule."""
    stride = int(n_blocks) * int(sweeps)
    if stride * int(n_chains) > 1 << 32:
        raise ValueError(
            f"funct: {n_chains} chains x {n_blocks} blocks x {sweeps} sweeps "
            "exceed the 2**32 distinct block seeds; use fewer chains or sweeps")
    return stride


def _block_seeds(key, first, out):
    """Fill ``out`` with the seeds of addresses ``first, first+1, ...``."""
    x = np.arange(first, first + out.size, dtype=np.uint64).astype(np.uint32)
    x ^= key[0]
    x *= np.uint32(0x7FEB352D)
    x ^= x >> np.uint32(15)
    x += key[1]
    x *= np.uint32(0x846CA68B)
    x ^= x >> np.uint32(16)
    out[:] = x
    return out


@dataclass
class _ChainFit:
    """One chain's moments, paths and telemetry; genome arrays cleared on pooling."""
    avg: np.ndarray
    avg_sweeps: int
    h2_mean: float
    theta_c: np.ndarray
    theta_sum: np.ndarray
    theta_sq_sum: np.ndarray
    theta_draws: int
    phi_c: np.ndarray
    pip_retained: np.ndarray
    m2_retained: np.ndarray
    h2_path: np.ndarray               # (num_iter,) post-burn-in sweeps
    theta_path: np.ndarray            # (n_updates, K) post-burn-in updates
    phi_path: object                  # (n_updates, K) when learn_variance
    h2_burn_path: np.ndarray          # (burn_in,) burn-in sweeps
    theta_burn_path: np.ndarray       # (n_burn_updates, K) burn-in updates
    phi_burn_path: object             # (n_burn_updates, K) when learn_variance
    telemetry: _FunctTelemetry
    final_prior: dict = None         # last sampling prior, reporting only
    initial_prior: dict = None       # first sampling prior, reporting only


def _enforce_block_constant_n(n, indexers):
    """One ``n_eff`` per LD block; values within relative 1e-12 of the block's first value count as equal, larger heterogeneity raises.

    Per-variant precisions ``n_j`` imply cross terms ``n_j R_jk``. Constant
    ``n`` within a block is a sufficient symmetry condition and supports the
    compact block-scalar kernels (gwfm enforces the same rule). The file
    pipeline applies :func:`block_constant_n` (block medians) first.
    """
    if n.size == 1:
        return np.full(len(indexers), n[0])
    representatives = np.empty(len(indexers))
    for bi, idx in enumerate(indexers):
        local = n[idx]
        if local.size == 0:
            continue
        representatives[bi] = ref = local.flat[0]
        if not np.allclose(local, ref, rtol=1e-12, atol=0.0):
            raise ValueError(
                "n_eff must be constant within each LD block for funct; "
                "heterogeneous per-variant n_eff with correlated LD does not "
                "define the sampler's joint posterior. Summarize n_eff to a "
                "block-constant value (e.g. the block median) before fitting.")
    return representatives


def _mean_n_slab(n, slab, blocks, m):
    """Mean prior information from block-constant sample sizes.

    This reporting reduction uses block order rather than a genome-length
    BLAS dot; it never participates in the effect or annotation updates.
    """
    total = 0.0
    for bi, (_kind, _ld, idx, selector, _scale) in enumerate(blocks):
        local = slab[0] * idx.size if slab.size == 1 else np.sum(slab[selector])
        total += n[bi] * local
    return float(total / m)


def _pool_funct_threads(run, items, ncores, consume, report):
    """Consume batches in input order with at most ``ncores`` pending results.

    A slow earlier batch holds the submission window closed. Completed later
    batches therefore cannot accumulate genome arrays for every chain.
    Poll all active workers so progress and errors need not wait for that batch.
    """
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from itertools import islice

    items = iter(items)
    with ThreadPoolExecutor(max_workers=ncores) as pool:
        ordered = deque(pool.submit(run, item) for item in islice(items, ncores))
        pending = set(ordered)
        finished = 0
        while ordered:
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            finished += sum(len(future.result()) for future in done)
            done.clear()  # futures own their results, including all genome arrays
            report(finished)
            while ordered and ordered[0] not in pending:
                consume(ordered.popleft().result())
                item = next(items, None)
                if item is not None:
                    future = pool.submit(run, item)
                    ordered.append(future)
                    pending.add(future)
                    del future


def _pool_funct_groups(fit_group, items, m, num_iter, ncores, validate_effects,
                       chain_progress, report, consume, block_ncores=1,
                       fit_single=None):
    """Run ``(index, seed)`` chains in lockstep groups; results in chain order.

    A group's chains are validated concurrently on its block threads (the
    compiled check releases the GIL), as chain workers validate theirs. When
    ``fit_single`` is supplied, a final one-chain batch uses that existing
    per-chain runner instead of paying for a four-slot lockstep group.
    """
    batches = [items[i:i + _LOCKSTEP_SLOTS]
               for i in range(0, len(items), _LOCKSTEP_SLOTS)]
    threaded = ncores > 1 and len(batches) > 1 and HAVE_NUMBA
    finished = [0]

    def run(batch):
        on_step = None if threaded else (lambda: report(finished[0]))
        if len(batch) == 1 and fit_single is not None:
            return [fit_single(batch[0], on_step=on_step)]
        accs = []
        for _ in batch:
            acc = PIPBasicSplitRHat(m, num_iter // 2)
            acc.start_chain()
            accs.append(acc)
        outs = fit_group([(int(chain_seed), acc, chain_progress(index), index)
                          for (index, chain_seed), acc in zip(batch, accs)],
                         on_step=on_step)
        for acc in accs:
            acc.finish_chain()
        if validate_effects is not None:
            workers = min(len(outs), block_ncores) if HAVE_NUMBA else 1
            if workers > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(validate_effects, [out.avg for out in outs]))
            else:
                for out in outs:
                    validate_effects(out.avg)
        return list(zip(outs, accs))

    if not threaded:
        for batch in batches:
            consume(run(batch))
            finished[0] += len(batch)
            report(finished[0])
    else:
        _pool_funct_threads(run, batches, min(ncores, len(batches)), consume, report)


def _pool_funct_chains(fit, m, n_chains, num_iter, seed, ncores=1,
                       validate_effects=None, progress=None, burn_in=0,
                       block_ncores=1, fit_group=None):
    """Run chains and pool moments, retained paths, and PIP split-Rhat.

    With ``ncores > 1`` chains run on a thread pool. The result is
    bit-identical to the sequential run: each chain owns a deterministic
    descendant seed, its RNG and its PIP accumulator, and the reduction runs
    in chain order however the work was scheduled. Threading requires Numba
    (the pure-Python fallback kernels hold the GIL); without it chains run
    sequentially.

    With ``fit_group`` the chains run in lockstep groups of four (chain ``c``
    in group ``c // 4``) and ``ncores`` counts concurrent groups. A singleton
    remainder uses ``fit`` directly; partial groups of two or three retain
    lockstep. Seeds, accumulators and the pooled reduction are unchanged.

    Pooling sums effect/PIP/second moments over all retained sweeps and
    ``theta`` over all retained updates (EB and probit; the chains' final
    ``theta`` only if none was retained), and averages the per-chain h2 means
    and final ``phi``. Split-Rhat uses ``num_iter // 2``-sweep
    halves of each chain's retained conditional PIPs.
    """
    threaded = ncores > 1 and n_chains > 1
    if threaded and not HAVE_NUMBA:
        warnings.warn("ncores > 1 requires Numba; running funct chains "
                      "sequentially", RuntimeWarning, stacklevel=2)
        threaded = False
    counts = [0] * n_chains if progress is not None else None

    def report(chains_done):
        if progress is not None:
            _report_progress(
                progress, "LDpred3-funct Gibbs sweeps", sum(counts),
                n_chains * (burn_in + num_iter), unit="sweep", phase="fit",
                chains_done=chains_done, chains_total=n_chains)

    def chain_progress(index):
        if progress is None:
            return None

        def update(done):
            # Each worker owns one Python counter. Only the calling thread
            # invokes the callback, polling counters while workers release
            # the GIL in the kernels. Reporting never changes chunking/seeds.
            counts[index] = done
            if not threaded and fit_group is None:
                report(index)
        return update

    def _run_chain(item, on_step=None):
        index, chain_seed = item
        acc = PIPBasicSplitRHat(m, num_iter // 2)
        acc.start_chain()
        callback = chain_progress(index)
        if on_step is not None:
            base_callback = callback

            def report_step(done):
                if base_callback is not None:
                    base_callback(done)
                on_step()
            callback = report_step
        with _funct_thread_mask(block_ncores):
            out = fit(int(chain_seed), acc, callback, index)
        acc.finish_chain()
        if validate_effects is not None:
            # An invalid represented-LD quadratic form fails the chain rather
            # than being averaged away. The check is invariant to dividing by
            # the positive sweep count, so validate the sum (no temporary).
            validate_effects(out.avg)
        return out, acc

    pooled = None
    chain_fits = []
    tele = _FunctTelemetry()

    def consume(results):
        nonlocal pooled
        for out, acc in results:
            rhat_acc.merge(acc)
            for f in fields(tele):
                setattr(tele, f.name, getattr(tele, f.name) + getattr(out.telemetry, f.name))
            if pooled is None:
                pooled = _ChainFit(
                    avg=out.avg.copy(), avg_sweeps=out.avg_sweeps,
                    h2_mean=out.h2_mean, theta_c=out.theta_c.copy(),
                    theta_sum=out.theta_sum.copy(),
                    theta_sq_sum=out.theta_sq_sum.copy(),
                    theta_draws=out.theta_draws, phi_c=out.phi_c.copy(),
                    pip_retained=out.pip_retained.copy(),
                    m2_retained=out.m2_retained.copy(),
                    h2_path=None, theta_path=None, phi_path=None,
                    h2_burn_path=None, theta_burn_path=None, phi_burn_path=None,
                    telemetry=tele)
            else:
                pooled.avg += out.avg
                pooled.avg_sweeps += out.avg_sweeps
                pooled.h2_mean += out.h2_mean
                pooled.theta_c += out.theta_c
                pooled.theta_sum += out.theta_sum
                pooled.theta_sq_sum += out.theta_sq_sum
                pooled.theta_draws += out.theta_draws
                pooled.phi_c += out.phi_c
                pooled.pip_retained += out.pip_retained
                pooled.m2_retained += out.m2_retained
            # Finalization needs scalar paths, h2 means and telemetry only.
            # Do not keep genome summaries (or the Rhat accumulator) per chain.
            out.avg = out.pip_retained = out.m2_retained = None
            chain_fits.append(out)

    # BLAS limits are process-wide. One outer context avoids competing
    # save/restore operations from concurrently running chain workers.
    try:
        from threadpoolctl import threadpool_limits
        context = threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        context = nullcontext()
    with context:
        report(0)
        if n_chains == 1:
            with _funct_thread_mask(block_ncores):
                out = fit(seed, None, chain_progress(0))
            report(1)
            return out, [out], None

        chain_seeds = deterministic_chain_seeds(seed, n_chains)
        rhat_acc = PIPBasicSplitRHat(m, num_iter // 2)
        if fit_group is not None:
            _pool_funct_groups(
                fit_group, list(enumerate(chain_seeds)), m, num_iter, ncores,
                validate_effects, chain_progress, report, consume,
                block_ncores=block_ncores, fit_single=_run_chain)
        elif threaded:
            _pool_funct_threads(lambda item: [_run_chain(item)],
                                enumerate(chain_seeds), min(ncores, n_chains),
                                consume, report)
        else:
            for item in enumerate(chain_seeds):
                consume([_run_chain(item)])
                report(len(chain_fits))
    pooled.h2_mean /= n_chains
    pooled.theta_c /= n_chains           # fallback when there are no learned updates
    pooled.phi_c /= n_chains
    return pooled, chain_fits, rhat_acc.finalize()


def _funct_mixing(paths, names):
    """Rank-Rhat/ESS/MCSE over retained per-chain scalar paths.

    Diagnostic only: for the empirical-Bayes updates cross-chain agreement on
    a trajectory is stability, not posterior uncertainty. Series are trimmed
    to an even draw count; fewer than four draws skips the group.
    """
    mixing = {}
    h2 = np.asarray(paths["h2"], dtype=float)
    if h2.shape[1] >= 4:
        mixing["h2"] = scalar_mixing({"h2": h2[:, :h2.shape[1] // 2 * 2]})
    for key in ("theta", "phi"):
        cube = paths.get(key)
        if cube is None:
            continue
        cube = np.asarray(cube, dtype=float)
        n_up = cube.shape[1]
        if n_up < 4:
            continue
        cube = cube[:, :n_up // 2 * 2, :]
        mixing[key] = scalar_mixing(
            {f"{key}[{nm}]": cube[:, :, k] for k, nm in enumerate(names)})
    return mixing or None


def _finalize_funct(pooled, chain_fits, *, learn, learn_variance, learn_theta,
                    names, dropped, rhat, n_chains, scheme):
    """Assemble a :class:`FunctResult` from the pooled chain moments."""
    theta = pooled.theta_c
    theta_sd = None
    if learn_theta and pooled.theta_draws:
        # EB reports a retained-path mean, not a posterior draw or endpoint.
        theta_mean = pooled.theta_sum / pooled.theta_draws
        theta_var = np.maximum(
            pooled.theta_sq_sum / pooled.theta_draws
            - theta_mean * theta_mean, 0.0)
        theta = theta_mean
        if learn == "probit":
            theta_sd = np.sqrt(theta_var)
    beta = pooled.avg / pooled.avg_sweeps
    pip = pooled.pip_retained / pooled.avg_sweeps
    m2 = pooled.m2_retained / pooled.avg_sweeps
    posterior_sd = np.sqrt(np.maximum(m2 - beta * beta, 0.0))

    def stack(h2, theta, phi):
        out = {"h2": np.stack([getattr(o, h2) for o in chain_fits])}
        if learn_theta:
            out["theta"] = np.stack([getattr(o, theta) for o in chain_fits])
        if learn_variance:
            out["phi"] = np.stack([getattr(o, phi) for o in chain_fits])
        return out

    scalar_paths = stack("h2_path", "theta_path", "phi_path")
    mixing = _funct_mixing(scalar_paths, names) if n_chains >= 2 else None
    # Burn-in paths stay out of every estimate and of mixing: they exist for
    # convergence reporting.
    burn_in = int(scheme["burn_in"])
    burnin_scalar_paths = (stack("h2_burn_path", "theta_burn_path", "phi_burn_path")
                           if burn_in > 0 else None)
    diagnostics = pooled.telemetry.as_dict()
    pip_sum = float(np.sum(pip))
    pip_fraction = pip_sum / pip.size
    initial_h2 = float(scheme["h2_init"])
    # Empirical-Bayes stability screens, not a test of the true h2: a
    # well-informed near-null trait may legitimately have small h2. Flag a
    # chain with (a) a weak final prior (mean n*slab < 1) and retained mean h2
    # <= 0.2*h2_init or within 1.1x of the lower bound, or (b) pooled mean PIP
    # > 0.05 while its five-segment burn-in + retained h2 means fall strictly
    # and end below half the first.
    collapse_chains = []
    for c, out in enumerate(chain_fits):
        path = np.concatenate((out.h2_burn_path, out.h2_path))
        segments = np.array_split(path, min(5, path.size))
        means = np.array([np.mean(part) for part in segments])
        falling = (len(means) == 5 and np.all(np.diff(means) < 0)
                   and means[-1] < 0.5 * means[0])
        weak_prior = (out.final_prior is not None
                      and out.final_prior["mean_n_slab"] < 1.0)
        near_floor = out.h2_mean <= 1.1 * float(scheme["h2_bounds"][0])
        if ((weak_prior and (out.h2_mean <= 0.2 * initial_h2 or near_floor))
                or (pip_fraction > 0.05 and falling)):
            collapse_chains.append(c)
    diagnostics.update(
        sum_pip=pip_sum, mean_pip=pip_fraction,
        collapse_suspected=bool(collapse_chains),
        collapse_chains=collapse_chains,
        final_sampling_prior=[out.final_prior for out in chain_fits],
        initial_sampling_prior=chain_fits[0].initial_prior,
        convergence_assessed=n_chains >= 2)
    if collapse_chains:
        warnings.warn(
            "funct: possible h2/p feedback collapse: falling h2 with diffuse "
            "inclusion mass. Inspect diagnostics and rerun from dispersed "
            "h2/p starts; stable small h2 alone does not establish convergence.",
            RuntimeWarning, stacklevel=3)
    n_updates = pooled.telemetry.n_theta_updates
    n_clips = pooled.telemetry.theta_step_clips
    if (learn == "eb" and learn_theta and n_updates >= 10
            and 2 * n_clips > n_updates):
        warnings.warn(
            f"funct: the EB trust-region cap bound {n_clips} of "
            f"{n_updates} theta updates; the inclusion map is hard to fit "
            "on this design (a rare, strongly enriched annotation is the "
            "usual cause). Capped steps are backtracked onto the objective, "
            "but inspect theta_trajectory_sd before trusting theta.",
            RuntimeWarning, stacklevel=3)
    if learn == "eb" and learn_theta and scalar_paths["theta"].shape[1] > 1:
        diagnostics["theta_trajectory_sd"] = np.std(
            scalar_paths["theta"], axis=1).tolist()
    return FunctResult(beta_est=beta, h2_est=float(pooled.h2_mean),
                       theta=theta,
                       phi=(pooled.phi_c if learn_variance else None),
                       annotation_names=names, theta_sd=theta_sd,
                       constant_names=dropped, basic_split_rhat=rhat,
                       n_chains=n_chains, pip=pip, posterior_sd=posterior_sd,
                       scalar_paths=scalar_paths, mixing=mixing,
                       diagnostics=diagnostics,
                       update_scheme=dict(scheme),
                       burnin_scalar_paths=burnin_scalar_paths,
                       burn_in=burn_in)


def ldpred3_auto_funct(corr, beta_hat, n_eff, annotations, *, learn="eb",
                       learn_variance=False, h2_init=0.1, p_init=0.02,
                       burn_in=DEFAULT_AUTO_BURN_IN,
                       num_iter=DEFAULT_AUTO_NUM_ITER, theta_every=1, ridge=5.0,
                       h2_bounds=(1e-4, 1.0), annotation_names=None,
                       theta_init=None, learn_theta=True, n_chains=1,
                       seed=None, annotation_start=None, ncores=1, progress=None,
                       lockstep_max_bytes=DEFAULT_LOCKSTEP_MAX_BYTES, lr8_score_bits=None):
    """Learn an annotation-dependent causal prior within LDpred3-auto.

    ``learn="eb"`` fits ``p_j = sigmoid(a_j @ theta)`` by ridge IRLS;
    ``learn="probit"`` fits ``p_j = Phi(a_j @ theta)`` by Albert–Chib updates.
    A one-slab empirical-Bayes model, not full SBayesRC (Zheng et al. 2024)
    and not LDpred-funct (Marquez-Luna et al. 2021). Model: docs/algorithm.md.

    Parameters
    ----------
    corr : ndarray (m, m) or LowRankLD
        Dense or low-rank-plus-diagonal LD (single block).
    beta_hat : array_like (m,)
        Standardized marginal effects.
    n_eff : array_like or float
        Sample size, constant across the block.
    annotations : array_like, shape (m,) or (m, K)
        Binary or continuous. The fit treats the input array as read-only,
        standardizes nonconstant columns, and adds an intercept as needed.
        Eligible wide fits cache the standardized design. See
        ``docs/algorithm.md#functional-execution-and-numerical-precision``.
    learn : {"eb", "probit"}, default "eb"
        Inclusion-map update. Only learned probit fits report draw SDs.
    learn_variance : bool, default False
        Also fit ``sigma2_j proportional exp(a_j @ phi)``.
    h2_init, p_init : float
        Initial heritability and baseline causal fraction.
    burn_in, num_iter : int, default 300, 700
        Burn-in and retained sweeps per chain (the auto defaults).
    theta_every : int, default 1
        Effect sweeps per map update.
    ridge : float, default 5.0
        Non-intercept penalty, per annotation SD.
    h2_bounds : (float, float), default (1e-4, 1.0)
        Clamp on each sweep's realized h2.
    annotation_names : list of str, optional
        Labels for the returned coefficients.
    theta_init : array_like, optional
        Initial ``[intercept, coefficients...]`` on the link scale. With
        ``learn_theta=False``, fixes the map.
    learn_theta : bool, default True
        Learn rather than hold the inclusion map fixed.
    n_chains : int, default 1
        Pooled chains. Several chains require an integer ``seed`` and even
        ``num_iter >= 4``.
    seed : int or None
    annotation_start : int, optional
        First sweep at which maps update; default ``max(1, burn_in // 2)``.
    ncores : int, default 1
        Thread budget. Results are bit-identical across thread counts.
    progress : callable or None
        Pooled sweep/chain counters. Never changes a result.
    lr8_score_bits : {16, 8} or None
        Select Rust effect sweeps for D8, D32 and contiguous LR8 blocks.
        The bit depth sets the precision of LR8 score projections.
    lockstep_max_bytes : int, default 512 MiB
        Allowance for concurrent lockstep sampler/diagnostic state. A group
        that does not fit uses ordinary chains. LD, annotation workspaces,
        kernel scratch, scalar traces and runtime memory are excluded.

    Returns
    -------
    FunctResult
        Effects, realized h2, annotation coefficients, PIPs, posterior SDs and
        diagnostics. Coefficients are fitted-prior associations, not calibrated
        biological enrichment.
    """
    # One LD block through the block driver: its one-block sweep is the
    # single-LD sweep, draw for draw.
    _validate_progress(progress)
    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    return ldpred3_auto_funct_blocks(
        [(corr, np.arange(beta_hat.shape[0], dtype=np.int64))], beta_hat,
        n_eff, annotations, learn=learn, learn_variance=learn_variance,
        h2_init=h2_init, p_init=p_init, burn_in=burn_in, num_iter=num_iter,
        theta_every=theta_every, ridge=ridge, h2_bounds=h2_bounds,
        annotation_names=annotation_names, theta_init=theta_init,
        learn_theta=learn_theta, n_chains=n_chains, seed=seed,
        annotation_start=annotation_start, ncores=ncores, progress=progress,
        lockstep_max_bytes=lockstep_max_bytes, lr8_score_bits=lr8_score_bits)


def ldpred3_auto_funct_blocks(blocks, beta_hat, n_eff, annotations, *,
                              learn="eb", learn_variance=False, h2_init=0.1,
                              p_init=0.02, burn_in=DEFAULT_AUTO_BURN_IN,
                              num_iter=DEFAULT_AUTO_NUM_ITER,
                              theta_every=1, ridge=5.0, h2_bounds=(1e-4, 1.0),
                              annotation_names=None, theta_init=None,
                              learn_theta=True, n_chains=1, seed=None,
                              annotation_start=None, ncores=1, progress=None,
                              lockstep_max_bytes=DEFAULT_LOCKSTEP_MAX_BYTES, lr8_score_bits=None):
    """Stream :func:`ldpred3_auto_funct` over blocks tiling ``0..m-1``.

    Annotation maps are global; effect sweeps retain each block's native LD
    representation. ``n_eff`` must be constant within each block (per-variant
    precisions under correlated LD do not define the sampler's joint
    posterior). Only the first parameter differs from the single-LD driver;
    the shared controls below are copied from its docstring.

    Parameters
    ----------
    blocks : sequence of (corr, idx)
        Non-overlapping LD blocks covering ``0..m-1`` exactly: ``corr`` is a
        dense ``(b, b)`` matrix or a LowRankLD and ``idx`` its ``b`` integer
        variant indices.
    beta_hat : array_like (m,)
        Standardized marginal effects.
    n_eff : array_like or float
        Sample size, constant within each block.
    """
    _validate_progress(progress)
    lockstep_max_bytes = _integer_at_least("lockstep_max_bytes", lockstep_max_bytes, 1)
    native = None
    if lr8_score_bits is not None:
        from ._rust import require_rust, RustFunctBlocks
        native = require_rust(lr8_score_bits, "funct")
    warn_no_numba()
    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    if native is not None:
        beta_hat = np.ascontiguousarray(beta_hat)
    m = beta_hat.shape[0]
    blocks = _validate_blocks(blocks, m)
    blks = []
    for R, idx in blocks:
        # A slice for a contiguous block keeps the per-block inputs views;
        # integer indexing (still supported) copies them at every refresh.
        selector = _block_indexer(idx)
        # Keep LR8 blocks compact for the full genome-wide fit.
        if isinstance(R, LowRankLD):
            blks.append(("lr", R, idx, selector, 1.0))
        elif np.asarray(R).dtype == np.int8:
            blks.append(("dense", np.ascontiguousarray(R, dtype=np.int8),
                         idx, selector, 1.0 / _Q8))
        else:
            blks.append(("dense", np.ascontiguousarray(dequantize_ld(R),
                                                       dtype=np.float32),
                         idx, selector, 1.0))
    # Check the values actually sampled, after D32/D8 conversion. A cache
    # certificate for another representation cannot attest this operator.
    for kind, R, idx, selector, scale in blks:
        start = int(idx[0])
        if kind == "lr":
            validate_summary_support(R.U, beta_hat[selector],
                                     residual_diag=R.residual_diag, start=start)
        elif _cached_dense_psd(R, scale, start):
            validate_summary_support(R, beta_hat[selector], start=start)
    st = _funct_setup(m, n_eff, annotations, block_indexers=[b[2] for b in blks], learn=learn,
                      learn_variance=learn_variance, h2_init=h2_init,
                      p_init=p_init, burn_in=burn_in, num_iter=num_iter,
                      theta_every=theta_every, ridge=ridge, h2_bounds=h2_bounds,
                      annotation_names=annotation_names, theta_init=theta_init,
                      learn_theta=learn_theta, n_chains=n_chains, seed=seed,
                      annotation_start=annotation_start, ncores=ncores)
    lo, hi = st.lo, st.hi
    h2_init = st.h2_init
    burn_in, num_iter, theta_every, ridge = (
        st.burn_in, st.num_iter, st.theta_every, st.ridge)
    n = st.n
    rust = RustFunctBlocks(native, blks, lr8_score_bits) if native is not None else None
    rust_slots = rust.slots if rust is not None else set()
    standard_slots = [i for i in range(len(blks)) if i not in rust_slots]
    groups = (_prepare_funct_groups(blks, skip=rust_slots) if rust_slots
              else _prepare_funct_groups(blks))
    row_spans = _prepare_funct_spans(blks, groups, burn_in + num_iter)
    if rust_slots:
        lockstep = groups is not None and _funct_lockstep_available(st.n_chains, rust=True)
    else:
        lockstep = _funct_lockstep_eligible(groups, st.n_chains)
    fused = groups is not None or bool(rust_slots)
    execution = _funct_execution(st.ncores, st.n_chains, len(blks), fused,
                                 lockstep=lockstep, rust_blocks=len(rust_slots))
    memory_plan = bound_lockstep(
        execution, blks, m, min(theta_every, burn_in + num_iter),
        learn_variance, lockstep_max_bytes,
        replan=lambda admitted: _funct_execution(
            st.ncores, st.n_chains, len(blks), fused, lockstep=lockstep,
            rust_blocks=len(rust_slots), max_workers=admitted))
    if lockstep and not memory_plan["enabled"]:
        lockstep = False
        execution = _funct_execution(st.ncores, st.n_chains, len(blks),
                                     fused, lockstep=False, rust_blocks=len(rust_slots))
    execution["lockstep_plan"] = memory_plan
    st.scheme["execution"] = execution
    block_ncores = execution["block_threads_per_chain"]
    rust_ncores = execution["rust_threads_per_chain"]
    if rust is not None:
        group_size = min(st.n_chains, _LOCKSTEP_SLOTS) if lockstep else 1
        execution["rust"] = dict(rust.counts, threads=rust_ncores,
                                 chains_per_sweep=group_size if rust_slots else 0)
    if groups:
        _schedule_funct_groups(groups, block_ncores)
    A = st.A; K = A.K
    # The annotation update runs between sweeps on the chain's thread; its
    # row-parallel passes borrow the chain's idle block threads. A lockstep
    # group's chains update concurrently, each on its share of the threads.
    annotation_threads = block_ncores
    if execution["lockstep"] and execution["lockstep_concurrent_chains"]:
        annotation_threads = max(
            1, block_ncores // min(st.n_chains, _LOCKSTEP_SLOTS))
    if annotation_threads > 1:
        A = replace(A, parallel=True)
    theta0, pen = st.theta0, st.pen
    annotation_start = st.annotation_start
    # A chunk of at most eight sweeps is never split by PIP tracing, so its
    # moments can go straight into the retained sums (see _fit_steps).
    direct_moments = (groups is not None and not learn_variance
                      and theta_every <= _PIP_TRACE_MAX_SWEEPS)
    seed_key = _block_seed_key(st.seed)
    seed_stride = _block_seed_stride(len(blks), burn_in + num_iter, st.n_chains)

    def _fit_steps(chain_seed, pip_accumulator, on_sweeps, slot=None, chain_index=0):
        """One independent chain; streams conditional PIPs when asked to.

        A generator. Alone (``slot=None``) it never yields and returns its
        ``_ChainFit`` through ``StopIteration``. In a lockstep group, ``slot``
        holds the group's views for this chain: its effects, priors, chunk
        sums, LR8 block scores, seeds and traces are rows of the group's
        arrays, and every block-sweep step yields a ``_LockstepStep`` for the
        group driver, which sweeps supported blocks for all its chains at once.
        ``chain_index`` places the chain's block seeds in the fit's address range.
        """
        rng = np.random.default_rng(np.random.SeedSequence(chain_seed))
        seed_base = chain_index * seed_stride
        theta_c = theta0.copy()
        phi_c = np.zeros(K)
        curr = np.zeros(m) if slot is None else slot.curr
        h2 = float(h2_init)
        # Cross-chunk running state, per block: the residual R @ curr (dense)
        # or the factor score (scale*U)' @ curr (low-rank).
        states = [slot.states[bi] if slot is not None and bi in slot.states
                  else np.zeros(b.U.shape[1]) if kind == "lr"
                  else np.zeros(idx.size)
                  for bi, (kind, b, idx, _selector, _sc) in enumerate(blks)]
        p_j = np.empty(m) if slot is None else slot.p   # refreshed per chunk
        slab_j = np.empty(m if learn_variance else 1) if slot is None else slot.slab
        batch_updates = slot is not None and slot.batched_updates
        chunk_shape = (min(m, _GRAM_CHUNK), A.n_active)
        if A.design is not None:
            xbuf = _NO_ROWS64  # _standardized_chunk returns its cached rows
        elif _needs_design_chunk(A, learn, learn_theta, learn_variance):
            xbuf = np.empty(chunk_shape)
        else:
            xbuf = None
        # Learner scratch, sized once per chain like xbuf: the row-weighted
        # design chunk of the EB/phi Grams (or the wide float32 Gram halves)
        # and the probit latents (mean, draw).
        # In a lockstep group serving this chain's updates (see
        # batch_updates below) the Gram scratch is the group's.
        wbuf = (np.empty(chunk_shape)
                if ((learn_theta and learn == "eb" and A.sparse is None) or learn_variance)
                and not batch_updates else None)
        zbuf = np.empty((2, m)) if learn_theta and learn == "probit" else None
        eta = zbuf[0] if zbuf is not None else None
        link_s = None
        if learn_theta and learn == "eb":
            eta, link_s = _cached_eb_predictors(A)
        # Wide streamed EB: the refresh stores the unclipped link s for
        # theta_c and the chunk-end Gram reads it for the same theta_c
        # (theta changes only in that update; a skipped refresh keeps an
        # array_equal theta), so the Gram never recomputes X @ theta.
        if batch_updates:
            link_s = slot.link
        elif (link_s is None and learn_theta and learn == "eb" and
              (A.sparse is not None
               or (_GRAM_FLOAT32 and _is_wide(A) and _streams_raw_rows(A)))):
            link_s = np.empty(m)
        clip_counts = np.zeros(2, dtype=np.int64)
        tele = _FunctTelemetry()

        # A lockstep group's chains sweep one at a time and share its scratch.
        workspace = None
        if slot is None and standard_slots:
            workspace = _make_funct_workspace(
                max(blks[i][2].size for i in standard_slots),
                max(states[i].size for i in standard_slots), min(theta_every, burn_in + num_iter),
                uniform_slab=not learn_variance,
                factor_size=max(_funct_factor_size(blks[i][2].size, states[i].size,
                                    blks[i][0] == "lr" and blks[i][1].U.dtype == np.int8)
                                for i in standard_slots))
        elif slot is not None and slot.workspaces:
            workspace = slot.workspaces[0]

        def _run_block(bi, p_j, slab_j, ns, cseed, resync, trace_buf):
            kind, R, _idx, selector, scale = blks[bi]
            slab = slab_j[:] if slab_j.size == 1 else slab_j[selector]
            if kind == "lr":
                return _funct_chunk_lowrank_jit(
                    R.U, float(R.scale), R.residual_diag,
                    beta_hat[selector], n[bi:bi + 1], p_j[selector],
                    slab, 0.0, 1e9, ns, cseed, curr[selector],
                    states[bi], resync, trace_buf, workspace)
            bounds = row_spans.get(id(R))
            return _funct_chunk_jit(
                R, beta_hat[selector], n[bi:bi + 1], p_j[selector],
                slab, 0.0, 1e9, ns, cseed, curr[selector],
                states[bi], resync, trace_buf, scale, workspace,
                *((bounds,) if bounds is not None else ()))

        avg = np.zeros(m); avg_sweeps = 0
        pip_ret = np.zeros(m); m2_ret = np.zeros(m)
        if slot is not None and direct_moments:
            avg, m2_ret = slot.mean, slot.second
        h2_sum = 0.0; h2_draws = 0
        h2_ret = np.empty(num_iter)
        max_updates = (burn_in + num_iter) // max(theta_every, 1) + 2
        theta_ret = np.empty((max_updates, K)); n_theta_ret = 0
        phi_ret = np.empty((max_updates, K)) if learn_variance else None
        n_phi_ret = 0
        # Burn-in companions: values the chain computes anyway, retained for
        # reporting only -- never fed into moments, theta sums, or mixing.
        h2_burn = np.empty(burn_in)
        theta_burn = np.empty((max_updates, K)); n_theta_burn = 0
        phi_burn = np.empty((max_updates, K)) if learn_variance else None
        n_phi_burn = 0
        theta_sum = np.zeros(K); theta_sq_sum = np.zeros(K); theta_draws = 0
        # The untraced path assigns every element of these genome-length
        # buffers (a validated block cover), so they are reused, not zeroed;
        # the traced path accumulates and clears them first. A chunk of at
        # most eight sweeps is never split by PIP tracing, so its moments go
        # straight into the retained sums in the same arithmetic order;
        # longer chunks and variance learning keep the chunk intermediates.
        pip_sum = np.empty(m) if slot is None else slot.pip
        rb_sum = np.empty(0 if direct_moments else m)
        m2_sum = np.empty(0 if direct_moments else m)
        if slot is not None and not direct_moments:
            rb_sum, m2_sum = slot.mean, slot.second
        max_chunk = min(theta_every, burn_in + num_iter)
        h2_path_buf = np.empty(max_chunk)
        scratch = (np.empty(m, dtype=np.float32)
                   if pip_accumulator is not None else None)
        trace_rows = min(_PIP_TRACE_MAX_SWEEPS, max_chunk)
        # With one traced sweep per chunk, contiguous native blocks write
        # their conditional PIPs straight into ``scratch``, the vector the
        # accumulator reads, rather than into private traces copied there.
        direct_trace = (pip_accumulator is not None and groups is not None
                        and slot is None and trace_rows == 1)
        trace_buffers = (
            [scratch[selector].reshape(1, -1) if direct_trace
             else slot.traces[bi] if slot is not None and bi in slot.traces
             else np.empty((trace_rows, idx.size), dtype=np.float32)
             for bi, (_kind, _R, idx, selector, _sc) in enumerate(blks)]
            if pip_accumulator is not None else None)
        if groups:
            from numba.typed import List
            numba_states = List(states)
            workspaces = (slot.workspaces if slot is not None else List([workspace] + [
                _make_funct_workspace(workspace.beta.size, workspace.state.size,
                                      max_chunk, uniform_slab=not learn_variance,
                                      factor_size=workspace.factor_row.size)
                for _ in range(block_ncores - 1)]))
            native_traces = List(trace_buffers if trace_buffers is not None
                                 else [_EMPTY_TRACE] * len(blks))
        block_seeds = (np.empty(len(blks), dtype=np.uint32) if slot is None
                       else slot.seeds)
        if fused:
            h2_by_block = (np.empty((len(blks), max_chunk)) if slot is None
                           else slot.h2)

        if rust_slots and slot is None:
            chain = (p_j, slab_j, curr, pip_sum, avg if direct_moments else rb_sum,
                     m2_ret if direct_moments else m2_sum, block_seeds, h2_by_block)
            rust_sweep = rust.bind(rust_ncores, row_spans, beta_hat, n, [chain], [states],
                                   [trace_buffers] if trace_buffers is not None else None)

        def _run_blocks(ns, sc, resync, traced, h2_path):
            """A seed belongs to its source block and call, independent of scheduling."""
            if sc + len(blks) > seed_stride:
                raise RuntimeError("internal: funct block seeds left the chain's range")
            _block_seeds(seed_key, seed_base + sc, block_seeds)
            if fused:
                def sweep(chain_groups):
                    if not chain_groups:
                        return
                    _run_funct_groups(
                        chain_groups, beta_hat, n, p_j, slab_j, curr, numba_states,
                        block_seeds, ns, resync, native_traces, workspaces,
                        pip_sum, avg if direct_moments else rb_sum,
                        m2_ret if direct_moments else m2_sum,
                        h2_by_block, traced, block_ncores > 1,
                        direct_moments, done >= burn_in)
                if slot is None:
                    if rust_slots:
                        rust_sweep(ns, resync, traced, not direct_moments or done >= burn_in,
                                   direct_moments or traced)
                    sweep(groups)
                else:
                    # The driver sweeps the group's shared blocks for every chain
                    # and calls ``sweep`` for this chain's other blocks.
                    yield _LockstepStep(int(ns), bool(resync), bool(traced),
                                        done >= burn_in, sweep)
            if groups is None:
                h2_path.fill(0.0)
                for bi in standard_slots:
                    selector = blks[bi][3]
                    trace = trace_buffers[bi][:ns] if traced else _EMPTY_TRACE
                    cb, _h2b, ps, rs, ms, state, h2b_path = _run_block(
                        bi, p_j, slab_j, ns, int(block_seeds[bi]),
                        resync, trace)
                    curr[selector] = cb; states[bi][:] = state
                    if traced:
                        pip_sum[selector] += ps
                        rb_sum[selector] += rs
                        m2_sum[selector] += ms
                    else:
                        pip_sum[selector] = ps
                        rb_sum[selector] = rs
                        m2_sum[selector] = ms
                    if fused:
                        h2_by_block[bi, :ns] = h2b_path
                    else:
                        h2_path += h2b_path
            if fused:
                _sum_block_paths_jit(h2_by_block, h2_path)
            return sc + len(blks)

        # Algorithm 3's cadence: chunks of theta_every sweeps, the last
        # burn-in chunk cut at burn_in, so a chunk is wholly burn-in or wholly
        # retained. Priors (p_j, slab_j and the fed-back h2) are frozen within
        # a chunk; the maps update only at chunk ends at or past
        # annotation_start, from that chunk's averaged conditional PIPs.
        done = 0; sc = 0
        # (theta, phi, normaliser, clip counts) of the last full refresh, kept
        # only while rel == exp(0) == 1 exactly (no variance map, or phi still
        # zero). Until theta or phi moves -- every chunk before
        # annotation_start, after an EB hold, and throughout a fixed map --
        # p_j and the normaliser repeat bit for bit, and both refresh paths
        # form slab as exactly h2 / normaliser, so only that fill is redone.
        last_refresh = None
        while done < burn_in + num_iter:
            ns = min(theta_every, burn_in + num_iter - done)
            if done < burn_in:
                ns = min(ns, burn_in - done)
            if (last_refresh is not None
                    and np.array_equal(theta_c, last_refresh[0])
                    and np.array_equal(phi_c, last_refresh[1])):
                slab_j.fill(h2 / last_refresh[2])
                clip_counts += last_refresh[3]
            else:
                clips_before = clip_counts.copy()
                if batch_updates:
                    total = yield _RefreshStep(theta_c, h2, clip_counts)
                else:
                    total = _refresh_priors_dispatch(
                        A, theta_c, phi_c, h2, learn_variance, learn, p_j,
                        slab_j, clip_counts, xbuf, link_s, eta)
                last_refresh = None
                if total is not None and not (learn_variance and np.any(phi_c)):
                    last_refresh = (theta_c.copy(), phi_c.copy(), float(total),
                                    clip_counts - clips_before)
            # Start screen: with mean prior information n*slab below one, the
            # sweeps shrink hard, realised h2 falls, and the fed-back h2 can
            # shrink the next chunk's slab further (an h2/p feedback basin).
            if done == 0:
                initial_prior = {"mean_p": float(np.mean(p_j)),
                                 "mean_n_slab": _mean_n_slab(n, slab_j, blks, m)}
            if done == 0 and initial_prior["mean_n_slab"] < 1.0 and (
                    h2_init < 0.005 or initial_prior["mean_p"] > 0.2):
                warnings.warn(
                    "funct: low-information starting prior (mean n*slab < 1) "
                    "with small h2 or diffuse inclusion can enter an h2/p "
                    "feedback basin; compare dispersed starting values.",
                    RuntimeWarning, stacklevel=3)
            resync = _resync_now(done, ns)        # ~every-100-sweeps drift clear

            h2_chunk_sum = 0.0
            if pip_accumulator is None:
                h2_path = h2_path_buf[:ns]
                sc = yield from _run_blocks(int(ns), sc, resync, False, h2_path)
                _check_diverged(
                    curr, f"blocks, sweeps {done + 1}..{done + ns}")
                np.clip(h2_path, lo, hi, out=h2_path)
                h2 = float(h2_path[-1])                # global heritability
                h2_chunk_sum = float(np.sum(h2_path))
                if done >= burn_in:
                    h2_ret[done - burn_in:done - burn_in + ns] = h2_path
                else:
                    # never straddles: burn-in chunks end at burn_in
                    h2_burn[done:done + ns] = h2_path
            else:
                # Sub-cap traced chunks at 8 sweeps (bounds the per-block trace
                # buffers); at the default theta_every=1 this is one sub-chunk
                # per block, seed-consuming identical to the untraced path.
                pip_sum.fill(0.0); rb_sum.fill(0.0); m2_sum.fill(0.0)
                sub = 0
                while sub < ns:
                    nsub = min(_PIP_TRACE_MAX_SWEEPS, ns - sub)
                    h2_path = h2_path_buf[:nsub]
                    sc = yield from _run_blocks(
                        int(nsub), sc, resync and sub == 0, True, h2_path)
                    _check_diverged(
                        curr, f"blocks, sweeps "
                              f"{done + sub + 1}..{done + sub + nsub}")
                    np.clip(h2_path, lo, hi, out=h2_path)
                    h2 = float(h2_path[-1])
                    h2_chunk_sum += float(np.sum(h2_path))
                    if done >= burn_in:
                        h2_ret[done - burn_in + sub:
                               done - burn_in + sub + nsub] = h2_path
                        for t in range(nsub):
                            if not direct_trace:
                                for bi, (_kind, _R, _idx, selector,
                                         _sc) in enumerate(blks):
                                    scratch[selector] = trace_buffers[bi][t]
                            pip_accumulator.update(scratch)
                    else:
                        h2_burn[done + sub:done + sub + nsub] = h2_path
                    sub += nsub
            if done >= burn_in:
                if not direct_moments:
                    avg += rb_sum
                    m2_ret += m2_sum
                avg_sweeps += ns
                pip_ret += pip_sum
                h2_sum += h2_chunk_sum
                h2_draws += ns
            done += ns

            if (learn_theta or learn_variance) and done >= annotation_start:
                # The EB hold needs the mass before clipping. Once the retained
                # sums have been updated, only phi still needs raw PIP sums.
                # The next chunk overwrites or clears every entry.
                mass = float(np.sum(pip_sum)) / ns
                if learn_variance:
                    pip = np.clip(pip_sum / ns, 1e-6, 1 - 1e-6)
                else:
                    pip = pip_sum
                    if ns != 1:
                        np.divide(pip, ns, out=pip)
                    np.clip(pip, 1e-6, 1 - 1e-6, out=pip)
            phi_next = None
            if learn_theta and done >= annotation_start:
                tele.n_theta_updates += 1
                if learn == "eb" and learn_variance:
                    # Both maps from one standardized pass over the design.
                    theta_c, phi_next = _update_theta_phi_eb(
                        A, pip, theta_c, m2_sum, pip_sum, phi_c, ridge, pen,
                        xbuf, wbuf, tele, link_s, eta, mass)
                elif batch_updates:
                    if not _eb_holds(pip, tele, mass):
                        grad, H = yield _GramStep(theta_c)
                        theta_c = _eb_step(A, pip, theta_c, grad, H, ridge,
                                           pen, xbuf, tele)
                elif (learn == "eb" and isinstance(A.sparse, _FitRows)
                      and A.sparse.compact and done < burn_in + num_iter and mass >= 0.5):
                    # Only independent chains. The final diagnostics still
                    # need the prior actually used by the last sweep.
                    ahead = [link_s, False]
                    theta_c = _update_theta_eb(A, pip, theta_c, ridge, pen, xbuf,
                                               wbuf, tele, link_s, eta, mass, ahead)
                    last_refresh = None
                    if ahead[1]:
                        total, clips = _replay_link(link_s, p_j)
                        last_refresh = (theta_c.copy(), phi_c.copy(), total, clips)
                else:
                    theta_c = _update_theta(A, pip, theta_c, learn, ridge,
                                            pen, rng, xbuf, wbuf, zbuf, tele,
                                            link_s, eta, mass)
                if done > burn_in:
                    theta_ret[n_theta_ret] = theta_c
                    n_theta_ret += 1
                    theta_sum += theta_c; theta_sq_sum += theta_c * theta_c
                    theta_draws += 1
                else:
                    theta_burn[n_theta_burn] = theta_c
                    n_theta_burn += 1
            if learn_variance and done >= annotation_start:
                phi_c = (phi_next if phi_next is not None else
                         _update_phi(A, m2_sum, pip_sum, pip, phi_c, ridge,
                                     pen, xbuf, wbuf))
                if done > burn_in:
                    phi_ret[n_phi_ret] = phi_c
                    n_phi_ret += 1
                else:
                    phi_burn[n_phi_burn] = phi_c
                    n_phi_burn += 1
            if on_sweeps is not None:
                on_sweeps(done)
        if h2_draws != num_iter:
            raise RuntimeError("internal functional h2 draw count is inconsistent")
        tele.prior_clip_lo = int(clip_counts[0])
        tele.prior_clip_hi = int(clip_counts[1])
        h2_mean = h2_sum / h2_draws
        final_prior = {"mean_p": float(np.mean(p_j)),
                       "mean_n_slab": _mean_n_slab(n, slab_j, blks, m)}
        return _ChainFit(avg=avg, avg_sweeps=avg_sweeps, h2_mean=h2_mean,
                         theta_c=theta_c, theta_sum=theta_sum,
                         theta_sq_sum=theta_sq_sum, theta_draws=theta_draws,
                         phi_c=phi_c, pip_retained=pip_ret,
                         m2_retained=m2_ret, h2_path=h2_ret,
                         theta_path=theta_ret[:n_theta_ret],
                         final_prior=final_prior, initial_prior=initial_prior,
                         phi_path=(phi_ret[:n_phi_ret]
                                   if learn_variance else None),
                         h2_burn_path=h2_burn,
                         theta_burn_path=theta_burn[:n_theta_burn],
                         phi_burn_path=(phi_burn[:n_phi_burn]
                                        if learn_variance else None),
                         telemetry=tele)

    def _fit(chain_seed, pip_accumulator, on_sweeps, chain_index=0):
        steps = _fit_steps(chain_seed, pip_accumulator, on_sweeps,
                           chain_index=chain_index)
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value
        raise RuntimeError("internal: a lone funct chain yielded a lockstep step")

    lockstep_groups = ([g for g in groups if g["lowrank"] and g["int8"]]
                       if lockstep and not rust_slots else [])
    sparse = A.sparse
    batchable_design = (sparse.moment_parts > 1 if sparse is not None else
                        _GRAM_FLOAT32 and _is_wide(A) and _streams_raw_rows(A))
    lockstep_batched_updates = bool(
        lockstep and _LOCKSTEP_BATCHED_UPDATES and learn_theta and learn == "eb"
        and not learn_variance and batchable_design)
    execution["lockstep_batched_updates"] = lockstep_batched_updates
    other_groups = ([g for g in groups if not (g["lowrank"] and g["int8"])]
                    if lockstep and not rust_slots else groups)

    def _fit_group(members, on_step=None):
        """Run up to four chains in lockstep; ``members`` are
        ``(seed, pip_accumulator, on_sweeps, chain_index)`` and the fits
        return in order.

        The chains step together: each runs to its next block sweep (its
        annotation update in between, the chains concurrently when the
        threading layer allows), then one kernel sweeps the supported blocks for
        all of them and each chain sweeps its other blocks in turn. Chains
        share the group's scratch, so memory does not grow with the slots.
        """
        if lockstep_groups or other_groups:
            from numba.typed import List
        C = _LOCKSTEP_SLOTS
        if not 0 < len(members) <= C:
            raise ValueError(f"a lockstep group holds 1 to {C} chains")
        max_chunk = min(theta_every, burn_in + num_iter)
        trace_rows = min(_PIP_TRACE_MAX_SWEEPS, max_chunk)
        nb = len(blks)
        curr_g = np.zeros((C, m)); p_g = np.empty((C, m))
        slab_g = np.empty((C, m if learn_variance else 1))
        pip_g = np.zeros((C, m)); mean_g = np.zeros((C, m)); second_g = np.zeros((C, m))
        h2_g = np.zeros((C, nb, max_chunk))
        seeds_g = np.zeros((C, nb), dtype=np.uint32)
        lr_states, lr_traces = [], []
        for g in lockstep_groups:
            lr_states.append(List([np.zeros((C, blks[s][1].U.shape[1]))
                                   for s in g["slots"]]))
            lr_traces.append(List([np.zeros((C, trace_rows, blks[s][2].size),
                                            dtype=np.float32)
                                   for s in g["slots"]]))
        lr_slots = [s for g in lockstep_groups for s in g["slots"]]
        lockstep_ws = List([_make_lockstep_workspace(
            max(blks[s][2].size for s in lr_slots),
            max(blks[s][1].U.shape[1] for s in lr_slots),
            not learn_variance) for _ in range(block_ncores)]) if lr_slots else None
        # Scratch for the chains' other blocks only, which they sweep in turn.
        others = [blks[s] for g in other_groups for s in g["slots"]]
        chain_ws = None
        if others:
            max_rows = max(idx.size for _, _, idx, _, _ in others)
            max_state = max(R.rank if kind == "lr" else idx.size
                            for kind, R, idx, _, _ in others)
            factor_size = max((_funct_factor_size(idx.size, R.rank, R.is_int8)
                               for kind, R, idx, _, _ in others if kind == "lr"), default=0)
            chain_ws = List([_make_funct_workspace(max_rows, max_state, max_chunk,
                             uniform_slab=not learn_variance, factor_size=factor_size)
                             for _ in range(block_ncores)])
        # Reuse the traced chunk's PIP rows. The dense Gram also uses one
        # standardized chunk shared by the slots' weighted halves.
        batched = lockstep_batched_updates
        link_g = np.zeros((C if sparse is None else len(members), m)) if batched else None
        if batched and sparse is None:
            rows = min(m, _GRAM_CHUNK)
            x32_g = np.empty((rows, A.n_active), dtype=np.float32)
            w32_g = np.empty((C, rows, A.n_active), dtype=np.float32)
        slots = []
        for c in range(len(members)):
            states_c, traces_c = {}, {}
            for i in rust_slots:
                ld, idx = blks[i][1:3]
                states_c[i] = np.zeros(ld.rank if blks[i][0] == "lr" else idx.size)
                traces_c[i] = np.empty((trace_rows, idx.size), dtype=np.float32)
            for gi, g in enumerate(lockstep_groups):
                for b, s in enumerate(g["slots"]):
                    states_c[int(s)] = lr_states[gi][b][c]
                    traces_c[int(s)] = lr_traces[gi][b][c]
            slots.append(_LockstepSlot(
                curr=curr_g[c], p=p_g[c], slab=slab_g[c], pip=pip_g[c],
                mean=mean_g[c], second=second_g[c], h2=h2_g[c],
                seeds=seeds_g[c], states=states_c, traces=traces_c,
                workspaces=chain_ws, batched_updates=batched,
                link=None if link_g is None else link_g[c]))
        if rust_slots:
            rust_sweep = rust.bind(
                rust_ncores, row_spans, beta_hat, n,
                [(s.p, s.slab, s.curr, s.pip, s.mean, s.second, s.seeds, s.h2) for s in slots],
                [s.states for s in slots], [s.traces for s in slots])
        gens = [_fit_steps(seed, acc, on_sweeps, slot=slots[c], chain_index=index)
                for c, (seed, acc, on_sweeps, index) in enumerate(members)]
        outs = [None] * len(members)
        steps = [None] * len(members)
        active = np.zeros(C, dtype=np.bool_)
        # Chains update concurrently on at most the group's threads: a
        # one-thread group steps them one at a time.
        advancers = (min(len(members), block_ncores)
                     if execution["lockstep_concurrent_chains"] else 1)
        concurrent = advancers > 1
        per_chain = (max(1, block_ncores // len(members)) if concurrent
                     else block_ncores)
        if not A.parallel:
            per_chain = 1

        values = [None] * len(members)

        def advance(c):
            with _funct_thread_mask(per_chain):
                try:
                    steps[c] = gens[c].send(values[c])
                except StopIteration as stop:
                    outs[c] = stop.value
                    steps[c] = None

        lockstep_sweep = (_lockstep_lr8_blocks_parallel if block_ncores > 1
                          else _lockstep_lr8_blocks_jit)
        mask = np.zeros(C, dtype=np.bool_)

        def serve_refreshes(waiting):
            thetas = np.zeros((C, A.K))
            h2s = np.zeros(C)
            for c in waiting:
                thetas[c] = steps[c].theta
                h2s[c] = steps[c].h2
            clips = np.zeros((C, 2), dtype=np.int64)
            totals = np.empty(C)
            with _funct_thread_mask(block_ncores):
                if sparse is None:
                    mask[:] = False
                    mask[waiting] = True
                    kernel = (_lockstep_refresh_parallel_jit if block_ncores > 1
                              else _lockstep_refresh_jit)
                    kernel(A.raw, A.active_idx, A.means, A.scales, thetas, h2s,
                           mask, p_g, slab_g, link_g, clips, totals)
                else:
                    kernel = (_sparse_refresh_parallel_jit if block_ncores > 1
                              else _sparse_refresh_jit)
                    kernel(sparse.offsets, sparse.columns, sparse.values, sparse.centre,
                           thetas, h2s, tuple(waiting), p_g, slab_g, link_g,
                           _NO_PREDICTORS, clips, totals)
            for c in waiting:
                steps[c].clip_counts[:] += clips[c]
                values[c] = float(totals[c])

        def serve_grams(waiting):
            grads = np.zeros((C, A.K))
            Hs = np.zeros((C, A.K, A.K))
            if sparse is not None:
                with _funct_thread_mask(block_ncores):
                    sparse.batched_moments(pip_g, link_g, tuple(waiting), grads, Hs,
                                           parallel=block_ncores > 1)
                for c in waiting:
                    values[c] = (grads[c], Hs[c])
                return
            mask[:] = False
            mask[waiting] = True
            kernel = (_lockstep_gram_rows_parallel_jit if block_ncores > 1
                      else _lockstep_gram_rows_jit)
            for lo in range(0, m, _GRAM_CHUNK):
                hi = min(lo + _GRAM_CHUNK, m)
                rows = hi - lo
                with _funct_thread_mask(block_ncores):
                    kernel(A.raw, A.active_idx, A.means, A.scales, lo, rows,
                           link_g, pip_g, mask, grads, Hs[:, 0, :],
                           x32_g[:rows], w32_g[:, :rows])

                def sgemm(c, rows=rows):
                    Hs[c, 1:, 1:] += x32_g[:rows].T @ w32_g[c, :rows]
                if pools is not None:
                    for future in [pools[c].submit(sgemm, c) for c in waiting]:
                        future.result()
                else:
                    for c in waiting:
                        sgemm(c)
            for c in waiting:
                Hs[c, 1:, 0] = Hs[c, 0, 1:]
                values[c] = (grads[c], Hs[c])

        resume = list(range(len(members)))
        pools = None
        try:
            if concurrent:
                # Each chain keeps one thread, as a chain worker does: its
                # buffers stay with one thread's allocator from step to step.
                from concurrent.futures import ThreadPoolExecutor
                threads = [ThreadPoolExecutor(max_workers=1)
                           for _ in range(advancers)]
                pools = [threads[c % advancers] for c in range(len(members))]
            while True:
                if pools is not None and len(resume) > 1:
                    for future in [pools[c].submit(advance, c) for c in resume]:
                        future.result()
                else:
                    for c in resume:
                        advance(c)
                for c in resume:
                    values[c] = None
                live = [c for c in range(len(members)) if steps[c] is not None]
                if not live:
                    break
                # Serve map work first; a chain at its sweep waits for the rest.
                waiting = [c for c in live if isinstance(steps[c], _RefreshStep)]
                if waiting:
                    serve_refreshes(waiting)
                    resume = waiting
                    continue
                waiting = [c for c in live if isinstance(steps[c], _GramStep)]
                if waiting:
                    serve_grams(waiting)
                    resume = waiting
                    continue
                if len(live) != len(members):
                    raise RuntimeError("internal: lockstep chains left in step")
                first = steps[live[0]]
                if not first.traced:
                    raise RuntimeError("internal: lockstep chains run traced")
                key = (first.ns, first.resync, first.traced, first.retain)
                if any((steps[c].ns, steps[c].resync, steps[c].traced,
                        steps[c].retain) != key for c in live):
                    raise RuntimeError("internal: lockstep chains out of step")
                active[:] = False
                active[live] = True
                with _funct_thread_mask(block_ncores):
                    if rust_slots:
                        rust_sweep(first.ns, first.resync, True, not direct_moments or first.retain, True)
                    for gi, g in enumerate(lockstep_groups):
                        lockstep_sweep(
                            g["payloads"], g["residuals"], g["starts"], g["sizes"],
                            g["slots"], g["scales"], g["order"], g["bounds"],
                            beta_hat, n, p_g, slab_g, curr_g, lr_states[gi],
                            seeds_g, first.ns, first.resync, lr_traces[gi],
                            lockstep_ws, active, h2_g, pip_g, mean_g, second_g,
                            not direct_moments or first.retain)
                    for c in live:
                        steps[c].sweep(other_groups)
                if on_step is not None:
                    on_step()
                resume = live
        finally:
            for pool in set(pools or ()):
                pool.shutdown()
            for gen in gens:
                gen.close()
        return outs

    validation_blocks = [
        (R, idx) for _kind, R, idx, _selector, _scale in blks]

    def _validate(beta):
        return validate_block_fitted_effects(
            validation_blocks, beta, model="ldpred3_auto_funct_blocks")

    pooled, chain_fits, rhat = _pool_funct_chains(
        _fit, m, st.n_chains, num_iter, st.seed, ncores=execution["workers"],
        validate_effects=_validate, progress=progress, burn_in=burn_in,
        block_ncores=block_ncores, fit_group=_fit_group if lockstep else None)
    result = _finalize_funct(
        pooled, chain_fits, learn=learn, learn_variance=learn_variance,
        learn_theta=learn_theta, names=A.names, dropped=A.dropped,
        rhat=rhat, n_chains=st.n_chains, scheme=st.scheme)
    result.beta_est = _validate(result.beta_est)
    if learn_variance and result.phi is not None:
        result.diagnostics["phi_clip_fraction"] = _phi_clip_fraction(
            st.A, result.phi)
    return result


def _shared_funct_doc(head, single):
    """Append the single-LD driver's documentation from ``annotations`` on."""
    if head is None or single is None:  # python -OO strips docstrings
        return head
    head, single = inspect.cleandoc(head), inspect.cleandoc(single)
    return head + "\n" + single[single.index("\nannotations : ") + 1:]


ldpred3_auto_funct_blocks.__doc__ = _shared_funct_doc(
    ldpred3_auto_funct_blocks.__doc__, ldpred3_auto_funct.__doc__)
