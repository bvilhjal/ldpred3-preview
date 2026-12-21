"""Scalar auto updates, independent of the representation used for LD.

The independent model has ``p ~ Beta(a_p, b_p)`` and
``v ~ InverseGamma(a_v, b_v)``, independently; causal effect j has variance
``v * slab_w[j]``. Its two conditional draws are therefore ordinary conjugate
updates. In contrast, LDpred2's bootstrapped MLE and tempered count update are
an empirical-Bayes algorithm, not draws from that joint posterior.

The MLE objective and variance-step bounds follow bigsnpr 1.12.21's
``src/optim-MLE-alpha.h`` and ``src/ldpred2-auto.cpp``. We profile the same
bounded objective using NumPy; we do not reproduce R's L-BFGS-B trajectory or
random-number stream. The legacy update deliberately stays in the samplers
(``_kernels``); docs/inference.md#choosing-the-auto-update compares the three.
"""

from contextvars import ContextVar
import math
import warnings

import numpy as np

from ._numba import _jit_nogil
from .methods import DEFAULT_AUTO_UPDATE as DEFAULT_AUTO_UPDATE


AUTO_UPDATES = ("legacy", "ldpred2-mle", "independent-gibbs")
_ALPHA_BOUNDS = (-1.5, 0.5)
_P_BOUNDS = (1e-5, 1.0)
_MLE_ALPHA_BURN_IN = ContextVar("mle_alpha_burn_in", default=0)


@_jit_nogil
def _screened_independent_stats(beta, slab_w, uniform):
    """Return ``(diverged, K, Q_w)`` in one pass over the effects.

    ``diverged`` is the driver's runaway-effect test (a NaN or ``|beta_j| >
    1e3``, infinities included) and then gives ``(True, -1, nan)``. Otherwise
    ``K = #{j: beta_j != 0}`` and ``Q_w = sum beta_j**2/w_j``, summed in index
    order; a uniform ``slab_w`` divides once at the end. 16-effect chunks are
    screened by branch-free reductions (nothing reassociated), and only chunks
    holding a nonzero replay the in-order count and sum, which zeros never enter.
    """
    m = beta.shape[0]
    lim = 1e3
    count, total = 0, 0.0
    for j0 in range(0, m, 16):
        j1 = min(m, j0 + 16)
        nonzero = False
        bad = False
        for j in range(j0, j1):
            effect = beta[j]
            nonzero |= effect != 0.0
            bad |= not (abs(effect) <= lim)
        if bad:
            return True, -1, np.nan
        if nonzero:
            for j in range(j0, j1):
                effect = beta[j]
                if effect != 0:
                    count += 1
                    total += effect * effect if uniform else effect * effect / slab_w[j]
    if uniform:
        total /= slab_w[0]
    return False, count, total


def _positive_pair(value, name):
    try:
        if isinstance(value, (str, bytes)):
            raise ValueError
        values = tuple(value)
        if any(isinstance(x, (bool, np.bool_)) for x in values):
            raise ValueError
        a, b = (float(x) for x in values)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain two finite positive numbers") from None
    if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0):
        raise ValueError(f"{name} must contain two finite positive numbers")
    return a, b


def _validate_causal_counts(causal_counts, m, p_a, p_b):
    """Validate Beta-mixture inputs without constructing a conditional-mean path."""
    if (isinstance(m, (bool, np.bool_))
            or not isinstance(m, (int, np.integer)) or m <= 0):
        raise ValueError("m must be a positive integer")
    p_a, p_b = _positive_pair((p_a, p_b), "p_prior")
    counts = np.asarray(causal_counts)
    if counts.ndim != 1 or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("causal_counts must be a one-dimensional integer array")
    if not counts.size:
        raise ValueError("causal_counts must not be empty")
    if np.any(counts < 0) or np.any(counts > m):
        raise ValueError("causal_counts must lie between zero and m")
    return counts, p_a, p_b


def _rao_blackwell_p_path(causal_counts, m, p_a=1.0, p_b=1.0):
    """``E[p | gamma]`` for each independent-Gibbs causal count.

    ``p | gamma ~ Beta(p_a + k, p_b + m - k)``. That conditional mean
    integrates out the Beta draw without changing the Gibbs transition or its
    random-number stream.
    """
    counts, p_a, p_b = _validate_causal_counts(causal_counts, m, p_a, p_b)
    return (counts.astype(np.float64) + float(p_a)) / (
        float(m) + float(p_a) + float(p_b))


def _beta_continued_fraction(a, b, x, *, max_iter=1000, tol=2e-12):
    """Vectorised continued fraction used by the NumPy-only beta-CDF fallback."""
    tiny = np.finfo(float).tiny
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(a)
    d = 1.0 - qab * x / qap
    d[np.abs(d) < tiny] = tiny
    d = 1.0 / d
    value = d.copy()
    for iteration in range(1, max_iter + 1):
        twice = 2 * iteration
        step = iteration * (b - iteration) * x / (
            (qam + twice) * (a + twice))
        d = 1.0 + step * d
        d[np.abs(d) < tiny] = tiny
        c = 1.0 + step / c
        c[np.abs(c) < tiny] = tiny
        d = 1.0 / d
        value *= d * c

        step = -(a + iteration) * (qab + iteration) * x / (
            (a + twice) * (qap + twice))
        d = 1.0 + step * d
        d[np.abs(d) < tiny] = tiny
        c = 1.0 + step / c
        c[np.abs(c) < tiny] = tiny
        d = 1.0 / d
        delta = d * c
        value *= delta
        if np.max(np.abs(delta - 1.0)) <= tol:
            if not np.all(np.isfinite(value)):
                break
            return value
    raise FloatingPointError("beta conditional CDF did not converge")


def _regularized_beta_cdf(x, a, b, log_normalizer=None):
    """Regularized incomplete beta for positive vector shapes and scalar x.

    This is used only when SciPy is unavailable. Symmetry keeps the continued
    fraction on its stable side; callers precompute ``log_normalizer`` while
    inverting one mixture repeatedly.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x <= 0.0:
        return np.zeros_like(a)
    if x >= 1.0:
        return np.ones_like(a)
    if log_normalizer is None:
        log_normalizer = np.fromiter(
            (math.lgamma(float(ai + bi)) - math.lgamma(float(ai))
             - math.lgamma(float(bi)) for ai, bi in zip(a, b)),
            dtype=float, count=len(a))
    result = np.empty_like(a)
    direct = x < (a + 1.0) / (a + b + 2.0)
    if np.any(direct):
        ad, bd = a[direct], b[direct]
        front = np.exp(log_normalizer[direct] + ad * math.log(x)
                       + bd * math.log1p(-x))
        result[direct] = front * _beta_continued_fraction(ad, bd, x) / ad
    if np.any(~direct):
        ar, br = b[~direct], a[~direct]
        front = np.exp(log_normalizer[~direct] + b[~direct] * math.log1p(-x)
                       + a[~direct] * math.log(x))
        result[~direct] = 1.0 - (
            front * _beta_continued_fraction(ar, br, 1.0 - x) / ar)
    return np.clip(result, 0.0, 1.0)


def _rao_blackwell_p_interval(causal_counts, m, p_a=1.0, p_b=1.0):
    """95% interval inverting the empirical mixture of exact ``p | gamma`` Betas."""
    counts, p_a, p_b = _validate_causal_counts(causal_counts, m, p_a, p_b)
    probs = (0.025, 0.975)

    unique, multiplicity = np.unique(counts, return_counts=True)
    k = unique.astype(float)
    a = p_a + k
    b = p_b + (m - k)
    weights = multiplicity.astype(float) / counts.size

    def checked(value):
        value = float(value)
        if not np.isfinite(value):
            raise FloatingPointError("beta conditional mixture CDF is non-finite")
        return min(max(value, 0.0), 1.0)

    try:
        from scipy.special import betainc
    except ImportError:                         # NumPy-only base installation
        total = float(m) + float(p_a) + float(p_b)
        log_normalizer = np.fromiter(
            (math.lgamma(total) - math.lgamma(float(ai)) - math.lgamma(float(bi))
             for ai, bi in zip(a, b)), dtype=float, count=len(a))

        def betainc(a, b, x):
            return _regularized_beta_cdf(x, a, b, log_normalizer=log_normalizer)

    def mixture_cdf(x):
        if x > 0.5:
            return 1.0 - checked(weights @ betainc(b, a, 1.0 - x))
        return checked(weights @ betainc(a, b, x))

    cdf_tol = 1e-10
    quantiles = np.empty(len(probs))
    for qi, probability in enumerate(probs):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            midpoint = (lo + hi) / 2.0
            if mixture_cdf(midpoint) < probability:
                lo = midpoint
            else:
                hi = midpoint
        x = (lo + hi) / 2.0
        if abs(mixture_cdf(x) - probability) <= cdf_tol:
            quantiles[qi] = x
            continue
        # A fixed absolute resolution misses quantiles far below 2**-60.
        # Refine only unresolved left tails. Near one the linear bracket
        # already spans at most two adjacent floats, even for a tiny p_b.
        if hi <= 0.5:
            log_lo = math.log(max(lo, math.ulp(0.0)))
            log_hi = math.log(hi)
            for _ in range(60):
                mid = (log_lo + log_hi) / 2.0
                x = math.exp(mid)
                if mixture_cdf(x) < probability:
                    log_lo, lo = mid, x
                else:
                    log_hi, hi = mid, x
        # A rounded midpoint can land on either side of the bracket.
        flo, fhi = mixture_cdf(lo), mixture_cdf(hi)
        if abs(flo - probability) <= cdf_tol:
            x = lo
        elif abs(fhi - probability) <= cdf_tol:
            x = hi
        else:
            # Round outwards so the interval still encloses the target mass.
            x = lo if qi == 0 else hi
            cdf = flo if qi == 0 else fhi
            warnings.warn(
                f"p_ci quantile {probability} cannot be resolved in float64 "
                f"for this conditional Beta mixture. Rounded outwards to {x!r} "
                f"(CDF {cdf:.12g}).",
                RuntimeWarning, stacklevel=2)
        quantiles[qi] = x
    return quantiles


def validate_auto_update(method, variance_prior=None, *, estimate_alpha=False,
                         p_prior=(1.0, 1.0)):
    """Validate controls before loading LD; return the explicit prior or None.

    The default variance prior depends on the number of retained variants and
    is resolved by :class:`AutoUpdater`, not before GWAS filtering.
    """
    if method not in AUTO_UPDATES:
        raise ValueError(f"auto_update must be one of {AUTO_UPDATES}; got {method!r}")
    p_prior = _positive_pair(p_prior, "p_prior")
    if variance_prior is not None:
        if method != "independent-gibbs":
            raise ValueError("variance_prior is only supported with independent-gibbs")
        variance_prior = _positive_pair(variance_prior, "variance_prior")
    if method == "independent-gibbs" and estimate_alpha:
        raise ValueError("independent-gibbs requires fixed alpha; its alpha conditional is not implemented")
    if method == "ldpred2-mle" and p_prior != (1.0, 1.0):
        raise ValueError("ldpred2-mle requires p_prior=(1, 1), as in LDpred2-auto")
    return variance_prior


def _scale_move_sd(n0, quad):
    """Proposal SD of ``log g``: 2.4 times the likelihood's SD along the scale."""
    return 2.4 / math.sqrt(max(n0 * quad, 1.0))


def _scale_move_log_ratio(log_g, signal, quad, n0, variance, prior):
    """Log acceptance ratio of the move ``(beta, v) -> (g beta, g^2 v)``.

    ``signal = beta_hat'beta`` and ``quad = beta'R beta`` at the current
    state, ``prior = (a_v, b_v)``. The likelihood ``n(beta_hat'beta -
    beta'R beta/2)`` changes by ``n(signal(g-1) - quad(g^2-1)/2)``. Given
    ``v``, the K causal effects' normal prior gains ``g^-K``, which the
    K-dimensional Jacobian ``g^K`` cancels, so ``p``, the inclusion pattern
    and the slab weights drop out. The inverse-gamma prior of ``v`` and its
    Jacobian ``g^2`` give ``-2 a_v log g - b_v/(g^2 v) + b_v/v``. The
    proposal SD depends on ``quad``, which the move scales by ``g^2``, so the
    reverse proposal ``-log g`` has its own SD and a Hastings term corrects it.
    When N differs between blocks, both terms include their block's N
    before summation and the caller passes ``n0 = 1``.
    """
    a_v, b_v = prior
    g = math.exp(log_g)
    g2 = g * g
    out = n0 * (signal * (g - 1.0) - 0.5 * quad * (g2 - 1.0))
    out += -2.0 * a_v * log_g - b_v / (g2 * variance) + b_v / variance
    sd, sd_rev = _scale_move_sd(n0, quad), _scale_move_sd(n0, g2 * quad)
    out += (math.log(sd / sd_rev)
            + 0.5 * log_g * log_g * (1.0 / (sd * sd) - 1.0 / (sd_rev * sd_rev)))
    return out


def _mle_profile(alpha, b2, log_var, lower, upper, *, work=None, sum_x=None, x2=None):
    """Bounded normal negative log likelihood, derivative, curvature, scale.

    Profiling log(scale) over an interval preserves convexity in alpha. This
    gives a bracketed one-dimensional solve of the same two-parameter MLE.
    """
    q = 1.0 + alpha
    weighted = np.empty_like(b2) if work is None else work
    sum_x = float(np.sum(log_var)) if sum_x is None else sum_x
    x2 = log_var * log_var if x2 is None else x2
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        np.multiply(log_var, -q, out=weighted)
        np.exp(weighted, out=weighted)
        weighted *= b2
        total = float(np.sum(weighted))
        variance = float(np.clip(total / len(b2), lower, upper))
        weighted_x = float(np.dot(weighted, log_var))
        weighted_x2 = float(np.dot(weighted, x2))
        value = q * sum_x + len(b2) * np.log(variance) + total / variance
        slope = sum_x - weighted_x / variance
        curvature = weighted_x2 / variance
        if lower < variance < upper and total > 0:
            curvature -= weighted_x * weighted_x / (variance * total)
    if not np.all(np.isfinite([value, slope, curvature, variance])):
        raise FloatingPointError("ldpred2-mle chain diverged: non-finite likelihood")
    return value, slope, max(0.0, curvature), variance


def _fit_ldpred2_mle(b2, log_var, variance, alpha):
    """Optimize the upstream bounded objective on an already bootstrapped set.

    ``log_var`` is *uncentred*. Bounds on the unnormalised scale are not
    invariant to centring when alpha changes. With no causal effects the
    objective is constant and upstream leaves both parameters unchanged.
    """
    if not len(b2):
        return float(alpha), float(variance)
    lower, upper = variance / 2.0, variance * 2.0
    if not (np.isfinite(lower) and np.isfinite(upper) and lower > 0):
        raise FloatingPointError("ldpred2-mle chain diverged: invalid variance-step bounds")
    if log_var is None:
        return float(alpha), float(np.clip(float(np.mean(b2)), lower, upper))
    lo, hi = _ALPHA_BOUNDS
    work, x2, sum_x = np.empty_like(b2), np.square(log_var), float(np.sum(log_var))

    def profile(point):
        return _mle_profile(point, b2, log_var, lower, upper,
                            work=work, sum_x=sum_x, x2=x2)

    left = profile(lo)
    right = profile(hi)
    # Retain the current point on a flat/non-identifiable likelihood. Upstream
    # also starts there, although non-unique optima need not have equal alpha.
    current = float(np.clip(alpha, lo, hi))
    initial = profile(current)
    if abs(initial[1]) <= 1e-10 * len(b2):
        return current, initial[3]
    if left[1] >= 0:
        return float(lo), left[3]
    if right[1] <= 0:
        return float(hi), right[3]
    previous_step = hi - lo
    for _ in range(80):
        value, slope, curvature, fitted = profile(current)
        if abs(slope) <= 1e-10 * len(b2) or hi - lo <= 1e-11:
            return current, fitted
        if slope > 0:
            hi = current
        else:
            lo = current
        candidate = current - slope / curvature if curvature > 0 else np.nan
        # A bound-regime cycle repeats large Newton steps. Require each
        # accepted Newton step to halve the previous step; otherwise bisect.
        # Near the optimum, quadratically shrinking steps remain untouched.
        if (not np.isfinite(candidate) or not lo < candidate < hi
                or abs(candidate - current) > 0.5 * previous_step):
            candidate = (lo + hi) / 2.0
        previous_step = abs(candidate - current)
        current = float(candidate)
    raise FloatingPointError("ldpred2-mle chain diverged: profile optimizer did not converge")


class AutoUpdater:
    """Per-chain scalar update state; LD buffers never enter this object.

    ``slab_w`` is a caller-owned, writable vector with mean-one weights. It is
    updated in place only when estimating alpha. In that case ``loghet`` must
    contain raw ``log(2*af*(1-af))``, and ``variance`` passed to :meth:`update`
    is the mean normalised slab variance used by the shared effect sweep.
    """

    def __init__(self, method, m, p_a=1.0, p_b=1.0, mean_ld=1.0,
                 variance_prior=None, slab_w=None, loghet=None, alpha0=-1.0,
                 estimate_alpha=False, scale_move=False, scale_move_off=None,
                 scale_move_block_n=False):
        prior = validate_auto_update(method, variance_prior,
                                     estimate_alpha=estimate_alpha, p_prior=(p_a, p_b))
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m <= 0:
            raise ValueError("auto update requires a positive variant count")
        self.method, self.m = method, int(m)
        self.p_a, self.p_b = float(p_a), float(p_b)
        self.mean_ld = float(mean_ld)
        if not np.isfinite(self.mean_ld) or self.mean_ld <= 0:
            raise ValueError("mean_ld must be finite and positive")
        self.prior = ((2.0, 0.01 / m) if prior is None else prior) if method == "independent-gibbs" else None
        self.prior_default = method == "independent-gibbs" and prior is None
        self.estimate_alpha = bool(estimate_alpha)
        if not np.isfinite(alpha0):
            raise ValueError("alpha0 must be finite")
        self.alpha0 = float(np.clip(alpha0, *_ALPHA_BOUNDS)) if estimate_alpha else float(alpha0)
        # A fixed flat prior needs one scalar, not an extra genome-sized vector
        # in every active chain. Only a fitted alpha requires writable weights.
        self.slab_w = ((np.ones(m) if estimate_alpha else np.broadcast_to(np.ones(1), (m,)))
                       if slab_w is None else np.asarray(slab_w, dtype=float))
        if (self.slab_w.shape != (m,) or not np.all(np.isfinite(self.slab_w))
                or np.any(self.slab_w <= 0)):
            raise ValueError("slab_w must contain one finite positive weight per variant")
        self._uniform_slab = bool(np.all(self.slab_w == self.slab_w[0]))
        self.loghet = None if loghet is None else np.asarray(loghet, dtype=float)
        if self.loghet is not None and (self.loghet.shape != (m,)
                                       or not np.all(np.isfinite(self.loghet))):
            raise ValueError("loghet must contain one finite log heterozygosity per variant")
        if estimate_alpha and self.loghet is None:
            raise ValueError("estimating alpha requires raw log heterozygosity")
        self._normalizer = 1.0
        self._raw_variance = None
        if estimate_alpha:
            if not self.slab_w.flags.writeable:
                raise ValueError("estimated-alpha slab_w must be writable")
            self._set_weights(self.alpha0)
        self.no_causal_updates = 0
        self._alpha_burn_in = _MLE_ALPHA_BURN_IN.get() if estimate_alpha else 0
        self.alpha_noninformative_updates = self.alpha_scale_bound_updates = 0
        # The joint scale move (independent-gibbs, one N per block): requested
        # and applicable, or the reason it is off.
        if scale_move and method != "independent-gibbs":
            scale_move, scale_move_off = False, "requires_independent_gibbs"
        self.scale_move = bool(scale_move) and scale_move_off is None
        self.scale_move_block_n = scale_move_block_n
        self.scale_move_off = (None if self.scale_move
                               else (scale_move_off or "disabled"))
        self.scale_move_attempts = 0
        self.scale_move_accepted = 0

    def _set_weights(self, alpha):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            np.exp((1.0 + alpha) * self.loghet, out=self.slab_w)
        normalizer = float(np.mean(self.slab_w))
        if (not np.isfinite(normalizer) or normalizer <= 0
                or not np.all(np.isfinite(self.slab_w)) or np.any(self.slab_w <= 0)):
            raise FloatingPointError("ldpred2-mle chain diverged: invalid MAF slab weights")
        self.slab_w /= normalizer
        self._normalizer = normalizer

    def screen(self, beta):
        """Divergence test plus the independent-Gibbs statistics, in one pass.

        Returns ``None`` when an effect diverged (a NaN or ``|beta_j| > 1e3``),
        otherwise the ``(K, Q_w)`` that :meth:`update` accepts as ``stats``,
        identical to the ones it would compute itself. ``independent-gibbs``
        only.
        """
        diverged, count, total = _screened_independent_stats(
            beta, self.slab_w, self._uniform_slab)
        return None if diverged else (count, total)

    def update(self, rng, beta, k, p, h2, variance, alpha, stats=None, *,
               _effects_screened=False):
        """Return ``(p, mean_slab_variance, alpha)`` after one effect sweep.

        ``k`` must equal the nonzero count of ``beta``. The draws, in this
        order on ``rng`` (docs/algorithm.md Equation (8), Algorithm 2):

        - ``independent-gibbs``: ``p ~ Beta(p_a+k, p_b+m-k)``, then
          ``v ~ InverseGamma(a_v + k/2, b_v + Q_w/2)`` drawn as
          ``(b_v + Q_w/2) / Gamma(a_v + k/2, 1)``, ``Q_w = sum beta_j**2/w_j``.
          Both are drawn even when ``k == 0``.
        - ``ldpred2-mle``: ``p = clip(Beta(1 + k/l, 1 + (m-k)/l), 1e-5, 1)``
          with ``l`` the mean LD score; then, if ``k > 0``, ``k`` causal
          indices are bootstrapped with replacement and ``v`` (with fixed
          alpha) becomes ``clip(mean(beta_j**2/w_j), v/2, 2v)`` over them, or
          alpha and the raw-heterozygosity scale are refitted jointly by
          :func:`_fit_ldpred2_mle` and the mean-one weights rebuilt. ``k == 0``
          keeps ``v`` and alpha.

        ``h2`` is accepted for a common sampler call signature, but neither new
        method couples its slab variance to realised genetic variance. Numerical
        failures raise FloatingPointError; no alternate method is substituted.
        ``stats`` is ``(K, Q_w)`` from :meth:`screen` on this ``beta``, which
        saves the independent-Gibbs pass over the effects; it is validated
        like the computed pair.
        ``_effects_screened`` is private to the sampler: its LDpred2 norm
        screen has already rejected every non-finite effect in this sweep.
        """
        if self.method == "legacy":
            raise ValueError("legacy updates remain in the original sampler to preserve its random stream")
        beta = np.asarray(beta)
        if beta.shape != (self.m,):
            raise FloatingPointError("auto-update chain diverged: non-finite or misaligned effects")
        if not np.isfinite(variance) or variance <= 0:
            raise FloatingPointError("auto-update chain diverged: invalid slab variance")
        if self.method == "independent-gibbs":
            actual_k, weighted_ss = (
                (self.screen(beta) or (-1, np.nan)) if stats is None else stats)
            if actual_k < 0 or not np.isfinite(weighted_ss):
                raise FloatingPointError("independent-gibbs chain diverged: non-finite effects or squared norm")
        else:
            if not _effects_screened and not np.all(np.isfinite(beta)):
                raise FloatingPointError("ldpred2-mle chain diverged: non-finite effects")
            causal = np.flatnonzero(beta)
            actual_k = len(causal)
        if k != actual_k:
            raise ValueError("auto update causal count disagrees with the sampled effects")
        if not actual_k:
            self.no_causal_updates += 1
        if self.method == "independent-gibbs":
            shape_a, shape_b = self.p_a + k, self.p_b + (self.m - k)
            p = float(rng.beta(shape_a, shape_b))
            if p == 0.0 or p == 1.0:
                # This is a numerical limit of the generator. Marking a chain
                # divergent here would selectively discard extreme draws.
                reason = "underflowed to zero" if p == 0.0 else "rounded to one"
                raise FloatingPointError(
                    f"independent-gibbs Beta({shape_a:g}, {shape_b:g}) draw for p "
                    f"{reason} in float64. Check p_prior and the causal count K={k}.")
            a, b = self.prior
            gamma = float(rng.gamma(a + 0.5 * k))
            if not np.isfinite(gamma) or gamma <= 0:
                raise FloatingPointError("independent-gibbs chain diverged: invalid precision draw")
            variance = (b + 0.5 * weighted_ss) / gamma
        else:
            p = float(np.clip(rng.beta(1.0 + k / self.mean_ld,
                                       1.0 + (self.m - k) / self.mean_ld), *_P_BOUNDS))
            count_alpha = self.estimate_alpha and self._alpha_burn_in == 0
            if self._alpha_burn_in:
                self._alpha_burn_in -= 1
            if count_alpha and not k:
                self.alpha_noninformative_updates += 1
            if k:
                # The upstream bootstrap uses floor(k * U), one uniform per
                # causal effect. Draw even for k=1 to preserve this contract.
                selected = causal[(rng.random(k) * k).astype(np.intp)]
                b2 = np.square(beta[selected])
                if self.estimate_alpha:
                    if self._raw_variance is None:
                        self._raw_variance = variance / self._normalizer
                    loghet = self.loghet[selected]
                    alpha, raw_variance = _fit_ldpred2_mle(
                        b2, loghet, self._raw_variance, alpha)
                    if count_alpha:
                        if not self._raw_variance / 2.0 < raw_variance < self._raw_variance * 2.0:
                            self.alpha_scale_bound_updates += 1
                        else:
                            from ._kernels import _flat_loghet
                            if k == 1 or _flat_loghet(loghet.min(), loghet.max()):
                                self.alpha_noninformative_updates += 1
                    self._set_weights(alpha)
                    self._raw_variance = raw_variance
                    variance = raw_variance * self._normalizer
                else:
                    b2 /= self.slab_w[selected]
                    alpha, variance = _fit_ldpred2_mle(b2, None, variance, alpha)
        if not (np.isfinite(p) and 0 < p <= 1 and np.isfinite(variance) and variance > 0):
            raise FloatingPointError(f"{self.method} chain diverged: invalid hyperparameters")
        return p, float(variance), float(alpha)

    def try_scale_move(self, rng, signal, quad, n0, variance):
        """One Metropolis-Hastings scale move; return ``(g, variance)``.

        Proposes ``log g ~ N(0, sd**2)`` with standard deviation
        ``sd = 2.4/sqrt(max(n0 * quad, 1))`` (:func:`_scale_move_sd`) and maps
        ``(beta, v)`` to ``(g beta, g^2 v)`` with
        :func:`_scale_move_log_ratio`. ``g == 1`` when rejected; on
        acceptance the caller scales the effects and every state linear in
        them. Draws one normal and one uniform from ``rng``. The effect
        sweeps move ``beta`` one coordinate at a time against fixed ``v``,
        which mixes slowly along this direction when power is low.
        """
        if not self.scale_move:
            raise ValueError("the scale move is off for this chain")
        self.scale_move_attempts += 1
        log_g = float(rng.normal(0.0, _scale_move_sd(n0, quad)))
        u = float(rng.random())
        log_ratio = _scale_move_log_ratio(log_g, signal, quad, n0, variance,
                                          self.prior)
        if not (u < math.exp(min(log_ratio, 0.0))):
            return 1.0, variance
        g = math.exp(log_g)
        new_variance = g * g * variance
        if not (np.isfinite(new_variance) and new_variance > 0):
            raise FloatingPointError("independent-gibbs chain diverged: invalid slab variance")
        self.scale_move_accepted += 1
        return g, new_variance

    def metadata(self):
        """JSON-native effective controls; chain failures are added by callers."""
        result = {"method": self.method, "n_variants": self.m, "p_prior": [self.p_a, self.p_b],
                  "failure_policy": "reject_chain_no_fallback"}
        if self.method == "ldpred2-mle":
            result.update(count_scale=self.mean_ld, p_bounds=list(_P_BOUNDS),
                          bootstrap=True, variance_step_factors=[0.5, 2.0],
                          optimizer="numpy_profile_newton_bisection",
                          optimizer_reference="bigsnpr 1.12.21 bounded normal likelihood",
                          estimate_alpha=self.estimate_alpha,
                          alpha_bounds=list(_ALPHA_BOUNDS),
                          variance_bounds_coordinate=("raw_heterozygosity_scale" if self.estimate_alpha
                                                      else "fixed_weight_scale"),
                          no_causal_updates=self.no_causal_updates)
            if self.estimate_alpha:
                result.update(alpha_noninformative_updates=self.alpha_noninformative_updates,
                              alpha_scale_bound_updates=self.alpha_scale_bound_updates)
        elif self.method == "independent-gibbs":
            result.update(experimental=True, variance_prior={"distribution": "inverse_gamma",
                          "shape": self.prior[0], "rate": self.prior[1],
                          "default_rate": self.prior_default},
                          variance_parameter="mean_causal_slab_variance",
                          estimate_alpha=False, no_causal_updates=self.no_causal_updates,
                          scale_move={"enabled": self.scale_move,
                                      "off_reason": self.scale_move_off,
                                      "move": "(beta, v) -> (g beta, g^2 v) after each p, v draw",
                                      "proposal": "log g ~ N(0, sd^2), sd = 2.4/sqrt(max(n beta'R beta, 1))"},
                          scale_move_attempts=self.scale_move_attempts,
                          scale_move_accepted=self.scale_move_accepted)
            if self.scale_move_block_n:
                result["scale_move"].update(
                    n_policy="block_constant",
                    proposal="log g ~ N(0, sd^2), sd = 2.4/sqrt(max(sum_b n_b beta_b'R_b beta_b, 1))")
        return result
