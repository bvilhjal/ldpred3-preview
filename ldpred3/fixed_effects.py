"""Experimental flat-prior leads for global LDpred3-auto."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from statistics import NormalDist

import numpy as np

from . import _lapack
from ._auto_updates import AutoUpdater
from ._common import (_finite_control, _integer_at_least, _prep_blocks,
                      _resolve_stochastic_seed, _warn_at_caller)
from .ld_repr import dense_ld
from .ldpred3 import AutoResult, ldpred3_by_blocks
from .methods import DEFAULT_AUTO_UPDATE


# Derivation, eqs. 1–8: outputs/reviews/ldpred3/2026-12-21-fixed-effects-pilot/units/math/REPORT.md
@dataclass
class FixedEffectsResult:
    """Full weights in input order and lead statistics in entry order.

    Each t is the residual cross-product given earlier leads, e its COJO
    slope. Automatic selection also reports the background-adjusted effect
    x and its error variance v at entry. tau2_screen comes from pass 1.
    tau2_select is the slab variance used to select leads, re-estimated
    without flagged_blocks if refit_used. Block numbers are zero-based.

    tau2 equals tau2_select for automatic leads. For user leads it is the
    pass-2 slab variance on the original scale, if available. slab_sd_units
    divides |x| (|e| for user leads) by sqrt(tau2). p_est is absent if no
    random variants remain. guard_ratio is keyed by block number.
    """

    beta_est: np.ndarray
    fixed_indices: np.ndarray
    t: np.ndarray
    chi2: np.ndarray
    e: np.ndarray
    slab_sd_units: np.ndarray | None
    beta_fixed: np.ndarray
    dropped_indices: np.ndarray
    h2_random: float
    h2_fixed: float
    h2_est: float
    p_est: float | None
    tau2: float | None
    pass1: AutoResult | None
    pass2: AutoResult | None
    guard_ratio: dict[int, float] | None
    x: np.ndarray | None = None
    v: np.ndarray | None = None
    tau2_screen: float | None = None
    tau2_select: float | None = None
    refit_used: bool = False
    flagged_blocks: tuple[int, ...] = ()


def ldpred3_auto_fixed(blocks, beta_hat, n_eff, *, fixed_effects="auto",
                       c=6.0, c_screen=4.0, p_threshold=5e-8, r2_max=0.9, max_per_block=5,
                       max_total=50, n_ref=None, seed=None, **auto_kwargs) -> FixedEffectsResult:
    """Fit global Auto conditional on a few unpenalized variants.

    Pass zero-based indices in entry order, or "auto" for stepwise selection
    after a plain fit. Adjust each effect x for a Gaussian background of
    variance p_est * tau2 per variant. Screen once at c_screen predictive
    SDs. If any blocks are flagged and at least half the variants remain,
    re-estimate p and tau2 on the unflagged blocks. Then scan all blocks.
    Require conditional p below p_threshold, multiple r² below r2_max and
    |x| > c * sqrt(tau2 + v), with v the error variance of x. Take the
    largest eligible x²/v and condition on it before choosing the next.
    If no lead enters, return the first fit unchanged. The conditional
    fit omits and zeroes variants with multiple r² at least r2_max.

    The inverse-gamma prior is on the original mean slab variance among
    retained variants. Multiply its rate (default 0.01 / number retained)
    by the mean projected weight when changing coordinates.
    h2_fixed is the projected signal less sum(1/N_j)
    over leads, a plug-in without correction for selection. Unequal N within
    blocks is approximate because overlap is unknown. Use block median N
    in the background adjustment and each variant's N for its sampling
    variance and conditional test. Supplying n_ref warns
    when a block's largest lead chi-square divided by n_ref exceeds 20.
    """
    if fixed_effects is None:
        raise ValueError("fixed_effects must be 'auto' or a sequence of indices")
    return ldpred3_by_blocks(
        blocks, beta_hat, n_eff, return_result=True, fixed_effects=fixed_effects,
        c=c, c_screen=c_screen, p_threshold=p_threshold, r2_max=r2_max, max_per_block=max_per_block,
        max_total=max_total, n_ref=n_ref, seed=seed, **auto_kwargs)


def _indices(values, m):
    message = "fixed_effects must be 'auto' or unique integer indices in [0, m)"
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or any(isinstance(j, (bool, np.bool_)) or
                            not isinstance(j, (int, np.integer)) or
                            not 0 <= j < m for j in raw):
        raise ValueError(message)
    idx = raw.astype(np.int64)
    if len(np.unique(idx)) != len(idx):
        raise ValueError(message)
    return idx


def _ridge_rows(S, t, j, ridge):
    """Return (Bt)_j, (BS)_jj, B_jj for B = (I + ridge S)^-1 in float64."""
    lapack = _lapack.routines()
    if lapack is not None:
        # Check S before adding the ridge, which can hide negative modes
        # in quantized LD. Two Cholesky factors cost less than an eigensolve.
        A = np.array(S, order="F", dtype=float, copy=True)
        if lapack.potrf_lower(A) == 0:
            np.multiply(S, ridge, out=A)
            A[np.diag_indices_from(A)] += 1.
            rows = np.zeros((len(j), len(t)))
            diagonal = np.arange(len(j)), j
            rows[diagonal] = 1.
            if lapack.potrf_lower(A) or lapack.potrs_lower(A, rows.T):
                raise FloatingPointError("fixed_effects background solve failed")
            del A
            return rows @ t, np.einsum("ij,ij->i", rows, S[j]), rows[diagonal]
        del A
    # NumPy-only installations and semidefinite LD take the spectral path.
    w, U = np.linalg.eigh(S)
    np.maximum(w, 0., out=w)
    scale = 1 / (1 + ridge * w)
    rows = U[j]
    y = rows @ (scale * (U.T @ t))
    g = np.einsum("ij,j,ij->i", rows, w * scale, rows)
    diag = np.einsum("ij,j,ij->i", rows, scale, rows)
    return y, g, diag


def _ridge_scores(S, t, j, n, n_block, q):
    """GLS effect and variance for the COJO candidates (MATH2, eq. 4)."""
    y, g, diag = _ridge_rows(S, t, j, n_block * q)
    # B_jj/(N g) = 1/(N g) - q at common N. This form avoids cancellation
    # and keeps the variance positive when only the outer N varies by SNP.
    return y / g, diag / (n * g)


def _schur(R, Q, U):
    S = R[np.ix_(Q, Q)]
    # Bound the product temporary on wide blocks.
    for start in range(0, len(Q), 128):
        sl = slice(start, start + 128)
        S[sl] -= U[:, sl].T @ U
    return S


def _refit_scale(blocks, b, n, flagged, slab_w, sampler):
    """Fit ordinary Auto on the complement, in the original block order."""
    skip = set(flagged)
    retained, reduced = [], []
    pos = 0
    for i, (R, idx) in enumerate(blocks):
        if i not in skip:
            retained.append(idx)
            reduced.append((R, np.arange(pos, pos + len(idx))))
            pos += len(idx)
    keep = np.concatenate(retained)
    w = None if slab_w is None else slab_w[keep]
    if w is not None:
        w /= w.mean()
    # Do not let the auxiliary fit replace the full fit's execution log.
    fit = ldpred3_by_blocks(reduced, b[keep], n[keep], _slab_weights=w,
                            **dict(sampler, execution_log=None))
    tau2 = _tau2(fit)
    return tau2, fit.p_est * tau2


def _select(blocks, b, n, *, tau2, q, c, c_screen, p_threshold, r2_max,
            max_per_block, max_total, slab_w, sampler):
    """Screen all blocks, then keep one eligible candidate per block in a heap."""
    cutoff = NormalDist().inv_cdf(p_threshold / 2)**2
    queue, flagged, leads = [], [], {}

    def offer(i, screen=False):
        R, idx = blocks[i]
        F = leads.get(i, [])
        if len(F) >= min(max_per_block, len(idx)):
            return
        t, N = b[idx], n[idx]
        if F:
            R = dense_ld(R)
            Q = np.delete(np.arange(len(idx)), F)
            A = R[np.ix_(F, F)]
            np.fill_diagonal(A, 1.)
            L = np.linalg.cholesky(A)
            U = np.linalg.solve(L, R[np.ix_(F, Q)])
            t = t[Q] - U.T @ np.linalg.solve(L, t[F])
            d = 1 - np.einsum("ij,ij->j", U, U)
            j = np.flatnonzero((d > 1 - r2_max) & (N[Q] * t**2 > cutoff * d))
        else:
            j = np.flatnonzero(N * t**2 > cutoff)
        if not len(j):
            return
        # All non-leads contribute to the background, including those
        # ineligible as leads. Never expand a block failing the first gate.
        S = _schur(R, Q, U) if F else dense_ld(R)
        local = Q[j] if F else j
        x, v = _ridge_scores(S, t, j, N[local], np.median(N), q)
        sd = np.sqrt(tau2 + v)
        if screen and np.any(np.abs(x) > c_screen * sd):
            flagged.append(i)
        ok = np.abs(x) > c * sd
        if ok.any():
            rank = x**2 / v
            a = np.argmax(np.where(ok, rank, -1.))
            heappush(queue, (-rank[a], i, local[a], x[a], v[a]))

    for i in range(len(blocks)):
        offer(i, screen=True)
    refit = bool(flagged) and 2 * sum(len(blocks[i][1]) for i in flagged) <= len(b)
    if refit:
        tau2, q = _refit_scale(blocks, b, n, flagged, slab_w, sampler)
        # Without a refit the first scan already computed these same offers.
        queue.clear()
        for i in range(len(blocks)):
            offer(i)
    selected, effects, variances = [], [], []
    while queue and len(selected) < max_total:
        _, i, j, x, v = heappop(queue)
        selected.append(blocks[i][1][j])
        effects.append(x)
        variances.append(v)
        leads.setdefault(i, []).append(j)
        if len(selected) < max_total:
            offer(i)
    return (np.asarray(selected, dtype=np.int64), np.asarray(effects), np.asarray(variances),
            tau2, refit, tuple(flagged))


@dataclass
class _Projection:
    blocks: list
    keep: np.ndarray
    dropped: np.ndarray
    z: np.ndarray
    d: np.ndarray
    t: np.ndarray
    chi2: np.ndarray
    e: np.ndarray
    h2_fixed: float
    recovery: list


def _condition(blocks, b, n, fixed, r2_max):
    """Whiten the fixed coordinates once for projection and joint recovery."""
    z, d = b.copy(), np.ones(len(b))
    d[fixed] = 0.
    t, chi2, e = np.empty((3, len(fixed)))
    reduced, recovery = [], []
    h2_fixed = 0.
    pos = 0
    retained = []
    for i, (R, idx) in enumerate(blocks):
        order = np.flatnonzero((fixed >= idx[0]) & (fixed <= idx[-1]))
        if order.size:
            # Subtraction near collinearity needs double precision.
            R = dense_ld(R)
            F = fixed[order] - idx[0]
            Q = np.delete(np.arange(len(idx)), F)
            A = R[np.ix_(F, F)]
            np.fill_diagonal(A, 1.)
            if np.any(np.tril(A, -1)**2 > r2_max):
                _warn_at_caller(f"fixed_effects pair in block {i} exceeds r2_max={r2_max}")
            try:
                L = np.linalg.cholesky(A)
            except np.linalg.LinAlgError:
                raise ValueError(f"fixed_effects LD in block {i} must be positive definite") from None
            # v and U are the score and LD rows of orthogonalized leads.
            v = np.linalg.solve(L, b[idx[F]])
            U = np.linalg.solve(L, R[np.ix_(F, Q)])
            t[order], e[order] = v * L.diagonal(), v / L.diagonal()
            chi2[order] = n[idx[F]] * v**2
            h2_fixed += float(v @ v - np.sum(1 / n[idx[F]]))
            diag = 1 - np.einsum("ij,ij->j", U, U)
            keep = diag > 1 - r2_max
            d[idx[Q]] = np.where(keep, diag, 0.)
            Q, U = Q[keep], U[:, keep]
            recovery.append((i, order, idx[Q], L, v, U))
            if not len(Q):
                continue
            s = np.sqrt(diag[keep])
            z[idx[Q]] = (b[idx[Q]] - U.T @ v) / s
            S = _schur(R, Q, U)
            S /= s[:, None]
            S /= s
            np.fill_diagonal(S, 1.)
            R, idx = S, idx[Q]
        reduced.append((R, np.arange(pos, pos + len(idx))))
        retained.append(idx)
        pos += len(idx)
    keep = np.concatenate(retained) if retained else np.empty(0, dtype=np.int64)
    dropped = d == 0
    dropped[fixed] = False
    return _Projection(reduced, keep, np.flatnonzero(dropped), z[keep], d[keep],
                       t, chi2, e, h2_fixed, recovery)


def _tau2(fit):
    if fit.auto_update["method"] == "independent-gibbs":
        return float(np.mean(fit.auto_update["variance_path"]))
    return fit.h2_est / (len(fit.beta_est) * fit.p_est)


def _fit_fixed(blocks, b, n, fixed_effects, slab_w, sampler, *, c=6., c_screen=4., p_threshold=5e-8,
               r2_max=.9, max_per_block=5, max_total=50, n_ref=None):
    """Run after the ordinary global Auto controls and block cover are checked."""
    c = _finite_control("c", c, lower=0.)
    c_screen = _finite_control("c_screen", c_screen, lower=0.)
    r2_max = _finite_control("r2_max", r2_max, upper=1.)
    p_threshold = _finite_control("p_threshold", p_threshold, upper=1.)
    if r2_max <= 0 or p_threshold / 2 <= 0:
        raise ValueError("r2_max and p_threshold must be positive")
    max_per_block = _integer_at_least("max_per_block", max_per_block, 1)
    max_total = _integer_at_least("max_total", max_total, 1)
    if n_ref is not None:
        n_ref = _finite_control("n_ref", n_ref)
        if n_ref <= 0:
            raise ValueError("n_ref must be positive")
    sampler["seed"] = _resolve_stochastic_seed(sampler.get("seed"))
    sampler["return_result"] = True
    first = second = tau2 = None
    selection = {}
    auto = isinstance(fixed_effects, str) and fixed_effects == "auto"
    if auto:
        first = ldpred3_by_blocks(blocks, b, n, _slab_weights=slab_w, **sampler)
        tau2 = _tau2(first)
    else:
        fixed = _indices(fixed_effects, len(b))
    shrink = float(sampler.pop("shrink_corr", 1.))
    if shrink != 1.:
        # Project the working LD, never shrink the conditional LD a second time.
        blocks = _prep_blocks(blocks, shrink)
    if auto:
        screen = tau2
        fixed, x, v, tau2, refit, flagged = _select(
            blocks, b, n, tau2=screen, q=first.p_est * screen, c=c, c_screen=c_screen,
            p_threshold=p_threshold, r2_max=r2_max, max_per_block=max_per_block,
            max_total=max_total, slab_w=slab_w, sampler=sampler)
        selection = dict(x=x, v=v, tau2_screen=screen, tau2_select=tau2,
                         refit_used=refit, flagged_blocks=flagged)
    guard = {} if n_ref is not None else None
    if not len(fixed):
        if first is None:
            second = ldpred3_by_blocks(blocks, b, n, _slab_weights=slab_w, **sampler)
            tau2 = _tau2(second)
        fit = first or second
        empty = np.empty(0)
        return FixedEffectsResult(
            beta_est=fit.beta_est, fixed_indices=fixed, t=empty, chi2=empty, e=empty,
            slab_sd_units=empty, beta_fixed=empty, dropped_indices=fixed,
            h2_random=fit.h2_est, h2_fixed=0., h2_est=fit.h2_est, p_est=fit.p_est,
            tau2=tau2, pass1=first, pass2=second, guard_ratio=guard, **selection)

    proj = _condition(blocks, b, n, fixed, r2_max)
    beta = np.zeros(len(b))
    keep = proj.keep
    if keep.size:
        # Normalize the original MAF prior over all retained SNPs, then
        # transform both the weights and the IG rate to the new coordinates.
        w = proj.d.copy()
        if slab_w is not None:
            maf = slab_w[keep]
            w *= maf / maf.mean()
        scale = float(w.mean())
        w /= scale
        if sampler.get("auto_update", DEFAULT_AUTO_UPDATE) == "independent-gibbs":
            shape, rate = AutoUpdater("independent-gibbs", len(keep),
                                      variance_prior=sampler.get("variance_prior")).prior
            sampler["variance_prior"] = (shape, scale * rate)
        second = ldpred3_by_blocks(proj.blocks, proj.z, n[keep], _slab_weights=w, **sampler)
        beta[keep] = second.beta_est / np.sqrt(proj.d)
        if first is None:
            tau2 = _tau2(second) / scale
    for i, order, Q, L, v, U in proj.recovery:
        beta[fixed[order]] = np.linalg.solve(L.T, v - U @ beta[Q])
        if n_ref is not None:
            guard[i] = float(proj.chi2[order].max() / n_ref)
            if guard[i] > 20:
                _warn_at_caller(f"Block {i}: fixed chi2 / n_ref = {guard[i]:.3g} exceeds 20. "
                                "LD error may leak into conditional effects.")
    h2_random = second.h2_est if second else 0.
    units = np.abs(x if auto else proj.e) / np.sqrt(tau2) if tau2 is not None and tau2 > 0 else None
    return FixedEffectsResult(
        beta_est=beta, fixed_indices=fixed, t=proj.t, chi2=proj.chi2, e=proj.e,
        slab_sd_units=units, beta_fixed=beta[fixed], dropped_indices=proj.dropped,
        h2_random=h2_random, h2_fixed=proj.h2_fixed, h2_est=h2_random + proj.h2_fixed,
        p_est=second.p_est if second else None, tau2=tau2, pass1=first, pass2=second,
        guard_ratio=guard, **selection)
