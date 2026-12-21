"""Univariate LD Score regression (Bulik-Sullivan et al., 2015).

Under a polygenic model the expected chi-square of variant ``j`` is linear in its
**LD score** ``ell_j = sum_k r_jk^2``::

    E[chi2_j] = intercept + (N * h2 / M) * ell_j

The slope estimates ``h2`` under the working model. The intercept can absorb
confounding, deflation or LD/model mismatch; it does not identify their cause.
Iterative WLS uses heteroscedasticity and LD-overcounting weights, with
block-jackknife SEs. The regression is PLDSC's (:mod:`pldsc.ldsc`, run with
LDpred3's conventions); this module adds LD scores from LD blocks.
Cross-trait LDSC lives in ``bipred``.
"""

from __future__ import annotations

import numpy as np

from pldsc.ldsc import (LDSC_CHI2_CAP, LDSC_CHI2_N_SCALE, LDSCResult,  # noqa: F401
                        _ldsc_h2, _weights, ldsc_chi2_keep)
from pldsc.ldsc import _wls as _pldsc_wls

from .ld_repr import LowRankLD, _Q8, _row_sumsq
from ._common import _validate_blocks, _as_n_vector, _integer_at_least

__all__ = ["ld_scores", "ldsc_h2", "LDSCResult"]

#: Positive sampler floor for unconstrained, low-power LDSC estimates.
LDSC_H2_FLOOR = 1e-3

_LD_SCORE_WORK_BYTES = 32 << 20

#: LR8 score tiles: rank windows of at most 2,048 columns, factor rows in
#: chunks of 1,024. A chunk's int8 Gram entries are integers of magnitude at
#: most 1,024 * 128**2 = 2**24, so float32 GEMM forms them exactly.
_LR8_SCORE_WINDOW = 2048
_LR8_SCORE_ROWS = 1024


def _int8_lowrank_ld_scores(R):
    """LR8 scores ``scale^4 u_j'(U'U)u_j - (scale^2 |u_j|^2)^2 + 1``.

    Gram tiles over rank windows accumulate exact float32 chunk products in
    float64. The contraction with each tile runs in float32 with float64 row
    sums, so a score differs from float64 arithmetic by a few parts in a
    million (at most 3.4e-6 on the HapMap3+ cache, far inside the factor's
    int8 quantisation) in about a third of the time. Scratch is bounded by
    the tile sizes (about 72 MiB), not by the block.
    """
    U = R.U
    m, rank = U.shape
    win, rows = _LR8_SCORE_WINDOW, _LR8_SCORE_ROWS
    score = np.zeros(m)
    for a in range(0, rank, win):
        for b in range(a, rank, win):
            gram = np.zeros((min(win, rank - a), min(win, rank - b)))
            for start in range(0, m, rows):
                left = U[start:start + rows, a:a + win].astype(np.float32)
                right = (left if a == b else
                         U[start:start + rows, b:b + win].astype(np.float32))
                gram += left.T @ right
            gram32 = gram.astype(np.float32)
            del gram
            # An off-diagonal window pair stands for itself and its transpose.
            weight = 1.0 if a == b else 2.0
            for start in range(0, m, rows):
                left = U[start:start + rows, a:a + win].astype(np.float32)
                right = (left if a == b else
                         U[start:start + rows, b:b + win].astype(np.float32))
                prod = left @ gram32
                np.multiply(prod, right, out=prod)
                score[start:start + rows] += weight * prod.sum(
                    axis=1, dtype=np.float64)
    s2 = float(R.scale) ** 2
    diag = _row_sumsq(U) * s2
    return score * (s2 * s2) + 1.0 - diag ** 2


def _lowrank_ld_scores(R):
    """Float64 contractions, tiled when widening the whole factor is costly.

    LR8 (int8) factors take :func:`_int8_lowrank_ld_scores`. A float factor
    always has unit scale (``LowRankLD`` rejects any other), so it needs none.
    """
    if R.is_int8:
        return _int8_lowrank_ld_scores(R)
    m, rank = R.U.shape
    if 8 * (2 * m * rank + rank * rank) <= _LD_SCORE_WORK_BYTES:
        U = np.asarray(R.U, dtype=np.float64)
        gram = U.T @ U
        score = np.einsum("ij,ij->i", U @ gram, U)
        diag = np.einsum("ij,ij->i", U, U)
        score += 1.0 - diag ** 2
        return score

    # A score contracts U_j with every Gram tile. Off-diagonal rank tiles
    # contribute twice; the diagonal correction restores the exact self term.
    # 512-row/rank windows bound scratch independently of both block axes.
    score = np.zeros(m)
    for a in range(0, rank, 512):
        for b in range(a, rank, 512):
            gram = np.zeros((min(512, rank-a), min(512, rank-b)))
            for start in range(0, m, 512):
                left = np.asarray(R.U[start:start+512, a:a+512], dtype=float)
                right = (left if a == b else np.asarray(
                    R.U[start:start+512, b:b+512], dtype=float))
                gram += left.T @ right
            for start in range(0, m, 512):
                left = np.asarray(R.U[start:start+512, a:a+512], dtype=float)
                right = (left if a == b else np.asarray(
                    R.U[start:start+512, b:b+512], dtype=float))
                term = np.einsum("ij,ij->i", left @ gram, right)
                score[start:start+512] += term if a == b else 2 * term
    diag = _row_sumsq(R.U)
    score += 1.0 - diag**2
    return score


def _mean_ld_score(blocks):
    """Mean uncorrected represented-LD score (the auto MLE's count tempering).

    For ``R=UU.T+D``, use ``||U.T U||_F² + 2 tr(D UU.T) + ||D||²`` over Gram
    tiles and factor row windows, so no full widened factor, squared LD matrix or
    rank-by-rank Gram is retained. Inputs have passed the sampler's LD
    validation.
    """
    total, m = 0.0, 0
    for R, idx in blocks:
        m += len(idx)
        if not isinstance(R, LowRankLD):
            arr = np.asarray(R)
            scale = 1.0 / _Q8 if arr.dtype == np.int8 else 1.0
            # D8 codes square to exact integers: their row sums, and the sum
            # of those, stay integers below 2**53 and equal the einsum's.
            total += (float(_row_sumsq(arr).sum()) if arr.dtype == np.int8
                      else float(np.einsum("ij,ij->", arr, arr,
                                           dtype=np.float64))) * scale**2
            continue
        U, k, rank = R.U, R.m, R.U.shape[1]
        scale = float(R.scale) if R.is_int8 else 1.0
        # At most two 512x128 widened factor windows and two 128x128
        # Gram tiles, independent of block width and retained rank.
        for a in range(0, rank, 128):
            for b in range(a, rank, 128):
                gram = np.zeros((min(128, rank-a), min(128, rank-b)))
                for start in range(0, k, 512):
                    left = np.asarray(U[start:start+512, a:a+128], dtype=float)
                    right = (left if a == b else np.asarray(
                        U[start:start+512, b:b+128], dtype=float))
                    gram += left.T @ right
                term = float(np.einsum("ij,ij->", gram, gram)) * scale**4
                total += term if a == b else 2.0 * term
        for start in range(0, k, 512):
            rows = U[start:start+512]
            diagonal = _row_sumsq(rows) * scale**2
            residual = np.asarray(R.residual_diag[start:start+512], dtype=np.float64)
            total += float(2.0 * (residual @ diagonal) + residual @ residual)
    result = total / m if m else float("nan")
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("auto MLE requires a finite positive mean LD score")
    return result


def _chisq_from_standardized(beta_std, n_eff):
    """Recover exact z² from effects returned by ``standardize_betas``."""
    beta_std = np.asarray(beta_std, dtype=float)
    if beta_std.ndim != 1 or not np.all(np.isfinite(beta_std)):
        raise ValueError("beta_std must be a finite one-dimensional vector")
    n_eff = _as_n_vector(n_eff, beta_std.size)
    beta2 = beta_std * beta_std
    if np.any(beta2 >= 1.0):
        raise ValueError(
            "standardized effects must have absolute value < 1 to recover z²")
    return n_eff * beta2 / (1.0 - beta2)


def _block_ld_scores(R):
    """Uncorrected LD scores of one validated block and its width."""
    if isinstance(R, LowRankLD):
        return _lowrank_ld_scores(R), int(R.m)
    arr = np.asarray(R)
    # Reduce squares directly instead of allocating a full float64 k x k
    # squared matrix. For D8, sum the squared integer codes exactly (in
    # int64 when compiled, else float64: the same integers) and apply
    # the correlation scale only to the length-k result.
    score = _row_sumsq(arr)
    if arr.dtype == np.int8:
        score /= _Q8 * _Q8
    return score, int(arr.shape[1])


def _map_ld_blocks(fn, items, ncores=1):
    """``[fn(item) for item in items]``, over a block pool where it is safe.

    Blocks are independent, so a pool over them is used only where the BLAS
    gate allows single-threaded reentrant calls (``_blas_pool_safe``);
    otherwise BLAS threads each product itself. Every block's arithmetic is
    the same on either route.
    """
    items = list(items)
    workers = min(int(ncores), len(items))
    if workers > 1:
        from .ld import _blas_pool_safe   # local: keeps ldsc's import light
        if not _blas_pool_safe(True):
            workers = 1
    if workers <= 1:
        return [fn(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(fn, items))


def _block_ld_score_list(mats, ncores=1):
    """:func:`_block_ld_scores` of each matrix, in order."""
    return _map_ld_blocks(_block_ld_scores, mats, ncores)


def _removed_r2_is_cheaper(R, n_removed):
    """Whether :func:`_block_removed_r2` costs less than rescoring the rest.

    Per kept row, the removed mass costs ``n_removed * rank`` products and a
    rescore of a factor ``rank**2 (1 + 1/T)`` over ``T`` rank windows; a
    dense block costs ``n_removed`` against its kept width.
    """
    if isinstance(R, LowRankLD):
        rank = int(R.U.shape[1])
        windows = -(-rank // _LR8_SCORE_WINDOW)
        return n_removed < rank * (1.0 + 1.0 / windows)
    return 2 * n_removed < int(np.asarray(R).shape[0])


def _block_removed_r2(R, kept, removed):
    """``sum_{k in removed} R_jk^2`` for each ``j`` in ``kept`` (disjoint rows).

    The LD-score mass that leaving out ``removed`` takes from the kept
    variants of one block; a stored score minus it is the kept variants'
    score. Factor cross-products run in float32 over bounded tiles (a few
    parts in a million, as in :func:`_int8_lowrank_ld_scores`), sums of
    squares in float64.
    """
    kept = np.asarray(kept, dtype=np.int64)
    removed = np.asarray(removed, dtype=np.int64)
    out = np.zeros(kept.size)
    if not kept.size or not removed.size:
        return out
    rows, cols = _LR8_SCORE_ROWS, 2 * _LR8_SCORE_ROWS
    if isinstance(R, LowRankLD):
        U = R.U
        s2 = float(R.scale) ** 2 if R.is_int8 else 1.0
        dtype = np.float32 if R.is_int8 else np.float64
        for b in range(0, removed.size, cols):
            right = U[removed[b:b + cols]].astype(dtype)
            for a in range(0, kept.size, rows):
                cross = U[kept[a:a + rows]].astype(dtype) @ right.T
                np.multiply(cross, cross, out=cross)
                out[a:a + rows] += cross.sum(axis=1, dtype=np.float64)
        return out * (s2 * s2)
    arr = np.asarray(R)
    scale = 1.0 / _Q8 if arr.dtype == np.int8 else 1.0
    for a in range(0, kept.size, rows):
        part = np.asarray(arr[np.ix_(kept[a:a + rows], removed)], dtype=np.float64)
        out[a:a + rows] = np.einsum("ij,ij->i", part, part)
    return out * (scale * scale)


def ld_scores(blocks, *, n_ref=None, ncores=1):
    """Per-variant LD scores ``ell_j = sum_k r_jk^2`` from LD blocks.

    Scores omit between-block LD. They are sampler plug-ins, not classical
    chromosome-wide LDSC scores or publication estimates.

    Parameters
    ----------
    blocks : list of (ndarray, ndarray) or ndarray
        One dense matrix or ``(R, index)`` blocks tiling ``0..m-1``.
    n_ref : int, optional
        Apply ``r^2 - (1-r^2)/(n_ref-2)`` finite-reference correction.
    ncores : int, default 1
        Score blocks concurrently where single-threaded BLAS makes a pool
        safe and useful; the scores do not depend on it.

    Returns
    -------
    ndarray
        LD score per variant (includes the self term ``r_jj^2 = 1``).
    """
    ncores = _integer_at_least("ncores", ncores, 1)
    if n_ref is not None:
        if (isinstance(n_ref, (bool, np.bool_))
                or not isinstance(n_ref, (int, np.integer)) or int(n_ref) <= 2):
            raise ValueError("n_ref must be an integer > 2 for r^2 bias correction")
        n_ref = int(n_ref)
    if isinstance(blocks, np.ndarray):
        m = int(blocks.shape[0]) if blocks.ndim else 0
        blocks = [(blocks, np.arange(m))]
    else:
        try:
            blocks = list(blocks)
        except TypeError:
            raise ValueError(
                "blocks must be an LD matrix or sequence of (LD, index) pairs") \
                from None
        m = 0
        for item in blocks:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each LD block must be an (LD, index) pair")
            m += int(np.asarray(item[1]).size)
    blocks = _validate_blocks(blocks, m)
    ell = np.zeros(m)
    scored = _block_ld_score_list((R for R, _ in blocks), ncores)
    for (_, idx), (score, k) in zip(blocks, scored):
        if n_ref is not None:
            score = score - (k - score) / (n_ref - 2.0)
        ell[np.asarray(idx)] = score
    return ell


def _wls(x, y, w, constrain_intercept):
    """Return WLS slope/intercept, or NaNs when they are unidentified."""
    return _pldsc_wls(x, y, w, constrain_intercept, min_norm=False)


def ldsc_h2(chisq, ld_scores, n_eff, *, m_snps=None, n_blocks=100,
            constrain_intercept=None, n_iter=2, ncores=1, ld_block_ids=None):
    """Estimate SNP heritability by LD Score regression.

    Regress ``chisq_j`` on ``x_j = N_j ell_j / M``: the slope is h2, the
    intercept absorbs confounding or deflation. Weights are
    ``1 / (2 mu_j^2 max(ell_j, 1))``, refit ``n_iter`` times from the fitted
    mean. The jackknife deletes up to ``n_blocks`` contiguous groups.
    Groups should span the local LD range. On small panels, splitting
    correlated rows across groups can understate the standard errors.
    ``ratio = (intercept - 1)/(mean chisq - 1)``.

    A free intercept requires at least two distinct predictor values. If any
    block deletion loses identification, the point estimates remain and
    their jackknife SEs are NaN.

    Parameters
    ----------
    chisq : array_like (m,)
        ``z_j^2``. For standardized effects use
        ``N*beta_std^2/(1-beta_std^2)``.
    ld_scores : array_like (m,)
        LD scores from :func:`ld_scores`.
    n_eff : float or array_like
        Sample size, scalar or per variant.
    m_snps : int, optional
        SNP count h2 is defined over (default ``len(chisq)``). Pass the panel
        count when scores come from a panel.
    n_blocks : int, default 100
        Maximum number of jackknife groups. By default they contain nearly
        equal numbers of rows. With fewer than two groups, the slope SE is NaN.
    ld_block_ids : array_like (m,), optional
        One label per regression row, with each LD block in a single
        contiguous run. Delete whole blocks, grouping adjacent blocks when
        needed to respect ``n_blocks``. Only the standard errors change.
    constrain_intercept : float, optional
        Fix the intercept instead of estimating it.
    n_iter : int, default 2
        Weight-update iterations.
    ncores : int, default 1
        Numba threads for the block-jackknife deletions; the fitted values are
        bit-identical at any thread count.

    Returns
    -------
    LDSCResult
    """
    return _ldsc_h2(chisq, ld_scores, n_eff, m_snps=m_snps, n_blocks=n_blocks,
                    constrain_intercept=constrain_intercept, n_iter=n_iter,
                    ncores=ncores, ld_block_ids=ld_block_ids, strict=True)
