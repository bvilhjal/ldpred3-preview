"""Sparse penalised-regression PRS from summary statistics and LD.

This implementation minimises Mak et al.'s (2017) lassosum objective::

    ½ βᵀ((1−s)R + sI)β  −  βᵀ r  +  λ Σ_j pf_j |β_j|,    0 < s ≤ 1

where ``r`` is the standardized marginal effect, ``R`` is block LD and the
positive penalty factors ``pf_j`` default to one.  Because ``R_jj = 1`` the
coordinate curvature is exactly one, so each update is a plain soft
threshold of the partial residual.  Despite
the public name, this is not a drop-in of bigsnpr's ``R + delta I`` lassosum2
(Privé et al. 2022, HGG Advances, doi:10.1016/j.xhgg.2022.100136):
it combines Mak's objective with heterogeneous-N penalty factors from Privé et
al. (2022). Grid selection requires supplied local false-discovery rates
(``r * (1-lfdr)`` in Mak's pseudo-validation) or independent validation
marginals. Unadjusted training correlations are not a validation criterion.
"""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._numba import (_jit_nogil, _jit_parallel, HAVE_NUMBA, _source_token,
                     _jit_with_dependencies, prange)
from ._point_normal import _factor_dot_jit
from ._common import (_validate_blocks, _validate_ld_shape, _integer_at_least,
                      _finite_control, _validate_beta_hat,
                      _genetic_variance_tolerance,
                      validate_block_fitted_effects)
from .ld_repr import LowRankLD, _d8_row_spans, _Q8
from ._kernels import (_active_nogil_dispatcher, _balanced_bins, _block_costs,
                       _block_schedule)

__all__ = ["lassosum2", "Lassosum2Result", "lassosum_penalty_factors"]

# The low-rank kernels embed _point_normal's fast-math factor dot, and Numba's
# cache checks only the caller's own source: bind their cache identity to the
# helper's bytes (_jit_with_dependencies adds the FAST_MATH policy).
_LOWRANK_SOURCE_TOKEN = _source_token(
    __file__, Path(__file__).with_name("_point_normal.py"),
    Path(__file__).with_name("_common.py"), Path(__file__).with_name("_numba.py"))


def lassosum_penalty_factors(n_eff):
    """Return Privé et al. (2022) factors ``sqrt(max(N)/N_j)``.

    Low-N variants receive larger penalties; constant N returns all ones.
    Non-finite or non-positive sample sizes are rejected (substituting a
    penalty there would hand the *least* shrinkage to the least-sampled
    variant).
    """
    n = np.asarray(n_eff, dtype=np.float64)
    if not np.all(np.isfinite(n)) or np.any(n <= 0.0):
        raise ValueError("lassosum penalty factors need finite, positive "
                         "n_eff")
    nmax = float(n.max()) if n.size else 1.0
    return np.sqrt(nmax / n)


def _lassosum_sweep(R, r, beta, Rb, s, lam, pf, ld_scale, active=None,
                    row_spans=None):
    """Coordinate sweep with ``softthr(r_j-(1-s)(Rbeta-beta)_j, lambda*pf_j)``.

    ``Rb`` is the maintained ``R@beta``: each nonzero change adds
    ``(R_j*ld_scale)*delta`` (row ``j`` equals column ``j`` for symmetric LD).
    Returns the largest absolute coordinate change.
    """
    k = beta.shape[0]
    max_change = 0.0
    for j in range(k):
        if active is not None and not active[j]:
            continue
        old = beta[j]
        resid = r[j] - (1.0 - s) * (Rb[j] - old)
        t = lam * pf[j]
        if resid > t:
            new = resid - t
        elif resid < -t:
            new = resid + t
        else:
            new = 0.0
        d = new - old
        if d != 0.0:
            cj = R[j]
            fitted = Rb
            # Non-finite changes still touch zeros, as in the full update.
            if row_spans is not None and row_spans.size and np.isfinite(d):
                start, stop = row_spans[j]
                cj = cj[start:stop]
                fitted = Rb[start:stop]
            for i in range(cj.size):
                # D8 stays int8: code * float32 scale is bit-identical to
                # dequantize_ld's float32 copy, without the 4*k^2-byte expansion.
                fitted[i] += (cj[i] * ld_scale) * d
            beta[j] = new
            ad = d if d >= 0.0 else -d
            if ad > max_change:
                max_change = ad
    return max_change


_lassosum_sweep = _jit_nogil(_lassosum_sweep)


def _lassosum_sweep_lowrank(U, residual_diag, r, beta, sbuf, s, lam, pf,
                            factor_scale, active=None):
    """Low-rank sweep using ``sbuf=U.T beta`` in O(k rank).

    ``factor_scale`` keeps LR8 factors quantized throughout the grid fit.
    """
    k = beta.shape[0]
    rank = U.shape[1]
    scale2 = factor_scale * factor_scale
    max_change = 0.0
    for j in range(k):
        if active is not None and not active[j]:
            continue
        old = beta[j]
        rbj = _factor_dot_jit(U[j], sbuf) * scale2
        rbj += residual_diag[j] * old
        resid = r[j] - (1.0 - s) * (rbj - old)      # full R_jj = 1
        t = lam * pf[j]
        if resid > t:
            new = resid - t
        elif resid < -t:
            new = resid + t
        else:
            new = 0.0
        d = new - old
        if d != 0.0:
            for c in range(rank):
                sbuf[c] += U[j, c] * d
            beta[j] = new
            ad = d if d >= 0.0 else -d
            if ad > max_change:
                max_change = ad
    return max_change


# Only the O(rank) factor dot, the whole cost of a low-rank sweep, is fast math
# (k=4000, rank-256 block: 1.66 -> 0.42 ms per sweep, ~3e-16 relative drift on
# the path); the soft-threshold and score update stay strict. Inputs are
# finite: LowRankLD validates its factors and residuals, and r / pf are checked
# on entry.
_lassosum_sweep_lowrank = _jit_with_dependencies(
    _lassosum_sweep_lowrank, _LOWRANK_SOURCE_TOKEN)


def _lassosum_sweep_csc(data, indices, indptr, r, beta, Rb, s, lam, pf,
                        ld_scale, active=None):
    """Exact encoded-CSC sweep; omitted correlations are zero, never screened."""
    max_change = 0.0
    for j in range(beta.size):
        if active is not None and not active[j]:
            continue
        old = beta[j]
        resid = r[j] - (1.0 - s) * (Rb[j] - old)
        threshold = lam * pf[j]
        new = (resid - threshold if resid > threshold else
               resid + threshold if resid < -threshold else 0.0)
        delta = new - old
        if delta != 0.0:
            for pos in range(indptr[j], indptr[j + 1]):
                Rb[indices[pos]] += (data[pos] * ld_scale) * delta
            beta[j] = new
            max_change = max(max_change, abs(delta))
    return max_change


_lassosum_sweep_csc = _jit_nogil(_lassosum_sweep_csc)


def _lassosum_iterations_dense(R, r, beta, Rb, s, lam, pf, scale, max_iter, tol,
                               row_spans=None):
    """One block's full sweeps to the max-change test, in one compiled call."""
    for it in range(max_iter):
        if _lassosum_sweep(R, r, beta, Rb, s, lam, pf, scale, None, row_spans) < tol:
            return it + 1
    return max_iter


def _lassosum_iterations_csc(data, indices, indptr, r, beta, Rb, s, lam, pf,
                            scale, max_iter, tol):
    for it in range(max_iter):
        if _lassosum_sweep_csc(data, indices, indptr, r, beta, Rb, s, lam,
                               pf, scale) < tol:
            return it + 1
    return max_iter


def _lassosum_iterations_lowrank(U, diagonal, r, beta, score, s, lam, pf,
                                scale, max_iter, tol):
    for it in range(max_iter):
        if _lassosum_sweep_lowrank(U, diagonal, r, beta, score, s, lam,
                                   pf, scale) < tol:
            return it + 1
    return max_iter


_lassosum_iterations_dense = _jit_nogil(_lassosum_iterations_dense)
_lassosum_iterations_csc = _jit_nogil(_lassosum_iterations_csc)
# Embeds the low-rank sweep, so it carries the same dependency token.
_lassosum_iterations_lowrank = _jit_with_dependencies(
    _lassosum_iterations_lowrank, _LOWRANK_SOURCE_TOKEN)


def _kkt_violation(r, rb, beta, s, lam, pf):
    """Stationarity residual of one coordinate; ``inf`` when non-finite.

    For ``g = (1-s)*(R@beta)_j + s*beta_j - r_j``: ``|g + lam*pf*sign(beta)|``
    at a nonzero effect, ``max(|g| - lam*pf, 0)`` at zero.
    """
    gradient = (1.0 - s) * rb + s * beta - r
    if not np.isfinite(gradient) or not np.isfinite(beta):
        return np.inf
    if beta > 0.0:
        return abs(gradient + lam * pf)
    if beta < 0.0:
        return abs(gradient - lam * pf)
    return max(0.0, abs(gradient) - lam * pf)


_kkt_violation = _jit_nogil(_kkt_violation)


def _lassosum_kkt_dense(R, r, beta, s, lam, pf, scale, active, tolerance):
    # Rebuild R beta from the nonzero effects only, adding row i (= column i) once
    # per nonzero beta_i: O(nnz k), not O(k^2), and the full scan was about half
    # of a sparse fit's runtime (k=1000 D32 block, 30 nonzero: 3.7 -> 0.04 ms).
    # Bit-identical to the row-wise sum for exactly symmetric LD (all D8, and
    # float LD symmetric in float32): each rb[j] adds the same
    # (R[i, j] * scale) * beta[i] in ascending-i order and the skipped terms are
    # exact zeros. Float LD symmetric only within the validator's tolerance gets
    # R.T beta, the product the sweep's incremental Rb maintains.
    k = beta.size
    rbs = np.zeros(k)
    for i in range(k):
        bi = beta[i]
        if bi != 0.0:
            row = R[i]
            for j in range(k):
                rbs[j] += (row[j] * scale) * bi
    worst = 0.0
    for j in range(k):
        rb = rbs[j]
        violation = _kkt_violation(r[j], rb, beta[j], s, lam, pf[j])
        worst = max(worst, violation)
        if violation > tolerance or beta[j] != 0.0:
            active[j] = True
    return worst


def _lassosum_kkt_csc(data, indices, indptr, r, beta, s, lam, pf, scale,
                      active, tolerance):
    worst = 0.0
    for j in range(beta.size):
        rb = 0.0
        for pos in range(indptr[j], indptr[j + 1]):
            rb += (data[pos] * scale) * beta[indices[pos]]
        violation = _kkt_violation(r[j], rb, beta[j], s, lam, pf[j])
        worst = max(worst, violation)
        if violation > tolerance or beta[j] != 0.0:
            active[j] = True
    return worst


def _lassosum_kkt_lowrank(U, diagonal, r, beta, s, lam, pf, scale, active,
                          tolerance):
    # Reconstruct from beta, rather than trusting a drifting incremental score.
    # Zero effects add exact zeros, so skipping them is bit-identical.
    score = np.zeros(U.shape[1])
    for j in range(beta.size):
        bj = beta[j]
        if bj != 0.0:
            for c in range(U.shape[1]):
                score[c] += U[j, c] * bj
    worst = 0.0
    for j in range(beta.size):
        # Same fast-math factor dot as the sweep (k=4000, rank 256: 1.64 -> 0.29 ms).
        rb = _factor_dot_jit(U[j], score)
        rb = rb * (scale * scale) + diagonal[j] * beta[j]
        violation = _kkt_violation(r[j], rb, beta[j], s, lam, pf[j])
        worst = max(worst, violation)
        if violation > tolerance or beta[j] != 0.0:
            active[j] = True
    return worst


_lassosum_kkt_dense = _jit_nogil(_lassosum_kkt_dense)
_lassosum_kkt_csc = _jit_nogil(_lassosum_kkt_csc)
_lassosum_kkt_lowrank = _jit_with_dependencies(
    _lassosum_kkt_lowrank, _LOWRANK_SOURCE_TOKEN)


# Whole-genome dense sweep and KKT scan in one compiled call: the Python block
# loop costs ~5 us of dispatch per block per sweep, over half of lassosum2's
# runtime on 300 blocks of k=100. Same per-block kernels, block order and max
# reduction, so bit-identical to the loop. ``blocks`` is a typed List of the
# caller's arrays (references, no packed copy); ``starts`` holds each offset.
def _lassosum_sweep_dense_blocks(blocks, starts, r, beta, Rb, s, lam, pf,
                                 ld_scale, active=None, row_spans=None):
    worst = 0.0
    for b in range(len(blocks)):
        R = blocks[b]
        start = starts[b]
        stop = start + R.shape[0]
        mask = None if active is None else active[start:stop]
        spans = None if row_spans is None else row_spans[b]
        change = _lassosum_sweep(R, r[start:stop], beta[start:stop],
                                 Rb[start:stop], s, lam, pf[start:stop],
                                 ld_scale, mask, spans)
        worst = max(worst, change)
    return worst


def _lassosum_kkt_dense_blocks(blocks, starts, r, beta, s, lam, pf, ld_scale,
                               active, tolerance):
    worst = 0.0
    for b in range(len(blocks)):
        R = blocks[b]
        start = starts[b]
        stop = start + R.shape[0]
        value = _lassosum_kkt_dense(R, r[start:stop], beta[start:stop], s, lam,
                                    pf[start:stop], ld_scale,
                                    active[start:stop], tolerance)
        worst = max(worst, value)
    return worst


_lassosum_sweep_dense_blocks = _jit_nogil(_lassosum_sweep_dense_blocks)
_lassosum_kkt_dense_blocks = _jit_nogil(_lassosum_kkt_dense_blocks)


# Block-parallel twins, for cores an s path would otherwise leave idle (see
# _lasso_block_threads). Blocks write disjoint slices of beta, Rb and active,
# each block runs the same kernel as above, and the per-block results are
# reduced afterwards in block order with the same max -- exact for these
# non-NaN changes and violations -- so the twins are bit-identical to the
# serial loops at any thread count, and so is the global stopping rule.
#
# ``order``/``bounds`` give each prange iteration one cost-balanced bin of
# blocks (see ldpred3._kernels._balanced_bins): prange splits iterations into
# equal-count chunks, so in genomic order the thread holding the first, widest
# blocks would carry most of the work. Bins change only who runs a block.
def _lassosum_sweep_dense_blocks_par(blocks, starts, r, beta, Rb, s, lam, pf,
                                     ld_scale, active=None, order=None,
                                     bounds=None, row_spans=None):
    nb = len(blocks)
    order, bounds = _block_schedule(order, bounds, nb)
    changes = np.zeros(nb)
    for t in prange(bounds.shape[0] - 1):
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            R = blocks[b]
            start = starts[b]
            stop = start + R.shape[0]
            mask = None if active is None else active[start:stop]
            # Keep the span array concrete inside prange's shape analysis.
            if row_spans is None:
                changes[b] = _lassosum_sweep(
                    R, r[start:stop], beta[start:stop], Rb[start:stop],
                    s, lam, pf[start:stop], ld_scale, mask)
            else:
                changes[b] = _lassosum_sweep(
                    R, r[start:stop], beta[start:stop], Rb[start:stop],
                    s, lam, pf[start:stop], ld_scale, mask, row_spans[b])
    worst = 0.0
    for b in range(nb):
        worst = max(worst, changes[b])
    return worst


def _lassosum_kkt_dense_blocks_par(blocks, starts, r, beta, s, lam, pf,
                                   ld_scale, active, tolerance, order=None,
                                   bounds=None):
    nb = len(blocks)
    order, bounds = _block_schedule(order, bounds, nb)
    values = np.zeros(nb)
    for t in prange(bounds.shape[0] - 1):
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            R = blocks[b]
            start = starts[b]
            stop = start + R.shape[0]
            values[b] = _lassosum_kkt_dense(R, r[start:stop], beta[start:stop],
                                            s, lam, pf[start:stop], ld_scale,
                                            active[start:stop], tolerance)
    worst = 0.0
    for b in range(nb):
        worst = max(worst, values[b])
    return worst


_lassosum_sweep_dense_blocks_par = _jit_parallel(
    _lassosum_sweep_dense_blocks_par, nogil=True)
_lassosum_kkt_dense_blocks_par = _jit_parallel(
    _lassosum_kkt_dense_blocks_par, nogil=True)


@dataclass
class Lassosum2Result:
    """Selected fit and the full scored ``(s, lambda)`` grid.

    ``selected=False`` marks a returned path without a selection; its
    selected effects and parameters are NaN.
    """

    beta_est: np.ndarray = field(repr=False)
    best_s: float = 0.0
    best_lambda: float = 0.0
    best_score: float = 0.0
    n_nonzero: int = 0
    grid: list = field(default_factory=list, repr=False)
    beta_path: np.ndarray | None = field(default=None, repr=False)
    selected: bool = True
    max_kkt_violation: float = 0.0   # selected candidate's full KKT residual
    converged: bool = True           # selected candidate met kkt_tol

    def __repr__(self):
        return (f"Lassosum2Result(s={self.best_s:.2f}, lambda={self.best_lambda:.3g}, "
                f"pseudoval={self.best_score:.3f}, n_nonzero={self.n_nonzero})")


def _is_sparse_ld(R):
    # SciPy remains optional for ordinary dense/low-rank use.
    if getattr(R, "format", None) is None:
        return False
    try:
        from scipy.sparse import issparse
    except ImportError:
        return False
    return issparse(R)


def _check_csc_structure(data, indices, indptr, k, quantized):
    """Check structure and symmetry without a transpose or dense temporary."""
    diagonal = 127 if quantized else 1.0
    for j in range(k):
        found_diagonal = False
        previous = -1
        for pos in range(indptr[j], indptr[j + 1]):
            i = indices[pos]
            if i <= previous:
                return 1
            previous = i
            if i == j:
                if data[pos] != diagonal:
                    return 2
                found_diagonal = True
            # Find the transposed entry by binary search in its sorted column.
            lo, hi = indptr[i], indptr[i + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < j:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == indptr[i + 1] or indices[lo] != j:
                # Explicit zeros may have an omitted symmetric zero.
                if data[pos] != 0:
                    return 3
            elif data[lo] != data[pos]:
                return 3
        if not found_diagonal:
            return 2
    return 0


_check_csc_structure = _jit_nogil(_check_csc_structure)


def _validate_csc_ld(R, k):
    """Accept canonical full symmetric CSC; never sort, sum, or sparsify it."""
    if R.format != "csc":
        raise ValueError("sparse LD must be CSC (csc_matrix or csc_array)")
    if R.shape != (k, k):
        raise ValueError(f"CSC LD must have shape ({k}, {k})")
    data, indices, indptr = R.data, R.indices, R.indptr
    if (data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1
            or indptr.size != k + 1 or indices.size != data.size):
        raise ValueError("CSC LD has invalid data/indices/indptr lengths")
    if (indices.dtype not in (np.dtype('int32'), np.dtype('int64'))
            or indptr.dtype not in (np.dtype('int32'), np.dtype('int64'))):
        raise ValueError("CSC LD indices and indptr must be int32 or int64")
    if (indptr[0] != 0 or indptr[-1] != data.size
            or np.any(indptr[1:] < indptr[:-1])
            or np.any(indptr < 0) or np.any(indptr > data.size)
            or np.any(indices < 0) or np.any(indices >= k)):
        raise ValueError("CSC LD has invalid index or column-pointer bounds")
    if (not np.issubdtype(data.dtype, np.number)
            or np.issubdtype(data.dtype, np.complexfloating)):
        raise ValueError("CSC LD must contain real numeric correlations")
    if not np.all(np.isfinite(data)):
        raise ValueError("CSC LD must contain only finite values")
    quantized = data.dtype == np.int8
    if quantized:
        if np.any(data == -128):
            raise ValueError("int8 CSC LD contains out-of-range -128 values")
    elif np.any(data < -1.0001) or np.any(data > 1.0001):
        raise ValueError("CSC LD correlations must lie in [-1, 1]")
    # Validate original values, before the same float32 encoding used by D32.
    values = (np.asarray(data, dtype=np.float64)
              if data.dtype.kind == 'f' and data.dtype.itemsize not in (4, 8)
              else data)
    error = _check_csc_structure(values, indices, indptr, k, quantized)
    if error == 1:
        raise ValueError("CSC LD must be canonical: sorted unique row indices")
    if error == 2:
        raise ValueError("CSC LD diagonal must equal 127 for int8 or one otherwise")
    if error == 3:
        raise ValueError("CSC LD must be exactly symmetric, including both triangles")


def _validate_lasso_ld(R, k):
    """Dense or compact LD, or the sparse CSC form only lassosum2 sweeps."""
    (_validate_csc_ld if _is_sparse_ld(R) else _validate_ld_shape)(R, k)


def _prep_lasso_blocks(blocks, m):
    """Build sorted dense/CSC/LR descriptors; CSC payloads remain sparse."""
    blocks = _validate_blocks(blocks, int(m), contiguous=True,
                              validate_ld=_validate_lasso_ld)
    out = []
    for R, idx in sorted(blocks, key=lambda bi: int(bi[1][0])):
        sl = slice(int(idx[0]), int(idx[0]) + idx.shape[0])
        if _is_sparse_ld(R):
            quantized = R.data.dtype == np.int8
            data = np.ascontiguousarray(R.data, dtype=np.int8 if quantized else np.float32)
            scale = np.float32(1.0 / _Q8 if quantized else 1.0)
            out.append((1, [data, np.ascontiguousarray(R.indices),
                            np.ascontiguousarray(R.indptr), scale], sl))
        elif isinstance(R, LowRankLD):
            # Keep LR8 quantized because these descriptors span the whole grid.
            if R.is_int8:
                U = np.ascontiguousarray(R.U)          # int8, no expansion
                factor_scale = float(R.scale)
            else:
                U = np.ascontiguousarray(R.U, dtype=np.float32)
                factor_scale = 1.0
            D = np.ascontiguousarray(R.residual_diag, dtype=np.float32)
            out.append((2, [U, D, np.zeros(U.shape[1]), factor_scale], sl))
        else:
            arr = np.asarray(R)
            if arr.dtype == np.int8:
                payload = np.ascontiguousarray(arr)
                ld_scale = np.float32(1.0 / _Q8)
            else:
                payload = np.ascontiguousarray(arr, dtype=np.float32)
                ld_scale = np.float32(1.0)
            out.append((0, [payload, ld_scale, _d8_row_spans(payload)], sl))
    return out


def _fuse_dense_blocks(prepared):
    """Typed-list view of an all-dense, one-dtype block cover, else ``None``.

    The fused kernels need one payload type and one scale.
    Read-only views give heap arrays and mmap slices one typed.List element
    type without copying or touching the caller's writeability flags.
    """
    if not HAVE_NUMBA or not prepared or any(kind != 0 for kind, _, _ in prepared):
        return None
    dtypes = {payload[0].dtype for _, payload, _ in prepared}
    if len(dtypes) != 1:
        return None
    from numba.typed import List as NumbaList
    blocks = NumbaList()
    spans = None
    if any(payload[2] is not None for _, payload, _ in prepared):
        spans = NumbaList()
        full_row = np.empty((0, 2), dtype=np.intp)
    for _, payload, _ in prepared:
        view = payload[0].view()
        view.setflags(write=False)
        blocks.append(view)
        if spans is not None:
            spans.append(full_row if payload[2] is None else payload[2])
    starts = np.array([sl.start for _, _, sl in prepared], dtype=np.int64)
    return blocks, starts, prepared[0][1][1], spans


def _new_lasso_path_state(prepared, m):
    """Share immutable LD while allocating one s path's mutable state."""
    fb = []
    for kind, payload, sl in prepared:
        if kind == 2:
            U, diagonal, _score, scale = payload
            payload = [U, diagonal, np.zeros(U.shape[1]), scale]
        fb.append((kind, payload, sl))
    return fb, np.zeros(m), np.zeros(m), np.zeros(m, dtype=bool)


def _lasso_block_threads(ncores, workers, fused):
    """Numba threads each s path gives its fused block sweeps; 1 is serial.

    The s paths take the core budget first (``workers`` threads); cores left
    over split each path's blocks. Concurrent parallel regions from several
    path threads need a thread-safe Numba layer (OpenMP or TBB); under
    workqueue, concurrent paths keep the serial block loop.
    """
    if fused is None or len(fused[0]) < 2 or not HAVE_NUMBA:
        return 1
    import numba
    budget = min(int(ncores), int(numba.config.NUMBA_NUM_THREADS))
    threads = min(len(fused[0]), budget // max(1, workers))
    if threads > 1 and workers > 1:
        numba.get_num_threads()          # resolve the layer before paths start
        if numba.threading_layer() not in ("omp", "tbb"):
            return 1
    return max(1, threads)


@contextlib.contextmanager
def _lasso_thread_mask(threads):
    """Set this thread's Numba mask for one s path; always restore it."""
    if threads <= 1:
        yield
        return
    import numba
    previous = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _with_block_schedule(fused, threads):
    """``fused`` plus one cost-balanced bin of blocks per block thread."""
    if fused is None or threads <= 1:
        return fused
    sizes = np.asarray([block.shape[0] for block in fused[0]], dtype=np.int64)
    return (*fused, _balanced_bins(_block_costs(sizes), threads))


def _fused_schedule(fused):
    """The ``(order, bounds)`` bins of :func:`_with_block_schedule`, or one block per bin."""
    return fused[4] if len(fused) > 4 else (None, None)


def _mixed_lasso_bins(prepared, threads):
    """Balance disjoint blocks when they cannot share one fused kernel."""
    costs = []
    for kind, payload, sl in prepared:
        k = sl.stop - sl.start
        if kind == 0:
            cost = k * k
        elif kind == 1:
            cost = k + payload[0].size
        else:
            cost = k * payload[0].shape[1]
        costs.append(cost)
    # A Python pool dispatches each sweep and KKT check. Keep small covers
    # serial and require appreciable LD work for every worker we add.
    threads = min(threads, len(costs), sum(costs) // (1 << 18))
    if threads <= 1:
        return ()
    order, bounds = _balanced_bins(costs, threads)
    return tuple(order[a:b] for a, b in zip(bounds, bounds[1:]))


def _lasso_group_max(kernel, block_pool, *args):
    executor, groups = block_pool
    # Kernels release the GIL and update disjoint slices of the path state.
    # Take one global max before the caller can advance to the next sweep.
    return max(executor.map(lambda group: kernel(group, *args), groups))


def _full_lasso_kkt(fb, r, beta, s, lam, pf, active, tolerance, fused=None,
                    parallel=False, block_pool=None):
    """Scan every coordinate against freshly reconstructed represented LD."""
    if block_pool is not None:
        return _lasso_group_max(_full_lasso_kkt, block_pool, r, beta, s, lam,
                                pf, active, tolerance)
    if fused is not None:
        blocks, starts, scale = fused[:3]
        if parallel:
            order, bounds = _fused_schedule(fused)
            return float(_lassosum_kkt_dense_blocks_par(
                blocks, starts, r, beta, s, lam, pf, scale, active, tolerance,
                order, bounds))
        return float(_lassosum_kkt_dense_blocks(
            blocks, starts, r, beta, s, lam, pf, scale, active, tolerance))
    worst = 0.0
    for kind, payload, sl in fb:
        if kind == 0:
            value = _lassosum_kkt_dense(
                payload[0], r[sl], beta[sl], s, lam, pf[sl], payload[1],
                active[sl], tolerance)
        elif kind == 1:
            data, indices, indptr, scale = payload
            value = _lassosum_kkt_csc(
                data, indices, indptr, r[sl], beta[sl], s, lam, pf[sl], scale,
                active[sl], tolerance)
        else:
            U, diagonal, _score, scale = payload
            value = _lassosum_kkt_lowrank(
                U, diagonal, r[sl], beta[sl], s, lam, pf[sl], scale,
                active[sl], tolerance)
        worst = max(worst, float(value))
    return worst


def _sweep_lasso_blocks(fb, r, beta, Rb, s, lam, pf, active, fused=None,
                        parallel=False, block_pool=None):
    """One sweep of every block; returns the largest coordinate change."""
    if block_pool is not None:
        return _lasso_group_max(_sweep_lasso_blocks, block_pool, r, beta, Rb,
                                s, lam, pf, active)
    if fused is not None:
        blocks, starts, scale, row_spans = fused[:4]
        if parallel:
            order, bounds = _fused_schedule(fused)
            return float(_lassosum_sweep_dense_blocks_par(
                blocks, starts, r, beta, Rb, s, lam, pf, scale, active,
                order, bounds, row_spans))
        return float(_lassosum_sweep_dense_blocks(
            blocks, starts, r, beta, Rb, s, lam, pf, scale, active, row_spans))
    mc = 0.0
    for kind, payload, sl in fb:
        mask = None if active is None else active[sl]
        if kind == 0:
            change = _lassosum_sweep(
                payload[0], r[sl], beta[sl], Rb[sl], s, lam, pf[sl],
                payload[1], mask, payload[2])
        elif kind == 1:
            data, indices, indptr, scale = payload
            change = _lassosum_sweep_csc(
                data, indices, indptr, r[sl], beta[sl], Rb[sl], s, lam,
                pf[sl], scale, mask)
        else:
            U, diagonal, score, scale = payload
            change = _lassosum_sweep_lowrank(
                U, diagonal, r[sl], beta[sl], score, s, lam, pf[sl], scale,
                mask)
        mc = max(mc, float(change))
    return mc


def _fit_lasso_candidate(fb, beta_hat, beta, Rb, s, lam, pf, *, max_iter, tol,
                         active_set, kkt_tol, kkt_check_every, active,
                         fused=None, parallel=False, block_pool=None):
    """Fit one warm-started candidate in place; returns ``(n_iter, worst KKT, converged)``.

    Full sweeps stop on the max-change test; the active set stops only after a
    full KKT scan that includes inactive variants. ``fused`` (one compiled call
    per multi-block sweep/scan), ``parallel`` (Numba block threads), and
    ``block_pool`` (mixed block worker groups) use the same stopping rule.
    """
    if active_set:
        active[:] = beta != 0.0
        _full_lasso_kkt(fb, beta_hat, beta, s, lam, pf, active, kkt_tol, fused,
                        parallel, block_pool)
    if not active_set and len(fb) == 1:
        # Only a one-block problem has the same stopping point when sweeps are
        # fused independently. Multiple blocks keep the global max-change test.
        kind, payload, sl = fb[0]
        if kind == 0:
            iterations = _lassosum_iterations_dense(
                payload[0], beta_hat[sl], beta[sl], Rb[sl], s, lam, pf[sl],
                payload[1], max_iter, tol, payload[2])
        elif kind == 1:
            data, indices, indptr, scale = payload
            iterations = _lassosum_iterations_csc(
                data, indices, indptr, beta_hat[sl], beta[sl], Rb[sl], s, lam,
                pf[sl], scale, max_iter, tol)
        else:
            U, diagonal, score, scale = payload
            iterations = _lassosum_iterations_lowrank(
                U, diagonal, beta_hat[sl], beta[sl], score, s, lam, pf[sl],
                scale, max_iter, tol)
        worst = _full_lasso_kkt(fb, beta_hat, beta, s, lam, pf, active, kkt_tol)
    else:
        worst = np.inf
        for it in range(max_iter):
            mc = _sweep_lasso_blocks(fb, beta_hat, beta, Rb, s, lam, pf,
                                     active if active_set else None, fused,
                                     parallel, block_pool)
            iterations = it + 1
            check = (iterations == max_iter or mc < tol
                     or (active_set and iterations % kkt_check_every == 0))
            if check:
                worst = _full_lasso_kkt(
                    fb, beta_hat, beta, s, lam, pf, active, kkt_tol, fused,
                    parallel, block_pool)
            if mc < tol and (not active_set or worst <= kkt_tol):
                break
    if not np.all(np.isfinite(beta)):
        raise FloatingPointError("lassosum coordinate descent produced non-finite effects")
    return int(iterations), float(worst), bool(worst <= kkt_tol)


def _lasso_diverged(fb, beta, Rb):
    """Whether any block's ``beta' R beta`` is materially negative.

    The per-block postcondition every other fitter applies
    (:func:`validate_block_fitted_effects`, same tolerance), read off the
    state the sweeps already maintain -- ``Rb`` for dense/CSC blocks, the
    factor score for low-rank ones -- so marking a candidate costs O(m),
    not another pass over the LD. When ``(1-s)R + sI`` is indefinite (an
    int8 block whose rounding broke positive semidefiniteness, at a small
    ``s``) the objective has no minimiser and coordinate descent returns
    finite, growing effects along the negative eigendirection; finiteness
    and the KKT residual do not distinguish that from a hard fit.
    """
    for kind, payload, sl in fb:
        b = beta[sl]
        if kind == 2:
            diagonal, score, scale = payload[1:4]
            value = (scale * scale * float(score @ score)
                     + float(np.sum(diagonal * b ** 2)))
        else:
            value = float(b @ Rb[sl])
        with np.errstate(over="ignore", invalid="ignore"):
            norm2 = float(b @ b)
        if not np.isfinite(value) or not np.isfinite(norm2):
            return True
        tolerance = _genetic_variance_tolerance(
            b.shape[0], max(norm2, np.finfo(float).tiny))
        if value < -tolerance:
            return True
    return False


def _lasso_pseudoval(fb, beta_hat, beta, Rb):
    """Correlation using supplied validation or lfdr-shrunk marginals."""
    bRb = float(beta @ Rb)
    for kind, payload, sl in fb:
        if kind == 2:
            diagonal, score, scale = payload[1:4]
            bRb += scale * scale * float(score @ score)
            bRb += float(np.sum(diagonal * beta[sl] ** 2))
    # Scale-free in beta: only the exact beta == 0 case is undefined, so no
    # absolute floor (a small-norm but well-aligned candidate is not a null
    # fit and must not be zeroed).
    return float(beta @ beta_hat) / np.sqrt(bRb) if bRb > 0.0 else 0.0


def lassosum2(blocks, beta_hat, *, s_seq=(0.2, 0.5, 0.9), n_lambda=20,
             lambda_min_ratio=0.01, max_iter=100, tol=1e-4, penalty_factors=None,
             ncores=1, active_set=False, kkt_tol=None, kkt_check_every=10,
             lambda_seq=None, return_path=False, lfdr=None, validation_beta=None):
    """Fit lassosum2 over an ``(s, lambda)`` grid.

    Objective and selection: docs/algorithm.md.

    Parameters
    ----------
    blocks : list of (R, idx)
        Blocks partitioning ``0..m-1``. ``R`` may be dense, ``LowRankLD``, or
        canonical CSC (both triangles, exactly symmetric, unit diagonal).
    beta_hat : array_like (m,)
        Standardized marginal effects.
    s_seq : sequence of float
        LD-shrinkage values in ``(0, 1]`` (smaller = stronger LD).
    n_lambda : int
        Log-spaced penalties from ``max|r/pf|`` down.
    lambda_min_ratio, max_iter, tol
        Penalty floor and coordinate-descent budget/convergence.
    penalty_factors : array_like (m,), optional
        Positive ``pf_j`` in ``lambda*pf_j``.
    ncores : int, default 1
        Threads over s paths / blocks. Results do not depend on it.
    active_set : bool, default False
        Sweep active coordinates with periodic full KKT scans. Changes the
        schedule, not the objective.
    kkt_tol : float, optional
        Stationarity tolerance (default ``tol``).
    kkt_check_every : int, default 10
        Active-only sweeps between full KKT scans.
    lambda_seq : sequence of float, optional
        Explicit nonincreasing penalties; overrides grid generation.
    return_path : bool, default False
        Retain the full ``beta_path`` (8 bytes per entry). With no selectable
        candidate the path returns unselected instead of raising.
    lfdr : float or array_like (m,), optional
        External local FDR in [0, 1]; selection uses ``r * (1-lfdr)``.
    validation_beta : array_like (m,), optional
        Independent validation marginals. Mutually exclusive with ``lfdr``;
        with neither, a grid needs ``return_path=True``.

    Candidates with materially negative ``beta' R beta`` (indefinite LD) are
    marked diverged and never selected; if all diverge the fit raises unless
    ``return_path`` was requested.

    Returns
    -------
    Lassosum2Result
    """
    # Validate before entering compiled kernels or fitting a misleading null PRS.
    beta_hat = np.ascontiguousarray(_validate_beta_hat(beta_hat, unit_scale=True), dtype=np.float64)
    m = beta_hat.shape[0]
    # Empty or invalid grids otherwise fail late or resemble a null fit.
    s_seq = tuple(s_seq)
    if not s_seq:
        raise ValueError("s_seq must contain at least one shrinkage value")
    max_iter = _integer_at_least("max_iter", max_iter, 1)
    ncores = _integer_at_least("ncores", ncores, 1)
    kkt_check_every = _integer_at_least("kkt_check_every", kkt_check_every, 1)
    tol = _finite_control("tol", tol, lower=0.0)
    kkt_tol = tol if kkt_tol is None else _finite_control("kkt_tol", kkt_tol, lower=0.0)
    if not isinstance(active_set, (bool, np.bool_)):
        raise ValueError("active_set must be boolean")
    if not isinstance(return_path, (bool, np.bool_)):
        raise ValueError("return_path must be boolean")
    s_seq = tuple(float(s) for s in s_seq)
    if any(not np.isfinite(s) or not 0.0 < s <= 1.0 for s in s_seq):
        raise ValueError("each s must be finite and in (0, 1]")
    if lambda_seq is None:
        n_lambda = _integer_at_least("n_lambda", n_lambda, 1)
        lambda_min_ratio = _finite_control("lambda_min_ratio", lambda_min_ratio)
        if not 0.0 < lambda_min_ratio < 1.0:
            raise ValueError("lambda_min_ratio must be in (0, 1)")
        lambdas = None
    else:
        lambdas = np.asarray(tuple(lambda_seq), dtype=np.float64)
        if (lambdas.ndim != 1 or not lambdas.size
                or not np.all(np.isfinite(lambdas)) or np.any(lambdas <= 0)
                or np.any(lambdas[1:] > lambdas[:-1])):
            raise ValueError("lambda_seq must be a nonempty positive finite nonincreasing sequence")
    if penalty_factors is None:
        pf = np.ones(m)
    else:
        pf = np.ascontiguousarray(penalty_factors, dtype=np.float64)
        if pf.shape != (m,):
            raise ValueError("penalty_factors must be a length-m vector")
        if np.any(pf <= 0) or not np.all(np.isfinite(pf)):
            raise ValueError("penalty_factors must be finite and positive")
    if lfdr is not None and validation_beta is not None:
        raise ValueError("supply lfdr or validation_beta, not both")
    selection_beta = None
    if lfdr is not None:
        fdr = np.asarray(lfdr, dtype=float)
        if fdr.ndim == 0:
            fdr = np.full(m, float(fdr))
        if fdr.shape != (m,) or not np.all(np.isfinite(fdr)) or np.any((fdr < 0) | (fdr > 1)):
            raise ValueError("lfdr must be finite probabilities in [0, 1], scalar or length m")
        selection_beta = beta_hat * (1 - fdr)
    elif validation_beta is not None:
        selection_beta = _validate_beta_hat(validation_beta, unit_scale=True)
        if selection_beta.shape != beta_hat.shape:
            raise ValueError("validation_beta must have length m")
    try:
        blocks = list(blocks)
    except TypeError:
        raise ValueError("blocks must be a sequence of (LD, index) pairs") from None
    fb = _prep_lasso_blocks(blocks, m)
    fused = _fuse_dense_blocks(fb)
    # λ_max is the smallest penalty at which every variant is still zeroed; with
    # per-variant factors the first to enter is argmax|r_j/pf_j|.
    lam_max = float(np.max(np.abs(beta_hat) / pf)) if m else 0.0
    if lam_max <= 0.0 and lambdas is None:
        # The generated path collapses to zero. Selection still needs a basis.
        lambdas = np.zeros(n_lambda, dtype=np.float64)
    if lambdas is None:
        lambdas = np.exp(np.linspace(np.log(lam_max),
                                     np.log(lam_max * lambda_min_ratio), n_lambda))
    single = len(s_seq) * lambdas.size == 1
    if selection_beta is None and not return_path and not single:
        raise ValueError("lassosum grid selection requires lfdr or independent validation_beta; "
                         "use return_path=True to obtain an unselected path")
    beta_path = (np.empty((m, len(s_seq) * lambdas.size), dtype=np.float64)
                 if return_path else None)

    workers = (min(ncores, len(s_seq))
               if ncores > 1 and len(s_seq) > 1 and HAVE_NUMBA else 1)
    block_threads = _lasso_block_threads(ncores, workers, fused)
    fused = _with_block_schedule(fused, block_threads)
    mixed_bins = ()
    if (fused is None and ncores // workers > 1 and len(fb) > 1
            and _active_nogil_dispatcher(_lassosum_sweep)):
        mixed_bins = _mixed_lasso_bins(fb, ncores // workers)

    def fit_s(item):
        with _lasso_thread_mask(block_threads):
            if mixed_bins:
                with ThreadPoolExecutor(max_workers=len(mixed_bins)) as pool:
                    return _fit_s(item, pool)
            return _fit_s(item)

    def _fit_s(item, pool=None):
        si, s = item
        local, beta, Rb, active = _new_lasso_path_state(fb, m)
        block_pool = None
        if pool is not None:
            block_pool = (pool, tuple([local[i] for i in group] for group in mixed_bins))
        path_grid, path_best = [], None
        for li, lam in enumerate(lambdas):
            lam = float(lam)
            iterations, violation, converged = _fit_lasso_candidate(
                local, beta_hat, beta, Rb, s, lam, pf, max_iter=max_iter,
                tol=tol, active_set=active_set, kkt_tol=kkt_tol,
                kkt_check_every=kkt_check_every, active=active, fused=fused,
                parallel=block_threads > 1, block_pool=block_pool)
            score = (_lasso_pseudoval(local, selection_beta, beta, Rb)
                     if selection_beta is not None else np.nan)
            nnz = int(np.count_nonzero(beta))
            diverged = _lasso_diverged(local, beta, Rb)
            path_grid.append({"s": s, "lambda": lam, "pseudoval": score,
                              "n_nonzero": nnz, "n_iter": iterations,
                              "max_kkt_violation": violation, "converged": converged,
                              "diverged": diverged})
            if beta_path is not None:
                beta_path[:, si * lambdas.size + li] = beta
            # Exhausted fits stay selectable; convergence is reported
            # metadata, not part of the selection rule. A diverged fit is
            # not selectable at any score (its pseudo-validation denominator
            # is not a variance), whatever the KKT residual says.
            if (not diverged
                    and ((single and selection_beta is None) or score <= 1.0)
                    and (path_best is None or score > path_best[0])):
                path_best = (score, s, lam, beta.copy(), nnz, violation,
                             converged)
        return path_grid, path_best

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            paths = list(pool.map(fit_s, enumerate(s_seq)))
    else:
        paths = [fit_s(item) for item in enumerate(s_seq)]
    grid, best = [], None
    for path_grid, path_best in paths:
        grid.extend(path_grid)
        if path_best is not None and (best is None or path_best[0] > best[0]):
            best = path_best
    if best is None:
        if not return_path:
            if grid and all(row["diverged"] for row in grid):
                raise FloatingPointError(
                    "lassosum2 produced negative genetic variance for every "
                    "candidate; LD is not positive semidefinite or the fit "
                    "diverged. A larger s does not help: candidates are "
                    "checked against the LD itself, so rebuild the LD with a "
                    "ridge (ld_ridge / --ld-ridge) or from a larger reference")
            raise ValueError("no lassosum candidate passed pseudo-validation")
        return Lassosum2Result(
            beta_est=np.full(m, np.nan), best_s=np.nan, best_lambda=np.nan,
            best_score=np.nan, grid=grid, beta_path=beta_path, selected=False,
            max_kkt_violation=np.nan, converged=False)
    score, s, lam, beta_est, nnz, violation, converged = best
    # The returned fit carries the same per-block postcondition as every
    # other fitter, recomputed from the LD rather than the maintained
    # residual. CSC covers keep the per-candidate check above only: the
    # shared genetic-variance reduction has no sparse route.
    if not any(_is_sparse_ld(R) for R, _idx in blocks):
        beta_est = validate_block_fitted_effects(
            blocks, beta_est, model="lassosum2", ncores=ncores)
    return Lassosum2Result(beta_est=beta_est, best_s=s, best_lambda=lam,
                           best_score=score, n_nonzero=nnz, grid=grid,
                           beta_path=beta_path,
                           max_kkt_violation=violation, converged=converged)
