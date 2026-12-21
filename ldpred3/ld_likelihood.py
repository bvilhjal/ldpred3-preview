"""Discovery-only likelihood for shrinking LD towards the identity."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
import threading

import numpy as np

from ._common import _as_n_vector, _integer_at_least, _validate_beta_hat, _validate_blocks
from ._numba import _jit_nogil
from .ld_repr import LowRankLD, _Q8, _decoded_product_rows

try:
    from scipy.linalg import solve_triangular as _triangular
except ImportError:  # SciPy is optional.
    _triangular = None

__all__ = ["estimate_ld_shrinkage"]

_DEFAULT_GRID = (1e-6, 1e-5, 3e-5, .0001, .0003, .001, .003, .005, .01, .02,
                 .03, .05, .075, .10, .15, .20, .30, .50, .75, 1.)
_TILE = 128
_ROW_BYTES = 8 << 20


class _GeometryCache:
    """Byte-bounded LRU of LD-only arrays, independent of mapping lifetimes."""

    def __init__(self, max_bytes=16 << 20):
        self.max_bytes = max_bytes
        self._bytes = 0
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            record = self._entries.get(key)
            if record is not None:
                self._entries.move_to_end(key)
                return record[0]

    def put(self, key, geometry):
        size = sum(a.nbytes for a in geometry)
        if size > self.max_bytes:
            return
        with self._lock:
            if key in self._entries:
                return
            while self._entries and (self._bytes + size > self.max_bytes
                                     or len(self._entries) >= 256):
                _, (_, old_size) = self._entries.popitem(last=False)
                self._bytes -= old_size
            self._entries[key] = (geometry, size)
            self._bytes += size


_PIPELINE_GEOMETRY_CACHE = _GeometryCache()


def _numeric_geometry_key():
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        pools = ()
    else:
        try:
            pools = tuple(sorted((p["filepath"], p.get("num_threads"), p.get("architecture"))
                                 for p in threadpool_info() if p.get("user_api") == "blas"))
        except Exception:
            return None  # The diagnostic can still run without the optimization.
    pins = tuple(os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                "BLIS_NUM_THREADS"))
    return (np.__version__, pools, pins, _decode_rows, _strongest_pair,
            _pairs, _pair_geometry, _TILE, _ROW_BYTES)


def _array_geometry_key(a):
    a = np.asarray(a)
    if a.flags.c_contiguous:
        digest = hashlib.sha256(memoryview(a).cast("B"))
    else:
        digest = hashlib.sha256()
        with np.nditer(a, flags=["external_loop", "buffered"], order="C") as rows:
            for row in rows:
                digest.update(row.tobytes())
    return (a.shape, a.strides, a.dtype.str, digest.digest())


def _geometry_key(R, idx, width, signal, implementation):
    if isinstance(R, LowRankLD):
        ld = (_array_geometry_key(R.U), _array_geometry_key(R.residual_diag), R.scale)
    else:
        ld = (_array_geometry_key(R),)
    return (ld, _array_geometry_key(idx), width, signal, implementation)


class _LikelihoodUnavailable(ValueError):
    """Valid inputs, but the projected likelihood cannot be estimated."""


def _row_step(rank, d):
    return max(1, _ROW_BYTES // (8 * (rank + 4*d)))


def _workspace_bytes(k, rank, width=128):
    # The joint covariance on both members of d pairs is (2d)². Also
    # allow for projected Grams, Cholesky scratch and factor gathers.
    d = (k + width - 2) // width
    square = 8 * (24 * d*d + 4 * d*rank)
    rows = min(_ROW_BYTES, 8 * k * (rank + 4*d))
    window = 16 * min(width, k, _TILE) * (rank + min(width, k, _TILE))
    return max(square + rows, window)


def _profile_workers(blocks, width, ncores):
    """Budget projected covariances and decoded factor rows per worker."""
    from ._memory_guard import capped_workers

    peak = max(_workspace_bytes(len(idx), R.rank if isinstance(R, LowRankLD) else 0,
                                width) for R, idx in blocks)
    workers, _ = capped_workers(
        peak, min(ncores, len(blocks)), fraction=.5, label="LD likelihood workspace",
        too_large=lambda reason: f"{reason}. Increase window_size to use fewer contrasts per block.")
    return workers


def _check_fit_memory(blocks):
    """Bound the additional private LD copy before expanding dense int8 blocks."""
    from ._memory_guard import available_memory_bytes, memory_guard_reason

    extra = scratch = 0
    for R, idx in blocks:
        if isinstance(R, LowRankLD):
            # LR8 shares its factor with the original. Only its scale changes.
            extra += 8 * R.m + (0 if R.is_int8 else 4 * R.U.size)
        else:
            extra += 4 * len(idx)**2
            scratch = max(scratch, 8 * len(idx)**2)
    reason = memory_guard_reason(extra + scratch, available_memory_bytes(), .5,
                                 label="LD likelihood fitting copy", pool="available memory")
    if reason:
        raise MemoryError(f"{reason}. Use ld_likelihood='report' to profile without a fitting copy.")


@_jit_nogil
def _decode_rows(raw, scale, out):
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            out[i, j] = raw[i, j] * scale


@_jit_nogil
def _strongest_pair(tile):
    """Scan the strict upper triangle, retaining the first maximum."""
    best, a, b = -1., 0, 0
    for i in range(len(tile)):
        for j in range(i + 1, len(tile)):
            value = abs(tile[i, j])
            if value > best:
                best, a, b = value, i, j
    return best, a, b


def _factor(R, start, stop, scratch=None):
    if scratch is not None:
        rows = scratch[:stop - start]
        _decode_rows(R.U[start:stop], R.scale, rows)
        return rows
    return _decoded_product_rows(R.U, start, stop, np.dtype(float), R.scale)


def _dense_slice(R, rows, columns):
    """The represented symmetric correlation, including float roundoff."""
    x = np.asarray(R[rows, columns], dtype=float)
    if R.dtype == np.int8:  # Exactly symmetric by validation.
        return x / _Q8
    return .5 * (x + R[columns, rows].T)


def _pairs(R, k, width, scratch):
    """Largest absolute off-diagonal entry per window, ties in row order."""
    pairs = []
    for start in range(0, k - 1, width):
        end = min(start + width, k)
        best = None
        # Bound the decoded window even when a caller asks for a very wide one.
        for i in range(start, end - 1, _TILE):
            stop = min(i + _TILE, end)
            if isinstance(R, LowRankLD):
                u = _factor(R, i, stop, scratch)
            for j in range(i, end, _TILE):
                last = min(j + _TILE, end)
                if isinstance(R, LowRankLD):
                    tile = u @ (u if i == j else _factor(R, j, last)).T
                else:
                    tile = _dense_slice(R, slice(i, stop), slice(j, last))
                if i == j and tile.dtype == np.float64 and getattr(_strongest_pair, "targetoptions", None):
                    high, a, b = _strongest_pair(tile)
                else:
                    score = np.abs(tile)
                    if i == j:
                        score[np.tril_indices(stop - i)] = -1.
                    a, b = np.unravel_index(score.argmax(), score.shape)
                    high = score[a, b]
                candidate = (-high, i + a, j + b, -1 if tile[a, b] < 0 else 1)
                if best is None or candidate < best:
                    best = candidate
        pairs.append(best[1:])
    return np.asarray(pairs, dtype=np.int64).T


def _pair_geometry(R, left, right, signs, k, signal, scratch):
    """Return R on the selected rows, plus Q'R²Q over *all* block predictors."""
    ids = np.r_[left, right]
    d = len(left)
    if isinstance(R, LowRankLD):
        u = np.asarray(R.U[ids], dtype=float) * R.scale
        C = u @ u.T
        C.flat[::len(ids) + 1] += R.residual_diag[ids]
        directions = u[:d] - signs[:, None] * u[d:]
        rank = R.rank
    else:
        C = _dense_slice(R, ids[:, None], ids[None, :])
        rank = 0
    gram = np.zeros((d, d))
    if signal:
        # Accumulate (RQ)'(RQ) in row tiles. Omit 1/sqrt(2) until the end.
        step = _row_step(rank, d)
        for start in range(0, k, step):
            stop = min(start + step, k)
            if isinstance(R, LowRankLD):
                rows = _factor(R, start, stop, scratch) @ directions.T
                for index, weight in ((left, np.ones(d)), (right, -signs)):
                    cols, = np.where((index >= start) & (index < stop))
                    rows[index[cols] - start, cols] += (
                        weight[cols] * R.residual_diag[index[cols]])
            else:
                x = _dense_slice(R, ids, slice(start, stop))
                rows = (x[:d] - signs[:, None] * x[d:]).T
            gram += rows.T @ rows
    return ids, C, gram * .5


def _contrast(M, signs):
    """Q' M Q with the first and second members of the pairs grouped."""
    d = len(signs)
    x = M[:, :d] - M[:, d:] * signs
    return .5 * (x[:d] - signs[:, None] * x[d:])


def _geometry(R, k, width, signal):
    scratch = None
    if not isinstance(R, LowRankLD):
        R = np.asarray(R)
    elif R.is_int8 and getattr(_decode_rows, "targetoptions", None):
        # Reuse the same decoded rows buffer for the pair search and RQ.
        # The second tile of a wide window needs its own buffer.
        d = (k + width - 2) // width
        step = _row_step(R.rank, d) if signal else 0
        scratch = np.empty((min(k, max(min(width, _TILE), step)), R.rank))
    left, right, signs = _pairs(R, k, width, scratch)
    ids, C, B = _pair_geometry(R, left, right, signs, k, signal, scratch)
    return left, right, signs, ids, C, B


def _profile(R, beta, n, variance, width, grid, overlap, *, geometry=None):
    if geometry is None:
        geometry = _geometry(R, len(beta), width, variance > 0)
    left, right, signs, ids, C, B = geometry
    d = len(left)
    inv = 1. / n[ids]
    sd = np.sqrt(.5 * (inv[:d] + inv[d:]))
    y = (beta[left] - signs * beta[right]) / (np.sqrt(2.) * sd)
    shared = (np.minimum.outer(inv, inv) if overlap == "nested"
              else np.outer(np.sqrt(inv), np.sqrt(inv)))
    noise = _contrast(C * shared, signs) / np.outer(sd, sd)
    A = _contrast(C, signs)
    I = np.eye(d)
    scale = variance / np.outer(sd, sd)
    # Detect a projection whose covariance is independent of lambda. Equal
    # likelihoods must not pick a nonzero shrinkage through roundoff alone.
    informative = any(not np.allclose(x, I, rtol=0., atol=1e-13)
                      for x in ((noise, A, B) if variance else (noise,)))
    ll = np.empty(len(grid))
    for j, lam in enumerate(grid if informative else (1.,)):
        a = 1. - lam
        V = a * noise + lam * I + scale * (
            a*a * B + 2*a*lam * A + lam*lam * I)
        try:
            L = np.linalg.cholesky(.5 * (V + V.T))
        except np.linalg.LinAlgError:
            ll[j] = -np.inf
            continue
        z = (np.linalg.solve(L, y) if _triangular is None else
             _triangular(L, y, lower=True, check_finite=False))
        ll[j] = -.5 * (d * np.log(2. * np.pi) + 2. * np.log(L.diagonal()).sum() + z @ z)
        if not np.isfinite(ll[j]):
            raise _LikelihoodUnavailable("nonfinite projected LD log likelihood")
    if not informative:
        ll.fill(ll[0])
    return ll, d, informative


def _numeric(name, x):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and numeric")
    return a


def estimate_ld_shrinkage(blocks, beta_hat, n_eff, *, h2, window_size=128,
                          grid=None, overlap="nested", ncores=1, _geometry_cache=None):
    """Estimate a global LD shrinkage from standardized discovery effects.

    Each block is an (LD, index) pair. Together they must cover the m entries
    of ``beta_hat`` once. In each consecutive window in block order, select the
    pair with greatest absolute LD. A final singleton supplies no contrast.
    Difference the two effects after aligning the sign of their LD and divide
    by sqrt(1/N_i + 1/N_j). The pair selection uses only the reference LD.

    Equation (1). For S = (1 - lambda) R + lambda I the marginal covariance is

        (h2 / m) S² + S * H,

    where * is entrywise multiplication. With nested samples H_ij is the
    smaller of 1/N_i and 1/N_j. With ``overlap="common"`` it is their geometric
    mean. These are working assumptions about shared sampling error. Effective
    sample sizes do not determine actual overlap. The genetic term integrates
    all predictors in the block under an independent Gaussian prior, including
    unselected markers. Supply a fixed discovery heritability in [0, 1].

    Sum the joint Gaussian log densities of the scaled contrasts in block
    order. Up to ``ncores`` blocks run concurrently when BLAS and memory
    permit it. A failed Cholesky factorisation in any block disqualifies that
    grid point globally (null in ``log_likelihood``). No jitter is added.
    At least two valid candidates are required. ``gain`` is the total gain
    in nats over the smallest valid candidate (``baseline``). Ties favour
    less shrinkage. Bounds refer to the valid grid. The default grid uses
    1e-6 as a numerical stand-in for zero. Custom grids are used literally.
    A projection uninformative about shrinkage returns zero shrinkage.

    This discovery-only diagnostic neither modifies LD nor tests prediction.
    The strongest pair in a small reference can look too strongly correlated,
    giving positive shrinkage even under matched LD. Smaller windows select
    more contrasts from fewer candidate pairs per window. For equal N the
    genetic term in the scaled covariance has multiplier N*h2/m, so check
    sensitivity to the supplied h2 when genetic signal is strong. Sampling
    overlap, summary-statistic errors and model assumptions also matter.
    Valid projected covariances do not establish that the full LD matrix
    is positive semidefinite.
    """
    width = _integer_at_least("window_size", window_size, 2)
    ncores = _integer_at_least("ncores", ncores, 1)
    if not isinstance(overlap, str) or overlap not in ("nested", "common"):
        raise ValueError("overlap must be 'nested' or 'common'")
    h = _numeric("h2", h2)
    if h.ndim != 0 or not 0 <= float(h) <= 1:
        raise ValueError("h2 must be a finite scalar in [0, 1]")
    h = float(h)
    default = grid is None
    grid = _numeric("grid", _DEFAULT_GRID if default else grid).astype(float)
    if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
            or grid[0] < 0 or grid[-1] > 1 or not np.all(np.diff(grid) > 0)):
        raise ValueError("grid must contain at least two strictly increasing values in [0, 1]")
    beta = _validate_beta_hat(_numeric("beta_hat", beta_hat))
    if np.any(np.abs(beta) > 1.):
        raise ValueError("standardized beta_hat must lie in [-1, 1]")
    n = _as_n_vector(_numeric("n_eff", n_eff), len(beta))
    blocks = _validate_blocks(blocks, len(beta), ncores=ncores)
    workers = _profile_workers(blocks, width, ncores)
    variance = h / len(beta)
    implementation = _numeric_geometry_key() if _geometry_cache is not None else None

    def evaluate(item):
        R, idx = item
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            geometry = None
            d = (len(idx) + width - 2) // width
            # With no signal, the dense path only reads selected tiles; a
            # full content hash would add a quadratic read to this path.
            if (implementation is not None and (variance > 0 or isinstance(R, LowRankLD))
                    and 40 * (d*d + d) <= _geometry_cache.max_bytes):
                key = _geometry_key(R, idx, width, variance > 0, implementation)
                geometry = _geometry_cache.get(key)
                if geometry is None:
                    geometry = _geometry(R, len(idx), width, variance > 0)
                    _geometry_cache.put(key, geometry)
            return _profile(R, beta[idx], n[idx], variance, width, grid, overlap,
                            geometry=geometry)

    from .ldsc import _map_ld_blocks
    pairs = (item for item in blocks if len(item[1]) >= 2)
    results = map(evaluate, pairs) if workers == 1 else _map_ld_blocks(evaluate, pairs, workers)
    total = np.zeros(grid.size)
    count = informative = 0
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for ll, d, active in results:
            total += ll
            count += d
            informative += int(active)
    if not count:
        raise _LikelihoodUnavailable("at least one LD block must contain a pair of variants")
    valid = np.flatnonzero(np.isfinite(total))
    if valid.size < 2:
        raise _LikelihoodUnavailable("fewer than two grid points have positive definite projected covariance")
    best = int(total.argmax())
    mle = float(grid[best])
    return dict(shrinkage=0. if not informative or (default and best == 0) else mle,
                grid_mle=mle, grid=grid.tolist(),
                log_likelihood=[float(v) if np.isfinite(v) else None for v in total],
                gain=float(total[best] - total[valid[0]]), baseline=float(grid[valid[0]]),
                n_contrasts=count, n_blocks=len(blocks), n_informative_blocks=informative,
                h2=h, overlap=overlap, window_size=width,
                at_upper_bound=bool(best == valid[-1]), at_lower_bound=bool(best == valid[0]))
