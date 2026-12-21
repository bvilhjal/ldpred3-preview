"""Quality control for GWAS summary statistics.

    File filters, reference checks and the split-half screen come from
    allelign (:mod:`allelign.qc`, :mod:`allelign.ldcheck`), re-exported with
    ldpred3's ``reasons=`` keyword. The whole-block
    :func:`dentist_outlier_mask`, BLAS pool gate and float32 eigensolver stay
    here. The two DENTIST schedules share only the ill-posed-window repair;
    neither reproduces the published pipeline. Details: docs/qc.md.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np

from ._common import _integer_at_least
from ._lapack import routines as _lapack_routines
from ._numba import HAVE_NUMBA, _jit_nogil
from .ld_likelihood import estimate_ld_shrinkage
from .ld_repr import LowRankLD, dense_ld

#: ``|(Ω z)_j| / |z_j|`` for an LD-consistent private effect is ~1. A
#: neighbour-inconsistent z (wrong sign relative to the LD prediction, or a
#: mismatched reference) is several times larger. A flagged variant below
#: this ratio is kept as signal, not dropped as QC, by both DENTIST schedules.
DEFAULT_PRIVATE_Z_RATIO = 2.0

__all__ = ["qc_sumstats", "sd_consistency_mask", "dentist_outlier_mask",
           "genomic_control_factor", "implied_sample_size",
           "impute_n_eff", "af_concordance_mask",
           "ld_consistency_screen", "dentist_statistic", "estimate_ld_shrinkage"]


try:                                    # optional: scipy is not a dependency
    from scipy.linalg import get_lapack_funcs as _get_lapack_funcs
    _HAVE_LAPACK = True
except ImportError:                     # pragma: no cover - exercised by CI legs
    _HAVE_LAPACK = False


def _spd_inverse(A):
    """Invert SPD ``A`` by Cholesky; return ``None`` if factorisation fails.

    This exact route is cheaper than LU. Returning ``None`` lets the caller
    restore the overwritten matrix and retain LU's singular-block behaviour.
    """
    binding = _lapack_routines()
    if binding is not None:
        inv = np.asfortranarray(A)
        if binding.potrf_lower_direct(inv) or binding.potri_lower(inv):
            return None
        # LAPACK leaves the upper triangle untouched. Copy its lower partner
        # without a second k x k temporary. The old triangle addition also
        # turned negative zero into positive zero; preserve those bytes.
        for j in range(inv.shape[0]):
            inv[:j, j] = inv[j, :j]
        inv += inv.dtype.type(0.0)
        return inv
    potrf, potri = _get_lapack_funcs(("potrf", "potri"), (A,))
    # clean=1 (scipy's default) zeroes the unreferenced triangle, which the
    # mirroring below relies on: potri writes only the lower one.
    c, info = potrf(A, lower=1, clean=1, overwrite_a=1)
    if info != 0:
        return None
    inv, info = potri(c, lower=1, overwrite_c=1)
    if info != 0:
        return None
    inv += np.tril(inv, -1).T
    return inv


#: Smallest eigenvalue the precision form is allowed to invert. Both DENTIST
#: schedules in this module use it. It exists because an int8 (D8)
#: LD block is not merely a rounded correlation matrix -- quantisation to
#: 1/127 steps makes it *indefinite*. Measured on rank-deficient sample
#: correlations: the smallest eigenvalue falls to -0.081 at k=400 and -0.131 at
#: k=1000, growing with k, so ``R + 0.01 I`` has a near-zero eigenvalue and a
#: condition number around 1e301. The screen then inverts noise: on a panel
#: with 48 planted inconsistencies it caught 48 with no false drop from float
#: blocks, and 2 with 118 false drops from their int8 image.
DEFAULT_EIGENVALUE_FLOOR = 0.01

#: Working precision for the screen's dense windows. The source is int8 or
#: float32, so float64 bought
#: no accuracy it did not already lack -- and it doubled the one allocation
#: that bounds this screen: whole blocks, up to 17,304 wide on the converted
#: HapMap3+ reference, where a dense copy is 1.2 GiB in float32 against 2.4 in
#: float64, times the concurrent workers. After the shift below the window is
#: conditioned around 1.2e3, which float32 carries with roughly four decimal
#: digits to spare against a chi-square cut of 29.72. The split-half
#: screen returns float32 eigenpairs with either LAPACK ``ssyevd`` or
#: NumPy (see :func:`_screen_eigh`). Re-running the split-half calibration
#: (:data:`DEFAULT_LOO_EIGENVALUE_FLOOR`) found the same null drops and the
#: same planted recovery.
_WORK_DTYPE = np.float32


_SCIPY_EIGSH_MISSING = False


def _smallest_eigenvalue(R):
    """``lambda_min(R)``, without eigenvectors.

    Lanczos was 30–60× slower than ``eigvalsh`` at k=1500 on clustered LD, so
    :func:`_floored_ridge` calls it only after Cholesky fails. The start
    vector is fixed: a last-digit wobble flips a near-threshold ridge. Small
    blocks, and runs without SciPy, use a dense solve. Whole-block DENTIST
    screens reach 17,304 variants on HapMap3+.
    """
    k = R.shape[0]
    if k < 32:
        return float(np.linalg.eigvalsh(R).min())
    try:
        from scipy.sparse.linalg import LinearOperator, eigsh
    except ImportError:
        global _SCIPY_EIGSH_MISSING
        if k >= 256 and not _SCIPY_EIGSH_MISSING:
            warnings.warn(
                "scipy is not installed; DENTIST falls back to a full dense "
                "eigensolve per block. Install ldpred3[fast] (Numba, SciPy, "
                "and thread-pool control) to use Lanczos.",
                RuntimeWarning, stacklevel=3)
            _SCIPY_EIGSH_MISSING = True
        return float(np.linalg.eigvalsh(R).min())
    try:
        op = LinearOperator((k, k), matvec=lambda v: R @ v, dtype=R.dtype)
        # Fixed start vector: ARPACK's default is a *random* one, which made
        # repeated calls on identical input disagree by about 3e-7. Harmless
        # numerically, but it reached the ridge and so the drop mask, where a
        # near-threshold variant could flip between identical runs.
        v0 = np.random.default_rng(0).standard_normal(k).astype(R.dtype)
        return float(eigsh(op, k=1, which="SA", tol=1e-6, maxiter=5000,
                           v0=v0, return_eigenvectors=False)[0])
    except Exception:                      # non-convergence, any SciPy version
        return float(np.linalg.eigvalsh(R).min())


#: How close the plain ridge must come to the floor to count as achieving it.
#: Not slack for its own sake: float32 rounding of a genuinely singular block
#: puts ``lambda_min`` at about -9e-7 rather than at machine zero, so an exact
#: comparison would raise the ridge by 0.009% on ordinary float input and cost
#: reproducibility against earlier runs for no numerical gain. Quantisation
#: misses the floor by four orders of magnitude more than this, so the two
#: cases stay cleanly separated.
_FLOOR_TOLERANCE = 0.99

#: Grid the ridge shift is rounded *up* onto. A fixed Lanczos start vector
#: already makes the shift reproducible within one build; the grid makes it
#: reproducible across SciPy versions and BLAS builds too, which is what a
#: cached screen mask needs. Coarse against any plausible eigenvalue wobble
#: (measured spread 3e-7), fine against the shift itself (0.14 at the worst
#: quantised block seen here, so the grid costs at most 0.0001 of extra ridge).
#: Rounding up preserves the guarantee that every eigenvalue clears the floor.
_SHIFT_GRID = 1e-4


def _ridge_for_floor(lo, ridge, floor):
    """One uniform shift so every eigenvalue of ``R + c I`` is at least ``floor``.

    ``c >= floor - lo``, rounded up onto :data:`_SHIFT_GRID`. Both DENTIST
    schedules use this repair (:func:`dentist_outlier_mask` and the split-half
    confirmation in :func:`ld_consistency_screen`). Returns ``ridge`` when ``lo + ridge``
    already clears :data:`_FLOOR_TOLERANCE` times ``floor``. Clipping
    eigenvalues instead flagged 2.3× more consistent neighbours on int8
    HapMap3+ (1,500 vs 654 of 29,805) while both recovered 240/240 planted
    inconsistencies and 0 null flags.
    """
    if floor <= 0.0:
        return ridge
    if lo + ridge >= _FLOOR_TOLERANCE * floor:
        return ridge
    return float(np.ceil((floor - lo) / _SHIFT_GRID) * _SHIFT_GRID)


def _clears_floor(R, ridge, floor):
    """Whether ``R + ridge I`` already meets :func:`_ridge_for_floor`.

    A float64 Cholesky of ``R + (ridge - tolerance * floor) I`` decides it,
    far below ``eigvalsh`` or Lanczos on a clustered LD spectrum (0.03 s
    against 11.6–22.1 s at k=1500). ``False`` means not shown: the caller
    then pays for ``lambda_min``, and the routes can differ only within
    float64 rounding of singular.
    """
    A = np.array(R, dtype=np.float64, copy=True, order="F")
    A.flat[::A.shape[0] + 1] += ridge - _FLOOR_TOLERANCE * floor
    if _HAVE_LAPACK:
        binding = _lapack_routines()
        if binding is not None:
            return binding.potrf_lower_direct(A) == 0
        potrf, = _get_lapack_funcs(("potrf",), (A,))
        _, info = potrf(A, lower=1, clean=0, overwrite_a=1)
        return info == 0
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return False
    return True


def _floored_ridge(R, ridge, floor, *, try_cholesky=True):
    """:func:`_ridge_for_floor` when the spectrum is not yet known.

    Asks :func:`_clears_floor` first; only a failing block pays for
    ``lambda_min``. Indefinite int8 (D8) callers pass ``try_cholesky=False``.
    """
    if floor <= 0.0:
        return ridge
    if try_cholesky and _clears_floor(R, ridge, floor):
        return ridge
    return _ridge_for_floor(_smallest_eigenvalue(R), ridge, floor)


def _regularized_inverse(R, ridge, cholesky=False):
    """Invert ``R + ridge I``; ``cholesky`` selects the SPD route.

    Works in ``R``'s own precision rather than promoting to float64, so a
    float32 window is not silently doubled back into the allocation this
    screen is bounded by.
    """
    A = np.array(R, copy=True, order="F" if cholesky else "K")
    A.flat[::A.shape[0] + 1] += A.dtype.type(ridge)
    if cholesky:
        inv = _spd_inverse(A)
        if inv is not None:
            return inv
        # Not positive definite: rebuild A (potrf overwrote it) and let the LU
        # route raise for a singular block exactly as it did before.
        A = np.array(R, copy=True)
        A.flat[::A.shape[0] + 1] += A.dtype.type(ridge)
    return np.linalg.inv(A)


def _prefer_cholesky():
    """Keep the inverse arithmetic independent of the worker budget."""
    return _HAVE_LAPACK


def _pool_is_worthwhile(ncores, n_blocks):
    """Whether independent blocks can run over single-thread reentrant BLAS.

    Both DENTIST routes require confirmed reentrancy: the split-half screen
    calls the eigensolver that miscomputes on an OpenMP-layer OpenBLAS.
    The LD builder's opt-in cannot override this screen's gate.
    """
    if ncores < 2 or n_blocks <= 1:
        return False
    from .ld import _blas_pool_safe          # local: keeps qc's import light
    return _blas_pool_safe(True)


# A block in flight holds several copies of its k x k work matrix at once:
# the dense expansion, the ridge copy, ``np.linalg.inv``'s two internal buffers,
# the bool adjacency, and -- at a removal -- the resized block alongside the
# precision update. Measured peak RSS was 5.2x the base k^2 matrix on the pooled LU
# route and 4.3x on the serial Cholesky route, flat in k (k=4000 and k=6000
# agree to 2%). The current work dtype is float32, hence 5.2 * 4k^2 bytes. The
# pooled figure is used because the pool is what multiplies it.
_BLOCK_PEAK_PER_MATRIX = 5.2

# Mirrors ``BIGSNPR_MEMORY_FRACTION`` in benchmarks/bench_scaling_calibrated.py: the
# in-flight blocks have to leave room for the resident LD reference, the driver
# and the OS cache. Zero disables the guard.
_DENTIST_MEMORY_FRACTION = 0.5


def _dentist_block_peak_bytes(k):
    """Bytes one worker holds while settling a ``k``-variant block."""
    return int(_BLOCK_PEAK_PER_MATRIX * float(np.dtype(_WORK_DTYPE).itemsize)
               * float(k) * float(k))


def _dentist_worker_budget(k_max, ncores, per_block=None):
    """Cap concurrent blocks so the largest block's peak fits in RAM.

    Returns ``(ncores, reason)``, ``reason`` being ``None`` when the request
    already fits. A block is not divisible, so when even one worker exceeds the
    budget this raises instead of returning zero: an estimate naming the block
    is more use than an hour of swapping or an OOM kill. ``per_block`` is the
    largest per-worker peak when the caller knows it (low-rank blocks on the
    Woodbury route never hold ``k x k``); the default is the dense peak of a
    ``k_max`` block.
    """
    # Local import: the shared host probes are only needed on this one call,
    # and qc's import stays light (as with ``_blas_pool_safe`` above).
    from ._memory_guard import GIB, capped_workers, env_fraction
    if per_block is None:
        per_block = _dentist_block_peak_bytes(k_max)
    return capped_workers(
        per_block, ncores,
        fraction=env_fraction("LDPRED3_DENTIST_MEMORY_FRACTION",
                              _DENTIST_MEMORY_FRACTION),
        label=f"DENTIST peak for {ncores} concurrent block(s) of up to "
              f"{k_max} variants",
        too_large=lambda reason: (
            f"{reason}; one block of {k_max} variants alone needs about "
            f"{per_block / GIB:.2f} GiB. Rebuild the LD reference with smaller "
            f"blocks, or explicitly skip this trait-level screen with "
            f"--no-dentist (Python: dentist=False). Skipping DENTIST can change "
            f"the fitted variants and weights. Setting "
            f"LDPRED3_DENTIST_MEMORY_FRACTION=0 overrides the guard and may "
            f"swap or be killed."))


def _inverse_update_is_stable(R, ridge, omega):
    """Cheap deterministic residual check for a precision deletion update."""
    n = R.shape[0]
    if n == 0 or not np.isfinite(omega).all():
        return n == 0

    # Checking a few inverse columns costs O(k^2), like the deletion update,
    # rather than the O(k^3) full product A @ A^-1.  Scale by the backward-error
    # denominator so ill-conditioned but accurate ridge solves are not rejected.
    cols = {0, n // 2, n - 1, int(np.argmax(np.abs(np.diag(omega))))}
    a_norm = float(np.linalg.norm(R, ord=np.inf) + abs(ridge))
    work = np.result_type(R.dtype, omega.dtype)
    tol = 512.0 * np.finfo(work).eps * max(1, n)
    for j in cols:
        x = omega[:, j]
        residual = R @ x + ridge * x
        residual = residual.copy()
        residual[j] -= 1.0
        denom = max(1.0, a_norm * float(np.linalg.norm(x, ord=np.inf)))
        if float(np.linalg.norm(residual, ord=np.inf)) > tol * denom:
            return False
    return True


@_jit_nogil
def _schur_delete_kernel(omega, j, col, row, pivot, out):
    """Delete row/column ``j`` and apply the Schur term without temporaries.

    Keep ``(col[i] * row[c]) / pivot`` in this order to match the NumPy path
    bit-for-bit. ``nogil`` allows independent blocks to run concurrently.
    """
    n = out.shape[0]
    for i in range(n):
        si = i if i < j else i + 1
        ci = col[i]
        for c in range(n):
            sc = c if c < j else c + 1
            out[i, c] = omega[si, sc] - (ci * row[c]) / pivot


def _drop_index_2d(a, j):
    """Return ``a`` without row/column ``j`` using contiguous slice copies."""
    n = a.shape[0]
    out = np.empty((n - 1, n - 1), dtype=a.dtype)
    out[:j, :j] = a[:j, :j]
    out[:j, j:] = a[:j, j + 1:]
    out[j:, :j] = a[j + 1:, :j]
    out[j:, j:] = a[j + 1:, j + 1:]
    return out


def _delete_from_precision(omega, j, R_new, ridge, cholesky=False):
    """Precision of a principal submatrix after deleting row/column ``j``.

    If ``omega = A^-1``, the inverse of ``A`` without row/column ``j`` is the
    corresponding principal block of ``omega`` minus its rank-one Schur term.
    A direct inverse is retained as a numerical fallback for an unstable pivot
    or a failed inverse-residual probe.
    """
    n = omega.shape[0]
    if n == 1:
        return np.empty((0, 0), dtype=omega.dtype)

    pivot = omega[j, j]
    # max|omega| from two reductions instead of a k x k |omega| temporary;
    # max|x| == max(max(x), -min(x)), and both forms leave `scale` at 1.0 if
    # omega carries a NaN.
    scale = max(1.0, abs(float(omega.max())), abs(float(omega.min())))
    if (not np.isfinite(pivot)
            or abs(float(pivot)) <= 64.0 * np.finfo(omega.dtype).eps * scale):
        return _regularized_inverse(R_new, ridge, cholesky)

    # Slice-copied row/column and an in-place scaling of the outer product:
    # same arithmetic as ``np.outer(col, row) / pivot``, one k x k temporary
    # instead of two. Keep the update in ``omega``'s dtype: a float64
    # temporary of a float32 inverse fails the residual probe at float64
    # epsilon and turns every deletion into a full refactorization.
    col = np.concatenate((omega[:j, j], omega[j + 1:, j]))
    row = np.concatenate((omega[j, :j], omega[j, j + 1:]))
    if HAVE_NUMBA:
        updated = np.empty((n - 1, n - 1), dtype=omega.dtype)
        _schur_delete_kernel(omega, j, col, row, pivot, updated)
    else:
        updated = _drop_index_2d(omega, j)
        term = col[:, None] * row
        term /= pivot
        updated -= term
    if not _inverse_update_is_stable(R_new, ridge, updated):
        return _regularized_inverse(R_new, ridge, cholesky)
    return updated


def _neighbor_state(Rk, min_neighbor_r):
    """Off-diagonal partner counts plus the diagonal term ``|R_jj| - 1``.

    Deletion decrements the count by one column and never changes the diagonal
    term, which is the split of ``max_j(|R_ij| - [i == j]) >= min_neighbor_r``.
    The count matches that max on reals. NaN makes ``np.max`` propagate, so a
    NaN block returns ``(None, None, None)`` and the caller recomputes.
    Adjacency is stored bool and is the only structure kept across passes.
    """
    if np.isnan(Rk).any():
        return None, None, None
    # |R_ij| >= r without materialising a float |R|: two bool passes, no k x k
    # float temporary (the per-pass form allocated three).
    #
    # Deliberately left to NumPy. A fused Numba kernel builds this in one
    # traversal instead of five, and still measured *slower* (0.93x on clean
    # sumstats, where no removal happens so this is the only work): the passes
    # it replaces are branch-free SIMD comparisons, and a scalar loop with a
    # per-element branch cannot match five of those. Fusion only pays where
    # NumPy is forced to allocate between the passes, which is the deletion
    # update, not this.
    nbr = (Rk >= min_neighbor_r) | (Rk <= -min_neighbor_r)
    np.fill_diagonal(nbr, False)
    nbr_count = nbr.sum(axis=1)
    diag_ok = (np.abs(Rk.diagonal()) - 1.0) >= min_neighbor_r
    return nbr, nbr_count, diag_ok


def _has_neighbor(Rk, positions, nbr_count, diag_ok, min_neighbor_r):
    """Which survivors have an LD partner, from maintained counts when possible."""
    if nbr_count is None:                      # NaN present: exact slow form
        offdiag = np.abs(Rk) - np.eye(Rk.shape[0])
        return offdiag.max(axis=1) >= min_neighbor_r
    return (nbr_count[positions] > 0) | diag_ok[positions]


# ---------------------------------------------------------------------------
# Low-rank blocks: the same schedule without the k x k matrix
#
# A LowRankLD block is ``R = U U^T + D`` with ``U`` k x r. The dense route
# expands it and inverts ``R + c I`` at O(k^3); with ``A = D + c I`` diagonal,
# Woodbury gives ``Omega = A^-1 - A^-1 U (I + U^T A^-1 U)^-1 U^T A^-1``, so
# ``Omega z`` and ``diag(Omega)`` cost O(k r^2) and a deletion's Schur term
# needs only the one column ``Omega e_j``, O(k r). On simulated LR32/LR8
# blocks (k up to 12,000) it was 1.7-50x faster with 1.2-19x lower peak RSS,
# and its drop masks matched the dense route's in all 48 cases tried.
# ---------------------------------------------------------------------------

#: Above this retained rank, as a fraction of the block width, the dense
#: route is kept. Woodbury's float64 ``k r^2`` terms (Gram, diagonal) against
#: the dense float32 ``2 k^3`` inverse break even near ``r = 0.6 k`` in flop
#: counts; measured at k=2000 with r=1519 (0.76 k, n_ref=3000) Woodbury was
#: still 1.5-2.1x faster, so the cut sits just above that rather than at 0.6.
_WOODBURY_MAX_RANK_FRACTION = 0.8

#: Bound, per ``sqrt(rank)``, on how far float32 rounding of ``U U^T + D``
#: moves the spectrum of the matrix the dense route factorises. Needed because
#: the ridge policy (:func:`_floored_ridge`) is defined on that float32
#: expansion, while Woodbury knows only the exact ``lambda_min >= min(D)``.
#: Measured ``||fl32(U U^T + D) - (U U^T + D)||_2`` on LR32 and LR8 blocks of
#: k = 2000..12000, r = 466..2795: 1.9e-6..3.8e-6, i.e. at most 1.3 eps32
#: sqrt(r) and flat in k. Eight eps32 sqrt(r), six times the worst seen, is
#: 5.0e-5 at r=2795 and so still below the 1e-4 margin the default
#: ``ridge = floor = 0.01`` leaves a block whose residual is zero.
_EXPANSION_SLACK_PER_SQRT_RANK = 8.0 * float(np.finfo(np.float32).eps)

#: Row-tile budget for the neighbour scan, which rebuilds ``|R_ij|`` from
#: ``U`` a strip at a time instead of holding the k x k expansion.
_NEIGHBOR_TILE_BYTES = 32 * 1024 ** 2

#: Row chunk for the Woodbury passes over ``S = A^{-1/2} U``: the Gram
#: updates, ``S^T v`` and ``S v``, and the rows of ``diag(Omega)``.
_WOODBURY_CHUNK_ROWS = 2048

#: Relative slack on the bound ``stat_j <= t_j^2 (R + c I)_jj`` before a
#: variant is excused its exact ``diag(Omega)`` entry. Wherever
#: :class:`_WoodburyPrecision` sets ``prune``, a worst-case bound puts the
#: computed entry's relative error below 1e-4 (about 1e-7 on HapMap3+ blocks),
#: so 1e-3 excuses no variant a full diagonal would have dropped.
_WOODBURY_BOUND_SLACK = 1e-3


def _woodbury_eligible(R, ridge, floor):
    """Whether ``R`` settles on the Woodbury route (no dense expansion).

    Woodbury is taken only when it provably settles on the *same* ridge as
    :func:`_floored_ridge` on the float32 expansion. Every eigenvalue of
    ``U U^T + D`` is at least ``min(D)`` (``U U^T`` is PSD), and the expansion
    differs from it by at most the slack above, so ``min(D) + ridge -
    _FLOOR_TOLERANCE * floor >= slack`` means the dense Cholesky check clears
    and the ridge is unchanged. Anything else -- a residual too small to
    certify it, a factor too wide to gain, a non-finite entry -- goes dense and
    keeps today's behaviour exactly, including a singular block's error.
    """
    if not isinstance(R, LowRankLD):
        return False
    k, r = R.U.shape
    if r > _WOODBURY_MAX_RANK_FRACTION * k or R.residual_diag is None:
        return False
    D = np.asarray(R.residual_diag, dtype=_WORK_DTYPE)
    if not np.isfinite(D).all():
        return False
    need = _FLOOR_TOLERANCE * floor if floor > 0.0 else 0.0
    slack = _EXPANSION_SLACK_PER_SQRT_RANK * np.sqrt(r)
    if float(D.min()) + ridge - need < slack:
        return False
    return R.U.dtype == np.int8 or bool(np.isfinite(R.U).all())


class _FactorRows:
    """The Woodbury factor, read as float32 one row set at a time.

    Widening an LR8 factor whole costs ``4 k r`` bytes of fresh pages per
    block before the first product (377 MiB at k = 15,751, r = 5,980), yet the
    Woodbury passes only ever read it through a reused row chunk. This reads
    the int8 rows instead and widens them into the caller's chunk, in
    ``dequantize_ld``'s own arithmetic (``float32(int8) * float32(scale)``),
    so every value, and hence every statistic, is the widened factor's. A
    float32 factor is read as it is.
    """

    dtype = np.dtype(_WORK_DTYPE)

    def __init__(self, U, scale=1.0):
        U = np.asarray(U)
        self._int8 = U.dtype == np.int8
        self._raw = U if self._int8 else np.ascontiguousarray(U, dtype=_WORK_DTYPE)
        self._scale = np.float32(scale)
        self.shape = U.shape
        self._buf8 = self._strip = None

    def take(self, idx, out):
        """Rows ``idx`` into the float32 ``out`` (``len(idx)`` x r)."""
        if not self._int8:
            np.take(self._raw, idx, axis=0, out=out)
            return out
        n = len(idx)
        if self._buf8 is None or self._buf8.shape[0] < n:
            self._buf8 = np.empty((n, self.shape[1]), dtype=np.int8)
        rows = self._buf8[:n]
        np.take(self._raw, idx, axis=0, out=rows)
        np.multiply(rows, self._scale, out=out, dtype=_WORK_DTYPE)
        return out

    def row(self, g):
        """Row ``g`` as a fresh float32 vector."""
        if not self._int8:
            return self._raw[g]
        return np.multiply(self._raw[g], self._scale, dtype=_WORK_DTYPE)

    def _strips(self):
        k, r = self.shape
        rows = max(1, _NEIGHBOR_TILE_BYTES // (4 * max(r, 1)))
        if self._int8 and self._strip is None:
            self._strip = np.empty((min(rows, k), r), dtype=_WORK_DTYPE)
        buf = self._strip
        for lo in range(0, k, rows):
            hi = min(k, lo + rows)
            if not self._int8:
                yield lo, hi, self._raw[lo:hi]
            else:
                yield lo, hi, np.multiply(self._raw[lo:hi], self._scale,
                                          out=buf[:hi - lo], dtype=_WORK_DTYPE)

    def row_norms2(self):
        """``sum_l U_jl^2`` per row, accumulated in float32 as ``einsum`` does."""
        out = np.empty(self.shape[0], dtype=_WORK_DTYPE)
        for lo, hi, strip in self._strips():
            out[lo:hi] = np.einsum("ij,ij->i", strip, strip)
        return out

    def matvec(self, v):
        """``U v`` in float32, a strip of rows at a time."""
        out = np.empty(self.shape[0], dtype=_WORK_DTYPE)
        for lo, hi, strip in self._strips():
            out[lo:hi] = strip @ v
        return out

    def dense(self):
        """The whole float32 factor (the eager neighbour scan's operand)."""
        if not self._int8:
            return self._raw
        U = np.ascontiguousarray(self._raw, dtype=_WORK_DTYPE)
        U *= self._scale
        return U


def _factor_rows(U):
    return U if isinstance(U, _FactorRows) else _FactorRows(U)


def _woodbury_factor(R, ridge, floor):
    """Return a row reader and residual diagonal, or ``None`` for the dense route."""
    if not _woodbury_eligible(R, ridge, floor):
        return None
    if not np.isfinite(R.scale) or R.scale <= 0.0:
        raise ValueError("LowRankLD scale must be a finite value > 0")
    U = _FactorRows(R.U, R.scale if R.is_int8 else 1.0)
    return U, np.asarray(R.residual_diag, dtype=_WORK_DTYPE)


def _woodbury_peak_bytes(k, r):
    """Upper bound on bytes one worker holds on the Woodbury route.

    Float32 ``U`` (4 k r; an LR8 factor is read in place unless the eager scan
    widens it); the r×r Gram as its Cholesky factor (8 r²), or with
    its inverse and a symmetric copy when GIL-free LAPACK is missing (24 r²);
    packed neighbour bits (k²/8); the neighbour tile plus one row chunk of
    ``S``, its gather, and a product. ``S`` is never held whole. Bits and the
    tile are built only when :class:`_LowrankNeighbors` falls back to the eager
    scan, and the budget still charges them.
    """
    from . import _lapack
    gram = 8 if _HAVE_LAPACK and _lapack.routines() is not None else 24
    tile = _NEIGHBOR_TILE_BYTES * 5 // 4 + 20 * _WOODBURY_CHUNK_ROWS * r
    return int(4 * k * r + gram * r * r + k * k // 8 + tile)


def _dentist_route_peak_bytes(R, k, ridge, floor):
    """Per-worker peak of whichever route :func:`_settle_block` will take."""
    if _woodbury_eligible(R, ridge, floor):
        return _woodbury_peak_bytes(k, R.U.shape[1])
    return _dentist_block_peak_bytes(k)


def _lowrank_neighbor_state(U, D, min_neighbor_r):
    """:func:`_neighbor_state` for ``U U^T + D`` without the k x k matrix.

    The float32 entries are rebuilt from ``U`` a strip of rows at a time, the
    upper triangle only and mirrored -- the same symmetry the dense route's
    ``U @ U.T`` (a SYRK) has. The adjacency is kept bit-packed along rows, so a
    deletion's column is one unpack: k^2 / 8 bytes, a thirty-second of the
    float32 block (17 MiB at k=12000).
    """
    U = _factor_rows(U).dense()
    k = U.shape[0]
    rows = max(8, (_NEIGHBOR_TILE_BYTES // (4 * k)) // 8 * 8)
    packed = np.zeros(((k + 7) // 8, k), dtype=np.uint8)
    count = np.zeros(k, dtype=np.int64)
    diag_ok = np.empty(k, dtype=bool)
    thr = min_neighbor_r
    for i0 in range(0, k, rows):
        i1 = min(k, i0 + rows)
        n = i1 - i0
        T = U[i0:i1] @ U[i0:].T
        diag = T[:, :n].diagonal() + D[i0:i1]
        diag_ok[i0:i1] = (np.abs(diag) - 1.0) >= thr
        B = (T >= thr) | (T <= -thr)
        del T
        Bd = np.triu(B[:, :n], 1)
        Bd |= Bd.T
        Bo = B[:, n:]
        count[i0:i1] += Bd.sum(axis=1) + Bo.sum(axis=1)
        count[i1:] += Bo.sum(axis=0)
        p0, p1 = i0 // 8, (i1 + 7) // 8
        packed[p0:p1, i0:i1] = np.packbits(Bd, axis=0, bitorder="little")
        if i1 < k:
            packed[p0:p1, i1:] = np.packbits(Bo, axis=0, bitorder="little")
            packed[i1 // 8:, i0:i1] = np.packbits(
                np.ascontiguousarray(Bo.T), axis=0, bitorder="little")
    return packed, count, diag_ok


#: Rows :class:`_LowrankNeighbors` may compute, per block variant, before it
#: builds :func:`_lowrank_neighbor_state` instead. One row (a k x r GEMV) cost
#: 1/250-1/290 of that eager scan at k = 1,500 and 4,370 (r = 600, 1,567), so
#: k / 32 rows bound the lazy worst case to about half an eager scan on top of
#: it. A pass normally asks for its drop and at most a few isolated
#: candidates.
_LAZY_NEIGHBOR_ROWS_PER_VARIANT = 1.0 / 32.0


class _LowrankNeighbors:
    """:func:`_lowrank_neighbor_state`'s answers, for the variants asked about.

    A pass consults the neighbour test only for the variant it would drop, so
    the ``k^2 r`` scan is waste on a clean block and nearly so on a dirty one.
    Here a candidate ``g`` gets its row ``U U[g]`` (``k r``) when first asked.

    The eager scan rounds each ``(U U^T)_gj`` in a strip GEMM (or SYRK) whose
    accumulation order a GEMV need not share, so a row decides only where no
    float32 rounding can: an entry farther from the cut than twice the forward
    error bound ``gamma_r sum_l |U_gl U_jl| <= gamma_r ||U_g|| ||U_j||``, and
    the diagonal term likewise. A decision that hinges on an entry inside that
    band, or a row count past :data:`_LAZY_NEIGHBOR_ROWS_PER_VARIANT`, builds
    the eager state once (drops so far applied) and answers from it
    thereafter. Every answer is therefore the eager scan's.

    Partners only ever die, so a variant found without one keeps that answer.
    """

    def __init__(self, U, D, min_neighbor_r):
        U = _factor_rows(U)
        k, r = U.shape
        self._U, self._D, self._thr, self._k = U, D, min_neighbor_r, k
        self._dropped = []
        self._isolated = np.zeros(k, dtype=bool)
        self._count = self._diag_ok = self._packed = None
        self._rows_left = max(8, int(k * _LAZY_NEIGHBOR_ROWS_PER_VARIANT))
        # The eager comparisons run in float32 against a Python float cut and
        # in float64 against a NumPy one; bracket both.
        cuts = (float(np.float32(min_neighbor_r)), float(min_neighbor_r))
        self._lo, self._hi = min(cuts), max(cuts)
        u = float(np.finfo(np.float32).eps) / 2.0
        ru = (r + 1) * u
        # Upper bounds on ||U_j||, from a float32 sum of squares whose own
        # relative error is at most gamma_r.
        norm2 = U.row_norms2().astype(np.float64)
        gamma = ru / (1.0 - ru) if ru < 0.5 else np.inf
        self._norm = np.sqrt(norm2 / (1.0 - gamma)) * (1.0 + 1e-12)
        # Two roundings apart, with slack for the float64 arithmetic of the
        # comparison itself and an absolute term for flushed subnormals.
        self._rel = 2.0 * gamma * (1.0 + 1e-3)
        self._abs = 4.0 * (r + 1) * float(np.finfo(np.float32).tiny)
        self._u = u
        if not (np.isfinite(self._rel) and np.isfinite(self._norm).all()):
            self._rows_left = 0

    def _eager(self):
        self._packed, self._count, self._diag_ok = _lowrank_neighbor_state(
            self._U, self._D, self._thr)
        for g in self._dropped:
            self._count -= np.unpackbits(self._packed[:, g], count=self._k,
                                         bitorder="little")

    def drop(self, g):
        """Record that ``g`` was removed."""
        self._dropped.append(g)
        if self._count is not None:
            self._count -= np.unpackbits(self._packed[:, g], count=self._k,
                                         bitorder="little")

    def has_partner(self, g, alive):
        """The eager ``(nbr_count[g] > 0) | diag_ok[g]`` for survivors ``alive``."""
        if self._count is None and not self._isolated[g]:
            decided = self._row_decides(g, alive)
            if decided is None:
                self._eager()
            elif not decided:
                self._isolated[g] = True
            else:
                return True
        if self._count is None:
            return False
        return bool(self._count[g] > 0 or self._diag_ok[g])

    def _row_decides(self, g, alive):
        """True/False where the row alone is certain, else ``None``."""
        if self._rows_left <= 0:
            return None
        self._rows_left -= 1
        row = self._U.matvec(self._U.row(g))
        if not np.isfinite(row).all():
            return None
        lo, hi, rel = self._lo, self._hi, self._rel
        # Diagonal: the eager (|fl(T_gg + D_g)| - 1) >= cut, in float32.
        val = abs(float(row[g]) + float(self._D[g]))
        band = (rel * self._norm[g] ** 2 + 4.0 * self._u * (val + 1.0)
                + 1e-12 * (1.0 + val) + self._abs)
        if val - 1.0 - band >= hi:
            return True
        maybe = val - 1.0 + band >= lo
        a = np.abs(row).astype(np.float64)
        band = rel * self._norm[g] * self._norm + 1e-12 * (1.0 + a) + self._abs
        sure = (a - band >= hi) & alive
        sure[g] = False
        if sure.any():
            return True
        near = (a + band >= lo) & alive
        near[g] = False
        return None if maybe or near.any() else False


def _cholesky_in_place(binding, C):
    """Factor ``C = L L^T`` in place (lower triangle); False if not SPD.

    A failure may leave ``C`` partly overwritten.
    """
    return binding.potrf_lower(C) == 0


class _WoodburyPrecision:
    """``t = Omega z`` and, on request, ``diag(Omega)`` of ``(U U^T + D + c I)^-1``.

    Kept over the block's original indexing; a deletion applies the same
    rank-one Schur complement :func:`_delete_from_precision` applies to the
    dense inverse, to ``t`` and to the diagonal entries computed so far, with
    the pivot column taken from Woodbury and earlier deletions' columns.
    float64 throughout: the work is O(k r^2), not O(k^3), so the doubled width
    costs little and keeps the ``1 - s_i^T C^-1 s_i`` cancellation in
    ``diag(Omega)`` harmless.

    With ``A = D + c I``, ``S = A^{-1/2} U`` and ``C = I + S^T S``, ``Omega =
    A^-1 - A^{-1/2} S C^-1 S^T A^{-1/2}``. ``S`` is rebuilt from ``U`` one row
    chunk at a time and never held whole. ``C`` is accumulated by rank-k
    updates and kept as its Cholesky factor, through the GIL-free bindings of
    :mod:`ldpred3._lapack`, so pooled blocks factor concurrently; SciPy's own
    wrappers would serialise them. An entry ``diag(Omega)_i = (1 - s_i^T C^-1
    s_i) / a_i`` then costs one r x r triangular solve, so :meth:`diag`
    computes only the rows it is asked about. Without the bindings, with
    ``cholesky=False``, or where the factorisation fails, ``C`` is inverted by
    NumPy's LU as before.

    ``rdiag`` is ``(U U^T + A)_jj``. ``Omega_jj >= 1 / rdiag_j`` for any
    positive-definite matrix, so ``t_j^2 rdiag_j`` bounds the statistic
    ``t_j^2 / Omega_jj`` from above. ``prune`` says the computed diagonal is
    accurate enough for a caller to skip the entries that bound clears: the
    error of ``s_i^T C^-1 s_i`` is about ``eps kappa(C)``, with ``kappa(C) <= 1
    + trace(S^T S)``, and ``1 / (1 - q_i) <= rdiag_i / a_i``.
    """

    def __init__(self, U, D, ridge, z, rows, cholesky=False):
        U = _factor_rows(U)
        self.k = U.shape[0]
        self._U, self._D, self._ridge, self._z = U, D, ridge, z
        self._cholesky = cholesky
        self._buf32 = self._buf64 = None
        self._factor(rows)

    def _load(self, local):
        """``S[local]`` (positions into the factored rows) in reused scratch."""
        idx = self._rows[local]
        n = idx.size
        b32, b64 = self._buf32[:n], self._buf64[:n]
        self._U.take(idx, b32)
        b64[...] = b32
        b64 /= self._sq[local, None]
        return b64

    def _chunks(self):
        n = self._rows.size
        for lo in range(0, n, _WOODBURY_CHUNK_ROWS):
            yield slice(lo, min(n, lo + _WOODBURY_CHUNK_ROWS))

    def _gram(self, binding, zs):
        """``C = I + S^T S`` (lower triangle on the binding route), ``S^T zs``
        and the row norms ``||s_i||^2``."""
        r = self._U.shape[1]
        C = np.zeros((r, r), order="F" if binding is not None else "C")
        y = np.zeros(r)
        s2 = np.empty(self._rows.size)
        for part in self._chunks():
            S = self._load(part)
            if binding is not None:
                binding.syrk_lower(S.T, C, beta=1.0)
            else:
                C += S.T @ S
            s2[part] = np.einsum("ij,ij->i", S, S)
            y += S.T @ zs[part]
        C.flat[::r + 1] += 1.0
        return C, y, s2

    def _factor(self, rows):
        from . import _lapack
        a = self._D[rows].astype(np.float64) + self._ridge
        sq = np.sqrt(a)
        n, r = rows.size, self._U.shape[1]
        self._rows, self._sq, self._a = rows, sq, a
        chunk = max(1, min(n, _WOODBURY_CHUNK_ROWS))
        if self._buf64 is None or self._buf64.shape[0] < chunk:
            self._buf32 = np.empty((chunk, r), dtype=self._U.dtype)
            self._buf64 = np.empty((chunk, r))
        binding = _lapack.routines() if _HAVE_LAPACK else None
        zs = self._z[rows] / sq
        C, y, s2 = self._gram(binding, zs)
        self._binding, self._L, self._G = binding, None, None
        # Same inverse routing as the dense route (see _prefer_cholesky). C
        # is >= I, so the SPD route only declines on non-finite input.
        if self._cholesky and binding is not None:
            if _cholesky_in_place(binding, C):
                self._L = C
            else:
                C, y, s2 = self._gram(binding, zs)
        if self._L is None:
            if binding is not None:
                C = np.tril(C) + np.tril(C, -1).T
            self._G = np.linalg.inv(C)
        w = self._solve(y)
        Sw = np.empty(n)
        for part in self._chunks():
            Sw[part] = self._load(part) @ w
        self.t = np.full(self.k, np.nan)
        self.t[rows] = (zs - Sw) / sq
        self.rdiag = np.full(self.k, np.nan)
        self.rdiag[rows] = a * (1.0 + s2)
        err = (8.0 * np.sqrt(max(r, 1)) * np.finfo(float).eps
               * (1.0 + float(s2.sum())) * (1.0 + float(s2.max(initial=0.0))))
        self.prune = bool(err <= 1e-4)
        # Every diagonal entry is at most 1/a_i, and deletions only lower them.
        self._scale = max(1.0, float(np.max(1.0 / a, initial=0.0)))
        self._dg = np.full(self.k, np.nan)
        self._known = np.zeros(self.k, dtype=bool)
        self._where = np.full(self.k, -1, dtype=np.int64)
        self._where[rows] = np.arange(n)
        self._cols = []                     # (column, pivot) of each deletion

    def _solve(self, b):
        """``C^-1 b`` for a vector ``b``."""
        if self._L is None:
            return self._G @ b
        x = np.array(b, dtype=np.float64)
        if self._binding.potrs_lower(self._L, x) != 0:
            raise np.linalg.LinAlgError("Cholesky solve failed")
        return x

    def _q(self, local):
        """``s_i^T C^-1 s_i`` for factored positions ``local``."""
        out = np.empty(local.size)
        for lo in range(0, local.size, _WOODBURY_CHUNK_ROWS):
            part = local[lo:lo + _WOODBURY_CHUNK_ROWS]
            S = self._load(part)
            if self._L is None:
                out[lo:lo + part.size] = np.einsum("ij,ij->i", S @ self._G, S)
            else:
                self._binding.trsm_lower(self._L, S.T)   # rows -> (L^-1 s_i)^T
                out[lo:lo + part.size] = np.einsum("ij,ij->i", S, S)
        return out

    def diag(self, idx):
        """``diag(Omega)`` at original indices ``idx`` (NaN off the factor)."""
        idx = np.asarray(idx, dtype=np.int64)
        local = self._where[idx]
        need = ~self._known[idx] & (local >= 0)
        if need.any():
            gi, li = idx[need], local[need]
            v = (1.0 - self._q(li)) / self._a[li]
            # The updates each earlier deletion applied to known entries.
            for w, p in self._cols:
                v -= w[gi] * w[gi] / p
            self._dg[gi] = v
            self._known[gi] = True
        return self._dg[idx]

    @property
    def dg(self):
        """The whole of ``diag(Omega)``, computing every missing entry."""
        return self.diag(np.arange(self.k))

    def delete(self, g, alive):
        """Remove variant ``g``; ``alive`` is the survivor mask afterwards."""
        i = self._where[g]
        n = self._rows.size
        s = self._load(np.array([i]))[0].copy()
        y = self._solve(s)
        Sy = np.empty(n)
        for part in self._chunks():
            Sy[part] = self._load(part) @ y
        col = np.zeros(self.k)
        e = np.zeros(n)
        e[i] = 1.0
        col[self._rows] = (e - Sy) / (self._sq * self._sq[i])
        for w, p in self._cols:
            col -= w * (w[g] / p)
        pivot = col[g]
        if not np.isfinite(pivot) or pivot <= 64.0 * np.finfo(float).eps * self._scale:
            # The dense route's fallback, a fresh factorisation of survivors.
            self._factor(np.flatnonzero(alive))
            return
        self.t -= col * (self.t[g] / pivot)
        self._dg -= col * col / pivot
        self._cols.append((col, pivot))


def _settle_lowrank_block(U, D, idx, *, z, thr, ridge, max_pass, min_block,
                          min_neighbor_r, cholesky=False):
    """:func:`_settle_block`'s schedule on the Woodbury precision.

    Match the dense route's largest residual among variants with a live
    neighbour. A protected lead stops the block; protection is never a reason
    to select its neighbour instead. Ties follow position order, and a testable
    NaN ends the block. Lazy neighbour tests avoid materializing the LD matrix.

    Only variants whose statistic could pass the cut get their exact
    ``diag(Omega)`` entry: ``t_j^2 (R + c I)_jj`` bounds the statistic (see
    :class:`_WoodburyPrecision`), and a variant it holds below the cut can be
    neither a drop nor a NaN, so it enters the pass as ``-inf``. On real
    HapMap3+ height blocks the bound left 17-42% of variants open.
    """
    zk = np.asarray(z, dtype=_WORK_DTYPE)[idx]
    z64 = zk.astype(np.float64)
    return _settle_on_precision(
        idx, zk, _LowrankNeighbors(U, D, min_neighbor_r),
        lambda positions: _WoodburyPrecision(U, D, ridge, z64, positions, cholesky),
        thr=thr, max_pass=max_pass, min_block=min_block)


def _settle_on_precision(idx, zk, nbrs, precision, *, thr, max_pass, min_block):
    """The removal schedule over a low-rank block's factored precision.

    ``precision(positions)`` builds the block's precision object on first use
    (``t``, ``prune``, ``rdiag``, ``diag``, ``delete``) and ``nbrs`` answers
    the neighbour test (``has_partner``, ``drop``).
    """
    k = idx.size
    alive = np.ones(k, dtype=bool)
    positions = np.arange(k)
    prec = None
    block_pass = 0
    dropped = []
    capped = False
    for _ in range(max_pass):
        block_pass += 1
        if positions.size < min_block:
            break
        if prec is None:
            prec = precision(positions)
        t = prec.t[positions]
        tt = t * t
        if prec.prune:
            # NaN bounds stay open, so a NaN statistic is still seen below.
            bound = tt * prec.rdiag[positions] * (1.0 + _WOODBURY_BOUND_SLACK)
            open_ = np.flatnonzero(~(bound <= thr))
        else:
            open_ = np.arange(positions.size)
        stat = np.full(positions.size, -np.inf)
        stat[open_] = tt[open_] / np.maximum(prec.diag(positions[open_]), 1e-12)
        private = np.abs(t) <= DEFAULT_PRIVATE_Z_RATIO * np.abs(zk[positions])
        testable = np.ones(positions.size, dtype=bool)
        if any(nbrs.has_partner(int(positions[j]), alive)
               for j in np.flatnonzero(testable & np.isnan(stat))):
            break
        cand = np.flatnonzero(testable & (stat > thr))
        order = cand[np.argsort(-stat[cand], kind="stable")]
        j = next((int(c) for c in order
                  if nbrs.has_partner(int(positions[c]), alive)), None)
        if j is None:
            break
        if private[j]:
            # Do not hide the largest residual and then blame its neighbours.
            # A protected lead signal makes this pass ambiguous: abstain.
            break
        g = int(positions[j])
        dropped.append(idx[g])
        nbrs.drop(g)
        alive[g] = False
        positions = np.flatnonzero(alive)
        prec.delete(g, alive)
        # Still dropping on the last allowed pass: the block was never
        # verified clean, unlike one whose clean check lands on that pass.
        capped = block_pass >= max_pass
    return dropped, block_pass, capped

def _settle_block(block, *, z, thr, ridge, max_pass, min_block, min_neighbor_r,
                  cholesky=False, eigenvalue_floor=DEFAULT_EIGENVALUE_FLOOR):
    """Run one block's one-at-a-time removal schedule to settlement.

    Returns ``(dropped, n_pass, capped)``, where ``dropped`` holds the
    **global** indices this block removes and ``capped`` marks a block still
    dropping variants when the pass budget ran out. Blocks tile disjoint variant ranges and share
    no state, so this is the unit of parallelism; returning the drops instead
    of writing a shared mask keeps the serial and pooled paths identical by
    construction rather than by argument.

    The block is densified here, not by the caller, so a worker holds its dense
    copy only while it is running. A low-rank block accepted by the Woodbury
    solver stays in factor form.
    """
    Rcompact, idx = block
    operands = _woodbury_factor(Rcompact, ridge, eigenvalue_floor)
    if operands is not None:
        return _settle_lowrank_block(
            *operands, idx, z=z, thr=thr, ridge=ridge, max_pass=max_pass,
            min_block=min_block, min_neighbor_r=min_neighbor_r,
            cholesky=cholesky)
    # The screen's float32 working precision, not dense_ld's float64 default.
    Rk = dense_ld(Rcompact, dtype=_WORK_DTYPE)
    # One shift for the whole block's schedule, not one per pass: deleting a
    # variant can only raise the smallest eigenvalue (Cauchy interlacing), so a
    # shift that clears the floor for the block clears it for every submatrix
    # the schedule visits.
    # An int8 image is indefinite (see DEFAULT_EIGENVALUE_FLOOR), so the
    # Cholesky shortcut would only add a failed factorisation.
    d8 = isinstance(Rcompact, np.ndarray) and Rcompact.dtype == np.int8
    ridge = _floored_ridge(Rk, ridge, eigenvalue_floor, try_cholesky=not d8)
    positions = np.arange(idx.size)
    zk = np.asarray(z, dtype=_WORK_DTYPE)[idx]
    nbr, nbr_count, diag_ok = _neighbor_state(Rk, min_neighbor_r)
    omega = None
    pending_delete = None
    block_pass = 0
    dropped = []
    capped = False
    for _ in range(max_pass):
        block_pass += 1
        if positions.size < min_block:
            break
        # A variant is testable only if it has a neighbour in LD; otherwise its
        # residual is just its own z and any strong hit looks "wrong".
        has_nbr = _has_neighbor(Rk, positions, nbr_count, diag_ok,
                                min_neighbor_r)
        if not has_nbr.any():
            break
        if omega is None:
            omega = _regularized_inverse(Rk, ridge, cholesky)
        elif pending_delete is not None:
            omega = _delete_from_precision(omega, pending_delete, Rk, ridge,
                                          cholesky)
            pending_delete = None
        t = omega @ zk
        stat = t * t / np.maximum(np.diag(omega), 1e-12)
        # A private effect consistent with R has |(Ω z)_j| ≈ |z_j|. Do not
        # treat that as a neighbour disagreement.
        private = np.abs(t) <= DEFAULT_PRIVATE_Z_RATIO * np.abs(zk)
        stat = np.where(has_nbr, stat, -np.inf)
        j = int(np.argmax(stat))
        if stat[j] > thr and not private[j]:
            # Drop only the single worst variant in this block; its LD
            # neighbours are re-tested (on the survivors) next pass.
            dropped.append(idx[positions[j]])
            if nbr_count is not None:
                # One variant fewer to corroborate everyone it tagged.
                nbr_count -= nbr[:, positions[j]]
            take = np.arange(positions.size) != j
            Rk = Rk[np.ix_(take, take)]
            zk = zk[take]
            positions = positions[take]
            pending_delete = j
            capped = block_pass >= max_pass
        else:
            break
    return dropped, block_pass, capped


def dentist_outlier_mask(blocks, z, *, p_cutoff=5e-8, ridge=0.01, n_iter=20,
                         min_block=3, min_neighbor_r=0.1, ncores=1,
                         eigenvalue_floor=DEFAULT_EIGENVALUE_FLOOR):
    """DENTIST-style LD-consistency outlier filter (Chen et al., 2021).

    With ``Omega = (R + ridge I)^-1``, test
    ``T_j = (Omega z)_j^2 / Omega_jj`` per block against a nominal chi²_1
    cutoff, dropping only the worst variant per pass. ``T_j`` is a squared
    leave-one-out residual, not a calibrated association test. Method and
    numerics: docs/qc.md.

    A candidate needs a surviving neighbour with ``|r| >= min_neighbor_r``;
    a large z with ``|(Omega z)_j| <= 2 |z_j|`` counts as a private effect
    consistent with ``R``, not an outlier. Even so, a genuine poorly tagged
    signal can be removed: keep this stringent filter optional.

    Parameters
    ----------
    blocks : list of (R, idx)
        Per-block LD and positions in ``z``.
    z : array_like (m,)
        Marginal z-scores.
    p_cutoff : float, default 5e-8
        Two-sided chi-square threshold.
    ridge : float, default 0.01
        Ridge before inversion, raised per block where the floor requires it.
    eigenvalue_floor : float, default 0.01
        Smallest eigenvalue the precision form may invert (0 disables).
    n_iter : int, default 20
        Maximum single-removal passes per block.
    min_block : int, default 3
        Skip blocks with fewer surviving variants.
    min_neighbor_r : float, default 0.1
        Minimum absolute correlation to a surviving neighbour.
    ncores : int, default 1
        Concurrent blocks, memory-capped (``LDPRED3_MEMORY_BYTES``,
        ``LDPRED3_DENTIST_MEMORY_FRACTION``).

    Returns
    -------
    keep : ndarray of bool (m,)
    log : dict
    """
    from statistics import NormalDist
    thr = NormalDist().inv_cdf(1.0 - p_cutoff / 2.0) ** 2      # chi^2_1 cutoff
    z = np.asarray(z, dtype=float)
    m = z.shape[0]
    keep = np.ones(m, dtype=bool)
    # Keep the compact blocks and densify one at a time. Holding every block
    # dense up front (float64, and full k x k for LowRankLD) is this package's
    # worst peak-memory offender -- ~16 GB at genome scale -- against its own
    # memory discipline.
    cblocks = [(R, np.asarray(idx)) for R, idx in blocks]

    # Blocks tile disjoint variant ranges, so their one-removal schedules are
    # independent. Process each block to settlement while its one dense copy is
    # live. After the first inverse, deleting one variant updates the precision
    # by a rank-one Schur complement (O(k^2)); a residual probe falls back to a
    # fresh inverse only if the update is numerically unreliable.
    max_pass = _integer_at_least("n_iter", n_iter, 1)
    settle = functools.partial(
        _settle_block, z=z, thr=thr, ridge=ridge, max_pass=max_pass,
        min_block=min_block, min_neighbor_r=min_neighbor_r,
        eigenvalue_floor=eigenvalue_floor)

    # Pool LAPACK calls only over confirmed single-thread, reentrant BLAS.
    # Environment variables alone cannot certify OpenMP-layer OpenBLAS.
    ncores = _integer_at_least("ncores", ncores, 1)
    requested = ncores
    pooled = _pool_is_worthwhile(ncores, len(cblocks))
    limits = {}
    if len(cblocks) < ncores:
        limits["block_count"] = len(cblocks)
    if ncores > 1 and len(cblocks) > 1 and not pooled:
        from .ld import _blas_pool_refusal
        limits["blas_safety"] = _blas_pool_refusal(True, honours_pinned=False)[0]
    ncores = min(ncores, len(cblocks)) if pooled else 1
    # Size the pool against the *largest* block, not the median one: a reference
    # panel's block sizes are long-tailed (the bigsnpr HapMap3 panel has median
    # 937 but max 12,169, whose float32 matrix is 0.55 GiB and 2.9 GiB at the
    # 5.2x measured peak), and the pool
    # multiplies whichever blocks happen to be in flight together.
    mem_reason = None
    if cblocks:
        budgeted = ncores
        ncores, mem_reason = _dentist_worker_budget(
            max(int(idx.size) for _, idx in cblocks), ncores,
            per_block=max(_dentist_route_peak_bytes(R, int(idx.size), ridge,
                                                    eigenvalue_floor)
                          for R, idx in cblocks))
        if mem_reason is not None:
            limits["memory"] = mem_reason
            warnings.warn(
                f"{mem_reason}; DENTIST reduced ncores from {budgeted} to "
                f"{ncores}. Set LDPRED3_DENTIST_MEMORY_FRACTION to change the "
                f"budget (0 disables this guard).", RuntimeWarning,
                stacklevel=2)
    pooled = ncores > 1
    # Worker counts and memory guards must not change a threshold decision.
    settle = functools.partial(settle, cholesky=_prefer_cholesky())
    if pooled:
        from concurrent.futures import ThreadPoolExecutor
        # Each task densifies its own block only once it starts running, so at
        # most ``ncores`` dense copies are live -- the one-at-a-time peak times
        # ncores, not the whole-genome peak. Results are per-block drop lists,
        # so nothing large is buffered ahead of the consumer.
        with ThreadPoolExecutor(max_workers=ncores) as executor:
            results = list(executor.map(settle, cblocks))
    else:
        results = [settle(cb) for cb in cblocks]

    n_pass = 1
    n_capped = 0
    for dropped, block_pass, capped in results:
        if dropped:
            keep[dropped] = False
        n_pass = max(n_pass, block_pass)
        n_capped += bool(capped)
    if n_capped:
        warnings.warn(
            f"DENTIST reached the n_iter={max_pass} pass cap in {n_capped} "
            "block(s) while still dropping variants; LD outliers may "
            "remain. Raise n_iter if the screen must settle.",
            RuntimeWarning, stacklevel=2)

    log = {"n_input": m, "n_drop_dentist": m - int(keep.sum()),
           "n_kept": int(keep.sum()), "n_pass": n_pass,
           "n_blocks_pass_capped": n_capped,
           "execution": {"ncores_requested": requested,
                         "ncores_used": ncores if cblocks else 0,
                         "limits": limits}}
    if mem_reason is not None:                 # only when the guard actually acted
        log["memory_guard"] = mem_reason
        log["ncores_used"] = ncores
    return keep, log


# ---------------------------------------------------------------------------
# DENTIST, second schedule: overlapping split-half windows -- from allelign
#
# ``dentist_outlier_mask`` above is the single-removal schedule. The split-half
# schedule (random halves of each window predict each other, several rounds,
# each flag confirmed by the full-window precision statistic) lives in
# :mod:`allelign.ldcheck`, with its constants, tiling, per-block random streams
# and reporting. ldpred3 keeps two things it alone knows: the gate that decides
# whether blocks may be screened concurrently on the loaded BLAS, and its
# GIL-releasing float32 eigensolver, which it hands to allelign so a pooled
# screen scales. Masks are those of the previous in-tree implementation.
# ---------------------------------------------------------------------------

from allelign import ldcheck as _allelign_ld
from allelign.ldcheck import (                                    # noqa: F401
    DEFAULT_DROP_FRACTION_WARN,
    DEFAULT_LOO_RIDGE,
    DEFAULT_ROUNDS,
    DEFAULT_SPLIT_HALF_EIGENVALUE_FLOOR,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    _SplitHalfWindows,
    _precision_apply,
    _split_half_tiles,
    _window_ld,
)

#: Spectral floor of the confirmation window: the repair
#: :func:`dentist_outlier_mask` applies, by identity.
DEFAULT_LOO_EIGENVALUE_FLOOR = DEFAULT_EIGENVALUE_FLOOR


def _screen_eigh(a):
    """Every eigenpair of a symmetric screen window, ascending.

    Float32 goes through ``ld_repr._full_eigh_f32`` (``ssyevd``, scipy's bytes,
    GIL-releasing once the self-check has passed) so serial and pooled screens
    match. Other dtypes use ``np.linalg.eigh``.
    """
    if a.dtype == _WORK_DTYPE:
        from . import ld_repr
        if ld_repr._HAVE_SCIPY:
            return ld_repr._full_eigh_f32(a)
    return np.linalg.eigh(a)


dentist_statistic = _allelign_ld.dentist_statistic


def _screen_ncores(ncores, n_blocks, warning_stacklevel):
    """The worker count the gate allows, warning when it refuses a request."""
    ncores = _integer_at_least("ncores", ncores, 1)
    if _pool_is_worthwhile(ncores, n_blocks):
        return ncores
    if ncores > 1 and n_blocks > 1:
        from .ld import _blas_pool_refusal
        reason, remedy = _blas_pool_refusal(True, honours_pinned=False)
        warnings.warn(
            f"screen ncores={ncores} requested but the screen is running "
            f"serial: {reason}. {remedy} LDPRED3_POOL_OVER_BLAS opts into "
            "a pooled LD *build* only, so on a BLAS this screen cannot "
            "confirm it runs serial by design; the fit's own chain pool is "
            "unaffected.", RuntimeWarning, stacklevel=warning_stacklevel)
    return 1


def _selected_block_count(blocks, selection):
    """Blocks that hold at least one selected variant (the screen's tasks)."""
    try:
        selection = np.asarray(selection, dtype=np.int64)
        count = 0
        for _block, idx in blocks:
            idx = np.asarray(idx)
            lo = np.searchsorted(selection, int(idx[0]), side="left")
            hi = np.searchsorted(selection, int(idx[-1]) + 1, side="left")
            count += int(hi > lo)
        return count
    except Exception:                    # malformed input: allelign reports it
        return len(blocks)


def _ld_consistency_screen_selected(
        blocks, selection, z, *, rounds=DEFAULT_ROUNDS, window=DEFAULT_WINDOW,
        threshold=DEFAULT_THRESHOLD,
        eigenvalue_floor=DEFAULT_SPLIT_HALF_EIGENVALUE_FLOOR, seed=0, ncores=1,
        verbose=False, progress=None,
        progress_label="LD consistency screen", stats_out=None):
    """Screen a sparse principal panel without materialising that panel.

    ``selection`` is strictly increasing in the full cache's index space and
    ``z`` is aligned to it. The output, seed streams, progress events and
    verbose counts match screening ``subset_ld_blocks(blocks, selection)``.
    """
    try:
        blocks = list(blocks)
    except TypeError:
        raise ValueError("blocks must be a sequence of (LD, index) pairs") from None
    ncores = _screen_ncores(ncores, _selected_block_count(blocks, selection), 3)
    return _allelign_ld.ld_consistency_screen_selected(
        blocks, selection, z, rounds=rounds, window=window,
        threshold=threshold, eigenvalue_floor=eigenvalue_floor, seed=seed,
        ncores=ncores, verbose=verbose, progress=progress,
        progress_label=progress_label, stats_out=stats_out,
        _eigh=_screen_eigh, _warning_stacklevel=3)


def ld_consistency_screen(
        blocks, z, *, rounds=DEFAULT_ROUNDS, window=DEFAULT_WINDOW,
        threshold=DEFAULT_THRESHOLD,
        eigenvalue_floor=DEFAULT_SPLIT_HALF_EIGENVALUE_FLOOR, seed=0, ncores=1,
        verbose=False, progress=None, progress_label="LD consistency screen"):
    """DENTIST-inspired keep-mask over the variants ``blocks`` spans.

    The split-half schedule of :func:`allelign.ld_consistency_screen`, run on
    ldpred3's float32 eigensolver. ``blocks`` are the ``(R, idx)`` pairs you
    fit with (D8, D32 or low-rank); ``z`` is ``(m,)`` or ``(m, n_traits)``,
    each column screened on its own schedule. ``ncores`` screens blocks
    concurrently only when BLAS is pinned to one thread and known reentrant
    (``threadpoolctl``, or Apple Accelerate); otherwise it runs serial with a
    warning. Untested variants (live set below 4) are kept;
    high drop rates and large untested fractions emit RuntimeWarning.
    """
    try:
        blocks = list(blocks)
    except TypeError:
        raise ValueError("blocks must be a sequence of (LD, index) pairs") from None
    ncores = _screen_ncores(ncores, len(blocks), 3)
    return _allelign_ld.ld_consistency_screen(
        blocks, z, rounds=rounds, window=window, threshold=threshold,
        eigenvalue_floor=eigenvalue_floor, seed=seed, ncores=ncores,
        verbose=verbose, progress=progress, progress_label=progress_label,
        _eigh=_screen_eigh, _warning_stacklevel=3)


# ---------------------------------------------------------------------------
# File-level and reference checks -- from allelign
# ---------------------------------------------------------------------------

from allelign import qc as _allelign_qc
from allelign.qc import (                                         # noqa: F401
    af_concordance_mask,
    genomic_control_factor,
    gwas_af_on_counted_allele,
    implied_sample_size,
    impute_n_eff,
    should_impute_n,
)


def _frequency_diagnostics(af, ref, se, n, chrom, keep, log):
    """Describe matched frequencies and relative precision before SD QC.

    Both calculations use the original matches. In particular a difference
    in frequency must not exclude itself from the divergence estimate.
    """
    from .panel_qc import _autosome_mask

    if log["mirrored"] or not log["applied"]:
        return {"skipped": "check allele orientation and reference ancestry"}
    valid = _autosome_mask(chrom) & (af >= 0) & (af <= 1) & (ref >= 0) & (ref <= 1)
    p, q = af[valid], ref[valid]
    denominator = float(np.sum(p * (1 - q) + q * (1 - p)))
    log["n_fst"] = int(p.size)
    log["fst_proxy"] = (float(np.sum((p - q)**2) / denominator)
                        if denominator > 0 else None)
    del p, q

    smallest, largest = (n.min(), n.max()) if n.size else (0, 0)
    if smallest <= 0 or not np.isfinite(largest):
        return {"skipped": "requires one positive N"}
    if smallest != largest:
        return {"skipped": "requires a constant N"}
    valid &= (af > 0) & (af < 1) & np.isfinite(se) & (se > 0)
    retained = keep[valid]
    count = int(retained.sum())
    if not count:
        return {"skipped": "no testable autosomal variants after frequency QC"}
    errors = se[valid]
    # Standardised effects can have small SE jitter. Allow ±1% around
    # a common SE, independently of its units.
    if errors.min() >= (.99 / 1.01) * errors.max():
        return {"skipped": "constant SE may encode standardized effects"}
    # The study's own frequency belongs with its SE. Substituting reference
    # frequencies turns population differences into apparent N differences.
    # Anchor before AF exclusions, then count only rows surviving that check.
    anchor, cutoff = .90, .70
    freq = af[valid]
    # Check in chunks so a full-precision file usually needs only one.
    rounded = all(np.allclose(f, f.round(2), rtol=0, atol=1e-12)
                  and f.min() > .005 and f.max() < .995
                  for f in np.array_split(freq, 1 + freq.size // 65536))
    if rounded:
        # A reported MAF of .01 could be anywhere from .005 to .015.
        # Anchor at minimum plausible precision, test at maximum.
        maf = np.minimum(freq, 1 - freq)
        np.minimum(maf + .005, .5, out=freq)
        maf -= .005
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            relative, _ = impute_n_eff(errors, freq, 1.,
                                       anchor_quantile=anchor, anchor_bins=1)
            if rounded:
                # Clipping at 1 cannot affect a test below .70.
                relative *= (freq * (1 - freq)) / (maf * (1 - maf))
    except (ValueError, FloatingPointError):
        return {"skipped": "unusable SE or frequency scale"}
    low = int(np.count_nonzero(retained & (relative < cutoff)))
    fraction = low / count
    # Reporting heuristic only. A single unusual SE on a small panel
    # should not turn into a warning about the entire study.
    return dict(n_testable=count, n_low=low, fraction_low=fraction,
                anchor_quantile=anchor, low_ratio=cutoff,
                warned=count >= 100 and fraction >= .01)


def _checked_reasons(reasons, n):
    if reasons is None:
        return None
    reasons = np.asarray(reasons)
    if reasons.shape != (n,) or reasons.dtype != np.int8:
        raise ValueError(f"reasons must be an int8 array of length {n}")
    return reasons


def qc_sumstats(ss, *, min_n_ratio=0.7, min_n_anchor="median",
                min_maf=0.01, min_info=0.7,
                max_chisq=None, drop_duplicates=True, reasons=None):
    """Sumstats-only QC; see :func:`allelign.qc_sumstats`.

    ``reasons`` is a caller-allocated int8 array of ``len(ss)`` status codes
    (:mod:`ldpred3._qc_status`), stamped with the first filter rejecting each
    row. It is allelign's ``status=`` parameter renamed: pass ``reasons=``
    here, as ``status=`` raises ``TypeError``. Returns ``(keep_mask, log)``.
    """
    return _allelign_qc.qc_sumstats(
        ss, min_n_ratio=min_n_ratio, min_n_anchor=min_n_anchor,
        min_maf=min_maf, min_info=min_info, max_chisq=max_chisq,
        drop_duplicates=drop_duplicates,
        status=_checked_reasons(reasons, len(ss)))


def sd_consistency_mask(beta, se, n_eff, af_ref, *, info=None, chrom=None,
                        sd_ratio_bounds=(0.5, 2.0), min_sd_ref=0.05,
                        rule="ratio", min_sd_ss=0.1, sd_excess=0.1,
                        reasons=None):
    """SD-consistency check; see :func:`allelign.sd_consistency_mask`.

    Returns ``(keep, log, diag)``; ``reasons`` takes the per-row status codes.
    """
    return _allelign_qc.sd_consistency_mask(
        beta, se, n_eff, af_ref, info=info, chrom=chrom,
        sd_ratio_bounds=sd_ratio_bounds, min_sd_ref=min_sd_ref, rule=rule,
        min_sd_ss=min_sd_ss, sd_excess=sd_excess,
        status=_checked_reasons(reasons, np.asarray(beta).size))
