"""Dense, D8, low-rank, and LR8 LD representations and transformations.

Equation (15), the PPCA shift and LR8 rounding are in docs/algorithm.md
section 3. The eigensolver routes and the float32 LR8 policy are documented
here, on :func:`lowrank_ld` and :func:`lowrank_ld_from_factor`.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass

import numpy as np

from ._numba import HAVE_NUMBA, _jit, _jit_nogil

__all__ = ["block_diagonal_ld", "optimal_ld_blocks", "trusted_payload",
           "shrink_ld_blocks", "LowRankLD", "lowrank_ld",
           "lowrank_ld_from_factor", "dequantize_ld", "dense_ld",
           "lowrank_row_scales", "ld_matmul", "ld_crossproducts"]

try:                                    # optional: scipy is not a dependency
    from scipy.linalg import eigh as _scipy_eigh, eigvalsh as _scipy_eigvalsh
    # The gufunc self-check's reference: scipy itself, even where a caller
    # has substituted the solver behind ``_scipy_eigh``.
    _scipy_eigh_reference = _scipy_eigh
    _HAVE_SCIPY = True
except ImportError:                     # pragma: no cover - exercised by CI matrix
    _HAVE_SCIPY = False

try:  # private NumPy API: the LAPACK ``?syevd`` gufunc behind np.linalg.eigh
    from numpy.linalg import _umath_linalg as _np_umath_linalg
    _NP_EIGH_LO = getattr(_np_umath_linalg, "eigh_lo", None)
except ImportError:                     # pragma: no cover - NumPy layout change
    _NP_EIGH_LO = None

# Below this block size a full eigendecomposition is cheap enough that the
# two-pass subset route's extra factorisation is not worth its saved workspace.
_SUBSET_EIGH_MIN_SIZE = 1024

# Single-precision ``syevd`` remains faster through the measured coalescent
# range (k <= 1734) and below the float64 route's peak RSS. At k=2048 a
# deliberately low-rank block repays the values-only pass, so switch there and
# retain the subset route's bounded eigenvector output for larger blocks.
_LR8_F32_SUBSET_EIGH_MIN_SIZE = 2048

# Above this retained fraction of the block, the subset route's eigenvector
# stage (bisection plus inverse iteration, reorthogonalised) costs more than a
# full solve: at m=3000, r/m=0.3, single-threaded, it took 7.1 s against 6.2 s
# for full MRRR (float64) and 3.1 s against 2.6 s for full ssyevd (float32).
_SUBSET_EIGH_MAX_RANK_FRACTION = 1.0 / 3.0

# Below 128 variants scipy's single-precision driver has too little absolute
# work to justify a hardware-dependent crossover; the numpy float64 path
# avoids a many-small-block regression.
_LR8_F32_MIN_SIZE = 128

# A float32 eigensolve is unsafe when the retained/discarded split slices an
# unresolved eigenvalue cluster, or when the requested variance lies within a
# few float32 rounding units of a cumulative-mass boundary.  Those cases are
# rare on measured coalescent blocks but can otherwise rotate the retained
# subspace substantially while reporting the same rank.
_LR8_F32_GAP_ULPS = 32.0
_LR8_F32_CUTOFF_ULPS = 8.0

# Conservative empirical sketch crossover; retained fraction controls benefit.
# Below it the range finder also starts wide (half of ``m``): a short probe
# costs a whole discarded round (1.9x slower on an 818-column panel).
_AUTO_SKETCH_MIN_SIZE = 896
_AUTO_SKETCH_MAX_FRACTION = 0.30
_INITIAL_SKETCH_TARGET = 256

# Widening attempts allowed to a range-finder sketch that starts at
# ``_INITIAL_SKETCH_TARGET``. Extrapolation normally lands the second attempt on
# the retained rank, so this is a backstop for spectra the power-law fit cannot
# describe, not the expected number of rounds.
_MAX_SKETCH_ROUNDS = 8

# Bound construction's elementwise workspace, independently of the retained
# panel, Gram, factor and eigensolver workspace. At least two complete factor
# rows are required, even when those rows exceed this private work budget.
_LR_WORKSPACE_BYTES = 8 * 1024**2

#: Thread-local so one cache loader cannot relax validation in another thread.
_TRUSTED = threading.local()


def _trusted_payload_active():
    return getattr(_TRUSTED, "on", False)


@contextlib.contextmanager
def trusted_payload():
    """Skip factor scans only for package-written payloads with a residual.

    Cache loading performs explicit full validation by default. Structural
    shape, rank, dtype, and scale checks always run.
    """
    previous = _trusted_payload_active()
    _TRUSTED.on = True
    try:
        yield
    finally:
        _TRUSTED.on = previous


def _int8_row_sumsq_kernel(U, out):
    """Exact integer ``sum_j U[i, j]**2`` per row; see :func:`_row_sumsq`."""
    for i in range(U.shape[0]):
        row = U[i]
        acc = 0
        for j in range(row.shape[0]):
            v = np.int64(row[j])
            acc += v * v
        out[i] = acc


_int8_row_sumsq_jit = _jit_nogil(_int8_row_sumsq_kernel)

#: Whether the kernel really compiled (see :mod:`ldpred3._numba` on
#: ``NUMBA_DISABLE_JIT``); uncompiled, its byte loop is 100-200x slower than
#: the einsum, which is then kept.
_ROW_SUMSQ_COMPILED = bool(
    HAVE_NUMBA and getattr(_int8_row_sumsq_jit, "targetoptions", None))


def _row_sumsq(U):
    """Exact int8 row sum of squares; otherwise the float64 einsum.

    Each product is at most ``127**2`` and the row sum is an integer far below
    ``2**53``, so the int64 pass and ``einsum('ij,ij->i', dtype=float64)``
    agree in any order. Compiled C-contiguous int8 takes the int64 pass.
    """
    U = np.asarray(U)
    if (_ROW_SUMSQ_COMPILED and U.ndim == 2 and U.dtype == np.int8
            and U.flags.c_contiguous):
        out = np.empty(U.shape[0], dtype=np.float64)
        _int8_row_sumsq_jit(U, out)
        return out
    return np.einsum("ij,ij->i", U, U, dtype=np.float64)


def _validate_shrinkage_params(max_shrink, intensity, min_block):
    """Return normalized spectral-shrinkage controls or raise clearly."""
    try:
        max_shrink = float(max_shrink)
        intensity = float(intensity)
        min_value = float(min_block)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("shrinkage parameters must be finite numeric values") from None
    if not np.isfinite(max_shrink) or not 0.0 <= max_shrink <= 1.0:
        raise ValueError("max_shrink must be a finite value in [0, 1]")
    if not np.isfinite(intensity) or intensity < 0.0:
        raise ValueError("intensity must be a finite value >= 0")
    if (isinstance(min_block, (bool, np.bool_)) or not np.isfinite(min_value)
            or min_value != np.floor(min_value) or min_value < 1):
        raise ValueError("min_block must be an integer >= 1")
    return max_shrink, intensity, int(min_value)


def _identity_lowrank(m, quantize):
    """Smallest exact identity allowed by the ``LowRankLD`` rank contract."""
    # ``LowRankLD`` requires at least one factor column and a positive scale.
    # One zero column plus a unit residual satisfies both without pretending
    # that the ridge-created identity directions must be retained eigenmodes.
    dtype = np.int8 if quantize else np.float32
    return LowRankLD(
        np.zeros((m, 1), dtype=dtype), m, scale=1.0,
        residual_diag=np.ones(m, dtype=np.float32), construction="identity-v1")


def _ridge_lowrank(factor, ridge):
    """Apply ``(1-ridge) R + ridge I`` without expanding a compact block.

    If ``R = s^2 U U.T + diag(D)``, the result has factor scale
    ``s*sqrt(1-ridge)`` and diagonal residual ``(1-ridge)D + ridge``: exact for
    the represented ``R``, and O(k*r) rather than O(k^2).
    """
    if ridge <= 0.0:
        return factor
    m = factor.m
    if ridge == 1.0:
        return _identity_lowrank(m, factor.is_int8)
    keep = 1.0 - ridge
    residual = (
        keep * np.asarray(factor.residual_diag, dtype=np.float64) + ridge)
    if factor.is_int8:
        return LowRankLD(
            factor.U, m, scale=factor.scale * np.sqrt(keep),
            residual_diag=residual, construction=factor.construction)
    U = (np.asarray(factor.U, dtype=np.float32)
         * np.float32(np.sqrt(keep)))
    return LowRankLD(U, m, residual_diag=residual, construction=factor.construction)


def _ridge_block(block, alpha):
    """Shrink a represented correlation matrix without changing a caller's LD."""
    if not alpha:
        return block
    if isinstance(block, LowRankLD):
        return _ridge_lowrank(block, alpha)
    R = dense_ld(block, dtype=np.float64)
    if np.shares_memory(R, block):
        R = R.copy()
    R *= 1.0 - alpha
    R += 0.0  # preserve the original signed-zero convention
    np.fill_diagonal(R, 1.0)
    return R.astype(np.float32)


def _shrinkage_alpha(k, n_ref, max_shrink, intensity, min_block):
    """:func:`shrink_ld_blocks`' ``alpha`` for one block of ``k`` variants."""
    return min(max_shrink, intensity * k / n_ref) if k >= min_block else 0.0


def shrink_ld_blocks(blocks, n_ref, *, max_shrink=0.5, intensity=1.0, min_block=1):
    """Size-aware spectral shrinkage of per-block LD toward the identity.

    For block size ``k``, apply
    ``alpha=min(max_shrink, intensity*k/n_ref)`` and
    ``R <- (1-alpha)R + alpha I``. This regularizes finite-panel spectral noise
    increasingly with ``k/n_ref``. Low-rank blocks remain compact (exactly, via
    :func:`_ridge_lowrank`); a shrunk dense block, D8 included, is returned as
    D32 (float32) with its diagonal reset to 1. Blocks with ``alpha == 0``
    are returned unchanged in their own representation.

    Parameters
    ----------
    blocks : list of (ndarray or LowRankLD, idx)
        Per-block LD and positions.
    n_ref : int
        Number of individuals the reference LD was estimated from.
    max_shrink : float, default 0.5
        Cap on the per-block shrinkage intensity.
    intensity : float, default 1.0
        Scales the ``k / n_ref`` shrinkage (use < 1 to shrink more gently).
    min_block : int, default 1
        Blocks smaller than this are never shrunk.
    """
    max_shrink, intensity, min_block = _validate_shrinkage_params(
        max_shrink, intensity, min_block)
    try:
        n_value = float(n_ref)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("n_ref must be a positive integer") from None
    if (isinstance(n_ref, (bool, np.bool_)) or not np.isfinite(n_value)
            or n_value != np.floor(n_value) or n_value < 1):
        raise ValueError("n_ref must be a positive integer")
    n_ref = int(n_value)
    out = []
    for cb, idx in blocks:
        idx = np.asarray(idx)
        k = idx.shape[0]
        alpha = _shrinkage_alpha(k, n_ref, max_shrink, intensity, min_block)
        out.append((_ridge_block(cb, alpha), idx))
    return out


# One Boolean per factor entry. The iterator also bounds the scan of a
# strided factor without making a contiguous copy.
_FACTOR_FINITE_MASK_BYTES = 1 << 20


def _factor_isfinite(U):
    if U.size <= _FACTOR_FINITE_MASK_BYTES:
        return np.isfinite(U).all()
    chunks = np.nditer(U, flags=["external_loop", "buffered"],
                       buffersize=_FACTOR_FINITE_MASK_BYTES)
    return all(np.isfinite(chunk).all() for chunk in chunks)


@dataclass
class LowRankLD:
    """Represent ``R ~= scale² U@U.T + diag(residual_diag)`` in O(m rank).

    Invariant: ``scale² ||U_j||² + d_j = 1`` with ``d_j >= 0`` (checked to
    2e-5), so the represented matrix is PSD with a unit diagonal. ``U``
    includes the square roots of the retained eigenvalues, less the discarded
    mean for ``construction="ppca-v1"``; float factors have ``scale == 1`` and
    LR8 stores int8 ``U`` with one global ``scale``. The diagonal is carried
    by the residual, not by renormalising rows: construction
    (:func:`_finalize_lowrank`) only drops trailing modes, contracts the
    whole factor if its leading mode alone overshoots, or shrinks the few
    LR8 rows whose norm overshoots 1 (the VIPRS importer's trim floor also
    rescales rows still over unit norm), and a factor supplied here without
    ``residual_diag`` is contracted by one global factor if any row exceeds
    unit norm, preserving its relative geometry.
    """

    U: np.ndarray
    m: int
    scale: float = 1.0
    residual_diag: np.ndarray | None = None
    # Describes the source constructor, not the version that last saved it.
    # Unknown/custom factors and old caches must never acquire a PPCA stamp
    # merely by being resaved, subsetted, or dequantized.
    construction: str = "unknown"

    def __post_init__(self):
        if not isinstance(self.construction, str) or not self.construction:
            raise ValueError("LowRankLD construction must be a nonempty string")
        U = np.asarray(self.U)
        if (isinstance(self.m, (bool, np.bool_))
                or not isinstance(self.m, (int, np.integer)) or int(self.m) < 1):
            raise ValueError("LowRankLD m must be a positive integer")
        self.m = int(self.m)
        if U.ndim != 2 or U.shape[0] != self.m:
            raise ValueError(
                f"LowRankLD U must have shape (m, rank); got {U.shape}, m={self.m}")
        if not 1 <= U.shape[1] <= self.m:
            raise ValueError("LowRankLD rank must be between 1 and m")
        if U.dtype != np.int8 and not np.issubdtype(U.dtype, np.floating):
            raise TypeError("LowRankLD U must have float or int8 dtype")
        # Payload scans are skipped for a cache this package wrote: see
        # trusted_payload(). Only meaningful when residual_diag is supplied --
        # otherwise the reduction below is not a check, it is how the residual
        # is computed.
        scan = not (_trusted_payload_active() and self.residual_diag is not None)
        if not scan:
            pass
        elif U.dtype == np.int8:
            # A reduction, not an (m, r) bool temporary: this runs on every
            # LowRankLD construction, including every cache load.
            if U.size and U.min() == -128:
                raise ValueError(
                    "LowRankLD LR8 factor contains out-of-range -128 values")
        elif not _factor_isfinite(U):
            raise ValueError("LowRankLD U must contain only finite values")
        try:
            self.scale = float(self.scale)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("LowRankLD scale must be a finite value > 0") from None
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("LowRankLD scale must be a finite value > 0")
        if U.dtype != np.int8:
            if self.scale != 1.0:
                raise ValueError("float LowRankLD requires scale=1")
        norm2 = (None if not scan else
                 self.scale * self.scale * _row_sumsq(U))
        raw_residual = None
        residual_is_mmap = False
        if self.residual_diag is None:
            # A user-provided LR8 factor may round a row just above unit norm.
            # A single global contraction retains its relative geometry and
            # leaves a non-negative diagonal residual; per-row normalization
            # would change correlations by arbitrarily large factors.
            max_norm2 = float(norm2.max(initial=0.0))
            if max_norm2 > 1.0:
                if U.dtype == np.int8:
                    self.scale /= np.sqrt(max_norm2)
                else:
                    U = U * U.dtype.type(1.0 / np.sqrt(max_norm2))
                norm2 = self.scale * self.scale * _row_sumsq(U)
            residual = 1.0 - norm2
        else:
            raw_residual = np.asarray(self.residual_diag)
            residual_base = raw_residual
            while (residual_base is not None
                   and not isinstance(residual_base, np.memmap)):
                residual_base = getattr(residual_base, "base", None)
            residual_is_mmap = isinstance(residual_base, np.memmap)
            residual = np.asarray(self.residual_diag, dtype=np.float64)
            if residual.shape != (self.m,):
                raise ValueError("LowRankLD residual_diag must have shape (m,)")
            if not np.all(np.isfinite(residual)):
                raise ValueError(
                    "LowRankLD residual_diag must contain only finite values")
            if norm2 is not None and not np.allclose(norm2 + residual, 1.0,
                                                     rtol=2e-5, atol=2e-5):
                raise ValueError(
                    "LowRankLD factor and residual_diag must sum to unit diagonal")
        if np.any(residual < -2e-5):
            raise ValueError("LowRankLD residual_diag must be non-negative")
        if (residual_is_mmap
                and raw_residual.dtype == np.float32
                and raw_residual.flags.c_contiguous
                and not np.any(residual < 0.0)):
            # Preserve mmap-backed cache slices. Validation above deliberately
            # uses float64, but retaining the original float32 view avoids
            # materialising every low-rank residual during cache loading.
            residual = raw_residual
        else:
            residual = np.maximum(residual, 0.0)
        self.U = U
        self.residual_diag = np.ascontiguousarray(residual, dtype=np.float32)

    @property
    def is_int8(self):
        """True for LR8, an int8-quantized factor."""
        return np.asarray(self.U).dtype == np.int8

    @property
    def rank(self):
        """Number of retained modes (columns of ``U``)."""
        return int(self.U.shape[1])

    @property
    def density(self):
        """Stored entries (factor plus residual diagonal) per dense ``m*m`` entry."""
        return (self.U.size + self.residual_diag.size) / float(self.m * self.m)


#: int8 LD quantisation: correlations in [-1, 1] <-> [-127, 127]. Single
#: definition here -- ``_kernels`` binds it, never redefines it.
_Q8 = 127.0


def _scan_d8_row_spans(R):
    k = R.shape[0]
    spans = np.empty((k, 2), dtype=np.intp)
    skipped = 0
    for j in range(k):
        row = R[j]
        start, stop = 0, k
        # Eight zero int8 codes are one zero machine word. The scalar
        # loops below locate the exact endpoints, also for strided rows.
        if row.strides[0] == 1 and k >= 16:
            # An offset mmap or an odd-width previous row can leave this
            # row unaligned. Only reinterpret naturally aligned whole words.
            first = (8 - int(row.ctypes.data % 8)) % 8
            end = first + (k - first) // 8 * 8
            words = row[first:end].view(np.uint64)
            while start < first and start < j and row[start] == 0:
                start += 1
            if start == first:
                while start + 8 <= j and words[(start - first) // 8] == 0:
                    start += 8
            while stop > end and stop > j + 1 and row[stop - 1] == 0:
                stop -= 1
            if stop == end:
                while stop - 8 >= first and stop - 8 > j and words[(stop - first) // 8 - 1] == 0:
                    stop -= 8
        # A validated D8 diagonal is nonzero.
        while start < j and row[start] == 0:
            start += 1
        while stop > j + 1 and row[stop - 1] == 0:
            stop -= 1
        spans[j, 0] = start
        spans[j, 1] = stop
        skipped += start + k - stop
    return spans, skipped


_scan_d8_row_spans = _jit_nogil(_scan_d8_row_spans)
_D8_SPANS_MIN_K = 2048


def _d8_row_spans(R):
    """Store the nonzero span of each row when it saves enough updates."""
    k = R.shape[0]
    if (R.dtype != np.int8 or k < _D8_SPANS_MIN_K
            or not getattr(_scan_d8_row_spans, "targetoptions", None)):
        return None
    spans, skipped = _scan_d8_row_spans(R)
    # Small or nearly full blocks benefit more from the original straight loop.
    return spans if 4 * skipped >= k * k else None


def _dequantize_int8_f32(values, scale):
    out = np.ascontiguousarray(values, dtype=np.float32)
    out *= np.float32(scale)
    return out


def dequantize_ld(R):
    """Return float-scale LD while preserving low-rank structure.

    D8 divides by 127; LR8 folds in its global scale and retains the residual.
    Use :func:`dense_ld` only when full materialization is required.
    """
    if isinstance(R, LowRankLD):
        if not np.isfinite(R.scale) or R.scale <= 0.0:
            raise ValueError("LowRankLD scale must be a finite value > 0")
        if R.is_int8:
            U = _dequantize_int8_f32(R.U, R.scale)
            return LowRankLD(U, R.m, scale=1.0,
                             residual_diag=R.residual_diag, construction=R.construction)
        return R
    R = np.asarray(R)
    if R.dtype == np.int8:
        return _dequantize_int8_f32(R, 1.0 / _Q8)
    return R


def lowrank_row_scales(R):
    """Per-row dequantisation multipliers for a compact factor.

    Used by streaming kernels so an LR8 factor stays compact. The values repeat
    its global scale; diagonal correction lives in ``residual_diag`` and never
    rescales individual rows.
    """
    if not isinstance(R, LowRankLD):
        raise TypeError("R must be a LowRankLD")
    if not np.isfinite(R.scale) or R.scale <= 0.0:
        raise ValueError("LowRankLD scale must be a finite value > 0")
    return np.full(R.m, R.scale, dtype=np.float64)


def dense_ld(R, *, dtype=np.float64):
    """Return an LD representation as a dense correlation-scale matrix.

    This is the single materialisation boundary for consumers that genuinely
    need every entry. Dense int8 is divided by 127; LR8 is expanded as
    ``U @ U.T + diag(D)``; float inputs are only cast/contiguized. Compact
    consumers should use :func:`dequantize_ld` instead so ``LowRankLD`` remains
    low-rank.
    """
    R = dequantize_ld(R)
    if isinstance(R, LowRankLD):
        U = np.asarray(R.U, dtype=dtype)
        D = U @ U.T
        D[np.diag_indices_from(D)] += np.asarray(
            R.residual_diag, dtype=dtype)
        return np.ascontiguousarray(D, dtype=dtype)
    return np.ascontiguousarray(R, dtype=dtype)


_LD_PRODUCT_WORK_BYTES = 64 * 1024 ** 2


def _product_rows(work_bytes, fixed, per_row, m):
    if (isinstance(work_bytes, (bool, np.bool_))
            or not isinstance(work_bytes, (int, np.integer)) or work_bytes <= 0):
        raise ValueError("work_bytes must be a positive integer")
    if m == 0:
        return 1
    minimum = fixed + per_row
    if work_bytes < minimum:
        raise ValueError(f"work_bytes must be at least {minimum} for these dimensions")
    return min(m, 256, max(1, (int(work_bytes) - fixed) // max(1, per_row)))


def _product_inputs(R, V, dequantize_dtype):
    dtype = np.dtype(dequantize_dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dequantize_dtype must be float32 or float64")
    raw = np.asarray(R.U if isinstance(R, LowRankLD) else R)
    m = R.m if isinstance(R, LowRankLD) else raw.shape[0] if raw.ndim == 2 else -1
    if raw.ndim != 2 or (not isinstance(R, LowRankLD) and raw.shape != (m, m)):
        raise ValueError("LD must be square or a LowRankLD block")
    V = np.asarray(V, dtype=np.float64)
    if V.ndim not in (1, 2) or V.shape[0] != m:
        raise ValueError(f"V must have shape ({m},) or ({m}, n_columns)")
    scale = R.scale if isinstance(R, LowRankLD) else 1 / _Q8
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("LD scale must be finite and positive")
    return raw, V.reshape(m, 1) if V.ndim == 1 else V, dtype, scale, V.ndim == 1


def _decoded_product_rows(raw, start, stop, dtype, scale):
    rows = raw[start:stop]
    if raw.dtype == np.int8:
        rows = rows.astype(dtype)
        rows *= dtype.type(scale)
    return np.asarray(rows, dtype=np.float64)


def ld_crossproducts(R, V, *, work_bytes=_LD_PRODUCT_WORK_BYTES,
                     dequantize_dtype=np.float32):
    """Return ``V.T @ R @ V`` without full LD widening or back-projection.

    Accumulation is float64. Quantized LD is decoded in float32 by default,
    matching :func:`ld_matmul`; float64 explicitly preserves samplers' wider
    decoding convention. Chunking can change the final rounding of sums.

    ``work_bytes`` budgets explicit row buffers, projection buffers and the
    small product temporary. Caller inputs, float64 input normalization and
    the returned Gram are separate; native BLAS workspace and mapped resident
    pages are not an RSS guarantee. An insufficient one-row budget is rejected.
    """
    raw, V, dtype, scale, flat = _product_inputs(R, V, dequantize_dtype)
    m, n = V.shape
    lowrank = isinstance(R, LowRankLD)
    rank = raw.shape[1] if lowrank else 0
    fixed = 8 * (n * n + 2 * rank * n)
    batch = _product_rows(work_bytes, fixed, 16 * (raw.shape[1] + n), m)
    gram = np.zeros((n, n), dtype=np.float64)
    projection = np.zeros((rank, n)) if lowrank else None
    for start in range(0, m, batch):
        stop = start + batch
        rows = _decoded_product_rows(raw, start, stop, dtype, scale)
        if lowrank:
            projection += rows.T @ V[start:stop]
            weighted = V[start:stop] * np.asarray(R.residual_diag[start:stop])[:, None]
            gram += V[start:stop].T @ weighted
            del weighted
        else:
            product = rows @ V
            gram += V[start:stop].T @ product
            del product
        del rows
    if lowrank:
        gram += projection.T @ projection
    return float(gram[0, 0]) if flat else gram


def ld_matmul(R, V, *, work_bytes=_LD_PRODUCT_WORK_BYTES,
              dequantize_dtype=np.float32):
    """``R @ V`` for any LD-block representation, without materialising ``R``.

    The counterpart to :func:`dense_ld` for consumers that only need the *action*
    of the block: dense float / int8 blocks multiply directly, while a
    :class:`LowRankLD` block uses its factorisation,
    ``U @ (U.T @ V) + residual_diag[:, None] * V`` -- O(k·rank·t) instead of the
    O(k²·t) an expansion would cost.

    ``V`` is ``(k,)`` or ``(k, t)``; the result matches its shape and is
    ``float64`` so the quadratic forms built from it (``V.T @ R @ V``) do not
    inherit a compact block's float32 or int8 storage precision.

    ``work_bytes`` and ``dequantize_dtype`` have the same explicit-buffer and
    decoding contracts as :func:`ld_crossproducts`. The returned ``k x t``
    array is additional to the scratch budget. Use that function when only
    the small Gram is required.
    """
    raw, V2, dtype, scale, flat = _product_inputs(R, V, dequantize_dtype)
    k, n = V2.shape
    lowrank = isinstance(R, LowRankLD)
    rank = raw.shape[1] if lowrank else 0
    batch = _product_rows(work_bytes, 16 * rank * n,
                          16 * (raw.shape[1] + n), k)
    out = np.empty((k, n), dtype=np.float64)
    if lowrank:
        projection = np.zeros((rank, n))
        for start in range(0, k, batch):
            rows = _decoded_product_rows(raw, start, start + batch, dtype, scale)
            projection += rows.T @ V2[start:start + batch]
            del rows
    for start in range(0, k, batch):
        stop = start + batch
        rows = _decoded_product_rows(raw, start, stop, dtype, scale)
        out[start:stop] = rows @ (projection if lowrank else V2)
        if lowrank:
            out[start:stop] += np.asarray(R.residual_diag[start:stop])[:, None] * V2[start:stop]
        del rows
    return out[:, 0] if flat else out


def _orthogonal_extension(values, basis):
    """Orthonormalise new sketch columns against an existing basis."""
    if basis is not None and basis.shape[1]:
        # Twice is inexpensive beside the matrix multiply and prevents a wide
        # adaptive sketch from slowly losing orthogonality.
        values = values - basis @ (basis.T @ values)
        values = values - basis @ (basis.T @ values)
    return np.linalg.qr(values, mode="reduced")[0]


def _nystrom_eigh(corr, *, max_rank=None, n_oversamples=10, n_power_iter=1,
                  random_state=None, variance=None, total=None,
                  adaptive_limit=None):
    """Approximate PSD eigenpairs with adaptive ``Y C+ Y.T`` Nystrom.

    Extend one sketch until it captures requested mass, unless its target crosses
    ``adaptive_limit``. Approximation quality must be checked downstream.
    """
    m = corr.shape[0]
    target = (int(max_rank) if max_rank is not None
              else min(m, _INITIAL_SKETCH_TARGET))
    target = max(1, min(target, m))
    adaptive = (max_rank is None and variance is not None
                and total is not None and total > 0)
    rng = np.random.default_rng(random_state)
    omega = y = None
    width = 0
    while True:
        l = min(m, target + int(n_oversamples))
        add = l - width
        if add > 0:
            omega_new = rng.standard_normal((m, add))
            if int(n_power_iter):
                for _ in range(int(n_power_iter)):
                    omega_new = _orthogonal_extension(
                        corr @ omega_new, omega)
            y_new = corr @ omega_new
            omega = (omega_new if omega is None
                     else np.concatenate((omega, omega_new), axis=1))
            y = y_new if y is None else np.concatenate((y, y_new), axis=1)
            width = l
        c = omega.T @ y
        c = 0.5 * (c + c.T)                       # symmetrise (fp safety)
        wc, vc = np.linalg.eigh(c)
        # C = Omega' A Omega inherits A's inertia, and these blocks are not PSD
        # (clipped to [-1, 1] with a unit diagonal, so with n_ref < m the
        # negative eigenvalues are structural). Clamping them to a floor and
        # dividing by its square root would inflate the top eigenvalue 5700-fold
        # on a 700x1000 panel; dropping them reproduces the exact spectrum there.
        keep = wc > 1e-10 * max(float(wc.max()), 1.0) if wc.size else wc > 0
        if not np.any(keep):
            return None, None, None               # caller falls back to exact
        b = y @ (vc[:, keep] / np.sqrt(wc[keep]))
        ub, sb, _ = np.linalg.svd(b, full_matrices=False)
        w = np.maximum(sb, 0.0) ** 2
        if (not adaptive or target >= m
                or float(w[:target].sum()) >= variance * total):
            return w, ub, target
        next_target = min(m, target * 2)
        if adaptive_limit is not None:
            # Doubling can leap over the policy boundary even when the true
            # retained rank is still below it (e.g. 256 -> 512 with a 307-column
            # limit).  Probe the boundary once before declaring the matrix too
            # high-rank for sketching.
            limit = max(1, min(m, int(adaptive_limit)))
            if target >= limit:
                return None, None, None
            next_target = min(next_target, limit)
        target = next_target


def _validate_lowrank_selection(variance, max_rank, min_eig):
    """Validate the rank-selection knobs shared by both construction routes."""
    try:
        variance = float(variance)
        min_eig = float(min_eig)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("variance and min_eig must be finite numbers") from None
    if not np.isfinite(variance) or not 0 < variance <= 1:
        raise ValueError("variance must be in (0, 1]")
    if not np.isfinite(min_eig) or min_eig <= 0:
        raise ValueError("min_eig must be finite and > 0")
    if max_rank is not None:
        if (isinstance(max_rank, (bool, np.bool_))
                or not isinstance(max_rank, (int, np.integer)) or max_rank < 1):
            raise ValueError("max_rank must be a positive integer or None")
        max_rank = int(max_rank)
    return variance, max_rank, min_eig


#: Status bits from :func:`_float_corr_scan`.
_CORR_NONFINITE = 1
_CORR_ASYMMETRIC = 2
_CORR_BAD_DIAGONAL = 4
_CORR_OUT_OF_RANGE = 8


def _float_corr_scan_kernel(arr, one, sym_rtol, sym_atol, diag_tol, bound,
                            tile):
    """Fused one-pass scan of a float LD block; see :func:`_float_corr_scan`.

    Every tolerance arrives in ``arr``'s dtype, so the float32 arithmetic is
    NumPy's own: ``|a - b| <= atol + rtol * |b|`` for symmetry (tested in both
    orders of each pair, as ``allclose(arr, arr.T)`` does), ``|d - 1| <=
    diag_tol`` for the diagonal and ``|a| > bound`` for the range.
    """
    k = arr.shape[0]
    status = 0
    for i in range(k):
        d = arr[i, i]
        if not np.isfinite(d):
            return _CORR_NONFINITE
        if abs(d - one) > diag_tol:
            status |= _CORR_BAD_DIAGONAL
        if abs(d) > bound:
            status |= _CORR_OUT_OF_RANGE
    for ib in range(0, k, tile):
        ie = min(ib + tile, k)
        for jb in range(ib, k, tile):
            je = min(jb + tile, k)
            for i in range(ib, ie):
                for j in range(max(jb, i + 1), je):
                    a = arr[i, j]
                    b = arr[j, i]
                    if not (np.isfinite(a) and np.isfinite(b)):
                        return _CORR_NONFINITE
                    diff = abs(a - b)
                    if (diff > sym_atol + sym_rtol * abs(b)
                            or diff > sym_atol + sym_rtol * abs(a)):
                        status |= _CORR_ASYMMETRIC
                    if abs(a) > bound or abs(b) > bound:
                        status |= _CORR_OUT_OF_RANGE
    return status


# nogil: it only reads the block, so _validate_blocks' pooled checks overlap.
_float_corr_scan_jit = _jit_nogil(_float_corr_scan_kernel)

#: Whether :func:`_float_corr_scan` runs compiled (not under
#: ``NUMBA_DISABLE_JIT``), GIL-free and without a k x k temporary.
_FLOAT_CORR_SCAN_COMPILED = bool(
    HAVE_NUMBA and getattr(_float_corr_scan_jit, "targetoptions", None))


def _float_corr_scan(arr, *, tile=64):
    """Fused float32/float64 correlation status bits, or ``None`` if inapplicable.

    ``None`` without Numba or for any other dtype (the caller keeps NumPy).
    Otherwise ``0`` or an OR of ``_CORR_*``: finite, symmetric to rtol=1e-5
    atol=1e-6, unit diagonal to 1e-5+1e-5, entries within 1.0001. Tolerances
    are cast to the block dtype so the verdict matches NumPy. A non-finite
    entry returns ``_CORR_NONFINITE`` alone.
    """
    if not HAVE_NUMBA or arr.dtype not in (np.float32, np.float64):
        return None
    t = arr.dtype.type
    return int(_float_corr_scan_jit(
        np.asarray(arr), t(1.0), t(1e-5), t(1e-6), t(1e-5) + t(1e-5) * t(1.0),
        t(1.0001), int(tile)))


def _raise_float_corr_status(status, nonfinite, asymmetric, diagonal, bound):
    """Raise the validator's message for the first set :func:`_float_corr_scan` bit.

    Priority: non-finite, symmetry, diagonal, then range.
    """
    if status & _CORR_NONFINITE:
        raise ValueError(nonfinite)
    if status & _CORR_ASYMMETRIC:
        raise ValueError(asymmetric)
    if status & _CORR_BAD_DIAGONAL:
        raise ValueError(diagonal)
    if status & _CORR_OUT_OF_RANGE:
        raise ValueError(bound)


def _validate_dense_corr(corr, *, chunk=256):
    """Finiteness / symmetry / unit-diagonal checks in O(chunk*m) temporaries.

    ``np.allclose(corr, corr.T, ...)`` expands to ``|a-b| <= atol + rtol*|b|``
    and materialises several full ``m x m`` float64 temporaries -- together more
    than the eigendecomposition that follows, and the peak allocation of
    :func:`lowrank_ld` on the cheaper eigensolver paths. Scanning row bands
    gives the identical verdict, with the identical error precedence
    (finiteness over the whole matrix first, then symmetry, then the diagonal),
    at O(chunk*m) instead.
    """
    if HAVE_NUMBA and corr.dtype in (np.float32, np.float64):
        t = corr.dtype.type
        status = int(_float_corr_scan_jit(
            corr, t(1), t(1e-5), t(1e-8), t(1e-6) + t(1e-5),
            t(np.inf), 64))
        if status & _CORR_NONFINITE:
            raise ValueError("corr must contain only finite values")
        if status & _CORR_ASYMMETRIC:
            raise ValueError(
                "corr must be symmetric (lowrank_ld factorises the spectrum and "
                "silently drops asymmetry otherwise)")
        if status & _CORR_BAD_DIAGONAL:
            raise ValueError("corr must have a unit diagonal")
        return
    m = corr.shape[0]
    for i in range(0, m, chunk):
        if not np.all(np.isfinite(corr[i:i + chunk])):
            raise ValueError("corr must contain only finite values")
    for i in range(0, m, chunk):
        band = corr[i:i + chunk]
        if not np.allclose(band, corr[:, i:i + chunk].T, rtol=1e-5, atol=1e-8):
            raise ValueError(
                "corr must be symmetric (lowrank_ld factorises the spectrum and "
                "silently drops asymmetry otherwise)")
    if not np.allclose(np.diag(corr), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("corr must have a unit diagonal")


def _extrapolate_sketch_target(w, total, variance, cap):
    """Sketch width whose captured mass should reach ``variance * total``.

    ``w`` is the descending partial spectrum of a sketch that fell short. LD
    eigenvalue tails are close to a power law, so fit ``lambda_i ~ C i**-a`` to
    the probe's tail and solve for the index where the running sum closes the
    gap. ``None`` (the caller then grows geometrically) when there are too few
    positive modes, the tail is too flat to sum (``a <= 1``), or its whole
    remaining mass still falls short.
    """
    length = int(w.shape[0])
    if length < 16:
        return None
    need = variance * total - float(w.sum())
    if need <= 0.0:
        return None
    lo = length // 2
    index = np.arange(lo + 1, length + 1, dtype=np.float64)
    tail = np.asarray(w[lo:], dtype=np.float64)
    keep = tail > 0.0
    if int(keep.sum()) < 8:
        return None
    slope, intercept = np.polyfit(
        np.log(index[keep]), np.log(tail[keep]), 1)
    decay = -float(slope)
    if not np.isfinite(decay) or decay <= 1.0:
        return None
    coeff = float(np.exp(intercept))
    if not np.isfinite(coeff) or coeff <= 0.0:
        return None
    # The integral bound on the unseen tail, sum_{i>length} C i**-a.
    available = coeff / (decay - 1.0) * length ** (1.0 - decay)
    if not np.isfinite(available) or need >= available:
        return None
    # Solve C/(a-1) * (length**(1-a) - r**(1-a)) = need for r.
    power = 1.0 - decay
    bracket = length ** power - need * (decay - 1.0) / coeff
    if not bracket > 0.0:
        # A differently-rounded restatement of the ``need >= available`` test
        # above, so a few ulps can put it at or below zero where that guard let
        # the value through. ``0.0 ** negative`` raises, and a negative base
        # with a fractional exponent returns a complex number that
        # ``np.isfinite`` accepts.
        return None
    rank = bracket ** (1.0 / power)
    if not np.isfinite(rank) or rank <= length:
        return None
    # The fit systematically under-predicts on a tail that flattens, and a short
    # sketch costs another full round; carry a margin.
    return int(min(cap, np.ceil(rank * 1.15)))


def _halko_eigh_operator(matvec, m, variance, max_rank, *,
                         total, n_oversamples=10, n_power_iter=3,
                         random_state=None, dtype=np.float64, rank_cap=None,
                         eig_scale=1.0):
    """Top eigenpairs of a PSD operator by Halko range finder + Rayleigh–Ritz.

    ``matvec(Q)`` computes ``A @ Q``. Returned eigenvalues are
    ``eig(Q.T A Q) * eig_scale``. ``rank_cap`` is the numerical rank
    (``min(n_ref, m)`` for a panel); ``None`` means ``m``.
    """
    cap = m if rank_cap is None else max(1, min(m, int(rank_cap)))
    rng = np.random.default_rng(random_state)
    if max_rank is not None:
        k = max(1, min(cap, int(max_rank)))
    elif m >= _AUTO_SKETCH_MIN_SIZE:
        # Start at the same modest target the Nystrom route uses and widen from
        # below. A fixed fraction of ``m`` cannot serve both spectra this code
        # sees: retained rank is ~25% of ``m`` on a real HapMap3 block but ~5%
        # on a large simulated one, so any constant is far too wide for one of
        # them, and every unit of width costs a proportional matvec.
        k = max(1, min(cap, _INITIAL_SKETCH_TARGET))
    else:
        k = max(1, min(cap, max(64, int(0.50 * m))))
    niter = max(1, int(n_power_iter))
    p = max(0, int(n_oversamples))
    scale = float(eig_scale)
    w = V = None
    for attempt in range(_MAX_SKETCH_ROUNDS):
        l = min(cap, k + p)
        Q = rng.standard_normal((m, l), dtype=dtype)
        for _it in range(niter):
            Q, _ = np.linalg.qr(matvec(Q), mode="reduced")
        T = Q.T @ matvec(Q)
        T = 0.5 * (T + T.T)
        tw, U = np.linalg.eigh(T)
        # Stable, then reversed: tied eigenvalues keep reversed solver order,
        # as the exact eigh path's slice does, on every CPU.
        order = np.argsort(tw, kind="stable")[::-1]
        w = np.maximum(
            tw[order].astype(np.float64, copy=False) * scale, 0.0)
        V = Q @ U[:, order]
        captured = float(w.sum())
        if max_rank is not None or captured >= variance * total or k >= cap:
            return w, V, total
        # Doubling is the floor; the extrapolated target overrides it when the
        # probe's tail supports a fit, which is the case that avoids a chain of
        # discarded sketches (each round redraws ``Q``, so a short guess is paid
        # for in full).
        grown = min(cap, (k * 2 if m >= _AUTO_SKETCH_MIN_SIZE
                          else int(k * 1.4) + 32))
        target = _extrapolate_sketch_target(w, total, variance, cap)
        k = grown if target is None else min(cap, max(grown, target))
        if attempt == _MAX_SKETCH_ROUNDS - 2:
            # Spend the final attempt on the whole operator. A full-width
            # sketch spans it, so Rayleigh-Ritz is exact and the loop cannot
            # fall out under-converged -- which nothing downstream detects:
            # ``_select_rank`` clamps to the captured mass and returns the
            # sketch width as the rank, with no signal that the tail is
            # missing.
            k = cap
    return w, V, total


def _halko_eigh_descending(corr, variance, max_rank, m, *,
                           n_oversamples=10, n_power_iter=3, random_state=None):
    """Top eigenpairs of dense ``corr`` for ``lowrank_ld(method="randomized")``.

    Each iterate is ``R @ Q``. ``k`` starts at :data:`_INITIAL_SKETCH_TARGET`
    for blocks of at least :data:`_AUTO_SKETCH_MIN_SIZE` and at half of
    ``m`` below, and grows until captured positive mass reaches ``variance``
    of the trace. Unlike ``auto``, it never abandons at 30% rank. On one HM3+
    block (m=4676, 99% rank 43%) this took 2.8 s against 17.8 s for ``ssyevr``.
    """
    total = float(np.trace(np.asarray(corr, dtype=np.float64)))
    return _halko_eigh_operator(
        lambda Q: corr @ Q, m, variance, max_rank,
        total=total, n_oversamples=n_oversamples,
        n_power_iter=n_power_iter, random_state=random_state,
        dtype=corr.dtype)


def _halko_from_panel(Z, variance, max_rank, *,
                      n_oversamples=10, n_power_iter=3, random_state=None):
    """Top eigenpairs of ``R = Z.T @ Z / n_ref`` without forming ``R``.

    Each power step is ``Z.T @ (Z @ Q)``. Eigenvalues are those of ``R``.
    Fixed power steps on one block, not bigsnpr's ``bed_randomSVD``.
    """
    n_ref, m = Z.shape
    total = float(np.einsum("ij,ij->", Z, Z, dtype=np.float64)) / n_ref
    return _halko_eigh_operator(
        lambda Q: Z.T @ (Z @ Q), m, variance, max_rank,
        total=total, n_oversamples=n_oversamples,
        n_power_iter=n_power_iter, random_state=random_state,
        dtype=Z.dtype, rank_cap=min(n_ref, m), eig_scale=1.0 / n_ref)


def _isolated_rows(corr):
    """Exactly diagonal rows need no low-rank factor or quantization range."""
    isolated = np.empty(corr.shape[0], dtype=bool)
    for start in range(0, corr.shape[0], 128):
        isolated[start:start + 128] = np.count_nonzero(
            corr[start:start + 128], axis=1) == 1
    return isolated


def _ppca_eigenvalues(w, r, total, m, min_eig):
    """Retained eigenvalues minus the discarded mean, floored at ``min_eig``.

    Full leading eigenvalues plus discarded row mass would count that noise
    twice. The shift is exact for an isotropic discarded spectrum. Rank and
    storage stay the same; diagonal repair still guarantees PSD.
    """
    noise = max(0.0, (total - float(np.sum(w[:r]))) / (m - r)) if r < m else 0.0
    return np.maximum(w[:r] - noise, min_eig)


def _factor_from_spectrum(w, V, total, m, variance, max_rank, min_eig,
                          quantize):
    """Build :class:`LowRankLD` from descending eigenpairs of ``R``."""
    r = _select_rank(w, total, variance, m)
    if max_rank is not None:
        r = min(r, int(max_rank))
    r = _drop_null_modes(w, r)
    wk = _ppca_eigenvalues(w, r, total, m, min_eig)
    sqrt_wk = np.sqrt(wk)
    if V.dtype == np.float32:
        sqrt_wk = sqrt_wk.astype(np.float32)
    U = V[:, :r] * sqrt_wk
    return _finalize_lowrank(U, m, quantize=quantize)


def _auto_takes_exact_route(m, max_rank):
    """Whether ``lowrank_ld(method="auto")`` is certain to run the exact eigensolver.

    The two pre-sketch conditions, shared by the dtype and routing decisions so
    they cannot drift. An abandoned sketch (``auto``'s third exact route) is
    excluded: it is known only after the block has been materialised.
    """
    if m < _AUTO_SKETCH_MIN_SIZE:
        return True
    if max_rank is None:
        return False
    return int(max_rank) > max(1, int(_AUTO_SKETCH_MAX_FRACTION * m))


def _validate_sketch_controls(method, n_oversamples, n_power_iter):
    """Reject an unknown eigensolver route or non-integer sketch knobs."""
    if method not in ("exact", "auto", "randomized"):
        raise ValueError("method must be 'exact', 'auto', or 'randomized'")
    for name, value in (("n_oversamples", n_oversamples),
                        ("n_power_iter", n_power_iter)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < 0):
            raise ValueError(f"{name} must be an integer >= 0")


def lowrank_ld(corr, variance=0.99, max_rank=None, min_eig=1e-6, *,
               method="auto", n_oversamples=10, n_power_iter=2,
               random_state=None, quantize=False):
    """Eigen-truncate dense LD into :class:`LowRankLD`.

    Keep the fewest top modes explaining ``variance`` (subject to
    ``max_rank``), PPCA-shift retained eigenvalues, and restore the unit
    diagonal with a residual. Construction routes: docs/ld-construction.md.

    ``method``: ``exact`` costs O(m^3); ``auto`` sketches only large compact
    blocks (abandoning near 30% rank); ``randomized`` is Halko on ``corr``
    and never abandons. ``quantize`` stores LR8 instead of LR32; eligible
    float32 exact solves may run in float32 with a float64 retry at an
    ambiguous cutoff.
    """
    variance, max_rank, min_eig = _validate_lowrank_selection(
        variance, max_rank, min_eig)
    _validate_sketch_controls(method, n_oversamples, n_power_iter)
    # LR8 rounds the factor to 127 signed levels, so its exact eigensolve can
    # run in float32 (see ``quantize``), halving the dense matrix and LAPACK
    # workspace. Requiring an already-float32 source lets the ambiguity
    # fallback recover the exact input by upcasting; variance=1 stays float64
    # because its rank-m guard would repeat the solve.
    input_is_lowrank = isinstance(corr, LowRankLD)
    if input_is_lowrank:
        input_m = corr.m
        input_is_dense_f32 = False
    else:
        input_array = np.asarray(corr)
        input_m = input_array.shape[0] if input_array.ndim else 0
        input_is_dense_f32 = input_array.dtype == np.float32
    exact_lr8_f32 = bool(
        quantize and _HAVE_SCIPY
        and variance < 1.0
        and input_is_dense_f32 and input_m >= _LR8_F32_MIN_SIZE
        and (method == "exact"
             or (method == "auto"
                 and _auto_takes_exact_route(input_m, max_rank))))
    randomized_f32 = bool(
        method == "randomized" and input_is_dense_f32
        and variance < 1.0 and input_m >= _LR8_F32_MIN_SIZE)
    materialized_dtype = (
        np.float32 if (exact_lr8_f32 or randomized_f32) else np.float64)
    if input_is_lowrank:
        corr = dense_ld(corr, dtype=materialized_dtype)
    else:
        corr = dense_ld(input_array, dtype=materialized_dtype)
        del input_array
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1] or corr.shape[0] == 0:
        raise ValueError("corr must be a non-empty square matrix")
    _validate_dense_corr(corr)
    isolated = _isolated_rows(corr) if quantize else None
    m = corr.shape[0]
    sketch_target = None
    if method == "exact":
        w, V, total = _exact_eigh_descending(corr, variance, max_rank, m)
    elif method == "randomized":
        w, V, total = _halko_eigh_descending(
            corr, variance, max_rank, m,
            n_oversamples=n_oversamples,
            n_power_iter=max(1, int(n_power_iter)),
            random_state=random_state)
    else:  # method == "auto"
        # Small blocks do not repay the sketch's setup, and a wide max_rank
        # means O(m^2 r) sketching would cost more than exact eigh.
        rank_limit = max(1, int(_AUTO_SKETCH_MAX_FRACTION * m))
        if _auto_takes_exact_route(m, max_rank):
            w, V, total = _exact_eigh_descending(
                corr, variance, max_rank, m)
        else:
            total = float(np.trace(corr))
            w, V, sketch_target = _nystrom_eigh(
                corr, max_rank=max_rank, n_oversamples=n_oversamples,
                n_power_iter=max(1, int(n_power_iter) - 1),
                random_state=random_state, variance=variance, total=total,
                adaptive_limit=None if max_rank is not None else rank_limit)
            if w is None:
                sketch_target = None
                w, V, total = _exact_eigh_descending(
                    corr, variance, max_rank, m)
    del corr            # neither branch reads it again; drop dense input before U
    r = _select_rank(w, total, variance, m)
    if max_rank is not None:
        r = min(r, int(max_rank))
    elif sketch_target is not None:
        # The sketch returns target + n_oversamples columns; the oversampling
        # vectors exist only to sharpen the top `target` and are noise modes,
        # so exclude them from the retained rank (they would otherwise be kept as
        # signal whenever the requested variance is unreachable from the sketch).
        # The bound is the sketch's own target, which grows to meet `variance`.
        r = min(r, max(1, int(sketch_target)))
    wk = _ppca_eigenvalues(w, r, total, m, min_eig)
    sqrt_wk = np.sqrt(wk)
    if V.dtype == np.float32:
        sqrt_wk = sqrt_wk.astype(np.float32)
    U = V[:, :r] * sqrt_wk                           # R ~= U U^T + diag(d)
    if isolated is not None:
        U[isolated] = 0.0    # all their variance belongs in the diagonal
    del V, w            # U is a fresh array, not a view; drop the full spectrum
    return _finalize_lowrank(U, m, quantize=quantize)


def _drop_null_modes(w, r):
    """Trim ``r`` to the leading modes with real spectral mass.

    In the dual route a null mode's numerator floored at ``min_eig`` over a
    denominator floored at 1e-300 would give a column multiplier up to ~1e146.
    """
    keep = w[:r] > 1e-12 * max(float(w[0]), 1.0)
    return r if keep.all() else max(1, int(np.count_nonzero(keep)))


def _select_rank(w, total, variance, m):
    """Fewest leading eigenvalues in ``w`` explaining ``variance`` of ``total``.

    Idempotent, so the subset route can truncate and reselect. The target is
    clamped to reachable ``cumsum[-1]``: pairwise ``np.sum`` can sit an ulp
    above the sequential cumsum, and at ``variance=1`` an unreachable target
    would report full rank for a rank-deficient block, so ``min_eig`` would
    floor null modes into fabricated mass. The scan does not assume ``cumsum``
    is sorted.
    """
    if total <= 0:
        return 1
    cumulative = np.cumsum(w)
    target = min(variance * total, float(cumulative[-1]))
    reached = cumulative >= target
    r = int(np.argmax(reached)) + 1 if reached.any() else w.shape[0]
    return max(1, min(r, w.shape[0], m))


def _f32_cutoff_is_ambiguous(
        w, total, variance, rank, *, variance_selected):
    """Whether float32 cannot resolve the retained/discarded spectral split."""
    eps = np.finfo(np.float32).eps
    spectral_scale = max(float(w[0]), 1.0)
    if rank >= w.shape[0]:
        # At variance=1, float32 round-off can turn the null space of a
        # rank-deficient correlation matrix into tiny positive eigenvalues.
        # Then cumulative mass reaches its total only at m, while the float64
        # solve correctly stops at the numerical rank.
        if float(w[-1]) <= _LR8_F32_GAP_ULPS * eps * spectral_scale:
            return True
        if not variance_selected:
            return False
        # Full rank is still a variance-cutoff decision: the values-only
        # float32 solve may put the target just above the final boundary while
        # float64 puts it just below. At variance=1 this deliberately falls
        # back, because ``after - target == 0``.
        target = variance * total
        before = float(np.sum(w[:-1], dtype=np.float64))
        margin = min(target - before, total - target)
        return margin <= (
            _LR8_F32_CUTOFF_ULPS * eps * max(total, 1.0))
    gap = float(w[rank - 1] - w[rank])
    if gap <= _LR8_F32_GAP_ULPS * eps * spectral_scale:
        return True
    if not variance_selected:
        return False
    target = variance * total
    before = float(np.sum(w[:rank - 1], dtype=np.float64))
    after = before + float(w[rank - 1])
    margin = min(target - before, after - target)
    return margin <= _LR8_F32_CUTOFF_ULPS * eps * max(total, 1.0)


def _exact_eigh_subset(corr, r, m):
    """Top ``r`` eigenpairs of ``corr``, ascending, from a subset solve."""
    # subset_by_index is inclusive on both ends and ascending, so the top r
    # eigenpairs are indices m-r .. m-1.
    try:
        return _scipy_eigh(corr, subset_by_index=[m - r, m - 1],
                           check_finite=False, driver="evr")
    except np.linalg.LinAlgError:
        # ssyevr/dsyevr can fail outright ("Internal Error") when the retained/
        # discarded cutoff lands inside a near-degenerate eigenvalue pair --
        # reachable on real LD blocks, where a long flat tail puts many
        # eigenvalues within an ulp of each other. syevx uses bisection with
        # explicit reorthogonalisation and resolves the same split; it is
        # slower, which is why it is the fallback and not the default.
        return _scipy_eigh(corr, subset_by_index=[m - r, m - 1],
                           check_finite=False, driver="evx")


class _GufuncEighFailure(Exception):
    """NumPy's ``?syevd`` gufunc flagged non-convergence (NaN-filled output)."""


def _raise_gufunc_eigh_failure(err, flag):
    raise _GufuncEighFailure(err)


def _gufunc_ssyevd(a):
    """``(w, V)`` from NumPy's float32 ``ssyevd`` gufunc, or None on failure.

    ``V`` is Fortran-ordered, as scipy returns it, so every downstream copy and
    product sees the same strides. Non-convergence is caught by the
    ``errstate(call=...)`` hook ``np.linalg.eigh`` uses, and a gufunc that
    returned without writing by the NaN-prefilled ``w``; the caller then
    re-solves through scipy, which raises or returns as it would alone.
    """
    m = a.shape[0]
    w = np.full(m, np.nan, dtype=np.float32)
    V = np.empty((m, m), dtype=np.float32, order="F")
    try:
        with np.errstate(call=_raise_gufunc_eigh_failure, invalid="call",
                         over="ignore", divide="ignore", under="ignore"):
            _NP_EIGH_LO(a, signature="f->ff", out=(w, V))
    except _GufuncEighFailure:
        return None
    if not np.all(np.isfinite(w)):
        return None
    return w, V


def _lapack_builds_match():
    """Whether NumPy and scipy record the same LAPACK build, when both say.

    pip wheels bundle separate OpenBLAS builds (NumPy's ILP64, scipy's LP64)
    that may round differently at sizes a small byte check never reaches.
    Without a readable record the byte check alone decides.
    """
    try:
        import scipy
        ours = np.show_config(mode="dicts")["Build Dependencies"]["lapack"]
        theirs = scipy.show_config(mode="dicts")["Build Dependencies"]["lapack"]
        ours = (ours.get("name"), ours.get("version"))
        theirs = (theirs.get("name"), theirs.get("version"))
    except Exception:                    # pragma: no cover - no build record
        return True
    return ours == theirs


def _gufunc_ssyevd_self_check():
    """Whether the gufunc returns scipy's ``driver="evd"`` bytes on this build.

    Both call LAPACK ``ssyevd`` (queried workspace, lower triangle) and agree
    only when NumPy and scipy load the same LAPACK. So the recorded builds must
    match, and the bytes too at three sizes across the blocked
    tridiagonalisation and divide-and-conquer crossovers (m=640 in C order
    only, keeping the one-time check near 60 ms), in C, Fortran and strided
    layouts, with an upper triangle unlike the lower so a ``uplo`` mismatch
    shows.
    """
    if _NP_EIGH_LO is None or not _HAVE_SCIPY or not _lapack_builds_match():
        return False
    try:
        for m in (40, 200, 640):
            rng = np.random.default_rng(m)
            X = rng.standard_normal((m + 8, m)).astype(np.float32)
            A = (X.T @ X) / np.float32(m)
            A[np.triu_indices(m, 1)] += np.float32(1e-3) * rng.standard_normal(
                m * (m - 1) // 2).astype(np.float32)
            layouts = [A]
            if m <= 200:
                wide = np.zeros((m, 2 * m), dtype=np.float32)
                wide[:, ::2] = A
                layouts += [np.asfortranarray(A), wide[:, ::2]]
            for B in layouts:
                got = _gufunc_ssyevd(B)
                if got is None:
                    return False
                w, V = _scipy_eigh_reference(
                    B, check_finite=False, driver="evd")
                w, V = np.asarray(w), np.asarray(V)
                if (w.dtype != got[0].dtype or V.dtype != got[1].dtype
                        or w.tobytes() != got[0].tobytes()
                        or V.tobytes(order="F") != got[1].tobytes(order="F")):
                    return False
    except Exception:                    # pragma: no cover - any doubt: scipy
        return False
    return True


_GUFUNC_SSYEVD_OK = None            # unchecked until the first float32 solve
_GUFUNC_SSYEVD_LOCK = threading.Lock()


def _gufunc_ssyevd_ok():
    """Run the one-time self-check lazily; pooled builders share its answer."""
    global _GUFUNC_SSYEVD_OK
    ok = _GUFUNC_SSYEVD_OK
    if ok is None:
        with _GUFUNC_SSYEVD_LOCK:
            if _GUFUNC_SSYEVD_OK is None:
                _GUFUNC_SSYEVD_OK = _gufunc_ssyevd_self_check()
            ok = _GUFUNC_SSYEVD_OK
    return ok


def _other_threads_running():
    """Whether another Python thread could take the GIL during a solve."""
    return threading.active_count() > 1


def _full_eigh_f32(corr):
    """Every eigenpair of float32 ``corr`` from LAPACK ``ssyevd``, ascending.

    Byte for byte ``scipy.linalg.eigh(corr, check_finite=False, driver="evd")``,
    eigenvectors Fortran-ordered. scipy holds the GIL. NumPy's gufunc releases
    it and is used only after :func:`_gufunc_ssyevd_self_check` matches those
    bytes, and only while another Python thread is alive: it is no faster
    serially and holds about 4 m² floats against scipy's 3 m². scipy answers
    when the gufunc is missing, mismatched, or fails.
    """
    if _other_threads_running() and _gufunc_ssyevd_ok():
        out = _gufunc_ssyevd(corr)
        if out is not None:
            return out
    return _scipy_eigh(corr, check_finite=False, driver="evd")


def _full_eigh(corr):
    """Every eigenpair, ascending, by the values-first route's full solve.

    float32 uses divide and conquer (single-precision MRRR vectors are less
    accurate than the subset route's and than LR8 rounding allows; ``ssyevd``
    matches it and is fastest). float64 uses MRRR, falling back to divide and
    conquer where it fails.
    """
    if corr.dtype == np.float32:
        try:
            return _full_eigh_f32(corr)
        except np.linalg.LinAlgError:
            return _scipy_eigh(corr, check_finite=False, driver="evd")
    try:
        return _scipy_eigh(corr, check_finite=False, driver="evr")
    except np.linalg.LinAlgError:
        return _scipy_eigh(corr, check_finite=False, driver="evd")


def _exact_eigh_descending(corr, variance, max_rank, m):
    """Top eigenpairs of ``corr``, descending, without a full eigenvector matrix.

    Values first, then only the ``r`` vectors the rank selection keeps (scipy
    ``?syevr``; without scipy, one full ``np.linalg.eigh``). A full solve is
    used below the subset minimum size and above
    :data:`_SUBSET_EIGH_MAX_RANK_FRACTION` of ``m``, where it is 2–4× faster.
    Float32 re-solves in float64 when the cutoff is ambiguous; every float32
    ``ssyevd`` goes through :func:`_full_eigh_f32`.
    """
    if not _HAVE_SCIPY:
        w, V = np.linalg.eigh(corr)
        w = np.maximum(w[::-1], 0.0)
        return w, V[:, ::-1], float(w.sum())
    subset_min_size = (
        _LR8_F32_SUBSET_EIGH_MIN_SIZE
        if corr.dtype == np.float32 else _SUBSET_EIGH_MIN_SIZE)
    if m < subset_min_size:
        # float64 keeps np.linalg.eigh here (the reference arithmetic);
        # float32 takes ssyevd through _full_eigh_f32.
        if corr.dtype != np.float32:
            w, V = np.linalg.eigh(corr)
        else:
            w, V = _full_eigh_f32(corr)
        w = np.maximum(w[::-1], 0.0)
        if corr.dtype == np.float32:
            # Rank arithmetic itself remains float64; the saved memory is in
            # the dense matrix, eigenvectors and LAPACK workspace.
            w = w.astype(np.float64)
            total = float(w.sum())
            selected = _select_rank(w, total, variance, m)
            r = min(selected, int(max_rank)) if max_rank is not None else selected
            if _f32_cutoff_is_ambiguous(
                    w, total, variance, r,
                    variance_selected=(r == selected)):
                del V, w
                return _exact_eigh_descending(
                    np.ascontiguousarray(corr, dtype=np.float64),
                    variance, max_rank, m)
            return w, V[:, ::-1], total
        return w, V[:, ::-1], float(w.sum())
    w_all = np.maximum(_scipy_eigvalsh(corr, check_finite=False)[::-1], 0.0)
    if corr.dtype == np.float32:
        w_all = w_all.astype(np.float64)
    # Select from this values-only spectrum once, then return precisely that
    # subset; the caller's repeated selection is idempotent.
    total = float(w_all.sum())
    selected = _select_rank(w_all, total, variance, m)
    r = selected
    if max_rank is not None:
        r = min(r, int(max_rank))
    variance_selected = r == selected
    if (corr.dtype == np.float32
            and _f32_cutoff_is_ambiguous(
                w_all, total, variance, r,
                variance_selected=variance_selected)):
        del w_all
        return _exact_eigh_descending(
            np.ascontiguousarray(corr, dtype=np.float64),
            variance, max_rank, m)
    del w_all
    if r > _SUBSET_EIGH_MAX_RANK_FRACTION * m:
        # A subset request is served by bisection plus inverse iteration,
        # whose reorthogonalisation grows as m r^2; a full solve's vector stage
        # is O(m^2) after tridiagonalisation. Copy out the top r and free the
        # rest, so the extra m x m output is transient.
        w, V = _full_eigh(corr)
        w = w[m - r:].copy()
        V_top = V[:, m - r:].copy()
        del V
        V = V_top
    else:
        w, V = _exact_eigh_subset(corr, r, m)
    w = np.maximum(w[::-1], 0.0)
    if corr.dtype == np.float32:
        w = w.astype(np.float64)
        # ssyevr and the preceding values-only solve are separate LAPACK calls.
        # A truncated spectrum clips _select_rank at r even when its total mass
        # falls short of the target, so check both sides of the boundary
        # explicitly when variance (rather than max_rank) selected r.
        subset_rank = _select_rank(w, total, variance, m)
        boundary_matches = subset_rank == r
        if variance_selected:
            target = variance * total
            before = float(np.sum(w[:-1], dtype=np.float64))
            after = before + float(w[-1])
            boundary_matches = before < target <= after
        if not boundary_matches:
            del V, w
            return _exact_eigh_descending(
                np.ascontiguousarray(corr, dtype=np.float64),
                variance, max_rank, m)
    return w, V[:, ::-1], total


def _trim_factor_to_unit_diagonal(U):
    """Drop trailing columns of ``U`` until every row has squared mass ≤ 1.

    ``U``'s columns are scaled eigenvectors, descending. On a non-PSD block the
    positive spectrum exceeds the trace, so a 99% truncation can give
    ``(UUᵀ)ᵢᵢ > 1``, and more positive modes only raise it; keeping fewer of
    the computed modes is the O(m r) repair, not a second O(m³) floor. If even
    the leading mode overshoots, a global scale (the contraction LowRankLD
    applies to supplied factors) is the remaining O(m) step.
    """
    if U.size == 0:
        return U
    # Bounded chunks reproduce the unchunked float64 row sums of squares,
    # numpy's reduction order included, without a second m x r factor.
    rows = max(2, _factor_work_rows(U.shape[1]))
    factor_diag = np.empty(U.shape[0], dtype=np.float64)
    for lo in range(0, U.shape[0], rows):
        hi = min(U.shape[0], lo + rows)
        # A one-row tail of an F-order factor becomes C-contiguous; numpy then
        # changes its summation order. Repeating the preceding row preserves
        # the original reduction and its rank decision at the unit boundary.
        if hi - lo == 1 and lo:
            lo -= 1
        squared = np.square(
            np.asarray(U[lo:hi], dtype=np.float64), dtype=np.float64)
        factor_diag[lo:hi] = squared.sum(axis=1)
        del squared
    r = int(U.shape[1])
    removed_sq = None
    while r > 1 and np.any(factor_diag > 1.0 + 2e-5):
        r -= 1
        if removed_sq is None:
            removed_sq = np.empty(U.shape[0], dtype=np.float64)
        np.square(U[:, r], dtype=np.float64, out=removed_sq)
        factor_diag -= removed_sq
        np.maximum(factor_diag, 0.0, out=factor_diag)
    # Finalization writes its final C-order float32/int8 payload directly; a
    # C-order copy here would briefly retain another full floating factor.
    U = U[:, :r]
    over = float(factor_diag.max(initial=0.0))
    if over > 1.0 + 2e-5:
        U = U * U.dtype.type(1.0 / np.sqrt(over))
    return U


def _factor_work_rows(rank):
    """Rows whose float64 conversion and squared copy fit the work budget."""
    return max(1, _LR_WORKSPACE_BYTES // max(16 * int(rank), 1))


def _symmetrize_gram_inplace(gram):
    """Apply ``0.5 * (gram + gram.T)`` with one bounded symmetric tile.

    Read both triangles before writing either; BLAS need not have rounded
    corresponding Gram entries identically. Adding and scaling, rather than
    copying one triangle over the other, gives ``0.5 * (gram + gram.T)``
    exactly.
    """
    width = max(1, int(np.sqrt(_LR_WORKSPACE_BYTES // gram.dtype.itemsize)))
    for lo in range(0, gram.shape[0], width):
        hi = min(gram.shape[0], lo + width)
        for left in range(0, lo + 1, width):
            right = min(gram.shape[0], left + width)
            tile = gram[lo:hi, left:right] + gram[left:right, lo:hi].T
            tile *= 0.5
            gram[lo:hi, left:right] = tile
            if left != lo:
                gram[left:right, lo:hi] = tile.T
            del tile


def _finalize_lowrank(U, m, *, quantize):
    """Turn PPCA-scaled eigenvectors ``U`` (``R ~= U U.T + diag(d)``) into a :class:`LowRankLD`.

    Shared by every construction route:

    1. :func:`_trim_factor_to_unit_diagonal` makes every ``||U_j||² <= 1``;
    2. LR8 only: with ``s = max|U|``, store ``Uq = rint(127 U / s)`` and
       ``scale = s / 127``. Rounding can push a row's norm just past 1; only
       those rows are shrunk by ``1/(scale ||Uq_j||)`` and truncated toward
       zero, so they cannot round back up. A global clamp would under-scale
       every row and make the error grow with rank;
    3. ``d_j = max(0, 1 - scale² ||U_j||²)`` restores the unit diagonal.
    """
    U = _trim_factor_to_unit_diagonal(U)
    if quantize:
        # Scale the private factor in place without an abs(U) temporary.
        s = float(max(U.max(), -U.min())) or 1.0
        U /= s
        U *= 127.0
        np.rint(U, out=U)
        # Row-major layout is required by the fused LR8 sweep.
        Uq = U.astype(np.int8, order="C")
        step = s / 127.0
        qnorm2 = _row_sumsq(Uq)
        over = qnorm2 * (step * step) > 1.0
        if np.any(over):
            batch = _factor_work_rows(Uq.shape[1])
            for lo in range(0, m, batch):
                hi = min(m, lo + batch)
                selected = over[lo:hi]
                if not np.any(selected):
                    continue
                shrink = np.sqrt(
                    1.0 / (qnorm2[lo:hi][selected] * step * step))
                rows = Uq[lo:hi][selected].astype(np.float64)
                rows *= shrink[:, None]
                np.trunc(rows, out=rows)
                Uq[lo:hi][selected] = rows
                del rows
            qnorm2 = _row_sumsq(Uq)
        residual = np.maximum(1.0 - step * step * qnorm2, 0.0)
        return LowRankLD(Uq, m, scale=step, residual_diag=residual,
                         construction="ppca-v1")
    # Keep both compact factor dtypes in the row-major layout consumed by the
    # fused low-rank sweep.
    U = U.astype(np.float32, order="C")
    residual = np.maximum(
        1.0 - np.einsum("ij,ij->i", U, U, dtype=np.float64), 0.0)
    return LowRankLD(U, m, residual_diag=residual, construction="ppca-v1")


def _dual_gram_f32(Z):
    """``Z @ Z.T / n`` stored float32, accumulated in float64, no float64 panel.

    Each strip of ``_LR_WORKSPACE_BYTES / (8 n)`` rows (at least 64)
    accumulates over variant chunks four times as wide, upcast one at a time:
    its diagonal block as ``S @ S.T`` (numpy's ``syrk`` case, half the flops),
    the block left of it by ``gemm``. Each strip is divided and cast once and
    the upper triangle mirrored, so the result is exactly symmetric. Float64
    work is about six budgets (~50 MB at ``n_ref=3000``) instead of an
    ``8 n k`` panel and ``8 n^2`` Gram. Buffers are allocated once (fresh
    per-chunk temporaries cost +200 MB RSS on macOS). Float32 accumulation
    could turn nearly null directions negative.
    """
    n, k = Z.shape
    rows = max(64, _LR_WORKSPACE_BYTES // (8 * n))
    width = 4 * rows
    gram = np.empty((n, n), dtype=np.float32)
    panel_buf = np.empty((n, min(width, k)))
    product = np.empty((min(rows, n), n))
    diag_buf = np.empty((min(rows, n), min(rows, n)))
    left_buf = np.empty((min(rows, n), n))
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        h = hi - lo
        diag, left = diag_buf[:h, :h], left_buf[:h, :lo]
        diag.fill(0.0)
        left.fill(0.0)
        for first in range(0, k, width):
            last = min(k, first + width)
            panel = panel_buf[:hi, :last - first]
            np.copyto(panel, Z[:hi, first:last])
            strip = panel[lo:hi]
            np.matmul(strip, strip.T, out=product[:h, :h])
            diag += product[:h, :h]
            if lo:
                np.matmul(strip, panel[:lo].T, out=product[:h, :lo])
                left += product[:h, :lo]
        diag /= n
        gram[lo:hi, lo:hi] = diag
        if lo:
            left /= n
            gram[lo:hi, :lo] = left
    del panel_buf, product, diag_buf, left_buf
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        gram[:lo, lo:hi] = gram[lo:hi, :lo].T
        block = gram[lo:hi, lo:hi]
        upper = np.triu_indices(hi - lo, 1)
        block[upper] = block.T[upper]
    return gram


def _dual_lr8_f32_eligible(Z, quantize, variance):
    """Whether an exact dual LR8 Gram may be solved in float32.

    Requires the formed-``R`` policy of :func:`lowrank_ld` (LR8,
    ``variance < 1``, a float32 panel of at least ``_LR8_F32_MIN_SIZE``) and a
    passed GIL-free ``ssyevd`` byte check. The self-check, not the thread
    count, keeps serial and pooled builds on the same solver and the same bytes.
    """
    return bool(
        quantize and variance < 1.0 and _HAVE_SCIPY
        and Z.dtype == np.float32 and Z.shape[0] >= _LR8_F32_MIN_SIZE
        and _gufunc_ssyevd_ok())


def _dual_lowrank_f32(Z, variance, max_rank, min_eig):
    """LR8 from the float32 dual Gram, or None when float32 is not sound.

    Rank is selected in float64, as on the float64 route. An ambiguous cutoff
    (:func:`_f32_cutoff_is_ambiguous`) or a LAPACK failure returns None.

    ``U = Z.T @ Q_r @ diag(col)`` with ``col = sqrt(wk / (n_ref w))`` at most
    ``1/sqrt(n_ref)`` (``wk`` PPCA-shifted), so there is no ``1/w`` blow-up.
    Standardized columns and unit eigenvectors put each entry within about
    ``n_ref * eps32`` (1.8e-4 at n_ref=3000), below the int8 step ``max|U|/127``
    (2.7e-3 on the calibrated blocks). Near-degenerate modes may rotate and
    columns may flip sign versus float64, so int8 codes are not entrywise
    comparable, but the approximation of ``R`` is.
    """
    n_ref, m = Z.shape
    gram = _dual_gram_f32(Z)
    try:
        w, Q = _full_eigh_f32(gram)
    except np.linalg.LinAlgError:
        return None
    del gram
    w = np.maximum(w[::-1].astype(np.float64), 0.0)
    total = float(w.sum())
    selected = _select_rank(w, total, variance, m)
    r = selected if max_rank is None else min(selected, int(max_rank))
    if _f32_cutoff_is_ambiguous(
            w, total, variance, r, variance_selected=(r == selected)):
        return None
    r = _drop_null_modes(w, r)
    wk = _ppca_eigenvalues(w, r, total, m, min_eig)
    col = np.sqrt(wk / (n_ref * np.maximum(w[:r], 1e-300))).astype(np.float32)
    # Top r eigenvectors, descending; BLAS cannot take the reversed stride.
    Qr = np.ascontiguousarray(Q[:, n_ref - r:][:, ::-1])
    del Q, w
    U = Z.T @ Qr
    U *= col
    del Qr
    return _finalize_lowrank(U, m, quantize=True)


def lowrank_ld_from_factor(Z, variance=0.99, max_rank=None, min_eig=1e-6, *,
                           quantize=False, method="exact", n_oversamples=10,
                           n_power_iter=3, random_state=None):
    """Build a :class:`LowRankLD` from the standardized panel ``Z``.

    ``exact`` eigensolves the smaller Gram (dual when ``n_ref < m``);
    ``randomized`` is Halko on ``Z`` without forming ``R``; ``auto`` switches
    at sketch size 896. Rank as in :func:`lowrank_ld`. Mathematically
    equivalent to the dense route, not bit-identical. Valid only for unridged
    LD. Parameters as in :func:`lowrank_ld`; ``Z`` is not modified.
    """
    Z = np.asarray(Z)
    if Z.ndim != 2 or Z.shape[0] == 0 or Z.shape[1] == 0:
        raise ValueError("Z must be a non-empty 2-D (n_ref, m) panel")
    rows = _factor_work_rows(Z.shape[1])
    for lo in range(0, Z.shape[0], rows):
        if not np.all(np.isfinite(Z[lo:lo + rows])):
            raise ValueError("Z must contain only finite values")
    _validate_sketch_controls(method, n_oversamples, n_power_iter)
    variance, max_rank, min_eig = _validate_lowrank_selection(
        variance, max_rank, min_eig)
    n_ref, m = Z.shape
    use_halko = (
        method == "randomized"
        or (method == "auto" and min(n_ref, m) >= _AUTO_SKETCH_MIN_SIZE))
    if use_halko:
        work_dtype = np.float32 if Z.dtype == np.float32 else np.float64
        Zf = np.asarray(Z, dtype=work_dtype)
        w, V, total = _halko_from_panel(
            Zf, variance, max_rank, n_oversamples=n_oversamples,
            n_power_iter=max(1, int(n_power_iter)),
            random_state=random_state)
        del Zf
        return _factor_from_spectrum(
            w, V, total, m, variance, max_rank, min_eig, quantize)
    if n_ref >= m:
        Zf = np.asarray(Z, dtype=np.float64)
        gram = Zf.T @ Zf
        gram /= n_ref
        _symmetrize_gram_inplace(gram)
        w, V, total = _exact_eigh_descending(gram, variance, max_rank, m)
        del gram, Zf
        return _factor_from_spectrum(
            w, V, total, m, variance, max_rank, min_eig, quantize)
    if _dual_lr8_f32_eligible(Z, quantize, variance):
        factor = _dual_lowrank_f32(Z, variance, max_rank, min_eig)
        if factor is not None:
            return factor
    # LR32, variance=1, float64 panels, small panels, no verified GIL-free
    # ssyevd, or an ambiguous float32 cutoff: the float64 dual solve.
    Zf = np.asarray(Z, dtype=np.float64)
    gram = Zf @ Zf.T                               # n_ref x n_ref, not m x m
    gram /= n_ref
    _symmetrize_gram_inplace(gram)
    w, Q = np.linalg.eigh(gram)
    del gram
    w = w[::-1]
    # BLAS cannot consume the reversed eigenvector stride; materialize it once.
    Q = np.ascontiguousarray(Q[:, ::-1])
    w = np.maximum(w, 0.0)
    total = w.sum()      # == trace(R): m less monomorphic (all-zero) columns
    r = _select_rank(w, total, variance, m)
    if max_rank is not None:
        r = min(r, int(max_rank))
    r = _drop_null_modes(w, r)
    wk = _ppca_eigenvalues(w, r, total, m, min_eig)
    # Eigenvectors of R are Z.T Q normalised by sqrt(n_ref * lambda); folding
    # sqrt(wk) back in gives the same shifted PPCA factor lowrank_ld returns.
    col = np.sqrt(wk / (n_ref * np.maximum(w[:r], 1e-300)))
    U = Zf.T @ Q[:, :r]
    U *= col
    del Zf, Q, w
    return _finalize_lowrank(U, m, quantize=quantize)


def block_diagonal_ld(blocks):
    """Assemble per-block dense LD matrices into one block-diagonal matrix.

    Blocks must tile ``0..m-1``. The dense float32 result permits one model with
    genome-wide hyperparameters; it preserves each block exactly.
    """
    try:
        blocks = list(blocks)
    except TypeError:
        raise ValueError("blocks must be a sequence of (LD, index) pairs") from None
    if not blocks:
        raise ValueError("blocks must cover at least one variant")
    normalized = []
    max_index = -1
    for item in blocks:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("each LD block must be an (LD, index) pair")
        corr_block, idx = item
        idx = np.asarray(idx)
        if (idx.ndim != 1 or idx.size == 0
                or not np.issubdtype(idx.dtype, np.integer)):
            raise ValueError("LD block indices must be non-empty integer vectors")
        idx = idx.astype(np.int64, copy=False)
        if np.any(idx < 0) or np.unique(idx).size != idx.size:
            raise ValueError("LD block indices must be unique and non-negative")
        dense = dense_ld(corr_block, dtype=np.float32)
        if dense.shape != (idx.size, idx.size):
            raise ValueError("LD block shape must match its index length")
        max_index = max(max_index, int(idx.max()))
        normalized.append((dense, idx))
    m = max_index + 1
    seen = np.zeros(m, dtype=bool)
    for _, idx in normalized:
        if np.any(seen[idx]):
            raise ValueError("LD block indices must not overlap or repeat")
        seen[idx] = True
    if not np.all(seen):
        raise ValueError("LD blocks must tile/cover every variant exactly once")
    blocks = sorted(normalized, key=lambda bi: int(bi[1][0]))
    R = np.zeros((m, m), dtype=np.float32)
    for corr_block, idx in blocks:
        R[np.ix_(idx, idx)] = corr_block
    return R


def _cost_diff_dense(corr, window, m):
    """Difference array whose prefix sum gives the per-boundary cut LD^2 (dense)."""
    diff = np.zeros(m + 1)
    for i in range(m):
        hi = i + window + 1
        if hi > m:
            hi = m
        for j in range(i + 1, hi):
            r = corr[i, j]
            r2 = r * r
            diff[i + 1] += r2
            diff[j + 1] -= r2
    return diff


_cost_diff_dense_jit = _jit(_cost_diff_dense)


def optimal_ld_blocks(corr, max_size, min_size=1, window=None):
    """Split a region into near-independent LD blocks (Privé 2022).

    Boundaries minimize additive squared-LD cut cost under size bounds, as in
    bigsnpr's ``snp_ldsplit`` (doi:10.1093/bioinformatics/btab519). The DP
    cost is exact when ``min_size >= window``. Returns ``(blocks, cost)`` with
    ``(start, end)`` boundaries tiling ``0..m``.
    """
    if window is None:
        window = max_size
    corr = dense_ld(corr, dtype=np.float64)
    m = corr.shape[0]
    diff = _cost_diff_dense_jit(corr, int(window), m)
    if m == 0:
        return [], 0.0
    cost_cut = np.cumsum(diff)[:m + 1]
    cost_cut[m] = 0.0                      # closing the final block costs nothing
    max_size = min(int(max_size), m)
    min_size = max(1, min(int(min_size), max_size))
    return ld_split_dp(cost_cut, m, max_size, min_size)


def ld_split_dp(cost_cut, m, max_size, min_size):
    """Minimum-cost block tiling of ``[0, m)`` given per-boundary cut costs.

    ``cost_cut[b]`` is discarded LD²; ``cost_cut[m]`` must be zero.
    Impossible size bounds raise.
    """
    # DP: E[b] = min cost to split [0, b) into valid blocks ending with a
    # boundary at b. Sliding-window minimum of E[a] over the allowed previous
    # boundaries a in [b - max_size, b - min_size].
    INF = np.inf
    E = np.full(m + 1, INF)
    E[0] = 0.0
    back = np.zeros(m + 1, dtype=np.int64)
    from collections import deque
    dq = deque()                           # indices a with increasing E[a]
    for b in range(1, m + 1):
        a_new = b - min_size
        if a_new >= 0 and E[a_new] < INF:
            while dq and E[dq[-1]] >= E[a_new]:
                dq.pop()
            dq.append(a_new)
        lo = b - max_size
        while dq and dq[0] < lo:
            dq.popleft()
        if dq:
            a = dq[0]
            E[b] = E[a] + cost_cut[b]
            back[b] = a

    # No valid tiling (e.g. min_size=4, max_size=5, m=7) leaves E[m] at INF,
    # and backtracking would silently return one block that violates max_size.
    if not np.isfinite(E[m]):
        raise ValueError(
            f"cannot tile {m} variants into blocks with "
            f"min_size={min_size}, max_size={max_size}; relax the bounds "
            "(e.g. lower min_size or raise max_size)")

    # Backtrack the boundaries.
    bounds = []
    b = m
    while b > 0:
        a = int(back[b])
        bounds.append((a, b))
        b = a
    bounds.reverse()
    return bounds, float(E[m])
