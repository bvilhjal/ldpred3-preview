"""Shared numeric helpers used across the LDpred3 modules.

Small, dependency-light utilities -- the input and fitted-effect validators,
the standard-normal CDF / inverse-CDF rational approximations, a per-block
``beta' R beta`` sum -- kept here so a module can reach one without importing
a heavier sibling, and so near-identical copies cannot drift apart.
"""
from __future__ import annotations

import contextvars
import os
import sys
from contextlib import contextmanager

import weakref

import numpy as np
from allelign._common import (finite_control as _finite_control,  # noqa: F401
                              integer_at_least as _integer_at_least,
                              validate_seed as _validate_seed)

from ._numba import (FAST_MATH, HAVE_NUMBA, _distinct_cache_key, _jit,
                     _jit_fastmath_nogil, _jit_nogil)
from .ld_repr import (LowRankLD, dequantize_ld, _Q8, _FLOAT_CORR_SCAN_COMPILED,
                      _float_corr_scan, _raise_float_corr_status, _row_sumsq,
                      _ridge_lowrank)


def _as_n_vector(n_eff, m):
    """Coerce ``n_eff`` into a length-``m`` positive float vector."""
    raw_n_eff = np.asarray(n_eff)
    if np.issubdtype(raw_n_eff.dtype, np.bool_):
        raise ValueError("n_eff must contain only finite positive values")
    try:
        n_eff = np.asarray(n_eff, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("n_eff must be a scalar or finite numeric vector") from None
    if n_eff.ndim == 0:
        n_eff = np.full(m, float(n_eff))
    elif n_eff.shape != (m,):
        raise ValueError(f"n_eff must be a scalar or length-{m} vector")
    if np.any(~np.isfinite(n_eff)) or np.any(n_eff <= 0):
        raise ValueError("n_eff must contain only finite positive values")
    return n_eff


def _finite_scalar(value):
    """Whether ``value`` is a finite, non-boolean numeric scalar."""
    try:
        return bool(not isinstance(value, (bool, np.bool_))
                    and np.ndim(value) == 0 and np.isfinite(float(value)))
    except (TypeError, ValueError, OverflowError):
        return False


def _fixed_maf_alpha(alpha):
    """Coerce the fixed MAF exponent for inference and the PRS pipeline."""
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha must be a finite numeric value")
    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("alpha must be a finite numeric value") from None
    if not np.isfinite(alpha):
        raise ValueError("alpha must be a finite numeric value")
    return alpha


def _check_h2_p(h2=None, p=None):
    """Validate heritability and causal-fraction hyper-parameters."""
    if h2 is not None and not (_finite_scalar(h2) and float(h2) > 0):
        raise ValueError("h2 must be a finite value > 0")
    if p is not None and not (_finite_scalar(p) and 0.0 < float(p) <= 1.0):
        raise ValueError("p must be a finite value in (0, 1]")


def _validate_h2_bounds(h2_bounds, h2_init):
    """``(lower, upper)`` as floats, with ``0 < lower <= h2_init <= upper``."""
    try:
        lo, hi = (float(x) for x in h2_bounds)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("h2_bounds must contain exactly two numbers") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo <= h2_init <= hi):
        raise ValueError("h2_bounds must satisfy 0 < lower <= h2_init <= upper")
    return lo, hi


def _validate_boolean_controls(**controls):
    """Reject truthy/falsy surrogates for controls that are genuinely boolean."""
    for name, value in controls.items():
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")


def _resolve_stochastic_seed(seed):
    """Return a validated explicit root seed, drawing one for ``None``."""
    seed = _validate_seed(seed)
    if seed is not None:
        return seed
    from .diagnostics import deterministic_chain_seeds
    return int(deterministic_chain_seeds(None, 1)[0])


def _validate_iterations(burn_in, num_iter, *, check_every=None):
    """Validate the common Gibbs-loop controls and return plain integers."""
    burn_in = _integer_at_least("burn_in", burn_in, 0)
    num_iter = _integer_at_least("num_iter", num_iter, 1)
    if check_every is None:
        return burn_in, num_iter
    return burn_in, num_iter, _integer_at_least("check_every", check_every, 1)


def _validate_funct_chains(n_chains, num_iter, seed):
    """Validate functional split-Rhat requirements before allocating fit state."""
    n_chains = _integer_at_least("n_chains", n_chains, 1)
    num_iter = _integer_at_least("num_iter", num_iter, 1)
    seed = _validate_seed(seed)
    if n_chains > 1:
        if num_iter % 2 or num_iter < 4:
            raise ValueError(
                "num_iter must be even and >= 4 when n_chains > 1 (basic "
                "split-Rhat needs two halves of at least two sweeps per chain)")
        if seed is None:
            raise ValueError(
                "seed must be an integer for deterministic multi-chain fits")
    return n_chains, seed


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _warn_at_caller(message, category=UserWarning):
    """Point outside the package even on Python < 3.12 without skip_file_prefixes."""
    import warnings
    prefix = _PKG_DIR + os.sep
    frame, level = sys._getframe(0), 1
    while frame is not None and (
            os.path.abspath(frame.f_code.co_filename).startswith(prefix)):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level if frame else 1)

# Pipeline (and tests) bind a qc_log here so a filtered warning still
# leaves the clipped count in qc_log["beta_hat_clip"], as the auto->funct
# switch does for qc_log["method"].
_beta_hat_clip_qc_log = contextvars.ContextVar(
    "ldpred3_beta_hat_clip_qc_log", default=None)


@contextmanager
def _beta_hat_clip_qc(qc_log):
    """Keep the largest clip count across nested fits, even if warnings are filtered."""
    if qc_log is not None:
        qc_log["beta_hat_clip"] = {"n_clipped": 0}
    token = _beta_hat_clip_qc_log.set(qc_log)
    try:
        yield
    finally:
        _beta_hat_clip_qc_log.reset(token)


def _validate_beta_hat(beta_hat, *, unit_scale=False):
    """Clip standardised effects to [-1, 1], leaving raw and fitted effects unscaled."""
    beta_hat = np.asarray(beta_hat, dtype=float)
    if beta_hat.ndim != 1:
        raise ValueError("beta_hat must be a one-dimensional vector")
    if not np.all(np.isfinite(beta_hat)):
        raise ValueError("beta_hat must contain only finite values")
    n_clip = 0
    if unit_scale:
        n_clip = int(np.count_nonzero(np.abs(beta_hat) > 1.0))
        if n_clip:
            _warn_at_caller(
                f"clipped |beta_hat| > 1 for {n_clip} variant"
                f"{'s' if n_clip != 1 else ''}; this usually means the "
                "input is on the wrong scale (likely unstandardized "
                "effects or wrong N)")
            beta_hat = np.clip(beta_hat, -1.0, 1.0)
    qc_log = _beta_hat_clip_qc_log.get() if n_clip else None
    if qc_log is not None:
        record = qc_log.setdefault("beta_hat_clip", {"n_clipped": 0})
        record["n_clipped"] = max(int(record.get("n_clipped", 0)), n_clip)
    return beta_hat


#: Row band of :func:`_int8_symmetric_kernel`; a multiple of 8. Its two
#: buffers take ``2 * 64 * k`` bytes; 64 is as fast as 128 or 256 at
#: k=256-8000, with half the workspace of 128.
_SYM_BAND = 64


def _int8_symmetric_kernel(arr, band):
    """Exact ``arr == arr.T`` for a C-contiguous square int8 matrix.

    Band ``ib`` copies rows ``ib:ib+band`` (from column ``ib``) and the matching
    columns into zero-padded rows of whole 8-byte words; each 8x8 byte tile is
    transposed in eight uint64 registers and XOR-compared with the other side's
    words, so the transpose is never read against its stride. Zero padding
    compares equal and every pair ``i <= j`` falls in exactly one band, so the
    verdict is the NumPy tile scan's.
    """
    k = arr.shape[0]
    n_words = (k + 7) // 8
    width = 8 * n_words
    height = min(band, width)
    a_buf = np.zeros((height, width), dtype=np.int8)
    b_buf = np.zeros((width, height), dtype=np.int8)
    wa = a_buf.reshape(height * width).view(np.uint64).reshape(
        height, n_words)
    wb = b_buf.reshape(width * height).view(np.uint64).reshape(
        width, height // 8)
    m1 = np.uint64(0x00FF00FF00FF00FF)
    m2 = np.uint64(0x0000FFFF0000FFFF)
    m4 = np.uint64(0x00000000FFFFFFFF)
    s8 = np.uint64(8)
    s16 = np.uint64(16)
    s32 = np.uint64(32)
    zero = np.uint64(0)
    for ib in range(0, k, band):
        na = min(band, k - ib)
        w = k - ib
        na8 = (na + 7) // 8
        w8 = (w + 7) // 8
        # Slice before indexing: an offset index defeats vectorisation of
        # these copies (0.27 against 0.02 ns per byte).
        for a in range(8 * na8):
            dst = a_buf[a]
            if a < na:
                src = arr[ib + a, ib:]
                for b in range(w):
                    dst[b] = src[b]
                for b in range(w, 8 * w8):
                    dst[b] = 0
            else:
                for b in range(8 * w8):
                    dst[b] = 0
        for b in range(8 * w8):
            dst = b_buf[b]
            if b < w:
                src = arr[ib + b, ib:]
                for a in range(na):
                    dst[a] = src[a]
                for a in range(na, 8 * na8):
                    dst[a] = 0
            else:
                for a in range(8 * na8):
                    dst[a] = 0
        bad = zero
        for c in range(w8):
            c0 = 8 * c
            for g in range(na8):
                r0 = 8 * g
                x0 = wa[r0, c]
                x1 = wa[r0 + 1, c]
                x2 = wa[r0 + 2, c]
                x3 = wa[r0 + 3, c]
                x4 = wa[r0 + 4, c]
                x5 = wa[r0 + 5, c]
                x6 = wa[r0 + 6, c]
                x7 = wa[r0 + 7, c]
                t = ((x0 >> s8) ^ x1) & m1; x1 ^= t; x0 ^= t << s8
                t = ((x2 >> s8) ^ x3) & m1; x3 ^= t; x2 ^= t << s8
                t = ((x4 >> s8) ^ x5) & m1; x5 ^= t; x4 ^= t << s8
                t = ((x6 >> s8) ^ x7) & m1; x7 ^= t; x6 ^= t << s8
                t = ((x0 >> s16) ^ x2) & m2; x2 ^= t; x0 ^= t << s16
                t = ((x1 >> s16) ^ x3) & m2; x3 ^= t; x1 ^= t << s16
                t = ((x4 >> s16) ^ x6) & m2; x6 ^= t; x4 ^= t << s16
                t = ((x5 >> s16) ^ x7) & m2; x7 ^= t; x5 ^= t << s16
                t = ((x0 >> s32) ^ x4) & m4; x4 ^= t; x0 ^= t << s32
                t = ((x1 >> s32) ^ x5) & m4; x5 ^= t; x1 ^= t << s32
                t = ((x2 >> s32) ^ x6) & m4; x6 ^= t; x2 ^= t << s32
                t = ((x3 >> s32) ^ x7) & m4; x7 ^= t; x3 ^= t << s32
                bad |= ((x0 ^ wb[c0, g]) | (x1 ^ wb[c0 + 1, g])
                        | (x2 ^ wb[c0 + 2, g]) | (x3 ^ wb[c0 + 3, g])
                        | (x4 ^ wb[c0 + 4, g]) | (x5 ^ wb[c0 + 5, g])
                        | (x6 ^ wb[c0 + 6, g]) | (x7 ^ wb[c0 + 7, g]))
        if bad != zero:
            return False
    return True


_int8_symmetric_jit = _jit_nogil(_int8_symmetric_kernel)

#: The word transpose reads byte ``b`` of a word as column ``b``: little-endian.
#: Only a compiled kernel is used (see :mod:`ldpred3._numba` on
#: ``NUMBA_DISABLE_JIT``); uncompiled it is over 100x slower than the tile scan.
_SYM_WORDS = bool(sys.byteorder == "little" and HAVE_NUMBA
                  and getattr(_int8_symmetric_jit, "targetoptions", None))


def _symmetric_int8(arr, tile=256):
    """Exact symmetry of an int8 LD block, tile by tile.

    ``np.array_equal(arr, arr.T)`` walks the transpose against its stride:
    110 ms on a 4096-wide block, and validation runs once per block per
    consumer (it took 15.5 s of a 22 s LD-score call). Tile against transposed
    tile visits each unordered pair once, the same verdict, in 29 ms. With
    compiled Numba a contiguous block (either order) takes
    :func:`_int8_symmetric_kernel`: 0.10-0.15 against 0.29-0.46 ns per element
    (k=256-8000) on an Apple M2 Pro, and 0.38-0.50 ns per element on a Zen 3
    Ryzen 7 7730U under Windows (k=8940-12455, mapped or resident alike).
    ``tile`` shapes only the NumPy route; the kernel's workspace is about
    ``2 * _SYM_BAND * k`` bytes whatever ``tile`` is, including the D8 tiled
    build's ``tile=width`` (``dense_tile_bytes`` budgets only the float32 Gram).
    """
    if (_SYM_WORDS and arr.dtype == np.int8 and arr.ndim == 2
            and arr.shape[0] == arr.shape[1]):
        view = (arr if arr.flags.c_contiguous
                else arr.T if arr.flags.f_contiguous else None)
        if view is not None:
            return bool(_int8_symmetric_jit(np.asarray(view), _SYM_BAND))
    n = arr.shape[0]
    for i in range(0, n, tile):
        for j in range(i, n, tile):
            if not np.array_equal(arr[i:i + tile, j:j + tile],
                                  arr[j:j + tile, i:i + tile].T):
                return False
    return True


def _dense_corr_is_well_formed(corr, *, tile=256):
    """Whether a dense payload satisfies the correlation-matrix invariants."""
    arr = np.asarray(corr)
    if (arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0
            or not np.issubdtype(arr.dtype, np.number)
            or np.issubdtype(arr.dtype, np.complexfloating)):
        return False
    if arr.dtype == np.int8:
        # A reduction avoids a second k x k boolean allocation. At the block
        # widths where D8 matters most, that temporary can itself be GiB-sized.
        return (arr.min() != -128
                and np.all(np.diag(arr) == 127)
                and _symmetric_int8(arr, tile=tile))
    status = _float_corr_scan(arr)
    if status is not None:
        return status == 0
    if not np.allclose(np.diag(arr), 1.0, rtol=1e-5, atol=1e-5):
        return False
    for start in range(0, arr.shape[0], tile):
        rows = arr[start:start + tile]
        if (not np.all(np.isfinite(rows))
                or np.any(np.abs(rows) > 1.0001)
                or not np.allclose(
                    rows, arr[:, start:start + tile].T,
                    rtol=1e-5, atol=1e-6)):
            return False
    return True


def _quantize_dense(corr, *, reuse=False):
    """Return D8 for a well-formed dense correlation matrix, or ``None``.

    ``reuse=True`` may use a writable C-contiguous float32 input as disposable
    workspace. The default never modifies the caller's array.

    Entrywise ``round(127 R)`` is not PSD-preserving: a D8 step is much larger
    than float32 noise. Storage validity does not establish a covariance or
    a proper independent-Gibbs posterior. Runaway and fitted-effect checks
    detect some failures, but a finite chain can pass every mixing check on
    indefinite LD. Inference records LD validity separately.
    """
    if not _dense_corr_is_well_formed(corr):
        return None
    source = np.asarray(corr)
    # LD construction never reads its fresh float32 Gram after quantisation;
    # reusing it drops one k x k float32 matrix from the D8 peak (9*k^2 ->
    # 5*k^2 bytes). An unsuitable source is copied even when reuse is requested.
    if (reuse and source.dtype == np.float32 and source.flags.c_contiguous
            and source.flags.writeable):
        R = source
    else:
        R = np.array(corr, dtype=np.float32, copy=True, order="C")
    np.clip(R, -1.0, 1.0, out=R)
    np.multiply(R, _Q8, out=R)
    np.rint(R, out=R)
    Q = R.astype(np.int8)
    if Q.shape[0] > 0:
        np.fill_diagonal(Q, int(_Q8))
        # Well-formedness admits float asymmetry up to 1e-5, so a pair that
        # straddles a rounding boundary (0.5 against 0.49999997) would give
        # codes 64 and 63, which D8 validation rejects. Keep the upper
        # triangle, as the tiled D8 build does; a no-op for symmetric input.
        _mirror_upper_int8(Q)
    return Q


def _mirror_upper_int8(Q, tile=256):
    """Copy the strict upper triangle of square ``Q`` onto its lower, in place.

    One triangular mask serves all diagonal tiles.
    """
    n = Q.shape[0]
    rows = np.arange(min(n, tile))
    lower = rows[:, None] > rows
    for i in range(0, n, tile):
        stop = min(n, i + tile)
        diag = Q[i:stop, i:stop]
        width = stop - i
        np.copyto(diag, diag.T, where=lower[:width, :width])
        for j in range(stop, n, tile):
            Q[j:j + tile, i:stop] = Q[i:stop, j:j + tile].T
    return Q


#: Attribute on a read-only ``np.memmap`` holding the views that passed the
#: full dense check (:func:`_record_valid_mapped_view`).
_VALID_VIEWS_ATTR = "_ldpred3_valid_views"


def _mapped_view_key(arr):
    """``(mapping, key)`` for a read-only view of a read-only ``np.memmap``.

    ``None`` for anything else: writable arrays, copies, user buffers and
    writable or copy-on-write mappings. NumPy collapses a view's ``base`` to
    the memmap that owns the mapping; the key locates the view in it by byte
    offset, shape, strides and dtype, so ``list()`` copies of a block list
    and ``np.asarray`` views still match while a transposed or strided view
    of the same bytes does not.
    """
    if not isinstance(arr, np.ndarray) or arr.flags.writeable:
        return None
    root, base = None, arr
    while isinstance(base, np.ndarray):
        if isinstance(base, np.memmap):
            root = base
        base = base.base
    if (root is None or getattr(root, "mode", None) != "r"
            or root.flags.writeable):
        return None
    offset = (arr.__array_interface__["data"][0]
              - root.__array_interface__["data"][0])
    return root, (offset, arr.shape, arr.strides, arr.dtype.str)


def _record_valid_mapped_view(arr):
    """Remember that a read-only mapped dense block passed the full LD check.

    Called only after :func:`ldpred3.ld._validate_correlation_payload` (cache
    load with ``validate="full"``) or for a principal subset gathered from a
    block already remembered. The verdict lives on the mapping, so it ends
    with it. Writable inputs are never remembered: they could change after
    the check. A backing file rewritten under an open mapping would stale it,
    which :class:`ldpred3.ld.PreparedLDCache` already forbids.
    """
    found = _mapped_view_key(arr)
    if found is None:
        return False
    root, key = found
    views = getattr(root, _VALID_VIEWS_ATTR, None)
    if views is None:
        views = set()
        setattr(root, _VALID_VIEWS_ATTR, views)
    views.add(key)
    return True


def _known_valid_mapped_view(arr):
    """Whether ``arr`` is a view :func:`_record_valid_mapped_view` remembered."""
    found = _mapped_view_key(arr)
    if found is None:
        return False
    root, key = found
    return key in getattr(root, _VALID_VIEWS_ATTR, ())


def _record_valid_mapped_lr8(corr):
    """Certify this exact pair of readonly mapped factor and residual views."""
    if corr.U.dtype != np.int8:
        return
    factor = _mapped_view_key(corr.U)
    residual = _mapped_view_key(corr.residual_diag)
    if factor is not None and residual is not None:
        corr._mapped_lr8_validation = (
            weakref.ref(factor[0]), factor[1], weakref.ref(residual[0]),
            residual[1], corr.m, corr.scale)


def _known_valid_mapped_lr8(corr):
    known = getattr(corr, "_mapped_lr8_validation", None)
    if known is None or not isinstance(corr.scale, (float, np.floating)):
        return False
    froot, fkey, droot, dkey, m, scale = known
    if corr.m != m or corr.scale != scale:
        return False
    factor = _mapped_view_key(corr.U)
    residual = _mapped_view_key(corr.residual_diag)
    return (factor is not None and factor[0] is froot() and factor[1] == fkey
            and residual is not None and residual[0] is droot() and residual[1] == dkey)


def _validate_ld_shape(corr, m):
    """Validate the shape and correlation invariants assumed by LD consumers.

    Read-only mapped dense and LR8 blocks that passed full cache validation
    reuse the verdict for their exact mapped views.
    """
    if isinstance(corr, LowRankLD):
        U = np.asarray(corr.U)
        if U.ndim != 2 or corr.m != m or U.shape[0] != m:
            raise ValueError(
                f"LowRankLD must have {m} rows and m={m}; got U{U.shape}, "
                f"m={corr.m}")
        if _known_valid_mapped_lr8(corr):
            return
        if U.dtype == np.int8:
            if U.min() == -128:
                raise ValueError("LR8 factor contains out-of-range -128 values")
        elif not np.all(np.isfinite(U)):
            raise ValueError("LD must contain only finite values")
        if not np.isfinite(corr.scale) or corr.scale <= 0.0:
            raise ValueError("LowRankLD scale must be a finite value > 0")
        if U.dtype != np.int8 and corr.scale != 1.0:
            raise ValueError("float LowRankLD requires scale=1")
        residual = np.asarray(corr.residual_diag)
        if (residual.shape != (m,) or not np.all(np.isfinite(residual))
                or np.any(residual < -2e-5)):
            raise ValueError(
                "LowRankLD residual_diag must be a finite non-negative length-m vector")
        norm2 = corr.scale * corr.scale * _row_sumsq(U)
        if not np.allclose(norm2 + residual, 1.0, rtol=2e-5, atol=2e-5):
            raise ValueError(
                "LowRankLD factor and residual_diag must sum to unit diagonal")
        return
    arr = np.asarray(corr)
    if arr.ndim != 2 or arr.shape != (m, m):
        raise ValueError(f"LD must have shape ({m}, {m}); got {arr.shape}")
    if (not np.issubdtype(arr.dtype, np.number)
            or np.issubdtype(arr.dtype, np.complexfloating)):
        raise ValueError("LD must contain real numeric correlations")
    if _known_valid_mapped_view(arr):
        return
    # Integer arrays skip `np.isfinite` below: always true, yet it allocates a
    # k x k boolean (10.9 ms per 4096-wide int8 block, ~1.6 s over the shipped
    # reference).
    status = _float_corr_scan(arr)
    if status is not None:
        _raise_float_corr_status(
            status, "LD must contain only finite values",
            "LD must be symmetric", "LD diagonal must equal one",
            "LD correlations must lie in [-1, 1]")
        return
    if (not np.issubdtype(arr.dtype, np.integer)
            and not np.all(np.isfinite(arr))):
        raise ValueError("LD must contain only finite values")
    if m == 0:
        return
    if arr.dtype == np.int8:
        if arr.min() == -128:
            raise ValueError("int8 LD contains out-of-range -128 values")
        if not _symmetric_int8(arr):
            raise ValueError("LD must be symmetric")
        if not np.all(np.diag(arr) == 127):
            raise ValueError("int8 LD diagonal must equal 127")
        # Storage validity only: neither D8 nor D32 is checked for PSD here
        # (see _quantize_dense).
        return
    # Row-band scan, not np.allclose(arr, arr.T), whose temporaries were ~3x
    # the matrix at m=3000: see ld_repr._validate_dense_corr.
    for i in range(0, m, 256):
        if not np.allclose(arr[i:i + 256], arr[:, i:i + 256].T,
                           rtol=1e-5, atol=1e-6):
            raise ValueError("LD must be symmetric")
    if not np.allclose(np.diag(arr), 1.0, rtol=1e-5, atol=1e-5):
        raise ValueError("LD diagonal must equal one")
    if np.any(np.abs(arr) > 1.0001):
        raise ValueError("LD correlations must lie in [-1, 1]")


def _validated_block_index(item, m, seen, contiguous):
    """One cover item's ``(LD, int64 index)``, after the index checks alone."""
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise ValueError("each LD block must be an (LD, index) pair")
    corr, idx = item
    idx = np.asarray(idx)
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(
            "each LD block index must be a one-dimensional integer array")
    idx = idx.astype(np.int64, copy=False)
    if idx.size == 0:
        raise ValueError("LD blocks must not be empty")
    if np.any((idx < 0) | (idx >= m)):
        raise ValueError("LD block indices are outside the effect vector")
    if np.unique(idx).size != idx.size or np.any(seen[idx]):
        raise ValueError("LD block indices must not overlap or repeat")
    if contiguous and not np.array_equal(
            idx, np.arange(int(idx[0]), int(idx[0]) + idx.size)):
        raise ValueError("each LD block index must be contiguous and increasing")
    return corr, idx


def _ld_check_pools(corr):
    """Whether :func:`_validate_ld_shape` checks ``corr`` GIL-free and lean.

    True for low-rank factors (O(k * rank) work) and for dense blocks whose
    O(k^2) scan is compiled and allocates no k x k temporary: int8 under the
    word-transpose symmetry kernel, float32/float64 under the fused float
    scan. NumPy fallbacks allocate block-sized temporaries, which a pool would
    multiply by its worker count.
    """
    if isinstance(corr, LowRankLD):
        return True
    try:
        arr = np.asarray(corr)
    except Exception:                   # the check itself reports it
        return False
    if arr.ndim != 2:
        return False
    if arr.dtype == np.int8:
        return _SYM_WORDS
    return _FLOAT_CORR_SCAN_COMPILED and arr.dtype in (np.float32, np.float64)


def _validate_blocks(blocks, m, *, contiguous=False, validate_ld=None, ncores=1):
    """Validate an exact, non-overlapping LD-block cover of ``0..m-1``.

    Returns blocks with integer index arrays. ``contiguous=True`` additionally
    enforces consecutive indices within each block for kernels and cache formats
    that address a block by its first index plus an offset. ``validate_ld``
    replaces the per-block :func:`_validate_ld_shape` check.

    ``ncores > 1`` runs the default per-block LD checks in a thread pool when
    every block's check is compiled, GIL-free and free of k x k temporaries
    (:func:`_ld_check_pools`); otherwise they stay serial. The index checks
    stay serial, and an invalid cover raises exactly the error the serial
    loop raises: the first failing LD check before the first index error,
    since every block before that index error is valid.
    """
    try:
        blocks = list(blocks)
    except TypeError:
        raise ValueError("blocks must be a sequence of (LD, index) pairs") from None
    if m < 1 or not blocks:
        raise ValueError("blocks must cover at least one variant")
    seen = np.zeros(m, dtype=bool)
    out = []
    index_error = None
    for item in blocks:
        try:
            corr, idx = _validated_block_index(item, m, seen, contiguous)
        except Exception as exc:        # raised after the LD checks before it
            index_error = exc
            break
        seen[idx] = True
        out.append((corr, idx))
    check = validate_ld or _validate_ld_shape
    workers = 1
    if (ncores > 1 and len(out) > 1 and validate_ld is None
            and all(_ld_check_pools(corr) for corr, _idx in out)):
        workers = min(int(ncores), len(out))
    if workers <= 1:
        for corr, idx in out:
            check(corr, idx.size)
    else:
        def run(item):
            try:
                check(item[0], item[1].size)
            except Exception as exc:
                return exc
            return None

        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            for exc in executor.map(run, out):
                if exc is not None:
                    raise exc
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    if index_error is not None:
        raise index_error
    if not np.all(seen):
        raise ValueError("LD blocks must tile/cover every variant exactly once")
    return out


def _block_indexer(idx):
    """Return a zero-copy slice for a contiguous block, else its index array."""
    idx = np.asarray(idx)
    start = int(idx[0])
    stop = start + idx.size
    # Validation has already established unique integer indices. Endpoints and
    # monotonicity therefore prove contiguity with only a small boolean work
    # vector, rather than allocating another length-k int64 arange.
    if (int(idx[-1]) + 1 == stop
            and (idx.size == 1 or np.all(idx[1:] > idx[:-1]))):
        return slice(start, stop)
    return idx


def _stable_postp(log_odds):
    """P(causal) = 1 / (1 + exp(log_odds)) for null-vs-causal ``log_odds``; the ``exp`` argument stays non-positive, so it cannot overflow."""
    if log_odds >= 0.0:
        e = np.exp(-log_odds)
        return e / (1.0 + e)
    return 1.0 / (1.0 + np.exp(log_odds))


_stable_postp = _jit(_stable_postp)


def _prep_corr(corr, shrink_corr):
    corr = dequantize_ld(corr)
    if isinstance(corr, LowRankLD):
        raise TypeError("a single LowRankLD is not a dense matrix; pass it as "
                        "[(corr, np.arange(corr.m))] to stream the compact block")
    corr = np.ascontiguousarray(corr, dtype=np.float32)
    if shrink_corr != 1.0:
        corr = corr * np.float32(shrink_corr)
        np.fill_diagonal(corr, np.float32(1.0))
    return corr


def _prep_blocks(blocks, shrink_corr):
    """Prepare streaming blocks; low-rank shrinkage keeps its compact factor."""
    if shrink_corr != 1.0 and any(
            not isinstance(R, LowRankLD) and np.asarray(R).dtype == np.int8
            for R, _ in blocks):
        raise ValueError("shrink_corr != 1 is not supported for int8-quantised "
                         "dense LD blocks; use float dense or low-rank LD")
    out = []
    for R, idx in blocks:
        if isinstance(R, LowRankLD):
            # Compact factor stays compact (int8 included): the low-rank
            # sweep works on the factor directly with row scales.
            out.append((_ridge_lowrank(R, 1.0 - shrink_corr), np.asarray(idx)))
            continue
        if np.asarray(R).dtype == np.int8:
            # Dense int8 stays int8 (a quarter of float32): the dense sweep
            # dequantises on the fly via its ``scale`` argument.
            out.append((np.ascontiguousarray(R, dtype=np.int8),
                        np.asarray(idx)))
            continue
        R = np.ascontiguousarray(dequantize_ld(R), dtype=np.float32)
        if shrink_corr != 1.0:
            R = R * np.float32(shrink_corr)
            np.fill_diagonal(R, np.float32(1.0))
        out.append((R, np.asarray(idx)))
    return out


def _lowrank_projection(U, b, out):
    """``out = U.T @ b`` in float64, row by row, reading ``U`` (int8) directly."""
    for c in range(out.shape[0]):
        out[c] = 0.0
    for j in range(U.shape[0]):
        bj = b[j]
        if bj != 0.0:
            for c in range(U.shape[1]):
                out[c] += U[j, c] * bj


_lowrank_projection_jit = _jit_nogil(_lowrank_projection)


def _int8_quadratic_form(R, b):
    """``sum_i b_i sum_j R[i, j] b_j`` in float64, reading int8 ``R`` directly.

    The whole matrix is read in row order, so no symmetry is assumed. ``b``
    must be finite: int8 cannot hold a non-finite entry, which is what makes
    the fast-math reduction (see :func:`_block_genetic_variance`) safe here.
    """
    total = 0.0
    k = b.shape[0]
    for i in range(k):
        acc = 0.0
        for j in range(k):
            acc += R[i, j] * b[j]
        total += b[i] * acc
    return total


# Fast math lets LLVM vectorise the int8 dot. Numba caches by function,
# so strict and fast arithmetic need distinct keys.
_int8_quadratic_form_jit = (_jit_fastmath_nogil if FAST_MATH else _jit_nogil)(
    _distinct_cache_key(_int8_quadratic_form, "__fm" + str(int(FAST_MATH))))

# Compiled, not merely importable: NUMBA_DISABLE_JIT keeps HAVE_NUMBA but
# returns plain functions, whose loops are 100x the chunked NumPy route.
_INT8_QUADRATIC_FORM_COMPILED = bool(
    HAVE_NUMBA and getattr(_int8_quadratic_form_jit, "targetoptions", None))
_LOWRANK_PROJECTION_COMPILED = bool(
    HAVE_NUMBA and getattr(_lowrank_projection_jit, "targetoptions", None))


def _compiled_genetic_variance(R):
    """Whether :func:`_block_genetic_variance` reduces ``R`` without BLAS.

    True for low-rank factors and for D8 blocks, given compiled kernels and
    finite effects (non-finite effects take the chunked BLAS route).
    """
    if isinstance(R, LowRankLD):
        return _LOWRANK_PROJECTION_COMPILED
    arr = np.asarray(R)
    return _INT8_QUADRATIC_FORM_COMPILED and arr.dtype == np.int8 and arr.ndim == 2


def _block_genetic_variance(R, idx, beta):
    """Compute one block's β′Rβ without expanding compact LD.

    Compiled LR and finite D8 reductions differ from chunked BLAS only in
    summation order, covered by the fitted-effect tolerance. Dense floats
    and D8 with non-finite effects use BLAS to propagate NaN and infinity.
    """
    idx = np.asarray(idx)
    b = beta[_block_indexer(idx)]
    if isinstance(R, LowRankLD):
        U = np.asarray(R.U)
        projection = np.zeros(U.shape[1], dtype=float)
        if _LOWRANK_PROJECTION_COMPILED:
            _lowrank_projection_jit(U, np.ascontiguousarray(b, dtype=float),
                                    projection)
        else:
            for start in range(0, U.shape[0], 256):
                stop = min(start + 256, U.shape[0])
                rows = np.asarray(U[start:stop], dtype=float)
                projection += rows.T @ b[start:stop]
        projection *= float(R.scale)
        return float(np.sum(projection ** 2)
                     + np.sum(b ** 2 * R.residual_diag))
    arr = np.asarray(R)
    if (_INT8_QUADRATIC_FORM_COMPILED and arr.dtype == np.int8 and arr.ndim == 2
            and arr.shape == (b.shape[0], b.shape[0])
            and np.all(np.isfinite(b))):
        return float(_int8_quadratic_form_jit(
            arr, np.ascontiguousarray(b, dtype=float)) / _Q8)
    rb = np.empty(b.shape[0], dtype=float)
    for start in range(0, arr.shape[0], 256):
        stop = min(start + 256, arr.shape[0])
        rows = np.asarray(arr[start:stop], dtype=float)
        rb[start:stop] = rows @ b
    scale = 1.0 / _Q8 if arr.dtype == np.int8 else 1.0
    return float(scale * (b @ rb))


def _genetic_variance_workers(blocks, ncores, finite=True):
    """Threads for a block pool over :func:`genetic_variance`, or 1.

    Each block's reduction is independent work that releases the GIL. A cover
    whose every block is reduced by a compiled kernel (D8, LR8, LR32; see
    :func:`_compiled_genetic_variance`) calls no BLAS and always pools, given
    ``finite`` effects. Float dense blocks, and D8 blocks with non-finite
    effects, use BLAS, whose concurrent calls reproduce the serial bits only
    on a single-threaded, reentrant BLAS -- the same gate as the
    ``method='inf'`` block pool.
    """
    if ncores <= 1 or len(blocks) < 2:
        return 1
    workers = min(int(ncores), len(blocks))
    try:
        compiled = finite and all(
            _compiled_genetic_variance(item[0]) for item in blocks)
    except (TypeError, IndexError, KeyError):
        compiled = False            # malformed items fail in the reduction
    if compiled:
        return workers
    from .ld import _blas_pool_safe
    return workers if _blas_pool_safe(lowrank=False) else 1


def genetic_variance(blocks, beta, ncores=1):
    """Per-block genetic variance ``β' R β`` from fitted effects.

    ``blocks`` is ``[(R, idx), ...]`` and ``beta`` the genome-wide effect
    vector; returns one ``βᵀ R β`` per block (their sum is the global
    ``βᵀ R β``). Compact representations are never widened wholesale, so an
    output postcondition does not undo D8/LR8's memory bound merely to
    calculate one scalar: compiled, D8 and low-rank blocks are read in place
    (:func:`_block_genetic_variance`); float LD, and every block without
    Numba, is reduced in 256-row float64 chunks.

    ``ncores > 1`` evaluates blocks in a thread pool when no block needs BLAS
    (:func:`_genetic_variance_workers`) or BLAS is pinned to one reentrant
    thread, otherwise serially. Every block keeps its own arithmetic and its
    slot in the result, so the values are bit-identical to the serial pass.
    The gate itself costs about 2 ms per call. Each worker on the chunked
    route holds its own 256-row float64 chunk, so the transient workspace
    grows to about ``workers * 2048 * k`` bytes for the widest such block,
    against ``2048 * k`` serially.
    """
    beta = np.asarray(beta, dtype=float)
    blocks = list(blocks)
    ncores = _integer_at_least("ncores", ncores, 1)
    finite = ncores <= 1 or len(blocks) < 2 or bool(np.all(np.isfinite(beta)))
    workers = _genetic_variance_workers(blocks, ncores, finite)
    if workers == 1:
        return np.asarray([_block_genetic_variance(R, idx, beta)
                           for R, idx in blocks])

    def one(item):
        # Unpack as the serial comprehension does, so a malformed item raises
        # the same ValueError on either route.
        R, idx = item
        return _block_genetic_variance(R, idx, beta)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as executor:
        local = list(executor.map(one, blocks))
    return np.asarray(local)


def _genetic_variance_tolerance(m, norm2):
    """Numerical allowance for a represented-LD quadratic form.

    Dense correlation payloads are stored in float32. The quadratic form is
    accumulated after exact widening to float64, so its reduction allowance
    should scale with float64 roundoff -- not with
    ``eps(float32) * m``, which would admit eigenvalues around ``-1e-3`` at the
    default block width. ``||b||_1^2`` bounds the absolute bilinear sum when
    correlations lie in [-1, 1].
    """
    m = max(int(m), 1)
    # Cast NumPy scalars to Python float before combining them with ``norm2``.
    # NumPy scalar-promotion rules can otherwise keep the float32 epsilon's
    # dtype and overflow a large-but-finite representation allowance.
    eps64 = float(np.finfo(np.float64).eps)
    eps32 = float(np.finfo(np.float32).eps)
    gamma_m = (m * eps64) / max(1.0 - m * eps64, eps64)
    representation = 2.0 * eps32 * norm2
    reduction = 8.0 * gamma_m * norm2 * m  # ||b||_1^2 <= m ||b||_2^2
    return float(representation + reduction)


def _validate_fitted_effects(corr, beta, model, *, _variances_out=None,
                             _include_near_zero=False):
    """Single-matrix form of :func:`validate_block_fitted_effects`.

    A negative ``beta.T @ R @ beta`` is the divergence check: indefinite D8
    can yield finite effects around 5e5–6e5 that a finiteness check accepts.
    The tolerance is representation roundoff, not a negative eigendirection.
    """
    beta = np.asarray(beta, dtype=float)
    return validate_block_fitted_effects(
        [(corr, np.arange(beta.size, dtype=np.int64))], beta, model=model,
        _variances_out=_variances_out, _include_near_zero=_include_near_zero)


def validate_block_fitted_effects(blocks, beta, model="fit", *,
                                  _block_variances=None, ncores=1,
                                  _variances_out=None, _include_near_zero=False):
    """Validate finite fitted effects against every represented LD block.

    ``blocks`` is the canonical ``[(R, idx), ...]`` block cover used by
    LDpred3, where ``R`` may be D32, D8, LR32, or LR8 and ``idx`` selects the
    corresponding elements of the genome-wide ``beta`` vector.  The function
    rejects a materially negative ``beta[idx].T @ R @ beta[idx]`` *in each
    block*: summing first would let a valid positive block conceal an invalid
    negative one.  D8 and low-rank payloads are read in place by compiled
    kernels, or widened in row chunks without Numba, never densified, so this
    output postcondition preserves their memory bound.

    The input block cover itself is assumed to have already passed the normal
    LDpred3/GWFM block validation.  On success the finite float64 effect vector
    is returned; a float64 input array is returned without copying.
    ``ncores`` is passed to :func:`genetic_variance` (identical values).
    """
    # Two passes traverse the cover, so list a generator once (descriptors
    # only, never another LD payload).
    blocks = list(blocks)
    beta = np.asarray(beta, dtype=float)
    if beta.ndim != 1 or not np.all(np.isfinite(beta)):
        raise FloatingPointError(f"{model} produced non-finite fitted effects")
    # ``_block_variances``: multi-chain inference passes the blockwise
    # reductions its fitted-range filter already formed, so no chain streams
    # the LD cover again; all acceptance logic stays here.
    values = (genetic_variance(blocks, beta, ncores=ncores)
              if _block_variances is None
              else np.asarray(_block_variances, dtype=float))
    if values.shape != (len(blocks),):
        raise RuntimeError(
            "internal fitted-effect variances do not match the LD block cover")
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            f"{model} produced a non-finite genetic variance")
    reported = []
    for value, (_, idx) in zip(values, blocks):
        b = beta[_block_indexer(idx)]
        with np.errstate(over="ignore", invalid="ignore"):
            norm2 = float(b @ b)
        if not np.isfinite(norm2):
            raise FloatingPointError(
                f"{model} produced effects whose squared norm exceeds "
                "representable float64 range")
        tolerance = _genetic_variance_tolerance(
            b.shape[0], max(norm2, np.finfo(float).tiny))
        if value < -tolerance:
            raise FloatingPointError(
                f"{model} produced negative genetic variance ({value:.6g}); "
                "LD is not positive semidefinite or the fit diverged")
        # Why ldpred3_by_blocks may reuse this value instead of reducing the
        # block again from its copy of the effects: both reductions see the same
        # widened entries and effects, differing only in summation order (BLAS
        # blocking or a compiled kernel's vectorised order; an ulp or two). Any
        # order lies within ~``3 * gamma_k * ||b||_1**2`` of the exact form
        # (entries <= 1.0001), under the tolerance's reduction term
        # ``8 * gamma_k * k * ||b||_2**2 >= 8 * gamma_k * ||b||_1**2``. So a value
        # >= tolerance makes the second reduction provably positive too, and
        # reuse accepts and rejects exactly the covers it would. Values inside +/-tolerance
        # (zero effects, say) are normally reduced again by the caller. A
        # deliberately transformed working LD opts into all accepted values:
        # the outer block driver must not substitute its original LD there.
        reported.append(float(value) if _include_near_zero or value >= tolerance else None)
    if _variances_out is not None:
        _variances_out.extend(reported)
    return beta


# Standard-normal CDF / inverse CDF (NumPy-only rational approximations).
def norm_cdf(x):
    """Standard-normal CDF (Abramowitz & Stegun 7.1.26 erf approximation)."""
    z = np.asarray(x, dtype=float) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(z))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
            + t * (-1.453152027 + t * 1.061405429))))
    erf = np.sign(z) * (1.0 - poly * np.exp(-z * z))
    return 0.5 * (1.0 + erf)


# Acklam's rational approximation to the standard-normal inverse CDF.
_ACKLAM_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_ACKLAM_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01)
_ACKLAM_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_ACKLAM_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00)


def norm_ppf(p, clip=True):
    """Standard-normal inverse CDF (Acklam's rational approximation).

    With ``clip`` (the default) ``p`` is confined to ``[1e-12, 1 - 1e-12]`` before
    the approximation, guarding ``log(0)`` at the tails.
    """
    p = np.asarray(p, dtype=float)
    if clip:
        p = np.clip(p, 1e-12, 1 - 1e-12)
    a, b, c, d = _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D
    plow, phigh = 0.02425, 1 - 0.02425
    z = np.empty_like(p)
    lo = p < plow
    hi = p > phigh
    mid = ~(lo | hi)
    if np.any(lo):
        q = np.sqrt(-2 * np.log(p[lo]))
        z[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if np.any(hi):
        q = np.sqrt(-2 * np.log(1 - p[hi]))
        z[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        z[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
                 (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return z


def norm_isf(q, clip=True):
    """Inverse survival function: ``z`` such that ``P(Z > z) = q``."""
    # By symmetry, retain q even when 1 - q rounds to one.
    z = norm_ppf(q, clip=clip)
    np.negative(z, out=z)
    return z


# Auto and funct share counter draws without importing each other's kernels.
# The formulas, the stream key and the bit-identity claim (for a fixed block
# partition, any thread count, block schedule, serial/parallel twin, grouping or
# payload; slot sums in _sum_sweep_blocks) are docs/algorithm.md section 5,
# "Random streams". ``mix64`` is the SplitMix64 finaliser (Steele, Lea & Flood
# 2014; Stafford's Mix13 constants); SplitMix64 on an odd-gamma counter passes
# BigCrush, and every sweep/domain starts at an independent mixed 64-bit
# offset, so two streams overlap only if two of ~m * sweeps counters collide in
# 2**64.
#
# 1e6 uniforms/normals pass KS against U(0,1)/N(0,1) (p=0.28/0.85); adjacent
# 1000-variant blocks, adjacent sweeps and the two domains correlate at
# |r| <= 2e-3 (SE 1e-3). The in-kernel draws made D8 fits 18-38% faster.
_RNG_GAMMA = 0x9E3779B97F4A7C15          # odd golden-ratio increment
_RNG_M1 = 0xBF58476D1CE4E5B9
_RNG_M2 = 0x94D049BB133111EB
_RNG_NORMAL_DOMAIN = 0xD1B54A32D192ED03  # separates the lazy-normal counters
_MASK64 = (1 << 64) - 1
_TWO_M53 = 1.0 / 9007199254740992.0      # 2**-53


def _new_stream_key(rng):
    """One 64-bit stream key drawn from the driver's seeded Generator.

    Drawn once, before any hyper-parameter draw, so the per-variant counter
    stream is fixed by the seed alone, whatever number of later ``rng`` draws
    (``p``, ``v``, bootstrap indices) the selected update makes.
    """
    return int(rng.integers(0, 1 << 64, dtype=np.uint64))


# Numba wraps uint64 arithmetic silently. Use Python ints outside the JIT
# (NumPy scalars warn on overflow) and reduce modulo 2**64 before each shift.
_word = np.uint64 if HAVE_NUMBA and not sys.modules["numba"].config.DISABLE_JIT else int


def _mix64_py(z):
    """SplitMix64 finaliser, also compiled for the sweep kernels."""
    z = z & _MASK64
    z = ((z ^ (z >> 30)) * _RNG_M1) & _MASK64
    z = ((z ^ (z >> 27)) * _RNG_M2) & _MASK64
    return z ^ (z >> 31)


_mix64 = _jit(_mix64_py)


@_jit
def _ctr_uniform(key, j):
    """U[0, 1) with 53 random bits for counter ``j`` under ``key``."""
    z = _mix64(_word(key) + (_word(j) + _word(1)) * _RNG_GAMMA)
    return float(z >> 11) * _TWO_M53


@_jit
def _ctr_normal(key, j):
    """N(0, 1) for counter ``j`` via Box-Muller on two disjoint counters."""
    base = _mix64(_word(key) ^ _RNG_NORMAL_DOMAIN)
    c = _word(2) * _word(j) + _word(1)
    z1 = _mix64(base + c * _RNG_GAMMA)
    z2 = _mix64(base + (c + _word(1)) * _RNG_GAMMA)
    u1 = (float(z1 >> 11) + 1.0) * _TWO_M53     # (0, 1]
    u2 = float(z2 >> 11) * _TWO_M53
    return float(np.sqrt(-2.0 * np.log(u1)) * np.cos(6.283185307179586 * u2))


@_jit
def _ctr_sweep_key(stream_key, sweep):
    """Per-sweep key shared by the Python driver and compiled sweeps."""
    return np.uint64(_mix64(_word(stream_key) + (_word(sweep) + _word(1)) * _RNG_M2))


def _sweep_rng_key(stream_key, sweep):
    """Keep the key unsigned on both sides of the Python/Numba boundary."""
    key = np.uint64(int(stream_key) & _MASK64)
    index = np.uint64(int(sweep) & _MASK64)
    return np.uint64(_ctr_sweep_key(key, index))
