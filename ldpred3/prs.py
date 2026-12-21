"""
Polygenic-score (PRS) computation from genotypes and per-variant effects.

Given a dosage matrix ``G`` of shape ``(n_samples, n_variants)`` (counting the
effect allele) and a vector of per-variant weights ``beta``, the PRS of each
individual is the weighted allele count::

    score_i = sum_j  beta_j * g_ij

LDpred3 returns weights on the **standardized** (allele-correlation) scale, so
by default this module standardizes each genotype column (``z = (g - 2f) / sd``)
before applying the weights -- the convention under which those weights are
defined. Missing calls (``-1``) are mean-imputed (equivalently, set to ``0``
after centering), the standard PRS treatment.

The caller is responsible for having aligned ``beta`` to the matrix's counted
(A1) allele beforehand; see :mod:`harmonize`.
"""

from __future__ import annotations

import warnings

import numpy as np

from ._numba import (HAVE_NUMBA, _jit_nogil, _jit_parallel, _pinned_threads,
                     prange, warn_no_numba)

__all__ = ["allele_frequency", "standardize_dosage", "dosage_stats", "prs_score",
           "score_and_stats", "prs_score_accumulate"]


def _int8_col_stats(g, cnt, tot, totsq):
    """Per-variant observed count, sum and sum of squares from int8 dosages.

    Integer accumulation, so the derived mean is exact rather than a float
    reduction of a float copy. Traverses row-major, which is the layout
    ``read_bed`` returns.
    """
    n, k = g.shape
    for i in range(n):
        row = g[i]
        for j in range(k):
            v = row[j]
            if v >= 0:
                cnt[j] += 1
                tot[j] += v
                totsq[j] += v * v


def _float32_col_stats(g, cnt, origin, sum_delta, sum_delta_sq):
    """Stable float64 column moments from row-major BGEN float32 dosage.

    Each column is shifted by its first observed dosage before accumulating:
    unshifted, ``sum(g²) - n*mean²`` can cancel a real 8/16-bit BGEN-scale
    variance to zero on near-constant dosage, while around an observed origin
    it is well-conditioned for dosage in [0, 2], with no division in the loop.
    """
    n, k = g.shape
    for i in range(n):
        row = g[i]
        for j in range(k):
            v = row[j]
            if v >= 0:                    # false for NaN and negative sentinels
                fv = float(v)
                if cnt[j] == 0:
                    origin[j] = fv
                delta = fv - origin[j]
                cnt[j] += 1
                sum_delta[j] += delta
                sum_delta_sq[j] += delta * delta


def _score_folded(g, w, c, miss_contrib, out):
    """Accumulate a standardized PRS straight off compact row-major dosage.

    Standardization is folded out of the data and into the weights::

        score_i = sum_j beta_j * (g_ij - mu_j) / sd_j
                = sum_j (w_j * g_ij + c_j)        (w_j = beta_j/sd_j, c_j = -w_j*mu_j)

    Missing calls contribute ``miss_contrib[j]``; callers pass zeros, so a
    missing call is imputed at whatever centre ``mu_j`` was supplied: this
    cohort's mean in-cohort, the fit cohort's ``2*AF_REF`` when frozen (with
    differential missingness the two give different scores). The float
    fallback in :func:`prs_score` imputes to the same centre. One loop serves
    PLINK int8 and BGEN float32 without a float64 copy.
    """
    n, k = g.shape
    for i in range(n):
        row = g[i]
        s = 0.0
        for j in range(k):
            # Invalid/monomorphic columns and zero weights are encoded as an
            # all-zero fold. Skip before reading the dosage: 0*inf is NaN, while
            # the established float path correctly makes such a column inert.
            if w[j] == 0.0 and c[j] == 0.0 and miss_contrib[j] == 0.0:
                continue
            v = row[j]
            if v >= 0:
                s += w[j] * v + c[j]
            else:
                s += miss_contrib[j]
        out[i] += s


def _int8_variant_stats(g, cnt, tot, totsq):
    """Integer moments from a native variant-major BED decode."""
    k, n = g.shape
    for j in range(k):
        row = g[j]
        # Scalar accumulators, stored once per variant: updating the output
        # arrays per sample kept LLVM from vectorising the loop (measured 8x).
        cj = 0
        tj = 0
        sj = 0
        for i in range(n):
            v = np.int64(row[i])
            if v >= 0:
                cj += 1
                tj += v
                sj += v * v
        cnt[j] += cj
        tot[j] += tj
        totsq[j] += sj


def _score_folded_variant_major(g, w, c, miss_contrib, out):
    """Fold a native variant-major BED decode into sample scores."""
    k, n = g.shape
    for j in range(k):
        wj, cj, mj = w[j], c[j], miss_contrib[j]
        if wj == 0.0 and cj == 0.0 and mj == 0.0:
            continue
        row = g[j]
        for i in range(n):
            v = row[i]
            if v >= 0:
                out[i] += wj * v + cj
            else:
                out[i] += mj


# nogil: no numerical effect, and a caller may score traits from threads.
_int8_col_stats_jit = _jit_nogil(_int8_col_stats)
_float32_col_stats_jit = _jit_nogil(_float32_col_stats)
_score_folded_jit = _jit_nogil(_score_folded)
_int8_variant_stats_jit = _jit_nogil(_int8_variant_stats)
_score_folded_variant_major_jit = _jit_nogil(_score_folded_variant_major)


# Sharded twins for ``ncores > 1`` (chosen by :func:`_score_threads`). Each
# shard runs the serial kernel above on its own slice, so nothing is
# reordered: a scoring shard owns a run of samples and still adds every
# variant to each of them in variant order, and a moment shard owns a run of
# variants and still visits their samples in order. Results are therefore
# bit-identical to the serial kernels at any thread count and shard size.
def _score_folded_sharded(g, w, c, miss_contrib, out, shard):
    n = g.shape[0]
    for ss in prange((n + shard - 1) // shard):
        s = np.int64(ss)
        i0 = s * shard
        i1 = min(n, i0 + shard)
        _score_folded_jit(g[i0:i1], w, c, miss_contrib, out[i0:i1])


def _int8_col_stats_sharded(g, cnt, tot, totsq, shard):
    k = g.shape[1]
    for ss in prange((k + shard - 1) // shard):
        s = np.int64(ss)
        j0 = s * shard
        j1 = min(k, j0 + shard)
        _int8_col_stats_jit(g[:, j0:j1], cnt[j0:j1], tot[j0:j1], totsq[j0:j1])


def _float32_col_stats_sharded(g, cnt, origin, sum_delta, sum_delta_sq, shard):
    k = g.shape[1]
    for ss in prange((k + shard - 1) // shard):
        s = np.int64(ss)
        j0 = s * shard
        j1 = min(k, j0 + shard)
        _float32_col_stats_jit(g[:, j0:j1], cnt[j0:j1], origin[j0:j1],
                               sum_delta[j0:j1], sum_delta_sq[j0:j1])


def _int8_variant_stats_sharded(g, cnt, tot, totsq, shard):
    k = g.shape[0]
    for ss in prange((k + shard - 1) // shard):
        s = np.int64(ss)
        j0 = s * shard
        j1 = min(k, j0 + shard)
        _int8_variant_stats_jit(g[j0:j1], cnt[j0:j1], tot[j0:j1], totsq[j0:j1])


def _score_folded_variant_major_sharded(g, w, c, miss_contrib, out, shard):
    n = g.shape[1]
    for ss in prange((n + shard - 1) // shard):
        s = np.int64(ss)
        i0 = s * shard
        i1 = min(n, i0 + shard)
        _score_folded_variant_major_jit(g[:, i0:i1], w, c, miss_contrib,
                                        out[i0:i1])


_score_folded_sharded_jit = _jit_parallel(_score_folded_sharded, nogil=True)
_int8_col_stats_sharded_jit = _jit_parallel(_int8_col_stats_sharded, nogil=True)
_float32_col_stats_sharded_jit = _jit_parallel(
    _float32_col_stats_sharded, nogil=True)
_int8_variant_stats_sharded_jit = _jit_parallel(
    _int8_variant_stats_sharded, nogil=True)
_score_folded_variant_major_sharded_jit = _jit_parallel(
    _score_folded_variant_major_sharded, nogil=True)

#: Fewer samples than this keep the serial kernels even when ``ncores > 1``:
#: below it a parallel launch costs more than a chunk's scoring.
_PARALLEL_SCORE_MIN_SAMPLES = 1024
#: Samples per scoring shard: the shard's slice of the accumulator (8 bytes a
#: sample) stays cache-resident while every variant is added into it.
_SCORE_SHARD_SAMPLES = 4096


def _score_threads(ncores, n):
    """Numba threads for one scoring call; 1 selects the serial kernels."""
    if ncores <= 1 or n < _PARALLEL_SCORE_MIN_SAMPLES or not HAVE_NUMBA:
        return 1
    import numba
    return max(1, min(int(ncores), int(numba.config.NUMBA_NUM_THREADS)))


def _checked_ncores(ncores):
    from ._common import _integer_at_least
    return _integer_at_least("ncores", ncores, 1)


def _ceil_div(a, b):
    """``ceil(a / b)`` for positive integers, without going through float."""
    return -(-a // b)


def _shard(total, threads, cap):
    """Shard length of at most ``cap``, giving each thread an equal count.

    An empty axis (``total < 1``) gets length 1, so the sharded kernel runs
    zero shards instead of dividing by zero.
    """
    if total < 1:
        return 1
    pieces = _ceil_div(_ceil_div(total, threads), cap)   # shards per thread
    return max(1, _ceil_div(total, threads * pieces))


def _score_folded_run(g, w, c, miss_contrib, out, threads):
    if threads <= 1:
        _score_folded_jit(g, w, c, miss_contrib, out)
        return
    with _pinned_threads(threads):
        _score_folded_sharded_jit(g, w, c, miss_contrib, out,
                                  _shard(g.shape[0], 4 * threads, 1 << 30))


def _score_folded_variant_major_run(g, w, c, miss_contrib, out, threads):
    if threads <= 1:
        _score_folded_variant_major_jit(g, w, c, miss_contrib, out)
        return
    with _pinned_threads(threads):
        _score_folded_variant_major_sharded_jit(
            g, w, c, miss_contrib, out,
            _shard(g.shape[1], threads, _SCORE_SHARD_SAMPLES))


def _folded_ready(dosage):
    """Whether the folded compact-dosage path can serve this input."""
    return (HAVE_NUMBA and isinstance(dosage, np.ndarray)
            and dosage.dtype in (np.dtype(np.int8), np.dtype(np.float32))
            and dosage.ndim == 2
            and dosage.flags.c_contiguous)


def _folded_mean_sd(dosage, threads=1):
    """Observed count, mean and mean-imputed population SD without a float copy."""
    n, k = dosage.shape
    cnt = np.zeros(k, dtype=np.int64)
    # Column shards of a row-major panel: each thread walks every row, so a
    # wider run per row (measured best at up to ~2k columns) beats more shards.
    if dosage.dtype == np.int8:
        tot = np.zeros(k, dtype=np.int64)
        totsq = np.zeros(k, dtype=np.int64)
        if threads <= 1:
            _int8_col_stats_jit(dosage, cnt, tot, totsq)
        else:
            with _pinned_threads(threads):
                _int8_col_stats_sharded_jit(dosage, cnt, tot, totsq,
                                            _shard(k, threads, 2048))
        return _mean_sd_from_counts(cnt, tot, totsq, n)
    else:
        origin = np.zeros(k, dtype=np.float64)
        sum_delta = np.zeros(k, dtype=np.float64)
        sum_delta_sq = np.zeros(k, dtype=np.float64)
        if threads <= 1:
            _float32_col_stats_jit(
                dosage, cnt, origin, sum_delta, sum_delta_sq)
        else:
            with _pinned_threads(threads):
                _float32_col_stats_sharded_jit(
                    dosage, cnt, origin, sum_delta, sum_delta_sq,
                    _shard(k, threads, 2048))
        denom = np.maximum(cnt, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt > 0, origin + sum_delta / denom, 0.0)
            centred_ss = np.maximum(
                sum_delta_sq - sum_delta * sum_delta / denom, 0.0)
        var = centred_ss / max(n, 1)
    return cnt, mean, np.sqrt(var)


def _variant_major_int8_mean_sd(dosage, threads=1):
    """Moments from ``(n_variants, n_samples)`` int8 dosage."""
    k, n = dosage.shape
    cnt = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    totsq = np.zeros(k, dtype=np.int64)
    if threads <= 1:
        _int8_variant_stats_jit(dosage, cnt, tot, totsq)
    else:
        with _pinned_threads(threads):
            _int8_variant_stats_sharded_jit(
                dosage, cnt, tot, totsq, _shard(k, 4 * threads, 1 << 30))
    return _mean_sd_from_counts(cnt, tot, totsq, n)


def _packed_mean_sd(raw, n, threads=1):
    """:func:`_variant_major_int8_mean_sd` from 2-bit BED rows of ``n`` samples."""
    k = raw.shape[0]
    cnt = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    totsq = np.zeros(k, dtype=np.int64)
    if threads <= 1:
        _packed_variant_stats_jit(raw, n, _BYTE_CODE_COUNTS, cnt, tot, totsq)
    else:
        with _pinned_threads(threads):
            _packed_variant_stats_sharded_jit(
                raw, n, _BYTE_CODE_COUNTS, cnt, tot, totsq,
                _shard(k, 4 * threads, 1 << 30))
    return _mean_sd_from_counts(cnt, tot, totsq, n)


def _mean_sd_from_counts(cnt, tot, totsq, n):
    """``(cnt, mean, sd)`` from exact integer moments; missing calls are
    mean-imputed, so they add nothing to the centred sum of squares."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
        var = np.maximum(totsq - cnt * mean * mean, 0.0) / max(n, 1)
    return cnt, mean, np.sqrt(var)


def _fold_weights(beta, mean, sd, usable):
    """Folded standardised-score weights ``w = beta/sd`` and ``c = -w*mean``.

    Unusable variants (all missing, or SD at most ``eps``) get zero weight.
    """
    w = np.zeros(beta.shape[0])
    w[usable] = beta[usable] / sd[usable]
    c = np.zeros(beta.shape[0])
    c[usable] = -w[usable] * mean[usable]
    return w, c


def _cohort_fold(beta, cnt, mean, sd, eps):
    """In-cohort fold weights from observed moments."""
    return _fold_weights(beta, mean, sd, (cnt > 0) & np.isfinite(sd) & (sd > eps))


def _reported_sd(cnt, sd):
    """The SD reported for scaling: zero for an all-missing or non-finite one."""
    return np.where((cnt == 0) | ~np.isfinite(sd), 0.0, sd)


def _variant_major_fold(beta, mean, sd, k, eps, cohort_moments):
    """Fold weights from frozen ``mean``/``sd``, or from the chunk's own moments."""
    if (mean is None) != (sd is None):
        raise ValueError("frozen scaling needs both mean and sd")
    if mean is None:
        cnt, mean, sd = cohort_moments()
        return _cohort_fold(beta, cnt, mean, sd, eps)
    mean = np.asarray(mean, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    if mean.shape != (k,) or sd.shape != (k,):
        raise ValueError("mean and sd must have one value per variant")
    return _fold_weights(beta, mean, sd, np.isfinite(sd) & (sd > eps))


def _byte_code_counts():
    """``(256, 3)`` counts of codes 00 (dosage 2), 10 (1) and 11 (0) per byte."""
    table = np.zeros((256, 3), dtype=np.int64)
    for byte in range(256):
        for sample in range(4):
            code = (byte >> (2 * sample)) & 3
            if code == 0:
                table[byte, 0] += 1
            elif code == 2:
                table[byte, 1] += 1
            elif code == 3:
                table[byte, 2] += 1
    return table


_BYTE_CODE_COUNTS = _byte_code_counts()


def _packed_variant_stats(raw, n, counts, cnt, tot, totsq):
    """:func:`_int8_variant_stats` straight from 2-bit BED rows.

    Whole bytes are counted through ``counts`` (:data:`_BYTE_CODE_COUNTS`);
    only the final byte's real samples are decoded, so padding never counts.
    The integer moments are identical to the decoded route's.
    """
    k, nbytes = raw.shape
    full = n // 4
    tail = n - 4 * full
    for j in range(k):
        row = raw[j]
        n_hom1 = 0
        n_het = 0
        n_hom2 = 0
        for b in range(full):
            byte = row[b]
            n_hom1 += counts[byte, 0]
            n_het += counts[byte, 1]
            n_hom2 += counts[byte, 2]
        if tail:
            byte = np.int64(row[full])
            for sample in range(tail):
                code = (byte >> (2 * sample)) & 3
                if code == 0:
                    n_hom1 += 1
                elif code == 2:
                    n_het += 1
                elif code == 3:
                    n_hom2 += 1
        cnt[j] += n_hom1 + n_het + n_hom2
        tot[j] += 2 * n_hom1 + n_het
        totsq[j] += 4 * n_hom1 + n_het


def _score_folded_packed(raw, n, w, c, miss_contrib, out):
    """:func:`_score_folded_variant_major` straight from 2-bit BED rows.

    Each variant's contribution ``w * v + c`` takes one of three values, so it
    is computed once per code with the decoded kernel's own expression and
    added to ``out`` in the same variant-then-sample order: bit-identical,
    without expanding the chunk to int8 first.
    """
    k, nbytes = raw.shape
    full = n // 4
    value = np.empty(4)
    for j in range(k):
        wj, cj, mj = w[j], c[j], miss_contrib[j]
        if wj == 0.0 and cj == 0.0 and mj == 0.0:
            continue
        value[0] = wj * np.int8(2) + cj
        value[1] = mj
        value[2] = wj * np.int8(1) + cj
        value[3] = wj * np.int8(0) + cj
        row = raw[j]
        for b in range(nbytes):
            byte = np.int64(row[b])
            stop = 4 if b < full else n - 4 * full
            base = 4 * b
            for sample in range(stop):
                out[base + sample] += value[(byte >> (2 * sample)) & 3]


def _standardize_packed(raw, n, mean, sd, out):
    """Decode straight to frozen float64 dosage, with one write per call.

    ``out`` is variant-major, so its transpose has the same Fortran layout as
    the former decoded-int8 -> float64 path. Compute the three observed
    values with subtraction and division separately, just like NumPy; no
    reciprocal folding or fast math may change retained-draw score bytes.
    """
    full = n // 4
    values = np.empty(4)
    for j in range(raw.shape[0]):
        values[:] = 0.0
        if np.isfinite(sd[j]) and sd[j] > 1e-12:
            values[0] = (2.0 - mean[j]) / sd[j]
            values[1] = (mean[j] - mean[j]) / sd[j]
            values[2] = (1.0 - mean[j]) / sd[j]
            values[3] = (0.0 - mean[j]) / sd[j]
        for b in range(raw.shape[1]):
            byte = np.int64(raw[j, b])
            stop = 4 if b < full else n - 4 * full
            for sample in range(stop):
                out[j, 4 * b + sample] = values[(byte >> (2 * sample)) & 3]


_packed_variant_stats_jit = _jit_nogil(_packed_variant_stats)
_score_folded_packed_jit = _jit_nogil(_score_folded_packed)
_standardize_packed_jit = _jit_nogil(_standardize_packed)


def _packed_variant_stats_sharded(raw, n, counts, cnt, tot, totsq, shard):
    k = raw.shape[0]
    for ss in prange((k + shard - 1) // shard):
        s = np.int64(ss)
        j0 = s * shard
        j1 = min(k, j0 + shard)
        _packed_variant_stats_jit(raw[j0:j1], n, counts, cnt[j0:j1],
                                  tot[j0:j1], totsq[j0:j1])


def _score_folded_packed_sharded(raw, n, w, c, miss_contrib, out, shard):
    """Byte shard ``[b0, b1)`` scores samples ``[4*b0, min(4*b1, n))``.

    Needs one byte row of exactly ``ceil(n / 4)`` bytes (a BED variant).
    """
    nbytes = raw.shape[1]
    for ss in prange((nbytes + shard - 1) // shard):
        s = np.int64(ss)
        b0 = s * shard
        b1 = min(nbytes, b0 + shard)
        i0 = 4 * b0
        i1 = min(n, 4 * b1)
        _score_folded_packed_jit(raw[:, b0:b1], i1 - i0, w, c, miss_contrib,
                                 out[i0:i1])


def _standardize_packed_sharded(raw, n, mean, sd, out, shard):
    # Independent variant rows; each row writes contiguous float64 samples.
    for ss in prange((raw.shape[0] + shard - 1) // shard):
        j0 = np.int64(ss) * shard
        j1 = min(raw.shape[0], j0 + shard)
        _standardize_packed_jit(raw[j0:j1], n, mean[j0:j1], sd[j0:j1],
                                out[j0:j1])


_packed_variant_stats_sharded_jit = _jit_parallel(
    _packed_variant_stats_sharded, nogil=True)
_score_folded_packed_sharded_jit = _jit_parallel(
    _score_folded_packed_sharded, nogil=True)
_standardize_packed_sharded_jit = _jit_parallel(
    _standardize_packed_sharded, nogil=True)


def _standardize_packed_variant_major(raw, n, mean, sd, *, ncores=1,
                                      workspace=None):
    """Frozen standardized ``(samples, variants)`` float64 BED chunk.

    ``workspace``, a C-contiguous float64 array of at least ``(k, n)``, is
    written in place of a fresh allocation and its leading rows are returned:
    a streaming caller reuses one buffer rather than faulting in fresh pages
    for every chunk. The values are identical either way.
    """
    k = raw.shape[0]
    mean, sd = np.asarray(mean, dtype=float), np.asarray(sd, dtype=float)
    if (raw.dtype != np.uint8 or raw.ndim != 2
            or raw.shape[1] != (n + 3) // 4
            or mean.shape != (k,) or sd.shape != (k,)):
        raise ValueError("packed BED rows need one mean and SD per variant")
    if (workspace is not None and workspace.dtype == np.float64
            and workspace.ndim == 2 and workspace.shape[0] >= k
            and workspace.shape[1] == n and workspace.flags.c_contiguous):
        out = workspace[:k]
    else:
        out = np.empty((k, n), dtype=np.float64)
    threads = _score_threads(ncores, n)
    if threads <= 1:
        _standardize_packed_jit(raw, n, mean, sd, out)
    else:
        with _pinned_threads(threads):
            _standardize_packed_sharded_jit(
                raw, n, mean, sd, out, _shard(k, 4 * threads, 1 << 30))
    return out.T


def _score_folded_packed_run(raw, n, w, c, miss_contrib, out, threads):
    nbytes = raw.shape[1]
    if threads <= 1 or nbytes != (n + 3) // 4:
        _score_folded_packed_jit(raw, n, w, c, miss_contrib, out)
        return
    with _pinned_threads(threads):
        _score_folded_packed_sharded_jit(
            raw, n, w, c, miss_contrib, out,
            _shard(nbytes, threads, _SCORE_SHARD_SAMPLES // 4))


def _score_int8_variant_major(dosage, beta, out, *, mean=None, sd=None,
                              eps=1e-12, ncores=1):
    """Add one native variant-major BED chunk to ``out``."""
    dosage = np.asarray(dosage)
    beta = np.asarray(beta, dtype=np.float64)
    k = dosage.shape[0] if dosage.ndim == 2 else -1
    if (dosage.ndim != 2 or dosage.dtype != np.int8
            or beta.ndim != 1 or beta.shape[0] != k):
        raise ValueError(
            "variant-major int8 dosage needs one beta per variant")
    if np.shape(out) != (dosage.shape[1],):
        raise ValueError("out must have one value per sample")
    if (mean is None) != (sd is None):
        raise ValueError("frozen scaling needs both mean and sd")
    if not HAVE_NUMBA:
        return prs_score_accumulate(
            np.ascontiguousarray(dosage.T), beta, out,
            mean=mean, sd=sd, eps=eps)
    dosage = np.ascontiguousarray(dosage)
    threads = _score_threads(ncores, dosage.shape[1])
    w, c = _variant_major_fold(
        beta, mean, sd, k, eps,
        lambda: _variant_major_int8_mean_sd(dosage, threads))
    _score_folded_variant_major_run(
        dosage, w, c, np.zeros(k), out, threads)
    return out


def _score_and_stats_packed_variant_major(raw, n, beta, *, eps=1e-12,
                                          ncores=1):
    """Score 2-bit BED rows and return their moments, as :func:`score_and_stats`
    returns for the decoded rows.

    Needs Numba; the caller decodes and uses :func:`score_and_stats` without it.
    """
    beta = np.asarray(beta, dtype=np.float64)
    if raw.dtype != np.uint8 or raw.ndim != 2 or beta.shape != (raw.shape[0],):
        raise ValueError("packed BED rows need one beta per variant")
    raw = np.ascontiguousarray(raw)
    threads = _score_threads(ncores, n)
    cnt, mean, sd = _packed_mean_sd(raw, n, threads)
    w, c = _cohort_fold(beta, cnt, mean, sd, eps)
    scores = np.zeros(n)
    _score_folded_packed_run(raw, n, w, c, np.zeros(beta.shape[0]), scores,
                             threads)
    return scores, mean, _reported_sd(cnt, sd)


def _score_packed_variant_major(raw, n, beta, out, *, mean=None, sd=None,
                                eps=1e-12, ncores=1):
    """:func:`_score_int8_variant_major` from 2-bit BED rows (Numba only)."""
    beta = np.asarray(beta, dtype=np.float64)
    k = raw.shape[0]
    if raw.dtype != np.uint8 or raw.ndim != 2 or beta.shape != (k,):
        raise ValueError("packed BED rows need one beta per variant")
    if np.shape(out) != (n,):
        raise ValueError("out must have one value per sample")
    raw = np.ascontiguousarray(raw)
    threads = _score_threads(ncores, n)
    w, c = _variant_major_fold(
        beta, mean, sd, k, eps, lambda: _packed_mean_sd(raw, n, threads))
    _score_folded_packed_run(raw, n, w, c, np.zeros(k), out, threads)
    return out


def _as_float_with_nan(dosage, dtype=np.float64):
    """Copy dosage to float, turning the ``-1`` missing sentinel into NaN.

    ``np.array(..., dtype=dtype)`` makes exactly one fresh copy whatever the
    input dtype, so the in-place NaN fill never touches the caller's array.
    """
    g = np.array(dosage, dtype=dtype)
    if g.ndim != 2:
        raise ValueError("dosage must be a 2-D (n_samples, n_variants) array")
    g[g < 0] = np.nan
    return g


def _float_mean_impute(dosage, dtype=np.float64, acc=None, *, center=False):
    """``(g, mean, all_missing)`` in one pass, with no whole-matrix temporary.

    Not ``np.nanmean`` plus ``g[np.where(np.isnan(g))] = ...``: nanmean copies
    the whole float array first (+849 MiB on a 754 MiB matrix). One byte mask
    from the *raw* dosage serves both the reduction (``where=``) and the fill
    (``np.copyto``), so peak is ~1.1x the float matrix rather than ~2.25x.
    ``~(raw >= 0)``, not ``raw < 0``, so NaN missing calls in BGEN float dosage
    count as missing. ``center=True`` subtracts the double-precision mean
    before the output cast and writes zero at missing cells.
    """
    raw = np.asarray(dosage)
    miss = ~(raw >= 0)
    g = np.empty(raw.shape, dtype=dtype) if center else np.array(raw, dtype=dtype)
    values = raw if center else g
    if center:
        acc = np.float64
    n = g.shape[0]
    if miss.any():
        cnt = n - miss.sum(axis=0)
        total = np.sum(values, axis=0, dtype=acc, where=~miss)
        all_missing = cnt == 0
        mean = np.where(all_missing, 0.0,
                        total / np.maximum(cnt, 1)).astype(np.float64, copy=False)
        # Broadcast-fill the missing cells with their column mean. copyto with a
        # mask needs no index arrays, unlike the np.where(...) form.
        if not center:
            np.copyto(g, mean.astype(g.dtype, copy=False), where=miss)
    else:
        cnt = n
        all_missing = np.zeros(g.shape[1], dtype=bool)
        mean = np.asarray(values.sum(axis=0, dtype=acc) / n, dtype=np.float64)
    if center:
        # Subtract before casting: rounding the mean (or float64 dosages) to
        # float32 first can erase the variation in an almost constant column.
        np.subtract(raw, mean, out=g)
        np.copyto(g, 0.0, where=miss)
        if raw.dtype.kind == "f" and raw.dtype.itemsize > 4:
            # With float64 dosages, even double sums can leave a meaningful
            # offset relative to a tiny SD. Refine using the small residuals.
            correction = g.sum(axis=0, dtype=np.float64) / np.maximum(cnt, 1)
            np.subtract(g, correction, out=g)
            np.copyto(g, 0.0, where=miss)
            mean += correction
    return g, mean, all_missing


def _centred_sd(g, acc=None):
    """Per-column SD of an **already mean-centred** ``g``: ``sqrt(sum(g*g)/n)``
    by ``einsum``, without ``g.std``'s full-size temporary (+660 MiB on a
    754 MiB matrix)."""
    ss = np.einsum("ij,ij->j", g, g, dtype=acc or np.float64)
    return np.sqrt(ss / g.shape[0])


def _column_means(g, dtype=None):
    """Per-column mean ignoring NaN; all-missing columns -> 0 (not NaN).

    ``dtype`` sets the accumulator precision (float64 for a float32 matrix)."""
    with warnings.catch_warnings():        # silence "Mean of empty slice"
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(g, axis=0, dtype=dtype)
    all_missing = ~np.isfinite(mean)
    mean[all_missing] = 0.0
    return mean, all_missing


def _byte_af_table():
    """``(256,)`` int64: a byte's observed calls, plus its A1 dosage << 32,
    built from :data:`_BYTE_CODE_COUNTS` so both packed kernels decode alike."""
    c = _BYTE_CODE_COUNTS
    return c.sum(axis=1) + ((2 * c[:, 0] + c[:, 1]) << 32)


_BYTE_AF_TABLE = _byte_af_table()
# Bytes summed before the two packed fields are split: at most 4 calls and a
# dosage of 8 per byte keep them below 2**32 and, shifted, below 2**63.
_AF_SEGMENT_BYTES = 1 << 27


def _packed_af_counts(raw, n, table, segment, cnt, tot):
    """Observed calls and A1 dosage sum per variant from 2-bit BED rows.

    Whole bytes go through ``table`` (:data:`_BYTE_AF_TABLE`) in segments of
    at most ``segment`` bytes, so neither packed field overflows. Only the
    final byte's real samples are decoded, so padding never counts. Exact
    integers, as :func:`_packed_variant_stats` gives.
    """
    k = raw.shape[0]
    full = n // 4
    tail = n - 4 * full
    for j in range(k):
        row = raw[j]
        c = 0
        t = 0
        for b0 in range(0, full, segment):
            acc = 0
            for b in range(b0, min(b0 + segment, full)):
                acc += table[row[b]]
            c += acc & 0xFFFFFFFF
            t += acc >> 32
        if tail:
            byte = np.int64(row[full])
            for sample in range(tail):
                code = (byte >> (2 * sample)) & 3
                if code == 0:
                    c += 1
                    t += 2
                elif code == 2:
                    c += 1
                    t += 1
                elif code == 3:
                    c += 1
        cnt[j] = c
        tot[j] = t


def _int8_af_counts(g, cnt, tot):
    """Add observed calls and their summed dosage per column of C-order int8.

    Negative values are missing. Tiles of 2,048 columns keep int16 partial
    sums over at most 256 rows (127 * 256 < 2**15) and flush them to the
    int64 totals, so the counts are exact and the tile stays in L1.
    """
    n, k = g.shape
    c16 = np.zeros(2048, np.int16)
    t16 = np.zeros(2048, np.int16)
    for j0 in range(0, k, 2048):
        w = min(2048, k - j0)
        for i0 in range(0, n, 256):
            for j in range(w):
                c16[j] = 0
                t16[j] = 0
            for i in range(i0, min(i0 + 256, n)):
                row = g[i, j0:j0 + w]
                for j in range(w):
                    v = np.int16(row[j])
                    o = np.int16(v >= 0)
                    c16[j] += o
                    t16[j] += v & -o
            for j in range(w):
                cnt[j0 + j] += c16[j]
                tot[j0 + j] += t16[j]


def _int8_af_counts_variant_major(g, cnt, tot):
    """:func:`_int8_af_counts` for ``(n_variants, n_samples)`` int8 rows."""
    k, n = g.shape
    for j in range(k):
        row = g[j]
        c = 0
        t = 0
        for i in range(n):
            v = np.int64(row[i])
            if v >= 0:
                c += 1
                t += v
        cnt[j] += c
        tot[j] += t


_packed_af_counts_jit = _jit_nogil(_packed_af_counts)
_int8_af_counts_jit = _jit_nogil(_int8_af_counts)
_int8_af_counts_variant_major_jit = _jit_nogil(_int8_af_counts_variant_major)
# Row chunk copied to C order for a strided int8 view, bounded in bytes.
_AF_COPY_BYTES = 1 << 23


def _af_from_counts(cnt, tot):
    """Frequencies ``tot / (2 cnt)`` from exact integer counts, 0 where none.

    The same division as :func:`allele_frequency`'s float route, whose masked
    float64 sum of integer calls is this integer exactly.
    """
    total = tot.astype(np.float64)
    return np.divide(total, 2.0 * cnt, out=np.zeros_like(total),
                     where=cnt > 0)


def _packed_allele_frequency(raw, n, recode):
    """:func:`allele_frequency` of 2-bit BED rows of ``n`` samples (Numba only).

    ``recode`` marks rows whose counted allele flips: each observed call
    becomes ``2 - g``, so the dosage sum becomes ``2 cnt - tot``.
    """
    raw = np.ascontiguousarray(raw)
    k = raw.shape[0]
    cnt = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    _packed_af_counts_jit(raw, n, _BYTE_AF_TABLE, _AF_SEGMENT_BYTES, cnt, tot)
    if recode is not None and np.any(recode):
        tot = np.where(recode, 2 * cnt - tot, tot)
    return _af_from_counts(cnt, tot)


def _int8_allele_counts(g):
    """Exact per-column observed count and dosage sum of an int8 matrix."""
    n, k = g.shape
    cnt = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    if g.flags.c_contiguous:
        _int8_af_counts_jit(g, cnt, tot)
    elif g.flags.f_contiguous:
        _int8_af_counts_variant_major_jit(g.T, cnt, tot)
    else:
        rows = max(1, _AF_COPY_BYTES // max(k, 1))
        for i0 in range(0, n, rows):
            _int8_af_counts_jit(
                np.ascontiguousarray(g[i0:i0 + rows]), cnt, tot)
    return cnt, tot


def allele_frequency(dosage, *, chunk_size=None):
    """A1 allele frequency per variant, ignoring missing calls.

    Accumulate directly from the source dtype, without a float64 copy of the
    panel (eight times the size of int8 dosage). Internal
    block-readable genotype sources provide the same reduction without decoding
    the complete panel. With Numba, int8 dosage is counted in exact integers
    (no mask temporary) and gives the same values as the float route.
    """
    reducer = getattr(dosage, "allele_frequency", None)
    if reducer is not None:
        values = (reducer() if chunk_size is None
                  else reducer(chunk_size=chunk_size))
        return np.asarray(values, dtype=np.float64)
    g = np.asarray(dosage)
    if g.ndim != 2:
        raise ValueError("dosage must be a 2-D (n_samples, n_variants) array")
    if HAVE_NUMBA and g.dtype == np.int8:
        return _af_from_counts(*_int8_allele_counts(g))
    if (not np.issubdtype(g.dtype, np.number)
            or np.issubdtype(g.dtype, np.complexfloating)):
        g = np.asarray(dosage, dtype=np.float64)
    # NaN comparisons are false, so this one mask excludes both NaNs and the
    # negative PLINK sentinel without constructing two full boolean temporaries.
    observed = g >= 0
    count = np.count_nonzero(observed, axis=0)
    total = np.sum(g, axis=0, dtype=np.float64, where=observed, initial=0.0)
    return np.divide(total, 2.0 * count, out=np.zeros_like(total),
                     where=count > 0)


def dosage_stats(dosage):
    """Per-variant ``(mean, sd)``, the standardization a PRS uses: the mean of
    non-missing calls, and the SD with missing calls imputed to that mean
    (divisor ``n_samples``). All-missing / constant columns get ``sd = 0``. These are the
    numbers to *freeze* so the same standardization can be reapplied to another
    cohort (see ``prs_score(..., mean=, sd=)``)."""
    g = _as_float_with_nan(dosage)
    mean, all_missing = _column_means(g)
    inds = np.where(np.isnan(g))
    g[inds] = np.take(mean, inds[1])
    sd = g.std(axis=0)
    sd[all_missing | ~np.isfinite(sd)] = 0.0
    return mean, sd


def _int8_standardize_f32(raw, eps, out):
    """Fused :func:`standardize_dosage` for int8 ``0/1/2/-1`` into float32.

    Returns False, leaving ``out`` unspecified, when a call lies outside
    ``{0, 1, 2}`` or negative-missing, so the caller keeps the general route.
    Bit-identical to that route: exact integer column sums, the same
    float32/float64 roundings, and the sum of squares down the rows in NumPy's
    sequential axis-0 order. Four centred values per column make the write a
    table lookup (6.5 vs 22.3 ms on a 5,000 x 500 block).
    """
    n, k = raw.shape
    cnt = np.zeros(k, np.int64)
    tot = np.zeros(k, np.int64)
    for i in range(n):
        row = raw[i]
        for j in range(k):
            v = row[j]
            if v > 2:
                return False
            if v >= 0:
                cnt[j] += 1
                tot[j] += v
    any_missing = False
    for j in range(k):
        if cnt[j] < n:
            any_missing = True
    centred = np.empty((4, k), np.float32)        # codes 0, 1, 2, missing
    for j in range(k):
        if any_missing:
            mean = 0.0 if cnt[j] == 0 else tot[j] / cnt[j]
        else:
            mean = tot[j] / n
        for c in range(3):
            centred[c, j] = np.float32(np.float64(c) - mean)
        centred[3, j] = np.float32(0.0)
    ss = np.zeros(k, np.float64)
    for i in range(n):
        row = raw[i]
        for j in range(k):
            v = row[j]
            c = np.float64(centred[v if v >= 0 else 3, j])
            ss[j] += c * c
    z = np.empty((4, k), np.float32)
    for j in range(k):
        sd = np.sqrt(ss[j] / n)
        bad = cnt[j] == 0 or not np.isfinite(sd) or sd <= eps
        for c in range(4):
            z[c, j] = (np.float32(0.0) if bad
                       else np.float32(np.float64(centred[c, j]) / sd))
    for i in range(n):
        row = raw[i]
        o = out[i]
        for j in range(k):
            v = row[j]
            o[j] = z[v if v >= 0 else 3, j]
    return True


_int8_standardize_f32_jit = _jit_nogil(_int8_standardize_f32)


def standardize_dosage(dosage, *, eps=1e-12, dtype=np.float64):
    """Mean-impute missing calls and z-score each variant column.

    Returns ``Z`` of shape ``(n_samples, n_variants)`` with per-column mean 0
    and unit variance. Monomorphic columns (zero variance) become all-zero.

    ``dtype`` selects the floating precision (default float64). LD
    construction's general route stores this panel in float32 and accumulates
    dense products in double precision. Compact panel storage and accurate
    accumulation are separate choices.
    """
    # Accumulate the per-column moments in float64 (cheap scalars, no float64
    # matrix) when the working matrix is float32: a large panel's std drifts
    # ~1e-4 in float32, which can push a near-perfect-LD correlation past 1 (and
    # the package's own +-1.0001 validation). float64 moments keep the z-scores
    # honest while the working matrix stays compact.
    acc = np.float64 if np.dtype(dtype) == np.float32 else None
    raw = np.asarray(dosage)
    if (HAVE_NUMBA and acc is not None and raw.dtype == np.int8
            and raw.ndim == 2 and raw.shape[0] > 0):
        out = np.empty(raw.shape, dtype=np.float32)
        if _int8_standardize_f32_jit(np.ascontiguousarray(raw), float(eps), out):
            return out
    g, _, all_missing = _float_mean_impute(
        dosage, dtype=dtype, acc=acc, center=True)
    # SD is taken from the centred array, avoiding std's full matrix temporary.
    sd = _centred_sd(g, acc=acc)
    # All-missing / monomorphic / non-finite-SD columns carry no information ->
    # all-zero (so they contribute nothing rather than poisoning the score).
    bad = all_missing | ~np.isfinite(sd) | (sd <= eps)
    np.divide(g, sd, out=g, where=~bad)
    g[:, bad] = 0.0
    return g


def prs_score(dosage, beta, *, standardize=True, mean=None, sd=None, eps=1e-12,
              ncores=1):
    """Per-individual polygenic score.

    Parameters
    ----------
    dosage : array_like, shape (n_samples, n_variants)
        Effect-allele dosages (``-1`` = missing).
    beta : array_like, shape (n_variants,)
        Per-variant weights, aligned to the dosage's counted allele.
    standardize : bool, default True
        If True (the LDpred3 convention), z-score genotype columns before
        weighting. If False, weight the raw mean-imputed dosages directly.
    mean, sd : array_like, optional
        *Frozen* per-variant standardization ``z = (g - mean) / sd`` instead of
        this cohort's own. Pass both (e.g. the fit cohort's :func:`dosage_stats`)
        for scores on a fixed scale across cohorts with different allele
        frequencies. Overrides ``standardize``.
    ncores : int, default 1
        Numba threads for compact (int8/float32) dosage, split over samples
        (moments over variants). Scores are bit-identical at any value.

    Returns
    -------
    scores : ndarray, shape (n_samples,)
    """
    warn_no_numba()
    beta = np.asarray(beta, dtype=np.float64)
    if beta.ndim != 1 or beta.shape[0] != np.shape(dosage)[1]:
        raise ValueError("beta must have one weight per variant")
    ncores = _checked_ncores(ncores)
    if _folded_ready(dosage):
        out = np.zeros(dosage.shape[0])
        return prs_score_accumulate(
            dosage, beta, out, standardize=standardize,
            mean=mean, sd=sd, eps=eps, ncores=ncores)
    if mean is not None or sd is not None:
        if mean is None or sd is None:
            raise ValueError("frozen scaling needs both mean and sd")
        mean = np.asarray(mean, dtype=np.float64)
        sd = np.asarray(sd, dtype=np.float64)
        g = _as_float_with_nan(dosage)
        inds = np.where(np.isnan(g))
        g[inds] = np.take(mean, inds[1])        # impute to the frozen mean
        np.subtract(g, mean, out=g)
        bad = ~np.isfinite(sd) | (sd <= eps)
        np.divide(g, sd, out=g, where=~bad)
        g[:, bad] = 0.0
        return g @ beta
    if standardize:
        G = standardize_dosage(dosage, eps=eps)
    else:
        g = _as_float_with_nan(dosage)
        mean, _ = _column_means(g)          # all-missing -> 0, no NaN propagation
        inds = np.where(np.isnan(g))
        g[inds] = np.take(mean, inds[1])
        G = g
    return G @ beta


def score_and_stats(dosage, beta, *, eps=1e-12, chunk=None, ncores=1):
    """Standardized PRS and per-variant ``(mean, sd)`` computed together.

    Returns ``(scores, mean, sd)``. Up to floating-point rounding these
    agree with ``prs_score(dosage, beta, standardize=True)`` and
    ``dosage_stats(dosage)``. Computing both together lets the pipeline
    freeze cohort moments without a second standardization pass. With
    Numba, int8 and float32 chunks use folded weights after any necessary
    contiguous copy. Other inputs use float64.

    ``chunk`` bounds how many variant columns are floated at once: the pass then
    runs in vertical slices of ``chunk`` columns, so peak float memory is
    ``O(n_samples * chunk)`` instead of the full ``n x m`` matrix — at the cost
    of re-reading the (compact) dosage per slice. The scores and statistics are
    the same as the unchunked computation (up to summation order in the score
    accumulation).

    ``ncores`` sets the Numba threads of the compact route (samples for the
    score, variants for the moments); the results do not depend on it.
    """
    beta = np.asarray(beta, dtype=np.float64)
    if beta.ndim != 1 or beta.shape[0] != np.shape(dosage)[1]:
        raise ValueError("beta must have one weight per variant")
    if chunk is None:
        chunk = max(1, beta.shape[0])
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError("chunk must be a positive integer")
    ncores = _checked_ncores(ncores)
    n, m = np.shape(dosage)
    threads = _score_threads(ncores, n)
    scores = np.zeros(n)
    mean = np.empty(m)
    stat_sd = np.empty(m)
    if _folded_ready(dosage):
        # ``chunk`` bounds a floating workspace. Compact C-contiguous dosage has
        # no matrix-sized workspace to bound, so slicing it would only create an
        # avoidable int8/float32 copy: take it as one chunk.
        chunk = max(1, m)
    for start in range(0, m, chunk):
        sl = slice(start, min(start + chunk, m))
        compact = dosage[:, sl]
        if (HAVE_NUMBA and isinstance(compact, np.ndarray)
                and compact.dtype in (np.dtype(np.int8), np.dtype(np.float32))):
            # A proper column slice of a row-major matrix is strided. Copy only
            # that compact chunk, not an eight-times-larger float64 workspace.
            compact = np.ascontiguousarray(compact)
        if _folded_ready(compact):
            cnt, cmean, sd = _folded_mean_sd(compact, threads)
            w, c = _cohort_fold(beta[sl], cnt, cmean, sd, eps)
            _score_folded_run(compact, w, c, np.zeros(w.size), scores, threads)
            mean[sl] = cmean
            stat_sd[sl] = _reported_sd(cnt, sd)
            continue
        g, cmean, all_missing = _float_mean_impute(dosage[:, sl])
        np.subtract(g, cmean, out=g)
        sd = _centred_sd(g)
        stat_sd[sl] = np.where(all_missing | ~np.isfinite(sd), 0.0, sd)   # dosage_stats sd
        bad = all_missing | ~np.isfinite(sd) | (sd <= eps)
        np.divide(g, sd, out=g, where=~bad)
        g[:, bad] = 0.0
        scores += g @ beta[sl]
        mean[sl] = cmean
    return scores, mean, stat_sd


def prs_score_accumulate(dosage, beta, out, *, standardize=True, mean=None,
                         sd=None, eps=1e-12, ncores=1):
    """Add a chunk's PRS contribution into ``out`` one variant at a time.

    Equivalent to ``out += prs_score(dosage, beta, standardize=standardize,
    mean=mean, sd=sd)`` but never materialises the full standardized
    ``(n_samples, n_variants)`` matrix: each column is standardized (in-cohort, or
    with a frozen ``mean``/``sd``) into an ``O(n_samples)`` buffer and added in.
    Peak memory is ``O(n_samples)`` beyond the (int8) dosage input, so the
    streamed PRS path scores biobank-scale cohorts without a multi-GB float
    transient. ``out`` is a length-``n_samples`` float accumulator, mutated in
    place and returned. ``ncores`` sets the Numba threads of the compact
    int8/float32 route; the result does not depend on it.
    """
    beta = np.asarray(beta, dtype=np.float64)
    k = np.shape(dosage)[1]
    if beta.ndim != 1 or beta.shape[0] != k:
        raise ValueError("beta must have one weight per variant")
    frozen = mean is not None or sd is not None
    if frozen and (mean is None or sd is None):
        raise ValueError("frozen scaling needs both mean and sd")
    if frozen:
        mean = np.asarray(mean, dtype=np.float64)
        sd = np.asarray(sd, dtype=np.float64)
        if mean.shape != (k,) or sd.shape != (k,):
            raise ValueError("mean and sd must have one value per variant")
    ncores = _checked_ncores(ncores)

    if _folded_ready(dosage):
        threads = _score_threads(ncores, dosage.shape[0])
        if frozen:
            w, c = _fold_weights(beta, mean, sd, np.isfinite(sd) & (sd > eps))
            miss_contrib = np.zeros(k)
        else:
            cnt, mu, sdev = _folded_mean_sd(dosage, threads)
            if standardize:
                # An all-missing column carries nothing.
                w, c = _cohort_fold(beta, cnt, mu, sdev, eps)
                miss_contrib = np.zeros(k)
            else:
                # Raw mean-imputed dosage: no centring, and a missing call
                # carries its column mean rather than dropping out.
                alive = cnt > 0
                w = np.where(alive, beta, 0.0)
                c = np.zeros(k)
                miss_contrib = np.where(alive, beta * mu, 0.0)
        _score_folded_run(dosage, w, c, miss_contrib, out, threads)
        return out

    for j in range(k):
        bj = beta[j]
        if bj == 0.0:                       # zero weight contributes nothing
            continue
        gf = np.asarray(dosage[:, j]).astype(np.float64)
        gf[gf < 0] = np.nan                 # missing sentinel -> NaN
        miss = np.isnan(gf)
        if frozen:
            mj, sj = mean[j], sd[j]
            if miss.any():
                gf[miss] = mj               # impute to the frozen mean
            if np.isfinite(sj) and sj > eps:
                np.subtract(gf, mj, out=gf)
                np.divide(gf, sj, out=gf)
                np.multiply(gf, bj, out=gf)
                np.add(out, gf, out=out)
        else:
            finite = ~miss
            if not finite.any():            # all-missing column carries nothing
                continue
            mj = gf[finite].mean()
            if miss.any():
                gf[miss] = mj
            if standardize:
                sj = gf.std()               # population SD after mean-imputation
                if np.isfinite(sj) and sj > eps:
                    np.subtract(gf, mj, out=gf)
                    np.divide(gf, sj, out=gf)
                    np.multiply(gf, bj, out=gf)
                    np.add(out, gf, out=out)
            else:
                np.multiply(gf, bj, out=gf)
                np.add(out, gf, out=out)     # raw mean-imputed dosage
    return out
