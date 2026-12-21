"""LD-informed block boundaries from a PLINK reference, in Python.

    Port of ``bigsnpr::snp_ldsplit`` (Privé 2022): for each block count K,
    the consecutive partition minimizing cross-block ``r^2`` under size
    bounds and a hard ``max_r2`` constraint, from one dynamic programme.
    Departures from the R recipe: docs/guide.md.
"""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
import csv
import os
from collections import namedtuple

import numpy as np

from . import __version__
from ._common import _finite_control, _integer_at_least
from ._numba import HAVE_NUMBA, _jit, warn_no_numba
from .genotype_io import (_MatrixReader, _PlinkDosageSource, _atomic_output,
                          _read_plink_metadata)

__all__ = ["windowed_ld", "ldsplit", "WindowedLD"]

#: Row-wise upper-triangle sparse LD in float64 (bigsnpr also keeps doubles:
#: the splitter squares and accumulates these values into the cost, and a
#: float32 payload would round the frontier's near-ties). For row ``i``,
#: ``cols[indptr[i]:indptr[i+1]]`` are the partners ``j > i`` inside the
#: window with ``r^2 >= thr_r2``, ascending.
WindowedLD = namedtuple("WindowedLD", ["indptr", "cols", "r", "m"])


#: Pairwise-complete moment sums of integer calls are integers no larger than
#: ``n * max(call)^2``. Any GEMM summation order reproduces such a sum exactly
#: while every partial sum fits the significand, so 0/1/2 calls can use
#: float32 products (2^24: up to 4.19M samples) at twice the float64 rate and
#: still hand the unchanged float64 r formula bit-identical operands.
_F32_EXACT = 1 << 24
#: Anchor rows per product tile (and per band step): 64 rows took 0.29 s
#: against 0.38/0.37 s for 32/128 at n=3000 (m=3000, 1000-variant window),
#: where 128 rows push the band past the default 64 MiB onto the slab path.
_BATCH = 64
#: Columns decoded per reader call into the band, bounding decode temporaries.
_PIECE = 128


def _decode(reader, start, stop, n):
    """Decode one slab: zero-filled calls plus exact float64 column totals.

    Returns ``(x, g, x2, n_obs, sx, sx2, miss, holes)``. The observed
    indicator ``g`` and per-column missing-sample indices ``holes`` exist
    only when some column misses a call; a complete column's pairwise-complete
    moments are its own totals. Calls whose moment sums could exceed 2^24,
    and non-integer input (outside the int8 contract), stay float64.
    """
    block = reader.read_columns(start, stop)
    dtype, observed = np.float64, None
    if block.dtype.kind in "biu":
        complete = block.min(initial=0) >= 0
        top = int(block.max(initial=0))
        if top * top * n < _F32_EXACT:
            dtype = np.float32
    else:
        observed = block >= 0
        complete = bool(observed.all())
    if not complete and observed is None:
        observed = block >= 0
    x = (block if complete else np.where(observed, block, 0)).astype(dtype)
    x2 = x * x
    if dtype is np.float32:
        # Integer column sums below 2^24 are exact in a float32 GEMV: 4.4 ms
        # against 10 ms for float64-accumulated sums (n=3000, 1256 columns).
        ones = np.ones(n, dtype=np.float32)
        sx, sx2 = (ones @ x).astype(np.float64), (ones @ x2).astype(np.float64)
    else:
        sx, sx2 = x.sum(axis=0), x2.sum(axis=0)
    n_obs = (np.full(x.shape[1], float(n)) if complete
             else observed.sum(axis=0).astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sx / n_obs
        var = sx2 / n_obs - mean * mean
    bad = (n_obs < 2) | ~np.isfinite(var) | (var <= 0)
    if bad.any():
        index = start + int(np.flatnonzero(bad)[0])
        error = ValueError(
            f"variant at index {index} has no observed-sample variance; "
            "QC the reference (drop constant or all-missing variants) "
            "before choosing blocks")
        error.variant_index = index
        raise error
    miss = n_obs < n
    if complete:
        return x, None, x2, n_obs, sx, sx2, miss, None
    col, sample = np.nonzero(~observed.T)          # column-major order
    holes = np.split(sample.astype(np.int32),
                     np.cumsum(np.bincount(col, minlength=stop - start))[:-1])
    return x, observed.astype(dtype), x2, n_obs, sx, sx2, miss, holes


def _cols(slab, lo, hi):
    return tuple(None if a is None else a[..., lo:hi] for a in slab[:7]) + (
        None if slab[7] is None else slab[7][lo:hi],)


def _concat(slabs):
    """Join column-adjacent slabs (a ring view's two segments)."""
    first = slabs[0]
    return tuple(None if first[t] is None else
                 np.concatenate([sl[t] for sl in slabs], axis=-1)
                 for t in range(7)) + ([h for sl in slabs for h in sl[7]],)


def _missing_sums_kernel(src, hit_i, hit_o, out):
    """``out[hit_o[t]] += src[hit_i[t]]`` for every hit, in float64.

    Every addend is an integer call, indicator or square, so no summation
    order can change the result.
    """
    for t in range(hit_i.size):
        i = hit_i[t]
        o = hit_o[t]
        for c in range(src.shape[1]):
            out[o, c] += src[i, c]


_missing_sums = _jit(_missing_sums_kernel)
_NO_HOLES = np.zeros(0, dtype=np.int32)
#: A sparse missing-call correction add costs about this many float32 GEMM
#: multiply-adds; the cheaper evaluation is used (both are exact). Measured
#: crossover near 3% missing calls (n=500: sparse/dense 0.32/0.35 s at 3%,
#: 0.55/0.36 s at 10%).
_SPARSE_COST = 32


def _sparse_sums(src, holes, index):
    """Row ``t``: the sum of ``src`` rows over ``holes[index[t]]``."""
    picked = [holes[t] for t in index]
    hit_o = np.repeat(np.arange(index.size), [h.size for h in picked])
    out = np.zeros((index.size, src.shape[1]))
    _missing_sums(src, np.concatenate(picked), hit_o, out)
    return out


def _pairwise_complete_tile(anchor, partner):
    """The six original moment sums, then the original float64 Pearson r.

    For integer calls each sum is an exact float64 integer however it is
    evaluated, so a sum taken from a column total, a float32 or stacked GEMM,
    or a total minus the calls on the other variant's missing samples equals
    the one the six separate float64 GEMMs produced, and the unchanged
    elementwise formula returns bit-identical r. Only xys always needs a
    product; the other five are formed just for rows/columns missing calls.
    """
    ax, ag, ax2, an, asx, asx2, amiss, aholes = anchor
    bx, bg, bx2, bn, bsx, bsx2, bmiss, bholes = partner
    xys = (ax.T @ bx).astype(np.float64)
    k, w = xys.shape
    n = ax.shape[0]
    rows, cols = np.flatnonzero(amiss), np.flatnonzero(bmiss)
    # Complete anchors all observe n samples: a (1, 1) nona keeps the
    # partner-only terms one row wide (same operand values, fewer passes).
    nona = an[:, None] if rows.size else an[:1, None]
    xs, xxs = asx[:, None], asx2[:, None]
    ys, yys = bsx[None, :], bsx2[None, :]
    if cols.size or rows.size:
        if ag is None:
            ag = np.ones_like(ax)
        if ax2 is None:
            ax2 = ax * ax
        # Missing calls are usually sparse: x_a . g_b = sum(x_a) minus x_a
        # over b's missing samples, and so on, touches only those samples
        # (1.0 s against 1.8 s for the five GEMMs at 1% missing, n=3000);
        # denser missingness keeps the GEMMs (see _SPARSE_COST).
        adds = ((n * cols.size - bn[cols].sum()) * 3 * k
                + (n * rows.size - an[rows].sum()) * 2 * w)
        sparse = HAVE_NUMBA and _SPARSE_COST * adds < n * (3 * k * cols.size
                                                           + 2 * rows.size * w)
    if cols.size:
        stack = np.concatenate([ag, ax, ax2], axis=1)
        nona, xs, xxs = (np.broadcast_to(v, (k, w)).copy() for v in (nona, xs, xxs))
        if sparse:
            s = _sparse_sums(stack, bholes, cols).T
            nona[:, cols] = an[:, None] - s[:k]
            xs[:, cols] = asx[:, None] - s[k:2 * k]
            xxs[:, cols] = asx2[:, None] - s[2 * k:]
        else:
            s = stack.T @ (bg if cols.size == w else bg[:, cols])
            nona[:, cols], xs[:, cols], xxs[:, cols] = s[:k], s[k:2 * k], s[2 * k:]
        del stack, s
    if rows.size:
        ys, yys = np.repeat(ys, k, axis=0), np.repeat(yys, k, axis=0)
        if bx2 is None:
            bx2 = bx * bx
        if sparse:
            ys[rows] = bsx - _sparse_sums(bx, aholes, rows)
            yys[rows] = bsx2 - _sparse_sums(bx2, aholes, rows)
        else:
            sub = ag[:, rows].T
            ys[rows], yys[rows] = sub @ bx, sub @ bx2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (xys - xs * ys / nona) / np.sqrt(
            (xxs - xs * xs / nona) * (yys - ys * ys / nona))
    np.clip(r, -1.0, 1.0, out=r)
    return r


def _kept(r, a0, p0, stops, thr_r2):
    """Row-major in-window, upper-triangle, above-threshold tile entries.

    After the clip r is finite unless NaN, and NaN fails ``r * r >= thr_r2``,
    so the threshold test also drops non-finite r.
    """
    k, w = r.shape
    keep = r * r >= thr_r2
    part = np.arange(p0, p0 + w)
    keep &= part > np.arange(a0, a0 + k)[:, None]
    keep &= part < stops[:, None]
    flat = np.flatnonzero(keep)
    i, j = np.divmod(flat, w)
    return i, j + p0, np.take(r, flat)


class _Band:
    """A ring of decoded float32 columns ``[lo, hi)`` kept across batches.

    Consecutive anchor chunks' windows overlap by nearly a window, so
    decoding each chunk's whole span re-read every variant ~(window + chunk)
    / chunk times (~5x at a 1000-variant window). The ring drops columns left
    of the next batch and decodes only new ones into slot ``column % cap``;
    a view that wraps comes back as two contiguous segments. (Shifting live
    columns to the front instead cost 0.2 s of 0.58 s at n=3000 when the
    budget left little slack.)
    """

    def __init__(self, n, cap):
        self.n, self.cap = n, cap
        self.x = np.zeros((n, cap), dtype=np.float32)
        self.g = self.x2 = None
        self.stats = np.zeros((3, cap))
        self.miss = np.zeros(cap, dtype=bool)
        self.holes = []                 # per live column, like the slabs'
        self.lo = self.hi = 0

    def advance(self, reader, start, stop):
        """Hold ``[start, stop)``; False if a slab is not float32-exact."""
        if start >= self.hi:
            self.lo = self.hi = start
            self.holes = []
        else:
            del self.holes[:start - self.lo]
            self.lo = start
        while self.hi < stop:
            left = self.hi
            right = min(stop, left + _PIECE, left + self.cap - left % self.cap)
            x, g, x2, n_obs, sx, sx2, miss, holes = _decode(reader, left, right,
                                                            self.n)
            if x.dtype != np.float32:
                return False
            at = slice(left % self.cap, left % self.cap + right - left)
            if g is not None and self.g is None:
                self.g = np.ones_like(self.x)
                self.x2 = self.x * self.x
            self.x[:, at] = x
            if self.g is not None:
                self.g[:, at] = 1.0 if g is None else g
                self.x2[:, at] = x2
            self.stats[:, at] = n_obs, sx, sx2
            self.miss[at] = miss
            self.holes.extend([_NO_HOLES] * (right - left) if holes is None else holes)
            self.hi = right
        return True

    def view(self, lo, hi):
        """``[(lo, slab), ...]``: one segment, or two where the ring wraps."""
        cut = min(hi, lo + self.cap - lo % self.cap)
        return [(a, self._segment(a, b)) for a, b in ((lo, cut), (cut, hi)) if b > a]

    def _segment(self, lo, hi):
        at = slice(lo % self.cap, lo % self.cap + hi - lo)
        g = None if self.g is None else self.g[:, at]
        x2 = None if self.x2 is None else self.x2[:, at]
        n_obs, sx, sx2 = self.stats[:, at]
        return (self.x[:, at], g, x2, n_obs, sx, sx2, self.miss[at],
                self.holes[lo - self.lo:hi - self.lo])


def _widest_span(positions, window, batch, cap, block=4096):
    """Widest ``batch``-anchor span not above ``cap`` (0 if none), streamed."""
    m, widest = positions.size, 0
    for lo in range(0, m, block):
        first = np.arange(lo, min(m, lo + block))
        last = np.minimum(first + batch, m) - 1
        span = np.searchsorted(positions, positions[last] + window,
                               side="right") - first
        span = span[span <= cap]
        if span.size:
            widest = max(widest, int(span.max()))
    return widest


def windowed_ld(dosage, positions, *, window, thr_r2, chunk=256,
                max_memory_bytes=64 << 20):
    """Windowed sparse upper-triangle LD with pairwise-complete Pearson r.

    ``dosage`` is either an ``(n, m)`` int8 matrix (missing calls ``-1``) or a
    block reader exposing ``read_columns(start, stop)`` (e.g. the PLINK source
    used by ``ld-build``). ``positions`` are per-variant coordinates in the
    same units as ``window`` (bp for a physical window); a pair is considered
    only when the coordinate difference is ``<= window``. Entries with
    ``r^2 < thr_r2`` or a non-finite r (a pairwise-constant pair) are dropped,
    so the returned structure is exactly the set the splitter accounting
    counts. Both genotype slabs and correlation products are tiled under
    ``max_memory_bytes`` (default 64 MiB). The budget covers array workspace,
    not the input, returned sparse LD, or BLAS/runtime overhead. ``chunk``
    limits anchor columns, not genomic window width. Wide windows do not
    imply chromosome-wide dosage allocations. When one anchor batch's span
    (window plus 64 anchors) fits the budget, every variant is
    decoded once into a ring of float32 columns; wider spans re-read
    partner slabs per anchor chunk. Either way each r is bit-identical to
    the six-float64-GEMM evaluation: integer calls make every moment sum an
    exact integer, whatever evaluates it.

    A variant with no observed-sample variance raises: like bigsnpr's
    non-zero-diagonal assertion, a constant or all-missing variant means the
    reference was not QC'ed for this purpose.
    """
    reader = dosage if hasattr(dosage, "read_columns") else _MatrixReader(dosage)
    n, m = reader.shape
    chunk = _integer_at_least("chunk", chunk, 1)
    budget = _integer_at_least("max_memory_bytes", max_memory_bytes, 1)
    window = _finite_control("window", window, lower=0.0)
    if window == 0:
        raise ValueError("window must be positive")
    thr_r2 = _finite_control("thr_r2", thr_r2, lower=0.0, upper=1.0)
    if thr_r2 == 1:
        raise ValueError("thr_r2 must be in [0, 1)")
    if m == 0:
        return WindowedLD(np.zeros(1, dtype=np.int64),
                          np.zeros(0, dtype=np.int64),
                          np.zeros(0), 0)
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape != (m,) or not np.all(np.isfinite(positions)):
        raise ValueError("positions must be m finite values in the window's units")
    if np.any(np.diff(positions) < 0):
        raise ValueError("positions must be sorted within the region")
    if n < 2:
        raise ValueError("LD construction needs at least two samples")
    # Slab-path accounting: three dosage moments (float64 at worst; float32
    # slabs use less), missing-sample indices, decoding temporaries, and
    # headroom for the cross-products and their elementwise arithmetic.
    # Even one anchor/partner pair must fit before a reader is touched.
    dosage_bytes = 32 * n
    if budget < 2 * dosage_bytes + 128:
        raise MemoryError("max_memory_bytes cannot hold one LD anchor/partner pair")
    anchors_max = min(chunk, max(1, budget // (4 * dosage_bytes)))
    batch_max = min(_BATCH, anchors_max)
    # Band path: the band stores float32 x, g, x2 and int32 missing-sample
    # indices (<= 16n bytes) per column plus 128 bytes per tile cell of
    # product workspace; one decode piece's temporaries (~16n per column) sit
    # on top. Each band step is one anchor batch, so it needs only the
    # batch's span (window + batch), not a whole anchor chunk's.
    band_cap = ((budget - 16 * n * min(_PIECE, m))
                // (16 * n + 160 + 128 * batch_max))
    widest = _widest_span(positions, window, batch_max, band_cap)
    band = _Band(n, widest) if widest else None
    rows_j, rows_r = [], []
    counts = np.zeros(m, dtype=np.int64)
    start = 0
    while start < m:
        anchors = min(batch_max, m - start)
        stops = np.searchsorted(positions, positions[start:start + anchors] + window,
                                side="right")
        stop = int(stops[-1])
        use_band = band is not None and stop - start <= band.cap
        if use_band and not band.advance(reader, start, stop):
            band, use_band = None, False
        if use_band:
            # Every variant is decoded once, and the batch multiplies only
            # its upper band [start + 1, stop): row-major CSR as it stands.
            if stop > start + 1:
                anchor = [slab for _, slab in band.view(start, start + anchors)]
                anchor = anchor[0] if len(anchor) == 1 else _concat(anchor)
                r = [_pairwise_complete_tile(anchor, partner)
                     for _, partner in band.view(start + 1, stop)]
                r = r[0] if len(r) == 1 else np.hstack(r)
                i, j, v = _kept(r, start, start + 1, stops, thr_r2)
                del r, anchor
                counts[start:start + anchors] = np.bincount(i, minlength=anchors)
                rows_j.append(j)
                rows_r.append(v)
            start += anchors
            continue
        # A span too wide for the band (or calls not float32-exact): separate
        # anchor and partner slabs, re-read for every anchor chunk.
        anchors = min(anchors_max, m - start)
        batch = min(batch_max, anchors)
        stops = np.searchsorted(positions, positions[start:start + anchors] + window,
                                side="right")
        stop = int(stops[-1])
        anchor = _decode(reader, start, start + anchors, n)
        width = max(1, (budget - dosage_bytes * anchors)
                    // (dosage_bytes + 128 * batch))
        hits = []
        for left in range(start, stop, width):
            right = min(stop, left + width)
            partner = _decode(reader, left, right, n)
            for first in range(0, anchors, batch):
                last = min(anchors, first + batch)
                p0 = max(left, start + first + 1)
                p1 = min(right, int(stops[last - 1]))
                if p1 <= p0:
                    continue
                r = _pairwise_complete_tile(_cols(anchor, first, last),
                                            _cols(partner, p0 - left, p1 - left))
                i, j, v = _kept(r, start + first, p0, stops[first:last], thr_r2)
                hits.append((i + first, j, v))
                del r
            del partner
        del anchor
        if hits:
            i, j, v = (np.concatenate(h) for h in zip(*hits))
            # Partner tiles are visited tile-major; restore row-major,
            # ascending CSR (stable, so each row keeps its column order).
            order = np.argsort(i, kind="stable")
            counts[start:start + anchors] = np.bincount(i, minlength=anchors)
            rows_j.append(j[order])
            rows_r.append(v[order])
        del hits
        start += anchors
    if rows_j:
        cols = np.concatenate(rows_j)
        r = np.concatenate(rows_r)
    else:
        cols = np.zeros(0, dtype=np.int64)
        r = np.zeros(0)
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return WindowedLD(indptr, cols, r, int(m))


def _suffix_kernel(indptr, cols, r, thr_r2, max_r2, m):
    """Prefix sums of kept r^2 plus each row's last max_r2 violator.

    ``gcum[k]`` sums the kept ``r^2`` of flat entries ``[0:k)``, so the kept
    r^2 of row ``i`` from flat position ``k`` on is ``gcum[indptr[i+1]] -
    gcum[k]`` -- the L(i, .) table of the paper as a difference array.
    ``viol_col[i]`` is the *largest* partner column whose kept ``r^2``
    exceeds ``max_r2`` (or ``0`` when there is none, sitting below every
    boundary position): L(i, j) is +Inf exactly when some violator lies at
    or beyond ``j``, which is precisely ``j <= viol_col[i]`` with the
    largest one. bigsnpr's get_L propagates the same +Inf to all smaller j.
    """
    nnz = len(r)
    gcum = np.zeros(nnz + 1)
    viol_col = np.zeros(m, dtype=np.int64)
    total = 0.0
    for i in range(m):
        for k in range(indptr[i], indptr[i + 1]):
            rv = float(r[k])
            r2 = rv * rv
            if r2 >= thr_r2:
                total += r2
                if r2 > max_r2 and cols[k] > viol_col[i]:
                    viol_col[i] = cols[k]
            gcum[k + 1] = total
    return gcum, viol_col


def _scan_column(indptr, cols, gcum, viol_col, col, min_size, max_size,
                 max_cost, pos_scaled, e_val, out, fill):
    """Grow blocks ``[row..col]`` leftward from ``col``; count the feasible ones.

    Returns how many blocks ending at ``col`` are enumerated and, with
    ``fill``, writes their leakage to ``e_val[out:]`` in scan order (the
    block of ``min_size`` first). Both passes of :func:`_enumerate_e_kernel`
    run this one scan, so the counted and the filled entries cannot drift.
    """
    pos_min = pos_scaled[col] - 1.0
    e = 0.0
    count = 0
    n_out = 0
    row = col
    while row >= 0:
        if pos_scaled[row] < pos_min:
            break
        if col + 1 <= viol_col[row]:
            break
        a, b = indptr[row], indptr[row + 1]
        lo, hi = a, b
        while lo < hi:
            mid = (lo + hi) // 2
            if cols[mid] < col + 1:
                lo = mid + 1
            else:
                hi = mid
        e += gcum[b] - gcum[lo]
        if e > max_cost:
            break
        count += 1
        if count >= min_size:
            if fill:
                e_val[out + n_out] = e
            n_out += 1
        if count >= max_size:
            break
        row -= 1
    return n_out


_scan_column = _jit(_scan_column)


def _enumerate_e_kernel(indptr, cols, gcum, viol_col, m, min_size, max_size,
                        max_cost, pos_scaled):
    """Feasible non-final blocks [row..col] as flat per-column lists.

    ``e_val[t]`` is a block's leakage: the kept r^2 between the block
    ``[row..col]`` and every variant right of ``col``. A block is enumerated
    only when its size is in ``[min_size, max_size]``, its scaled position
    span is at most 1, and its leakage is ``<= max_cost``; leakage is
    nondecreasing as the block grows left, so the same conditions terminate
    each column's scan early. A block ending at ``m - 1`` would leave no
    room for the blocks after it, so the last column is never enumerated.

    A column's blocks are the consecutive rows ``col - (min_size - 1)``,
    ``col - min_size``, ... up to the first break, so entry ``t`` starts at
    row ``col - (min_size - 1) - (t - e_indptr[col])``. Only the leakage is
    stored (8 bytes per block; an explicit row index doubled that).
    """
    e_indptr = np.zeros(m + 1, dtype=np.int64)
    unused = np.zeros(0)
    for col in range(m - 2, -1, -1):
        e_indptr[col + 1] = _scan_column(
            indptr, cols, gcum, viol_col, col, min_size, max_size, max_cost,
            pos_scaled, unused, 0, False)
    # Prefix the counts in their final buffer; the last column has none.
    running = 0
    for col in range(m):
        running += e_indptr[col + 1]
        e_indptr[col + 1] = running
    e_val = np.empty(int(e_indptr[m]))
    for col in range(m - 2, -1, -1):
        _scan_column(indptr, cols, gcum, viol_col, col, min_size, max_size,
                     max_cost, pos_scaled, e_val, e_indptr[col], True)
    return e_indptr, e_val


def _dp_kernel(m, n_k, min_size, max_size, max_cost, pos_scaled,
               e_indptr, e_val):
    """Forward DP over (first variant of the suffix, blocks remaining).

    ``C1[row, k]`` is the minimal total leakage of partitioning ``[row..m)``
    into ``k + 1`` feasible blocks, ``C2`` the matching ``sum(size^2)``
    tie-breaker, ``best_ind`` the first block's exclusive end (the sentinel
    ``m`` in the one-block base case). Transitions add a non-final block
    from the enumerated lists, whose rows are implicit (see
    :func:`_enumerate_e_kernel`); layers stop early once the optimum is both
    over budget and worse than the previous layer -- the same heuristic
    break as bigsnpr, safe whenever the remaining infeasibility comes from
    the size bounds.
    """
    C1 = np.full((m, n_k), np.inf)
    C2 = np.full((m, n_k), np.inf)
    best_ind = np.zeros((m, n_k), dtype=np.int32)
    pos_min_last = pos_scaled[m - 1] - 1.0
    for size in range(min_size, max_size + 1):
        row = m - size
        if row < 0:
            break
        if pos_scaled[row] < pos_min_last:
            break
        C1[row, 0] = 0.0
        C2[row, 0] = float(size * size)
        best_ind[row, 0] = m
    for k in range(1, n_k):
        for col in range(m - 2, -1, -1):
            nxt = col + 1
            c1_prev = C1[nxt, k - 1]
            if c1_prev == np.inf:
                continue
            c2_prev = C2[nxt, k - 1]
            a, b = e_indptr[col], e_indptr[col + 1]
            row = col - (min_size - 1)          # entry a; one row left per t
            for t in range(a, b):
                cost1 = e_val[t] + c1_prev
                if cost1 < C1[row, k]:
                    C1[row, k] = cost1
                    C2[row, k] = float((col - row + 1) ** 2) + c2_prev
                    best_ind[row, k] = col + 1
                elif cost1 == C1[row, k]:
                    cost2 = float((col - row + 1) ** 2) + c2_prev
                    if cost2 < C2[row, k]:
                        C2[row, k] = cost2
                        best_ind[row, k] = col + 1
                row -= 1
        if C1[0, k] > max_cost and C1[0, k] > C1[0, k - 1]:
            break
    return C1, C2, best_ind


def _perc_kept_kernel(indptr, cols, block_id, m):
    """Share of kept LD entries that survive inside the chosen blocks."""
    within = 0
    for i in range(m):
        bi = block_id[i]
        for k in range(indptr[i], indptr[i + 1]):
            if block_id[cols[k]] == bi:
                within += 1
    kept = indptr[m]
    return (m + 2.0 * within) / (m + 2.0 * kept)


_suffix_kernel_jit = _jit(_suffix_kernel)
_enumerate_e_kernel_jit = _jit(_enumerate_e_kernel)
_dp_kernel_jit = _jit(_dp_kernel)
_perc_kept_kernel_jit = _jit(_perc_kept_kernel)


def _backtrack(best_ind, k_blocks, m):
    """First-block ends of the optimal ``k_blocks`` partition, last == m."""
    bounds = []
    row, k = 0, k_blocks - 1
    while k >= 0:
        b = int(best_ind[row, k])
        if b <= row:
            raise ValueError("internal error: non-increasing block boundary")
        bounds.append(b)
        row = b
        k -= 1
    if bounds[-1] != m:
        raise ValueError("internal error: backtrack did not reach the end")
    return bounds


def ldsplit(ld, *, thr_r2, min_size, max_size, max_r2=0.3, max_cost=None,
            max_K=500, pos_scaled=None):
    """Optimal LD block partitions for every number of blocks up to ``max_K``.

    Parameters mirror ``bigsnpr::snp_ldsplit``. ``ld`` is a
    :class:`WindowedLD` (see :func:`windowed_ld`); ``thr_r2`` must match the
    build threshold so the counted pairs are exactly the stored ones.
    ``pos_scaled`` optionally carries positions scaled so a block may span
    at most 1.0 (bp divided by the span limit in bp); ``None`` disables the
    span constraint. ``max_cost`` defaults to ``m / 200`` and both prunes
    blocks whose own leakage exceeds it and filters the returned candidates.

    Returns a list of candidates, one per feasible block count ``K`` with
    ``cost <= max_cost`` up to the dynamic programme's early stop (see the
    module docstring), each a dict with ``n_block``, ``cost``, ``cost2``
    (``sum(size^2)``), ``perc_kept`` (kept-entry share inside blocks) and
    ``all_size``. The list is empty when no partition satisfies the bounds.
    """
    warn_no_numba()
    m = int(ld.m)
    min_size = _integer_at_least("min_size", min_size, 1)
    max_size = _integer_at_least("max_size", max_size, 1)
    max_K = _integer_at_least("max_K", max_K, 1)
    thr_r2 = _finite_control("thr_r2", thr_r2, lower=0.0, upper=1.0)
    if thr_r2 == 1:
        raise ValueError("thr_r2 must be in [0, 1)")
    max_r2 = _finite_control("max_r2", max_r2, lower=0.0, upper=1.0)
    if not 1 <= min_size <= max_size:
        raise ValueError("need 1 <= min_size <= max_size")
    if min_size > m:
        raise ValueError(f"min_size={min_size} exceeds the {m} variants given")
    max_size = min(max_size, m)
    if max_cost is None:
        max_cost = m / 200.0
    max_cost = _finite_control("max_cost", max_cost, lower=0.0)
    # More blocks than m // min_size cannot fit; the cap also bounds the DP
    # tables, which bigsnpr allocates at the full max_K regardless.
    n_k = max(1, min(int(max_K), m // min_size))
    pos = (np.zeros(m) if pos_scaled is None
           else np.asarray(pos_scaled, dtype=np.float64))
    if pos.shape != (m,):
        raise ValueError("pos_scaled must have one value per variant")
    if not np.all(np.isfinite(pos)) or np.any(np.diff(pos) < 0):
        raise ValueError("pos_scaled must be finite and sorted")

    gcum, viol_col = _suffix_kernel_jit(
        ld.indptr, ld.cols, ld.r, float(thr_r2), float(max_r2), m)
    e_indptr, e_val = _enumerate_e_kernel_jit(
        ld.indptr, ld.cols, gcum, viol_col, m, int(min_size), int(max_size),
        float(max_cost), pos)
    C1, C2, best_ind = _dp_kernel_jit(
        m, n_k, int(min_size), int(max_size), float(max_cost), pos,
        e_indptr, e_val)

    candidates = []
    for k in range(n_k):
        cost = C1[0, k]
        if not np.isfinite(cost) or cost > max_cost:
            continue
        bounds = _backtrack(best_ind, k + 1, m)
        sizes = np.diff([0, *bounds])
        if sizes.min() < min_size or sizes.max() > max_size:
            raise ValueError("internal error: block outside the size bounds")
        block_id = np.repeat(np.arange(len(sizes)), sizes)
        perc = _perc_kept_kernel_jit(ld.indptr, ld.cols, block_id, m)
        cost2 = float(np.sum(sizes.astype(np.float64) ** 2))
        if abs(cost2 - C2[0, k]) > 1e-6 * max(1.0, cost2):
            raise ValueError("internal error: cost2 disagreement with the DP")
        candidates.append({"n_block": int(k + 1), "cost": float(cost),
                           "cost2": cost2, "perc_kept": float(perc),
                           "all_size": [int(s) for s in sizes]})
    return candidates


def _region_bounds(chrom):
    """[start, stop) runs of a chromosome array with one run per label."""
    m = len(chrom)
    if m == 0:
        return []
    starts = np.concatenate(([0], np.flatnonzero(chrom[1:] != chrom[:-1]) + 1))
    if np.unique(chrom[starts]).size != starts.size:
        raise ValueError("ld-split requires one contiguous run per chromosome "
                         "in the PLINK BIM")
    return [*starts.tolist(), m]


#: House defaults for the split, carried over unchanged from the R recipe.
#: They are explicit starting controls, not calibrated recommendations.
MIN_SIZE_DEFAULT = 500
MAX_SIZE_DEFAULT = 10_000
WINDOW_KB_DEFAULT = 3_000
THR_R2_DEFAULT = 0.02
MAX_R2_DEFAULT = 0.3
MAX_COST_PER_VARIANT_DEFAULT = 1.0 / 200.0
MAX_K_DEFAULT = 500


def main(argv=None):
    """Run ``ldpred3 ld-split``; ``argv`` excludes the subcommand name."""
    # prog is spelled out: dispatched by hand in cli.main, not an argparse
    # subparser, so the default would drop "ld-split" from usage and errors.
    ap = argparse.ArgumentParser(prog="ldpred3 ld-split",
                                 description=__doc__.splitlines()[0],
                                 allow_abbrev=False)
    ap.add_argument("--plink", required=True,
                    help="QC'ed, chromosome-grouped, position-sorted PLINK "
                         "reference prefix (.bed/.bim/.fam)")
    ap.add_argument("--out", required=True, metavar="TSV",
                    help="new SNP/BLOCK block map for ld-build --block-map; "
                         "an audit table is written next to it; refuses to "
                         "overwrite either")
    ap.add_argument("--min-size", type=int, default=MIN_SIZE_DEFAULT,
                    help=f"fewest variants per block and chromosome (default: {MIN_SIZE_DEFAULT})")
    ap.add_argument("--max-size", type=int, default=MAX_SIZE_DEFAULT,
                    help=f"most variants per block (default: {MAX_SIZE_DEFAULT})")
    window = ap.add_mutually_exclusive_group()
    window.add_argument("--window-kb", type=float, default=WINDOW_KB_DEFAULT,
                        metavar="F",
                        help=f"physical LD window in kb (default: "
                             f"{WINDOW_KB_DEFAULT}); a pair beyond it is "
                             "never counted")
    window.add_argument("--window-cm", type=float, metavar="F",
                        help="genetic LD window in cM, using the BIM's "
                             "centimorgan column")
    window.add_argument("--window-variants", type=int, metavar="N",
                        help="LD window counted in variants instead of "
                             "distance")
    ap.add_argument("--thr-r2", type=float, default=THR_R2_DEFAULT,
                    metavar="R2",
                    help=f"pairs below this r^2 are ignored everywhere "
                         f"(default: {THR_R2_DEFAULT})")
    ap.add_argument("--max-r2", type=float, default=MAX_R2_DEFAULT, metavar="R2",
                    help=f"pairs above this r^2 may not be split across blocks "
                         f"(default: {MAX_R2_DEFAULT})")
    ap.add_argument("--max-cost-per-variant", type=float,
                    default=MAX_COST_PER_VARIANT_DEFAULT, metavar="F",
                    help="per-variant budget for the total cross-block r^2; "
                         "candidates above it are dropped "
                         f"(default: {MAX_COST_PER_VARIANT_DEFAULT:.5f})")
    ap.add_argument("--max-k", type=int, default=MAX_K_DEFAULT, metavar="K",
                    help=f"most blocks to consider per region "
                         f"(default: {MAX_K_DEFAULT})")
    ap.add_argument("--max-span-kb", type=float, default=None, metavar="F",
                    help="also cap each block's physical span at this many kb "
                         "(optional; off by default)")
    args = ap.parse_args(argv)
    audit_path = args.out + ".audit.tsv"
    if os.path.exists(args.out) or os.path.exists(audit_path):
        ap.error("--out already exists (or its audit table does); "
                 "choose a new path")
    if not 1 <= args.min_size <= args.max_size:
        ap.error("need 1 <= --min-size <= --max-size")
    if args.max_k < 1:
        ap.error("--max-k must be positive")
    if not 0.0 <= args.thr_r2 < 1.0:
        ap.error("--thr-r2 must be in [0, 1)")
    if not 0.0 <= args.max_r2 <= 1.0:
        ap.error("--max-r2 must be in [0, 1]")
    if not np.isfinite(args.max_cost_per_variant) or args.max_cost_per_variant < 0:
        ap.error("--max-cost-per-variant must be finite and >= 0")
    if args.window_variants is not None and args.window_variants < 1:
        ap.error("--window-variants must be positive")
    for flag, value in (("--window-cm", args.window_cm),
                        ("--window-kb", args.window_kb),
                        ("--max-span-kb", args.max_span_kb)):
        if value is not None and (not np.isfinite(value) or value <= 0):
            ap.error(f"{flag} must be finite and positive")

    variants, samples, index, n_total = _read_plink_metadata(args.plink)
    if len(samples) < 2:
        ap.error("LD splitting needs at least two samples")
    try:
        bounds = _region_bounds(variants.chrom)
    except ValueError as exc:
        ap.error(str(exc))
    if args.window_cm is not None:
        coords = np.asarray(variants.cm, dtype=np.float64)
        unit, window_value, window_display = "cm", args.window_cm, args.window_cm
    elif args.window_variants is not None:
        coords = np.arange(len(variants), dtype=np.float64)
        unit = "variants"
        window_value = window_display = float(args.window_variants)
    else:
        coords = np.asarray(variants.pos, dtype=np.float64)
        unit, window_display = "kb", args.window_kb
        window_value = args.window_kb * 1000.0        # bp, matching coords
    if not np.all(np.isfinite(coords)):
        ap.error("coordinates must be finite")
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if np.any(np.diff(coords[lo:hi]) < 0):
            ap.error("coordinates must be sorted within each chromosome")
        if args.window_cm is not None and (coords[lo] < 0 or coords[hi - 1] == coords[lo]):
            ap.error("--window-cm requires an informative, non-negative genetic "
                     "map on each chromosome; the BIM CM column is constant or invalid")
        if args.max_span_kb is not None:
            pos = np.asarray(variants.pos[lo:hi], dtype=np.float64)
            if not np.all(np.isfinite(pos)) or np.any(np.diff(pos) < 0):
                ap.error("--max-span-kb requires finite, sorted physical positions")

    source = _PlinkDosageSource(args.plink, len(samples), n_total, index)
    print(f"LDpred3 {__version__}: LD splitting for {len(samples)} reference "
          f"samples, {len(variants)} variants; window {window_display} "
          f"{unit}, sizes {args.min_size}-{args.max_size}, thr_r2 "
          f"{args.thr_r2}, max_r2 {args.max_r2}", flush=True)
    labels = np.empty(len(variants), dtype=object)
    audit = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        chrom = str(variants.chrom[lo])
        m = hi - lo
        if m < args.min_size:
            ap.error(f"chromosome {chrom} has {m} variants, fewer than "
                     f"--min-size {args.min_size}")
        try:
            ld = windowed_ld(source.subset(np.arange(lo, hi)), coords[lo:hi],
                             window=window_value, thr_r2=args.thr_r2)
        except ValueError as exc:
            local = getattr(exc, "variant_index", None)
            if local is not None:
                row = int(index[lo + local])
                ap.error(f"variant {variants.id[lo + local]} (BIM index {row}, "
                         f"{chrom}:{variants.pos[lo + local]}) has no observed-sample "
                         "variance; QC the reference before choosing blocks")
            ap.error(str(exc))
        max_cost = args.max_cost_per_variant * m
        pos_scaled = (None if args.max_span_kb is None else
                      np.asarray(variants.pos[lo:hi], dtype=np.float64)
                      / (args.max_span_kb * 1000.0))
        candidates = ldsplit(
            ld, thr_r2=args.thr_r2, min_size=args.min_size,
            max_size=args.max_size, max_r2=args.max_r2, max_cost=max_cost,
            max_K=args.max_k, pos_scaled=pos_scaled)
        if not candidates:
            ap.error(f"no admissible partition for chromosome {chrom}; "
                     "review the bounds and LD controls")
        chosen = max(candidates, key=lambda row: row["n_block"])
        labels[lo:hi] = [f"chr{chrom}_block{b + 1}"
                         for b in range(chosen["n_block"])
                         for _ in range(chosen["all_size"][b])]
        audit.append({
            "CHR": chrom, "SNPS": m, "BLOCKS": chosen["n_block"],
            "COST": chosen["cost"], "COST2": chosen["cost2"],
            "PERC_KEPT": chosen["perc_kept"], "CANDIDATES": len(candidates),
            "WINDOW": window_display, "WINDOW_UNIT": unit,
            "THR_R2": args.thr_r2, "MAX_R2": args.max_r2,
            "MAX_COST": max_cost,
        })
        print(f"chr{chrom}: {chosen['n_block']} blocks, cost "
              f"{chosen['cost']:.2f}, perc_kept {chosen['perc_kept']:.4f}, "
              f"{len(candidates)} candidate(s)", flush=True)

    # Both tables are staged in full before either is published, so a failed
    # or killed write leaves no short map (and nothing that blocks a rerun).
    fields = list(audit[0])
    with (_atomic_output(audit_path, newline="") as audit_handle,
          _atomic_output(args.out, newline="") as handle):
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["SNP", "BLOCK"])
        for snp, label in zip(variants.id, labels):
            writer.writerow([str(snp), label])
        writer = csv.DictWriter(audit_handle, fieldnames=fields, delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    print(f"Wrote {args.out} with {len(variants)} rows in exact BIM order "
          f"(audit: {audit_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
