"""Sparse annotation moments for EB functional updates."""

import hashlib
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from ._numba import _jit_nogil, _jit_parallel, prange
from ._annotation_ops import _can_fuse_annotations


SPARSE_MAX_BYTES = 256 * 1024 ** 2
_MOMENT_PART_ROWS = 8192
_MOMENT_PART_MAX_BYTES = 16 * 1024 ** 2


@_jit_nogil
def _binary_columns(raw, active):
    binary = np.ones(active.size, dtype=np.bool_)
    for i in range(raw.shape[0]):
        for j in range(active.size):
            x = raw[i, active[j]]
            if x != 0 and x != 1:
                binary[j] = False
    return binary


@_jit_nogil
def _row_offsets(raw, active, origin):
    offsets = np.zeros(raw.shape[0] + 1, dtype=np.int64)
    for i in range(raw.shape[0]):
        count = 0
        for j in range(active.size):
            count += raw[i, active[j]] != origin[j]
        offsets[i + 1] = offsets[i] + count
    return offsets


@_jit_nogil
def _fill_rows(raw, active, origin, scales, offsets, columns, values):
    for i in range(raw.shape[0]):
        pos = offsets[i]
        for j in range(active.size):
            x = float(raw[i, active[j]]) - origin[j]
            if x != 0:
                columns[pos] = j
                values[pos] = x / scales[j]
                pos += 1


@_jit_nogil
def _encodes_rows(raw, active, origin, scales, offsets, columns, values):
    """Whether the CSR arrays are exactly :func:`_fill_rows`'s output for
    ``raw``, row by row (the same strict arithmetic, so equality is exact)."""
    for i in range(raw.shape[0]):
        pos = offsets[i]
        end = offsets[i + 1]
        for j in range(active.size):
            x = float(raw[i, active[j]]) - origin[j]
            if x != 0:
                if pos == end or columns[pos] != j or values[pos] != x / scales[j]:
                    return False
                pos += 1
        if pos != end:
            return False
    return True


def _checked_standardization(raw, active, means, scales):
    """``active`` as int64 and float64 ``means``/``scales``, after O(K) checks."""
    if np.ndim(raw) != 2:
        raise ValueError("annotations must be a 2D matrix")
    active = np.asarray(active)
    if active.ndim != 1 or not np.issubdtype(active.dtype, np.integer):
        raise ValueError("active must be a one-dimensional integer array")
    active = active.astype(np.int64, copy=False)
    if np.any((active < 0) | (active >= raw.shape[1])):
        raise ValueError("active columns lie outside the annotation matrix")
    means = np.asarray(means, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    if means.shape != active.shape or scales.shape != active.shape:
        raise ValueError("means and scales need one entry per active column")
    if not (np.all(np.isfinite(means)) and np.all(np.isfinite(scales))
            and np.all(scales > 0)):
        raise ValueError("means must be finite and scales finite and positive; "
                         "drop constant annotation columns")
    return active, means, scales


def design_key(raw, active, means, scales):
    """A digest of the standardized design a sparse copy or learner describes."""
    h = hashlib.sha256(repr(tuple(np.shape(raw))).encode())
    for x, dtype in ((active, np.int64), (means, np.float64), (scales, np.float64)):
        h.update(np.ascontiguousarray(x, dtype=dtype).tobytes())
    return h.hexdigest()


class _MomentRows:
    """Both formats accumulate the same full, centered float64 moments."""

    @property
    def moment_parts(self):
        # Use the same row partition for a single chain and a four-slot
        # group. Cap the packed partials even for a very wide, sparse map.
        k = self.centre.size + 1
        group_part_bytes = 4 * 8 * (k + k * (k + 1) // 2)
        rows = self.offsets.size - 1
        return max(1, min(8, (rows + _MOMENT_PART_ROWS - 1) // _MOMENT_PART_ROWS,
                          _MOMENT_PART_MAX_BYTES // group_part_bytes))

    def moments(self, pip, link, grad, hessian, *, parallel=False):
        if self.moment_parts == 1:
            _sparse_moments(self.offsets, self.columns, self.values, self.centre,
                            pip, link, grad, hessian)
        else:
            # One chain takes the scalar kernel; lockstep subsets, even a lone
            # active slot, keep the batched one (same parts, fold and order).
            kernel = _single_moments_parallel if parallel else _single_moments
            kernel(self.offsets, self.columns, self.values, self.centre, pip, link,
                   self.moment_parts, grad[None, :], hessian[None, :, :])

    def batched_moments(self, pip, link, slots, grad, hessian, *, parallel):
        kernel = _sparse_moments_parallel if parallel else _sparse_moments_batched
        kernel(self.offsets, self.columns, self.values, self.centre,
               pip, link, slots, self.moment_parts, grad, hessian)


@dataclass(frozen=True)
class SparseAnnotations(_MomentRows):
    """Read-only fit-scoped CSR arrays, shared by every chain.

    Write the standardized design X=Z-1c'. Common binary ones are
    complemented. Continuous means exceeding one SD are removed before
    compression; hence abs(c)<=1 and the centering correction is bounded.
    Dense designs and designs exceeding the storage budget return None.
    """

    offsets: np.ndarray
    columns: np.ndarray
    values: np.ndarray
    centre: np.ndarray
    #: Shape, active columns, means and scales it was built from; a learner
    #: refuses a sparse design built for another one.
    design_key: str
    #: Per-column compression origin. With it a learner also checks the rows
    #: themselves (:meth:`encodes`): a row permutation keeps the key.
    origin: np.ndarray

    @classmethod
    def from_prepared(cls, prep, *, max_density=1.0 / 3.0):
        return cls.from_standardized(
            prep.raw, prep.active_idx, prep.means, prep.scales,
            max_density=max_density)

    @classmethod
    def from_standardized(cls, raw, active, means, scales, *, max_density=1.0 / 3.0):
        """Compress a validated virtual design ``(raw[:, active]-means)/scales``.

        The caller owns validation and must keep the source unchanged. Means
        and positive scales correspond to the active columns, in their order.
        Returns None when compression is unsupported or not worthwhile.
        """
        raw = np.asarray(raw)
        active, means, scales = _checked_standardization(raw, active, means, scales)
        m, d = raw.shape[0], active.size
        if (not _can_fuse_annotations(raw) or d == 0
                or (m + 1) * 8 > SPARSE_MAX_BYTES):
            return None
        binary = _binary_columns(raw, active)
        origin = np.where(np.abs(means) > scales, means, 0.)
        origin[binary] = (means[binary] > .5).astype(float)
        centre = (means - origin) / scales
        offsets = _row_offsets(raw, active, origin)
        size = int(offsets[-1])
        dtype = (np.uint8 if d <= 256 else
                 np.uint16 if d <= 65536 else np.int64)
        payload_bytes = size * (8 + np.dtype(dtype).itemsize)
        if (size > m * d * max_density
                or offsets.nbytes + centre.nbytes + payload_bytes > SPARSE_MAX_BYTES):
            return None
        columns, values = np.empty(size, dtype=dtype), np.empty(size)
        _fill_rows(raw, active, origin, scales,
                   offsets, columns, values)
        for array in (offsets, columns, values, centre, origin):
            array.flags.writeable = False
        return cls(offsets, columns, values, centre,
                   design_key(raw, active, means, scales), origin)

    def encodes(self, raw, active, scales):
        """Whether these arrays compress exactly ``raw``'s active columns.

        One pass over the rows with no copy. ``scales`` are the active
        columns' (validated as for :meth:`from_standardized`).
        :meth:`from_standardized` compresses only arrays the kernels read, so
        any other array is not its source.
        """
        raw = np.asarray(raw)
        if (raw.ndim != 2 or not _can_fuse_annotations(raw)
                or self.offsets.size != raw.shape[0] + 1
                or self.origin.shape != np.shape(active)
                or self.offsets[-1] != self.columns.size):
            return False
        return bool(_encodes_rows(raw, active, self.origin, scales, self.offsets,
                                  self.columns, self.values))

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (self.offsets, self.columns, self.values, self.centre,
                                      self.origin))

    def project(self, residual, out):
        """Write ``X.T @ residual`` for the standardized slopes, without X.

        Uses O(nnz + M + D) work and O(D) output storage. Rounding differs
        from multiplying the explicitly centered dense design.
        """
        _sparse_project(self.offsets, self.columns, self.values, self.centre,
                        residual, out)


# For wide panels, the column ID also identifies a binary entry's
# standardized value. Only continuous deviations need a per-entry float.
# Both offsets fit signed int32 since every entry costs at least one byte.
COMPACT_MAX_BYTES = 1024 ** 3
_Values = namedtuple("_Values", "implicit starts continuous")


@dataclass(frozen=True)
class _FitRows(_MomentRows):
    offsets: np.ndarray
    columns: np.ndarray
    values: object  # ndarray for ordinary CSR, _Values for implicit binaries
    centre: np.ndarray

    @property
    def compact(self):
        return isinstance(self.values, _Values)

    @property
    def nbytes(self):
        payload = sum(a.nbytes for a in self.values) if self.compact else self.values.nbytes
        return self.offsets.nbytes + self.columns.nbytes + payload + self.centre.nbytes


@_jit_nogil
def _count_compact(raw, active, origin, binary, counts, continuous):
    for i in range(len(raw)):
        n, nc = 0, 0
        for j in range(len(active)):
            if raw[i, active[j]] != origin[j]:
                n += 1
                nc += not binary[j]
        counts[i] = n
        continuous[i] = nc


@_jit_nogil
def _fill_compact(raw, active, origin, scales, binary, offsets, starts, columns, continuous):
    for i in range(len(raw)):
        pos, nc = offsets[i], starts[i]
        for j in range(len(active)):
            x = float(raw[i, active[j]]) - origin[j]
            if x != 0:
                if pos == offsets[i + 1]:
                    raise ValueError("annotations changed during compression")
                columns[pos] = j
                pos += 1
                if not binary[j]:
                    if nc == starts[i + 1]:
                        raise ValueError("annotations changed during compression")
                    continuous[nc] = x / scales[j]
                    nc += 1
        if pos != offsets[i + 1] or nc != starts[i + 1]:
            raise ValueError("annotations changed during compression")


def compact_rows(m, active, means, scales, binary, chunks):
    """Two bounded passes over aligned rows, preserving original column order."""
    d = len(active)
    base = 8 * (m + 1) + 16 * d
    if not 0 < d <= 256 or base > COMPACT_MAX_BYTES:
        return None
    origin = np.where(np.abs(means) > scales, means, 0.)
    origin[binary] = (means[binary] > .5).astype(float)
    centre = (means - origin) / scales
    implicit = np.zeros(d)
    implicit[binary] = (1. - 2. * origin[binary]) / scales[binary]
    offsets = np.zeros(m + 1, dtype=np.int32)
    starts = np.zeros_like(offsets)
    for lo, raw in chunks():
        count = slice(lo + 1, lo + 1 + len(raw))
        _count_compact(raw, active, origin, binary, offsets[count], starts[count])
        del raw
    n, nc = int(offsets.sum(dtype=np.int64)), int(starts.sum(dtype=np.int64))
    if 3 * n > m * d or base + n + 8 * nc > COMPACT_MAX_BYTES:
        return None
    columns = np.empty(n, dtype=np.uint8)
    # Retain ordinary CSR when it fits. Skipping the row decode is faster
    # here, and tiling still avoids retaining a dense copy of the panel.
    if 8 * (m + 1 + d) + 9 * n <= SPARSE_MAX_BYTES:
        offsets = np.cumsum(offsets, dtype=np.int64)
        values = np.empty(n)
        for lo, raw in chunks():
            _fill_rows(raw, active, origin, scales, offsets[lo:], columns, values)
            del raw
        values.flags.writeable = False
    else:
        np.cumsum(offsets, dtype=np.int32, out=offsets)
        np.cumsum(starts, dtype=np.int32, out=starts)
        continuous = np.empty(nc)
        for lo, raw in chunks():
            _fill_compact(raw, active, origin, scales, binary, offsets[lo:], starts[lo:],
                          columns, continuous)
            del raw
        values = _Values(implicit, starts, continuous)
        for a in values:
            a.flags.writeable = False
    for a in (offsets, columns, centre):
        a.flags.writeable = False
    return _FitRows(offsets, columns, values, centre)



@_jit_nogil
def _row_values(values, columns, i, start, end, scratch):
    """Decode once per row, before the quadratic loop over its nonzeros."""
    if hasattr(values, "implicit"):
        nc = values.starts[i]
        for pos in range(start, end):
            x = values.implicit[columns[pos]]
            if x == 0.:
                x = values.continuous[nc]
                nc += 1
            scratch[pos - start] = x
        return scratch, 0
    return values, start


@_jit_nogil
def _sparse_project(offsets, columns, values, centre, residual, out):
    out[:] = 0.
    total = 0.
    for i in range(residual.size):
        value = residual[i]
        total += value
        for pos in range(offsets[i], offsets[i + 1]):
            out[int(columns[pos])] += values[pos] * value
    for j in range(centre.size):
        out[j] -= centre[j] * total


@_jit_nogil
def _sparse_moments(offsets, columns, values, centre, pip, link, grad, hessian):
    """Float64 full moments; only the coefficient matrix is centered."""
    k = centre.size
    grad[:] = 0.
    hessian[:] = 0.
    cross = np.zeros(k)
    scratch = np.empty(256) if hasattr(values, "implicit") else values
    for i in range(pip.size):
        s = link[i]
        w = max(s * (1. - s), 1e-6)
        residual = pip[i] - s
        grad[0] += residual
        hessian[0, 0] += w
        start, end = offsets[i], offsets[i + 1]
        data, base = _row_values(values, columns, i, start, end, scratch)
        for pos in range(start, end):
            j = int(columns[pos])
            x = data[base + (pos - start)]
            grad[j + 1] += x * residual
            cross[j] += x * w
            for other in range(start, pos + 1):
                hessian[j + 1, int(columns[other]) + 1] += x * w * data[base + (other - start)]
    for j in range(k):
        grad[j + 1] -= centre[j] * grad[0]
        hessian[0, j + 1] = cross[j] - centre[j] * hessian[0, 0]
        hessian[j + 1, 0] = hessian[0, j + 1]
        for l in range(j + 1):
            value = (hessian[j + 1, l + 1]
                     - centre[j] * cross[l] - centre[l] * cross[j]
                     + centre[j] * centre[l] * hessian[0, 0])
            hessian[j + 1, l + 1] = value
            hessian[l + 1, j + 1] = value


@_jit_nogil
def _sparse_moment_part(offsets, columns, values, pip, link, slots, lo, hi,
                        grad, lower):
    """Accumulate uncentered moments into a packed triangle (including intercept)."""
    chains = len(slots)  # tuple length is constant in the compiled kernel
    residual = np.empty(chains)
    weight = np.empty(chains)
    weighted = np.empty(chains)
    scratch = np.empty(256) if hasattr(values, "implicit") else values
    for i in range(lo, hi):
        for c in range(chains):
            s = link[slots[c], i]
            residual[c] = pip[slots[c], i] - s
            weight[c] = max(s * (1. - s), 1e-6)
            grad[0, c] += residual[c]
            lower[0, c] += weight[c]
        start, end = offsets[i], offsets[i + 1]
        data, base = _row_values(values, columns, i, start, end, scratch)
        for pos in range(start, end):
            j = int(columns[pos]) + 1
            row = j * (j + 1) // 2
            x = data[base + (pos - start)]
            for c in range(chains):
                grad[j, c] += x * residual[c]
                weighted[c] = x * weight[c]
                lower[row, c] += weighted[c]
            for other in range(start, pos + 1):
                at = row + int(columns[other]) + 1
                y = data[base + (other - start)]
                for c in range(chains):
                    lower[at, c] += weighted[c] * y


@_jit_nogil
def _tiled_row(columns, start, n, data, base, w, residual, grad, lower):
    """One SNP's single-slot terms; ``data[base + p]`` is its p-th value.

    Columns are sorted and unique, so each packed cell gets at most one product
    per SNP. Four rows share each pass over the earlier entries; every product
    is ``(x * w) * y`` as in :func:`_sparse_moment_part`.
    """
    full = n - n % 4
    for p in range(0, full, 4):
        at = start + p
        j0 = int(columns[at]) + 1
        j1 = int(columns[at + 1]) + 1
        j2 = int(columns[at + 2]) + 1
        j3 = int(columns[at + 3]) + 1
        h0 = j0 * (j0 + 1) // 2
        h1 = j1 * (j1 + 1) // 2
        h2 = j2 * (j2 + 1) // 2
        h3 = j3 * (j3 + 1) // 2
        x0 = data[base + p]
        x1 = data[base + p + 1]
        x2 = data[base + p + 2]
        x3 = data[base + p + 3]
        grad[j0, 0] += x0 * residual
        grad[j1, 0] += x1 * residual
        grad[j2, 0] += x2 * residual
        grad[j3, 0] += x3 * residual
        b0 = x0 * w
        b1 = x1 * w
        b2 = x2 * w
        b3 = x3 * w
        lower[h0, 0] += b0
        lower[h1, 0] += b1
        lower[h2, 0] += b2
        lower[h3, 0] += b3
        for q in range(p):
            col = int(columns[start + q]) + 1
            y = data[base + q]
            lower[h0 + col, 0] += b0 * y
            lower[h1 + col, 0] += b1 * y
            lower[h2 + col, 0] += b2 * y
            lower[h3 + col, 0] += b3 * y
        lower[h0 + j0, 0] += b0 * x0
        lower[h1 + j0, 0] += b1 * x0
        lower[h1 + j1, 0] += b1 * x1
        lower[h2 + j0, 0] += b2 * x0
        lower[h2 + j1, 0] += b2 * x1
        lower[h2 + j2, 0] += b2 * x2
        lower[h3 + j0, 0] += b3 * x0
        lower[h3 + j1, 0] += b3 * x1
        lower[h3 + j2, 0] += b3 * x2
        lower[h3 + j3, 0] += b3 * x3
    for p in range(full, n):
        j = int(columns[start + p]) + 1
        row = j * (j + 1) // 2
        x = data[base + p]
        grad[j, 0] += x * residual
        weighted = x * w
        lower[row, 0] += weighted
        for q in range(p + 1):
            lower[row + int(columns[start + q]) + 1, 0] += weighted * data[base + q]


@_jit_nogil
def _compact_select_rows(offsets, columns, implicit, starts, source, pip, link,
                         lo, hi, grad, lower, scratch):
    """Decode by selection: ``source`` is the continuous array, or any valid
    stand-in when it is empty, and the speculative read is clamped in bounds."""
    last = source.size - 1
    for i in range(lo, hi):
        s = link[i]
        residual = pip[i] - s
        w = max(s * (1. - s), 1e-6)
        grad[0, 0] += residual
        lower[0, 0] += w
        start, end = offsets[i], offsets[i + 1]
        nc = starts[i]
        for pos in range(start, end):
            x = implicit[columns[pos]]
            take = x == 0.
            v = source[min(nc, last)]
            scratch[pos - start] = v if take else x
            nc += take
        _tiled_row(columns, start, end - start, scratch, 0, w, residual, grad, lower)


@_jit_nogil
def _single_moment_part(offsets, columns, values, pip, link, lo, hi, grad, lower):
    """:func:`_sparse_moment_part` for one independent chain (1D pip/link)."""
    if hasattr(values, "implicit"):
        scratch = np.empty(256)
        if values.continuous.size:
            _compact_select_rows(offsets, columns, values.implicit, values.starts,
                                 values.continuous, pip, link, lo, hi, grad, lower, scratch)
        else:
            _compact_select_rows(offsets, columns, values.implicit, values.starts,
                                 values.implicit, pip, link, lo, hi, grad, lower, scratch)
    else:
        for i in range(lo, hi):
            s = link[i]
            residual = pip[i] - s
            w = max(s * (1. - s), 1e-6)
            grad[0, 0] += residual
            lower[0, 0] += w
            start, end = offsets[i], offsets[i + 1]
            _tiled_row(columns, start, end - start, values, start, w, residual, grad, lower)


@_jit_nogil
def _centre_parts(centre, slots, grad_parts, lower, grad, hessian):
    """Fold fixed row partitions in order, then center the float64 moments."""
    parts, k, chains = grad_parts.shape
    cross = np.empty(k)
    for c in range(chains):
        g = grad[slots[c]]
        H = hessian[slots[c]]
        g[:] = 0.
        cross[:] = 0.
        for b in range(parts):
            for j in range(k):
                g[j] += grad_parts[b, j, c]
                cross[j] += lower[b, j * (j + 1) // 2, c]
        H[0, 0] = cross[0]
        for j in range(1, k):
            cj = centre[j - 1]
            g[j] -= cj * g[0]
            H[j, 0] = H[0, j] = cross[j] - cj * cross[0]
            row = j * (j + 1) // 2
            for l in range(1, j + 1):
                total = 0.
                for b in range(parts):
                    total += lower[b, row + l, c]
                cl = centre[l - 1]
                H[j, l] = H[l, j] = (total - cj * cross[l] - cl * cross[j]
                                      + cj * cl * cross[0])


def _sparse_moments_parts(offsets, columns, values, centre, pip, link, slots,
                          parts, grad, hessian):
    """Accumulate fixed row partitions, then fold them in order."""
    m = offsets.size - 1
    k = centre.size + 1
    chains = len(slots)
    grad_parts = np.zeros((parts, k, chains))
    lower = np.zeros((parts, k * (k + 1) // 2, chains))
    for b in prange(parts):
        _sparse_moment_part(offsets, columns, values, pip, link, slots,
                            b * m // parts, (b + 1) * m // parts,
                            grad_parts[b], lower[b])
    _centre_parts(centre, slots, grad_parts, lower, grad, hessian)


def _single_moments_parts(offsets, columns, values, centre, pip, link, parts,
                          grad, hessian):
    """The same partitions and fold for one chain, with 1D ``pip``/``link``."""
    m = offsets.size - 1
    k = centre.size + 1
    grad_parts = np.zeros((parts, k, 1))
    lower = np.zeros((parts, k * (k + 1) // 2, 1))
    for b in prange(parts):
        _single_moment_part(offsets, columns, values, pip, link,
                            b * m // parts, (b + 1) * m // parts,
                            grad_parts[b], lower[b])
    _centre_parts(centre, (0,), grad_parts, lower, grad, hessian)


_sparse_moments_batched = _jit_nogil(_sparse_moments_parts)
_sparse_moments_parallel = _jit_parallel(_sparse_moments_parts, nogil=True)
_single_moments = _jit_nogil(_single_moments_parts)
_single_moments_parallel = _jit_parallel(_single_moments_parts, nogil=True)
