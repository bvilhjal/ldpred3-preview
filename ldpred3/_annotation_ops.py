"""Bounded annotation operations over raw values and compact column moments.

Standardization is subtract-then-divide in float64, read straight from each
raw row, so no advanced-indexing copy of the design is made. The projection
kernels follow gwfm's row-wise fusion.
"""

from ._numba import _jit_nogil, _jit_parallel, prange


def _standardized_rows(raw, active, means, scales, start, out):
    """``out[i] = (raw[start+i, active] - means) / scales`` for each out row."""
    for i in prange(out.shape[0]):
        for j in range(active.shape[0]):
            out[i, j] = (float(raw[start + i, active[j]]) - means[j]) / scales[j]


_standardized_rows_jit = _jit_nogil(_standardized_rows)
# Each row keeps its column order; only independent rows run in parallel.
_standardized_rows_parallel_jit = _jit_parallel(_standardized_rows, nogil=True)


def _annotation_matvec(raw, active, means, scales, coefficients, out):
    """``out = coefficients[0] + X @ coefficients[1:]`` for standardized ``X``."""
    for i in prange(raw.shape[0]):
        value = coefficients[0]
        for j in range(active.shape[0]):
            x = (float(raw[i, active[j]]) - means[j]) / scales[j]
            value += x * coefficients[j + 1]
        out[i] = value


_annotation_matvec_jit = _jit_nogil(_annotation_matvec)
_annotation_matvec_parallel_jit = _jit_parallel(_annotation_matvec, nogil=True)


# Four-row blocking: one row's strict ``value += x * coef`` chain is
# latency-bound (~1.07 ns per element at K = 96), and four rows in flight hide
# it. Each row keeps its own column order and operations, so every row equals
# the 1-row kernels above bit for bit.
def _row_linear(raw, active, means, scales, coefficients, i):
    """``coefficients[0] + x_i @ coefficients[1:]``, strict column order."""
    value = coefficients[0]
    for j in range(active.shape[0]):
        x = (float(raw[i, active[j]]) - means[j]) / scales[j]
        value += x * coefficients[j + 1]
    return value


_row_linear_jit = _jit_nogil(_row_linear)


def _rows4_linear(raw, active, means, scales, coefficients, i):
    """:func:`_row_linear` of rows ``i..i+3``, interleaved."""
    v0 = coefficients[0]
    v1 = v0
    v2 = v0
    v3 = v0
    for j in range(active.shape[0]):
        col = active[j]
        mean = means[j]
        scale = scales[j]
        c = coefficients[j + 1]
        v0 += ((float(raw[i, col]) - mean) / scale) * c
        v1 += ((float(raw[i + 1, col]) - mean) / scale) * c
        v2 += ((float(raw[i + 2, col]) - mean) / scale) * c
        v3 += ((float(raw[i + 3, col]) - mean) / scale) * c
    return v0, v1, v2, v3


_rows4_linear_jit = _jit_nogil(_rows4_linear)


def _rows4_linear2(raw, active, means, scales, first, second, i):
    """Two independent four-row predictors from one standardized value.

    Each predictor keeps the strict column order of :func:`_rows4_linear`,
    so the eight outputs equal two calls to that kernel bit for bit.
    """
    v0, v1, v2, v3 = first[0], first[0], first[0], first[0]
    w0, w1, w2, w3 = second[0], second[0], second[0], second[0]
    for j in range(active.shape[0]):
        col = active[j]
        mean = means[j]
        scale = scales[j]
        ca = first[j + 1]
        cb = second[j + 1]
        x0 = (float(raw[i, col]) - mean) / scale
        x1 = (float(raw[i + 1, col]) - mean) / scale
        x2 = (float(raw[i + 2, col]) - mean) / scale
        x3 = (float(raw[i + 3, col]) - mean) / scale
        v0 += x0 * ca
        v1 += x1 * ca
        v2 += x2 * ca
        v3 += x3 * ca
        w0 += x0 * cb
        w1 += x1 * cb
        w2 += x2 * cb
        w3 += x3 * cb
    return v0, v1, v2, v3, w0, w1, w2, w3


_rows4_linear2_jit = _jit_nogil(_rows4_linear2)


def _annotation_matvec_rows4(raw, active, means, scales, coefficients, out):
    """Four-row-blocked twin of :func:`_annotation_matvec` (same bits)."""
    m = raw.shape[0]
    end4 = m - m % 4
    for g in prange(end4 // 4):
        i = 4 * g
        out[i], out[i + 1], out[i + 2], out[i + 3] = _rows4_linear_jit(
            raw, active, means, scales, coefficients, i)
    for i in range(end4, m):
        out[i] = _row_linear_jit(raw, active, means, scales, coefficients, i)


_annotation_matvec_rows4_jit = _jit_nogil(_annotation_matvec_rows4)
_annotation_matvec_rows4_parallel_jit = _jit_parallel(
    _annotation_matvec_rows4, nogil=True)


def _annotation_rmatvec(raw, active, means, scales, vector, out):
    """``out[0] = sum(vector)`` and ``out[1:] = X.T @ vector``, in row order."""
    out[:] = 0.0
    # Reuse each column's moments for four rows. Each sum must still add
    # one term at a time, including the intercept, to keep the same rounding.
    m = raw.shape[0]
    end4 = m - m % 4
    for i in range(0, end4, 4):
        z0, z1, z2, z3 = vector[i], vector[i + 1], vector[i + 2], vector[i + 3]
        out[0] += z0
        out[0] += z1
        out[0] += z2
        out[0] += z3
        for j in range(active.shape[0]):
            col = active[j]
            mean = means[j]
            scale = scales[j]
            total = out[j + 1]
            total += ((float(raw[i, col]) - mean) / scale) * z0
            total += ((float(raw[i + 1, col]) - mean) / scale) * z1
            total += ((float(raw[i + 2, col]) - mean) / scale) * z2
            total += ((float(raw[i + 3, col]) - mean) / scale) * z3
            out[j + 1] = total
    for i in range(end4, m):
        value = vector[i]
        out[0] += value
        for j in range(active.shape[0]):
            x = (float(raw[i, active[j]]) - means[j]) / scales[j]
            out[j + 1] += x * value


_annotation_rmatvec_jit = _jit_nogil(_annotation_rmatvec)


def _can_fuse_annotations(raw):
    """Whether the Numba kernels read ``raw`` (native ints and floats except
    float16, contiguous rows); other arrays take the NumPy path."""
    return (hasattr(_standardized_rows_jit, "py_func")
            and raw.dtype.isnative and raw.dtype.kind in "fiu"
            and raw.dtype.itemsize in (1, 2, 4, 8)
            and not (raw.dtype.kind == "f" and raw.dtype.itemsize == 2)
            # Dropping an explicit leading intercept leaves a row stride,
            # but each row is still contiguous and the kernels index it.
            and (raw.flags.c_contiguous or raw.strides[-1] == raw.dtype.itemsize))
