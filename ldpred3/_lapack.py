"""GIL-free BLAS/LAPACK calls for thread-pooled block work.

SciPy's f2py wrappers (``scipy.linalg.blas``/``lapack``) hold the GIL for the
whole call, so a thread pool over them runs one call at a time: measured at 4
threads, ``dsyrk`` 0.93x and ``dtrsm`` 1.08x of serial, against 1.9x for a
NumPy matmul of the same size. These bind the same routines through the
pointers SciPy exports for Cython (``scipy.linalg.cython_blas`` and
``cython_lapack``), called by ctypes, which releases the GIL around a foreign
call; :func:`ldpred3.viprs._dstemr_top` does the same for ``dstemr``.

Operands are Fortran-ordered float64 arrays, or C-ordered ones passed as their
transposes. The direct Cholesky/inverse calls also accept float32, preserving
DENTIST's working precision and LAPACK arithmetic. :func:`routines` returns
``None`` when SciPy or a pointer is missing; callers retain their fallback.
"""

from __future__ import annotations

import ctypes as _c
import functools

import numpy as np

_INT = _c.POINTER(_c.c_int)
_DBL = _c.POINTER(_c.c_double)
_FLT = _c.POINTER(_c.c_float)
_PTR = _c.c_void_p
_CHR = _c.c_char_p

#: Diagonal-block width of :meth:`_Routines.potrf_lower`; 512 was fastest of
#: 256-2048 at n = 5,980. Below :data:`_CHOLESKY_BLOCKED_FROM` one ``dpotrf``
#: call was 1.2-1.5x faster (milliseconds); from there the blocked route won
#: 1.2-4.7x, and 2.6x already at n = 2,048, where ``dpotrf`` slows sharply.
_CHOLESKY_BLOCK = 512
_CHOLESKY_BLOCKED_FROM = 2048

_SIGNATURES = {
    # dsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc)
    ("cython_blas", "dsyrk"): (_CHR, _CHR, _INT, _INT, _DBL, _PTR, _INT, _DBL, _PTR, _INT),
    # dtrsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
    ("cython_blas", "dtrsm"): (_CHR, _CHR, _CHR, _CHR, _INT, _INT, _DBL, _PTR, _INT, _PTR, _INT),
    ("cython_blas", "strsm"): (_CHR, _CHR, _CHR, _CHR, _INT, _INT, _FLT, _PTR, _INT, _PTR, _INT),
    # dpotrf(uplo, n, a, lda, info)
    ("cython_lapack", "dpotrf"): (_CHR, _INT, _PTR, _INT, _INT),
    ("cython_lapack", "spotrf"): (_CHR, _INT, _PTR, _INT, _INT),
    ("cython_lapack", "dpotri"): (_CHR, _INT, _PTR, _INT, _INT),
    ("cython_lapack", "spotri"): (_CHR, _INT, _PTR, _INT, _INT),
    # dpotrs(uplo, n, nrhs, a, lda, b, ldb, info)
    ("cython_lapack", "dpotrs"): (_CHR, _INT, _INT, _PTR, _INT, _PTR, _INT, _INT),
}


class _Routines:
    """ctypes callables for the routines in :data:`_SIGNATURES`."""

    def __init__(self, functions):
        self._f = functions

    @staticmethod
    def _f64(a, name):
        if a.dtype != np.float64 or not a.flags.f_contiguous:
            raise ValueError(f"{name} must be a Fortran-contiguous float64 array")
        return a.ctypes.data_as(_PTR)

    def _potr_lower(self, a, routine):
        """One LAPACK call, without blocking or clearing the upper triangle."""
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError(f"{routine} needs a square matrix")
        if a.dtype not in (np.float32, np.float64) or not a.flags.f_contiguous:
            raise ValueError(f"{routine} needs a Fortran-contiguous float32 or float64 array")
        n, info, ref = a.shape[0], _c.c_int(0), _c.byref
        prefix = "s" if a.dtype == np.float32 else "d"
        self._f[prefix + routine](
            b"L", ref(_c.c_int(n)), a.ctypes.data_as(_PTR),
            ref(_c.c_int(max(1, n))), ref(info))
        return info.value

    def potrf_lower_direct(self, a):
        """Cholesky in place with the same operation order as SciPy's wrapper."""
        return self._potr_lower(a, "potrf")

    def potri_lower(self, a):
        """Invert the positive-definite matrix whose Cholesky factor ``a``
        holds, in place (``?potri`` semantics: writes ``A^-1 = L^-T L^-1``);
        only the lower triangle is written."""
        return self._potr_lower(a, "potri")

    def syrk_lower(self, a_t, c, beta):
        """``c[lower] = a_t @ a_t.T + beta * c[lower]`` for ``a_t`` n x k.

        ``a_t`` is the Fortran view of a C-ordered k x n block, so the update
        is ``block.T @ block``; only the lower triangle of ``c`` is written.
        """
        n, k = a_t.shape
        if c.shape != (n, n):
            raise ValueError("syrk output has the wrong shape")
        ref = _c.byref
        self._f["dsyrk"](
            b"L", b"N", ref(_c.c_int(n)), ref(_c.c_int(k)), ref(_c.c_double(1.0)),
            self._f64(a_t, "a"), ref(_c.c_int(max(1, n))),
            ref(_c.c_double(beta)), self._f64(c, "c"), ref(_c.c_int(max(1, n))))

    def potrf_lower(self, a, block=_CHOLESKY_BLOCK,
                    blocked_from=_CHOLESKY_BLOCKED_FROM):
        """Cholesky ``a = L L^T`` in place (lower triangle); LAPACK ``info``.

        From n = ``blocked_from`` it is right-looking and blocked
        rather than one ``dpotrf`` call: each ``block``-wide diagonal block is
        factored by ``dpotrf``, the panel below it solved by ``dtrsm`` and the
        trailing matrix updated by ``dsyrk``. On Apple Accelerate this was 1.5x
        faster than ``dpotrf`` at n = 3,000, 4.0x at 6,000 and 4.7x at 8,000
        (1 thread), differing by 2e-15 relative. ``info`` keeps LAPACK's
        meaning: the 1-based order of the first leading minor that is not
        positive definite.
        """
        if a.ndim != 2 or a.shape[0] != a.shape[1] or block < 1:
            raise ValueError("potrf needs a square matrix and a positive block")
        n = a.shape[0]
        if n < blocked_from:
            block = max(1, n)
        base = self._f64(a, "a").value
        ref, it = _c.byref, a.itemsize
        lda = _c.c_int(max(1, n))
        one, minus_one = _c.c_double(1.0), _c.c_double(-1.0)
        info = _c.c_int(0)
        for j in range(0, n, block):
            jb = min(block, n - j)
            diag = _c.c_void_p(base + (j + j * n) * it)
            self._f["dpotrf"](b"L", ref(_c.c_int(jb)), diag, ref(lda), ref(info))
            if info.value:
                return j + info.value
            m = n - j - jb
            if m:
                panel = _c.c_void_p(base + (j + jb + j * n) * it)
                self._f["dtrsm"](b"R", b"L", b"T", b"N", ref(_c.c_int(m)),
                                 ref(_c.c_int(jb)), ref(one), diag, ref(lda),
                                 panel, ref(lda))
                trailing = _c.c_void_p(base + (j + jb + (j + jb) * n) * it)
                self._f["dsyrk"](b"L", b"N", ref(_c.c_int(m)), ref(_c.c_int(jb)),
                                 ref(minus_one), panel, ref(lda), ref(one),
                                 trailing, ref(lda))
        return 0

    def potrs_lower(self, factor, b):
        """Solve ``(L L^T) x = b`` in place; ``b`` is n or n x nrhs (Fortran)."""
        n = factor.shape[0]
        if factor.shape != (n, n) or b.shape[0] != n or b.ndim > 2:
            raise ValueError("potrs operands have mismatched shapes")
        nrhs = 1 if b.ndim == 1 else b.shape[1]
        info = _c.c_int(0)
        ref = _c.byref
        self._f["dpotrs"](b"L", ref(_c.c_int(n)), ref(_c.c_int(nrhs)),
                          self._f64(factor, "factor"), ref(_c.c_int(max(1, n))),
                          self._f64(b, "b"), ref(_c.c_int(max(1, n))), ref(info))
        return info.value

    def trsm_lower(self, factor, b, trans=False):
        """``b <- L^-1 b`` in place for ``b`` n x m (Fortran); ``L^-T b`` with ``trans``.

        The solve uses float32 when both operands are float32.
        """
        n, m = b.shape
        if factor.shape != (n, n):
            raise ValueError("trsm operands have mismatched shapes")
        ref = _c.byref
        if factor.dtype == np.float32 and b.dtype == np.float32:
            if not (factor.flags.f_contiguous and b.flags.f_contiguous):
                raise ValueError("trsm operands must be Fortran-contiguous")
            routine, one = "strsm", _c.c_float(1.0)
            fp, bp = factor.ctypes.data_as(_PTR), b.ctypes.data_as(_PTR)
        else:
            routine, one = "dtrsm", _c.c_double(1.0)
            fp, bp = self._f64(factor, "factor"), self._f64(b, "b")
        self._f[routine](b"L", b"L", b"T" if trans else b"N", b"N", ref(_c.c_int(n)),
                         ref(_c.c_int(m)), ref(one), fp, ref(_c.c_int(max(1, n))), bp,
                         ref(_c.c_int(max(1, n))))


@functools.lru_cache(maxsize=None)
def routines():
    """The bound routines, or ``None`` when they cannot be bound here."""
    try:
        from scipy.linalg import cython_blas, cython_lapack
    except ImportError:
        return None
    modules = {"cython_blas": cython_blas, "cython_lapack": cython_lapack}
    get_name = _c.pythonapi.PyCapsule_GetName
    get_name.restype, get_name.argtypes = _c.c_char_p, [_c.py_object]
    get_pointer = _c.pythonapi.PyCapsule_GetPointer
    get_pointer.restype, get_pointer.argtypes = _c.c_void_p, [_c.py_object, _c.c_char_p]
    functions = {}
    try:
        for (module, name), argtypes in _SIGNATURES.items():
            capsule = modules[module].__pyx_capi__[name]
            address = get_pointer(capsule, get_name(capsule))
            if not address:
                return None
            functions[name] = _c.CFUNCTYPE(None, *argtypes)(address)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return _Routines(functions)
