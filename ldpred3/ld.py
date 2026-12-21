"""Build, subset, save, and load blockwise LD from reference dosages.

Blocks are contiguous within chromosomes over mean-imputed, standardized
dosages, stored as D32/D8 or LR32/LR8 (docs/algorithm.md section 3 gives the
arithmetic). Per block of ``k`` variants, :func:`compute_ld_blocks` forms
``R = Z.T Z / n_ref`` in float64 tiles stored float32
(:func:`_dense_correlation`), clips it to ``[-1, 1]`` with a unit diagonal,
with ``lowrank`` factors the *unridged* block when ``k >= lowrank_min_size``
and keeps the factor only when it is smaller (``0`` forces it), applies
``ridge`` exactly as ``(1 - c) R + c I``, and with ``quantize`` stores D8
``rint(127 R)``.
Complete 0/1/2 hard calls with ``n_ref <= 2**22`` take an exact integer
route (:func:`_hardcall_ld`, or :func:`_hardcall_correlation` without
Numba). A factor comes from the panel (Halko on ``Z``, or the smaller Gram)
without forming ``R`` when ``n_ref < k`` or the method is ``randomized``;
:func:`~ldpred3.ld_repr.lowrank_ld_from_factor` documents those routes and
the float32 LR8 dual-Gram policy.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import errno
import functools
import math
import mmap as _mmap
import io
import os
import shutil
from stat import S_ISREG
import sys
import tempfile
import threading
import time
import uuid
import warnings
import weakref
import zipfile

import numpy as np

from .prs import standardize_dosage
from ._common import (_integer_at_least, _known_valid_mapped_lr8, _known_valid_mapped_view,
                      _quantize_dense, _record_valid_mapped_lr8, _record_valid_mapped_view,
                      _symmetric_int8)
from ._numba import HAVE_NUMBA, _jit_nogil
from .ld_repr import (lowrank_ld, lowrank_ld_from_factor, LowRankLD,
                      trusted_payload, _validate_shrinkage_params, _shrinkage_alpha, _Q8,
                      _validate_lowrank_selection, _identity_lowrank,
                      _ridge_lowrank, _float_corr_scan,
                      _raise_float_corr_status, _row_sumsq)
from .harmonize import _norm_chrom

__all__ = [
    "compute_ld_blocks", "save_ld_blocks", "load_ld_blocks", "read_ld_cache_metadata",
    "PreparedLDCache", "prepare_ld_cache", "subset_ld_blocks",
    "blas_pool_safe", "write_ld_score_sidecar",
]


def _blas_thread_hint():
    """Best-effort pinned BLAS thread count; zero means unknown."""
    for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        raw = os.environ.get(var)
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                continue
    return 0


def _accelerate_loaded():
    """Whether Apple Accelerate's BLAS/LAPACK (vecLib) is mapped into this process.

    Read from the dyld image list, so it needs neither ``threadpoolctl`` nor a
    NumPy build flag: conda-forge's ``*_newaccelerate`` BLAS reports itself to
    NumPy as generic ``blas`` and reaches Accelerate through a re-export shim.
    """
    if sys.platform != "darwin":
        return False
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        count = libc._dyld_image_count
        count.restype = ctypes.c_uint32
        name = libc._dyld_get_image_name
        name.argtypes = [ctypes.c_uint32]
        name.restype = ctypes.c_char_p
        for i in range(count()):
            path = name(i) or b""
            if (b"/vecLib.framework/" in path
                    and path.endswith((b"/libBLAS.dylib", b"/libLAPACK.dylib"))):
                return True
    except Exception:                    # pragma: no cover - defensive
        return False
    return False


def _blas_runtime_info():
    """Maximum BLAS thread count and nesting safety; ``None`` if unobservable.

    OpenMP-layer OpenBLAS is not reentrant (concurrent eigensolves can
    silently miscompute). ``threadpoolctl`` cannot see Apple Accelerate, which
    is reentrant (concurrent ``eigh`` and ``eigh(subset_by_index=...)`` are
    bit-identical to serial; see
    ``tests/test_blas_pool_diagnostics.py``), so when it reports no BLAS and
    Accelerate is loaded the result is ``nested_safe`` with the
    ``VECLIB_MAXIMUM_THREADS`` count, or ``None`` when that is unset.
    """
    try:
        import threadpoolctl
    except ImportError:
        return None, None
    try:
        pools = threadpoolctl.threadpool_info()
    except Exception:                    # pragma: no cover - defensive
        return None, None
    blas = [p for p in pools if p.get("user_api") == "blas"]
    if not blas:
        if _accelerate_loaded():
            raw = os.environ.get("VECLIB_MAXIMUM_THREADS", "").strip()
            try:
                return max(1, int(raw)), True
            except ValueError:
                return None, True
        return None, None
    threads = max(int(p.get("num_threads") or 1) for p in blas)
    nested_safe = not any(p.get("threading_layer") == "openmp" for p in blas)
    return threads, nested_safe


def _blas_pool_safe(lowrank):
    """Whether a block pool over single-threaded BLAS is useful and safe.

    Without an observable thread count, accept a pinned environment hint for
    the dense GEMM route; low-rank eigensolves additionally require confirmed
    reentrancy (Apple Accelerate supplies it without a thread count).
    """
    threads, nested_safe = _blas_runtime_info()
    if threads is None:
        if nested_safe is True:
            # An unobserved but confirmed reentrant BLAS is Accelerate.
            # OPENBLAS/MKL/OMP variables say nothing about its thread count.
            return os.environ.get("VECLIB_MAXIMUM_THREADS", "").strip() == "1"
        return _blas_thread_hint() == 1 and (nested_safe is True or not lowrank)
    return threads == 1 and nested_safe


#: Public spelling of the BLAS nesting probe (ldpred3's benchmark worker);
#: SMARTpred binds the underscore names.
blas_pool_safe = _blas_pool_safe


def _blas_pool_pinned():
    """Whether ``LDPRED3_POOL_OVER_BLAS`` requests enforceable BLAS pinning.

    The opt-in requires ``threadpoolctl``; otherwise it declines rather than
    risk concurrent multithreaded OpenMP calls.
    """
    value = os.environ.get("LDPRED3_POOL_OVER_BLAS", "").strip().lower()
    if value not in ("1", "true", "yes", "on"):
        return False
    try:
        import threadpoolctl
    except ImportError:
        return False
    try:
        return any(p.get("user_api") == "blas"
                   for p in threadpoolctl.threadpool_info())
    except Exception:                    # pragma: no cover - defensive
        return False


def _blas_pool_limits():
    """Context pinning BLAS to one thread for a pooled build, or a no-op."""
    if _blas_pool_pinned():
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    return contextlib.nullcontext()


_warned_serial_build = False

_PIN_ONE_THREAD = ("pin one BLAS thread (e.g. OPENBLAS_NUM_THREADS=1, "
                   "OMP_NUM_THREADS=1, or VECLIB_MAXIMUM_THREADS=1 for Apple "
                   "Accelerate)")
#: Sentence-initial form; ``str.capitalize`` would lowercase the variable names.
_PIN_ONE_THREAD_LEAD = _PIN_ONE_THREAD[0].upper() + _PIN_ONE_THREAD[1:]
_POOL_OPT_IN = ("LDPRED3_POOL_OVER_BLAS=1 opts into pooled construction under "
                "a scoped one-thread limit, explicitly accepting that risk")


def _threadpoolctl_available():
    """Whether ``threadpoolctl`` can be imported at all."""
    try:
        import threadpoolctl  # noqa: F401
    except ImportError:
        return False
    return True


def _blas_pool_refusal(lowrank, *, honours_pinned):
    """Why a block pool was refused, and only the remedies that could change it.

    ``lowrank`` selects the eigensolve route, which needs *confirmed*
    reentrancy; the dense GEMM route accepts a pinned thread count as evidence
    instead (see :func:`_blas_pool_safe`). ``honours_pinned`` says whether the
    caller's gate also admits ``LDPRED3_POOL_OVER_BLAS`` -- the LD build does,
    the QC screen does not -- so that variable is offered only where setting it
    would actually work. The message names the real cause, since a remedy that
    cannot work (a pin for a BLAS already at one thread) reads as ``--ncores``
    being broken. Single-threaded but non-reentrant is common: NumPy wheels
    built against an ILP64 OpenBLAS report the OpenMP layer.
    """
    threads, nested_safe = _blas_runtime_info()
    have_ctl = _threadpoolctl_available()
    opt_in = honours_pinned and have_ctl
    if threads is None and nested_safe:
        # Accelerate: reentrant, but nothing says how many threads it runs.
        # The opt-in is not offered: threadpoolctl cannot limit Accelerate,
        # so its "scoped one-thread limit" would not exist here.
        return ("Apple Accelerate is reentrant but no BLAS thread count is "
                "pinned (the pool would oversubscribe it)",
                "Set VECLIB_MAXIMUM_THREADS=1 to enable the block pool.")
    if threads is None:
        if not have_ctl:
            reason = ("threadpoolctl is not installed, so BLAS reentrancy "
                      "cannot be confirmed")
            remedy = ("Install threadpoolctl: the low-rank route eigensolves, "
                      "so a pinned thread count is not sufficient evidence of "
                      "reentrancy." if lowrank else
                      f"Install threadpoolctl, or {_PIN_ONE_THREAD}, which is "
                      "enough for the dense GEMM route.")
            return reason, remedy + (
                "" if opt_in else " LDPRED3_POOL_OVER_BLAS also needs "
                "threadpoolctl, so it cannot help until that is installed.")
        reason = ("threadpoolctl reports no BLAS library, so reentrancy cannot "
                  "be confirmed -- it cannot introspect every build (Apple "
                  "Accelerate, for one)")
        remedy = ("Pinning thread-count variables will not change what "
                  "threadpoolctl can see"
                  + (", and an unconfirmed build is refused for the eigensolve "
                     "route regardless of them" if lowrank else
                     f", though {_PIN_ONE_THREAD} is itself enough for the "
                     "dense GEMM route") + ".")
        return reason, remedy + (
            " LDPRED3_POOL_OVER_BLAS cannot help without an observable BLAS "
            "library to limit." if honours_pinned else "")
    if threads != 1 and nested_safe:
        return (f"the loaded BLAS is using {threads} threads (the pool would "
                "oversubscribe them)",
                _PIN_ONE_THREAD_LEAD + " to enable the block pool."
                + (" " + _POOL_OPT_IN + "." if opt_in else ""))
    if threads != 1:
        # Pinning fixes the oversubscription but not the reentrancy, so on its
        # own it would still leave the pool off.
        return (f"the loaded BLAS is using {threads} threads and its threading "
                "layer is not reentrant, so pinning alone would still leave "
                "the pool off",
                _PIN_ONE_THREAD_LEAD + " to stop the oversubscription"
                + (", and " + _POOL_OPT_IN + "." if opt_in else
                   "; without an opt-in the pool stays off on this build."))
    return ("the loaded BLAS is already single-threaded but its threading "
            "layer is not reentrant (OpenMP-layer OpenBLAS, for one), where "
            "concurrent eigensolves can silently miscompute",
            "Pinning threads cannot help -- it is already at one."
            + (" " + _POOL_OPT_IN + "; a BLAS built with a reentrant threading "
               "layer pools safely without it." if opt_in else
               " The pool stays off on this build by design; a BLAS built with "
               "a reentrant threading layer would pool safely."))


def _warn_serial_build(ncores, lowrank=False):
    """Announce once per process that ``ncores`` could not buy a block pool."""
    global _warned_serial_build
    if _warned_serial_build:
        return
    _warned_serial_build = True
    reason, remedy = _blas_pool_refusal(lowrank, honours_pinned=True)
    warnings.warn(
        f"ncores={ncores} was requested but LD construction runs serially: "
        f"{reason}. {remedy}",
        RuntimeWarning, stacklevel=3)


def _lowrank_is_smaller(factor, k, quantize):
    """Whether factor plus residual uses fewer bytes than matching dense LD."""
    dense_bytes = k * k * (1 if quantize else 4)
    return factor.U.nbytes + factor.residual_diag.nbytes < dense_bytes


#: Warn once per process when ``lowrank_min_size=0`` retains an oversized
#: factor. The text is deliberately free of per-block detail so Python's
#: warning registry collapses it to one message instead of one per block.
_FORCED_LOWRANK_WARNING = (
    "lowrank_min_size=0 kept at least one low-rank LD factor that is no "
    "smaller than the dense block it replaces. A near-full-rank factor costs "
    "more memory than dense LD and approximates it less accurately, because "
    "truncation discards exactly the small eigen-directions a ridge solve "
    "weights most heavily. Pass lowrank_min_size=block_size (what the pipeline "
    "uses) to retain a factor only when it is genuinely smaller."
)


def _retain_lowrank_factor(factor, k, quantize, lowrank_min_size):
    """Whether to keep a built factor, warning when ``0`` forces a bad trade.

    ``lowrank_min_size=0`` makes every block eligible *and* skips the size
    check, so a factor bigger than the dense block is kept (useful to exercise
    the LR32/LR8 paths deliberately); that case warns.
    """
    if _lowrank_is_smaller(factor, k, quantize):
        return True
    if lowrank_min_size == 0:
        warnings.warn(_FORCED_LOWRANK_WARNING, UserWarning, stacklevel=2)
        return True
    return False


def _validate_ld_ridge(value, *, name="ridge"):
    """Return a finite LD-shrinkage fraction, rejecting sign-reversing values."""
    if isinstance(value, (bool, np.bool_)):
        # float(True) is 1.0, which would replace every block by the identity.
        raise ValueError(f"{name} must be in [0, 1], not boolean {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be in [0, 1]") from None
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


# Cache block kinds: 0=dense float, 1=dense int8, 2=float LowRankLD,
# 3=int8 LowRankLD. Schema v5 adds kind 3 plus mmap scale/residual offsets;
# schema v6 permits headerless generation sidecars written incrementally.
_CACHE_SCHEMA_VERSION = 6
_DEFAULT_WRITE_SCHEMA_VERSION = 5
_RAW_FLOAT_DTYPE = np.dtype("<f4")


class _MMapBlocks(list):
    """List-like LD blocks that own memory-mapped cache payload(s)."""

    def __init__(self, blocks, payload, *, temporary_directory=None):
        super().__init__(blocks)
        self._closed = False
        self._borrowers = 0
        self._parents = []
        self._temporary_directory = temporary_directory
        if payload is None:
            self._payloads = []
        elif isinstance(payload, (list, tuple)):
            self._payloads = list(payload)
        else:
            self._payloads = [payload]

    @property
    def closed(self):
        """Whether this owner is closed (subsets may still hold its mappings)."""
        return self._closed

    def close(self):
        """Close this owner; mappings survive until its subsets also close."""
        if self._closed:
            return
        self._closed = True
        # Drop our own array views before unmapping their storage. Otherwise
        # ``blocks[0][0]`` remains a dangling ndarray and can segfault the
        # interpreter after close. Views retained independently by a caller
        # still obey the documented lifetime rule.
        self.clear()
        self._release_storage()

    def _release_storage(self):
        if not self._closed or self._borrowers:
            return
        _close_mappings(self._payloads)
        self._payloads = []
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None
        for parent in self._parents:
            parent._borrowers -= 1
            parent._release_storage()
        self._parents.clear()

    def _retain(self, parent):
        parent._borrowers += 1
        self._parents.append(parent)

    def __enter__(self):
        if self.closed:
            raise ValueError("memory-mapped LD blocks are closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


@dataclass(eq=False, repr=False)
class PreparedLDCache:
    """Validated cache generation reusable by concurrent read-only fits.

    The object owns mmap lifetimes. Do not rewrite backing files before close.
    """

    path: str
    blocks: list
    variant_ids: np.ndarray
    metadata: dict
    _cache_fingerprint: str | None = None
    _payload_signatures: tuple = ()

    @property
    def closed(self):
        """Whether the owned memory-mapped payload has been released."""
        return (bool(getattr(self, "_closed", False))
                or bool(getattr(self.blocks, "closed", False)))

    def panel_ld_scores(self):
        """Memoize panel-wide ``ell_j=sum_k r_jk^2`` for repeated fits.

        Scores use the reference panel's variants and M, not each GWAS subset.
        They come from the cache's stored ``ld_scores`` member when it has one
        (``save_ld_blocks(..., ld_scores=True)``, the ld-build default), else
        from a matching ``<cache>.ldpred3-ldscores.npz`` sidecar
        (:func:`write_ld_score_sidecar`), else from ``ld_scores(self.blocks)``.
        Stored values are ``ld_scores`` of these blocks as computed when they
        were written, under the writer's BLAS settings: LR8 scores use BLAS,
        so a different BLAS build or thread count than at writing can move
        them in the last bits. ``ld-build`` itself can differ from a later fit
        here: with ``LDPRED3_POOL_OVER_BLAS=1`` and several cores its blocks
        stream out of a BLAS-pinned pool, so they are scored at one BLAS
        thread. Call this before
        surrendering the blocks (``subset_ld_blocks(..., consume=True)``).
        """
        scores = getattr(self, "_panel_ld_scores", None)
        if scores is None:
            # The sizes recorded at load outlive a surrendered block list.
            sizes = getattr(self, "_block_sizes", None)
            if sizes is None:
                sizes = [len(idx) for _, idx in self.blocks]
            self._panel_block_sizes = tuple(int(k) for k in sizes)
            scores = getattr(self, "_stored_ld_scores", None)
            if scores is None:
                scores = _sidecar_ld_scores(self)
            if scores is None:
                from .ldsc import ld_scores
                scores = np.asarray(ld_scores(self.blocks), dtype=float)
            object.__setattr__(self, "_panel_ld_scores", scores)
        return scores

    def close(self):
        """Release owned memory mappings; in-memory caches need no action."""
        if self.closed:
            return
        close = getattr(self.blocks, "close", None)
        if close is not None:
            close()
        self._closed = True

    def __enter__(self):
        if self.closed:
            raise ValueError("prepared LD cache is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __fspath__(self):
        return self.path

    def __repr__(self):
        return (f"PreparedLDCache(path={self.path!r}, "
                f"n_variants={len(self.variant_ids)}, "
                f"n_blocks={len(self.blocks)}, closed={self.closed})")


def prepare_ld_cache(path, *, validate="full"):
    """Load and validate one cache generation for repeated read-only fits.

    Use full validation for external caches. ``"metadata"`` is only for a
    caller-controlled cache. The returned context owns mmap lifetimes.
    Full validation of a read-only mapped dense or LR8 block is remembered
    and inherited by mapped principal subsets ``subset_ld_blocks`` takes
    from it, so fits and LD scores on those blocks do not scan them again.
    Metadata-only loads, embedded caches and in-memory arrays are scanned by
    every consumer.
    """
    cache_path = os.path.abspath(os.fspath(path))
    # Call the module-global loader, so wrappers and fakes patched over
    # ``ldpred3.ld.load_ld_blocks`` still see (or replace) this load; the real
    # loader drops the stored scores into ``sink``.
    sink = []
    token = _STORED_LD_SCORES_SINK.set(sink)
    try:
        blocks, ids, metadata = load_ld_blocks(
            cache_path, return_metadata=True, validate=validate)
    finally:
        _STORED_LD_SCORES_SINK.reset(token)
    # One real load of these blocks, or no trusted scores (a fake loaded
    # nothing, or a wrapper loaded more than once): compute them instead.
    stored_scores, fingerprint = sink[0] if len(sink) == 1 else (None, None)
    if stored_scores is not None and stored_scores.shape != (len(ids),):
        stored_scores = None
    payloads = tuple((owner.filename, owner._ldpred3_signature)
                     for owner in getattr(blocks, "_payloads", ()))
    cache = PreparedLDCache(cache_path, blocks, ids, metadata, fingerprint, payloads)
    # Kept beside, not inside, ``metadata``: the public loader's dict is
    # unchanged, and the sidecar binding outlives a surrendered block list.
    object.__setattr__(cache, "_stored_ld_scores", stored_scores)
    object.__setattr__(cache, "_block_sizes", np.fromiter(
        (len(idx) for _R, idx in blocks), dtype=np.int64, count=len(blocks)))
    return cache


def _normalise_ld_selection(selection, total):
    """Return a sorted, unique int64 principal-subset selection."""
    if isinstance(selection, (set, frozenset)):
        raw = list(selection)
    else:
        raw = selection
    values = np.asarray(raw)
    if values.ndim != 1:
        raise ValueError("LD selection must be one-dimensional")
    if values.size == 0:
        raise ValueError("LD selection contains no variants")
    if values.dtype == np.bool_:
        if values.size != total:
            raise ValueError(
                f"boolean LD selection has length {values.size}, expected {total}")
        keep = np.flatnonzero(values).astype(np.int64, copy=False)
    else:
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("LD selection must contain only integer indices")
        keep = values.astype(np.int64, copy=False)
        if keep.size:
            keep = np.sort(keep, kind="stable")
            if np.any(keep[1:] == keep[:-1]):
                raise ValueError("LD selection contains duplicate indices")
    if keep.size == 0:
        # An all-False mask of the right length resolves to no indices.
        raise ValueError("LD selection contains no variants")
    if keep[0] < 0 or keep[-1] >= total:
        raise IndexError(
            f"LD selection indices must be in [0, {total}); got "
            f"[{int(keep[0])}, {int(keep[-1])}]")
    return keep


def _is_mapped_array(array):
    """Recognize ndarray views of mapped payloads, not only np.memmap objects."""
    while array is not None:
        if isinstance(array, np.memmap):
            return True
        array = getattr(array, "base", None)
    return False


@functools.lru_cache(maxsize=1)
def _libc_madvise():
    """``madvise(2)`` and ``MADV_WILLNEED``, or ``None`` where unavailable."""
    advice = getattr(_mmap, "MADV_WILLNEED", None)
    if advice is None or os.name != "posix":
        return None
    try:
        import ctypes
        import ctypes.util
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        madvise = libc.madvise
    except (AttributeError, OSError, TypeError):
        return None
    madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    madvise.restype = ctypes.c_int
    return madvise, advice


def _prefetch_mapped(*arrays):
    """Ask the kernel to read mapped payload views ahead (``MADV_WILLNEED``).

    A cold mapping otherwise faults in one page at a time: a block-by-block
    scan of the HapMap3+ LR8 sidecar (3.5 GB, fresh APFS clones) ran at 0.5
    GB/s, and at 1.6 GB/s (3.1x) when each block's range was advised just
    before it was read. Advisory only: unmapped arrays, other platforms and
    errors are ignored, and no byte read changes.
    """
    binding = _libc_madvise()
    if binding is None:
        return
    madvise, advice = binding
    page = _mmap.PAGESIZE
    for array in arrays:
        if (not isinstance(array, np.ndarray) or array.nbytes == 0
                or not (array.flags.c_contiguous or array.flags.f_contiguous)
                or not _is_mapped_array(array)):
            continue
        address = array.__array_interface__["data"][0]
        start = address - address % page
        madvise(start, address + array.nbytes - start, advice)


class _DiskSubsetWriter:
    """Gather selected stored entries into bounded tiles on disk."""

    def __init__(self, max_memory_bytes):
        self.max_memory_bytes = max_memory_bytes
        self.directory = None
        self.files = {}
        self.valid = set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for handle in self.files.values():
            handle.close()
        if self.directory is not None:
            self.directory.cleanup()

    def preflight(self, required):
        """Check scratch availability, not a reservation against other jobs."""
        if not required:
            return
        if self.directory is None:
            self.directory = tempfile.TemporaryDirectory(prefix="ldpred3-subset-")
        available = shutil.disk_usage(self.directory.name).free
        if available < required:
            raise OSError(
                f"temporary LD subset needs {required:,} bytes of scratch space, "
                f"but only {available:,} bytes are free at {self.directory.name}. "
                "Point TMPDIR at a filesystem with more free space.")

    def _output(self, dtype):
        key = dtype.str
        if key not in self.files:
            path = os.path.join(self.directory.name, f"payload-{len(self.files)}.bin")
            self.files[key] = open(path, "w+b", buffering=0)
        return key, self.files[key]

    @staticmethod
    def _write(handle, tile):
        payload = memoryview(np.ascontiguousarray(tile)).cast("B")
        try:
            written = handle.write(payload)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            raise OSError(
                exc.errno, "temporary LD subset ran out of scratch space. "
                "Point TMPDIR at a filesystem with more free space", handle.name) from exc
        if written != len(payload):
            raise OSError("short write while constructing temporary LD subset")

    def add(self, array, local):
        k, itemsize = len(local), array.dtype.itemsize
        self.preflight(k * k * itemsize)
        key, handle = self._output(array.dtype)
        offset = handle.tell()
        if _known_valid_mapped_view(array):
            # A principal submatrix of a validated block keeps its symmetry,
            # unit diagonal and range, so the gathered copy needs no rescan.
            self.valid.add((key, offset))

        row_bytes = array.shape[1] * itemsize
        if row_bytes <= self.max_memory_bytes:
            # Whole source rows fit the budget: take a strip of them, then its
            # selected columns. About twice as fast as one np.ix_ gather on
            # real D8 blocks; strip and tile both stay within the budget.
            for _first, tile in _principal_strips(array, local, self.max_memory_bytes):
                # A column gather is not C-ordered; the byte view needs it.
                self._write(handle, tile)
                del tile
            return key, offset, (k, k)
        # Usually gather several complete selected rows. If even one row would
        # exceed the budget, emit consecutive column tiles of one row instead.
        columns = max(1, min(k, self.max_memory_bytes // itemsize))
        rows = max(1, self.max_memory_bytes // (columns * itemsize))
        for first in range(0, k, rows):
            row_index = local[first:first + rows]
            for col in range(0, k, columns):
                self._write(handle, array[np.ix_(row_index, local[col:col + columns])])
        return key, offset, (k, k)

    def _add_rows(self, array, local):
        key, handle = self._output(array.dtype)
        offset = handle.tell()
        width = array.shape[1]
        columns = max(1, min(width, self.max_memory_bytes // array.dtype.itemsize))
        rows = max(1, self.max_memory_bytes // (columns * array.dtype.itemsize))
        for start in range(0, local.size, rows):
            take = local[start:start + rows]
            for col in range(0, width, columns):
                tile = array[take, col:col + columns]
                if array.dtype == np.float32:
                    # Match the heap residual's normalization of negative zero.
                    tile[tile == 0] = 0
                self._write(handle, tile)
        return key, offset, (local.size, width)

    def add_lr8(self, R, local):
        self.preflight(_lr8_subset_bytes(R, local.size))
        return (self._add_rows(R.U, local),
                self._add_rows(np.asarray(R.residual_diag).reshape(-1, 1), local),
                R.scale, R.construction, _known_valid_mapped_lr8(R))

    def finish(self, blocks, pending):
        if not pending:
            return blocks
        payloads = {}
        try:
            for key, handle in self.files.items():
                # Unbuffered, so closing loses nothing; no write handle
                # outlives the read-only mapping.
                handle.close()
                payloads[key] = np.memmap(handle.name, dtype=np.dtype(key), mode="r")
            def mapped(spec):
                key, offset, shape = spec
                payload = payloads[key]
                start = offset // payload.dtype.itemsize
                return payload[start:start + math.prod(shape)].reshape(shape)

            for position, spec in pending:
                if len(spec) == 3:
                    block = mapped(spec)
                    if spec[:2] in self.valid:
                        _record_valid_mapped_view(block)
                else:
                    factor, residual, scale, construction, certified = spec
                    U = mapped(factor)
                    block = _subset_lowrank(U, mapped(residual).reshape(-1), scale,
                                            construction, certified)
                    _record_valid_mapped_lr8(block)
                blocks[position] = (block, blocks[position][1])
            result = _MMapBlocks(
                blocks, list(payloads.values()), temporary_directory=self.directory)
        except BaseException:
            for payload in payloads.values():
                payload._mmap.close()
            raise
        _remove_when_unmapped(list(payloads.values()), self.directory)
        # Ownership passes to result. A later add() (the consume path finishes
        # once per block) starts a fresh directory and files.
        self.directory = None
        self.files = {}
        self.valid = set()
        return result


def _remove_when_unmapped(payloads, directory):
    """Delete a subset's scratch ``directory`` once its last payload is gone.

    ``_MMapBlocks.close()`` removes it at once. An owner that is collected
    unclosed must not leave this to ``directory``'s own finalizer, which can
    run while the payloads are still mapped: Windows then refuses the delete
    (WinError 32) and the files leak. A payload's finalizer fires only after
    the memmap and so every view of it (each holds it as ``base``) is gone,
    so unmapping there cannot strand a live array. Holding ``directory`` here
    also keeps its own finalizer from firing first. Not run at exit, where
    module-level views may still be read.
    """
    remaining = [len(payloads)]

    def release(mapping):
        if not mapping.closed:
            mapping.close()
        remaining[0] -= 1
        if remaining[0] == 0:
            directory.cleanup()

    for payload in payloads:
        weakref.finalize(payload, release, payload._mmap).atexit = False


def _gather_rows(array, rows):
    """Whole source rows ``array[rows]``: one strip of a principal gather."""
    return array[rows]


def _principal_gather_kernel(arr, rows, cols, out):
    """``out[i, j] = arr[rows[i], cols[j]]``; indices are in range."""
    for i in range(rows.size):
        src = arr[rows[i]]
        dst = out[i]
        for j in range(cols.size):
            dst[j] = src[cols[j]]


_principal_gather_jit = _jit_nogil(_principal_gather_kernel)
#: Uncompiled (no Numba, or ``NUMBA_DISABLE_JIT``) the loop is far slower
#: than NumPy's fancy indexing, which then stays the route.
_PRINCIPAL_GATHER_COMPILED = bool(
    HAVE_NUMBA and getattr(_principal_gather_jit, "targetoptions", None))


def _gather_principal(arr, rows, cols):
    """C-ordered ``arr[np.ix_(rows, cols)]`` from one compiled pass."""
    out = np.empty((rows.size, cols.size), dtype=arr.dtype)
    _principal_gather_jit(arr, rows, cols, out)
    return out


def _principal_strips(arr, local, tile_bytes):
    """``(first, arr[np.ix_(local[first:first + rows], local)])`` row strips.

    Each strip covers at most ``tile_bytes`` of whole source rows (or one
    row, if a row is wider). Compiled, a strip is gathered straight from the
    source into its C-ordered output, byte for byte the NumPy result and
    about 4x faster on chr22 D8 blocks (Zen 3). The NumPy route takes whole
    source rows, then their columns: about twice one ``np.ix_`` gather.
    """
    rows = max(1, int(tile_bytes) // max(1, arr.shape[1] * arr.dtype.itemsize))
    local = np.asarray(local)
    index = None
    if (_PRINCIPAL_GATHER_COMPILED and local.size and isinstance(arr, np.ndarray)
            and arr.ndim == 2 and local.ndim == 1 and arr.dtype.kind in "biuf"
            and np.issubdtype(local.dtype, np.integer)):
        index = local.astype(np.int64, copy=False)
        # Fancy indexing raises on an out-of-range index; the kernel would not.
        if int(index.min()) < 0 or int(index.max()) >= min(arr.shape):
            index = None
    for first in range(0, int(local.size), rows):
        if index is not None:
            yield first, _gather_principal(arr, index[first:first + rows], index)
        else:
            yield first, _gather_rows(arr, local[first:first + rows])[:, local]


def _principal_take(arr, local, tile_bytes):
    """C-ordered ``arr[np.ix_(local, local)]``, gathered in row strips."""
    k = int(local.size)
    out = np.empty((k, k), dtype=arr.dtype)
    for first, tile in _principal_strips(arr, local, tile_bytes):
        out[first:first + tile.shape[0]] = tile
    return out


def _is_consumable_ld_list(blocks):
    """Whether ``subset_ld_blocks(..., consume=True)`` may take ``blocks``.

    Only an ordinary in-memory ``list`` qualifies. A list subclass or another
    owner (memory-mapped blocks, say) manages lifetimes a caller cannot
    surrender, and an entry that views a memory map is file-backed already.
    Malformed entries are left to the ordinary tiling validation.
    """
    if type(blocks) is not list:
        return False
    for item in blocks:
        R = item[0] if isinstance(item, (tuple, list)) and item else None
        payloads = ((R.U, R.residual_diag) if isinstance(R, LowRankLD)
                    else (R,))
        if any(isinstance(a, np.ndarray) and _is_mapped_array(a)
               for a in payloads):
            return False
    return True


def _lr8_subset_bytes(R, k):
    return k * (R.rank + np.asarray(R.residual_diag).dtype.itemsize)


def _spill_lr8_subset(R, k, consecutive):
    return R.is_int8 and not consecutive and R.rank <= k and _is_mapped_array(R.U)


def _subset_lowrank(U, residual, scale, construction, certified):
    # Row selection preserves every checked factor/residual invariant.
    with trusted_payload() if certified else contextlib.nullcontext():
        return LowRankLD(U, len(U), scale=scale, residual_diag=residual,
                         construction=construction)


def subset_ld_blocks(blocks, selection, *, return_indices=False,
                     max_memory_bytes=8 * 1024**2, consume=False):
    """Take a validated principal subset and retile its indices from zero.

    ``blocks`` must tile ``0..m-1`` in cache order. ``selection`` is a boolean
    mask of length ``m`` or unique in-bounds integers; output follows cache
    order. Whole blocks are reused; consecutive dense subsets are views;
    low-rank subsets keep factors when rank permits. Mapped partial dense
    blocks copy to private scratch storage. Scattered mapped LR8 factors
    use scratch when their combined size exceeds the gather budget. Close
    the returned mapping owner after fitting.
    ``consume=True`` surrenders an in-memory ``blocks`` list (left empty on
    success or failure); ``max_memory_bytes`` bounds each gather tile.
    ``return_indices`` also returns the sorted source indices.
    """
    max_memory_bytes = _integer_at_least(
        "max_memory_bytes", max_memory_bytes, 8)
    if not isinstance(consume, (bool, np.bool_)):
        raise TypeError("consume must be a boolean")
    consume = bool(consume)
    if consume and not _is_consumable_ld_list(blocks):
        raise ValueError(
            "consume=True requires an ordinary in-memory list of LD blocks; "
            "memory-mapped or custom block owners cannot be consumed")
    # A surrendered list is validated in place: a copy, or references kept in
    # ``checked``, would hold every source block until the subset returns.
    source = blocks if consume else list(blocks)
    if not source:
        raise ValueError("LD blocks are empty")

    total = 0
    checked = []
    for block_i, (R, idx) in enumerate(source):
        idx = np.asarray(idx)
        if (idx.ndim != 1 or idx.size == 0
                or not np.issubdtype(idx.dtype, np.integer)
                or np.issubdtype(idx.dtype, np.bool_)):
            raise ValueError(
                f"LD block {block_i} indices must be a non-empty integer vector")
        idx = idx.astype(np.int64, copy=False)
        expected = np.arange(total, total + idx.size, dtype=np.int64)
        if not np.array_equal(idx, expected):
            raise ValueError("LD blocks must tile contiguous indices 0..m-1")
        k = int(idx.size)
        shape = (R.m, R.m) if isinstance(R, LowRankLD) else np.asarray(R).shape
        if shape != (k, k):
            raise ValueError(
                f"LD block {block_i} has shape {shape}, expected ({k}, {k})")
        checked.append((None if consume else R, idx))
        total += k
    R = None

    keep = _normalise_ld_selection(selection, total)
    if keep.size == total and keep[0] == 0 and keep[-1] == total - 1:
        # Validation has already exhausted a one-shot block iterator.
        result = blocks if isinstance(blocks, (list, tuple)) else source
        if isinstance(blocks, _MMapBlocks):
            result = _MMapBlocks(blocks, None)
            result._retain(blocks)
        if consume:
            # The source items themselves, as the default call returns them.
            result = list(blocks)
            blocks.clear()
        return (result, keep) if return_indices else result
    if consume:
        result = _consume_checked_ld_blocks(
            blocks, checked, keep, max_memory_bytes)
        return (result, keep) if return_indices else result

    # Refuse an obviously impossible trait subset before writing its first
    # block; add() checks again because free space is not a disk reservation.
    disk_bytes = lr8_bytes = 0
    for R, idx in checked:
        left, right = np.searchsorted(keep, [idx[0], idx[-1] + 1])
        k = int(right - left)
        if not 0 < k < len(idx):
            continue
        if isinstance(R, LowRankLD):
            consecutive = keep[right - 1] - keep[left] + 1 == k
            if _spill_lr8_subset(R, k, consecutive):
                lr8_bytes += _lr8_subset_bytes(R, k)
        elif _is_mapped_array(np.asarray(R)):
            disk_bytes += k * k * np.asarray(R).dtype.itemsize
    spill_lr8 = lr8_bytes > max_memory_bytes
    with _DiskSubsetWriter(max_memory_bytes) as writer:
        writer.preflight(disk_bytes + (lr8_bytes if spill_lr8 else 0))
        result = _subset_checked_ld_blocks(checked, keep, writer, spill_lr8=spill_lr8)
    if isinstance(blocks, _MMapBlocks):
        if not isinstance(result, _MMapBlocks):
            result = _MMapBlocks(result, None)
        result._retain(blocks)
    return (result, keep) if return_indices else result


def _consume_checked_ld_blocks(blocks, checked, keep, max_memory_bytes):
    """Subset a validated, surrendered list, releasing each source slot.

    A slot is emptied before its principal subset is allocated, and the one
    block is subset by the ordinary route, so the output equals the
    ``consume=False`` result. Success and failure both leave ``blocks`` empty.
    """
    out = []
    out_start = 0
    R = part = subset = None
    try:
        with _DiskSubsetWriter(max_memory_bytes) as writer:
            for block_i, (_R, idx) in enumerate(checked):
                R = blocks[block_i][0]
                blocks[block_i] = None
                start, stop = int(idx[0]), int(idx[-1]) + 1
                left = int(np.searchsorted(keep, start, side="left"))
                right = int(np.searchsorted(keep, stop, side="left"))
                if left < right:
                    part = _subset_checked_ld_blocks(
                        [(R, idx)], keep[left:right], writer)
                    R = None
                    subset = part[0][0]
                    part = None
                    k = right - left
                    out.append((subset, np.arange(out_start, out_start + k,
                                                  dtype=np.int64)))
                    subset = None
                    out_start += k
                R = None
        blocks.clear()
        if out_start != keep.size:
            raise ValueError("LD blocks do not cover every selected variant")
        return out
    except BaseException:
        # Destructive by contract: never leave a partly consumed list looking
        # reusable, and drop the subsets finished so far.
        out.clear()
        blocks.clear()
        R = part = subset = None
        raise


def _subset_checked_ld_blocks(checked, keep, writer, *, spill_lr8=False):
    """Subset validated tiling; disk ownership transfers only on success."""
    out, pending = [], []
    out_start = 0
    for R, idx in checked:
        start, stop = int(idx[0]), int(idx[-1]) + 1
        left = int(np.searchsorted(keep, start, side="left"))
        right = int(np.searchsorted(keep, stop, side="left"))
        if left == right:
            continue
        local = keep[left:right] - start
        k = int(local.size)
        full = (k == len(idx) and local[0] == 0
                and local[-1] == len(idx) - 1)
        # ``keep`` is sorted and unique, so a span of exactly ``k`` integers
        # proves there is no gap without allocating ``diff(local)``.
        consecutive = local[-1] - local[0] + 1 == k
        if full:
            subset = R
        elif spill_lr8 and isinstance(R, LowRankLD) and _spill_lr8_subset(R, k, consecutive):
            if 4 * k >= len(idx):
                _prefetch_mapped(R.U)
            pending.append((len(out), writer.add_lr8(R, local)))
            subset = None
        elif isinstance(R, LowRankLD):
            selector = (slice(int(local[0]), int(local[-1]) + 1)
                        if consecutive else local)
            if 4 * k >= len(idx):
                # A quarter of the rows touches nearly every page anyway.
                _prefetch_mapped(np.asarray(R.U))
            U = np.asarray(R.U)[selector]
            residual = np.asarray(R.residual_diag)[selector]
            if U.shape[1] <= k:
                certified = _known_valid_mapped_lr8(R)
                subset = _subset_lowrank(U, residual, R.scale, R.construction, certified)
                if consecutive and certified:
                    _record_valid_mapped_lr8(subset)
            else:
                factor = np.asarray(U, dtype=np.float32)
                if R.is_int8:
                    factor = factor * np.float32(R.scale)
                subset = factor @ factor.T
                # The residual carries the unit diagonal. A factor is valid
                # with its diagonal within 4e-5 of one, a dense block within
                # 2e-5, so restate the residual as ``1 - ||U_j||^2`` (never
                # negative: the result stays PSD) rather than add the stored
                # one and hand the samplers a block they refuse.
                diagonal = np.diag_indices(k)
                subset[diagonal] = np.maximum(subset[diagonal], np.float32(1.0))
                subset = np.ascontiguousarray(subset, dtype=np.float32)
        else:
            arr = np.asarray(R)
            if _is_mapped_array(arr):
                if 4 * k >= len(idx):
                    _prefetch_mapped(arr)
                pending.append((len(out), writer.add(arr, local)))
                subset = None
            elif consecutive:
                selector = slice(int(local[0]), int(local[-1]) + 1)
                subset = arr[selector, selector]
            else:
                subset = _principal_take(arr, local, writer.max_memory_bytes)
        out.append((subset, np.arange(out_start, out_start + k,
                                      dtype=np.int64)))
        out_start += k
    if out_start != keep.size:
        raise ValueError("LD blocks do not cover every selected variant")
    return writer.finish(out, pending)


def save_ld_blocks(path, blocks, variant_ids, mmap=False, *, reference_af=None,
                   n_ref=None, shrinkage=None, ridge=0.0, counted_allele=None,
                   other_allele=None, chrom=None, pos=None, ld_scores=None,
                   shrink_keep=None, shrink_keep_inferred=False):
    """Save ``(R, index)`` blocks and column-order variant IDs.

    Alleles, coordinates, AF, and ``n_ref`` form provenance used to prove cache
    alignment; pipeline reuse rejects incomplete provenance. With ``mmap=True``,
    generation-bound float32 and int8 sidecars are returned later as views.
    Mapping avoids a compulsory whole-payload heap copy but does not cap RSS.
    LR8 keeps its int8 factor, scale, and float32 residual diagonal.
    Low-rank constructor provenance follows each factor: resaving an older
    factor does not certify that it uses the current PPCA construction.

    With spectral shrinkage, ``shrink_keep`` records the actual multiplier
    ``1-alpha`` of each block before any principal subsetting. Supply it when
    re-exporting shrunk blocks. For newly shrunk blocks the writer derives
    it from their sizes, ``n_ref`` and the shrinkage parameters. Preserve
    ``shrink_keep_inferred=True`` when a legacy cache supplied only its widths.

    ``ld_scores=True`` also stores the panel LD scores, computed from the
    blocks exactly as they will load, so :meth:`PreparedLDCache.panel_ld_scores`
    reads them instead of recomputing; a float64 vector of length m stores
    precomputed ``ld_scores(load_ld_blocks(path)[0])`` values as given. The
    optional ``ld_scores`` member is ignored by readers that predate it.
    """
    path = os.fspath(path)
    blocks = list(blocks)
    ids, layout = _validate_save_layout(blocks, variant_ids)
    metadata = _cache_metadata(
        ids, reference_af, n_ref, shrinkage, ridge=ridge,
        counted_allele=counted_allele,
        other_allele=other_allele, chrom=chrom, pos=pos)
    sizes = [item[1] for item in layout]
    _record_shrink_keep(metadata, sizes, shrink_keep)
    if not isinstance(shrink_keep_inferred, (bool, np.bool_)):
        raise ValueError("shrink_keep_inferred must be a boolean")
    if shrink_keep_inferred:
        if shrink_keep is None:
            raise ValueError("shrink_keep_inferred requires explicit shrink_keep")
        metadata["ld_shrink_keep_inferred"] = np.array([1], dtype=np.int8)
    _check_blocks_within_chromosomes(metadata.get("chrom"), sizes)
    metadata["lowrank_construction"] = np.asarray([
        R.construction if isinstance(R, LowRankLD) else "" for R, _ in blocks])
    compute_scores, given_scores = _ld_scores_request(ld_scores, len(ids))
    if given_scores is not None:
        metadata[_LD_SCORES_MEMBER] = given_scores
    if mmap:
        if compute_scores:
            metadata[_LD_SCORES_MEMBER] = _stored_ld_scores(
                blocks, layout, len(ids), npz=False)
        return _save_ld_blocks_mmap(path, blocks, ids, layout, metadata)
    _reap_ld_stages(path)
    old_sidecars = _existing_sidecars(path)
    kinds = [item[2] for item in layout]
    scales = [item[4] for item in layout]
    arrays = {}
    for i, ((R, _), kind) in enumerate(zip(blocks, kinds)):
        if kind in (2, 3):                    # float/LR8 low-rank factor U (k x r)
            arrays[f"R{i}_U"] = R.U            # int8 or float32; scale kept below
            arrays[f"R{i}_D"] = R.residual_diag
        elif kind == 1:                       # int8-quantised dense: keep it int8
            arrays[f"R{i}"] = np.ascontiguousarray(R, dtype=np.int8)
        else:
            arrays[f"R{i}"] = np.asarray(R, dtype=np.float32)
    if compute_scores:
        metadata[_LD_SCORES_MEMBER] = _stored_ld_scores(
            blocks, layout, len(ids), npz=True)
    _atomic_savez(
        path, compressed="except-float", ids=ids,
        sizes=np.asarray(sizes, np.int64),
        kinds=np.asarray(kinds, np.int8), scales=np.asarray(scales, np.float64),
        ondisk=np.array([0], np.int8), **metadata, **arrays)
    _remove_stale_sidecars(old_sidecars, keep=[])


def _as_string_vector(values, name, n, *, transform):
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"{name} length must match variant_ids")
    # The chromosome aliasing is documented domain logic and stays the
    # per-label function (vectorising it measured only 1.32x, and a subtle
    # divergence would silently mismatch chromosomes), but it runs once
    # per distinct label: these columns hold a few dozen labels, so this
    # is exact and 13x faster for chromosomes (0.57 -> 0.04 s at m=1.44M)
    # and 5.5x per allele column. ``np.char``, not NumPy 2's ``np.strings``,
    # keeps NumPy >=1.20 support.
    labels, inverse = np.unique(arr.astype(str), return_inverse=True)
    mapped = np.asarray([transform(x) for x in np.char.strip(labels)],
                        dtype=str)
    out = mapped[inverse.reshape(-1)]
    if np.any(out == ""):
        raise ValueError(f"{name} must not contain empty values")
    return out


def _normalize_chrom(chrom, n):
    return _as_string_vector(chrom, "chrom", n, transform=_norm_chrom)


def _normalize_pos(pos, n):
    arr = np.asarray(pos)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError("pos length must match variant_ids")
    try:
        vals = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("pos must contain non-negative integers") from None
    if (np.issubdtype(arr.dtype, np.bool_) or not np.all(np.isfinite(vals))
            or np.any(vals != np.floor(vals)) or np.any(vals < 0)):
        raise ValueError("pos must contain non-negative integers")
    return vals.astype(np.int64)


def _normalize_alleles(values, name, n):
    return _as_string_vector(values, name, n, transform=str.upper)


def _validate_cache_output_ids(ids):
    """Refuse ambiguous cache IDs before constructing LD or publishing a cache."""
    # Sort indices, not a second genome-wide Unicode ID array. Compare in
    # bounded strips so validation does not double the ID table's footprint.
    order = np.argsort(ids)
    for lo in range(1, len(ids), 4096):
        hi = min(lo + 4096, len(ids))
        if np.any(ids[order[lo:hi]] == ids[order[lo - 1:hi - 1]]):
            raise ValueError("variant_ids must be unique before building an LD cache; "
                             "replace missing or repeated IDs with stable, unique variant IDs")


def _block_shrink_keep(sizes, n_ref, shrinkage):
    return np.array([1.0 - _shrinkage_alpha(int(k), n_ref, **shrinkage)
                     for k in sizes], dtype=np.float64)


def _validated_shrink_keep(fields, n_blocks):
    keep = _read_numeric_vector(fields, "ld_shrink_keep", n_blocks)
    if np.any((keep < 0.0) | (keep > 1.0)):
        raise ValueError("LD cache ld_shrink_keep must be in [0, 1]")
    return keep


def _record_shrink_keep(metadata, sizes, keep=None):
    """An inherited multiplier survives a principal subset even as k changes."""
    if keep is not None:
        if not metadata["ld_shrunk"].item():
            raise ValueError("shrink_keep requires shrinkage provenance")
        metadata["ld_shrink_keep"] = _validated_shrink_keep(
            {"ld_shrink_keep": keep}, len(sizes))
    elif metadata["ld_shrunk"].item() and "n_ref" in metadata:
        params = {name: metadata[key].item() for name, key in (
            ("max_shrink", "ld_shrink_max"), ("intensity", "ld_shrink_intensity"),
            ("min_block", "ld_shrink_min_block"))}
        metadata["ld_shrink_keep"] = _block_shrink_keep(
            sizes, metadata["n_ref"].item(), params)


def _cache_metadata(ids, reference_af, n_ref, shrinkage, *, ridge, counted_allele,
                    other_allele, chrom, pos,
                    schema_version=_DEFAULT_WRITE_SCHEMA_VERSION):
    """Validate and encode optional provenance/transform cache metadata."""
    _validate_cache_output_ids(ids)
    if schema_version not in (_DEFAULT_WRITE_SCHEMA_VERSION,
                              _CACHE_SCHEMA_VERSION):
        raise ValueError("unsupported LD cache write schema")
    out = {
        "schema_version": np.array([schema_version], dtype=np.int16),
        # Recording an explicit false value distinguishes unshrunk v2 caches
        # from legacy caches that simply did not carry transform provenance.
        "ld_shrunk": np.array([0], dtype=np.int8),
        "ld_ridge": np.array([_validate_ld_ridge(ridge)], dtype=np.float64),
    }
    n = len(ids)
    if reference_af is not None:
        af = np.asarray(reference_af, dtype=np.float64)
        if af.ndim != 1 or af.shape[0] != n:
            raise ValueError("reference_af length must match variant_ids")
        if not np.all(np.isfinite(af)) or np.any((af < 0.0) | (af > 1.0)):
            raise ValueError("reference_af must contain finite values in [0, 1]")
        out["reference_af"] = af
    if n_ref is not None:
        try:
            n_value = float(n_ref)
        except (TypeError, ValueError, OverflowError):
            n_value = np.nan
        if (isinstance(n_ref, (bool, np.bool_)) or not np.isfinite(n_value)
                or n_value != np.floor(n_value) or n_value < 1):
            raise ValueError("n_ref must be a positive integer")
        out["n_ref"] = np.array([int(n_value)], dtype=np.int64)
    if shrinkage is not None:
        expected = {"max_shrink", "intensity", "min_block"}
        extra = set(shrinkage) - expected
        if extra:
            raise ValueError(f"unknown shrinkage metadata key(s): {sorted(extra)}")
        values = {"max_shrink": 0.5, "intensity": 1.0, "min_block": 1}
        values.update(shrinkage)
        max_shrink, intensity, min_block = _validate_shrinkage_params(
            values["max_shrink"], values["intensity"], values["min_block"])
        out["ld_shrunk"] = np.array([1], dtype=np.int8)
        out["ld_shrink_max"] = np.array([max_shrink])
        out["ld_shrink_intensity"] = np.array([intensity])
        out["ld_shrink_min_block"] = np.array([min_block], dtype=np.int64)
    provenance = {
        "counted_allele": counted_allele,
        "other_allele": other_allele,
        "chrom": chrom,
        "pos": pos,
    }
    if counted_allele is not None:
        out["counted_allele"] = _normalize_alleles(
            counted_allele, "counted_allele", n)
    if other_allele is not None:
        out["other_allele"] = _normalize_alleles(
            other_allele, "other_allele", n)
    if ("counted_allele" in out and "other_allele" in out
            and np.any(out["counted_allele"] == out["other_allele"])):
        raise ValueError("counted_allele and other_allele must differ")
    if chrom is not None:
        out["chrom"] = _normalize_chrom(chrom, n)
    if pos is not None:
        out["pos"] = _normalize_pos(pos, n)
    complete = (all(value is not None for value in provenance.values())
                and reference_af is not None and n_ref is not None)
    out["provenance_complete"] = np.array([int(complete)], dtype=np.int8)
    return out


def _save_ld_blocks_mmap(path, blocks, ids, layout, metadata):
    """Write metadata plus streamed float32/int8 mmap sidecars by block.

    ``ids``, ``layout`` and ``metadata`` are :func:`save_ld_blocks`'s
    already-validated layout and provenance.
    """
    old_sidecars = _existing_sidecars(path)
    # Pass 1: layout, tracking the two payload offsets independently.
    sizes, kinds, ranks, offsets, residual_offsets, scales = [], [], [], [], [], []
    off32 = off8 = 0
    for (R, _), item in zip(blocks, layout):
        _, k, kind, rank, scale, nvalue = item
        scales.append(scale)
        if kind == 2:
            kinds.append(2); sizes.append(k); ranks.append(rank)
            offsets.append(off32); residual_offsets.append(-1)
            off32 += int(nvalue)
        elif kind == 3:
            kinds.append(3); sizes.append(k); ranks.append(rank)
            offsets.append(off8); residual_offsets.append(off32)
            off8 += k * rank
            off32 += k
        elif kind == 1:
            kinds.append(1); sizes.append(k); ranks.append(0)
            offsets.append(off8); residual_offsets.append(-1); off8 += k * k
        else:
            kinds.append(0); sizes.append(k); ranks.append(0)
            offsets.append(off32); residual_offsets.append(-1)
            off32 += int(nvalue)
    # Pass 2: write each block into its payload slice; peak extra RAM one block.
    generation = uuid.uuid4().hex
    base = os.path.basename(path)
    stage = _SidecarStage(path, generation)
    names = {}
    open_payloads = []     # live mappings, for the failure path to release
    try:
        payload32 = payload8 = None
        if off32:
            name32 = base + f".dat.{generation}.npy"
            names["f32"] = name32
            payload32 = np.lib.format.open_memmap(
                stage.file(name32), mode="w+", dtype=np.float32,
                shape=(int(off32),))
            open_payloads.append(payload32)
        if off8:
            name8 = base + f".dat.i8.{generation}.npy"
            names["i8"] = name8
            payload8 = np.lib.format.open_memmap(
                stage.file(name8), mode="w+", dtype=np.int8, shape=(int(off8),))
            open_payloads.append(payload8)
        o32 = o8 = 0
        for (R, _), item in zip(blocks, layout):
            _, k, kind, rank, _, _ = item
            if kind == 1:
                arr = np.ascontiguousarray(np.asarray(R), dtype=np.int8).ravel()
                payload8[o8:o8 + arr.size] = arr
                o8 += arr.size
            elif kind == 3:
                arr = np.ascontiguousarray(np.asarray(R.U), dtype=np.int8).ravel()
                payload8[o8:o8 + arr.size] = arr
                o8 += arr.size
                residual = np.asarray(R.residual_diag, dtype=np.float32).ravel()
                payload32[o32:o32 + residual.size] = residual
                o32 += residual.size
            elif kind == 2:
                arr = np.asarray(R.U, dtype=np.float32).ravel()
                payload32[o32:o32 + arr.size] = arr
                o32 += arr.size
                residual = np.asarray(R.residual_diag, dtype=np.float32).ravel()
                payload32[o32:o32 + residual.size] = residual
                o32 += residual.size
            else:
                arr = np.asarray(R, dtype=np.float32).ravel()
                payload32[o32:o32 + arr.size] = arr
                o32 += arr.size
        if payload32 is not None:
            payload32.flush()
        if payload8 is not None:
            payload8.flush()
        _close_mappings(open_payloads)
        open_payloads.clear()
        stage.publish(names.values())
        bindings = {}
        bindings["payload_raw"] = np.array([0], np.int8)
        if "f32" in names:
            bindings["payload_file"] = np.array([names["f32"]])
            bindings["payload_nfloat"] = np.array([off32], np.int64)
        if "i8" in names:
            bindings["payload_file_i8"] = np.array([names["i8"]])
            bindings["payload_nint8"] = np.array([off8], np.int64)
        _atomic_savez(
            path, compressed=False, ids=ids, sizes=np.asarray(sizes, np.int64),
            kinds=np.asarray(kinds, np.int8), ranks=np.asarray(ranks, np.int64),
            offsets=np.asarray(offsets, np.int64),
            residual_offsets=np.asarray(residual_offsets, np.int64),
            scales=np.asarray(scales, np.float64),
            ondisk=np.array([1], np.int8), **bindings, **metadata)
    except BaseException:
        # Release the mappings before unlinking: on a platform that locks
        # mapped files, os.remove would otherwise raise out of this handler
        # and orphan the partial sidecar.
        _close_mappings(open_payloads)
        open_payloads.clear()
        stage.close(committed=False)
        raise
    stage.close(committed=True)
    _remove_stale_sidecars(old_sidecars, keep=stage.published)


def _save_ld_blocks_mmap_stream(path, blocks, variant_ids, *,
                                reference_af=None, n_ref=None, shrinkage=None,
                                ridge=0.0, counted_allele=None,
                                other_allele=None, chrom=None, pos=None,
                                ld_scores=None):
    """Stream a one-shot block iterator into generation-specific sidecars.

    Only the current block is resident; metadata publishes after both payloads
    flush, so interruption leaves the prior generation authoritative.
    ``ld_scores`` is as for :func:`save_ld_blocks`; ``True`` scores each block
    from its written payload as it streams past.
    """
    if not np.little_endian:
        raise RuntimeError(
            "one-pass raw LD streaming is not supported on big-endian hosts; "
            "use ordinary save_ld_blocks(..., mmap=True) instead")
    path = os.fspath(path)
    ids = _as_cache_ids(variant_ids)
    metadata = _cache_metadata(
        ids, reference_af, n_ref, shrinkage, ridge=ridge,
        counted_allele=counted_allele, other_allele=other_allele,
        chrom=chrom, pos=pos, schema_version=_CACHE_SCHEMA_VERSION)
    compute_scores, given_scores = _ld_scores_request(ld_scores, len(ids))
    if given_scores is not None:
        metadata[_LD_SCORES_MEMBER] = given_scores
    scores = np.zeros(len(ids)) if compute_scores else None
    old_sidecars = _existing_sidecars(path)
    generation = uuid.uuid4().hex
    base = os.path.basename(path)
    stage = _SidecarStage(path, generation)
    names = {
        "f32": base + f".dat.raw.{generation}",
        "i8": base + f".dat.i8.raw.{generation}",
    }
    handles = {}
    sizes, kinds, ranks = [], [], []
    offsets, residual_offsets, scales = [], [], []
    construction = []
    off32 = off8 = start = 0

    def _handle(key):
        handle = handles.get(key)
        if handle is None:
            handle = open(stage.file(names[key]), "wb")
            handles[key] = handle
        return handle

    block_chrom = metadata.get("chrom")
    try:
        for block_no, item in enumerate(blocks):
            description, start = _describe_save_block(
                item, block_no, start, len(ids))
            R, k, kind, rank, scale, _ = description
            if block_chrom is not None and start <= len(ids):
                labels = block_chrom[start - k:start]
                if np.any(labels != labels[0]):
                    raise ValueError(
                        f"LD cache block {block_no} spans chromosomes "
                        f"{sorted(set(labels.tolist()))}; LD blocks must be "
                        "chromosome-local")
            sizes.append(k); kinds.append(kind); ranks.append(rank)
            scales.append(scale)
            construction.append(R.construction if isinstance(R, LowRankLD) else "")
            if kind == 1:
                offsets.append(off8); residual_offsets.append(-1)
                arr = np.ascontiguousarray(np.asarray(R), dtype=np.int8).ravel()
                handle = _handle("i8")
                arr.tofile(handle)
                off8 += arr.size
                stored = arr.reshape(k, k)
            elif kind == 3:
                offsets.append(off8); residual_offsets.append(off32)
                factor = np.ascontiguousarray(
                    np.asarray(R.U), dtype=np.int8).ravel()
                handle8 = _handle("i8")
                factor.tofile(handle8)
                off8 += factor.size
                residual = np.ascontiguousarray(
                    R.residual_diag, dtype=_RAW_FLOAT_DTYPE).ravel()
                handle32 = _handle("f32")
                residual.tofile(handle32)
                off32 += residual.size
                stored = (factor.reshape(k, rank), residual)
            elif kind == 2:
                offsets.append(off32); residual_offsets.append(-1)
                factor = np.ascontiguousarray(
                    np.asarray(R.U), dtype=_RAW_FLOAT_DTYPE).ravel()
                residual = np.ascontiguousarray(
                    R.residual_diag, dtype=_RAW_FLOAT_DTYPE).ravel()
                handle = _handle("f32")
                factor.tofile(handle)
                residual.tofile(handle)
                off32 += factor.size + residual.size
                stored = (factor.reshape(k, rank), residual)
            else:
                offsets.append(off32); residual_offsets.append(-1)
                arr = np.ascontiguousarray(
                    np.asarray(R), dtype=_RAW_FLOAT_DTYPE).ravel()
                handle = _handle("f32")
                arr.tofile(handle)
                off32 += arr.size
                stored = arr.reshape(k, k)
            # Blocks past the IDs are left to the length check after the loop,
            # so the error is the one an unscored write raises.
            if scores is not None and start <= len(ids):
                scores[start - k:start] = _stored_block_ld_scores(
                    stored, k, kind, scale)
            stored = R = None
        if not sizes:
            raise ValueError("blocks must contain at least one LD block")
        if start != len(ids):
            raise ValueError("variant_ids length does not match the blocks' columns")
        written = [names[key] for key in handles]
        for handle in handles.values():
            handle.close()
        handles.clear()
        stage.publish(written)
        bindings = {"payload_raw": np.array([1], np.int8)}
        if off32:
            bindings["payload_file"] = np.array([names["f32"]])
            bindings["payload_nfloat"] = np.array([off32], np.int64)
            bindings["payload_float_dtype"] = np.array([_RAW_FLOAT_DTYPE.str])
        if off8:
            bindings["payload_file_i8"] = np.array([names["i8"]])
            bindings["payload_nint8"] = np.array([off8], np.int64)
        if scores is not None:
            metadata[_LD_SCORES_MEMBER] = scores
        _record_shrink_keep(metadata, sizes)
        metadata["lowrank_construction"] = np.asarray(construction)
        _atomic_savez(
            path, compressed=False, ids=ids,
            sizes=np.asarray(sizes, np.int64),
            kinds=np.asarray(kinds, np.int8),
            ranks=np.asarray(ranks, np.int64),
            offsets=np.asarray(offsets, np.int64),
            residual_offsets=np.asarray(residual_offsets, np.int64),
            scales=np.asarray(scales, np.float64),
            ondisk=np.array([1], np.int8), **bindings, **metadata)
    except BaseException:
        for handle in handles.values():
            try:
                handle.close()
            except OSError:
                pass
        stage.close(committed=False)
        raise
    stage.close(committed=True)
    _remove_stale_sidecars(old_sidecars, keep=stage.published)


def _describe_save_block(item, block_no, start, n_ids):
    """Validate one cache block and return its storage description."""
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise ValueError(f"block {block_no} must be an (LD, idx) pair")
    R, idx = item
    idx = np.asarray(idx)
    if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer)
            or np.issubdtype(idx.dtype, np.bool_) or len(idx) == 0):
        raise ValueError(f"block {block_no} idx must be a non-empty integer vector")
    k = len(idx)
    expected = np.arange(start, start + k, dtype=np.int64)
    if not np.array_equal(idx, expected):
        raise ValueError(
            "LD block indices must form an exact contiguous tiling of "
            f"0..{n_ids - 1}; block {block_no} does not start at {start}")
    if isinstance(R, LowRankLD):
        U = np.asarray(R.U)
        if (R.m != k or U.ndim != 2 or U.shape[0] != k
                or U.shape[1] < 1 or U.shape[1] > k):
            raise ValueError(
                f"block {block_no} LowRankLD factor must have shape (k, r) "
                "with 1 <= r <= k and m == k")
        if not (U.dtype == np.int8 or np.issubdtype(U.dtype, np.floating)):
            raise ValueError(
                f"block {block_no} LowRankLD factor must be float or int8")
        scale = float(R.scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("LowRankLD scale must be a finite value > 0")
        kind = 3 if U.dtype == np.int8 else 2
        rank, nvalue = int(U.shape[1]), int(U.size + k)
    else:
        arr = np.asarray(R)
        if arr.ndim != 2 or arr.shape != (k, k):
            raise ValueError(
                f"block {block_no} LD must have shape ({k}, {k}), got "
                f"{arr.shape}")
        if (not np.issubdtype(arr.dtype, np.number)
                or np.issubdtype(arr.dtype, np.complexfloating)):
            raise ValueError(f"block {block_no} LD must be real numeric")
        kind = 1 if arr.dtype == np.int8 else 0
        rank, scale, nvalue = 0, 1.0, int(arr.size)
    _validate_correlation_payload(R, k, block_no)
    return (R, k, kind, rank, scale, nvalue), start + k


def _as_cache_ids(variant_ids):
    ids = np.asarray(variant_ids)
    if ids.ndim != 1:
        raise ValueError("variant_ids must be one-dimensional")
    return ids.astype(str)          # vectorised [str(x) for x in ids]


def _validate_save_layout(blocks, variant_ids):
    """Validate that saved blocks tile the cache columns exactly once."""
    ids = _as_cache_ids(variant_ids)
    if not blocks:
        raise ValueError("blocks must contain at least one LD block")
    layout, start = [], 0
    for block_no, item in enumerate(blocks):
        description, start = _describe_save_block(
            item, block_no, start, len(ids))
        layout.append(description)
    if start != len(ids):
        raise ValueError("variant_ids length does not match the blocks' columns")
    return ids, layout


def _validate_correlation_payload(R, k, block_no):
    """Validate the numerical invariants promised by an LD cache block."""
    label = f"LD cache block {block_no}"
    if isinstance(R, LowRankLD):
        U = np.asarray(R.U)
        if not np.isfinite(R.scale) or R.scale <= 0.0:
            raise ValueError(
                f"{label} low-rank factor scale must be a finite value > 0")
        if U.dtype != np.int8 and R.scale != 1.0:
            raise ValueError(
                f"{label} float low-rank factor requires scale=1")
        if U.dtype == np.int8:
            if U.min() == -128:
                raise ValueError(f"{label} LR8 factor contains out-of-range -128")
        elif not np.all(np.isfinite(U)):
            raise ValueError(f"{label} low-rank factor contains non-finite values")
        residual = np.asarray(R.residual_diag)
        if (residual.shape != (k,) or not np.all(np.isfinite(residual))
                or np.any(residual < -2e-5)):
            raise ValueError(
                f"{label} low-rank residual must be finite and non-negative")
        norm2 = R.scale * R.scale * _row_sumsq(U)
        if not np.allclose(norm2 + residual, 1.0, rtol=2e-5, atol=2e-5):
            raise ValueError(
                f"{label} low-rank factor and residual must sum to unit diagonal")
        return

    arr = np.asarray(R)
    if arr.shape != (k, k):
        raise ValueError(f"{label} payload must have shape ({k}, {k})")
    if arr.dtype == np.int8:
        if arr.min() == -128:
            raise ValueError(f"{label} int8 correlations contain out-of-range -128")
        if not _symmetric_int8(arr):
            raise ValueError(f"{label} correlations must be symmetric")
        if not np.all(np.diag(arr) == 127):
            raise ValueError(f"{label} int8 correlation diagonal must equal 127")
        return
    status = _float_corr_scan(arr)
    if status is not None:
        _raise_float_corr_status(
            status, f"{label} correlations contain non-finite values",
            f"{label} correlations must be symmetric",
            f"{label} correlation diagonal must equal one",
            f"{label} correlations must lie in [-1, 1]")
        return
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} correlations contain non-finite values")
    # Banded, not np.allclose(arr, arr.T) (hundreds of MB of temporaries and
    # 1.3x slower at k=4096); see ld_repr._validate_dense_corr.
    for i in range(0, k, 256):
        if not np.allclose(arr[i:i + 256], arr[:, i:i + 256].T,
                           rtol=1e-5, atol=1e-6):
            raise ValueError(f"{label} correlations must be symmetric")
    if not np.allclose(np.diag(arr), 1.0, rtol=1e-5, atol=1e-5):
        raise ValueError(f"{label} correlation diagonal must equal one")
    if np.any(np.abs(arr) > 1.0001):
        raise ValueError(f"{label} correlations must lie in [-1, 1]")


def _savez_float_stored(path, arrays):
    """``np.savez_compressed``, except float payloads are stored uncompressed.

    zlib saved 7% of a D32 cache for a 5x slower save and 8x slower load.
    Integer payloads and metadata still deflate, int8 members at zlib level 1
    (1.7-7.4x faster than level 6 for 2-11% larger files). The file is an
    ordinary NPZ that loads byte-identical arrays.
    """
    import zipfile
    from numpy.lib import format as npformat
    with zipfile.ZipFile(path, mode="w", allowZip64=True) as zf:
        for key, value in arrays.items():
            value = np.asanyarray(value)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = (
                zipfile.ZIP_STORED if value.dtype.kind == "f"
                else zipfile.ZIP_DEFLATED)
            if value.dtype == np.int8:
                try:
                    info.compress_level = _INT8_DEFLATE_LEVEL
                except AttributeError:  # Python < 3.13 spells it privately
                    info._compresslevel = _INT8_DEFLATE_LEVEL
            with zf.open(info, "w", force_zip64=True) as fid:
                npformat.write_array(fid, value, allow_pickle=False)


def _atomic_savez(path, *, compressed, **arrays):
    """Write NPZ metadata/data to a sibling temporary file, then replace.

    ``compressed="except-float"`` deflates everything but float arrays; see
    :func:`_savez_float_stored`. ``False`` stores every member.
    """
    tmp = f"{path}.tmp.{uuid.uuid4().hex}.npz"
    try:
        if compressed == "except-float":
            _savez_float_stored(tmp, arrays)
        else:
            np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass


#: Optional cache member holding ``ld_scores`` over the whole panel. Readers
#: that predate it ignore it; it is not part of the ``load_ld_blocks`` metadata.
_LD_SCORES_MEMBER = "ld_scores"
#: ldpred3-written panel LD scores for an existing cache. Deliberately not
#: SMARTpred's ``<cache>.ldscores.npz``, which holds a map-derived quantity.
_LD_SCORE_SIDECAR_SUFFIX = ".ldpred3-ldscores.npz"
_LD_SCORE_SIDECAR_FORMAT = "ldpred3-panel-ld-scores-v1"
#: zlib level for int8 NPZ members (see ``_savez_float_stored``).
_INT8_DEFLATE_LEVEL = 1
#: Set by :func:`prepare_ld_cache` around its ``load_ld_blocks`` call; the
#: loader appends the stored scores (or None) and the open archive's
#: fingerprint. This leaves ``load_ld_blocks``'s public signature alone.
_STORED_LD_SCORES_SINK = contextvars.ContextVar(
    "ldpred3_stored_ld_scores_sink", default=None)


def _check_ld_score_vector(scores, n, label):
    if scores.dtype != np.float64 or scores.shape != (n,):
        raise ValueError(f"{label} must be a float64 vector of length {n}")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{label} must contain only finite values")


def _ld_scores_request(ld_scores, n):
    """Return ``(compute, given)`` for a cache writer's ``ld_scores``."""
    if ld_scores is None:
        return False, None
    if isinstance(ld_scores, (bool, np.bool_)):
        return bool(ld_scores), None
    given = np.asarray(ld_scores)
    _check_ld_score_vector(given, n, "ld_scores")
    return False, given


def _stored_block_ld_scores(stored, k, kind, scale):
    """``ld_scores`` of one block given its payload exactly as it will load."""
    from .ldsc import ld_scores
    if kind in (2, 3):
        factor, residual = stored
        with trusted_payload():
            stored = LowRankLD(factor, k, scale=scale, residual_diag=residual)
    return ld_scores([(stored, np.arange(k))])


def _as_npz_loaded(array):
    """The memory layout ``np.load`` returns for an array ``np.save`` wrote."""
    if array.flags.c_contiguous or array.flags.f_contiguous:
        return array
    return np.ascontiguousarray(array)


def _stored_ld_scores(blocks, layout, n, *, npz):
    """Panel LD scores of validated blocks as the written cache will load them.

    Each block is scored from the dtype and memory layout its payload has after
    loading (NPZ keeps C/F order; mmap payloads are C-ordered float32/int8), so
    the result equals ``ld_scores(load_ld_blocks(path)[0])`` byte for byte.
    """
    scores = np.zeros(n)
    start = 0
    for (R, _), (_, k, kind, rank, scale, _) in zip(blocks, layout):
        if kind in (2, 3):
            U = np.asanyarray(R.U)
            if not npz:
                U = np.ascontiguousarray(
                    U, dtype=np.int8 if kind == 3 else np.float32)
            stored = (_as_npz_loaded(U) if npz else U,
                      np.asarray(R.residual_diag, dtype=np.float32))
        elif kind == 1:
            stored = np.ascontiguousarray(R, dtype=np.int8)
        elif npz:
            stored = _as_npz_loaded(np.asarray(R, dtype=np.float32))
        else:
            stored = np.ascontiguousarray(np.asarray(R), dtype=np.float32)
        scores[start:start + k] = _stored_block_ld_scores(
            stored, k, kind, scale)
        start += k
        stored = None
    return scores


def _read_stored_ld_scores(z, n):
    if _LD_SCORES_MEMBER not in z:
        return None
    scores = np.asarray(z[_LD_SCORES_MEMBER])
    _check_ld_score_vector(scores, n, "LD cache ld_scores")
    return scores


def _variant_id_digest(ids):
    import hashlib
    ids = np.asarray(ids)
    if ids.dtype.kind != "U":
        ids = ids.astype(str)
    ids = np.ascontiguousarray(ids)
    digest = hashlib.sha256(ids.dtype.str.encode())
    digest.update(ids.view(np.uint8))
    return digest.hexdigest()


def _cache_zip_fingerprint(path):
    """Digest of an NPZ's member names, CRC-32s and sizes.

    Read from the zip directory only, it changes with any member's content:
    every payload of an ordinary NPZ cache, and the generation-named payload
    bindings of an mmap cache.
    """
    import zipfile
    with zipfile.ZipFile(path) as zf:
        return _zip_directory_fingerprint(zf)


def _zip_directory_fingerprint(zf):
    """Fingerprint the open generation without rereading LD payloads."""
    import hashlib
    digest = hashlib.sha256()
    for info in sorted(zf.infolist(), key=lambda item: item.filename):
        digest.update(
            f"{info.filename}\0{info.CRC:08x}\0{info.file_size}\n".encode())
    return digest.hexdigest()


def _payload_names(path):
    """Names of mmap sidecars, from metadata without reading their payloads.

    The one rule for which files hold an mmap cache's LD: schema-v1 caches
    name no payload and use the implicit ``<name>.dat.npy`` (see
    :func:`_float_payload_path`); later ones name each sidecar they need.
    """
    names = []
    with np.load(path, allow_pickle=False) as z:
        if _legacy_implicit_payload(z):
            return [os.path.basename(os.fspath(path)) + ".dat.npy"]
        for key in ("payload_file", "payload_file_i8"):
            if key in z.files:
                names.extend(str(x) for x in np.asarray(z[key]).reshape(-1))
    return sorted(names)


def _legacy_implicit_payload(z):
    """Whether an open cache is schema-v1 mmap, whose float32 payload is implicit."""
    return ("schema_version" not in z and "ondisk" in z
            and _read_flag(z, "ondisk"))


def _float_payload_path(path, payload_name):
    """Float32 sidecar of an mmap cache: named (schema >= 2) or implicit (v1)."""
    return (_payload_path(path, payload_name) if payload_name is not None
            else os.fspath(path) + ".dat.npy")


def _payload_binding(path):
    """Content digests of the mmap payload sidecars a cache names.

    The LD of an mmap cache lives in generation-named sibling files whose
    bytes none of the NPZ-level quantities cover (the zip fingerprint sees
    only their names). Each entry is ``"name\\0size\\0sha256"``; an ordinary
    NPZ cache, whose payload sits inside the zip the directory fingerprint
    already covers, binds nothing. An unreadable payload raises, so a
    binding is never silently loosened.
    """
    entries = []
    for name in _payload_names(path):
        size, digest = _payload_digest(_payload_path(path, name))
        entries.append(f"{name}\0{size}\0{digest}")
    return entries


#: A digest is remembered only for a payload last changed at least this long
#: before its scan began. A later edit then always moves the file's timestamps,
#: even on a filesystem that records them to two seconds, so a remembered
#: digest is never served for different bytes.
_PAYLOAD_DIGEST_SETTLE_NS = 3_000_000_000

_payload_digest_lock = threading.Lock()
_payload_digests = {}           # real path -> (stat signature, Future)


def _payload_signature(found):
    return (found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns,
            found.st_ctime_ns)


def _same_payload_generation(signatures):
    """Do the payload paths still name the files whose headers or mappings we read?"""
    try:
        for path, opened in signatures:
            # Compare file handles on both sides. On Windows stat() and
            # fstat() can report different ctime values for the same file.
            with open(path, "rb") as handle:
                if _payload_signature(os.fstat(handle.fileno())) != opened:
                    return False
    except FileNotFoundError:
        return False
    return True


def _scan_payload(payload):
    import hashlib
    digest = hashlib.sha256()
    size = 0
    with open(payload, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 23), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _payload_digest(payload):
    """``(size, sha256)`` of one payload sidecar, scanned once per file state.

    A run verifies the same sidecar for each record bound to it (identity
    record and LD-score sidecar): 2 s per pass over the 4 GB
    HapMap3+ payload. The result is kept per process against the file's
    device, inode, size and timestamps, and callers that arrive during a scan
    wait for it instead of starting their own, which is what lets
    :func:`_start_payload_binding` overlap the scan with the cache load. An
    unreadable payload raises in every caller. An external process that edits
    a payload in place through a shared memory map can change its bytes
    before the timestamps move; the memo misses such an edit until the map is
    flushed. LDpred3 itself writes payloads only as new files.
    """
    from concurrent.futures import Future
    key = os.path.realpath(payload)
    signature = _payload_signature(os.stat(payload))
    with _payload_digest_lock:
        entry = _payload_digests.get(key)
        mine = entry is None or entry[0] != signature
        if mine:
            future = Future()
            _payload_digests[key] = (signature, future)
        else:
            future = entry[1]
    if not mine:
        return future.result()
    started = time.time_ns()
    try:
        result = _scan_payload(payload)
        settled = (_payload_signature(os.stat(payload)) == signature
                   and started - max(signature[3], signature[4])
                   >= _PAYLOAD_DIGEST_SETTLE_NS)
    except BaseException as error:
        with _payload_digest_lock:
            if _payload_digests.get(key, (None, None))[1] is future:
                del _payload_digests[key]
        future.set_exception(error)
        raise
    if not settled:
        with _payload_digest_lock:
            if _payload_digests.get(key, (None, None))[1] is future:
                del _payload_digests[key]
    future.set_result(result)
    return result


def _start_payload_binding(path):
    """Begin :func:`_payload_binding` on a background thread.

    Advisory: the caller that needs the binding asks for it as usual and
    receives the scan in flight, or runs its own if this one failed.
    """
    def scan():
        try:
            _payload_binding(path)
        except Exception:
            pass
    thread = threading.Thread(target=scan, name="ldpred3-payload-binding",
                              daemon=True)
    thread.start()
    return thread


def _cache_binding(path, ids, *, include_payload=True):
    """What binds a sidecar or record to one cache generation."""
    binding = {"variant_id_sha256": _variant_id_digest(ids),
               "cache_size": int(os.path.getsize(path)),
               "cache_fingerprint": _cache_zip_fingerprint(path)}
    if include_payload:
        binding["payload_binding"] = _payload_binding(path)
    return binding


def _payload_binding_matches(path, recorded, signatures=()):
    """Whether a recorded payload binding matches the cache's sidecars now.

    Old records and sidecars omit the binding; an absent or empty one matches
    only a cache with no external payload.
    """
    if isinstance(recorded, np.ndarray):
        recorded = recorded.tolist()
    if not _same_payload_generation(signatures):
        return False
    if recorded is None or recorded == []:
        return not _payload_names(path)
    return recorded == _payload_binding(path) and _same_payload_generation(signatures)


def _ld_score_binding(path, ids, block_sizes, *, include_payload=True):
    return {"format": _LD_SCORE_SIDECAR_FORMAT,
            "block_sizes": np.asarray(block_sizes, dtype=np.int64),
            **_cache_binding(path, ids, include_payload=include_payload)}


def write_ld_score_sidecar(path, *, validate="full", force=False):
    """Store ldpred3's panel LD scores for an existing cache beside it.

    Writes ``<path>.ldpred3-ldscores.npz`` holding ``ld_scores(blocks)`` over
    the whole panel, the values :meth:`PreparedLDCache.panel_ld_scores` would
    otherwise recompute in every process (minutes for a genome-wide LR8
    cache). The sidecar is bound to this cache generation by its variant-ID
    digest, block sizes, file size, a digest of its NPZ directory and, for an
    mmap cache, content digests of its payload sidecars, and is used only
    while all of them match. It is unrelated to SMARTpred's
    ``<cache>.ldscores.npz``, a different, map-derived quantity. Returns the
    sidecar path, or ``None`` without computing or writing anything when the
    cache already stores its scores (``ld_scores=True``, the ld-build
    default), which take precedence over any sidecar; ``force=True`` writes
    one anyway.
    """
    from . import __version__
    from .ldsc import ld_scores
    with prepare_ld_cache(path, validate=validate) as cache:
        if cache._stored_ld_scores is not None and not force:
            return None
        scores = np.asarray(ld_scores(cache.blocks), dtype=float)
        binding = _ld_score_binding(
            cache.path, cache.variant_ids, cache._block_sizes, include_payload=False)
        if (binding["cache_fingerprint"] != cache._cache_fingerprint
                or not _same_payload_generation(cache._payload_signatures)):
            raise ValueError("LD cache generation changed while computing its LD scores; "
                             "rerun ld-scores on the new reference")
        binding["payload_binding"] = _payload_binding(cache.path)
        if not _same_payload_generation(cache._payload_signatures):
            raise ValueError("LD cache generation changed while binding its LD scores")
        sidecar = cache.path + _LD_SCORE_SIDECAR_SUFFIX
    _atomic_savez(
        sidecar, compressed=False, ld_scores=scores,
        format=np.array([binding["format"]]),
        variant_id_sha256=np.array([binding["variant_id_sha256"]]),
        block_sizes=binding["block_sizes"],
        cache_size=np.array([binding["cache_size"]], dtype=np.int64),
        cache_fingerprint=np.array([binding["cache_fingerprint"]]),
        payload_binding=np.asarray(binding["payload_binding"], dtype=str),
        ldpred3_version=np.array([__version__]))
    return sidecar


def _sidecar_ld_scores(cache):
    """Scores from a sidecar bound to exactly this cache generation, else None."""
    path = os.fspath(cache.path) if cache.path else ""
    sidecar = path + _LD_SCORE_SIDECAR_SUFFIX
    if not path or not os.path.isfile(sidecar):
        return None
    try:
        with np.load(sidecar, allow_pickle=False) as z:
            stored = {key: _read_string_scalar(z, key) for key in (
                "format", "variant_id_sha256", "cache_fingerprint")}
            stored["cache_size"] = _read_int_scalar(z, "cache_size", minimum=0)
            stored["block_sizes"] = _require_key(z, "block_sizes")
            payload = z["payload_binding"] if "payload_binding" in z.files else None
            scores = _require_key(z, _LD_SCORES_MEMBER)
        sizes = getattr(cache, "_block_sizes", None)
        if sizes is None:
            sizes = [len(idx) for _R, idx in cache.blocks]
        expected = _ld_score_binding(
            path, cache.variant_ids, sizes, include_payload=False)
        # Metadata mismatches already prove staleness without a payload scan.
        bound = (expected["cache_fingerprint"] == cache._cache_fingerprint
                 and all(np.array_equal(stored[key], expected[key]) for key in expected)
                 and _payload_binding_matches(path, payload, cache._payload_signatures))
        if bound:
            _check_ld_score_vector(
                scores, len(cache.variant_ids), "LD-score sidecar ld_scores")
            return scores
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        warnings.warn(f"ignoring unreadable LD-score sidecar {sidecar!r}: "
                      f"{error}", RuntimeWarning, stacklevel=3)
        return None
    warnings.warn(
        f"ignoring LD-score sidecar {sidecar!r}: it was written for a "
        "different cache generation; recompute it with `ldpred3 ld-scores "
        f"--ld-cache {path}`", RuntimeWarning, stacklevel=3)
    return None


def _payload_path(path, payload_name):
    """Resolve a metadata-bound sidecar without permitting path traversal."""
    name = str(payload_name)
    if not name or os.path.basename(name) != name or name in (".", ".."):
        raise ValueError("LD cache payload_file must be a sibling filename")
    return os.path.join(os.path.dirname(os.path.abspath(path)), name)


def _existing_sidecars(path):
    """Best-effort list of the mmap sidecars a superseded cache generation used.

    Only sidecars named for ``path`` itself (``<name>.dat.*``, as every writer
    names them) are returned. A header copied or renamed beside its original
    still names the original's payload, and overwriting the copy must not
    delete a payload another header uses; a renamed cache's old payload is
    left behind instead.
    """
    owned = os.path.basename(path) + ".dat."
    try:
        with np.load(path, allow_pickle=False) as z:
            if "ondisk" not in z or not bool(np.asarray(z["ondisk"]).ravel()[0]):
                return []
            if _legacy_implicit_payload(z):
                legacy = _float_payload_path(path, None)
                return [legacy] if os.path.exists(legacy) else []
            out = []
            for key in ("payload_file", "payload_file_i8"):
                if key in z:
                    value = np.asarray(z[key])
                    if value.size != 1:
                        return []
                    name = str(value.ravel()[0])
                    if name.startswith(owned):
                        out.append(_payload_path(path, name))
            return out
    except (OSError, ValueError, KeyError, IndexError):
        pass
    legacy = path + ".dat.npy"
    return [legacy] if os.path.exists(legacy) else []


# An age floor protects the brief interval between mkdir and acquire. A
# crashed writer releases its advisory lock even when Python cannot unwind.
_SIDECAR_STAGE_MIN_AGE = 3600


def _stage_lock(directory, *, reap=False):
    try:
        import fcntl
    except ImportError:
        return None  # Automatic reaping requires a working advisory lock.
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if reap or exc.errno in (errno.ENOSYS, errno.ENOTSUP, errno.ENOLCK):
            return None
        raise
    return fd


def _stage_names(base, generation):
    return (f"{base}.dat.{generation}.npy", f"{base}.dat.i8.{generation}.npy",
            f"{base}.dat.raw.{generation}", f"{base}.dat.i8.raw.{generation}")


def _clear_stage(directory, names):
    for name in names:
        try:
            os.unlink(os.path.join(directory, name))
        except OSError:
            pass
    try:
        os.rmdir(directory)
    except OSError:
        pass


class _SidecarStage:
    """Keep a writer's staging directory until its manifest is committed."""

    def __init__(self, path, generation):
        self.parent = os.path.dirname(os.path.abspath(path))
        base = os.path.basename(path)
        self.directory = os.path.join(self.parent, f".{base}.dat.stage.{generation}")
        self.names = _stage_names(base, generation)
        self.published = []
        _reap_ld_stages(path)
        os.mkdir(self.directory, 0o700)
        try:
            self.lock = _stage_lock(self.directory)
        except BaseException:
            _clear_stage(self.directory, self.names)
            raise

    def file(self, name):
        return os.path.join(self.directory, name)

    def publish(self, names):
        for name in names:
            source = self.file(name)
            with open(source, "r+b") as handle:
                os.fsync(handle.fileno())
            target = os.path.join(self.parent, name)
            # Register before replace so raised interrupts cannot miss it.
            self.published.append(target)
            os.replace(source, target)

    def close(self, *, committed):
        try:
            if committed:
                # The empty stage also registers the published generation.
                # A crash while a later writer replaces its manifest may
                # otherwise strand this generation after the replacement.
                if self.lock is None:
                    _clear_stage(self.directory, self.names)
            else:
                _remove_stale_sidecars(self.published, keep=[])
                if not any(os.path.lexists(p) for p in self.published):
                    _clear_stage(self.directory, self.names)
        finally:
            if self.lock is not None:
                os.close(self.lock)


def _reap_ld_stages(path):
    """Recover old abandoned generations registered by this cache's writer."""
    parent, base = os.path.split(os.path.abspath(path))
    prefix = f".{base}.dat.stage."
    try:
        entries = sorted(os.listdir(parent))
    except OSError:
        return
    cutoff = time.time() - _SIDECAR_STAGE_MIN_AGE
    for entry in entries:
        token = entry[len(prefix):]
        if (not entry.startswith(prefix) or len(token) != 32
                or any(c not in "0123456789abcdef" for c in token)):
            continue
        directory = os.path.join(parent, entry)
        try:
            if (os.path.islink(directory) or not os.path.isdir(directory)
                    or os.stat(directory).st_mtime > cutoff):
                continue
            lock = _stage_lock(directory, reap=True)
        except OSError:
            continue
        if lock is None:
            continue
        try:
            names = _stage_names(base, token)
            published = [os.path.join(parent, name) for name in names]
            _remove_stale_sidecars(published, keep=[])
            if not any(os.path.lexists(p) for p in published):
                _clear_stage(directory, names)
        finally:
            os.close(lock)


def _remove_stale_sidecars(olds, *, keep):
    """Unlink candidates only if no sibling manifest still names them."""
    keep_abs = {os.path.abspath(k) for k in keep}
    candidates = {os.path.abspath(p) for p in olds} - keep_abs
    candidates = {p for p in candidates if os.path.lexists(p)}
    if not candidates:
        return True
    parent = os.path.dirname(next(iter(candidates)))
    try:
        identities = {}
        for candidate in candidates:
            try:
                stat = os.stat(candidate)
            except FileNotFoundError:
                continue
            identities.setdefault((stat.st_dev, stat.st_ino), set()).add(candidate)
        for entry in sorted(os.listdir(parent)):
            path = os.path.join(parent, entry)
            try:
                if not S_ISREG(os.stat(path).st_mode):
                    continue
                # A manifest can have any extension. Probe only ZIPs, so an
                # NPY sidecar is never materialized by np.load during cleanup.
                with open(path, "rb") as handle:
                    zipped = zipfile.is_zipfile(handle)
                if zipped:
                    for name in _payload_names(path):
                        bound = _payload_path(path, name)
                        candidates.discard(bound)
                        try:
                            stat = os.stat(bound)
                        except FileNotFoundError:
                            continue
                        candidates.difference_update(identities.get((stat.st_dev, stat.st_ino), ()))
            except (FileNotFoundError, ValueError, KeyError, IndexError, zipfile.BadZipFile):
                continue
            if not candidates:
                return True
    except OSError:
        return False  # Leave the candidates if a manifest could not be checked.
    removed = True
    for path in sorted(candidates):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            removed = False
    return removed


def _close_mappings(payloads):
    """Release every still-open memory mapping behind ``payloads``."""
    for payload in payloads:
        mapping = getattr(payload, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()


def _open_sidecar(sidecar, raw_dtype, dtype, required, raw, label):
    """Map one cache payload sidecar read-only after checking its header."""
    return _check_sidecar_header(sidecar, raw_dtype, dtype, required, raw, label,
                                 map_payload=True)


def load_ld_blocks(path, *, return_metadata=False, validate="full"):
    """Load LD blocks saved by :func:`save_ld_blocks`.

    Returns contiguous blocks and column-order IDs; metadata is optional. Mmap
    caches return list-like views that own their mappings and must be closed.
    Full validation scans symmetry, range, and diagonal; metadata-only validation
    is restricted to caller-controlled caches. LR8 remains int8 in schema v5+;
    older structurally valid caches remain readable, though the pipeline rejects
    provenance that cannot prove allele/coordinate alignment.
    Low-rank caches without recognized constructor provenance warn that the
    pre-0.9.2 PPCA correction may require rebuilding from the original LD.
    """
    blocks, ids, metadata = _load_ld_blocks(path, validate=validate)
    return (blocks, ids, metadata) if return_metadata else (blocks, ids)


def _read_cache_transforms(path):
    """Read the recorded ridge (None if absent) and spectral shrinkage flag.

    Reads scalar members, not the header: :func:`read_ld_cache_metadata`
    also parses and normalises every variant's ID, alleles and coordinates
    (1.3 s on the 1.44M-variant HapMap3+ cache) that a ridge check never uses.
    """
    with np.load(os.fspath(path), allow_pickle=False) as z:
        return _cache_ridge(z, _cache_schema(z)), "ld_shrunk" in z and _read_flag(z, "ld_shrunk")


def _cache_schema(z):
    return (_read_int_scalar(z, "schema_version", minimum=1)
            if "schema_version" in z else 1)


def _cache_ridge(z, schema):
    if "ld_ridge" not in z:
        if schema >= 3:
            raise ValueError("schema-v3 LD cache is missing ridge provenance")
        return None
    return _validate_ld_ridge(_read_numeric_scalar(z, "ld_ridge"))


def read_ld_cache_metadata(path):
    """Read IDs, provenance and payload headers without reading LD values.

    Block shapes, dtypes, sidecar bindings and lengths are checked.
    ``metadata["has_dense_int8"]`` identifies any dense int8 block, including
    in a mixed cache. Fitting still requires numerical validation by
    :func:`load_ld_blocks` or :func:`prepare_ld_cache`.
    """
    ids, metadata, _stats = _read_ld_cache_headers(path)
    return ids, metadata


def _npy_payload_header(handle, file_size, label):
    """Read a bounded NPY header and verify its declared payload byte count."""
    version = np.lib.format.read_magic(handle)
    # Numeric descriptors are ASCII in all NPY versions; v2/v3 share the
    # four-byte length. Bound that length before NumPy can allocate/read it.
    if version == (1, 0):
        reader = np.lib.format.read_array_header_1_0
    elif version in ((2, 0), (3, 0)):
        reader = np.lib.format.read_array_header_2_0
    else:
        raise ValueError(f"{label} has an unsupported NPY version {version}")
    length_size = 2 if version == (1, 0) else 4
    length = handle.read(length_size)
    if len(length) != length_size:
        raise ValueError(f"{label} has a truncated NPY header")
    header_size = int.from_bytes(length, "little")
    if header_size > 10_000:
        raise ValueError(f"{label} NPY header exceeds the 10000-byte limit")
    header = handle.read(header_size)
    if len(header) != header_size:
        raise ValueError(f"{label} has a truncated NPY header")
    shape, _fortran, dtype = reader(io.BytesIO(length + header))
    if dtype.hasobject:
        raise ValueError(f"{label} must not contain object data")
    nbytes = math.prod(shape) * dtype.itemsize
    if handle.tell() + nbytes != file_size:
        raise ValueError(f"{label} byte size does not match its array header")
    return shape, dtype, nbytes


def _npz_payload_header(z, key, label="LD cache"):
    if key not in z.files:
        raise ValueError(f"{label} is missing payload {key}")
    try:
        member = z.zip.getinfo(key + ".npy")
    except KeyError:
        raise ValueError(f"{label} payload {key} must be an NPY member") from None
    with z.zip.open(member) as handle:
        return _npy_payload_header(handle, member.file_size,
                                   f"{label} payload {key}")


def _check_block_kind(i, kind, schema):
    if kind not in (0, 1, 2, 3) or (schema < 5 and kind == 3):
        raise ValueError(f"LD cache block {i} has unknown kind {kind}")


def _check_embedded_block(i, k, kind, schema, scale, shape, dtype, residual=None):
    """Structural contract of one block stored inside the NPZ (not mmap).

    Shared by the preflight, which passes NPY header geometry without reading
    the payload, and the fitting loader, which passes the arrays it opened, so
    the two accept exactly the same caches. ``kind`` has passed
    :func:`_check_block_kind`; ``residual`` is the ``(shape, dtype)`` of
    ``R{i}_D`` when the schema stores one.
    """
    if kind in (2, 3):
        if (len(shape) != 2 or shape[0] != k or not 1 <= shape[1] <= k
                or not (dtype == np.int8 or np.issubdtype(dtype, np.floating))):
            raise ValueError(f"LD cache block {i} has an invalid low-rank factor")
        if schema >= 5 and ((kind == 3) != (dtype == np.int8)):
            raise ValueError(f"LD cache block {i} low-rank kind disagrees with its dtype")
        if scale <= 0 or (dtype != np.int8 and scale != 1):
            raise ValueError(f"LD cache block {i} has an invalid low-rank scale")
        if residual is not None and (residual[0] != (k,) or residual[1].kind not in "bfiu"):
            raise ValueError(f"LD cache block {i} has an invalid low-rank residual")
        return
    if schema >= 2 and scale != 1:
        raise ValueError(f"LD cache block {i} has a scale but is not low-rank")
    if shape != (k, k):
        raise ValueError(f"LD cache block {i} payload has shape {shape}, expected ({k}, {k})")
    if (kind == 1 and dtype != np.int8) or (kind == 0 and not np.issubdtype(dtype, np.floating)):
        raise ValueError(f"LD cache block {i} kind {kind} disagrees with its dtype {dtype}")


def _check_sidecar_header(path, raw_dtype, dtype, required, raw, label, *, map_payload=False):
    """Validate and optionally map the same open file. Keep its cheap stat identity."""
    try:
        handle = open(path, "rb")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"LD cache metadata expects mmap {label}payload {path!r}, "
            "but it is missing") from None
    with handle:
        signature = _payload_signature(os.fstat(handle.fileno()))
        size = signature[2]
        if raw:
            if size != required * raw_dtype.itemsize:
                raise ValueError(
                    f"LD cache raw mmap {label}payload byte size does not match its layout")
        else:
            shape, observed_dtype, _nbytes = _npy_payload_header(
                handle, size, f"LD cache mmap {label}payload")
            if len(shape) != 1 or observed_dtype != dtype:
                raise ValueError(
                    f"LD cache mmap {label}payload must be a one-dimensional "
                    f"{np.dtype(dtype).name} array")
            if shape != (required,):
                raise ValueError(f"LD cache mmap {label}payload length does not match its layout")
        if not map_payload:
            return path, signature
        mapping = np.memmap(handle, mode="r", dtype=raw_dtype if raw else dtype,
                            offset=handle.tell(), shape=(required,))
        mapping._ldpred3_signature = signature
        return mapping


def _embedded_kinds_scales(z, schema, n):
    if schema >= 2 and ("kinds" not in z or "scales" not in z):
        raise ValueError("modern LD cache is missing block metadata")
    kinds = (_read_integer_vector(z, "kinds", n)
             if "kinds" in z else np.zeros(n, dtype=np.int64))
    scales = (_read_numeric_vector(z, "scales", n)
              if "scales" in z else np.ones(n))
    return kinds, scales


def _record_kind_flags(metadata, kinds, construction):
    """Set the cache kind flags and return the unverified low-rank block mask."""
    uncertain = (np.isin(kinds, (2, 3))
                 & ~np.isin(construction, ("ppca-v1", "identity-v1")))
    metadata["has_dense_int8"] = bool(np.any(kinds == 1))
    metadata["lowrank_construction_verified"] = not bool(np.any(uncertain))
    return uncertain


def _read_ld_cache_headers(path):
    """Validated metadata and resident-payload arithmetic from NPY headers."""
    path = os.fspath(path)
    with np.load(path, allow_pickle=False) as z:
        schema, is_mmap, ids, sizes, metadata, construction = _load_cache_header(z)
        payload = int(ids.nbytes)
        kind_names = {0: "d32", 1: "d8", 2: "lr32", 3: "lr8"}
        present = set()
        max_factor_elements = 0
        signatures = []
        if _LD_SCORES_MEMBER in z:
            score_shape, score_dtype, _score_bytes = _npz_payload_header(z, _LD_SCORES_MEMBER)
            if score_shape != (len(ids),) or score_dtype != np.float64:
                raise ValueError("LD cache ld_scores must be a float64 vector matching its IDs")
            payload += _score_bytes
        if is_mmap:
            (raw, kinds, ranks, _offsets, _scales, _residual_offsets,
             has32, has8, name32, name8, required32, required8) = (
                _load_mmap_layout(z, schema, sizes))
            if has32:
                signatures.append(_check_sidecar_header(
                    _float_payload_path(path, name32),
                    _RAW_FLOAT_DTYPE, np.dtype(np.float32), required32, raw, ""))
            if has8:
                signatures.append(_check_sidecar_header(
                    _payload_path(path, name8), np.dtype(np.int8),
                    np.dtype(np.int8), required8, raw, "int8 "))
            # Pre-v4 low-rank caches acquire float32 residuals at load time.
            payload += required32 * 4 + required8
            if schema < 4:
                payload += sum(int(k) * 4 for k, kind in zip(sizes, kinds) if kind == 2)
            present = {kind_names[int(kind)] for kind in kinds}
            is_factor = kinds >= 2
            max_factor_elements = int((sizes[is_factor] * ranks[is_factor]).max(initial=0))
        else:
            kinds, scales = _embedded_kinds_scales(z, schema, len(sizes))
            for i, (k, kind) in enumerate(zip(sizes, kinds)):
                k, kind = int(k), int(kind)
                lowrank = kind in (2, 3)
                _check_block_kind(i, kind, schema)
                shape, dtype, nbytes = _npz_payload_header(z, f"R{i}_U" if lowrank else f"R{i}")
                residual = (_npz_payload_header(z, f"R{i}_D")[:2]
                            if lowrank and schema >= 4 else None)
                _check_embedded_block(i, k, kind, schema, scales[i], shape, dtype, residual)
                if lowrank:
                    payload += nbytes + k * 4
                    max_factor_elements = max(max_factor_elements, k * shape[1])
                    present.add("lr8" if dtype == np.int8 else "lr32")
                else:
                    payload += nbytes
                    present.add(kind_names[kind])
        _record_kind_flags(metadata, kinds, construction)
        stats = {"sizes": sizes, "payload_bytes": int(payload),
                 "cache_fingerprint": _zip_directory_fingerprint(z.zip),
                 "payload_signatures": tuple(signatures),
                 "kind": next(iter(present)) if len(present) == 1 else "mixed",
                 "has_lr8": "lr8" in present,
                 "shrunk": metadata["shrinkage"] is not None,
                 "max_dense_block": int(sizes[kinds < 2].max(initial=0)),
                 "max_factor_elements": max_factor_elements,
                 "mmap": bool(is_mmap)}
    return ids, metadata, stats


def _load_cache_header(z):
    schema = _cache_schema(z)
    if schema > _CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"LD cache schema {schema} is newer than supported schema "
            f"{_CACHE_SCHEMA_VERSION}")
    if schema >= 2 and "ondisk" not in z:
        raise ValueError("modern LD cache is missing ondisk metadata")
    is_mmap = _read_flag(z, "ondisk") if "ondisk" in z else False
    mmap_only = ("payload_file", "payload_nfloat", "payload_file_i8",
                 "payload_nint8", "offsets", "ranks",
                 "residual_offsets", "payload_raw", "payload_float_dtype")
    if schema >= 2 and not is_mmap and any(key in z for key in mmap_only):
        raise ValueError("non-mmap modern LD cache has contradictory payload metadata")
    ids, sizes = _load_ids_and_sizes(z)
    metadata = _load_cache_metadata(z, ids, schema)
    if "ld_shrink_keep" in z:
        if metadata["shrinkage"] is None:
            raise ValueError("LD cache marks LD unshrunk but contains ld_shrink_keep")
        metadata["shrink_keep"] = _validated_shrink_keep(z, len(sizes))
    if "ld_shrink_keep_inferred" in z and "ld_shrink_keep" not in z:
        raise ValueError("LD cache ld_shrink_keep_inferred requires ld_shrink_keep")
    if metadata["shrinkage"] is not None:
        metadata["shrink_keep_inferred"] = (
            "ld_shrink_keep" not in z or ("ld_shrink_keep_inferred" in z
                                         and _read_flag(z, "ld_shrink_keep_inferred")))
    construction = (np.asarray(z["lowrank_construction"])
                    if "lowrank_construction" in z else np.full(len(sizes), "unknown"))
    if construction.shape != (len(sizes),) or construction.dtype.kind not in "US":
        raise ValueError("LD cache lowrank_construction must be one string per block")
    construction = construction.astype(str)
    metadata["lowrank_construction"] = construction.tolist()
    _check_blocks_within_chromosomes(metadata["chrom"], sizes)
    return schema, is_mmap, ids, sizes, metadata, construction


def _load_mmap_layout(z, schema, sizes):
    """Read and validate sidecar bindings and offsets without mapping payloads."""
    if schema >= 6 and "payload_raw" not in z:
        raise ValueError(
            "schema-v6 mmap cache is missing payload format metadata")
    payload_raw = (_read_flag(z, "payload_raw")
                   if "payload_raw" in z else False)
    kinds = _read_integer_vector(z, "kinds", len(sizes))
    ranks = _read_integer_vector(z, "ranks", len(sizes))
    offsets = _read_integer_vector(z, "offsets", len(sizes))
    if schema < 5 and np.any(kinds == 3):
        raise ValueError("LR8 mmap block kind requires cache schema v5")
    if schema >= 5:
        if "scales" not in z or "residual_offsets" not in z:
            raise ValueError(
                "schema-v5 mmap cache is missing LR8 layout metadata")
        scales = _read_numeric_vector(z, "scales", len(sizes))
        residual_offsets = _read_integer_vector(
            z, "residual_offsets", len(sizes))
    else:
        scales = np.ones(len(sizes), dtype=float)
        residual_offsets = None
    has_f32_blocks = bool(np.any(np.isin(kinds, (0, 2, 3))))
    has_i8_blocks = bool(np.any(np.isin(kinds, (1, 3))))
    if payload_raw and has_f32_blocks:
        if "payload_float_dtype" not in z:
            raise ValueError(
                "schema-v6 raw float payload is missing its wire dtype")
        wire_dtype = _read_string_scalar(z, "payload_float_dtype")
        if wire_dtype != _RAW_FLOAT_DTYPE.str:
            raise ValueError(
                "schema-v6 raw float payload must use little-endian "
                "float32 wire format '<f4'")
        if not np.little_endian:
            raise ValueError(
                "schema-v6 raw float payloads are unsupported on a "
                "big-endian host; use a schema-v5 cache written by "
                "save_ld_blocks(..., mmap=True)")
    payload_name = None
    expected_payload = None
    payload_name_i8 = None
    expected_payload_i8 = None
    if schema >= 2:
        # Each payload binding is required only when a block needs it
        # (an all-int8 cache has no float32 sidecar and vice versa).
        if has_f32_blocks:
            if "payload_file" not in z or "payload_nfloat" not in z:
                raise ValueError(
                    "modern mmap cache is missing its float32 payload binding")
            payload_name = _read_string_scalar(z, "payload_file")
            expected_payload = _read_int_scalar(
                z, "payload_nfloat", minimum=1)
        if has_i8_blocks:
            if "payload_file_i8" not in z or "payload_nint8" not in z:
                raise ValueError(
                    "modern mmap cache is missing its int8 payload binding")
            payload_name_i8 = _read_string_scalar(z, "payload_file_i8")
            expected_payload_i8 = _read_int_scalar(
                z, "payload_nint8", minimum=1)
    required32, required8 = _validate_mmap_layout(
        sizes, kinds, ranks, offsets, residuals=(schema >= 4),
        scales=scales, residual_offsets=residual_offsets)
    if expected_payload is not None and expected_payload != required32:
        raise ValueError("LD cache payload_nfloat does not match its block layout")
    if expected_payload_i8 is not None and expected_payload_i8 != required8:
        raise ValueError("LD cache payload_nint8 does not match its block layout")
    return (payload_raw, kinds, ranks, offsets, scales, residual_offsets,
            has_f32_blocks, has_i8_blocks, payload_name, payload_name_i8,
            required32, required8)


def _load_ld_blocks(path, *, validate="full"):
    """Load one generation, recording its stored scores for a prepared handle."""
    path = os.fspath(path)
    if validate not in ("full", "metadata"):
        raise ValueError("validate must be 'full' or 'metadata'")
    with np.load(path, allow_pickle=False) as z:
        schema, is_mmap, ids, sizes, metadata, construction = _load_cache_header(z)
        stored_scores = _read_stored_ld_scores(z, len(ids))
        sink = _STORED_LD_SCORES_SINK.get()
        if sink is not None:
            sink.append((stored_scores, _zip_directory_fingerprint(z.zip)))
        if is_mmap:
            (payload_raw, kinds, ranks, offsets, scales, residual_offsets,
             has_f32_blocks, has_i8_blocks, payload_name, payload_name_i8,
             required32, required8) = _load_mmap_layout(z, schema, sizes)
        else:
            kinds, scales = _embedded_kinds_scales(z, schema, len(sizes))
            blocks, start = [], 0
            for i, k in enumerate(sizes):
                k, kind = int(k), int(kinds[i])
                lowrank = kind in (2, 3)
                _check_block_kind(i, kind, schema)
                R = _require_payload(z, f"R{i}_U" if lowrank else f"R{i}")
                residual = (_require_payload(z, f"R{i}_D")
                            if lowrank and schema >= 4 else None)
                _check_embedded_block(
                    i, k, kind, schema, scales[i], R.shape, R.dtype,
                    None if residual is None else (residual.shape, residual.dtype))
                if lowrank:
                    with trusted_payload():
                        R = LowRankLD(R, k, scale=float(scales[i]),
                                      residual_diag=residual, construction=str(construction[i]))
                # Construction runs under ``trusted_payload`` to avoid one
                # implicit scan followed by this explicit cache-boundary scan.
                # Non-mmap payloads are resident already, so always validate
                # their complete numerical contract once.
                _validate_correlation_payload(R, k, i)
                blocks.append((R, np.arange(start, start + k)))
                start += k
    uncertain_construction = _record_kind_flags(metadata, kinds, construction)
    if np.any(uncertain_construction):
        warnings.warn(
            f"LD cache {path!r} has {np.count_nonzero(uncertain_construction)} low-rank "
            "blocks without recognized constructor provenance. Factors built before "
            "the 0.9.2 PPCA correction need rebuilding from source LD; loading or "
            "resaving does not repair them. Allele/coordinate provenance does not "
            "verify the factor construction.", RuntimeWarning, stacklevel=3)
    if not is_mmap:
        return blocks, ids, metadata

    payload32 = payload8 = None
    blocks = []
    try:
        if has_f32_blocks:
            payload32 = _open_sidecar(
                _float_payload_path(path, payload_name),
                _RAW_FLOAT_DTYPE, np.float32, required32, payload_raw, "")
        if has_i8_blocks:
            payload8 = _open_sidecar(
                _payload_path(path, payload_name_i8), np.dtype(np.int8),
                np.int8, required8, payload_raw, "int8 ")
        start = 0
        for i, k in enumerate(sizes):
            k, off = int(k), int(offsets[i])
            kind = int(kinds[i])
            if kind == 2:
                rank = int(ranks[i])
                factor_stop = off + k * rank
                residual = (payload32[factor_stop:factor_stop + k]
                            if schema >= 4 else None)
                with trusted_payload():
                    R = LowRankLD(
                        payload32[off:factor_stop].reshape(k, rank), k,
                        residual_diag=residual, construction=str(construction[i]))
            elif kind == 3:
                rank = int(ranks[i])
                factor_stop = off + k * rank
                residual_off = int(residual_offsets[i])
                with trusted_payload():
                    # Full validation below scans once; construction must not
                    # scan the same cold factor a second time.
                    R = LowRankLD(
                        payload8[off:factor_stop].reshape(k, rank), k,
                        scale=float(scales[i]),
                        residual_diag=payload32[
                            residual_off:residual_off + k],
                        construction=str(construction[i]))
            elif kind == 1:
                R = payload8[off:off + k * k].reshape(k, k)
            else:
                R = payload32[off:off + k * k].reshape(k, k)
            # The explicit metadata-only mode is reserved for a cache the
            # caller just produced and controls.
            if validate == "full":
                _prefetch_mapped(*((R.U, R.residual_diag)
                                   if isinstance(R, LowRankLD) else (R,)))
                _validate_correlation_payload(R, k, i)
                if kind in (0, 1):
                    # Fits and LD scores then skip their own dense rescan
                    # (_validate_ld_shape) of this read-only view.
                    _record_valid_mapped_view(R)
                elif kind == 3:
                    _record_valid_mapped_lr8(R)
            blocks.append((R, np.arange(start, start + k)))
            start += k
    except BaseException:
        # A mixed cache may fail after its first sidecar is already mapped.
        # Release every mapping acquired in this call before propagating the
        # error; otherwise Windows keeps the sidecar locked until traceback GC.
        blocks.clear()
        R = None
        _close_mappings((payload32, payload8))
        raise
    blocks = _MMapBlocks(
        blocks, [p for p in (payload32, payload8) if p is not None])
    return blocks, ids, metadata


def _require_payload(z, key):
    if key not in z:
        raise ValueError(f"LD cache is missing payload {key}")
    return np.asarray(z[key])


def _require_key(z, key):
    if key not in z:
        raise ValueError(f"LD cache is missing required metadata {key!r}")
    return np.asarray(z[key])


def _read_string_scalar(z, key):
    arr = _require_key(z, key)
    if arr.size != 1:
        raise ValueError(f"LD cache metadata {key!r} must be a scalar")
    return str(arr.ravel()[0])


def _read_numeric_scalar(z, key):
    arr = _require_key(z, key)
    if (arr.size != 1
            or not (np.issubdtype(arr.dtype, np.integer)
                    or np.issubdtype(arr.dtype, np.floating))
            or np.issubdtype(arr.dtype, np.bool_)):
        raise ValueError(f"LD cache metadata {key!r} must be a numeric scalar")
    value = float(arr.ravel()[0])
    if not np.isfinite(value):
        raise ValueError(f"LD cache metadata {key!r} must be finite")
    return value


def _read_int_scalar(z, key, *, minimum=None):
    arr = _require_key(z, key)
    value = _read_numeric_scalar(z, key)
    if (np.issubdtype(arr.dtype, np.bool_) or value != np.floor(value)
            or (minimum is not None and value < minimum)):
        suffix = f" >= {minimum}" if minimum is not None else ""
        raise ValueError(f"LD cache metadata {key!r} must be an integer{suffix}")
    return int(value)


def _read_flag(z, key):
    value = _read_int_scalar(z, key)
    if value not in (0, 1):
        raise ValueError(f"LD cache metadata {key!r} must be 0 or 1")
    return bool(value)


def _read_integer_vector(z, key, n):
    arr = _require_key(z, key)
    if (arr.ndim != 1 or len(arr) != n
            or not np.issubdtype(arr.dtype, np.integer)
            or np.issubdtype(arr.dtype, np.bool_)):
        raise ValueError(
            f"LD cache metadata {key!r} must be an integer vector of length {n}")
    return arr.astype(np.int64, copy=False)


def _read_numeric_vector(z, key, n):
    arr = _require_key(z, key)
    if (arr.ndim != 1 or len(arr) != n
            or not (np.issubdtype(arr.dtype, np.integer)
                    or np.issubdtype(arr.dtype, np.floating))
            or np.issubdtype(arr.dtype, np.bool_)):
        raise ValueError(
            f"LD cache metadata {key!r} must be a numeric vector of length {n}")
    values = arr.astype(float, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"LD cache metadata {key!r} must contain finite values")
    return values


def _load_ids_and_sizes(z):
    raw_ids = _require_key(z, "ids")
    if raw_ids.ndim != 1:
        raise ValueError("LD cache ids must be one-dimensional")
    ids = raw_ids.astype(str, copy=False)
    # NumPy can return a reshaped view of the private, one-dimensional ZIP
    # member. Hand its owner to prepared caches: freezing only a view leaves
    # a writable base and prevents reuse of the harmonization index.
    if not ids.flags.owndata:
        owner = ids.base
        if (isinstance(owner, np.ndarray) and owner.flags.owndata
                and owner.shape == ids.shape and owner.dtype == ids.dtype
                and owner.flags.c_contiguous and ids.flags.c_contiguous):
            ids = owner
        else:
            ids = ids.copy()
    raw_sizes = _require_key(z, "sizes")
    if raw_sizes.ndim != 1:
        raise ValueError("LD cache sizes must be one-dimensional")
    sizes = _read_integer_vector(z, "sizes", len(raw_sizes))
    if len(sizes) == 0 or np.any(sizes <= 0):
        raise ValueError("LD cache block sizes must be positive")
    if sum(int(k) for k in sizes) != len(ids):
        raise ValueError("LD cache block sizes do not tile its variant IDs")
    return ids, sizes


def _load_cache_metadata(z, ids, schema):
    n = len(ids)
    if schema >= 2:
        if "provenance_complete" not in z or "ld_shrunk" not in z:
            raise ValueError(
                "modern LD cache is missing provenance/transform metadata")
        provenance_complete = _read_flag(z, "provenance_complete")
        shrinkage_recorded = True
    else:
        provenance_complete = False
        shrinkage_recorded = "ld_shrunk" in z

    ridge = _cache_ridge(z, schema)
    ridge_recorded = ridge is not None

    reference_af = None
    if "reference_af" in z:
        reference_af = _read_numeric_vector(z, "reference_af", n)
        if np.any((reference_af < 0.0) | (reference_af > 1.0)):
            raise ValueError("LD cache reference_af must be in [0, 1]")
    n_ref = None
    if "n_ref" in z:
        n_ref = _read_int_scalar(z, "n_ref", minimum=1)
    arrays = {}
    if "counted_allele" in z:
        arrays["counted_allele"] = _normalize_alleles(
            z["counted_allele"], "counted_allele", n)
    if "other_allele" in z:
        arrays["other_allele"] = _normalize_alleles(
            z["other_allele"], "other_allele", n)
    if ("counted_allele" in arrays and "other_allele" in arrays
            and np.any(arrays["counted_allele"] == arrays["other_allele"])):
        raise ValueError("LD cache counted and other alleles must differ")
    if "chrom" in z:
        arrays["chrom"] = _normalize_chrom(z["chrom"], n)
    if "pos" in z:
        arrays["pos"] = _normalize_pos(z["pos"], n)
    required = ("counted_allele", "other_allele", "chrom", "pos")
    if provenance_complete:
        missing = [key for key in required if key not in arrays]
        if reference_af is None:
            missing.append("reference_af")
        if n_ref is None:
            missing.append("n_ref")
        if missing:
            raise ValueError(
                "LD cache claims complete provenance but is missing: "
                + ", ".join(missing))

    shrinkage = None
    is_shrunk = "ld_shrunk" in z and _read_flag(z, "ld_shrunk")
    shrink_keys = ("ld_shrink_max", "ld_shrink_intensity",
                   "ld_shrink_min_block")
    if schema >= 2 and not is_shrunk and any(key in z for key in shrink_keys):
        raise ValueError(
            "LD cache marks LD unshrunk but contains shrinkage parameters")
    if is_shrunk:
        for key in shrink_keys:
            if key not in z:
                raise ValueError(
                    "LD cache marks LD as shrunk but is missing shrinkage parameters")
        max_shrink, intensity, min_block = _validate_shrinkage_params(
            _read_numeric_scalar(z, "ld_shrink_max"),
            _read_numeric_scalar(z, "ld_shrink_intensity"),
            _read_int_scalar(z, "ld_shrink_min_block", minimum=1))
        shrinkage = {"max_shrink": max_shrink, "intensity": intensity,
                     "min_block": min_block}
    return {
        "schema_version": schema,
        "provenance_complete": provenance_complete,
        "reference_af": reference_af,
        "n_ref": n_ref,
        "shrinkage": shrinkage,
        "shrinkage_recorded": shrinkage_recorded,
        "ridge": ridge,
        "ridge_recorded": ridge_recorded,
        "counted_allele": arrays.get("counted_allele"),
        "other_allele": arrays.get("other_allele"),
        "chrom": arrays.get("chrom"),
        "pos": arrays.get("pos"),
    }


def _validate_mmap_layout(sizes, kinds, ranks, offsets, *, residuals=False,
                          scales=None, residual_offsets=None):
    """Check a mmap block layout; return its ``(float32, int8)`` payload lengths."""
    expected32 = expected8 = 0
    for i, (k, kind, rank, offset) in enumerate(zip(sizes, kinds, ranks, offsets)):
        k, kind, rank, offset = int(k), int(kind), int(rank), int(offset)
        scale = 1.0 if scales is None else float(scales[i])
        residual_offset = (-1 if residual_offsets is None
                           else int(residual_offsets[i]))
        if kind not in (0, 1, 2, 3):
            raise ValueError(f"mmap LD cache block {i} has unsupported kind {kind}")
        if kind != 3 and residual_offset != -1:
            raise ValueError(
                f"mmap LD cache block {i} has an unexpected residual offset")
        if kind == 1:
            # int8 dense blocks carry their own payload offset sequence.
            if offset != expected8:
                raise ValueError(
                    f"mmap LD cache block {i} int8 offset {offset} does not match {expected8}")
            if rank != 0:
                raise ValueError(f"mmap dense int8 LD cache block {i} must have rank 0")
            if scale != 1.0:
                raise ValueError(f"mmap dense int8 LD cache block {i} must have scale 1")
            expected8 += k * k
            continue
        if kind == 3:
            if not residuals or residual_offsets is None:
                raise ValueError(
                    f"mmap LR8 LD cache block {i} is missing its residual layout")
            if offset != expected8:
                raise ValueError(
                    f"mmap LR8 LD cache block {i} int8 offset {offset} "
                    f"does not match {expected8}")
            if residual_offset != expected32:
                raise ValueError(
                    f"mmap LR8 LD cache block {i} residual offset "
                    f"{residual_offset} does not match {expected32}")
            if rank < 1 or rank > k:
                raise ValueError(f"mmap LD cache block {i} has invalid rank {rank}")
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"mmap LR8 LD cache block {i} has invalid scale")
            expected8 += k * rank
            expected32 += k
            continue
        if offset != expected32:
            raise ValueError(
                f"mmap LD cache block {i} offset {offset} does not match {expected32}")
        if kind == 2:
            if rank < 1 or rank > k:
                raise ValueError(f"mmap LD cache block {i} has invalid rank {rank}")
            if scale != 1.0:
                raise ValueError(f"mmap float low-rank LD cache block {i} must have scale 1")
            expected32 += k * rank + (k if residuals else 0)
        else:
            if rank != 0:
                raise ValueError(f"mmap dense LD cache block {i} must have rank 0")
            if scale != 1.0:
                raise ValueError(f"mmap dense LD cache block {i} must have scale 1")
            expected32 += k * k
    return expected32, expected8


def _verify_genomic_order(chrom, pos, ids=None, *, label="panel"):
    """Raise ``ValueError`` naming the first variant out of genomic order.

    Blocks are cut in file order (:func:`_block_bounds`), so interleaved
    chromosomes or decreasing positions give plausible-looking LD between
    unrelated variants. Required: chromosomes grouped (labels in any order),
    positions non-decreasing within each (ties allowed). ``ids`` only
    sharpens the message.
    """
    chrom = np.asarray(chrom)
    pos = np.asarray(pos)
    n = chrom.shape[0]
    if n < 2:
        return
    change = chrom[1:] != chrom[:-1]
    if 1 + int(np.count_nonzero(change)) > len({str(c) for c in chrom.tolist()}):
        # More block-cutting runs than distinct labels: some chromosome
        # reappears after another one ended its run.
        seen = {str(chrom[0])}
        for i in np.flatnonzero(change):
            name = str(chrom[i + 1])
            if name in seen:
                which = f" ({ids[i + 1]!r})" if ids is not None else ""
                raise ValueError(
                    f"{label} variants are not in genomic order: chromosome "
                    f"{name!r} reappears at variant {i + 1} of {n}{which}; "
                    "variants must be grouped by chromosome with "
                    "non-decreasing positions within each (PLINK --make-bed "
                    "order). LD blocks are cut in file order, so an unsorted "
                    "panel silently degrades the fit.")
            seen.add(name)
    backward = np.flatnonzero((pos[1:] < pos[:-1]) & ~change)
    if backward.size:
        i = int(backward[0]) + 1
        which = f" ({ids[i]!r})" if ids is not None else ""
        raise ValueError(
            f"{label} variants are not in genomic order: variant {i} of "
            f"{n}{which} has position {int(pos[i])} after position "
            f"{int(pos[i - 1])} on chromosome {str(chrom[i])!r}; positions "
            "must be non-decreasing within each chromosome (PLINK "
            "--make-bed order). LD blocks are cut in file order, so an "
            "unsorted panel silently degrades the fit.")


def _check_blocks_within_chromosomes(chrom, sizes, *, label="LD cache"):
    """Raise ``ValueError`` if a block of ``sizes`` holds two chromosome labels.

    Every builder cuts blocks per chromosome, and the model has no LD between
    chromosomes: a spanning block would give one chromosome's variants weight
    from another's signal (and :mod:`ldpred3.chromh2` refuses it). ``chrom``
    of ``None`` (no recorded coordinates) is not checked.
    """
    if chrom is None:
        return
    chrom = np.asarray(chrom)
    sizes = np.asarray(sizes, dtype=np.int64)
    if chrom.shape[0] < 2:
        return
    change = np.flatnonzero(chrom[1:] != chrom[:-1]) + 1
    if change.size == 0:
        return
    starts = np.cumsum(sizes) - sizes
    inside = change[~np.isin(change, starts)]
    if inside.size:
        i = int(inside[0])
        block = int(np.searchsorted(starts, i, side="right")) - 1
        raise ValueError(
            f"{label} block {block} spans chromosomes {str(chrom[i - 1])!r} "
            f"and {str(chrom[i])!r} (variants {int(starts[block])}.."
            f"{int(starts[block] + sizes[block]) - 1}); LD blocks must be "
            "chromosome-local. Rebuild the reference with blocks cut at "
            "chromosome boundaries.")


def _block_bounds(chrom, block_size):
    """Yield (start, stop) column ranges of <= block_size, split by chromosome."""
    n = len(chrom)
    start = 0
    while start < n:
        c = chrom[start]
        stop = start
        while stop < n and chrom[stop] == c and (stop - start) < block_size:
            stop += 1
        if stop == start:
            # A NaN label never equals itself; the loop would yield empty
            # ranges forever.
            raise ValueError(
                f"chrom[{start}] = {c!r} does not compare equal to itself; "
                "chromosome labels must be usable as block keys "
                "(no NaN / non-comparable values)")
        yield start, stop
        start = stop


# Leave half of the cgroup/Slurm allocation for the resident input, completed
# cache blocks, Python, and the OS page cache. Zero is an explicit expert
# override, matching the DENTIST and predictive-r2 guards.
_LD_BUILD_MEMORY_FRACTION = 0.5
# Pooled builds may run this many blocks per worker ahead of the oldest
# unfinished one, so a wide block does not idle the others.
_BUILD_REORDER_BLOCKS_PER_WORKER = 4
_COUNT_TILE_WIDTH = 128
_DENSE_GRAM_WIDTH = 256
_DENSE_GRAM_ROWS = 512


def _dense_ld_build_peak_bytes(n_ref, k, quantize, *, identity=False,
                               dense_tile_bytes=None):
    """Peak new workspace (bytes) for one dense LD block's known dense stages.

    Standardisation holds float32 Z and up to two boolean missing-call masks;
    the Gram stage holds Z, R, and bounded double-precision tiles; count-based
    construction holds two normalization tiles; D8 finalisation reuses R but
    adds the int8 output. The input panel is covered by the remaining memory
    fraction, not counted here. ``identity`` (``ridge == 1``) skips panel
    work. Low-rank eigensolves and sketches are not estimated; this guards a
    dense Gram, including the fallback from a rejected factor.
    """
    n_ref, k = int(n_ref), int(k)
    if quantize and dense_tile_bytes is not None:
        if identity:
            return k * k
        tile = min(int(dense_tile_bytes), 4 * k * k)
        return max(6 * n_ref * k, 4 * n_ref * k + k * k + tile)
    finish = (5 if quantize else 4) * k * k
    if identity:
        return finish
    standardize = 6 * n_ref * k
    width = min(k, _DENSE_GRAM_WIDTH)
    rows = min(n_ref, _DENSE_GRAM_ROWS)
    products = 1 if n_ref <= rows else 2
    gram = (4 * n_ref * k + 4 * k * k
            + 8 * rows * min(k, 2 * width) + 8 * products * width * width)
    count_width = min(k, _COUNT_TILE_WIDTH)
    count_normalization = 4 * k * k + 16 * count_width * count_width + 32 * k
    return max(standardize, gram, count_normalization, finish)


def _built_block_nbytes(future):
    """Payload bytes a finished block build holds until yielded; 0 if it failed."""
    if future.exception() is not None:
        return 0
    payload = future.result()[0]
    if isinstance(payload, LowRankLD):
        return int(payload.U.nbytes + payload.residual_diag.nbytes)
    return int(payload.nbytes)


def _dense_ld_build_worker_budget(n_ref, k_max, ncores, quantize, *,
                                  identity=False, resident_bytes=0,
                                  dense_tile_bytes=None):
    """Return a safe dense-stage worker count or refuse one unsafe block."""
    from ._memory_guard import GIB, capped_workers, env_fraction

    per_block = _dense_ld_build_peak_bytes(
        n_ref, k_max, quantize, identity=identity,
        dense_tile_bytes=dense_tile_bytes)
    resident_bytes = max(0, int(resident_bytes))
    return capped_workers(
        per_block, int(ncores),
        fraction=env_fraction("LDPRED3_LD_BUILD_MEMORY_FRACTION",
                              _LD_BUILD_MEMORY_FRACTION),
        label=f"dense LD-build peak for {int(ncores)} concurrent block(s) "
              f"of up to {int(k_max)} variants",
        resident_bytes=resident_bytes,
        too_large=lambda reason: (
            f"{reason}; after {resident_bytes / GIB:.2f} GiB of retained dense "
            f"output, one block of {int(k_max)} variants needs about "
            f"{per_block / GIB:.2f} GiB of new dense workspace. Use smaller "
            f"blocks or low-rank LD (--ld-lowrank; "
            f"run_ldpred3_prs: ld_lowrank=True; compute_ld_blocks: "
            f"lowrank=True). "
            f"Setting LDPRED3_LD_BUILD_MEMORY_FRACTION=0 overrides the guard "
            f"and may swap or be killed."))


@_jit_nogil
def _hardcall_prep_kernel(raw, X, sums):
    """Widen 0/1/2 calls into float32 ``X`` and exact integer column sums.

    One pass replaces the min, max, float32 cast and column sum of the NumPy
    route. The sums are int64, so their float64 values equal that route's
    exact float32-to-float64 sums. Returns ``False`` after the first row
    holding a value outside 0..2; ``X`` and ``sums`` are then incomplete.
    """
    n, k = raw.shape
    acc = np.zeros(k, dtype=np.int64)
    for i in range(n):
        # An unsigned view of the widened call puts negatives above 2 too.
        worst = np.uint64(0)
        for j in range(k):
            v = np.int64(raw[i, j])
            worst = max(worst, np.uint64(v))
            acc[j] += v
            X[i, j] = np.float32(v)
        if worst > np.uint64(2):
            return False
    for j in range(k):
        sums[j] = np.float64(acc[j])
    return True


@_jit_nogil
def _hardcall_entry(c, si, sj, inv_i, inv_j, n, shrink):
    """One off-diagonal correlation, in the NumPy tile route's exact order.

    ``(count - s_i s_j / n) * (inv_i inv_j)`` in double precision, stored
    float32, clipped to ``[-1, 1]``, then the float32 ridge multiply (``1``
    without a ridge, an exact identity). Also returns whether it was finite
    before clipping hid a NaN from the D8 well-formedness check. Swapping
    ``i`` and ``j`` gives the same bits: counts are exact integers and IEEE
    products commute.
    """
    r = np.float32((np.float64(c) - (si * sj) / n) * (inv_i * inv_j))
    ok = r == r
    r = np.float32(1.0) if r > np.float32(1.0) else r
    r = np.float32(-1.0) if r < np.float32(-1.0) else r
    return r * shrink, ok


@_jit_nogil
def _hardcall_d32_kernel(C, sums, inv_sd, n, shrink):
    """Standardise exact counts ``C`` in place into symmetric unit-diagonal R.

    Each row reads only its own counts, and both triangles are computed
    rather than mirrored: contiguous rows vectorise, which beats halving the
    division count with a strided transpose. Returns ``False`` on a NaN.
    """
    k = C.shape[0]
    finite = True
    for i in range(k):
        si, inv_i = sums[i], inv_sd[i]
        row = C[i]
        for j in range(k):
            r, ok = _hardcall_entry(row[j], si, sums[j], inv_i, inv_sd[j], n,
                                    shrink)
            finite &= ok
            row[j] = r
        row[i] = np.float32(1.0)
    return finite


@_jit_nogil
def _hardcall_d8_kernel(C, sums, inv_sd, n, shrink, out):
    """Standardise exact counts ``C`` straight into symmetric D8 codes.

    Each code is ``rint(127 r)`` of the float32 ``r`` the D32 kernel stores,
    after the clip :func:`_quantize_dense` repeats; the diagonal is 127.
    Returns ``False`` on a NaN.
    """
    k = C.shape[0]
    finite = True
    for i in range(k):
        si, inv_i = sums[i], inv_sd[i]
        row, codes = C[i], out[i]
        for j in range(k):
            r, ok = _hardcall_entry(row[j], si, sums[j], inv_i, inv_sd[j], n,
                                    shrink)
            finite &= ok
            r = np.float32(1.0) if r > np.float32(1.0) else r
            r = np.float32(-1.0) if r < np.float32(-1.0) else r
            codes[j] = np.int8(np.rint(r * np.float32(_Q8)))
        codes[i] = np.int8(_Q8)
    return finite


# Compiled kernels only (the _numba module docstring explains the check).
_HARDCALL_FUSED = HAVE_NUMBA and getattr(
    _hardcall_d8_kernel, "targetoptions", {}).get("nogil") is True


def _hardcall_ld(raw, *, ridge=0.0, quantize=False):
    """Fused exact hard-call LD: ``(payload, finite)``, or ``None``.

    Covers the same panels as :func:`_hardcall_correlation` and returns what
    its result becomes after ``compute_ld_blocks`` clips it, resets the
    diagonal, applies ``ridge`` and (with ``quantize``) rounds it to D8 --
    bit for bit, in about half the time, and releasing the GIL outside the
    Gram product. ``finite`` is ``False`` when an entry was NaN, where the D8
    route would refuse the block. Requires compiled Numba kernels and a
    native-byte-order ``raw``, which Numba cannot type otherwise.
    """
    n, k = raw.shape
    if raw.dtype.kind not in "iu" or not 0 < n <= 2**22:
        return None
    X = np.empty((n, k), dtype=np.float32)
    sums = np.empty(k, dtype=np.float64)
    # A column slice of an in-memory panel has runtime strides the kernel
    # cannot vectorise over. Copying int8/int16 calls is cheaper and keeps
    # this stage within the 6nk bytes the preflight budgets (X is 4nk);
    # wider calls are read in place, which measured no slower than a copy.
    src = np.ascontiguousarray(raw) if raw.itemsize <= 2 else raw
    if not _hardcall_prep_kernel(src, X, sums):
        return None
    del src
    C = X.T @ X
    del X
    ss = C.diagonal().astype(np.float64) - sums * sums / n
    inv_sd = np.zeros(k)
    np.divide(1.0, np.sqrt(np.maximum(ss, 0.0)), out=inv_sd, where=ss > 0)
    # Multiplying by float32 one is exact, so the unridged block needs no branch.
    shrink = np.float32(1.0 - ridge) if ridge > 0 else np.float32(1.0)
    if quantize:
        out = np.empty((k, k), dtype=np.int8)
        finite = _hardcall_d8_kernel(C, sums, inv_sd, float(n), shrink, out)
        return out, bool(finite)
    finite = _hardcall_d32_kernel(C, sums, inv_sd, float(n), shrink)
    return C, bool(finite)


def _hardcall_correlation(raw):
    """Exact count products in float32; centre and scale in double tiles.

    Complete 0/1/2 calls give integer cross-products at most 4*n. Up to
    n=2**22 these and every partial sum are exactly representable in float32.
    Multiplying counts before standardization therefore avoids accumulation
    error without double panel copies. Missing/fractional calls and larger
    panels use the general double-accumulation route.
    """
    n, k = raw.shape
    if (raw.dtype.kind not in "iu" or not 0 < n <= 2**22
            or raw.min() < 0 or raw.max() > 2):
        return None
    X = raw.astype(np.float32)
    sums = np.sum(X, axis=0, dtype=np.float64)
    result = X.T @ X
    del X
    ss = result.diagonal().astype(np.float64) - sums * sums / n
    inv_sd = np.zeros(k)
    np.divide(1.0, np.sqrt(np.maximum(ss, 0.0)), out=inv_sd, where=ss > 0)
    width = _COUNT_TILE_WIDTH
    for first in range(0, k, width):
        last = min(k, first + width)
        for start in range(first, k, width):
            stop = min(k, start + width)
            tile = result[first:last, start:stop].astype(np.float64)
            outer = np.multiply.outer(sums[first:last], sums[start:stop])
            outer /= n
            tile -= outer
            np.multiply.outer(inv_sd[first:last], inv_sd[start:stop], out=outer)
            tile *= outer
            result[first:last, start:stop] = tile
            if start != first:
                result[start:stop, first:last] = result[first:last, start:stop].T
            del tile, outer
    return result


def _dense_correlation(Z):
    """Float32 storage, double accumulation, bounded panel-copy workspace.

    Single-precision Gram accumulation can turn nearly null LD directions
    negative. Compute one triangle in double precision and cast only after
    division. Tiling both individuals and variants keeps copies in cache and
    bounds scratch space independently of reference-panel size: two 512-by-256
    double panels plus two 256-square products, at most 3 MiB.
    """
    n, k = Z.shape
    width = _DENSE_GRAM_WIDTH
    result = np.empty((k, k), dtype=np.float32)
    for first in range(0, k, width):
        last = min(k, first + width)
        for start in range(first, k, width):
            stop = min(k, start + width)
            tile = None
            for row in range(0, n, _DENSE_GRAM_ROWS):
                end = min(n, row + _DENSE_GRAM_ROWS)
                left = Z[row:end, first:last].astype(np.float64)
                right = (left if start == first
                         else Z[row:end, start:stop].astype(np.float64))
                product = left.T @ right
                if tile is None:
                    tile = product
                else:
                    tile += product
                del left, right, product
            tile /= n
            result[first:last, start:stop] = tile
            if start != first:
                result[start:stop, first:last] = result[first:last, start:stop].T
            del tile
    return result


def _dense_gram_tile(Z, first, last, left, right):
    """Multiply directly into one owned float32 correlation tile."""
    tile = np.empty((last - first, right - left), dtype=np.float32)
    np.matmul(Z[:, first:last].T, Z[:, left:right], out=tile)
    return tile


def _dense_int8_tiled(Z, ridge, tile_bytes):
    """Build full D8 while bounding its float32 Gram workspace.

    Only the upper tiles are computed; the lower triangle mirrors them, as
    in the untiled correlation build. Opposite Gram entries need not round
    alike (a BLAS may reduce ``A.T @ B`` and ``B.T @ A`` in different
    orders, so a boundary entry can differ by one code), and mirroring
    keeps the payload symmetric by construction instead of refusing most
    wide blocks over that one code.
    """
    k = Z.shape[1]
    width = max(1, min(k, math.isqrt(int(tile_bytes) // 4)))
    output = np.empty((k, k), dtype=np.int8)
    for first in range(0, k, width):
        last = min(k, first + width)
        for left in range(first, k, width):
            right = min(k, left + width)
            tile = _dense_gram_tile(Z, first, last, left, right)
            # Scalar reductions avoid allocating a tile-sized finiteness mask.
            if not (np.isfinite(tile.min()) and np.isfinite(tile.max())):
                raise ValueError("D8 tiled construction received non-finite LD")
            tile /= Z.shape[0]
            np.clip(tile, -1.0, 1.0, out=tile)
            if first == left:
                np.fill_diagonal(tile, 1.0)
            if ridge > 0:
                tile *= np.float32(1.0 - ridge)
                if first == left:
                    np.fill_diagonal(tile, 1.0)
            np.clip(tile, -1.0, 1.0, out=tile)
            tile *= 127.0
            np.rint(tile, out=tile)
            # Assignment casts into the final payload without an int8 tile copy.
            output[first:last, left:right] = tile
            if left != first:
                output[left:right, first:last] = tile.T
            del tile
            if left == first:
                # One GEMM need not return a symmetric diagonal tile either;
                # mirror its strict upper triangle in place, row by row, so
                # no second tile of workspace appears.
                block = output[first:last, first:last]
                for row in range(1, block.shape[0]):
                    block[row, :row] = block[:row, row]
                del block
    return output


def compute_ld_blocks(dosage, *, chrom=None, block_size=500, ridge=0.0,
                      lowrank=False, lowrank_variance=0.99, lowrank_max_rank=None,
                      lowrank_min_size=0, lowrank_method=None, quantize=False,
                      lowrank_seed=0, ncores=1, dense_tile_bytes=None,
                      execution_log=None, _iterator=False, _quantize_factors=False):
    """Estimate per-block LD correlation matrices from a genotype panel.

    Storage and solver policy: docs/ld-construction.md.

    Parameters
    ----------
    dosage : array_like, shape (n_ref, n_variants)
        Reference dosages in [0, 2], variants in genomic order. NaN and
        negative finite values denote missing calls.
    chrom : array_like, optional
        Per-variant chromosome labels; blocks never straddle a label change.
    block_size : int, default 500
        Maximum variants per block.
    ridge : float, default 0.0
        Apply ``R <- (1-ridge)R + ridge I``.
    lowrank : bool, default False
        Store top eigenmodes plus a diagonal residual.
    lowrank_variance : float, default 0.99
        Fraction of the unridged spectrum to keep (low-rank only).
    lowrank_max_rank : int or None
        Hard cap on kept rank per block.
    lowrank_min_size : int, default 0
        Blocks below this size stay dense; at or above it a factor is kept
        only when genuinely smaller. ``0`` forces low-rank on every block
        (test use; warns when a factor costs more than dense).
    quantize : bool, default False
        Store dense ``round(127R)`` as D8 and factors as LR8.
    lowrank_method : {None, "randomized", "auto", "exact"}, default None
        Factorisation route. None means exact, the deterministic default (its
        crossover with Halko is not yet measured, docs/roadmap.md);
        ``randomized`` is Halko on the panel; ``auto``
        mixes exact and Halko by size.
    lowrank_seed : int, default 0
        Sketch seed.
    ncores : int, default 1
        Block threads when BLAS is safely pinned.
    execution_log : dict, optional
        Filled with resolved worker counts and any limiting constraint.
    dense_tile_bytes : int or None, default None
        Aggregate byte budget for float32 Gram tiles (D8 builds only; not a
        total-memory limit). None takes the untiled path.

    Returns
    -------
    blocks : list of (R, idx)
        ``R`` is D32, D8, or ``LowRankLD``; ``idx`` are the covered columns.
    """
    # With spectral shrinkage, only the factors can stay compact. Dense
    # fallback, its size comparison and its memory guards must all use D32.
    quantize_factors = quantize or _quantize_factors
    ridge = _validate_ld_ridge(ridge)
    ncores = _integer_at_least("ncores", ncores, 1)
    if dense_tile_bytes is not None:
        dense_tile_bytes = _integer_at_least(
            "dense_tile_bytes", dense_tile_bytes, 4)
        if not quantize:
            raise ValueError("dense_tile_bytes requires quantize=True")
    if lowrank_method is not None and lowrank_method not in (
            "exact", "auto", "randomized"):
        raise ValueError(
            "lowrank_method must be 'exact', 'auto', 'randomized', or None")
    if lowrank:
        lowrank_variance, lowrank_max_rank, _ = _validate_lowrank_selection(
            lowrank_variance, lowrank_max_rank, 1e-6)
        lowrank_min_size = _integer_at_least(
            "lowrank_min_size", lowrank_min_size, 0)
        lowrank_seed = _integer_at_least("lowrank_seed", lowrank_seed, 0)
    read_columns = getattr(dosage, "read_columns", None)
    if read_columns is None:
        dosage = np.asarray(dosage)
        if dosage.ndim != 2:
            raise ValueError(
                "dosage must be a 2-D (n_samples, n_variants) array")
    else:
        shape = getattr(dosage, "shape", None)
        if (not isinstance(shape, tuple) or len(shape) != 2
                or int(shape[0]) < 1 or int(shape[1]) < 1):
            raise ValueError(
                "block-readable dosage must expose a non-empty 2-D shape")
    n_variants = int(dosage.shape[1])
    if chrom is None:
        chrom = np.zeros(n_variants, dtype=np.int8)
    else:
        chrom = np.asarray(chrom)
    if len(chrom) != n_variants:
        raise ValueError("chrom must have one label per variant")
    if not 0 < block_size:
        raise ValueError("block_size must be positive")

    def _guard_dense_gram(k, *, identity=False):
        workers = _pool_width()
        allowed, mem_reason = _dense_ld_build_worker_budget(
            dosage.shape[0], k, workers, quantize, identity=identity)
        if allowed < workers:
            what = ("a low-rank identity block fell back to dense" if identity
                    else "this low-rank block reached a dense Gram")
            raise MemoryError(
                f"{mem_reason}; {what} after the {workers}-worker build pool "
                f"started. Retry with ncores<={allowed}.")

    def _build_one(start, stop):
        """One block's ``(payload, idx)``, built as the module docstring says.

        ``ridge == 1`` short-circuits to an exact identity without reading the
        panel. A panel factor that loses the size test is retried on the
        ``R`` formed from the same ``Z``, and the block falls back to dense
        only if that factor loses too.
        """
        idx = np.arange(start, stop)
        eligible_lowrank = lowrank and idx.shape[0] >= lowrank_min_size
        if ridge == 1.0:
            if eligible_lowrank:
                factor = _identity_lowrank(idx.shape[0], quantize_factors)
                if (lowrank_min_size == 0
                        or _lowrank_is_smaller(
                            factor, idx.shape[0], quantize)):
                    return factor, idx
                del factor
                _guard_dense_gram(idx.shape[0], identity=True)
            # Only tiny low-rank blocks can make the one-column representation
            # larger than dense. The all-dense answer is likewise known without
            # standardising or multiplying the reference panel.
            if quantize:
                R = np.zeros((idx.shape[0], idx.shape[0]), dtype=np.int8)
                np.fill_diagonal(R, 127)
                return R, idx
            return np.eye(idx.shape[0], dtype=np.float32), idx
        # ``None`` resolves to "exact" (the ``lowrank_method`` doc says why).
        method = "exact" if lowrank_method is None else lowrank_method
        # Seed sketches by genomic start, independent of thread scheduling.
        sketch = dict(
            variance=lowrank_variance, max_rank=lowrank_max_rank,
            quantize=quantize_factors, method=method,
            n_power_iter=3 if method == "randomized" else 2,
            random_state=(lowrank_seed + int(start))
            if method in ("auto", "randomized") else None)
        factor_from_panel = eligible_lowrank and (
            dosage.shape[0] < idx.shape[0] or method == "randomized")
        if eligible_lowrank and not factor_from_panel:
            _guard_dense_gram(idx.shape[0])
        raw = np.asarray(dosage[:, start:stop] if read_columns is None
                         else read_columns(start, stop))
        tiled_dense = dense_tile_bytes is not None and not eligible_lowrank
        R, finished = None, False
        if factor_from_panel or tiled_dense:
            pass
        elif _HARDCALL_FUSED and raw.dtype.isnative:
            # Hard calls: the finished dense payload in one pass, or the
            # clipped unit-diagonal R that a factor starts from. Byte-swapped
            # panels keep the NumPy route below, which Numba cannot type.
            fused = (_hardcall_ld(raw) if eligible_lowrank else
                     _hardcall_ld(raw, ridge=ridge, quantize=quantize))
            if fused is not None:
                R, finite = fused
                if not eligible_lowrank:
                    if quantize and not finite:
                        raise ValueError(
                            f"D8 quantisation received malformed LD in block "
                            f"{start}:{stop}")
                    return R, idx
                finished = True
        else:
            R = _hardcall_correlation(raw)
        if R is None:
            # The complete hard-call route has already verified every call.
            # On the general route use NaN-ignoring reductions without a
            # panel-sized boolean mask. Fractional BGEN dosages are valid.
            if (raw.dtype.kind not in "biuf"
                    or np.fmax.reduce(raw, axis=None, initial=0) > 2
                    or (raw.dtype.kind == "f"
                        and np.fmin.reduce(raw, axis=None, initial=0) == -np.inf)):
                raise ValueError(f"invalid reference dosage in block {start}:{stop}; "
                                 "expected [0, 2], NaN or a negative missing sentinel")
            Z = standardize_dosage(raw, dtype=np.float32)
            del raw
            if tiled_dense:
                return _dense_int8_tiled(Z, ridge, tile_bytes_per_worker), idx
            if factor_from_panel:
                # The panel route never forms k x k R; residual_diag carries
                # the ridge.
                factor = _ridge_lowrank(
                    lowrank_ld_from_factor(Z, **sketch), ridge)
                if _retain_lowrank_factor(
                        factor, idx.shape[0], quantize, lowrank_min_size):
                    return factor, idx
                del factor
                # A nearly square panel can retain enough raw modes that the factor
                # does not beat dense storage. Keep ``Z`` and fall through to the
                # dense Gram, just as the ordinary low-rank route does.
                _guard_dense_gram(idx.shape[0])
            R = _dense_correlation(Z)
            del Z
        else:
            del raw
        if not finished:
            # Standardization/storage rounding can still put duplicate columns
            # slightly outside the correlation range.
            np.clip(R, -1.0, 1.0, out=R)
            np.fill_diagonal(R, 1.0)
        if eligible_lowrank:
            factor = _ridge_lowrank(lowrank_ld(R, **sketch), ridge)
            if _retain_lowrank_factor(
                    factor, idx.shape[0], quantize, lowrank_min_size):
                return (factor, idx)
            # Flat spectra can make the factor larger and slower than dense LD.
            del factor
        if ridge > 0:
            R *= np.float32(1.0 - ridge)
            R[np.diag_indices_from(R)] += np.float32(ridge)
            np.fill_diagonal(R, 1.0)
        if quantize:
            # D8 rounding is not PSD-preserving; store any well-formed grid.
            Q = _quantize_dense(R, reuse=True)
            if Q is None:
                raise ValueError(
                    f"D8 quantisation received malformed LD in block "
                    f"{start}:{stop}")
            return Q, idx
        return R, idx

    bounds = list(_block_bounds(chrom, block_size))
    # Pool only over confirmed single-threaded, reentrant BLAS. Otherwise nested
    # BLAS oversubscribes; OpenMP-layer OpenBLAS can also miscompute eigensolves.
    # The environment opt-in enforces a scoped one-thread limit.
    pool_permitted = (_blas_pool_safe(lowrank) or _blas_pool_pinned())
    use_pool = ncores > 1 and len(bounds) > 1 and pool_permitted
    requested_ncores = ncores
    limits = {}
    if len(bounds) < ncores:
        limits["block_count"] = len(bounds)
    if ncores > 1 and len(bounds) > 1 and not pool_permitted:
        limits["blas_safety"] = _blas_pool_refusal(lowrank, honours_pinned=True)[0]

    def _pool_width():
        """Tasks that can actually be live, including an oversubscribed request."""
        return min(ncores, len(bounds)) if use_pool else 1

    tile_bytes_per_worker = None
    if dense_tile_bytes is not None:
        allowed = max(1, dense_tile_bytes // 4)
        if _pool_width() > allowed:
            limits["dense_tile_bytes"] = dense_tile_bytes
            warnings.warn(
                f"dense_tile_bytes={dense_tile_bytes} permits only {allowed} "
                "float32 tile(s); reducing LD-build workers",
                RuntimeWarning, stacklevel=2)
            ncores = allowed
            use_pool = ncores > 1
        # Keep this share fixed if the ordinary memory guard reduces the pool
        # further; increasing per-worker tiles after its check could invalidate
        # the checked peak. Rounding down leaves at most a few bytes unused.
        tile_bytes_per_worker = dense_tile_bytes // _pool_width()

    # Preflight blocks that are unconditionally dense. Eligible low-rank blocks
    # are checked inside _build_one only if they actually reach a dense Gram;
    # this avoids rejecting a safe factor because hypothetical D8 would not fit.
    # The low-rank eigensolver/sketch itself is outside this dense-stage guard.
    n_ref = int(dosage.shape[0])
    def _definitely_forms_dense_stage(k):
        eligible = lowrank and k >= lowrank_min_size
        if not eligible:
            return True
        # exact (the default) or auto with n_ref >= k forms R after
        # standardisation: size that Z+Gram stage before any worker allocates Z.
        return (ridge != 1.0 and n_ref >= k
                and lowrank_method in (None, "exact", "auto"))

    dense_sizes = [stop - start for start, stop in bounds
                   if _definitely_forms_dense_stage(stop - start)]
    if dense_sizes:
        workers = _pool_width()
        # A list build keeps every finished payload. Blocks below the
        # low-rank size stay dense whatever ``lowrank`` requests, so they are
        # counted; an eligible block's factor size is unknown until built
        # (a losing factor falls back to dense inside _build_one).
        output_sizes = ([(1 if quantize else 4) * (stop - start) ** 2
                         for start, stop in bounds
                         if not (lowrank and stop - start >= lowrank_min_size)]
                        if not _iterator else [])
        # The active block's payload is already part of its stage peak. At
        # least one block is active whenever transient workspace exists, so
        # subtract the smallest possible active payload from the eventual
        # resident total. Other active/future outputs remain counted, making
        # this conservative without double-counting a one-block build.
        output_bytes = (sum(output_sizes) - min(output_sizes)
                        if output_sizes else 0)
        allowed, mem_reason = _dense_ld_build_worker_budget(
            n_ref, max(dense_sizes), workers, quantize,
            identity=(ridge == 1.0), resident_bytes=output_bytes,
            # A mixed build with a formed-Gram factor keeps the conservative
            # full-Gram estimate. Its eigensolver input is not tiled.
            dense_tile_bytes=(tile_bytes_per_worker if not any(
                lowrank and k >= lowrank_min_size for k in dense_sizes)
                else None))
        if use_pool and allowed < workers:
            limits["memory"] = mem_reason
            warnings.warn(
                f"{mem_reason}; reducing dense LD-build workers from "
                f"{workers} to {allowed}", RuntimeWarning, stacklevel=2)
            ncores = allowed
            use_pool = ncores > 1
    if requested_ncores > 1 and len(bounds) > 1 and not pool_permitted:
        _warn_serial_build(ncores, lowrank)
    if execution_log is not None:
        execution_log.update(ncores_requested=requested_ncores,
                             ncores_used=_pool_width() if bounds else 0,
                             limits=limits)

    def _serial():
        for start, stop in bounds:
            yield _build_one(start, stop)

    def _parallel():
        # Refill a worker as soon as any block finishes, so a wide block does
        # not idle the others. Finished blocks wait in a reorder buffer and
        # are yielded in genome order; a failed block raises at its turn, and
        # nothing starts after a failure. At most ncores blocks compute and
        # 4*ncores are outstanding. A streamed build also keeps running stage
        # peaks plus buffered payloads within ncores times the widest block's
        # peak (a list build's preflight already counted every payload).
        # executor.map would submit every block eagerly and recreate the
        # whole-LD peak this iterator exists to remove. The limits context is
        # a no-op unless the pinned pool was opted into (_blas_pool_pinned).
        from concurrent.futures import (FIRST_COMPLETED, ThreadPoolExecutor,
                                        wait)
        peaks = {}
        for start, stop in bounds:
            k = stop - start
            if k not in peaks:
                peaks[k] = _dense_ld_build_peak_bytes(
                    n_ref, k, quantize, identity=(ridge == 1.0),
                    dense_tile_bytes=(None if lowrank and k >= lowrank_min_size
                                      else tile_bytes_per_worker))
        cost = [peaks[stop - start] for start, stop in bounds]
        budget = ncores * max(cost)
        window = _BUILD_REORDER_BLOCKS_PER_WORKER * ncores
        futures, running = {}, {}
        held = charged = head = submitted = 0
        failed = False
        with _blas_pool_limits(), ThreadPoolExecutor(max_workers=ncores) as executor:
            while head < len(bounds):
                while (submitted < len(bounds) and len(running) < ncores
                       and submitted - head < window and not failed
                       and charged + (held if _iterator else 0)
                       + cost[submitted] <= budget):
                    future = executor.submit(_build_one, *bounds[submitted])
                    futures[submitted] = future
                    running[future] = submitted
                    charged += cost[submitted]
                    submitted += 1
                future = futures[head]
                if future in running:
                    done, _ = wait(tuple(running), return_when=FIRST_COMPLETED)
                    for completed in done:
                        charged -= cost[running.pop(completed)]
                        held += _built_block_nbytes(completed)
                        failed |= completed.exception() is not None
                    continue
                del futures[head]
                held -= _built_block_nbytes(future)
                head += 1
                yield future.result()

    stream = _parallel() if use_pool else _serial()
    return stream if _iterator else list(stream)
