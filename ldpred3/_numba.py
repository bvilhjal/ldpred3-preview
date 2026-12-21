"""Optional Numba acceleration shim.

The Gibbs sampler's inner sweep dominates runtime; JIT-compiling it gives a large
speed-up. If Numba is not installed we fall back to no-op decorators and run the
identical code in pure Python (just slower). All modules get their JIT decorators
from here so the with/without-Numba switch lives in one place.
``NUMBA_DISABLE_JIT=1`` keeps ``HAVE_NUMBA`` true while every decorator returns
the plain Python function, so code that needs a compiled kernel checks the
dispatcher (``targetoptions`` or ``py_func``), not ``HAVE_NUMBA``.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
from pathlib import Path
import threading
import types

__all__ = ["HAVE_NUMBA", "FAST_MATH", "_jit", "_jit_fastmath",
           "_jit_fastmath_nogil", "_jit_nogil", "_jit_parallel", "_set_threads",
           "_get_thread_id", "prange", "warn_no_numba"]


def _distinct_cache_key(func, suffix):
    """A separate function object over the same code, under a new qualname.

    Numba keys its on-disk cache entry on the function (module, qualname, first
    line), not on the compile options, so two dispatchers compiled from one
    function object share an entry. The clone gets its own; code, globals and
    closure are shared, so it compiles exactly as ``func`` would.
    """
    clone = types.FunctionType(
        func.__code__, func.__globals__, func.__name__ + suffix,
        func.__defaults__, func.__closure__)
    clone.__qualname__ = func.__qualname__ + suffix
    clone.__module__ = func.__module__
    clone.__doc__ = func.__doc__
    clone.__kwdefaults__ = func.__kwdefaults__
    clone.__dict__.update(func.__dict__)
    return clone


def _source_token(*paths):
    """Bind compiled callers to the source files of their numeric helpers."""
    digest = hashlib.sha256()
    for path in paths:
        data = Path(path).read_bytes()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()[:16]


def _jit_with_dependencies(func, token, *, parallel=False, fastmath=False,
                           nogil=True):
    """Cache identity includes dependencies and the effective math policy.

    A strict dispatcher can embed fast-math callees, so its identity must
    also change when the process's math policy changes. Parallel and serial
    dispatchers additionally retain their separate cache entries.
    """
    suffix = ("__dep_" + token + "__fm" + str(int(FAST_MATH))
              + "__fast" + str(int(fastmath and FAST_MATH))
              + "__ng" + str(int(nogil)))
    clone = _distinct_cache_key(func, suffix)
    if parallel:
        if fastmath:
            raise ValueError("parallel dispatch must retain strict arithmetic")
        return _jit_parallel(clone, nogil=nogil)
    if fastmath and FAST_MATH:
        return (_jit_fastmath_nogil if nogil else _jit_fastmath)(clone)
    return (_jit_nogil if nogil else _jit)(clone)


def _int8_row_scratch(ld, row_scratch):
    """Only compiled D8 kernels widen int8 rows exactly into float32.

    Reuse a writable row of sufficient length or allocate one unless given
    False. Python keeps the original row to preserve scalar promotion.
    """
    return None


def _widened_row(row, row_scratch):
    """``row``, or (compiled) its exact float32 copy in ``row_scratch``."""
    return row


def _thread_scratch(scratch, stride):
    """The calling thread's ``stride``-long slice of a per-thread arena.

    ``None`` and ``False`` pass through for :func:`_int8_row_scratch`.
    """
    return scratch


def _legacy_rng(seed):
    """A local generator with the seeded uniform and normal draws of dense grid."""
    import numpy as np
    # default_rng changes both the stream and the normal transform.
    return np.random.RandomState(seed)


try:
    _numba_import_error = None
    from numba import (config as _numba_config, get_thread_id as _numba_get_thread_id,
                       njit as _njit, prange)
    from numba.core import types as _nbtypes
    from numba.extending import intrinsic as _intrinsic, overload as _overload
    import numpy as _np

    HAVE_NUMBA = True

    @_overload(_legacy_rng)
    def _legacy_rng_overload(seed):
        def impl(seed):
            # In compiled code this is Numba's thread-local stream.
            _np.random.seed(seed)
            return _np.random
        return impl

    try:
        # Numba's own cache-load hook for parallel regions: an idempotent
        # launch of the threading layer, kept in numba "so it pickles".
        from numba.core.typed_passes import _reload_parfors as _launch_on_reload
    except ImportError:  # pragma: no cover - a Numba that moved it
        _launch_on_reload = None

    @_intrinsic
    def _launch_threading_layer_on_cache_load(typingctx):
        """Cache-load hook that launches Numba's threading layer and emits no code.

        Lowering stores Numba's ``_reload_parfors`` on the code library. It
        pickles by reference to Numba, so a sibling cache keyed only on the
        sibling source loads under any ldpred3. See :func:`_get_thread_id`.
        """
        def codegen(context, builder, signature, args):
            hooks = getattr(context.active_code_library, "_reload_init", None)
            if hooks is not None and _launch_on_reload is not None:
                hooks.add(_launch_on_reload)
            return context.get_dummy_value()
        return _nbtypes.none(), codegen

    def _get_thread_id():
        """``numba.get_thread_id``, safe to reload from the on-disk cache.

        A serial dispatcher loaded from cache does not start the threading
        layer, so its first call would SIGSEGV on an unresolved symbol. The
        overload registers the launch hook. No ldpred3 kernel is a cached
        jitted caller of a thread-id dispatcher, which would miss that hook.
        The interpreter path is ``numba.get_thread_id()``.
        """
        return _numba_get_thread_id()

    @_overload(_get_thread_id)
    def _get_thread_id_overload():
        def impl():
            _launch_threading_layer_on_cache_load()
            return _numba_get_thread_id()
        return impl

    @_overload(_int8_row_scratch)
    def _int8_row_scratch_overload(ld, row_scratch):
        if not (isinstance(ld, _nbtypes.Array) and ld.dtype == _nbtypes.int8):
            return lambda ld, row_scratch: None
        if isinstance(row_scratch, _nbtypes.Boolean):
            return lambda ld, row_scratch: None
        if not (isinstance(row_scratch, _nbtypes.Array) and row_scratch.ndim == 1
                and row_scratch.dtype == _nbtypes.float32
                and row_scratch.mutable):
            return lambda ld, row_scratch: _np.empty(ld.shape[-1], _np.float32)

        def impl(ld, row_scratch):
            # A short buffer would be overrun without bounds checks; take a
            # private row instead, which changes nothing numerically.
            if row_scratch.shape[0] < ld.shape[-1]:
                return _np.empty(ld.shape[-1], _np.float32)
            return row_scratch
        return impl

    @_overload(_widened_row)
    def _widened_row_overload(row, row_scratch):
        if isinstance(row_scratch, _nbtypes.NoneType):
            return lambda row, row_scratch: row

        def impl(row, row_scratch):
            for i in range(row.shape[0]):
                row_scratch[i] = row[i]
            return row_scratch
        return impl

    @_overload(_thread_scratch)
    def _thread_scratch_overload(scratch, stride):
        if isinstance(scratch, (_nbtypes.NoneType, _nbtypes.Omitted,
                                _nbtypes.Boolean)):
            return lambda scratch, stride: scratch

        def impl(scratch, stride):
            base = _get_thread_id() * stride
            return scratch[base:base + stride]
        return impl

    def _jit(func):
        return _njit(cache=True)(func)

    def _jit_fastmath(func):
        """njit + fastmath, for kernels whose inner reduction dominates.

        LLVM may reassociate and assume no NaN/Inf. Separate from :func:`_jit`.
        Policy: :func:`_fast_math_enabled`.
        """
        return _njit(cache=True, fastmath=True)(func)

    def _jit_nogil(func):
        """Compile ``func`` with Numba, cached and releasing the GIL."""
        return _njit(cache=True, nogil=True)(func)

    def _jit_fastmath_nogil(func):
        """``_jit_fastmath`` that also releases the GIL (no numerical effect).

        That lets the chain pool drive block sweeps from threads sharing
        read-only LD rather than from processes each holding a pickled copy.
        """
        return _njit(cache=True, fastmath=True, nogil=True)(func)

    def _jit_parallel(func, *, nogil=False):
        """Compile a parallel clone of ``func``, optionally releasing the GIL."""
        # Compile a renamed clone (_distinct_cache_key): a parallel and a serial
        # twin sharing one cache entry would both run whichever compiled first,
        # costing the parallel twin its parallelism (4.3x on the D8 sweep) or
        # running the serial twin in an OpenMP region, which it must never
        # enter so that a chain-pool parent stays forkable.
        suffix = "__par_nogil" if nogil else "__par"
        kernel = _njit(cache=True, parallel=True, nogil=nogil)(_distinct_cache_key(func, suffix))

        # Numba's fallback ``workqueue`` layer (all a macOS pip wheel gets: no
        # OpenMP, no TBB) aborts the process when two Python threads launch
        # parallel kernels at once -- e.g. concurrent ncores>1 fits from a
        # caller's thread pool. Serialise launches on that layer only.
        @functools.wraps(func)
        def launch(*args, **kwargs):
            if _serialise_parallel_launch():
                with _parallel_launch_lock:
                    return kernel(*args, **kwargs)
            return kernel(*args, **kwargs)

        launch.py_func = getattr(kernel, "py_func", func)
        launch.targetoptions = getattr(kernel, "targetoptions", None)
        return launch

    _parallel_launch_lock = threading.Lock()
    _threading_layer = []

    def _serialise_parallel_launch():
        """True on ``workqueue``, and before the first launch fixes the layer."""
        if not _threading_layer:
            from numba import threading_layer
            try:
                _threading_layer.append(threading_layer())
            except ValueError:
                return True
        return _threading_layer[0] == "workqueue"

    def _set_threads(ncores):
        """``set_num_threads(ncores)`` clamped to ``NUMBA_NUM_THREADS``.

        ``ncores`` is a request; exceeding the import-time pool would raise.
        """
        from numba import config, set_num_threads
        set_num_threads(max(1, min(int(ncores), config.NUMBA_NUM_THREADS)))

except ImportError as exc:  # pragma: no cover - exercised only without numba
    _numba_import_error = exc
    HAVE_NUMBA = False
    prange = range

    def _jit(func):
        return func

    def _jit_fastmath(func):
        return func

    def _jit_nogil(func):
        """Return ``func`` unchanged: Numba is unavailable."""
        return func

    def _jit_fastmath_nogil(func):
        return func

    def _jit_parallel(func, *, nogil=False):
        """Return ``func`` unchanged: Numba is unavailable."""
        return func

    def _set_threads(ncores):
        pass

    def _get_thread_id():
        """Single-threaded stand-in; ``prange`` degrades to ``range``."""
        return 0


import os
import warnings

# A stdlib-only leaf, needed at import time (FAST_MATH below), so imported at
# module level where import-closure audits (gwfm's provenance manifest) see it.
from ._env import env_flag


def _fast_math_enabled():
    """Read the sampler math policy once at import. Explicit fastmath decorators always opt in."""
    return env_flag("LDPRED3_FAST_MATH", default=True)


FAST_MATH = _fast_math_enabled()


def _env_switch_on(name):
    """Default on when unset; only explicit affirmative values enable it.

    Same spellings as ``LDPRED3_FAST_MATH`` (:func:`ldpred3._env.env_flag`),
    but an unrecognised value is off, with a warning, since setting one of
    these opt-out switches at all signals an opt-out.
    """
    return env_flag(name, default=True, unrecognised=False)


def _lr8_f32_dot_enabled():
    """``LDPRED3_LR8_F32_DOT`` for sibling samplers, read at call time.

    The sibling-facing twin of :func:`ldpred3._kernels._lr8_f32_dot_enabled`
    (same rule; that one also honours a test override), kept here so the
    shim does not pull the auto kernels into a sibling's import closure.
    """
    return bool(FAST_MATH and HAVE_NUMBA and _env_switch_on("LDPRED3_LR8_F32_DOT"))

if os.environ.get("LDPRED3_REQUIRE_NUMBA") == "1":
    if not HAVE_NUMBA:
        raise ImportError(
            "LDPRED3_REQUIRE_NUMBA=1 but Numba could not be imported; "
            "install ldpred3[fast] or unset LDPRED3_REQUIRE_NUMBA"
        ) from _numba_import_error
    if _numba_config.DISABLE_JIT:
        raise RuntimeError(
            "LDPRED3_REQUIRE_NUMBA=1 but NUMBA_DISABLE_JIT disables "
            "compilation")

_warned_no_numba = False


@contextlib.contextmanager
def _pinned_threads(ncores):
    """Pin Numba's thread pool for one fit, then restore the caller's mask.

    The mask is thread-local, so a leaked one would change this thread's later
    parallel regions. A no-op when ``ncores`` is unset or Numba is absent.
    """
    if not (ncores and HAVE_NUMBA):
        yield
        return
    from numba import get_num_threads, set_num_threads
    previous = get_num_threads()
    _set_threads(ncores)
    try:
        yield
    finally:
        set_num_threads(previous)


@contextlib.contextmanager
def _preserve_legacy_rng_state():
    """Restore the caller's stream around the uncompiled Laplace kernels."""
    if HAVE_NUMBA and not _numba_config.DISABLE_JIT:
        yield
        return
    import numpy as np
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def warn_no_numba():
    """Warn once per process that the pure-Python sampler fallback is in force.

    Without Numba the sweep kernels still run the same algorithm (not
    bitwise: the compiled sweeps use fast math, and the legacy dense kernel's
    ``np.random.beta`` differs across the boundary), hundreds of times slower
    (530-698x at m=2000 in the archived ``benchmarks/numba_speedup.py`` runs),
    and nothing else signals the difference. Public fit and scoring entries
    call this so an accidental no-Numba run announces itself instead of
    quietly taking days.
    """
    global _warned_no_numba
    if HAVE_NUMBA or _warned_no_numba:
        return
    _warned_no_numba = True
    warnings.warn(
        "Numba is not installed. Kernels that rely on Numba will run in "
        "pure Python and can be hundreds of times slower on genome-scale data. "
        "Install Numba to restore the compiled path (the [fast] extra of "
        "ldpred3 or of a package vendoring this shim).",
        RuntimeWarning, stacklevel=2)
