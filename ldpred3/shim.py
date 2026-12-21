"""The code-level sibling surface: shared sampler scaffolding, published.

``ldpred3.interop`` publishes the *data-level* contracts -- the tables, files
and LD objects a sibling package reads and writes.  This module publishes the
*code-level* ones: the optional-Numba decorators, the input validators, and
the exact normal CDF/inverse-CDF helpers that sibling samplers (GWFM, Bipred,
Multipgs, g2gfun) compile against or call directly.

The names keep their underscore spellings from the private modules they are
defined in; publication here carries the same stability promise as
``interop``.  The defining modules remain private -- only these bindings are
promised.  Siblings should import from here rather than ``ldpred3._numba`` /
``ldpred3._common``, and rather than vendoring copies (silent drift).

A few names are bound lazily (PEP 562), because their defining modules would
otherwise load with every ``import ldpred3.shim``: the int8 LD scale, the
progress-event helpers and the block scheduler.
"""

from __future__ import annotations

from importlib import import_module

from ._common import (
    _ctr_normal,
    _ctr_uniform,
    _integer_at_least,
    _validate_beta_hat,
    _validate_blocks,
    _validate_iterations,
    _new_stream_key,
    _sweep_rng_key,
    _validate_seed,
    genetic_variance,
    norm_cdf,
    norm_ppf,
    validate_block_fitted_effects,
)
from ._numba import (
    FAST_MATH,
    HAVE_NUMBA,
    _get_thread_id,
    _jit,
    _jit_fastmath,
    _jit_fastmath_nogil,
    _jit_nogil,
    _jit_parallel,
    # gwfm reads LDPRED3_LR8_F32_DOT through this, so one switch governs every
    # LR8 sampler.
    _lr8_f32_dot_enabled,
    _set_threads,
    prange,
    warn_no_numba,
)

from ._point_normal import (
    _point_normal_sweep_dense_jit,
    _point_normal_sweep_lowrank_jit,
    _jit_point_normal_dependency,
    _scaled_effect_square_unchecked_jit,
)

# multipgs binds these two without the underscore. The aliases stay the same
# objects as their private twins (pinned by test_sibling_surface.py).
jit_nogil = _jit_nogil
jit_parallel = _jit_parallel

__all__ = [
    "_point_normal_sweep_dense_jit",
    "_point_normal_sweep_lowrank_jit",
    "_jit_point_normal_dependency",
    "_scaled_effect_square_unchecked_jit",
    "_lr8_f32_dot_enabled",

    "FAST_MATH",
    "HAVE_NUMBA",
    "prange",
    "warn_no_numba",
    "norm_cdf",
    "norm_ppf",
    "validate_block_fitted_effects",
    "genetic_variance",
    "_ctr_normal",
    "_ctr_uniform",
    "_new_stream_key",
    "_sweep_rng_key",
    "_get_thread_id",
    "_integer_at_least",
    "_jit",
    "_jit_fastmath",
    "_jit_fastmath_nogil",
    "_jit_nogil",
    "_jit_parallel",
    "_set_threads",
    "_validate_beta_hat",
    "_validate_blocks",
    "_validate_iterations",
    "_validate_seed",
    "jit_nogil",
    "jit_parallel",
]

#: Published name -> (defining module, attribute). Resolved on first access so
#: the defining module loads only for the sibling that needs it.
_LAZY = {
    # The functional learner's centered sparse design, also used by GWFM's
    # Gaussian annotation conditionals. One implementation owns zero handling.
    "SparseAnnotations": ("ldpred3._funct_curvature", "SparseAnnotations"),
    "LogisticAnnotationLearner": ("ldpred3._logistic_annotation", "LogisticAnnotationLearner"),
    # the int8 LD quantisation scale the D8 blocks are encoded with
    "_Q8": ("ldpred3.ld_repr", "_Q8"),
    # the progress-event contract every sibling reports through
    "progress_report": ("ldpred3._progress", "report"),
    "progress_validate": ("ldpred3._progress", "validate"),
    # the longest-processing-time block scheduler (bipred keeps its own costs)
    "_balanced_bins": ("ldpred3._kernels", "_balanced_bins"),
}

__all__ += sorted(_LAZY)


def __getattr__(name):
    """Bind a lazily published name on first use; unknown names raise."""
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") \
            from None
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
