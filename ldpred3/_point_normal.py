"""Shared spike-and-slab effect sweeps, independent of model hyper-updates.

Callers own validation, LD storage, randomness, state and posterior buffers.
Both kernels mutate only that state and the selected outputs; they neither
allocate a genome-sized temporary nor learn any model parameter. Gaussian
constants can be scalar (GWFM's uniform slab) or a five-row per-SNP matrix
(funct's optional variance map). Rows are mean multiplier, variance, SD,
log penalty and half quadratic, in that order.

The default uniform convention preserves GWFM's null-first mixture draw.
Funct sets ``inclusion_at_low_uniform`` to retain its ``u < PIP`` convention,
including equality at representable boundaries. Low-rank reductions use a
plain loop that LLVM vectorizes under fast math; dense arithmetic stays strict.
These kernels are published to sibling packages through ``ldpred3.shim``.
"""

from pathlib import Path

import numpy as np
from ._common import _stable_postp as _stable_postp_jit, _ctr_uniform, _ctr_normal
from ._numba import (_source_token, _jit_with_dependencies, _int8_row_scratch,
                     _widened_row)

_FLOAT64_MAX = np.finfo(np.float64).max
_SQRT_FLOAT64_MAX = np.sqrt(_FLOAT64_MAX)
_SQRT_FLOAT64_TINY = np.sqrt(np.finfo(np.float64).tiny)

# Numba's cache keeps a caller's compiled callees and does not invalidate it
# when another module's source changes, so bind each compiled adapter's cache
# identity to this core's bytes; upgrades cannot reuse an older transition.
_POINT_NORMAL_SOURCE_TOKEN = _source_token(
    __file__, Path(__file__).with_name("_common.py"),
    Path(__file__).with_name("_numba.py"))


def _jit_point_normal_dependency(function, *, parallel=False, fastmath=False):
    """Compile a caller with its cache key bound to this core's source.

    Only the low-rank sweep and its factor dot/axpy opt into fast math; block
    dispatchers, serial or parallel, stay strict.
    """
    return _jit_with_dependencies(function, _POINT_NORMAL_SOURCE_TOKEN,
                                  parallel=parallel, fastmath=fastmath)



def _scaled_effect_square_unchecked(effect, divisor):
    """Unchecked ``effect**2 / divisor``; the fit-level slab-product precondition makes ``divisor`` finite and positive.

    An unrepresentable result returns ``inf`` so the sweep-level guard raises a
    normal ``FloatingPointError``; raising inside a Numba ``prange`` can surface
    as an opaque ``SystemError``.
    """
    magnitude = abs(effect)
    # The ordinary association is faster and keeps seeded chains bit-identical.
    # Rescaling is needed at both ends: a large square can overflow before a
    # compensating division, while a tiny square can underflow before division
    # by a still smaller divisor.
    if (magnitude > _SQRT_FLOAT64_MAX
            or (magnitude < _SQRT_FLOAT64_TINY and divisor < 1.0)):
        scaled = effect / np.sqrt(divisor)
        if not np.isfinite(scaled) or abs(scaled) > _SQRT_FLOAT64_MAX:
            return np.inf
        value = scaled * scaled
    else:
        square = effect * effect
        if divisor < 1.0 and square > _FLOAT64_MAX * divisor:
            return np.inf
        value = square / divisor
    if not np.isfinite(value):
        return np.inf
    return value



_scaled_effect_square_unchecked_jit = _jit_point_normal_dependency(
    _scaled_effect_square_unchecked)


def _block_row_spans(block_spans, block):
    """Select a bounds matrix outside the parallel caller's shape analysis."""
    if block_spans is not None:
        return block_spans[block]
    return None


_block_row_spans_jit = _jit_point_normal_dependency(_block_row_spans)


def _dense_row_bounds(row_spans, j, size, multiplier):
    """Only finite multipliers make the discarded zero products exactly zero."""
    if row_spans is not None and row_spans.size:
        # A fast-math caller can fold isfinite to True. The IEEE exponent
        # keeps zero * infinity/NaN on the full-row path even in that caller.
        exponent = np.float64(multiplier).view(np.uint64) & np.uint64(0x7ff0000000000000)
        if exponent != np.uint64(0x7ff0000000000000):
            return row_spans[j, 0], row_spans[j, 1]
    return 0, size


_dense_row_bounds_jit = _jit_point_normal_dependency(_dense_row_bounds)


def _point_normal_sweep_dense(corr, beta_hat, current_beta, labels,
                         conditional_pip, track_conditional_pip, rb,
                         component_sum, mean_sum, second_moment_sum,
                         compact_summaries,
                         global_log_prior, variant_log_prior, prior_is_global,
                         gamma1, uniforms, gaussians, resync, accumulate,
                         mean_multiplier1, variance1, sd1, log_penalty1,
                         half_quad1, corr_scale, constants=None,
                         inclusion_at_low_uniform=False, row_scratch=None,
                         rkey=0, j0=-1, row_spans=None):
    """One two-component sweep over float or scaled-int8 dense LD.

    Maintains ``rb == R @ current_beta`` (rebuilt when ``resync``) with
    ``R = corr * corr_scale``. For SNP j, ``res = beta_hat_j - rb_j + beta_j``,
    the causal conditional mean is ``mean_multiplier1 * res`` and
    ``PIP = 1/(1 + exp(log_odds + log_penalty1 - half_quad1*res**2))``, with
    ``log_odds`` the null-minus-causal prior log-odds; a causal draw is
    ``mean + g*sd1``. An effect change updates ``rb`` by row j (symmetric R).
    Returns ``(n_nonzero, sum new**2/gamma1)`` for the caller's hyper-update.

    Compiled, an int8 row is first widened exactly into a float32 row, which
    speeds the update and changes none of its products (the arithmetic here
    is strict). ``row_scratch`` is that row, at least ``m`` long; ``None``
    allocates one per call and ``False`` keeps the direct int8 update. Optional
    D8 row spans skip only exact zeros at the ends of a row.

    ``j0 >= 0`` draws in-kernel from the counter stream keyed by ``rkey``
    (variant ``j`` is counter ``j0 + j``), as auto's sweeps do: a uniform for
    every variant and a normal only for a causal draw. ``uniforms`` and
    ``gaussians`` are then unused. The shared funct/GWFM signature keeps
    ``j0 == -1`` for tests that supply exact draws, including a tie at the
    inclusion threshold. Both fit drivers always pass a counter offset.
    """
    m = beta_hat.shape[0]
    row32 = _int8_row_scratch(corr, row_scratch)
    if resync:
        for i in range(m):
            rb[i] = 0.0
        for j in range(m):
            effect = current_beta[j]
            if effect != 0.0:
                lo, hi = _dense_row_bounds_jit(row_spans, j, m, effect)
                row = _widened_row(corr[j] if row_spans is None else corr[j, lo:hi], row32)
                target = rb if row_spans is None else rb[lo:hi]
                for i in range(target.size):
                    target[i] += (row[i] * corr_scale) * effect

    n_nonzero = 0
    scaled_sum_squares = 0.0
    global_odds = global_log_prior[0] - global_log_prior[1]

    for j in range(m):
        if constants is not None:
            cj = 0 if constants.shape[1] == 1 else j
            mean_multiplier1 = constants[0, cj]
            variance1 = constants[1, cj]
            sd1 = constants[2, cj]
            log_penalty1 = constants[3, cj]
            half_quad1 = constants[4, cj]
        old = current_beta[j]
        residual = beta_hat[j] - rb[j] + old
        if prior_is_global:
            log_odds = global_odds
        else:
            log_odds = variant_log_prior[j, 0] - variant_log_prior[j, 1]
        posterior_mean = mean_multiplier1 * residual
        postp = _stable_postp_jit(
            log_odds + log_penalty1 - half_quad1 * residual * residual)

        if accumulate:
            if compact_summaries:
                # Driver passes a (m, 1) view of the inclusion array.
                component_sum[j, 0] += postp
            else:
                component_sum[j, 0] += 1.0 - postp
                component_sum[j, 1] += postp
            mean_sum[j] += postp * posterior_mean
            if not compact_summaries:
                second_moment_sum[j] += postp * (
                    posterior_mean * posterior_mean + variance1)
        if track_conditional_pip:
            conditional_pip[j] = postp

        u = _ctr_uniform(rkey, j0 + j) if j0 >= 0 else uniforms[j]
        is_null = (not (u < postp) if inclusion_at_low_uniform
                   else u < 1.0 - postp)
        if is_null:
            selected = 0
            new = 0.0
        else:
            selected = 1
            g = _ctr_normal(rkey, j0 + j) if j0 >= 0 else gaussians[j]
            new = posterior_mean + g * sd1
            n_nonzero += 1
            scaled_sum_squares += _scaled_effect_square_unchecked_jit(
                new, gamma1)
        labels[j] = selected

        delta = new - old
        if delta != 0.0:
            lo, hi = _dense_row_bounds_jit(row_spans, j, m, delta)
            row = _widened_row(corr[j] if row_spans is None else corr[j, lo:hi], row32)
            target = rb if row_spans is None else rb[lo:hi]
            for i in range(target.size):
                target[i] += (row[i] * corr_scale) * delta
            current_beta[j] = new

    return n_nonzero, scaled_sum_squares



_point_normal_sweep_dense_jit = _jit_point_normal_dependency(_point_normal_sweep_dense)


def _factor_dot(row, score):
    value = 0.0
    for r in range(row.shape[0]):
        value += row[r] * score[r]
    return value


def _factor_axpy(row, score, delta):
    for r in range(row.shape[0]):
        score[r] += row[r] * delta


# Also the O(rank) reduction of the low-rank lassosum2 and Laplace sweeps, their
# only fast-math arithmetic. They hash this file into their cache identity, so
# an edit here recompiles them too.
_factor_dot_jit = _jit_point_normal_dependency(_factor_dot, fastmath=True)
_factor_axpy_jit = _jit_point_normal_dependency(_factor_axpy, fastmath=True)


def _point_normal_sweep_lowrank(U, factor_scale, residual_diag, beta_hat,
                           current_beta, labels, conditional_pip,
                           track_conditional_pip, score, component_sum,
                           mean_sum, second_moment_sum, compact_summaries,
                           global_log_prior,
                           variant_log_prior, prior_is_global, gamma1,
                           uniforms, gaussians, resync, accumulate,
                           mean_multiplier1, variance1, sd1, log_penalty1,
                           half_quad1, constants=None,
                         inclusion_at_low_uniform=False, row_scratch=None,
                         score32=None, rkey=0, j0=-1):
    """Eigenspace counterpart of the two-component dense sweep.

    Carries ``score = factor_scale * U.T @ current_beta`` (rebuilt when
    ``resync``) and forms ``(R beta)_j = factor_scale * U_j.score +
    residual_diag_j * beta_j``; the per-SNP conditional is the dense one.
    ``row_scratch`` widens one int8 row exactly to float32 for the fast-math
    dot and axpy; the scale stays separate.

    A float32 ``score32`` of at least ``rank`` selects auto's float32
    projection (``ldpred3._kernels._LR8_F32_DOT``): ``U[j].score`` is formed
    against a float32 copy of the score, read straight from ``U``, while the
    score, its updates and every conditional stay float64. The copy is
    re-rounded after each update, so it never drifts from ``score``; a
    changed row is then widened into ``row_scratch`` (when given) for the
    float64 update. Callers pass it for int8 factors only. ``rkey``/``j0``
    select the counter draws as in :func:`_point_normal_sweep_dense`.
    The explicit buffers (``j0 == -1``) are for test replay only.
    """
    m = beta_hat.shape[0]
    rank = U.shape[1]
    if resync:
        for r in range(rank):
            score[r] = 0.0
        for j in range(m):
            effect = current_beta[j]
            if effect != 0.0:
                fe = factor_scale * effect
                for r in range(rank):
                    score[r] += U[j, r] * fe
    if score32 is not None:
        for r in range(rank):
            score32[r] = score[r]

    n_nonzero = 0
    scaled_sum_squares = 0.0
    global_odds = global_log_prior[0] - global_log_prior[1]

    for j in range(m):
        if constants is not None:
            cj = 0 if constants.shape[1] == 1 else j
            mean_multiplier1 = constants[0, cj]
            variance1 = constants[1, cj]
            sd1 = constants[2, cj]
            log_penalty1 = constants[3, cj]
            half_quad1 = constants[4, cj]
        # Widen at most one LR8 row. Int8 values are exact in float32;
        # keeping the scale separate preserves the represented LD matrix.
        if score32 is not None:
            # int8 straight into the float32 dot: twice the SIMD lanes of the
            # float64 one, the bulk of an LR8 sweep.
            acc32 = np.float32(0.0)
            for r in range(rank):
                acc32 += np.float32(U[j, r]) * score32[r]
            rb_j = np.float64(acc32) * factor_scale
        elif row_scratch is None:
            # A plain reduction exposes SIMD reassociation to LLVM. Manual
            # four-way unrolling inhibits it on the measured LR8 workloads.
            rb_j = 0.0
            for r in range(rank):
                rb_j += U[j, r] * score[r]
            rb_j = rb_j * factor_scale
        else:
            for r in range(rank):
                row_scratch[r] = U[j, r]
            rb_j = _factor_dot_jit(row_scratch, score) * factor_scale
        old = current_beta[j]
        rb_j += residual_diag[j] * old
        residual = beta_hat[j] - rb_j + old

        if prior_is_global:
            log_odds = global_odds
        else:
            log_odds = variant_log_prior[j, 0] - variant_log_prior[j, 1]
        posterior_mean = mean_multiplier1 * residual
        postp = _stable_postp_jit(
            log_odds + log_penalty1 - half_quad1 * residual * residual)

        if accumulate:
            if compact_summaries:
                # Driver passes a (m, 1) view of the inclusion array.
                component_sum[j, 0] += postp
            else:
                component_sum[j, 0] += 1.0 - postp
                component_sum[j, 1] += postp
            mean_sum[j] += postp * posterior_mean
            if not compact_summaries:
                second_moment_sum[j] += postp * (
                    posterior_mean * posterior_mean + variance1)
        if track_conditional_pip:
            conditional_pip[j] = postp

        u = _ctr_uniform(rkey, j0 + j) if j0 >= 0 else uniforms[j]
        is_null = (not (u < postp) if inclusion_at_low_uniform
                   else u < 1.0 - postp)
        if is_null:
            selected = 0
            new = 0.0
        else:
            selected = 1
            g = _ctr_normal(rkey, j0 + j) if j0 >= 0 else gaussians[j]
            new = posterior_mean + g * sd1
            n_nonzero += 1
            scaled_sum_squares += _scaled_effect_square_unchecked_jit(
                new, gamma1)
        labels[j] = selected

        delta = new - old
        if delta != 0.0:
            fd = factor_scale * delta
            if score32 is not None:
                if row_scratch is not None:
                    for r in range(rank):
                        row_scratch[r] = U[j, r]
                    for r in range(rank):
                        score[r] += row_scratch[r] * fd
                        score32[r] = score[r]
                else:
                    for r in range(rank):
                        score[r] += U[j, r] * fd
                        score32[r] = score[r]
            elif row_scratch is None:
                for r in range(rank):
                    score[r] += U[j, r] * fd
            else:
                _factor_axpy_jit(row_scratch, score, fd)
            current_beta[j] = new

    return n_nonzero, scaled_sum_squares



_point_normal_sweep_lowrank_jit = _jit_point_normal_dependency(
    _point_normal_sweep_lowrank, fastmath=True)
