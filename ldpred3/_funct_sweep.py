"""Funct's seeded chunks over the shared, in-place point-normal sweeps.

The driver reuses one workspace per block worker, sized to its largest LD block.
Returned arrays are workspace views: consume them before the next call and
copy a returned block state into its persistent slot. :func:`_funct_chunk`
and :func:`_funct_chunk_lowrank` take the workspace as a trailing argument.
"""

from collections import namedtuple
import contextlib

import numpy as np

from ._numba import _jit_nogil, _get_thread_id, prange
from ._kernels import _lr8_f32_dot_enabled, _prepare_d8_spans, _group_d8_spans
from ._common import (_ctr_sweep_key, _ctr_uniform, _ctr_normal,
                      _stable_postp as _stable_postp_jit)
from ._funct_execution import _LOCKSTEP_SLOTS
from ._point_normal import (
    _point_normal_sweep_dense_jit, _point_normal_sweep_lowrank_jit,
    _jit_point_normal_dependency, _block_row_spans_jit,
)

_Workspace = namedtuple("_Workspace", (
    "beta state component_sum mean_sum second_sum log_prior constants labels "
    "conditional_pip h2_path factor_row score32"))

# Timed crossovers: an int8 factor with 32 <= rank < 256 that fits the 8 MiB
# per-worker arena is widened whole to float32 per chunk; other ranks >= 32
# widen one row at a time, and smaller ranks read int8 directly.
_WHOLE_MIN_RANK, _WHOLE_MAX_RANK = 32, 256
_FACTOR_SCRATCH_ELEMENTS = (8 * 1024**2) // 4


def _funct_factor_size(m, rank, is_int8, f32_dot=None):
    """Float32 ``factor_row`` elements the routed LR8 kernel uses.

    The float32 projection (``f32_dot``, read from the environment when
    ``None``) reads int8 directly and needs one widened row at most; the
    float64 route may widen the whole factor. A route switched after sizing
    stays correct: the router falls back to a row when the buffer is short.
    """
    if not is_int8 or rank < _WHOLE_MIN_RANK:
        return 0
    if f32_dot is None:
        f32_dot = _lr8_f32_dot_enabled()
    if (not f32_dot and rank < _WHOLE_MAX_RANK
            and m * rank <= _FACTOR_SCRATCH_ELEMENTS):
        return m * rank
    return rank


def _make_funct_workspace(m, state_size, n_sweeps, *, uniform_slab=False,
                          factor_size=None):
    """Bounded scratch. ``factor_row`` holds one widened LR8 factor (``32 <=
    rank < 256``, at most 8 MiB) or one widened row; no annotation design is
    widened. ``score32`` is the float32 score copy of the LR8 float32 dot."""
    return _Workspace(
        np.empty(m), np.empty(state_size), np.empty((m, 2)),
        np.empty(m), np.empty(m), np.empty((m, 2)),
        np.empty((5, 1 if uniform_slab else m)), np.empty(m, dtype=np.uint8),
        np.empty(m, dtype=np.float32), np.empty(n_sweeps), np.empty(state_size if factor_size is None else factor_size,
                                    dtype=np.float32),
        np.empty(state_size, dtype=np.float32))


def _fill_constants(n, p, slab, log_prior, constants):
    """Per-variant constants of the one-slab coordinate conditional.

    For slab variance ``c_j``: ``pv=c/(n*c+1)``, mean multiplier ``n*pv``
    (so ``mu=n*pv*r``), ``sqrt(pv)``, the log Bayes-factor penalty
    ``0.5*log1p(n*c)`` and the quadratic coefficient ``0.5*n*(n*pv)``, with
    ``log(1-p)``/``log(p)`` rows kept separately. The conditional log-odds
    of inclusion are ``log(p/(1-p)) - 0.5*log1p(n*c) + 0.5*n*(n*pv)*r**2``.
    A one-column ``constants`` means a block-uniform slab. ``n`` and
    ``slab`` may each hold one value instead of a repeated block vector.
    """
    for j in range(p.shape[0]):
        log_prior[j, 0] = np.log1p(-p[j])
        log_prior[j, 1] = np.log(p[j])
    for j in range(constants.shape[1]):
        nj = n[0] if n.size == 1 else n[j]
        sj = slab[0] if slab.size == 1 else slab[j]
        pv = sj / (nj * sj + 1.0)
        multiplier = nj * pv
        constants[0, j] = multiplier
        constants[1, j] = pv
        constants[2, j] = np.sqrt(pv)
        constants[3, j] = 0.5 * np.log1p(nj * sj)
        constants[4, j] = 0.5 * nj * multiplier


_fill_constants_jit = _jit_nogil(_fill_constants)


# Draws: sweep ``it`` of a chunk seeded ``seed`` keys the counter stream with
# ``_ctr_sweep_key(seed, it)`` and variant ``j`` is counter ``j``, so a block's
# draws depend only on its own seed. The shared sweep's draw arrays are unused
# (``_NO_DRAWS``).
_NO_DRAWS = np.empty(0)


def _dense_chunk(corr, beta_hat, n, p_j, slab_j, h2_min, h2_max,
                 n_sweeps, seed, init_beta, rb_in, resync, pip_trace,
                 scale, workspace, row_spans=None):
    """``n_sweeps`` point-normal sweeps of one dense block at fixed priors.

    Keys each sweep's counter draws with ``_ctr_sweep_key(seed, it)`` (the
    block-local index ``j`` is counter ``j``), maintains ``state = R@beta``
    (``scale`` dequantises D8 codes; ``resync`` rebuilds it once first) and
    returns the chunk sums of conditional PIP, ``pi*mu`` and
    ``pi*(mu**2+pv)``. Each sweep's ``h2 = beta.T@R@beta`` is clipped to
    ``[h2_min, h2_max]``; the block driver passes ``[0, 1e9]``, so an
    indefinite block's form floors at zero before the global sum is clipped
    to ``h2_bounds``.
    """
    m = beta_hat.shape[0]
    w = workspace
    beta = w.beta[:m]
    state = w.state[:m]
    beta[:] = init_beta
    state[:] = rb_in
    sums = w.component_sum[:m]
    means = w.mean_sum[:m]
    second = w.second_sum[:m]
    sums[:] = 0.0
    means[:] = 0.0
    second[:] = 0.0
    prior = w.log_prior[:m]
    constants = w.constants[:, :min(m, w.constants.shape[1])]
    _fill_constants_jit(n, p_j, slab_j, prior, constants)
    trace = pip_trace.shape[0] > 0
    h2_path = w.h2_path[:n_sweeps]
    for it in range(n_sweeps):
        conditional_pip = pip_trace[it] if trace else w.conditional_pip[:m]
        rkey = _ctr_sweep_key(seed, it)
        first = resync and it == 0
        _point_normal_sweep_dense_jit(
            corr, beta_hat, beta, w.labels[:m], conditional_pip, trace, state,
            sums, means, second, False, prior[0], prior, False, 1.0,
            _NO_DRAWS, _NO_DRAWS, first, True,
            0.0, 0.0, 0.0, 0.0, 0.0, scale, constants, True, None, rkey, 0, row_spans)
        # Deliberately outside the fast-math effect kernel: retain funct's
        # ordered quadratic reduction, clipping and per-sweep h2 feedback.
        h2 = 0.0
        for j in range(m):
            h2 += beta[j] * state[j]
        if h2 < h2_min:
            h2 = h2_min
        elif h2 > h2_max:
            h2 = h2_max
        h2_path[it] = h2
    return beta, h2_path[-1], sums[:, 1], means, second, state, h2_path


_dense_chunk_jit = _jit_point_normal_dependency(_dense_chunk)


def _lowrank_chunk(U, factor_scale, residual_diag, beta_hat, n, p_j,
                   slab_j, h2_min, h2_max, n_sweeps, seed, init_beta,
                   s_in, resync, pip_trace, workspace, row_scratch, f32_dot):
    """Low-rank twin of :func:`_dense_chunk` for ``R ~= U U.T + diag(d)``.

    The carried state is the scaled factor score, so each sweep's
    ``h2 = ||state||**2 + sum(d*beta**2)``, clipped as in the dense chunk.
    ``f32_dot`` forms the projections against ``workspace.score32``.
    """
    m, rank = U.shape
    w = workspace
    beta = w.beta[:m]
    state = w.state[:rank]
    beta[:] = init_beta
    state[:] = s_in
    sums = w.component_sum[:m]
    means = w.mean_sum[:m]
    second = w.second_sum[:m]
    sums[:] = 0.0
    means[:] = 0.0
    second[:] = 0.0
    prior = w.log_prior[:m]
    constants = w.constants[:, :min(m, w.constants.shape[1])]
    _fill_constants_jit(n, p_j, slab_j, prior, constants)
    trace = pip_trace.shape[0] > 0
    h2_path = w.h2_path[:n_sweeps]
    for it in range(n_sweeps):
        conditional_pip = pip_trace[it] if trace else w.conditional_pip[:m]
        rkey = _ctr_sweep_key(seed, it)
        first = resync and it == 0
        if f32_dot:
            _point_normal_sweep_lowrank_jit(
                U, factor_scale, residual_diag, beta_hat, beta, w.labels[:m],
                conditional_pip, trace, state, sums, means, second, False,
                prior[0], prior, False, 1.0, _NO_DRAWS, _NO_DRAWS,
                first, True, 0.0, 0.0, 0.0, 0.0, 0.0, constants, True,
                row_scratch, w.score32[:rank], rkey, 0)
        else:
            _point_normal_sweep_lowrank_jit(
                U, factor_scale, residual_diag, beta_hat, beta, w.labels[:m],
                conditional_pip, trace, state, sums, means, second, False,
                prior[0], prior, False, 1.0, _NO_DRAWS, _NO_DRAWS,
                first, True, 0.0, 0.0, 0.0, 0.0, 0.0, constants, True,
                row_scratch, None, rkey, 0)
        h2 = 0.0
        for c in range(rank):
            h2 += state[c] * state[c]
        for j in range(m):
            h2 += residual_diag[j] * beta[j] * beta[j]
        if h2 < h2_min:
            h2 = h2_min
        elif h2 > h2_max:
            h2 = h2_max
        h2_path[it] = h2
    return beta, h2_path[-1], sums[:, 1], means, second, state, h2_path


_lowrank_chunk_jit = _jit_point_normal_dependency(_lowrank_chunk)


def _funct_chunk(corr, beta_hat, n, p_j, slab_j, h2_min, h2_max,
                 n_sweeps, seed, init_beta, rb_in, resync, pip_trace,
                 scale, workspace, row_spans=None):
    return _dense_chunk_jit(
        corr, beta_hat, n, p_j, slab_j, h2_min, h2_max, n_sweeps, seed,
        init_beta, rb_in, resync, pip_trace, scale, workspace, row_spans)


def _funct_chunk_lowrank(U, factor_scale, residual_diag, beta_hat, n, p_j,
                         slab_j, h2_min, h2_max, n_sweeps, seed, init_beta,
                         s_in, resync, pip_trace, workspace):
    is_int8 = U.dtype == np.int8
    return _lowrank_chunk_routed_jit(
        U, factor_scale, residual_diag, beta_hat, n, p_j, slab_j, h2_min,
        h2_max, n_sweeps, seed, init_beta, s_in, resync, pip_trace, workspace,
        is_int8, is_int8 and _lr8_f32_dot_enabled())


def _lowrank_chunk_routed(U, factor_scale, residual_diag, beta_hat, n, p_j,
                          slab_j, h2_min, h2_max, n_sweeps, seed, init_beta,
                          s_in, resync, pip_trace, workspace, is_int8, f32_dot=False):
    """One bounded widening policy for single blocks and native block groups.

    ``f32_dot`` (int8 factors only, read once per call by the Python driver
    from :func:`ldpred3._kernels._lr8_f32_dot_enabled`) selects the float32
    projection; it reads int8 directly, so it never widens the whole factor.
    """
    rank = U.shape[1]
    if f32_dot:
        if workspace.factor_row.size >= rank:
            return _lowrank_chunk_jit(
                U, factor_scale, residual_diag, beta_hat, n, p_j, slab_j, h2_min,
                h2_max, n_sweeps, seed, init_beta, s_in, resync, pip_trace, workspace,
                workspace.factor_row[:rank], True)
        return _lowrank_chunk_jit(
            U, factor_scale, residual_diag, beta_hat, n, p_j, slab_j, h2_min,
            h2_max, n_sweeps, seed, init_beta, s_in, resync, pip_trace, workspace,
            None, True)
    if (is_int8 and _WHOLE_MIN_RANK <= rank < _WHOLE_MAX_RANK
            and U.size <= workspace.factor_row.size):
        wide = workspace.factor_row[:U.size].reshape(U.shape)
        _widen_factor_jit(U, wide)
        return _lowrank_chunk_jit(
            wide, factor_scale, residual_diag, beta_hat, n, p_j, slab_j, h2_min,
            h2_max, n_sweeps, seed, init_beta, s_in, resync, pip_trace, workspace, None,
            False)
    row_scratch = workspace.factor_row[:rank] if is_int8 and rank >= _WHOLE_MIN_RANK else None
    return _lowrank_chunk_jit(
        U, factor_scale, residual_diag, beta_hat, n, p_j, slab_j, h2_min,
        h2_max, n_sweeps, seed, init_beta, s_in, resync, pip_trace, workspace, row_scratch,
        False)


def _widen_factor(U, out):
    for j in range(U.shape[0]):
        for r in range(U.shape[1]):
            out[j, r] = U[j, r]


_widen_factor_jit = _jit_point_normal_dependency(_widen_factor)
_lowrank_chunk_routed_jit = _jit_point_normal_dependency(_lowrank_chunk_routed)


def _funct_execution(ncores, n_chains, n_blocks, fused, lockstep=False, *, rust_blocks=0,
                     max_workers=None):
    """Spend a total core budget on chains first, then independent LD blocks.

    Chain workers are Python threads over GIL-free kernels; a chain with one
    block thread never enters Numba's pool, so ``NUMBA_NUM_THREADS`` bounds
    only the pooled block threads (``max(1, budget // workers)`` per chain),
    never how many chains run at once. Each concurrent chain holds its own
    scratch, so memory scales with ``workers``.

    With ``lockstep`` the workers are groups of up to four chains: a group's
    block threads sweep all its chains at once, and its chains run their
    annotation updates concurrently (``lockstep_concurrent_chains``) unless
    that would enter Numba parallel regions from several threads on the
    workqueue layer. ``max_workers`` caps the concurrent workers (the groups
    a memory limit admits) before the threads are split among them.
    """
    compiled = hasattr(_lowrank_chunk_jit, "py_func")
    if not compiled:
        # Rayon can share rows and distribute blocks even with NumPy map updates.
        threads = min(ncores, rust_blocks) if rust_blocks else 1
        return dict(workers=1, block_threads_per_chain=threads, fused_blocks=bool(rust_blocks),
                    rust_threads_per_chain=threads if rust_blocks else 0,
                    threading_layer=None, lockstep=lockstep, lockstep_concurrent_chains=False,
                    singleton_fallback=bool(lockstep and n_chains % _LOCKSTEP_SLOTS == 1))
    import numba
    budget = min(ncores, int(numba.config.NUMBA_NUM_THREADS))
    units = -(-n_chains // _LOCKSTEP_SLOTS) if lockstep else n_chains
    workers = min(units, ncores)
    if max_workers is not None:
        workers = max(1, min(workers, max_workers))
    threads = min(n_blocks, max(1, budget // workers)) if fused else 1
    # Rust blocks run on their own Rayon pool, which neither NUMBA_NUM_THREADS
    # nor the Numba threading layer constrains (auto --infer --rust likewise
    # splits the whole ncores). block_threads_per_chain stays the Numba mask.
    rust_threads = min(rust_blocks, max(1, ncores // workers)) if rust_blocks else 0
    layer = None
    if threads > 1:
        numba.get_num_threads()  # Resolve the backend before launching workers.
        layer = numba.threading_layer()
        if workers > 1 and layer not in ("omp", "tbb"):
            # workqueue cannot enter parallel regions from concurrent chains.
            threads = 1
    return dict(workers=workers, block_threads_per_chain=threads,
                rust_threads_per_chain=rust_threads,
                fused_blocks=bool(fused), threading_layer=layer,
                lockstep=bool(lockstep),
                lockstep_concurrent_chains=bool(
                    lockstep and (threads == 1 or layer in ("omp", "tbb"))),
                singleton_fallback=bool(
                    lockstep and n_chains % _LOCKSTEP_SLOTS == 1))


@contextlib.contextmanager
def _funct_thread_mask(ncores):
    """A thread owns its Numba mask; restore it even after a failed fit."""
    if not hasattr(_lowrank_chunk_jit, "py_func"):
        yield
        return
    import numba
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(ncores)
        yield
    finally:
        numba.set_num_threads(previous)


def _prepare_funct_groups(blks, skip=()):
    """Group contiguous blocks by compiled array type, retaining source slots.

    Factors and dense LD remain views of their native payload. An arbitrary
    index cover returns None (the Python block driver). The global h2 sum
    always uses source slots, never group order or worker completion order.
    """
    if len(skip) == len(blks):
        return []
    if (not hasattr(_lowrank_chunk_jit, "py_func")
            or any(not isinstance(b[3], slice) for i, b in enumerate(blks) if i not in skip)):
        return None
    from numba.typed import List
    grouped = {}
    for slot, (kind, ld, idx, selector, scale) in enumerate(blks):
        if slot in skip:
            continue
        payload = ld.U if kind == "lr" else ld
        key = (kind, payload.dtype.str, payload.flags.c_contiguous,
               payload.flags.f_contiguous, payload.flags.writeable)
        grouped.setdefault(key, []).append(slot)
    groups = []
    for key, slots in grouped.items():
        lowrank = key[0] == "lr"
        payloads = [blks[i][1].U if lowrank else blks[i][1] for i in slots]
        groups.append(dict(
            lowrank=lowrank, payloads=List(payloads),
            row_spans=None,
            starts=np.asarray([blks[i][3].start for i in slots], dtype=np.int64),
            sizes=np.asarray([blks[i][2].size for i in slots], dtype=np.int64),
            slots=np.asarray(slots, dtype=np.int64),
            scales=np.asarray([float(blks[i][1].scale) if lowrank else blks[i][4]
                               for i in slots]),
            residuals=List([blks[i][1].residual_diag for i in slots]) if lowrank else None,
            int8=payloads[0].dtype == np.int8,
            ranks=np.asarray([p.shape[1] for p in payloads]) if lowrank else None))
    _schedule_funct_groups(groups, 1)
    return groups


def _prepare_funct_spans(blks, groups, n_sweeps):
    """Bind read-only D8 bounds once per fit, shared across chunks and chains."""
    spans = _prepare_d8_spans((ld for kind, ld, *_ in blks if kind != "lr"), n_sweeps)
    if spans and groups is not None:
        for group in groups:
            if group["int8"] and not group["lowrank"]:
                group["row_spans"] = _group_d8_spans(
                    [spans.get(id(blks[i][1])) for i in group["slots"]])
    return spans


def _schedule_funct_groups(groups, nbins):
    """Give each group a cost-balanced bin per block thread (genomic order at one).

    Numba hands each thread an equal-count contiguous run of ``prange``
    iterations, so over blocks in genomic order the thread holding the first
    chromosomes carries most of the work (1.44x the mean on HapMap3+ LR8 at
    two threads). One LPT bin per thread, as auto does, balances it; blocks
    are independent, so the schedule changes no result.
    """
    from ._kernels import _balanced_bins, _block_costs
    for group in groups:
        count = group["sizes"].size
        if nbins > 1:
            group["order"], group["bounds"] = _balanced_bins(
                _block_costs(group["sizes"], group["ranks"]), nbins)
        else:
            group["order"] = np.arange(count, dtype=np.int64)
            group["bounds"] = np.arange(count + 1, dtype=np.int64)


def _store_block_chunk(answer, slot, start, stop, curr, states, pip_sum,
                       mean_sum, second_sum, h2_paths, add, direct, retain):
    """Consume workspace views before this worker reuses its scratch."""
    beta, _h2, ps, means, second, state, path = answer
    curr[start:stop] = beta
    states[slot][:] = state
    if add:
        pip_sum[start:stop] += ps
    else:
        pip_sum[start:stop] = ps
    if direct:
        if retain:
            mean_sum[start:stop] += means
            second_sum[start:stop] += second
    elif add:
        mean_sum[start:stop] += means
        second_sum[start:stop] += second
    else:
        mean_sum[start:stop] = means
        second_sum[start:stop] = second
    h2_paths[slot, :path.size] = path


_store_block_chunk_jit = _jit_point_normal_dependency(_store_block_chunk)


def _dense_blocks_chunk(payloads, starts, sizes, slots, scales, order, bounds,
                         beta_hat, n, p, slab, curr, states, seeds, ns, resync,
                         traces, workspaces, pip_sum, mean_sum, second_sum,
                         h2_paths, add, direct, retain, block_spans=None):
    # Bin t sweeps blocks order[bounds[t]:bounds[t + 1]] (see
    # _schedule_funct_groups); a block's result never depends on its bin.
    for t in prange(bounds.shape[0] - 1):
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            slot = slots[b]
            start, stop = starts[b], starts[b] + sizes[b]
            sl = slice(start, stop)
            workspace = workspaces[_get_thread_id()]
            answer = _dense_chunk_jit(
                payloads[b], beta_hat[sl], n[slot:slot + 1], p[sl],
                slab if slab.size == 1 else slab[sl], 0., 1e9,
                ns, seeds[slot], curr[sl], states[slot], resync, traces[slot][:ns],
                scales[b], workspace, _block_row_spans_jit(block_spans, b))
            _store_block_chunk_jit(answer, slot, start, stop, curr, states,
                                   pip_sum, mean_sum, second_sum, h2_paths, add, direct, retain)


def _lowrank_blocks_chunk(payloads, residuals, starts, sizes, slots, scales,
                           order, bounds, is_int8, f32_dot, beta_hat, n, p, slab,
                           curr, states, seeds, ns, resync, traces, workspaces,
                           pip_sum, mean_sum, second_sum, h2_paths, add, direct,
                           retain):
    for t in prange(bounds.shape[0] - 1):
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            slot = slots[b]
            start, stop = starts[b], starts[b] + sizes[b]
            sl = slice(start, stop)
            workspace = workspaces[_get_thread_id()]
            answer = _lowrank_chunk_routed_jit(
                payloads[b], scales[b], residuals[b], beta_hat[sl],
                n[slot:slot + 1], p[sl], slab if slab.size == 1 else slab[sl],
                0., 1e9, ns, seeds[slot], curr[sl], states[slot],
                resync, traces[slot][:ns], workspace, is_int8, f32_dot)
            _store_block_chunk_jit(answer, slot, start, stop, curr, states,
                                   pip_sum, mean_sum, second_sum, h2_paths, add, direct, retain)


_dense_blocks_chunk_jit = _jit_point_normal_dependency(_dense_blocks_chunk)
_dense_blocks_chunk_parallel = _jit_point_normal_dependency(_dense_blocks_chunk, parallel=True)
_lowrank_blocks_chunk_jit = _jit_point_normal_dependency(_lowrank_blocks_chunk)
_lowrank_blocks_chunk_parallel = _jit_point_normal_dependency(_lowrank_blocks_chunk, parallel=True)


def _run_funct_groups(groups, beta_hat, n, p, slab, curr, states, seeds, ns,
                       resync, traces, workspaces, pip_sum, mean_sum,
                       second_sum, h2_paths, add, parallel, direct=False, retain=False):
    """One native call per storage type, including on the serial path.

    ``n`` holds one value per source block; a uniform ``slab`` has length one.
    The float32 LR8 dot is read from the environment here, per call, as
    auto's drivers do.
    """
    dense = _dense_blocks_chunk_parallel if parallel else _dense_blocks_chunk_jit
    lowrank = _lowrank_blocks_chunk_parallel if parallel else _lowrank_blocks_chunk_jit
    tail = (beta_hat, n, p, slab, curr, states, seeds, ns, resync,
            traces, workspaces, pip_sum, mean_sum, second_sum, h2_paths,
            add, direct, retain)
    f32_dot = _lr8_f32_dot_enabled()
    for group in groups:
        args = (group["starts"], group["sizes"], group["slots"], group["scales"],
                group["order"], group["bounds"])
        if group["lowrank"]:
            lowrank(group["payloads"], group["residuals"], *args, group["int8"],
                    bool(group["int8"] and f32_dot), *tail)
        else:
            dense(group["payloads"], *args, *tail, group["row_spans"])


def _sum_block_paths(paths, out):
    """Strict source-order reduction of independent block quadratic forms."""
    out[:] = 0.0
    for b in range(paths.shape[0]):
        for t in range(out.size):
            out[t] += paths[b, t]


_sum_block_paths_jit = _jit_point_normal_dependency(_sum_block_paths)


# --------------------------------------------------------------------------- #
# Lockstep chains on LR8 blocks
# --------------------------------------------------------------------------- #
_LockstepWorkspace = namedtuple("_LockstepWorkspace", (
    "log_odds log_prior constants s32 row"))


def _make_lockstep_workspace(kmax, rmax, uniform_slab):
    """Per-thread scratch of one lockstep group, sized to its widest LR8 block.

    Only each chain's prior log-odds and slab constants for the block, the
    float32 score copies and one widened row: the chunk sums go straight into
    the chains' arrays (see :func:`_lockstep_lr8_chunk`).
    """
    C = _LOCKSTEP_SLOTS
    return _LockstepWorkspace(
        np.empty((C, kmax)), np.empty((kmax, 2)),
        np.empty((C, 5, 1 if uniform_slab else kmax)),
        np.zeros((C, rmax), dtype=np.float32), np.empty(rmax, dtype=np.float32))


def _lockstep_lr8_sweep(U, factor_scale, residual_diag, beta_hat, betas, scores,
                        pip_sum, mean_sum, second_sum, moments, log_odds,
                        constants, rkeys, active, trace, it, s32, row):
    """One funct sweep of an int8 LR8 block for up to four chains at once.

    Row ``ch`` of ``betas`` (each chain's effects on the block), ``scores``
    (``factor_scale * U.T @ betas[ch]``), the chunk sums and the prior arrays
    belongs to chain slot ``ch``. Each int8 row is converted to float32 once
    and feeds four interleaved float32 projections against the chains' score
    copies in ``s32`` (``(4, >= rank)``, C-contiguous; inactive slots stay
    zero). Per chain, everything else is
    :func:`ldpred3._point_normal._point_normal_sweep_lowrank` as funct calls it
    under ``f32_dot`` and counter draws: the same conditional, ``u < PIP``
    inclusion, float64 score updates (a changed row widened once into ``row``)
    and Rao-Blackwell sums, added straight into ``pip_sum`` and (when
    ``moments``) ``mean_sum``/``second_sum``. A slot never reads another
    slot's values.
    """
    k = beta_hat.shape[0]
    r = U.shape[1]
    ncols = constants.shape[2]
    s0 = s32[0]
    s1 = s32[1]
    s2 = s32[2]
    s3 = s32[3]
    traced = trace.shape[1] > 0
    for j in range(k):
        a0 = np.float32(0.0)
        a1 = np.float32(0.0)
        a2 = np.float32(0.0)
        a3 = np.float32(0.0)
        for c in range(r):
            x = np.float32(U[j, c])
            a0 += x * s0[c]
            a1 += x * s1[c]
            a2 += x * s2[c]
            a3 += x * s3[c]
        widened = False
        cj = 0 if ncols == 1 else j
        for ch in range(_LOCKSTEP_SLOTS):
            if not active[ch]:
                continue
            acc32 = a0 if ch == 0 else a1 if ch == 1 else a2 if ch == 2 else a3
            old = betas[ch, j]
            rb_j = np.float64(acc32) * factor_scale
            rb_j += residual_diag[j] * old
            residual = beta_hat[j] - rb_j + old
            mean_multiplier1 = constants[ch, 0, cj]
            variance1 = constants[ch, 1, cj]
            sd1 = constants[ch, 2, cj]
            log_penalty1 = constants[ch, 3, cj]
            half_quad1 = constants[ch, 4, cj]
            posterior_mean = mean_multiplier1 * residual
            postp = _stable_postp_jit(
                log_odds[ch, j] + log_penalty1 - half_quad1 * residual * residual)
            pip_sum[ch, j] += postp
            if moments:
                mean_sum[ch, j] += postp * posterior_mean
                second_sum[ch, j] += postp * (posterior_mean * posterior_mean
                                              + variance1)
            if traced:
                trace[ch, it, j] = postp
            if _ctr_uniform(rkeys[ch], j) < postp:
                new = posterior_mean + _ctr_normal(rkeys[ch], j) * sd1
            else:
                new = 0.0
            delta = new - old
            if delta != 0.0:
                if not widened:
                    for c in range(r):
                        row[c] = U[j, c]
                    widened = True
                fd = factor_scale * delta
                for c in range(r):
                    scores[ch, c] += row[c] * fd
                    s32[ch, c] = scores[ch, c]
                betas[ch, j] = new


# Fast math, as for the shared low-rank sweep: the projections are the sweep.
_lockstep_lr8_sweep_jit = _jit_point_normal_dependency(
    _lockstep_lr8_sweep, fastmath=True)


def _lockstep_lr8_chunk(U, factor_scale, residual_diag, beta_hat, n, p, slab,
                        ns, seeds, betas, scores, resync, trace, active, ws,
                        h2_paths, pip_sum, mean_sum, second_sum, moments):
    """``ns`` sweeps of one LR8 block for a lockstep group, stored per chain.

    The per-chain twin of :func:`_lowrank_chunk` plus :func:`_store_block_chunk`
    on the traced path (the only one lockstep runs, with ``add``): ``betas``
    and ``scores`` (rows per slot) are updated in place, each chain keys sweep
    ``it`` with ``_ctr_sweep_key(seeds[ch], it)``, the PIP sums (and, when
    ``moments``, the mean and second-moment sums) are added straight into the
    chain's slices, and the clipped ``h2`` path lands in ``h2_paths``.
    Summing sweep by sweep rather than per chunk moves only rounding.
    """
    k = beta_hat.shape[0]
    r = U.shape[1]
    C = _LOCKSTEP_SLOTS
    log_odds = ws.log_odds[:, :k]
    prior = ws.log_prior[:k]
    constants = ws.constants[:, :, :min(k, ws.constants.shape[2])]
    # The full-width score copies, not a column slice: C-contiguous rows keep
    # the interleaved projections vectorised (a slice is strided to Numba).
    s32 = ws.s32
    row = ws.row
    rkeys = np.zeros(C, dtype=np.uint64)
    for ch in range(C):
        if not active[ch]:
            for c in range(r):
                s32[ch, c] = 0.0
            continue
        _fill_constants_jit(n, p[ch], slab[ch], prior, constants[ch])
        for j in range(k):
            log_odds[ch, j] = prior[j, 0] - prior[j, 1]
        if resync:
            for c in range(r):
                scores[ch, c] = 0.0
            for j in range(k):
                bj = betas[ch, j]
                if bj != 0.0:
                    fb = factor_scale * bj
                    for c in range(r):
                        scores[ch, c] += U[j, c] * fb
        for c in range(r):
            s32[ch, c] = scores[ch, c]
    for it in range(ns):
        for ch in range(C):
            if active[ch]:
                rkeys[ch] = _ctr_sweep_key(seeds[ch], it)
        _lockstep_lr8_sweep_jit(U, factor_scale, residual_diag, beta_hat, betas,
                                scores, pip_sum, mean_sum, second_sum, moments,
                                log_odds, constants, rkeys, active, trace, it,
                                s32, row)
        for ch in range(C):
            if not active[ch]:
                continue
            h2 = 0.0
            for c in range(r):
                h2 += scores[ch, c] * scores[ch, c]
            for j in range(k):
                h2 += residual_diag[j] * betas[ch, j] * betas[ch, j]
            if h2 < 0.0:
                h2 = 0.0
            elif h2 > 1e9:
                h2 = 1e9
            h2_paths[ch, it] = h2


_lockstep_lr8_chunk_jit = _jit_point_normal_dependency(_lockstep_lr8_chunk)


def _lockstep_lr8_blocks(payloads, residuals, starts, sizes, slots, scales,
                         order, bounds, beta_hat, n, p, slab, betas, states,
                         seeds, ns, resync, traces, workspaces, active,
                         h2_paths, pip_sum, mean_sum, second_sum, moments):
    """Every LR8 block of a lockstep group, one cost-balanced bin per ``prange`` step.

    Genome arrays are ``(slots, m)``; ``states[b]`` is block ``b``'s
    ``(slots, rank)`` score array, ``seeds`` is ``(slots, source blocks)``,
    ``traces[b]`` is ``(slots, sweeps, k)`` (or empty) and ``h2_paths`` is
    ``(slots, source blocks, sweeps)``. ``moments`` is whether this chunk
    adds to the mean and second-moment sums (the per-chain store's
    ``not direct or retain``). Blocks write disjoint slices, so the schedule
    changes no result.
    """
    for t in prange(bounds.shape[0] - 1):
        ws = workspaces[_get_thread_id()]
        for q in range(bounds[t], bounds[t + 1]):
            b = np.int64(order[q])
            slot = slots[b]
            start, stop = starts[b], starts[b] + sizes[b]
            _lockstep_lr8_chunk_jit(
                payloads[b], scales[b], residuals[b], beta_hat[start:stop],
                n[slot:slot + 1], p[:, start:stop],
                slab if slab.shape[1] == 1 else slab[:, start:stop], ns,
                seeds[:, slot], betas[:, start:stop], states[b], resync,
                traces[b], active, ws, h2_paths[:, slot, :ns],
                pip_sum[:, start:stop], mean_sum[:, start:stop],
                second_sum[:, start:stop], moments)


_lockstep_lr8_blocks_jit = _jit_point_normal_dependency(_lockstep_lr8_blocks)
_lockstep_lr8_blocks_parallel = _jit_point_normal_dependency(
    _lockstep_lr8_blocks, parallel=True)
