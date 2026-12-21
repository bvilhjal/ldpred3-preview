"""Ordered thread pool for the post-sampling passes over LD blocks.

After multi-chain inference, three passes read every LD block once more: the
fitted-effect chain QC, the predictive-r2 cross products and the
per-chromosome model h2. Each block's work is independent and runs in NumPy
casts and BLAS products that release the GIL, so it can use the cores the
chains just left. Only the folding of per-block results into cross-block
accumulators is order dependent (float32 ``+=``), and that stays on the
calling thread, strictly in block order. A pooled pass therefore hands every
accumulator the same operands in the same order as a serial loop, and its
result is bit-identical to it.
"""

from __future__ import annotations

from collections import deque

#: Share of the process memory pool (``available_memory_bytes``) that blocks
#: in flight may hold at once. One block is always admitted, so a block wider
#: than the budget still runs, alone, exactly as the serial pass would.
_POOL_MEMORY_FRACTION = 0.125
#: Budget when no memory limit is observable.
_POOL_FALLBACK_BYTES = 1 << 30
#: Completed-but-unfolded plus running blocks, per worker. Folding is in order,
#: so a slow wide block would otherwise let an unbounded backlog accumulate.
_IN_FLIGHT_PER_WORKER = 2


def block_pool_workers(ncores, n_items):
    """Threads for one post-sampling block pass, or 1 to stay serial.

    ``min(ncores, n_items)``, gated like the other BLAS block pools
    (:func:`ldpred3.ld._blas_pool_safe`): pool only over single-threaded,
    reentrant BLAS, so a pooled pass neither oversubscribes a threaded BLAS nor
    risks non-reentrant OpenMP OpenBLAS. Otherwise the pass runs serially.
    """
    try:
        workers = min(int(ncores), int(n_items))
    except (TypeError, ValueError):
        return 1
    if workers < 2:
        return 1
    from .ld import _blas_pool_safe          # local: keeps this import light
    return workers if _blas_pool_safe(lowrank=False) else 1


def block_pool_budget_bytes():
    """Bytes that blocks in flight may hold together (see the module constants)."""
    from ._memory_guard import available_memory_bytes
    try:
        available = available_memory_bytes()
    except (OSError, ValueError):            # pragma: no cover - defensive
        available = None
    if not available:
        return _POOL_FALLBACK_BYTES
    return max(1, int(int(available) * _POOL_MEMORY_FRACTION))


def ordered_block_map(work, items, fold, *, workers, cost=None, budget=None,
                      max_in_flight=None):
    """Call ``fold(i, work(items[i]))`` for every item, folding in input order.

    ``work`` runs on up to ``workers`` threads; ``fold`` always runs on the
    calling thread, in index order, so progress callbacks and order-dependent
    accumulation need no locking. At most ``2 * workers`` items (or
    ``max_in_flight``, if smaller; at least one) are in flight (submitted and
    not yet folded), and their ``cost(item)`` byte estimates together stay
    within ``budget`` (default :func:`block_pool_budget_bytes`) except that one
    item is always admitted. An exception from ``work`` is raised when its
    item's turn to fold comes, so a serial loop's error precedence is kept;
    unstarted items are then cancelled and running ones are waited for before
    this returns, so no worker outlives the caller's buffers.
    With ``workers <= 1`` this is a plain loop on the calling thread.
    """
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        for index, item in enumerate(items):
            fold(index, work(item))
        return
    from concurrent.futures import ThreadPoolExecutor

    costs = [0 if cost is None else max(0, int(cost(item))) for item in items]
    limit = block_pool_budget_bytes() if budget is None else int(budget)
    limit_items = _IN_FLIGHT_PER_WORKER * int(workers)
    if max_in_flight is not None:
        limit_items = min(limit_items, int(max_in_flight))
    max_in_flight = max(1, limit_items)
    with ThreadPoolExecutor(max_workers=int(workers)) as executor:
        pending = deque()
        held = 0
        next_index = 0
        try:
            while pending or next_index < len(items):
                while (next_index < len(items)
                       and len(pending) < max_in_flight
                       and (not pending
                            or held + costs[next_index] <= limit)):
                    pending.append((next_index, executor.submit(
                        work, items[next_index])))
                    held += costs[next_index]
                    next_index += 1
                index, future = pending.popleft()
                result = future.result()
                held -= costs[index]
                del future
                fold(index, result)
                del result
        finally:
            # Leaving the executor joins running workers; do not start more.
            for _index, future in pending:
                future.cancel()
