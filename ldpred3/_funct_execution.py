"""Memory decisions for functional-chain batching, independent of the model.

The allowance covers genome state, PIP diagnostics and block traces. LD,
annotation designs/workspaces, kernel scratch, scalar traces and the runtime
are outside it: this is a batching allowance, not a process RSS limit.
"""

DEFAULT_LOCKSTEP_MAX_BYTES = 512 * 1024**2
_LOCKSTEP_SLOTS = 4
_PIP_TRACE_MAX_SWEEPS = 8


def lockstep_state_bytes(blocks, m, chunk, learn_variance, slots=_LOCKSTEP_SLOTS):
    """Conservative live-state allowance for a group of functional chains.

    Charge all four slots, including a partially occupied final group. The
    genome allowance includes retained moments and five diagnostic vectors
    per chain; the pooled summaries remain live while a group is sampled.
    """
    state = sum(R.U.shape[1] if kind == "lr" else idx.size
                for kind, R, idx, _selector, _scale in blocks)
    return lockstep_geometry_bytes(m, state, len(blocks), chunk, learn_variance, slots)


def lockstep_geometry_bytes(m, state, n_blocks, chunk, learn_variance,
                            slots=_LOCKSTEP_SLOTS):
    # LR8 traces are group arrays. Every other block has a private trace
    # for each member. Allow for the full genome in every slot.
    per_chain = ((168 + 8 * bool(learn_variance)) * m + 8 * state
                 + n_blocks * (8 * chunk + 4)
                 + 4 * min(_PIP_TRACE_MAX_SWEEPS, chunk) * m)
    return int(slots * per_chain + 80 * m)


def bound_lockstep(execution, blocks, m, chunk, learn_variance, max_bytes, replan=None):
    """Limit concurrent groups; return the decision for result provenance.

    The four-way kernel has fixed-width arrays, so a group that cannot fit
    falls back to ordinary chains instead of claiming a smaller allocation.
    Ordinary-chain scheduling is selected by the caller. When fewer groups
    fit than were planned, ``replan(workers)`` returns the execution for the
    admitted count, so the threads are split among the groups that run.
    """
    plan = dict(max_bytes=max_bytes, estimated_state_bytes=0,
                batch_size=0, workers=0, enabled=False,
                reason="disabled or ineligible for compiled chain batching")
    if not execution["lockstep"]:
        return plan
    size = lockstep_state_bytes(blocks, m, chunk, learn_variance)
    requested = execution["workers"]
    workers = min(requested, max_bytes // size)
    plan.update(estimated_state_bytes=size * max(1, workers))
    if workers == 0:
        plan["reason"] = "four-slot state exceeds lockstep_max_bytes"
    else:
        if replan is not None and workers < requested:
            execution.update(replan(workers))
        execution["workers"] = workers
        plan.update(enabled=True, workers=workers, batch_size=4,
                    reason="eligible" if workers == requested else "memory-limited workers")
    return plan
