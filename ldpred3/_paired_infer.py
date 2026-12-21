"""Two independent marginal posteriors sharing the unused lanes of an LR8 sweep."""
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path

import numpy as np

from . import infer
from ._kernels import (_LOCKSTEP_SLOTS, _lockstep_eligible,
                       _underdispersion_reported)
from .ld_repr import LowRankLD


def _pair_workers(work, context, ncores, corr):
    """Budget the two raw sample filesets and the extra simultaneously live state."""
    from numba import config
    m, chains = len(context["beta_hat"]), len(work)
    if work[0][2] is not None:
        try:
            # Each trait pools its own draws later. Only scratch is doubled.
            infer._infer_r2_resource_preflight(
                m, 2 * chains, context["num_iter"], context["sample_every"], ncores,
                dense=False, scratch_path=Path(work[0][2]).parent,
                burn_in=context["burn_in"], burnin_sample_every=context["burnin_sample_every"],
                estimate_r2=False)
        except (OSError, MemoryError):
            return 0
    # Pending chain averages, two input rows of effects and N, and the
    # second fit's working vectors. A non-native dense LD input is converted
    # to D32 by each fit. Native D32, D8 and LR8 are shared views.
    extra = (chains + 6) * 8 * m + sum(x.nbytes for x in context["d8_spans"].values())
    extra += sum(4 * np.size(R) for R, _ in corr if not isinstance(R, LowRankLD)
                 and (np.asarray(R).dtype not in (np.int8, np.float32)
                      or not np.asarray(R).flags.c_contiguous))
    groups = 2 * chains // _LOCKSTEP_SLOTS
    workers = min(ncores, groups, config.NUMBA_NUM_THREADS) if infer._infer_block_threads_available() else 1
    while workers:
        live = min(2 * chains, _LOCKSTEP_SLOTS * workers)
        added = infer._token_chain_extra_bytes(context["blocks"], m, live,
                                              min(chains, _LOCKSTEP_SLOTS * workers), 0)
        if infer._token_schedule_fits(extra + added):
            break
        workers -= 1
    return workers


def _paired_groups(prepared, ncores, workers):
    from numba import config, get_num_threads, threading_layer
    work, contexts, reporters = zip(*prepared)
    # In each fit only the last two lanes are empty. Keep its full groups
    # together and fuse its final two chains with the other trait's two.
    chains = len(work[0])
    tail = chains - _LOCKSTEP_SLOTS // 2
    groups = [[(t, c) for c in range(i, i + _LOCKSTEP_SLOTS)]
              for t in range(2) for i in range(0, tail, _LOCKSTEP_SLOTS)]
    groups.append([(t, c) for t in range(2) for c in range(tail, chains)])
    groups.sort(key=lambda group: max(work[t][c][0] for t, c in group), reverse=True)
    threads = infer._infer_block_threads_per_chain(ncores, workers, workers > 1, True)
    widths = [threads] * len(groups)
    if workers == len(groups):
        get_num_threads()
        if threading_layer() in ("omp", "tbb"):
            spare = min(ncores, config.NUMBA_NUM_THREADS) % workers
            for i in range(spare):
                widths[i] += 1

    data = {name: np.stack([w[name] for w in contexts]) for name in ("beta_hat", "n")}
    halt = np.zeros(1, dtype=np.int64)
    def run(job, _):
        group, width = job
        owners = [contexts[t] for t, c in group]
        common = dict(owners[0], chain_ncores=width, core_tokens=None, halt=halt)
        traits = None
        if group[0][0] != group[-1][0]:
            traits = np.array([t for t, c in group], dtype=np.int64)
            common.update(data)
        return infer._chain_group_run_in_context(
            [work[t][c] for t, c in group], common, slot_contexts=owners, traits=traits)

    def report(_):
        for w, reporter in zip(contexts, reporters):
            counter = w["sweep_counter"]
            if counter is not None:
                reporter(np.count_nonzero(counter >= w["burn_in"] + w["num_iter"]))

    jobs = list(zip(groups, widths))
    progress = report if any(w["sweep_counter"] is not None for w in contexts) else None
    # Each trait's ldpred3_auto_infer generator has already issued its
    # under-dispersion warning, if any, before yielding its work.
    with _underdispersion_reported():
        if workers == 1 and progress is None:
            batches = [run(job, None) for job in jobs]
        else:
            batches = infer._run_chain_threads(jobs, ncores, {"halt": halt}, runner=run,
                                               max_workers=workers, on_tick=progress, on_done=progress)
    results = [[None] * chains for _ in contexts]
    for group, batch in zip(groups, batches):
        for (t, c), result in zip(group, batch):
            results[t][c] = result
    execution = dict(cross_trait_lockstep=True, groups_per_pair=len(groups),
                     chain_workers=workers, block_threads_requested=max(widths),
                     core_tokens=False, singleton_fallback=False)
    return results, execution


def iter_auto_infer_pair(corr, beta_hats, n_effs, *, seeds, ncores=1, progress=None, **options):
    """Yield two ordinary InferResults in input order on the same SNPs and LD.

    Each GWAS has its own effects, scalar or per-SNP N, seed, chains, filtering
    and diagnostics. Sampler options are common. A progress callback receives
    (zero-based trait, event). Consume one result at a time to bound draw
    memory. Closing the iterator early releases both temporary sample directories.
    With the private disk-backed draws option, a yielded draw reader owns its
    directory and the caller closes it after use.

    With 4k+2 chains per trait on compiled LR8, two half groups share one
    factor pass. Other layouts, stopping rules and tight resource budgets use
    the ordinary marginal fits. Actual sharing is recorded in sampling.execution.
    """
    if "seed" in options:
        raise ValueError("pass one seed per GWAS as seeds=(seed1, seed2), not seed=")
    try:
        sizes = [len(x) for x in (beta_hats, n_effs, seeds)]
    except TypeError:
        sizes = None
    if sizes != [2, 2, 2]:
        raise ValueError("paired inference needs two GWAS, two sample sizes and two seeds")
    args = [dict(options, ncores=ncores, seed=seeds[t],
                 progress=partial(progress, t) if progress is not None else None) for t in range(2)]
    chains = options.get("n_chains", infer.DEFAULT_INFER_CHAINS)
    pair = (isinstance(chains, (int, np.integer)) and chains % _LOCKSTEP_SLOTS == 2
            and not options.get("stop_on_convergence") and not options.get("estimate_alpha")
            and options.get("shrink_corr", 1.) == 1. and isinstance(corr, (list, tuple))
            and options.get("lr8_score_bits") is None and _lockstep_eligible(corr))
    if not pair:
        for t in range(2):
            yield infer.ldpred3_auto_infer(corr, beta_hats[t], n_effs[t], **args[t])
        return
    with ExitStack() as stack:
        def prepare(t):
            fit = stack.enter_context(closing(infer.ldpred3_auto_infer.__wrapped__(
                corr, beta_hats[t], n_effs[t], **args[t])))
            return fit, next(fit)
        left, first = prepare(0)
        ncores = int(ncores)  # validated by the first fit
        workers = _pair_workers(first[0], first[1], ncores, corr)
        if not workers:
            yield infer._finish_inference(left)
            yield infer.ldpred3_auto_infer(corr, beta_hats[1], n_effs[1], **args[1])
            return
        right, second = prepare(1)
        results, execution = _paired_groups((first, second), ncores, workers)
        for fit in (left, right):
            yield infer._finish_inference(fit, (results.pop(0), execution))
