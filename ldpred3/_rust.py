"""Optional native point-normal sweeps on D8, D32 and contiguous LR8."""
from __future__ import annotations

from functools import partial
import warnings

import numpy as np


def require_rust(bits, method="auto", global_hyper=True):
    """Load the matching companion only for fits that select it."""
    if not isinstance(bits, (int, np.integer)) or bits not in (8, 16):
        raise ValueError("lr8_score_bits must be 8 or 16")
    if method not in ("auto", "funct") or (method == "auto" and not global_hyper):
        raise ValueError("--rust requires funct or auto with global hyperparameters")
    try:
        import ldpred3_rust
    except (ImportError, OSError) as exc:
        raise ImportError(
            "--rust requires the optional Rust backend. From the LDpred3 checkout "
            "run 'python -m pip install ./native' in this Python environment."
        ) from exc
    # Plans bind their blocks since 0.5.
    if (getattr(ldpred3_rust, "API_VERSION", None) != 2 or
            tuple(int(x) for x in str(getattr(ldpred3_rust, "VERSION", "0.0")).split(".")[:2]) < (0, 5) or
            (method == "funct" and not hasattr(ldpred3_rust, "funct_chunk"))):
        raise ImportError("Rebuild the Rust backend with 'python -m pip install ./native' "
                          "from the matching LDpred3 checkout.")
    return ldpred3_rust


def _native_lr8(ld):
    return ld.is_int8 and ld.U.flags.c_contiguous


def _d8_payload(ld, spans):
    return (ld, np.asarray(() if spans is None else spans, dtype=np.int64).ravel())


def supports_blocks(blocks):
    from .ld_repr import LowRankLD
    return all(not isinstance(r, LowRankLD) or _native_lr8(r) for r, _ in blocks)


def _block_plan(native, threads, bits, costs, blocks=None):
    """Schedule blocks on Rayon workers; optionally bind ``(start, payload)`` blocks.

    A bound plan validates its blocks once (including O(k) D8 row spans) and
    holds the arrays: each sweep re-borrows them, so replace the plan, not an
    array, to change a block. ``LDPRED3_D8_WIDEN`` (and ``_kernels._D8_WIDEN``)
    is read here, once per plan, whereas the Numba drivers read it every sweep.
    Both routes give the same result, so only a change mid-fit differs.
    """
    from ._kernels import _balanced_bins, _d8_widen_enabled
    order, bounds = _balanced_bins(costs, threads)
    worker = np.empty(len(costs), dtype=np.intp)
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        worker[order[lo:hi]] = i
    return native.BlockPlan(threads, bits, _d8_widen_enabled(), worker.tolist(), blocks)


class RustBlocks:
    """A shared LD descriptor per block and a private factor score per chain."""

    def __init__(self, fblocks, row_spans, ncores, bits, chains=1):
        from ._kernels import _block_costs
        native = require_rust(bits)
        self.chains = chains
        self.blocks = []
        self.lr8 = []
        slots, costs = [], []
        kinds = [0, 0, 0]
        for i, (kind, ld, start, size, score, scale) in enumerate(fblocks):
            if kind == 2:
                if not _native_lr8(ld):
                    continue
                scores = [score] + [np.zeros_like(score) for _ in range(1, chains)]
                data = (ld.U, scale, np.ascontiguousarray(ld.residual_diag), scores)
                self.lr8.append((len(slots), scores))
            elif kind == 1:
                data = _d8_payload(ld, row_spans[i])
            else:
                data = ld
            costs.append(_block_costs(size, ld.rank if kind == 2 else None))
            slots.append(i)
            self.blocks.append((start, data))
            kinds[kind] += 1
        self.slots = np.asarray(slots, dtype=np.intp)
        threads = min(ncores, len(slots))
        self.metadata = dict(blocks=len(slots), total_blocks=len(fblocks), threads=threads,
                             d32_blocks=kinds[0], d8_blocks=kinds[1], lr8_blocks=kinds[2],
                             score_bits=int(bits) if kinds[2] else None,
                             kernel=native.INTEGER_KERNEL if kinds[2] else None,
                             chains_per_sweep=chains)
        self.plan = None
        if threads:
            self.plan = _block_plan(native, threads, bits, costs, self.blocks)
        self.counts = np.empty((len(slots), chains), dtype=np.int64)
        self.variances = np.empty((len(slots), chains))
        if not threads:
            warnings.warn("--rust found no D8, D32 or contiguous LR8 blocks. This fit uses "
                          "the standard sampler for every block.", UserWarning, stacklevel=3)

    def run(self, marginal, n, n_const, slab, states, priors, jump, resync, keep, live):
        # If a chain stops, its scores and its outputs stay out of the next sweep.
        n = n[:1] if n_const else n
        slab = slab[:1] if slab.strides == (0,) else slab
        c = len(states)
        counts, variances = self.counts, self.variances
        if c != self.chains:
            size = len(self.blocks) * c
            counts = counts.ravel()[:size].reshape(-1, c)
            variances = variances.ravel()[:size].reshape(-1, c)
        self.plan.sweep(list(live), np.ascontiguousarray(n), np.ascontiguousarray(slab),
                        np.ascontiguousarray(marginal), states, priors, jump, resync,
                        bool(keep), counts, variances)
        return counts, variances

    def sweep(self, marginal, n, beta, rb, means, c1, lpo, jump, n_const, resync,
              keep, slab, key, counts, variances):
        if self.plan is None:
            return
        nb, gv = self.run(marginal, n, n_const, slab, [(beta, rb, means)],
                          [(c1, lpo, int(key))], jump, resync, keep, (0,))
        if (nb < 0).any():
            from ._kernels import _degenerate_conditional_error
            raise _degenerate_conditional_error()
        counts[self.slots], variances[self.slots] = nb[:, 0], gv[:, 0]


class RustGroupSweep:
    """The multi-chain driver owns priors, scale moves, checkpoints and draws."""

    ncores = None  # Rayon owns the block threads. There is no Numba mask to pin.

    def __init__(self, blocks, ncores, chains, d8_spans, bits):
        from ._kernels import _native_blocks
        if not supports_blocks(blocks):
            raise ValueError("Rust lockstep needs D8, D32 or contiguous LR8 for every block")
        ordered = sorted(blocks, key=lambda pair: int(pair[1][0]))
        fblocks = _native_blocks(ordered)
        spans = [d8_spans.get(id(ld)) for ld, _ in ordered]
        self.rust = RustBlocks(fblocks, spans, ncores, bits, chains)
        self.all_lowrank = all(b[0] == 2 for b in fblocks)
        self.starts = np.asarray([b[2] for b in fblocks], dtype=np.int64)
        self.sizes = np.asarray([b[3] for b in fblocks], dtype=np.int64)
        self.gv = [None] * chains

    def allocate_scratch(self):
        pass

    def slab_flags(self, slab):
        return None

    def rescale(self, ch, gain):
        for _, scores in self.rust.lr8:
            scores[ch] *= gain

    def sweep(self, marginal, n, betas, rbs, means, c1, odds, active, sparse,
              jump, n_const, n0, resync, keep, slab, slab_flags, keys, traits=None):
        from ._kernels import _degenerate_conditional_error, _sum_sweep_blocks
        if sparse or traits is not None:
            raise ValueError("Rust lockstep requires one trait and a point-normal auto prior")
        live = np.flatnonzero(active)
        priors = [(c1[ch], odds[ch], int(keys[ch])) for ch in live]
        states = [(betas[ch], rbs[ch], means[ch]) for ch in live]
        nb, gv = self.rust.run(marginal, n, n_const, slab, states, priors, jump,
                               resync, keep, live)
        counts, variances = np.zeros(len(active), dtype=np.int64), np.zeros(len(active))
        errors = [None] * len(active)
        for i, ch in enumerate(live):
            if (nb[:, i] < 0).any():
                errors[ch] = _degenerate_conditional_error()
            else:
                # Rust packs the live chains. Keep each view at its original
                # chain index for the scale move, even after a chain drops out.
                self.gv[ch] = gv[:, i]
                counts[ch], variances[ch] = _sum_sweep_blocks(nb[:, i], self.gv[ch])
        return counts, variances, errors


class RustFunctBlocks:
    """Immutable block layout. Each chain or lockstep group binds its own state."""

    def __init__(self, native, blocks, bits):
        from ._kernels import _block_costs
        self.native = native
        self.bits = bits
        self.layout = []
        kinds = [0, 0, 0]
        for slot, (kind, ld, idx, selector, _scale) in enumerate(blocks):
            if not isinstance(selector, slice):
                continue
            lowrank = kind == "lr"
            if lowrank and not _native_lr8(ld):
                continue
            k = 2 if lowrank else int(ld.dtype == np.int8)
            data = (ld.U, float(ld.scale), np.ascontiguousarray(ld.residual_diag)) if lowrank else ld
            cost = _block_costs(idx.size, ld.rank if lowrank else None)
            self.layout.append((selector.start, slot, k, data, cost))
            kinds[k] += 1
        self.layout.sort(key=lambda entry: entry[0])
        self.slots = {slot for _, slot, _, _, _ in self.layout}
        self.counts = dict(blocks=len(self.layout), total_blocks=len(blocks),
                           d32_blocks=kinds[0], d8_blocks=kinds[1], lr8_blocks=kinds[2],
                           score_bits=int(bits) if kinds[2] else None,
                           kernel=native.INTEGER_KERNEL if kinds[2] else None)
        if not self.layout:
            warnings.warn("--rust found no eligible D8, D32 or contiguous LR8 blocks. "
                          "This funct fit uses the standard sweeps.", UserWarning, stacklevel=3)

    def bind(self, ncores, row_spans, marginal, n, chains, states, traces):
        """Bind zero-copy views once. Seeds and annotation priors change in place."""
        blocks = []
        for start, slot, kind, data, _ in self.layout:
            buffers = [chain[slot] for chain in states]
            trace = [chain[slot] for chain in traces] if traces is not None else []
            if kind == 2:
                matrix, dense = (*data, buffers), []
            else:
                matrix = data
                if kind == 1:
                    matrix = _d8_payload(data, row_spans.get(id(data)))
                dense = buffers
            blocks.append((slot, start, matrix, dense, trace))
        plan = _block_plan(self.native, min(ncores, len(blocks)), self.bits,
                           [entry[-1] for entry in self.layout])
        return partial(self.native.funct_chunk, plan, blocks, marginal, n, chains)
