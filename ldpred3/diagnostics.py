"""Memory-bounded MCMC diagnostics and global summaries for LDpred3.

Scalar chain traces (h2, p, ...) get the classical basic split-Rhat
(:func:`basic_split_rhat`) and the rank-normalized/folded split-Rhat, bulk/tail
ESS and MCSE of Vehtari et al. (2021) (:func:`scalar_mixing`). Per variant,
:class:`PIPBasicSplitRHat` accumulates the basic (not rank-normalized)
split-Rhat of the instantaneous Rao-Blackwell conditional PIP online, in three
length-M float64 arrays plus two while a chain is active (no M-by-iterations
matrix). The fitted-effect geometry and the opt-in
:func:`ld_null_space` audit describe the pooled effect vector against the
represented LD; :func:`global_inclusion_mass_set` summarises expected causal
count and is not a credible set. Reading them: docs/inference.md, "Interpretation"
for the mixing diagnostics and "From chains to pooled estimates" for the geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import warnings

import numpy as np

from ._common import _beta_hat_clip_qc_log, _integer_at_least, norm_ppf
from ._numba import _jit

__all__ = [
    "BasicSplitRHatResult",
    "NamedBasicSplitRHat",
    "PIPBasicSplitRHat",
    "InclusionMassSet",
    "ScalarMixing",
    "basic_split_rhat",
    "scalar_mixing",
    "stop_targets_met",
    "global_inclusion_mass_set",
    "deterministic_chain_seeds",
    "ld_null_space",
]


_G_THRESHOLD = 5.
_G_GRID = (.01, .03, .10)


def _auto_stability(g, convergence, *, ld):
    """Two independent reasons to inspect a fit. Neither selects weights."""
    rh = convergence.get("rhat", {}).get("h2")
    threshold = convergence.get("thresholds", {}).get("rhat_warn")
    high_g = None if g is None else bool(g > _G_THRESHOLD)
    high_rh = None if rh is None or threshold is None else bool(rh > threshold)
    # A missing check cannot clear a fit. Infinite disagreement remains a
    # flag even when strict JSON maps the numeric R-hat to null.
    review = (True if high_g or high_rh else
              None if high_g is None or high_rh is None else False)
    return dict(G=g, G_ld=ld, high_G=high_g, rhat_h2=rh,
                high_rhat_h2=high_rh, review=review)


def _warn_high_g(g, qc, *, original=False, refitting=False, screening=False):
    """Warn once per primary fit, before any sensitivity runs."""
    where = "original" if original else "fitting"
    ratio = (f"High variance ratio G = {g:.6g} on the {where} LD"
             if g is not None else f"Nonpositive score variance on the {where} LD")
    advice = ""
    if g is not None:
        action = "Comparing" if refitting else "Compare"
        grid = ", ".join(f"{lam:.0%}" for lam in _G_GRID)
        advice = (f" {action} LD shrinkage values {grid} on the same panel "
                  "with G measured on the original LD.")
        if refitting:
            if screening:
                advice += " A single DENTIST-style screen precedes the grid."
            advice += (" The experimental rule exports the fit with minimum positive G."
                       " Check chain mixing and validate prediction independently.")
        elif qc is not None and "dentist" not in qc:
            advice += (" If individual variants disagree with their neighbours, "
                       "compare a separate DENTIST-style fit (--dentist or dentist=True).")
    elif original:
        advice = (" G is undefined. Auto is keeping the likelihood fit without"
                  " automatic screening or grid refits.")
    warnings.warn(
        f"{ratio}. Strong cancellation can indicate weakly informed LD "
        "directions. Check allele alignment and sample sizes."
        f"{advice} ldpred3_auto_infer(..., diagnose_null=True) provides "
        "a bounded spectral audit.", RuntimeWarning, stacklevel=3)


def _effect_geometry(beta, beta_hat, genetic_variance, *, diagnose_null=False):
    """Describe fitted effects without another LD pass or posterior cutoff.

    ``genetic_variance`` is the caller's ``beta.T R beta`` summed over blocks,
    so the Rayleigh quotient (in [lambda_min, lambda_max] of the represented
    LD) costs O(M). Below 0.2 it warns; it never rejects a fit and is not a
    spectral decomposition (that is :func:`ld_null_space`).
    """
    norm2 = float(beta @ beta)
    g = norm2 / float(genetic_variance) if norm2 > 0 and genetic_variance > 0 else None
    # Likelihood-shrunk file fits check the primary once on the original LD.
    qc = _beta_hat_clip_qc_log.get()
    if (norm2 > 0 and (g is None or g > _G_THRESHOLD)
            and (qc is None or qc.get("ld_likelihood", {}).get("mode") != "shrink")):
        _warn_high_g(g, qc)
    return {
        "G": g,
        "effect_norm2": norm2,
        "marginal_norm2": float(beta_hat @ beta_hat),
        "represented_genetic_variance": float(genetic_variance),
        "rayleigh_quotient": genetic_variance / norm2 if norm2 > 0 else None,
        "null_space_assessed": bool(diagnose_null),
    }


def ld_null_space(blocks, beta, *, eigenvalue_tol=1e-6, max_block_size=512):
    """Opt-in, bounded spectral audit of fitted effects in the represented LD.

    For each assessed block ``b``, the densified ``R_b`` is symmetrized and
    decomposed as ``V diag(w) V.T``; its near-null set is
    ``N_b = {i: abs(w_i) <= eigenvalue_tol}``. The reported share is
    ``sum_b ||V[:, N_b].T @ beta_b||**2 / ||beta||**2``, the fraction of the
    effect norm that the LD barely constrains. Materially negative eigenvalues
    (below ``-eigenvalue_tol``) are not near-null; ``min_eigenvalue`` per block
    records them instead.

    Computes exact projections for blocks up to ``max_block_size``. Larger
    blocks are explicitly unassessed, never silently counted as nonsingular.
    The total share is then a lower bound. Cost is cubic in assessed block
    width with quadratic scratch for one block; no sampler calls this unless
    requested. A near-null component is weakly informed by this LD, not proof
    that the posterior or the corresponding biological effect is wrong.
    """
    from ._common import _validate_beta_hat, _validate_blocks
    from ._likelihood import _dense_audit_matrix
    from .ld_repr import LowRankLD
    beta = _validate_beta_hat(beta)
    blocks = _validate_blocks(blocks, beta.size)
    max_block_size = _integer_at_least("max_block_size", max_block_size, 1)
    eigenvalue_tol = float(eigenvalue_tol)
    if not np.isfinite(eigenvalue_tol) or eigenvalue_tol <= 0:
        raise ValueError("eigenvalue_tol must be finite and positive")
    records = []
    null_norm = 0.0
    skipped = directions = 0
    for R, idx in blocks:
        k = len(idx)
        if k > max_block_size:
            records.append({"n_variants": k, "assessed": False})
            skipped += 1
            continue
        if isinstance(R, LowRankLD):
            factor = np.asarray(R.U, dtype=float)
            if R.is_int8:
                factor *= R.scale
            arr = factor @ factor.T
            arr[np.diag_indices(k)] += R.residual_diag
        else:
            arr = _dense_audit_matrix(R, infinitesimal=False)
        w, v = np.linalg.eigh(arr)
        near = np.abs(w) <= eigenvalue_tol
        projected = v[:, near].T @ beta[idx]
        part = float(projected @ projected)
        null_norm += part
        count = int(np.count_nonzero(near))
        directions += count
        records.append({"n_variants": k, "assessed": True,
                        "n_near_null": count, "min_eigenvalue": float(w[0]),
                        "near_null_norm2": part})
    norm2 = float(beta @ beta)
    return {"eigenvalue_tol": eigenvalue_tol, "max_block_size": max_block_size,
            "n_blocks_unassessed": skipped, "n_near_null": directions,
            "effect_norm2": norm2, "near_null_norm2": null_norm,
            "near_null_share": null_norm / norm2 if norm2 > 0 else 0.0,
            "share_is_lower_bound": bool(skipped), "blocks": records}


def _ld_psd_status(blocks, *, max_block_size=128, max_dense_blocks=32,
                   eigenvalue_tol=1e-10, eigenvalues=None, support_minima=None,
                   max_new_dense_blocks=None, infinitesimal=False):
    """Bounded PSD check of already-validated working LD, without repair.

    LowRankLD is PSD by contract (factor plus nonnegative diagonal). At most
    ``max_dense_blocks`` dense blocks of at most ``max_block_size`` are checked
    by eigenvalues, one materialized at a time; the rest are unassessed, and an
    eigenvalue within ``eigenvalue_tol`` of zero is inconclusive. ``eigenvalues``
    reuses minima from a requested null-space audit, larger blocks included.
    Small-block minima from the support check are reused in block order.
    A smaller max_new_dense_blocks caps additional full eigensolves.
    A negative eigenvalue in one central window of a wide dense block (D8,
    or D32 such as shrunk D8) proves the whole block indefinite (Cauchy
    interlacing). A nonnegative window leaves it unassessed. For an
    infinitesimal fit, audit the float32 D8 decode and lower triangle used
    by the ridge solver, including when checking only a window.
    """
    from .ld_repr import LowRankLD
    from ._likelihood import _dense_audit_matrix
    good = skipped = uncertain = checked = reused = from_support = 0
    new_limit = max_dense_blocks if max_new_dense_blocks is None else max_new_dense_blocks
    support_minima = {} if support_minima is None else support_minima
    wide_d8 = window = None
    bad = []
    minimum = None
    for block, (R, idx) in enumerate(blocks):
        k = len(idx)
        if isinstance(R, LowRankLD):
            good += 1
            continue
        if eigenvalues is not None and block in eigenvalues:
            value = float(eigenvalues[block])
            reused += 1
        elif block in support_minima:
            value = support_minima[block]
            from_support += 1
            checked += 1
        else:
            if (k > max_block_size or checked >= max_dense_blocks
                    or checked - from_support >= new_limit):
                skipped += 1
                if (wide_d8 is None and k > max_block_size > 0 and max_dense_blocks > 0
                        and isinstance(R, np.ndarray)
                        and (R.dtype == np.int8
                             or np.issubdtype(R.dtype, np.floating))):
                    wide_d8 = (block, R)
                continue
            checked += 1
            arr = _dense_audit_matrix(R, infinitesimal=infinitesimal)
            try:
                value = float(np.linalg.eigvalsh(arr)[0])
            except np.linalg.LinAlgError:
                uncertain += 1
                continue
        if not np.isfinite(value):
            uncertain += 1
            continue
        minimum = value if minimum is None else min(minimum, value)
        if value < -eigenvalue_tol:
            bad.append({"block": block, "n_variants": k,
                        "min_eigenvalue": value})
        elif value > eigenvalue_tol:
            good += 1
        else:
            uncertain += 1
    if wide_d8 is not None and not bad:
        block, R = wide_d8
        start = (len(R) - max_block_size) // 2
        rows = slice(start, start + max_block_size)
        principal = _dense_audit_matrix(R[rows, rows], infinitesimal=infinitesimal)
        try:
            bound = float(np.linalg.eigvalsh(principal)[0])
        except np.linalg.LinAlgError:
            bound = None
        if bound is not None and not np.isfinite(bound):
            bound = None
        window = {"block": block, "start": start, "size": max_block_size,
                  "min_eigenvalue": bound}
        if bound is not None and bound < -eigenvalue_tol:
            skipped -= 1
            bad.append({"block": block, "n_variants": len(R),
                        "min_eigenvalue": None, "min_eigenvalue_upper_bound": bound})
    return {"status": ("indefinite" if bad else "unverified" if skipped or uncertain
                       else "psd"),
            "n_blocks_psd": good, "n_blocks_unassessed": skipped,
            "n_blocks_uncertain": uncertain, "indefinite_blocks": bad,
            "n_blocks_from_null_audit": reused,
            "n_blocks_from_support_check": from_support, "d8_principal_window": window,
            "min_eigenvalue": minimum, "max_block_size": max_block_size,
            "max_dense_blocks": max_dense_blocks, "max_new_dense_blocks": new_limit,
            "eigenvalue_tol": eigenvalue_tol}


def _warn_indefinite_gibbs_ld(validity):
    if validity["status"] == "indefinite":
        warnings.warn(
            "working LD is indefinite: independent-Gibbs estimates lack a valid "
            "joint-posterior interpretation. Rebuild or explicitly regularize the "
            "LD before interpreting the fit.", RuntimeWarning, stacklevel=3)


def _welford_vector(mean, m2, values, count):
    """Update vector Welford moments without allocating a length-M temporary."""
    for j in range(values.size):
        delta = values[j] - mean[j]
        mean[j] += delta / count
        m2[j] += delta * (values[j] - mean[j])


_welford_vector_jit = _jit(_welford_vector)


def deterministic_chain_seeds(seed, n_chains):
    """Spawn reproducible uint32 seeds and deterministically repair collisions.

    Chain ``c`` takes the first uint32 word of child ``c`` of
    ``SeedSequence(seed)``, so its stream is statistically independent of the
    other chains and does not depend on ``n_chains`` or scheduling: a longer
    list extends a shorter one. A rare collision with an earlier chain is
    replaced by the next unused value modulo 2**32, keeping seeds distinct.
    ``seed=None`` draws fresh OS entropy and is not reproducible.
    """
    sequence = np.random.SeedSequence(seed)
    children = sequence.spawn(n_chains)
    seeds = np.empty(n_chains, dtype=np.uint32)
    used = set()
    modulus = int(np.iinfo(np.uint32).max) + 1
    for index, child in enumerate(children):
        candidate = int(child.generate_state(1, dtype=np.uint32)[0])
        while candidate in used:
            candidate = (candidate + 1) % modulus
        used.add(candidate)
        seeds[index] = candidate
    return seeds


@dataclass
class BasicSplitRHatResult:
    """Per-variant basic split-Rhat and explicit degeneracy metadata."""

    rhat: np.ndarray = field(repr=False)
    degenerate: np.ndarray = field(repr=False)
    n_chains: int
    half_length: int


# Elementwise reductions keep their original arithmetic within bounded tiles.
_PIP_RHAT_CHUNK_SIZE = 65_536


class PIPBasicSplitRHat:
    """Accumulate per-variant basic split-Rhat across sequential chains.

    Call :meth:`start_chain`, then :meth:`update` exactly ``2*half_length``
    times with instantaneous conditional PIP vectors, and finally
    :meth:`finish_chain`.  Repeat for at least two chains before :meth:`finalize`.
    The explicit boundaries prevent accidental unequal or post-hoc splits.
    """

    def __init__(self, n_variants, half_length):
        self.n_variants = _integer_at_least("n_variants", n_variants, 1)
        self.half_length = _integer_at_least("half_length", half_length, 2)
        # A pooled collector only merges completed chains; it never needs the
        # two current-half arrays. Active chains allocate them on demand.
        self._half_mean = None
        self._half_m2 = None
        # Welford over the split *means*: sum(mean^2) - q*mean_of_means^2
        # cancels catastrophically for a PIP pinned at 1-eps, where ~1e-15
        # rounding swamps a ~1e-18 between-variance.
        self._split_mean = np.zeros(self.n_variants)
        self._split_m2 = np.zeros(self.n_variants)
        self._within_variance_sum = np.zeros(self.n_variants)
        self._half_count = 0
        self._halves_in_chain = 0
        self._n_splits = 0
        self._n_chains = 0
        self._active = False

    @property
    def n_chains(self):
        """Chains completed by :meth:`finish_chain` or merged in."""
        return self._n_chains

    def start_chain(self):
        """Open a new chain; chains cannot overlap or resume halfway."""
        if self._active:
            raise RuntimeError("a diagnostic chain is already active")
        # Publish both only after allocation succeeds, leaving a reusable idle
        # accumulator if either allocation raises MemoryError.
        self._half_mean, self._half_m2 = (
            np.zeros(self.n_variants), np.zeros(self.n_variants))
        self._active = True
        self._half_count = 0
        self._halves_in_chain = 0

    def update(self, conditional_pip):
        """Add one retained instantaneous Rao-Blackwell PIP vector."""
        if not self._active:
            raise RuntimeError("call start_chain before update")
        if self._halves_in_chain >= 2:
            raise RuntimeError("this chain already has 2*half_length draws")
        # Preserve an ndarray input's dtype/view: forcing float64 here would
        # create a transient sixth genome-length array for float32 PIP streams.
        values = np.asarray(conditional_pip)
        if values.shape != (self.n_variants,):
            raise ValueError(
                f"conditional_pip must have shape ({self.n_variants},)")
        if (not np.issubdtype(values.dtype, np.number)
                or np.issubdtype(values.dtype, np.complexfloating)):
            raise ValueError("conditional_pip must be finite and in [0, 1]")
        # min/max propagate NaN and cost two scalar reductions, not three
        # genome-length temporaries per retained draw.
        lo, hi = float(values.min()), float(values.max())
        if not (np.isfinite(lo) and np.isfinite(hi)
                and lo >= 0.0 and hi <= 1.0):
            raise ValueError("conditional_pip must be finite and in [0, 1]")
        self._half_count += 1
        _welford_vector_jit(
            self._half_mean, self._half_m2, values, self._half_count)
        if self._half_count == self.half_length:
            self._finish_half()

    def _finish_half(self):
        # Welford update with this half's mean as the new observation.
        n_splits = self._n_splits + 1
        for start in range(0, self.n_variants, _PIP_RHAT_CHUNK_SIZE):
            sl = slice(start, start + _PIP_RHAT_CHUNK_SIZE)
            self._within_variance_sum[sl] += (
                self._half_m2[sl] / (self.half_length - 1))
            delta = self._half_mean[sl] - self._split_mean[sl]
            self._split_mean[sl] += delta / n_splits
            self._split_m2[sl] += delta * (
                self._half_mean[sl] - self._split_mean[sl])
        self._n_splits = n_splits
        self._halves_in_chain += 1
        self._half_count = 0
        self._half_mean.fill(0.0)
        self._half_m2.fill(0.0)

    def finish_chain(self):
        """Close a chain after exactly two complete halves."""
        if not self._active:
            raise RuntimeError("no diagnostic chain is active")
        if self._half_count or self._halves_in_chain != 2:
            raise RuntimeError(
                "each chain must contain exactly 2*half_length updates")
        self._active = False
        self._n_chains += 1
        self._half_mean = self._half_m2 = None

    def merge(self, other):
        """Fold a completed per-chain accumulator into this one.

        Chains cannot interleave in one accumulator, but everything retained
        across chains merges exactly (the within-variance sum, split means and
        M2 by Chan et al.'s parallel formula, two counters), so concurrent
        chains each own one. Merge in a fixed chain order to keep the
        floating-point reduction deterministic.
        """
        if not isinstance(other, PIPBasicSplitRHat):
            raise TypeError("other must be a PIPBasicSplitRHat")
        if self._active or other._active:
            raise RuntimeError("finish both chains before merging")
        if (other.n_variants != self.n_variants
                or other.half_length != self.half_length):
            raise ValueError("merged accumulators must share shape and length")
        self._within_variance_sum += other._within_variance_sum
        na, nb = self._n_splits, other._n_splits
        if nb:
            if na:
                # Chan et al. parallel combination -- exact, and never forms a
                # difference of two large sums.
                total = na + nb
                for start in range(0, self.n_variants, _PIP_RHAT_CHUNK_SIZE):
                    sl = slice(start, start + _PIP_RHAT_CHUNK_SIZE)
                    delta = other._split_mean[sl] - self._split_mean[sl]
                    self._split_m2[sl] += (other._split_m2[sl]
                                         + delta * delta * (na * nb / total))
                    self._split_mean[sl] += delta * (nb / total)
            else:
                self._split_mean[:] = other._split_mean
                self._split_m2[:] = other._split_m2
            self._n_splits += nb
        self._n_chains += other._n_chains
        return self

    def finalize(self):
        """Return basic split-Rhat after at least two complete chains."""
        if self._active:
            raise RuntimeError("finish the active chain before finalize")
        if self._n_chains < 2:
            raise ValueError("basic split-Rhat requires at least two chains")
        q = self._n_splits
        if q != 2 * self._n_chains:
            raise RuntimeError("internal split count is inconsistent")
        rhat = np.full(self.n_variants, np.nan)
        degenerate = np.empty(self.n_variants, dtype=np.bool_)
        for start in range(0, self.n_variants, _PIP_RHAT_CHUNK_SIZE):
            sl = slice(start, start + _PIP_RHAT_CHUNK_SIZE)
            within = self._within_variance_sum[sl] / q
            between = self.half_length * self._split_m2[sl] / (q - 1)
            variance_hat = ((self.half_length - 1) / self.half_length * within
                            + between / self.half_length)
            local_degenerate = within <= 0.0
            degenerate[sl] = local_degenerate
            local_rhat = rhat[sl]
            # Identical constants carry no scale (NaN); chains stuck at
            # different constants disagree infinitely, as in basic_split_rhat.
            local_rhat[local_degenerate & (between > 0.0)] = np.inf
            valid = ~local_degenerate
            local_rhat[valid] = np.sqrt(
                np.maximum(variance_hat[valid], 0.0) / within[valid])
        return BasicSplitRHatResult(
            rhat=rhat,
            degenerate=degenerate,
            n_chains=self._n_chains,
            half_length=self.half_length,
        )


@dataclass
class NamedBasicSplitRHat:
    """Classical basic split-Rhat for a set of named scalar traces."""

    rhat: dict
    degenerate: dict
    n_chains: int
    half_length: int


def _trace_shape(traces):
    """``(n_chains, n_draws)`` shared by every named trace, validated."""
    if not traces:
        raise ValueError("traces must contain at least one named metric")
    shapes = {np.asarray(values).shape for values in traces.values()}
    if len(shapes) != 1:
        raise ValueError("all diagnostic traces must have the same shape")
    shape = shapes.pop()
    if len(shape) != 2 or shape[0] < 2 or shape[1] < 4 or shape[1] % 2:
        raise ValueError(
            "diagnostic traces must have shape (n_chains >= 2, even draws >= 4)"
        )
    return shape


def _finite_trace(name, values):
    """One trace as float, or ``FloatingPointError`` if any value is non-finite."""
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            f"diagnostic trace {name!r} contains non-finite values"
        )
    return values


def basic_split_rhat(traces):
    """Classical basic split-Rhat for named equal-length scalar traces.

    ``traces`` maps names to arrays of shape ``(n_chains >= 2, even draws >=
    4)``; every chain is split into two predeclared halves.  Constant
    within-split traces carry no scale information: identical constants
    across chains give NaN, differing constants give infinity, rather than
    being mislabelled as converged.  Non-finite inputs raise.  This is the
    materialized scalar-trace counterpart of the online, per-variant
    :class:`PIPBasicSplitRHat`.
    """
    n_chains, n_draws = _trace_shape(traces)
    half = n_draws // 2
    rhat = {}
    degenerate = {}
    for name, values in traces.items():
        values = _finite_trace(name, values)
        rhat[name], degenerate[name] = _split_rhat_value(values)
    return NamedBasicSplitRHat(
        rhat=rhat,
        degenerate=degenerate,
        n_chains=n_chains,
        half_length=half,
    )


def _average_ranks(values):
    """Average 1-based ranks of a flattened array; ties share the mid-rank."""
    values = np.asarray(values, dtype=float).reshape(-1)
    n = values.size
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    if n == 0:
        return ranks
    sorted_vals = values[order]
    starts = np.ones(n, dtype=bool)
    starts[1:] = sorted_vals[1:] != sorted_vals[:-1]
    start_idx = np.flatnonzero(starts)
    end_idx = np.empty(start_idx.size, dtype=np.intp)
    end_idx[:-1] = start_idx[1:]
    end_idx[-1] = n
    ranks[order] = np.repeat(0.5 * (start_idx + 1 + end_idx), end_idx - start_idx)
    return ranks


def _rank_normalize(draws):
    """Blom rank-normal scores over every entry of a ``(chains, draws)`` array."""
    draws = np.asarray(draws, dtype=float)
    size = draws.size
    if size == 0:
        return draws.copy()
    ranks = _average_ranks(draws)
    # Vehtari et al. (2021): z = Φ^{-1}((r - 3/8) / (S + 1/4)).
    return norm_ppf((ranks - 0.375) / (size + 0.25)).reshape(draws.shape)


def _split_chains(draws):
    """Split each chain in half and stack the halves as separate chains."""
    n_draws = draws.shape[1]
    half = n_draws // 2
    return np.concatenate((draws[:, :half], draws[:, half:]), axis=0)


def _split_var_plus(split):
    """Mixed within/between variance used by split-R̂ and the multi-chain ESS."""
    n = split.shape[1]
    # np.var on a bitwise-constant slice can return a few ULPs for values that
    # are not binary fractions. Treat a zero range as exact degeneracy so a
    # rank-normalized constant chain is not reported as a 1e16 R̂.
    within_each = np.var(split, axis=1, ddof=1)
    within_each[np.ptp(split, axis=1) == 0.0] = 0.0
    within = float(np.mean(within_each))
    # For flat halves, centre their exact levels before averaging. Even
    # identical decimal means can differ from their rounded grand mean.
    means = split[:, 0] - split[0, 0] if within == 0.0 else np.mean(split, axis=1)
    between = float(n * np.var(means, ddof=1))
    var_plus = ((n - 1) / n) * within + between / n
    return within, between, var_plus


def _split_rhat_value(draws):
    """Classical split-R̂ of one ``(n_chains, even n_draws)`` array."""
    split = _split_chains(draws)
    within, _, var_plus = _split_var_plus(split)
    if within <= 0.0:
        return float("inf") if np.any(split[:, 0] != split[0, 0]) else float("nan"), True
    return float(np.sqrt(max(var_plus, 0.0) / within)), False


def _geyer_ims_tau(rho):
    """Autocorrelation time from Geyer's initial positive/monotone sequence.

    ``rho[0]`` is 1. Geyer (1992) pairs lags as ``Gamma_k = rho[2k] +
    rho[2k+1]``, which for a reversible chain is positive, nonincreasing and
    convex in ``k``. Pairs are accumulated while positive (initial positive
    sequence), each capped by its predecessor (initial monotone sequence), and
    ``tau = -1 + 2 * sum(Gamma_k)``. Pairing from lag one, or capping the first
    pair at one, has no such guarantee: an AR(1) with coefficient 0.9 has
    ``rho[1] + rho[2] = 1.71``, and that clip understates ``tau`` by 10-50% for
    tau between 6 and 40.
    """
    n = rho.size
    gammas = []
    k = 0
    while 2 * k + 1 < n:
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if pair < 0.0:
            break
        if gammas and pair > gammas[-1]:
            pair = gammas[-1]
        gammas.append(pair)
        k += 1
    if not gammas:
        return 1.0
    return max(-1.0 + 2.0 * sum(gammas), 1.0)


def _ess_from_split(split):
    """Multi-chain ESS of already-split chains, shape ``(m, n)`` with ``n >= 2``."""
    n_split, n = split.shape
    if n_split < 2 or n < 2:
        return float("nan")
    within, _between, var_plus = _split_var_plus(split)
    if not np.isfinite(var_plus) or var_plus <= 0.0 or within <= 0.0:
        return float("nan")
    total = n_split * n
    rho = np.empty(n, dtype=float)
    rho[0] = 1.0
    # Under this span no variogram reduction can overflow, so the scan may stop
    # early; on extreme scales it scans every lag, so a non-finite one still
    # gives NaN. (A max/min reduction, not an array-sized absolute copy.)
    span = float(np.max(split)) - float(np.min(split))
    stop_early = span <= 0.5 * np.sqrt(np.finfo(float).max / split.size)
    for lag in range(1, n):
        delta = split[:, lag:] - split[:, :n - lag]
        # Variogram mean over chains and time; ρ̂_t = 1 - v_t / (2 var+).
        rho[lag] = 1.0 - float(np.mean(delta * delta)) / (2.0 * var_plus)
        if not np.isfinite(rho[lag]):
            return float("nan")
        if stop_early and lag % 2 and rho[lag - 1] + rho[lag] < 0.0:
            break
    # Preserve the estimator's pair grouping, monotone restriction and
    # summation order, including Python's compensated sum where available.
    tau = _geyer_ims_tau(rho[:lag + 1])
    return float(min(total, total / tau))


def _ess(draws):
    """ESS after the same even split used for split-R̂."""
    if draws.shape[1] < 8:
        # Two draws per half is enough to define split-R̂ and too few for ACF.
        return float("nan")
    return _ess_from_split(_split_chains(draws))


def _chain_summary(h2, p, *, index, retained, p_init, threshold, point=np.mean,
                   p_init_effective=None):
    """Summarise the same post-burn-in paths used for the point estimates.

    Compare halves of each chain separately. A slow chain can disappear
    from the pooled diagnostics when its fitted effects fail range QC.
    """
    row = dict(index=index, retained=bool(retained), p_init=p_init)
    if p_init_effective is not None and p_init_effective != p_init:
        row["p_init_effective"] = p_init_effective
    for name, path in (("h2", h2), ("p", p)):
        x = np.asarray(path, dtype=float)
        if not x.size or not np.isfinite(x).all():
            row[name] = {"status": "unavailable"}
            continue
        metric = row[name] = dict(estimate=float(point(x)), draws=int(x.size))
        if x.size < 8:
            metric["status"] = "too_short"
            continue
        even = x[x.size % 2:]
        split = _split_rhat_value(even[None, :])[0]
        metric.update(half_means=even.reshape(2, -1).mean(axis=1).tolist(),
                      split_rhat=split if np.isfinite(split) else None,
                      status=_rhat_status(split),
                      possible_drift=None if np.isnan(split) else bool(split > threshold))
    return row


def _single_chain_mixing(paths):
    """Split-R̂ and ESS of each retained scalar path of one chain.

    One chain has no between-chain comparison. Its retained path, split in
    halves, gives the classical split-R̂ and the split-chain ESS that several
    chains use. An odd-length path drops its first draw. This says whether a
    single-chain ``h2_est``/``p_est`` rests on many effective draws; it is not
    a convergence certificate. Under eight draws, or with a non-finite draw,
    both values are NaN.
    """
    out = {}
    for name, path in paths.items():
        x = np.asarray(path, dtype=float).reshape(-1)
        draws = x[x.size % 2:][None, :]
        if draws.shape[1] < 8 or not np.all(np.isfinite(draws)):
            rhat = ess = float("nan")
        else:
            rhat = _split_rhat_value(draws)[0]
            ess = _ess(draws)
        out[name] = {"split_rhat": float(rhat), "ess": float(ess),
                     "n_draws": int(x.size)}
    return out


def _tail_indicators(draws, tail=0.05):
    """Boolean 5%/95% tail membership used for tail ESS."""
    flat = np.asarray(draws, dtype=float).reshape(-1)
    lo, hi = np.quantile(flat, [tail, 1.0 - tail])
    return draws <= lo, draws >= hi


def _rhat_status(value):
    if np.isposinf(value):
        return "infinite_disagreement"
    if not np.isfinite(value):
        return "no_within_path_scale"
    return "finite"


@dataclass
class ScalarMixing:
    """Rank-normalized/folded split-R̂, bulk/tail ESS, and MCSE of the mean.

    Computed from named arrays of shape ``(n_chains >= 2, even draws >= 4)``.
    ``rhat`` is max(rank-R̂, folded rank-R̂) following Vehtari et al. (2021).
    ``ess_bulk`` uses the rank-normalized draws; ``ess_mean`` and ``mcse_mean``
    use the original scale. Constant traces are degenerate: R̂ is NaN or
    infinity, and ESS/MCSE are NaN rather than the draw count. This is a
    diagnostic, not a convergence certificate.
    """

    rhat: dict
    rhat_rank: dict
    rhat_folded: dict
    ess_bulk: dict
    ess_tail: dict
    ess_mean: dict
    mcse_mean: dict
    sd: dict
    degenerate: dict
    status: dict
    n_chains: int
    n_draws: int
    half_length: int


def scalar_mixing(traces):
    """Modern scalar MCMC diagnostics for named equal-length traces.

    ``traces`` maps names to arrays of shape ``(n_chains >= 2, even draws >=
    4)``. Non-finite inputs raise. Names may be skipped by the caller; this
    function requires every supplied array to share one shape.

    Following Vehtari et al. (2021), with every chain split into two halves:

    * ``z = Phi^-1((r - 3/8) / (S + 1/4))`` rank-normalizes all ``S`` draws
      jointly (average ranks ``r`` for ties); ``rhat_rank`` is classical
      split-Rhat of ``z`` and ``rhat_folded`` that of the rank-normalized
      ``abs(x - median(x))``. ``rhat`` is their maximum, so a scale
      disagreement is caught even when locations agree.
    * ESS is ``min(S, S / tau)`` on the split chains, with the variogram
      autocorrelation ``rho_t = 1 - V_t / (2 var_plus)`` (BDA3 eq. 11.7) and
      ``tau`` from Geyer's initial positive/monotone sequence
      (:func:`_geyer_ims_tau`). ``ess_bulk`` uses ``z``, ``ess_mean`` the raw
      draws, and ``ess_tail`` the smaller ESS of the indicators
      ``x <= q_0.05`` and ``x >= q_0.95``. Fewer than eight draws give NaN.
    * ``sd = sqrt(var_plus)`` of the raw split chains and
      ``mcse_mean = sd / sqrt(ess_mean)``.
    """
    n_chains, n_draws = _trace_shape(traces)
    half = n_draws // 2
    rhat, rhat_rank, rhat_folded = {}, {}, {}
    ess_bulk, ess_tail, ess_mean = {}, {}, {}
    mcse_mean, sd, degenerate, status = {}, {}, {}, {}
    for name, values in traces.items():
        values = _finite_trace(name, values)
        ranked = _rank_normalize(values)
        folded = _rank_normalize(np.abs(values - np.median(values)))
        rank_value, rank_deg = _split_rhat_value(ranked)
        fold_value, fold_deg = _split_rhat_value(folded)
        improved = max(rank_value, fold_value)
        # Degenerate only when *both* rank and folded diagnostics lack scale.
        # A constant-mean, changing-scale pair is a folded failure with a
        # defined rank-R̂, and must not be labelled as no-scale agreement.
        is_degenerate = bool(rank_deg and fold_deg)
        if is_degenerate:
            if np.isposinf(rank_value) or np.isposinf(fold_value):
                improved = float("inf")
            else:
                improved = float("nan")
        rhat_rank[name] = rank_value
        rhat_folded[name] = fold_value
        rhat[name] = improved
        degenerate[name] = is_degenerate
        status[name] = _rhat_status(improved)
        split = _split_chains(values)
        _within, _between, var_plus = _split_var_plus(split)
        sd[name] = (float(np.sqrt(var_plus)) if var_plus > 0.0
                    and np.isfinite(var_plus) else float("nan"))
        ess_mean[name] = (_ess_from_split(split) if n_draws >= 8
                          else float("nan"))
        ess_bulk[name] = _ess(ranked)
        low, high = _tail_indicators(values)
        lower_ess, upper_ess = _ess(low.astype(float)), _ess(high.astype(float))
        # At a tied quantile either indicator may be constant. Python's
        # min(finite, NaN) hides the missing upper-tail diagnostic.
        ess_tail[name] = (float(min(lower_ess, upper_ess))
                          if np.isfinite(lower_ess) and np.isfinite(upper_ess)
                          else float("nan"))
        if (np.isfinite(ess_mean[name]) and ess_mean[name] > 0.0
                and np.isfinite(sd[name])):
            mcse_mean[name] = sd[name] / np.sqrt(ess_mean[name])
        else:
            mcse_mean[name] = float("nan")
    return ScalarMixing(
        rhat=rhat, rhat_rank=rhat_rank, rhat_folded=rhat_folded,
        ess_bulk=ess_bulk, ess_tail=ess_tail, ess_mean=ess_mean,
        mcse_mean=mcse_mean, sd=sd, degenerate=degenerate, status=status,
        n_chains=n_chains, n_draws=n_draws, half_length=half,
    )


def stop_targets_met(mixing, *, max_rhat, min_ess_bulk, min_ess_tail,
                     max_rel_mcse, names=("h2", "p")):
    """True when every named quantity meets the optional stopping targets.

    All of rank/folded R̂, bulk ESS, tail ESS, and MCSE relative to the mixed
    posterior SD must be finite and inside the requested bounds. A degenerate
    or missing name fails the rule, so a constant path cannot look like
    convergence. ``min_ess_bulk`` and ``min_ess_tail`` are totals over the
    supplied chains; :func:`ldpred3.infer.ldpred3_auto_infer` passes its
    per-chain floors multiplied by the number of contributing chains. Note
    that ``mcse_mean <= max_rel_mcse * sd`` is the same statement as
    ``ess_mean >= 1 / max_rel_mcse**2``, and that for a stationary chain
    split-R̂² is about ``1 + tau / half_length``, so ``max_rhat=1.01`` alone
    already asks for roughly 50 effective draws per split chain.
    """
    if mixing is None:
        return False
    for name in names:
        if name not in mixing.rhat or mixing.degenerate.get(name):
            return False
        rhat = mixing.rhat[name]
        bulk = mixing.ess_bulk[name]
        tail = mixing.ess_tail[name]
        mcse = mixing.mcse_mean[name]
        scale = mixing.sd[name]
        if (not np.isfinite(rhat) or rhat > max_rhat
                or not np.isfinite(bulk) or bulk < min_ess_bulk
                or not np.isfinite(tail) or tail < min_ess_tail
                or not np.isfinite(mcse) or not np.isfinite(scale)
                or scale <= 0.0 or mcse > max_rel_mcse * scale):
            return False
    return True


@dataclass
class InclusionMassSet:
    """Smallest PIP-ranked expected-inclusion-mass set (not a credible set)."""

    indices: np.ndarray
    target_fraction: float
    achieved_fraction: float
    total_expected_inclusions: float


def _exact_mass_prefix(ranked, alpha):
    """Resolve a rounded boundary in integer units of the smallest binary64."""
    def units(x):
        numerator, denominator = x.as_integer_ratio()
        return numerator << (1074 - (denominator.bit_length() - 1))

    total = sum(map(units, ranked))
    a, b = alpha.as_integer_ratio()
    target = (a * total + b - 1) // b
    mass = 0
    for size, x in enumerate(ranked, 1):
        mass += units(x)
        if mass >= target:
            return size, mass / total


def global_inclusion_mass_set(pip, alpha=0.9):
    """Return the smallest stable PIP prefix capturing ``alpha`` expected mass.

    Equal PIPs are ordered by original index.  When total PIP is zero (including
    an empty input), the result is empty with achieved fraction zero.  This is
    an expected-causal-count summary, **not** posterior coverage.
    """
    pip = np.asarray(pip, dtype=np.float64)
    if pip.ndim != 1:
        raise ValueError("pip must be a one-dimensional vector")
    if (not np.all(np.isfinite(pip)) or np.any(pip < 0.0)
            or np.any(pip > 1.0)):
        raise ValueError("pip must be finite and in [0, 1]")
    if (isinstance(alpha, (bool, np.bool_)) or np.ndim(alpha) != 0
            or not np.isfinite(float(alpha))
            or not 0.0 < float(alpha) <= 1.0):
        raise ValueError("alpha must be a finite value in (0, 1]")
    alpha = float(alpha)
    total = math.fsum(memoryview(pip))
    if total == 0.0:
        return InclusionMassSet(
            indices=np.empty(0, dtype=np.int64),
            target_fraction=alpha,
            achieved_fraction=0.0,
            total_expected_inclusions=0.0,
        )
    order = np.argsort(-pip, kind="stable")[:np.count_nonzero(pip)]
    size, fraction = len(order), 1.0
    if alpha < 1.0:
        ranked = pip[order]
        target = alpha * total
        size = min(size, int(np.searchsorted(np.cumsum(ranked), target)) + 1)
        # Verify both sides of the proposed cut independently of cumsum.
        prefix = math.fsum(memoryview(ranked)[:size])
        margin = 4 * math.ulp(target)
        if prefix - ranked[size-1] < target - margin and prefix > target + margin:
            fraction = prefix / total
        else:
            size, fraction = _exact_mass_prefix(memoryview(ranked), alpha)
    selected = order[:size]
    return InclusionMassSet(
        indices=selected,
        target_fraction=alpha,
        achieved_fraction=fraction,
        total_expected_inclusions=total,
    )
