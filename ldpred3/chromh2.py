"""Per-chromosome h2 by two different estimators.

    :func:`ldsc_per_chromosome_h2` repeats the LD-score regression per
    chromosome (parts need not sum to the genome-wide estimate).
    :func:`model_per_chromosome_h2` partitions the fitted ``beta^T R beta``
    exactly, since no LD block spans chromosomes; terms sum to the plug-in
    total and can be negative under D8 rounding. The first estimates a
    population quantity; the second describes the fitted model.
"""

from __future__ import annotations

import numpy as np

from .ldsc import ldsc_h2
from .ld_repr import LowRankLD, dequantize_ld

__all__ = ["ldsc_per_chromosome_h2", "model_per_chromosome_h2"]


def _chrom_sort_key(label):
    text = str(label)
    return (0, int(text)) if text.isdigit() else (1, text)


def ldsc_per_chromosome_h2(chisq, scores, n_eff, chrom, m_by_chrom, *,
                           chi2_cap, n_blocks_cap=100, n_iter=None):
    """Free-intercept LDSC h² per chromosome on the trait's fitted rows.

    ``chisq``/``scores``/``n_eff``/``chrom`` are parallel arrays over the
    trait's fitted prepared variants; ``m_by_chrom`` maps each chromosome
    label to the reference's variant count on that chromosome (the per-chrom
    analogue of the genome-wide M used for scaling). ``chi2_cap`` is the same
    high-chi-square exclusion the genome-wide diagnostic applies. Returns a
    list of row dicts, one per chromosome present, sorted numerically-aware,
    each with ``chrom``, ``n_regression_variants``, and where the regression
    succeeded ``h2``/``h2_se``/``intercept``, else ``error``.
    """
    chisq = np.asarray(chisq, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n_eff = np.asarray(n_eff, dtype=float)
    chrom = np.asarray(chrom)
    chrom = np.char.decode(chrom, "utf-8") if chrom.dtype.kind == "S" else chrom
    m = chisq.shape[0]
    if not (scores.shape == (m,) and n_eff.shape == (m,) and chrom.shape == (m,)):
        raise ValueError("chisq, scores, n_eff, and chrom must be parallel vectors")
    keep = np.isfinite(chisq) & (chisq <= chi2_cap)
    rows = []
    for label in sorted(dict.fromkeys(chrom.tolist()), key=_chrom_sort_key):
        on = chrom == label
        n_ref = int(m_by_chrom.get(label, 0))
        sel = keep & on
        n_reg = int(np.count_nonzero(sel))
        row = {
            "chrom": str(label),
            "n_reference_variants": n_ref,
            "n_regression_variants": n_reg,
            "n_chi2_excluded": int(np.count_nonzero(on)) - n_reg,
            "h2": None, "h2_se": None, "intercept": None,
        }
        if n_reg < 2:
            row["error"] = ("fewer than two variants passed the chi-square cap "
                            "on this chromosome")
        elif n_ref < 1:
            row["error"] = "chromosome missing from the reference variant counts"
        else:
            kwargs = {"n_blocks": min(int(n_blocks_cap), n_reg)}
            if n_iter is not None:
                kwargs["n_iter"] = int(n_iter)
            try:
                fit = ldsc_h2(chisq[sel], scores[sel], n_eff[sel],
                              m_snps=n_ref, **kwargs)
                if np.isfinite(fit.h2):
                    row.update({
                        "h2": float(fit.h2),
                        "h2_se": float(fit.h2_se) if np.isfinite(fit.h2_se) else None,
                        "intercept": (float(fit.intercept)
                                      if np.isfinite(fit.intercept) else None),
                    })
                else:
                    row["error"] = "per-chromosome LDSC returned non-finite h2"
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                row["error"] = str(exc)
        rows.append(row)
    return rows


#: Rows of an LD block converted to float at a time. A dense int8 block is
#: never widened whole: the widest reference block here is 17,304 variants,
#: 286 MiB as D8 and 1.1 GiB as float32. Chunking keeps the
#: conversion bounded and costs one extra pass over a factor.
_MATVEC_ROWS = 4096

#: Working precision. The LD is int8 or float32 and the effects come from a
#: float32-fed sampler, so float64 would only widen the bounded copies, and one
#: chunked matvec per block (not an iterative update) has no drift to protect
#: against. The per-chromosome sums, millions of terms, are taken in float64.
_WORK_DTYPE = np.float32


def _block_matvec(rep, b):
    """``R @ b`` for one LD block, without materialising R in float.

    Handles the four stored forms through the dequantisation layer, so the
    int8 scale convention lives in one place: dense D8/D32 row-chunk through
    :func:`~ldpred3.ld_repr.dequantize_ld`, and a low-rank factor is applied as
    ``s² U (Uᵀ b) + d ⊙ b`` in two chunked passes over the factor.
    """
    b = np.asarray(b, dtype=_WORK_DTYPE)
    if isinstance(rep, LowRankLD):
        factor, scale = rep.U, float(rep.scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("LowRankLD scale must be a finite value > 0")
        rank = int(np.asarray(factor).shape[1])
        acc = np.zeros(rank, dtype=_WORK_DTYPE)
        rows = int(np.asarray(factor).shape[0])
        for start in range(0, rows, _MATVEC_ROWS):
            stop = min(start + _MATVEC_ROWS, rows)
            chunk = np.asarray(factor[start:stop], dtype=_WORK_DTYPE)
            acc += chunk.T @ b[start:stop]
        out = np.empty(rows, dtype=_WORK_DTYPE)
        for start in range(0, rows, _MATVEC_ROWS):
            stop = min(start + _MATVEC_ROWS, rows)
            chunk = np.asarray(factor[start:stop], dtype=_WORK_DTYPE)
            out[start:stop] = chunk @ acc
        out *= np.float32(scale * scale)
        out += np.asarray(rep.residual_diag, dtype=_WORK_DTYPE) * b
        return out
    rep = np.asarray(rep)
    if rep.ndim != 2 or rep.shape[0] != rep.shape[1] or rep.shape[0] != b.size:
        raise ValueError("dense LD block is not square in the vector's length")
    out = np.empty(b.size, dtype=_WORK_DTYPE)
    for start in range(0, rep.shape[0], _MATVEC_ROWS):
        stop = min(start + _MATVEC_ROWS, rep.shape[0])
        out[start:stop] = np.asarray(
            dequantize_ld(rep[start:stop]), dtype=_WORK_DTYPE) @ b
    return out


def _block_matvec_bytes(rep, k):
    """Upper estimate of :func:`_block_matvec`'s working set for one block."""
    if isinstance(rep, LowRankLD):
        width = int(np.asarray(rep.U).shape[1])
        return (min(_MATVEC_ROWS, int(k)) * width + 4 * int(k) + width) * 4
    # A dense chunk is dequantised once and cast (at most two float32 copies).
    return 2 * min(_MATVEC_ROWS, int(k)) * int(k) * 4 + 4 * int(k) * 4


def _chromosome_row(label, mass, total, n_variants, h2_total):
    """One ``model_per_chromosome_h2`` row from a chromosome's mass."""
    share = mass / total if total != 0.0 else None
    row = {
        "chrom": str(label),
        "n_variants": int(n_variants),
        "h2_plugin": mass,
        "share": share,
    }
    if h2_total is not None and share is not None:
        row["h2_scaled"] = float(share) * float(h2_total)
    return row


def model_per_chromosome_h2(blocks, beta, chrom, *, h2_total=None, ncores=1,
                            block_variances=None):
    """Exact additive split of the fitted model's ``βᵀRβ`` by chromosome.

    ``blocks`` are the ``(representation, indices)`` pairs the fit consumed,
    tiling ``0..m-1``; ``beta`` are its posterior-mean effects and ``chrom``
    the parallel chromosome labels. Returns ``(rows, total)`` where ``total``
    is the plug-in ``β̂ᵀRβ̂`` and each row carries ``chrom``, ``n_variants``,
    ``h2_plugin``, ``share``, and — when ``h2_total`` is given — ``h2_scaled``,
    the share rescaled onto that genome-wide figure.

    A block must not straddle two chromosomes; that would make the quadratic
    form non-partitionable and is refused rather than silently attributed.

    ``ncores > 1`` runs the per-block products on a thread pool (with
    single-threaded reentrant BLAS; see :mod:`ldpred3._block_pool`). Block
    sums join their chromosome in block order, so the result is unchanged.

    ``block_variances``, when given, supplies each block's
    ``β_bᵀ R_b β_b`` directly: one finite value per block, in block order
    (an empty-index block is skipped, as on the default route). No LD payload
    is then read and no ``R @ β`` pass runs -- multi-chain inference already
    forms these pooled quadratic forms when it validates its mean, so the
    chromosome split costs no second pass over LD. Values are used exactly
    as given (the inference pass supplies float64, where the default route
    computes in float32) and describe the represented LD the fit consumed,
    ``shrink_corr`` included. On this route ``beta`` serves only shape/label
    alignment and the per-chromosome variant counts, and ``ncores`` is inert;
    tiling and chromosome-straddle validation run unchanged.
    """
    beta = np.asarray(beta, dtype=_WORK_DTYPE if block_variances is None else None)
    chrom = np.asarray(chrom)
    chrom = np.char.decode(chrom, "utf-8") if chrom.dtype.kind == "S" else chrom
    if beta.ndim != 1 or chrom.shape != beta.shape:
        raise ValueError("beta and chrom must be parallel vectors")
    if block_variances is not None:
        given = np.asarray(block_variances, dtype=np.float64)
        if (given.ndim != 1 or given.size != len(blocks)
                or not np.all(np.isfinite(given))):
            raise ValueError("block_variances must hold one finite value per "
                             "LD block, in block order")
    else:
        given = None
    # One string conversion for all block checks.
    labels = np.asarray(chrom).astype(str)
    seen = np.zeros(beta.size, dtype=bool)
    # Validate every block first (cheap) and remember the first failure; the
    # products of the blocks before it run next, so an error in one of those
    # still wins, exactly as in a single pass over the blocks.
    tasks, task_labels, failure = [], [], None
    counts = {}
    for position, (rep, idx) in enumerate(blocks):
        idx = np.asarray(idx)
        if idx.dtype.kind == "b":
            if idx.shape != (beta.size,):
                failure = ValueError(
                    "a boolean LD block mask needs one entry per fitted variant")
                break
            idx = np.flatnonzero(idx)
        if idx.size == 0:
            continue
        if idx.min() < 0 or idx.max() >= beta.size:
            failure = ValueError(
                "LD block indices fall outside the fitted vector")
            break
        if seen[idx].any():
            failure = ValueError("LD blocks overlap; they must tile the fit")
            break
        seen[idx] = True
        spanned = set(labels[idx].tolist())
        if len(spanned) > 1:
            failure = ValueError(
                "an LD block spans chromosomes " + ", ".join(sorted(spanned)) +
                "; the heritability quadratic form cannot be partitioned")
            break
        n_unique = np.unique(idx).size
        tasks.append((rep, idx, position, n_unique != idx.size))
        label = next(iter(spanned))
        task_labels.append(label)
        # Count repeated indices within a block once.
        counts[label] = counts.get(label, 0) + n_unique

    masses = {}

    def fold(task_no, value):
        label = task_labels[task_no]
        masses[label] = masses.get(label, 0.0) + value

    def block_contribution(task):
        rep, idx, position, repeated = task
        if given is not None:          # no LD payload is read
            return float(given[position])
        local = beta[idx]
        values = _block_matvec(rep, local)
        values *= local
        if repeated:                   # a repeated index counts once, at its last entry
            values = values[idx.size - 1 - np.unique(idx[::-1], return_index=True)[1]]
        return float(values.sum(dtype=np.float64))

    from ._block_pool import block_pool_workers, ordered_block_map
    ordered_block_map(
        block_contribution, tasks, fold,
        workers=1 if given is not None else block_pool_workers(ncores, len(tasks)),
        cost=lambda task: _block_matvec_bytes(task[0], task[1].size))
    if failure is not None:
        raise failure
    if not seen.all():
        raise ValueError(
            f"{int((~seen).sum()):,} fitted variants belong to no LD block")
    ordered = sorted(counts, key=_chrom_sort_key)
    total = 0.0
    for label in ordered:
        total += masses[label]
    rows = [_chromosome_row(label, masses[label], total, counts[label], h2_total)
            for label in ordered]
    return rows, total
