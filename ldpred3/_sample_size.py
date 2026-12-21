"""Explicit sample-size approximations for blockwise summary likelihoods."""

import numpy as np

from ._common import _as_n_vector, _block_indexer, _validate_blocks


def block_constant_n(n_eff, blocks, *, policy="block_median"):
    """Return a block-median N vector and a record of the approximation.

    ``blocks`` must cover the fitted variants exactly once, in any order.
    Each block receives its median effective sample size; input arrays and LD
    representations are left untouched. Relative changes use that median as
    denominator, and changes below relative 1e-12 count as numerical noise.
    This makes a block likelihood possible; it does not recover the exact
    likelihood of a GWAS with variant-specific sample overlap.
    """
    if policy != "block_median":
        raise ValueError("policy must be 'block_median'")
    blocks = list(blocks)
    try:
        m = sum(np.asarray(idx).size for _ld, idx in blocks)
    except (TypeError, ValueError):
        raise ValueError("blocks must be a sequence of (LD, index) pairs") from None
    blocks = _validate_blocks(blocks, m)
    values = _as_n_vector(n_eff, m)
    out = np.empty(m, dtype=np.float64)
    varying = changed = 0
    max_relative = 0.0
    for _ld, idx in blocks:
        selector = _block_indexer(idx)
        local = values[selector]
        median = float(np.median(local))
        out[selector] = median
        relative = np.abs(local - median) / median
        count = int(np.count_nonzero(relative > 1e-12))
        varying += int(count > 0)
        changed += count
        max_relative = max(max_relative, float(relative.max()))
    return out, {
        "policy": policy, "n_blocks": len(blocks),
        "n_blocks_varying": varying, "n_variants_changed": changed,
        "max_relative_change": max_relative,
        "mean_before": float(values.mean()), "mean_after": float(out.mean()),
        "min_before": float(values.min()), "max_before": float(values.max()),
        "min": float(out.min()), "max": float(out.max()),
    }


def _sample_size_policy(n, blocks):
    """Describe retained per-variant N without changing it or scanning LD.

    A varying block flags the coordinate approximation conservatively: the
    exact compatibility condition is (n_j - n_k) R_jk = 0, which does hold
    for independent variants even if N differs. Establishing sample-overlap
    covariance requires more information than the marginal N vector.
    """
    varying = 0
    max_ratio = 1.0
    for _, idx in blocks:
        local = n[_block_indexer(idx)]
        low, high = float(local.min()), float(local.max())
        # All entries are positive. The two extremes suffice for the
        # relative-to-first comparison used by _constant_n.
        first = float(local[0])
        varying += int(max(first - low, high - first) > 1e-12 * first)
        max_ratio = max(max_ratio, high / low)
    return {
        "policy": "per_variant", "n_blocks": len(blocks),
        "n_blocks_varying": varying, "n_variants_changed": 0,
        "max_within_block_ratio": max_ratio,
        "min": float(n.min()), "max": float(n.max()),
        "likelihood": ("coordinate_approximation" if varying else
                       "block_constant_summary_model"),
        "sample_overlap": "not_modelled",
    }


def _constant_n(n):
    """Same relative tolerance as Funct's block-constant contract."""
    return bool(np.allclose(n, n[0], rtol=1e-12, atol=0.0))
