"""End-to-end GWAS harmonization, LD fitting, and PRS scoring."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import os
import traceback
import warnings

from .warning_markers import AF_ANTI_CORRELATED, AF_CONCORDANCE_GUARD

import numpy as np

from .genotype_io import read_plink, read_bed, _PlinkDosageSource
from .genotype_model import Genotypes, VariantTable, SampleTable
from .bgen_io import read_bgen
from .sumstats import (Sumstats, read_sumstats, detect_columns,
                       _n_eff_scalar_value, _rescale_or_constant_n,
                       _n_eff_rescale_message, _warn_n_eff_rescale,
                       _n_eff_fitted_stats, _n_eff_offered_stats,
                       _n_eff_report_block, _has_file_n_eff,
                       _n_eff_source_columns, _sample_size_columns)
from .harmonize import (harmonize, diagnose_match, Harmonized,
                        coverage_message, reference_coverage,
                        _reference_coverage, _factorize, _norm_chrom)
from .ld import (compute_ld_blocks, save_ld_blocks, load_ld_blocks,
                 PreparedLDCache, prepare_ld_cache, _read_ld_cache_headers, subset_ld_blocks,
                 _save_ld_blocks_mmap_stream, _validate_ld_ridge,
                 _normalize_chrom, _normalize_alleles, _verify_genomic_order,
                 _start_payload_binding, _normalise_ld_selection, _block_shrink_keep)
from .prs import allele_frequency, score_and_stats
from ._qc_status import (ABSENT_LD_CACHE, AF_DIFF, DENTIST_OUTLIER,
                         LD_REFERENCE_INTERSECT, REANCHOR_DROPPED,
                         qc_status_counts)
from .reference_identity import (BuildMismatchError, check_sumstats_build,
                                 normalize_build, read_reference_record,
                                 reference_record_path)
from .qc import (qc_sumstats, sd_consistency_mask, dentist_outlier_mask,
                 estimate_ld_shrinkage, genomic_control_factor,
                 impute_n_eff, should_impute_n, af_concordance_mask,
                 gwas_af_on_counted_allele, _frequency_diagnostics)
from .ldpred3 import standardize_betas, ldpred3_by_blocks
from ._numba import HAVE_NUMBA
from .ld_repr import (LowRankLD, shrink_ld_blocks, _ridge_block,
                      _validate_shrinkage_params)
from .target import (PreparedTarget, _read_plink_metadata,
                     _sumstats_variant_selectors)
from .scoring import (ScoreResult, score_from_weights, _scoring_ncores,
                      _score_plink_streamed_with_stats,
                      _score_bgen_streamed_with_stats,
                      _score_draws_matrix)
from ._common import (_fixed_maf_alpha, _integer_at_least, _resolve_stochastic_seed,
                      _validate_funct_chains)
from .methods import (_method_spec, resolve_method, _select_ld_representation,
                      DEFAULT_MAF_ALPHA, DEFAULT_AUTO_UPDATE, DEFAULT_AUTO_BURN_IN,
                      DEFAULT_AUTO_NUM_ITER, DEFAULT_STOP_MIN_RETAINED)
from ._results import PRSResult, RunReport, _json_ready

# Import optional fit/reporting modules only at their dispatch sites.

__all__ = ["PRSResult", "RunReport", "ScoreResult", "run_ldpred3_prs",
           "preflight_prs", "score_from_weights", "load_genotypes"]

# Chunk scoring above this float64-workspace budget.
_SCORE_FLOAT_BUDGET = 2e9


def _fit_score_chunk(n_samples):
    """Variants per scoring chunk in a fit: the float64 budget over the samples."""
    return max(1, int(_SCORE_FLOAT_BUDGET // (8 * max(1, n_samples))))


def _inference_dict(res, *, r2_requested=True):
    """The h2/p/r2/alpha summary dict stored in ``PRSResult.inference``.

    ``rhat`` and ``chain_filter`` travel with the estimates they qualify: the
    intervals pool a relatively filtered chain subset, so a reader needs both
    selection provenance and the conditional mixing diagnostic. ``r2_trace``
    is compact enough for command-line-only plotting and preserves its pair-
    Rhat status under strict JSON conversion.
    """
    # Converted here, not only in RunReport.to_dict(), so dict equality, copying
    # and JSON encoders of this public container never meet NumPy's elementwise
    # comparisons; status fields keep the meaning of a non-finite value -> None.
    return _json_ready({
        "h2_est": res.h2_est, "h2_ci": res.h2_ci,
        "p_est": res.p_est, "p_ci": res.p_ci,
        "r2_est": res.r2_est, "r2_ci": res.r2_ci,
        "r2_requested": bool(r2_requested),
        "r2_summary": getattr(res, "r2_summary", None),
        "fixed_score_r2": getattr(res, "fixed_score_r2", None),
        "n_chains": res.n_chains,
        "n_chains_kept": res.n_chains_kept,
        "rhat": getattr(res, "rhat", None),
        "mixing": getattr(res, "mixing", None),
        "mixing_all": getattr(res, "mixing_all", None),
        "ld_validity": getattr(res, "ld_validity", None),
        "finite_reference": getattr(res, "finite_reference", None),
        "sampling": getattr(res, "sampling", None),
        "chain_filter": getattr(res, "chain_filter", None),
        "r2_trace": getattr(res, "r2_trace", None),
        # Includes the fitted estimate/interval, effective clipped start,
        # bounds, retained-chain paths and status. It is absent for a fixed
        # MAF exponent.
        "alpha": getattr(res, "alpha", None),
        "auto_update": getattr(res, "auto_update", None),
        "draws": getattr(res, "draws", None),
    })


# Compute controls filtered for fitters without a parallel interface.
_SAMPLER_ONLY_KWARGS = frozenset({"ncores"})

# Functional controls accepted directly or through ``funct_params``.
_FUNCT_PARAMETER_NAMES = frozenset({
    "learn", "learn_variance", "h2_init", "p_init", "burn_in", "num_iter",
    "theta_every", "ridge", "h2_bounds", "annotation_names", "theta_init",
    "learn_theta", "n_chains", "seed", "annotation_start", "ncores",
    "lr8_score_bits",
})

# Controls routed to the multi-chain auto driver.
_AUTO_INFER_PARAMETER_NAMES = frozenset({
    "h2_init", "burn_in", "num_iter", "seed", "allow_jump_sign", "h2_bounds",
    "shrink_corr", "sample_every", "p_init_range", "p_prior",
    "qc_frac", "qc_quantile", "lr8_score_bits",
    # MAF-dependent slab prior; the multi-chain sampler normalises the weights
    # genome-wide exactly as single-chain auto does, and can re-fit the
    # exponent each sweep.
    "af", "alpha", "estimate_alpha", "auto_update", "variance_prior", "scale_move",
    "diagnose_null",
    "stop_on_convergence", "stop_check_every", "stop_min_retained",
    "stop_max_rhat", "stop_min_ess_bulk", "stop_min_ess_tail",
    "stop_max_rel_mcse",
})


def _resolve_n_eff_route(sumstats, n_eff, sumstats_cols):
    """Split scalar/column ``n_eff`` bindings into read kwargs and a target.

    Returns ``(read_kwargs, rescale_target, header, mapping)``: the
    ``read_sumstats`` kwargs, the scalar the file's per-variant N is anchored
    to after the read (``None`` when nothing rescales), and the file header and
    resolved ``detect_columns`` map, including direct N and case/control count
    columns. It is the one column resolution behind the fit and preflight. A *string* ``n_eff`` is
    a column selection and conflicts with ``sumstats_cols["n_eff"]``. A *scalar*
    does not: with file-derived N it only anchors that pattern's median after
    the read; with none it is the constant N.
    """
    cols = _sample_size_columns(sumstats_cols, "sumstats_cols")
    if isinstance(n_eff, str):
        if cols.get("n_eff") is not None:
            raise ValueError(
                "n_eff given twice: as a column name and as a column "
                f"override ({cols['n_eff']!r}). Pass one or the other.")
        header, mapping = detect_columns(sumstats, n_eff=n_eff, **cols)
        return {"n_eff": n_eff, **cols}, None, header, mapping
    scalar = _n_eff_scalar_value(n_eff)
    header, mapping = detect_columns(sumstats, **cols)
    if scalar is None:
        return {"n_eff": None, **cols}, None, header, mapping
    if _has_file_n_eff(mapping):
        # The file supplies the per-variant pattern; the scalar anchors
        # its median post-read. sumstats_cols["n_eff"], when present, rides
        # through **cols as the column override.
        return {"n_eff": None, **cols}, scalar, header, mapping
    return {"n_eff": scalar, **cols}, None, header, mapping


def _actual_ld_representation(blocks):
    """Describe the representations present in observed LD blocks."""
    present = set()
    for R, _ in blocks:
        if isinstance(R, LowRankLD):
            present.add("lr8" if R.is_int8 else "float32-lowrank")
            continue
        dtype = np.asarray(R).dtype
        if dtype == np.int8:
            present.add("int8")
        elif dtype == np.float32:
            present.add("float32-dense")
        else:
            present.add(f"{dtype.name}-dense")
    order = ("int8", "float32-dense", "lr8", "float32-lowrank")
    label = "+".join(
        [kind for kind in order if kind in present]
        + sorted(present.difference(order)))
    return label


def _imputation_options(impute_missing, params, ld_cache):
    """Check the requested imputation before trait I/O, in a fit or preflight."""
    if not isinstance(impute_missing, (bool, np.bool_)):
        raise TypeError("impute_missing must be a boolean")
    if not impute_missing:
        if params is not None:
            raise ValueError("impute_missing_params requires impute_missing=True")
        return None
    if ld_cache is None:
        raise ValueError(
            "impute_missing needs an LD cache that holds the variants to "
            "impute: pass ld_cache= (CLI --ld-cache). Build a "
            "reference-wide one with ld_out= and subset_to_sumstats=False "
            "(CLI --ld-out --no-subset-to-sumstats)")
    from .impute import DEFAULT_MIN_IMP_R2, DEFAULT_RIDGE
    params = dict(params or {})
    unknown = set(params) - {"min_imp_r2", "ridge"}
    if unknown:
        raise ValueError(
            f"unknown impute_missing_params key(s): {sorted(unknown)}")
    out = {"min_imp_r2": params.get("min_imp_r2", DEFAULT_MIN_IMP_R2),
           "ridge": params.get("ridge", DEFAULT_RIDGE)}
    for name, upper in (("min_imp_r2", 1.0), ("ridge", np.inf)):
        value = out[name]
        if (isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or not 0 <= value <= upper):
            raise ValueError(
                f"impute_missing_params[{name!r}] must be a number in "
                + ("[0, 1]" if name == "min_imp_r2" else "[0, inf)"))
        out[name] = float(value)
    return out


def _imputation_maf_floor(qc, qc_params):
    """The basic QC's ``min_maf``, which imputation candidates must also meet."""
    if not qc:
        return 0.0
    import inspect
    default = inspect.signature(qc_sumstats).parameters["min_maf"].default
    floor = (qc_params or {}).get("min_maf", default)
    return 0.0 if floor is None else float(floor)


def _require_imputable_ld(cache):
    """Check validated block headers, or the blocks of a caller-built cache."""
    if cache.blocks:
        has_dense_int8 = any(not isinstance(R, LowRankLD)
                             and getattr(R, "dtype", None) == np.int8
                             for R, _ in cache.blocks)
    else:
        has_dense_int8 = cache.metadata.get("has_dense_int8", False)
    if has_dense_int8:
        raise ValueError(
            "impute_missing does not support dense int8 (D8) LD blocks: "
            "quantisation can make them indefinite. Use a float32 dense or "
            "low-rank (LR8) cache")


def _cache_rows_in_target(variants, used, cached_ids, metadata, rows):
    """Bind cache rows to target variants the fit does not already use.

    A row binds when exactly one unused target variant has its ID and that
    variant has the cache's chromosome, position and both alleles in the
    cache's orientation. Returns the bound ``rows`` and their target indices.
    """
    empty = np.array([], dtype=np.int64)
    if not len(rows):
        return empty, empty
    free = np.ones(len(variants), dtype=bool)
    free[used] = False
    target = np.flatnonzero(free)
    if not target.size:
        return empty, empty
    target_ids = np.asarray(variants.id).astype(str)[target]
    order = np.argsort(target_ids, kind="stable")
    sorted_ids = target_ids[order]
    wanted = np.asarray(cached_ids).astype(str)[rows]
    left = np.searchsorted(sorted_ids, wanted, side="left")
    right = np.searchsorted(sorted_ids, wanted, side="right")
    unique = (right - left) == 1
    rows = np.asarray(rows)[unique]
    bound = target[order[left[unique]]]
    n = len(bound)
    same = ((metadata["chrom"][rows] == _normalize_chrom(variants.chrom[bound], n))
            & (metadata["pos"][rows]
               == np.asarray(variants.pos[bound], dtype=np.int64))
            & (metadata["counted_allele"][rows]
               == _normalize_alleles(variants.a1[bound], "counted_allele", n))
            & (metadata["other_allele"][rows]
               == _normalize_alleles(variants.a2[bound], "other_allele", n)))
    return rows[same], bound[same]


def _close_block_leases(leases):
    """Close mmap block owners in reverse acquisition order."""
    for lease in reversed(leases):
        lease.close()


def _subset_ld_with_lease(blocks, selection, leases, *, releasable=None):
    """Track private disk-backed subsets without acquiring caller-owned LD.

    ``releasable`` names the block collection this run may destroy once a
    subset replaces it: a cache the pipeline opened itself, LD it built, or an
    earlier subset of its own. An ordinary in-memory list is consumed slot by
    slot, so its blocks and their copies are never all resident together; any
    owner (a leased ``_MMapBlocks``) releases its list entries once the new
    subset exists. Whole blocks and contiguous LR8 views may borrow its
    mapping, which stays open until the run closes its leases.
    """
    from .ld import _is_consumable_ld_list
    owned = releasable is not None and blocks is releasable
    consume = owned and _is_consumable_ld_list(blocks)
    subset = (subset_ld_blocks(blocks, selection, consume=True) if consume
              else subset_ld_blocks(blocks, selection))
    if (leases is not None and subset is not blocks
            and callable(getattr(subset, "close", None))):
        leases.append(subset)
    if owned and not consume and subset is not blocks:
        blocks.clear()
    return subset


def _release_harmonize_index(variants):
    """Drop a run-local table's harmonisation ID-index memo.

    Returns whether a memo was held, so a test can assert the release rather
    than trust an attribute name.
    """
    from .harmonize import _CACHE_ATTR, _INDEX_CACHE_LOCK
    namespace = getattr(variants, "__dict__", None)
    if namespace is None:
        return False
    with _INDEX_CACHE_LOCK:
        return namespace.pop(_CACHE_ATTR, None) is not None


def _normalize_shrink_params(params):
    """Validate spectral-shrinkage options and fill their public defaults."""
    params = dict(params or {})
    unknown = set(params) - {"max_shrink", "intensity", "min_block"}
    if unknown:
        raise ValueError(f"unknown ld_shrink_params key(s): {sorted(unknown)}")
    values = {"max_shrink": 0.5, "intensity": 1.0, "min_block": 1}
    values.update(params)
    max_shrink, intensity, min_block = _validate_shrinkage_params(
        values["max_shrink"], values["intensity"], values["min_block"])
    return {
        "max_shrink": max_shrink,
        "intensity": intensity,
        "min_block": min_block,
    }


def load_genotypes(path, *, sample_path=None, variant_ids=None,
                   variant_positions=None):
    """Read genotypes from a PLINK prefix or a ``.bgen`` file (auto-detected).

    ``variant_ids`` and ``variant_positions`` restrict the read by either key —
    via BED seeks for PLINK and a filtered scan for BGEN — so coordinate fallback
    does not load an unrestricted dosage matrix.
    """
    if str(path).lower().endswith(".bgen"):
        return read_bgen(path, sample_path=sample_path, variant_ids=variant_ids,
                         variant_positions=variant_positions)
    if sample_path is not None:
        raise ValueError("sample_path is for BGEN only; PLINK uses its .fam file")
    return read_plink(path, variant_ids=variant_ids,
                      variant_positions=variant_positions)


def _load_genotype_metadata(path, *, sample_path=None, variant_ids=None,
                            variant_positions=None):
    """Read sample/variant tables without decoding BGEN dosages or opening BED."""
    if str(path).lower().endswith(".bgen"):
        return read_bgen(
            path, sample_path=sample_path, variant_ids=variant_ids,
            variant_positions=variant_positions, metadata_only=True)
    return _read_plink_metadata(
        path, variant_ids=variant_ids, variant_positions=variant_positions)


def _require_cache_provenance(metadata):
    """The same cache contract applies with and without target genotypes."""
    if (metadata["schema_version"] < 3
            or not metadata["provenance_complete"]
            or not metadata["shrinkage_recorded"]
            or not metadata["ridge_recorded"]):
        raise ValueError(
            "ld_cache lacks complete schema-v3 alignment/transform provenance "
            "(or newer: coordinates, counted/other alleles, AF, N, ridge and "
            "shrinkage state); rebuild it with the current ldpred3 via "
            "ld_out= (CLI --ld-out)")


@dataclass
class _FitMetadata:
    """Variant and sample tables needed once dosages have been aligned."""

    variants: VariantTable
    samples: SampleTable
    source_index: np.ndarray
    n_total: int


def _cache_reference_metadata(cache):
    if cache.closed:
        raise ValueError("prepared ld_cache is closed")
    meta = cache.metadata
    _require_cache_provenance(meta)
    m = len(cache.variant_ids)
    variants = VariantTable(
        id=cache.variant_ids, chrom=meta["chrom"], pos=meta["pos"],
        a1=meta["counted_allele"], a2=meta["other_allele"], cm=np.zeros(m)).freeze()
    empty = np.array([], dtype=str)
    samples = SampleTable(empty, empty, np.array([], dtype=np.int64),
                          np.array([], dtype=float))
    return _FitMetadata(variants, samples, np.arange(m), m)


def _take_dosage_columns(dosage, index):
    """Select columns while preserving views for identity/contiguous indices."""
    subset = getattr(dosage, "subset", None)
    if subset is not None:
        return subset(index)
    index = np.asarray(index)
    if index.dtype == bool:
        if index.shape != (dosage.shape[1],):
            raise ValueError("dosage mask has the wrong length")
        index = np.flatnonzero(index)
    index = index.astype(np.int64, copy=False)
    if index.ndim != 1:
        raise ValueError("dosage column index must be one-dimensional")
    if index.size == 0:
        return dosage[:, :0]
    start = int(index[0])
    if np.array_equal(index, np.arange(start, start + index.size)):
        if start == 0 and index.size == dosage.shape[1]:
            return dosage
        return dosage[:, start:start + index.size]
    return dosage[:, index]


def _subset_aligned_dosages(target_dos, ld_dos, index):
    """Subset target/reference columns once when in-sample LD aliases target."""
    if target_dos is None:
        ld_out = (None if ld_dos is None
                  else _take_dosage_columns(ld_dos, index))
        return None, ld_out
    shared = ld_dos is target_dos
    target_out = _take_dosage_columns(target_dos, index)
    ld_out = (target_out if shared else
              None if ld_dos is None else _take_dosage_columns(ld_dos, index))
    return target_out, ld_out


_CACHE_ALIGNMENT_ID_CHUNK = 65536


def _cache_alignment_order(cached_ids, cached_chrom, cached_pos,
                           current_ids, current_chrom, current_pos, *,
                           return_cache_index=False):
    """Map current variants to cache order with a low-allocation fast path.

    A cache may be a reference-wide superset of the current trait.  The return
    value therefore orders the *current* variants found in the cache by their
    cache positions; absent ones are dropped (callers count them), an ID cached
    at other coordinates raises, and extra cached variants are harmless.  With ``return_cache_index=True``
    the selected cache positions are returned as a second value so callers can
    take the corresponding principal submatrices from the cached LD blocks.
    """
    if (len(cached_ids) == len(current_ids)
            and np.array_equal(cached_ids, current_ids)
            and np.array_equal(cached_chrom, current_chrom)
            and np.array_equal(cached_pos, current_pos)):
        # The general path's duplicate-key rejection, by one integer sort
        # instead of tuple lists, sets and dicts for an already-aligned cache.
        sort_order = np.lexsort((cached_pos, cached_chrom, cached_ids))
        left, right = sort_order[:-1], sort_order[1:]
        if np.any((cached_ids[left] == cached_ids[right])
                  & (cached_chrom[left] == cached_chrom[right])
                  & (cached_pos[left] == cached_pos[right])):
            raise ValueError(
                "ld_cache contains duplicate ID/coordinate keys; rebuild it "
                "via ld_out= (CLI --ld-out)")
        return (None, None) if return_cache_index else None

    # A reference-wide cache can be much larger than one trait. Keep Python
    # lookup storage proportional to the current trait, then scan cache arrays
    # once; a million-entry cache-sized tuple dictionary is an avoidable peak.
    current_at = {
        (vid, chrom, pos): i
        for i, (vid, chrom, pos) in enumerate(
            zip(current_ids, current_chrom, current_pos))
    }
    if len(current_at) != len(current_ids):
        raise ValueError(
            "the current harmonised genotypes contain duplicate ID/coordinate "
            "keys, so ld_cache alignment is ambiguous")
    found = np.full(len(current_ids), -1, dtype=np.int64)
    # Screen IDs before coordinate lookups. Convert only one bounded chunk
    # to Python strings: a sparse trait must not copy the full reference.
    present_ids = dict.fromkeys((key[0] for key in current_at), False)
    for first in range(0, len(cached_ids), _CACHE_ALIGNMENT_ID_CHUNK):
        ids = cached_ids[first:first + _CACHE_ALIGNMENT_ID_CHUNK]
        ids = ids.tolist() if isinstance(ids, np.ndarray) else list(ids)
        candidates = [i for i, vid in enumerate(ids) if vid in present_ids]
        for local in candidates:
            vid = ids[local]
            present_ids[vid] = True
            cache_i = first + local
            current_i = current_at.get((vid, cached_chrom[cache_i],
                                        cached_pos[cache_i]))
            if current_i is None:
                continue
            if found[current_i] >= 0:
                raise ValueError(
                    "ld_cache contains duplicate selected ID/coordinate keys; "
                    "rebuild it via ld_out= (CLI --ld-out)")
            found[current_i] = cache_i
    missing_i = np.flatnonzero(found < 0)
    coordinate_mismatch = [
        (current_ids[i], current_chrom[i], current_pos[i]) for i in missing_i
        if present_ids[current_ids[i]]
    ]
    if coordinate_mismatch:
        examples = [f"{vid}:{chrom}:{pos}"
                    for vid, chrom, pos in coordinate_mismatch[:3]]
        raise ValueError(
            f"ld_cache has {len(coordinate_mismatch)} variant coordinate "
            f"mismatch(es) (e.g. {examples}); check genome build and rebuild "
            "the cache via ld_out= (CLI --ld-out)")
    order = np.flatnonzero(found >= 0)
    if not order.size:
        raise ValueError("no harmonised variants are present in ld_cache")
    order = order[np.argsort(found[order], kind="stable")]
    selected = found[order]
    if return_cache_index:
        return order, selected
    return order


def _cache_ids_unique(cache):
    """Whether ``cache``'s variant IDs are unique; memoised on the cache."""
    unique = getattr(cache, "_variant_ids_unique", None)
    if unique is None:
        ids = cache.variant_ids
        # Sort indices, then compare neighbours in bounded strips (as
        # _validate_cache_output_ids): no second genome-wide string array.
        order = np.argsort(ids, kind="stable")
        unique = True
        for lo in range(1, len(ids), 65536):
            hi = min(lo + 65536, len(ids))
            if np.any(ids[order[lo:hi]] == ids[order[lo - 1:hi - 1]]):
                unique = False
                break
        object.__setattr__(cache, "_variant_ids_unique", unique)
    return unique


def _cache_own_rows(variants, var_index, cache):
    """Alignment of a fit harmonised against ``cache``'s own variant table.

    A cache-only fit harmonises the GWAS to the table
    :func:`_cache_reference_metadata` builds from the cache's arrays, so
    ``var_index`` already holds cache rows (allelign returns them sorted and
    unique), with the cache's coordinates and alleles. The general path would
    rebuild that answer by matching every ID again (about 2 s and 0.6 GB at
    HapMap3+ scale). Returns ``(order, cache_index)`` as
    :func:`_validated_cache_alignment` does, or ``None`` to use the general
    path: a table that is not the cache's own, rows out of order, or duplicate
    cache IDs (which the general path refuses).
    """
    meta = cache.metadata
    if not (variants.id is cache.variant_ids and variants.chrom is meta["chrom"]
            and variants.pos is meta["pos"]
            and variants.a1 is meta["counted_allele"]
            and variants.a2 is meta["other_allele"]):
        return None
    rows = np.asarray(var_index)
    m = len(cache.variant_ids)
    if (rows.ndim != 1 or rows.size == 0 or rows.dtype.kind not in "iu"
            or rows[0] < 0 or rows[-1] >= m
            or (rows.size > 1 and np.any(rows[1:] <= rows[:-1]))):
        return None
    if not _cache_ids_unique(cache):
        return None
    if rows.size == m:
        return None, None
    return np.arange(rows.size, dtype=np.int64), rows.astype(np.int64, copy=False)


def _validated_cache_alignment(variants, var_index, cached_ids, metadata, *,
                               cache=None):
    """Shared fit/preflight check of selected loci and counted alleles.

    Both callers have already required complete provenance through
    :func:`_cache_reference_metadata`. ``cache`` (the prepared cache) enables
    the shortcut for a fit harmonised against the cache's own variant table.
    """
    if cache is not None:
        own = _cache_own_rows(variants, var_index, cache)
        if own is not None:
            return own
    current_ids = np.asarray(variants.id[var_index]).astype(str)
    order, cache_index = _cache_alignment_order(
        cached_ids, metadata["chrom"], metadata["pos"], current_ids,
        _normalize_chrom(variants.chrom[var_index], len(var_index)),
        np.asarray(variants.pos[var_index], dtype=np.int64),
        return_cache_index=True)
    aligned = var_index if order is None else var_index[order]
    selected = slice(None) if cache_index is None else cache_index
    current_counted = _normalize_alleles(
        variants.a1[aligned], "counted_allele", len(aligned))
    current_other = _normalize_alleles(
        variants.a2[aligned], "other_allele", len(aligned))
    bad = np.flatnonzero(
        (metadata["counted_allele"][selected] != current_counted)
        | (metadata["other_allele"][selected] != current_other))
    if bad.size:
        examples = [str(cached_ids[selected][i]) for i in bad[:3]]
        raise ValueError(
            f"ld_cache has {len(bad)} allele-orientation mismatch(es) "
            f"(e.g. {examples}); cached LD counts a different allele, so "
            "rebuild it via ld_out= (CLI --ld-out)")
    return order, cache_index


def _positions_in_sorted_universe(universe, query):
    """Map integer ``query`` values to a strictly sorted universe in O(m) memory.

    Missing values map to ``-1``.  NumPy's binary search avoids a Python
    ``dict`` entry per universe variant, whose object overhead dominates a
    million-variant reference-wide cache even though both inputs are int64.
    """
    universe = np.asarray(universe, dtype=np.int64)
    query = np.asarray(query, dtype=np.int64)
    if universe.ndim != 1 or query.ndim != 1:
        raise ValueError("universe and query indices must be one-dimensional")
    if universe.size == 0:
        raise ValueError("reference-wide cache universe is empty")
    if np.any(universe[1:] <= universe[:-1]):
        raise ValueError(
            "reference-wide cache target indices must be strictly increasing")
    positions = np.searchsorted(universe, query)
    in_bounds = positions < universe.size
    matched = np.zeros(query.size, dtype=bool)
    if np.any(in_bounds):
        bounded = np.flatnonzero(in_bounds)
        matched[bounded] = universe[positions[bounded]] == query[bounded]
    result = np.full(query.size, -1, dtype=np.int64)
    result[matched] = positions[matched]
    return result


@dataclass
class _ReferenceWideLD:
    """LD-reference dosages plus their canonical target-variant rows."""

    dosage: object
    target_index: np.ndarray
    n_dropped_duplicate_keys: int = 0


def _reference_af_for_maf_prior(af):
    """LD-reference frequencies for the MAF slab prior.

    Monomorphic 0/1 entries carry no architecture information. Replace them
    with the median of the remaining frequencies so :func:`maf_slab_weights`
    does not abort an otherwise valid external-LD fit.
    """
    af = np.asarray(af, dtype=float)
    if af.ndim != 1 or af.size == 0 or not np.all(np.isfinite(af)):
        raise ValueError(
            "reference allele frequencies for the MAF-dependent prior must be "
            "a finite one-dimensional vector")
    if np.any((af < 0.0) | (af > 1.0)):
        raise ValueError(
            "reference allele frequencies for the MAF-dependent prior must be "
            "in [0, 1]")
    polymorphic = (af > 0.0) & (af < 1.0)
    if not np.any(polymorphic):
        raise ValueError(
            "MAF-dependent prior needs at least one LD-reference frequency "
            "in (0, 1)")
    if np.all(polymorphic):
        return af
    out = af.copy()
    out[~polymorphic] = float(np.median(af[polymorphic]))
    return out


#: Warn when in-sample LD is built from a target smaller than this many
#: block-sizes. A default 500-SNP block on fewer than 1,000 samples is
#: already noisy and often rank-deficient.
_INSAMPLE_LD_NREF_FACTOR = 2


def _ld_reference_n(ld_dos):
    """Sample count of an in-memory or streamed LD dosage source."""
    shape = getattr(ld_dos, "shape", None)
    if shape is None or len(shape) < 1:
        return None
    return int(shape[0])


def _track_removed_ld_r2(blocks, selection, removed_r2, ncores=1):
    """``removed_r2`` for the rows a principal subset of ``blocks`` keeps.

    ``removed_r2[j]`` is the summed ``r^2`` between row ``j`` and the rows
    this run has removed from its block, so a stored panel score minus it is
    the score over the rows still fitted. This subset's removals are added
    before the block loses them; a block where that costs more than rescoring
    its kept rows is marked NaN instead (rescored when LDSC runs). The result
    follows the subset's row order: ascending, as ``subset_ld_blocks``
    returns it.
    """
    from .ldsc import _block_removed_r2, _map_ld_blocks, _removed_r2_is_cheaper
    selection = np.asarray(selection)
    if selection.dtype == np.bool_:
        keep = selection.copy()
    else:
        keep = np.zeros(removed_r2.size, dtype=bool)
        keep[selection] = True
    out = removed_r2.copy()
    work = []
    for R, idx in blocks:
        idx = np.asarray(idx)
        local = keep[idx]
        if local.all() or not local.any():
            continue
        kept_rows = idx[local]
        if np.isnan(out[kept_rows[0]]):
            continue        # already rescored at LDSC time
        removed = np.flatnonzero(~local)
        if _removed_r2_is_cheaper(R, removed.size):
            work.append((R, np.flatnonzero(local), removed, kept_rows))
        else:
            out[kept_rows] = np.nan
    added = _map_ld_blocks(lambda w: _block_removed_r2(w[0], w[1], w[2]),
                           work, ncores)
    for (_R, _kept, _removed, kept_rows), delta in zip(work, added):
        out[kept_rows] += delta
    return out[keep]


def _fit_variant_ld_scores(blocks, *, panel_scores=None, panel_block_sizes=None,
                           panel_index=None, removed_r2=None, ncores=1):
    """Uncorrected LD scores over the fitted variants, for LD Score regression.

    ``ell_j`` sums ``r_jk^2`` over the fitted variants of ``j``'s block: the
    scores of the model the fit uses, which match a GWAS that lacks part of a
    panel. Panel-wide scores also count the variants the GWAS lacks; at 71%
    coverage they lowered intercepts below one on GWAS without genomic
    control. With stored panel scores, a block takes its panel score minus
    the mass ``removed_r2`` tracked as the run removed its other variants
    (:func:`_track_removed_ld_r2`), or the panel score itself if it kept every
    variant; other blocks are rescored. ``panel_index`` maps fitted rows to
    panel rows.

    Returns ``(ell, width, counts)``: scores, each variant's fitted block
    width (for the finite-reference correction) and the number of blocks
    taken from the panel as stored, from the panel less removed variants,
    and rescored.
    """
    blocks = list(blocks)
    m = sum(int(np.asarray(idx).size) for _, idx in blocks)
    ell = np.empty(m)
    width = np.empty(m)
    counts = {"panel": 0, "panel_less_removed": 0, "rescored": 0}
    if panel_scores is not None:
        sizes = np.asarray(panel_block_sizes, dtype=np.int64)
        stops = np.cumsum(sizes)
        starts = stops - sizes
        panel_index = np.asarray(panel_index, dtype=np.int64)
        if removed_r2 is not None and np.asarray(removed_r2).shape != (m,):
            removed_r2 = None
    todo = []
    for R, idx in blocks:
        idx = np.asarray(idx)
        width[idx] = idx.size
        if panel_scores is not None:
            rows = panel_index[idx]
            lo, hi = int(rows.min()), int(rows.max())
            b = int(np.searchsorted(stops, lo, side="right"))
            # Rows of one panel block, each once: its stored scores sum over
            # that block's variants.
            if (b < sizes.size and lo >= starts[b] and hi < stops[b]
                    and np.unique(rows).size == idx.size):
                if idx.size == sizes[b]:
                    ell[idx] = panel_scores[rows]
                    counts["panel"] += 1
                    continue
                if removed_r2 is not None:
                    less = np.asarray(removed_r2)[idx]
                    if np.all(np.isfinite(less)):
                        ell[idx] = panel_scores[rows] - less
                        counts["panel_less_removed"] += 1
                        continue
        todo.append((R, idx))
    from .ldsc import _block_ld_score_list
    computed = _block_ld_score_list((R for R, _ in todo), ncores)
    for (_, idx), (score, _k) in zip(todo, computed):
        ell[idx] = score
    counts["rescored"] = len(todo)
    return ell, width, counts


def _exact_allele_frequency(dosage):
    """Whether :func:`allele_frequency` counts ``dosage`` in exact integers.

    Then each column's frequency is independent of the other columns in the
    array or chunk, so frequencies subset alongside a column selection equal
    a fresh pass over the selection. A float sum's rounding can depend on the
    layout, so float dosage (BGEN) is not claimed.
    """
    if isinstance(dosage, _PlinkDosageSource):
        return True
    return (isinstance(dosage, np.ndarray) and dosage.dtype.kind in "iu"
            and dosage.dtype.itemsize <= 2)


class _VariantStatusTracker:
    """Per-input-variant terminal QC status (the ``qc_out=`` table).

    Codes live in *raw sumstats-file row space*. Stage hooks mark drops
    through the two index maps that connect the row spaces: ``alive_raw``
    (post-QC row -> raw row) and ``h.src_index`` (harmonised row -> post-QC
    row, whose values survive every ``_take_aligned`` subset). A row's code
    is the first stage that dropped it; rows still at 0 when the table is
    written are the fitted variants.
    """

    def __init__(self):
        self.codes = None
        self.alive_raw = None
        self._ident = None

    def bind_raw(self, ss):
        """Capture the input identity columns; allocate the code array."""
        self.codes = np.zeros(len(ss), dtype=np.int8)
        self._ident = (ss.id, ss.chrom, ss.pos, ss.ea, ss.oa)

    def set_alive(self, keep):
        self.alive_raw = (np.flatnonzero(keep) if keep is not None
                          else np.arange(len(self.codes)))

    def mark_post_qc(self, post_qc_rows, code):
        post_qc_rows = np.asarray(post_qc_rows)
        if post_qc_rows.size:
            self.codes[self.alive_raw[post_qc_rows]] = code

    def absorb_post_qc_codes(self, reasons):
        """Copy per-post-QC-row terminal codes (harmonise reasons) to raw."""
        hit = np.flatnonzero(reasons)
        if hit.size:
            self.codes[self.alive_raw[hit]] = reasons[hit]

    def mark_harmonized(self, h, dropped_positions, code):
        dropped_positions = np.asarray(dropped_positions)
        if dropped_positions.size:
            raw = self.alive_raw[h.src_index[dropped_positions]]
            self.codes[raw] = code

    def mark_harmonized_mask(self, h, keep_mask, code):
        """Mark the harmonised rows a keep-mask selection drops."""
        self.mark_harmonized(h, np.flatnonzero(~np.asarray(keep_mask)), code)

    def mark_harmonized_codes(self, h, row_codes):
        """Per-row codes over the current harmonised rows (0 = kept)."""
        hit = np.flatnonzero(row_codes)
        if hit.size:
            self.codes[self.alive_raw[h.src_index[hit]]] = row_codes[hit]

    def write(self, path):
        from ._qc_status import write_qc_status_table
        vid, chrom, pos, ea, oa = self._ident
        return write_qc_status_table(path, id=vid, chrom=chrom, pos=pos,
                                     ea=ea, oa=oa, codes=self.codes)


def _read_sumstats_for_fit(sumstats, n_eff, sumstats_cols, qc, qc_params,
                           tracker=None, route=None):
    """Read the GWAS, anchor file-derived N at a supplied scalar, and QC.

    The anchor runs *before* QC, so the filters, harmonisation and the fit all
    see the rescaled N: direct N or case/control-derived N keeps its pattern
    and its median is pulled down to the scalar (an upward rescale is refused
    with a warning). With no usable values, the scalar applies as a constant.
    The report describes the N source as read, before the rescale.
    Shared by the fit and :func:`preflight_prs`, which passes the ``route``
    it already resolved. Returns ``(ss, qc_log, rescale_record, n_raw)``.
    """
    read_kwargs, rescale_target, _header, n_mapping = (
        route if route is not None
        else _resolve_n_eff_route(sumstats, n_eff, sumstats_cols))
    ss = read_sumstats(sumstats, **read_kwargs)
    n_columns = _n_eff_source_columns(ss, n_mapping)
    n_eff_block = _n_eff_report_block(
        file_column=n_columns.get("n_eff"), file_columns=n_columns,
        offered=_n_eff_offered_stats(
            ss.n_eff if n_columns else None, len(ss)),
        supplied_scalar=_n_eff_scalar_value(n_eff))
    rescale_record = None
    if rescale_target is not None:
        rescale_record = _rescale_or_constant_n(ss, rescale_target)
        _warn_n_eff_rescale(rescale_record, stacklevel=4)
        n_eff_block["transform"] = rescale_record
    n_raw = len(ss)
    if tracker is not None:
        tracker.bind_raw(ss)          # identity columns, pre-subset
    qc_log = {}
    keep = None
    if qc:
        keep, qc_log = qc_sumstats(
            ss, **(qc_params or {}),
            reasons=tracker.codes if tracker is not None else None)
        ss = ss.subset(keep)
    elif ss.parse_log is not None:
        qc_log["sumstats_parse"] = dict(ss.parse_log)
    if tracker is not None:
        tracker.set_alive(keep)
    if rescale_record is not None:
        qc_log["n_eff_rescale"] = rescale_record
    qc_log["n_eff"] = n_eff_block
    return ss, qc_log, rescale_record, n_raw


def _gc_ancestry_mismatch_hint(af_log, gc_applied):
    """Whether a GC rescale should be flagged as possibly ancestry, not GC.

    The AF-concordance valve (``applied is False`` with a failing fraction)
    or a modest positive correlation plus many failing variants is the
    mismatch shape; a skipped EAF column is not.
    """
    if not gc_applied or not isinstance(af_log, dict):
        return False
    if "skipped" in af_log:
        return False
    if af_log.get("applied") is False and float(af_log.get("frac_failing") or 0.0) > 0.0:
        return True
    return (float(af_log.get("frac_failing") or 0.0) > 0.05
            and float(af_log.get("af_corr") or 1.0) < 0.9)


def _warn_small_insample_ld(n_ref, block_size, qc_log, *, stacklevel=3):
    """Warn when the target is too small to be its own LD panel."""
    if n_ref is None:
        return
    limit = _INSAMPLE_LD_NREF_FACTOR * int(block_size)
    if int(n_ref) >= limit:
        return
    warnings.warn(
        f"in-sample LD uses n_ref={int(n_ref)} samples with block_size="
        f"{int(block_size)}; blocks this large are noisy or rank-deficient "
        "on a small target. Pass ld_prefix= / --ld-prefix for an external "
        "LD reference when the target is small or is not the discovery "
        "ancestry.",
        UserWarning,
        stacklevel=stacklevel,
    )
    qc_log["insample_ld_warning"] = {
        "n_ref": int(n_ref),
        "block_size": int(block_size),
    }


#: Alignment-severity valve thresholds (SMARTpred's quarantine fractions,
#: applied to the shared ``reference_coverage`` diagnosis). Below either
#: fraction the fit is no longer a genome-wide analysis of that reference:
#: h2 and polygenicity describe only the covered variants, the LD blocks are
#: nearly empty, and the LD-consistency screen leaves most windows below its
#: minimum size.
_ALIGNMENT_CRITICAL_DEFAULTS = {
    "critical_match_fraction": 0.1,
    "critical_coverage_fraction": 0.1,
}


def _identity_report(record, check):
    """What a run reports as ``qc_log["reference_identity"]`` (``None`` if empty)."""
    if record is None and check is None:
        return None
    pick = (lambda key: None if record is None else record[key])
    return {"genome_build": pick("genome_build"), "ancestry": pick("ancestry"),
            "source": pick("source"), "status": pick("status"),
            "sumstats_build_check": check}


def _check_reference_options(ld_cache, ld_prefix, ld_sample_path,
                             sumstats_build, reanchor_on_identifier):
    """Refuse conflicting LD-reference options; return the normalized build."""
    if ld_cache is not None and ld_prefix is not None:
        raise ValueError("pass either ld_cache or ld_prefix, not both")
    if ld_sample_path is not None and ld_prefix is None:
        raise ValueError("ld_sample_path requires ld_prefix")
    if ld_sample_path is not None and not str(ld_prefix).lower().endswith(".bgen"):
        raise ValueError("ld_sample_path is for BGEN only")
    if ld_cache is None and (sumstats_build is not None or reanchor_on_identifier):
        raise ValueError("sumstats_build and reanchor_on_identifier use the LD "
                         "cache's identity record and identifiers; pass ld_cache")
    return normalize_build(sumstats_build, name="summary-statistics build")


def _check_ld_likelihood(mode, *, ridge, shrunk=False, shrink_corr=1.0):
    if not isinstance(mode, str) or mode not in ("off", "report", "shrink"):
        raise ValueError("ld_likelihood must be 'off', 'report' or 'shrink'")
    if mode == "shrink" and (ridge or shrunk or shrink_corr != 1.0):
        raise ValueError(
            "ld_likelihood='shrink' needs unshrunk LD. Do not combine it with "
            "ld_ridge, ld_shrink, a pre-shrunk cache or non-unit shrink_corr")


def _check_dentist_option(dentist, ld_out, subset_to_sumstats):
    """A trait-specific screen cannot define a reusable whole-panel cache."""
    if dentist is not None and not isinstance(dentist, (bool, np.bool_)):
        raise TypeError("dentist must be a boolean or None")
    if dentist and ld_out is not None and not subset_to_sumstats:
        raise ValueError(
            "dentist=True is trait-specific and cannot define a reusable "
            "reference-wide ld_out cache; build the cache without DENTIST")
    return bool(dentist)  # Explicit upfront screen only.


def _check_cache_ridge(recorded, requested):
    """Refuse an LD cache built with a different ridge than requested."""
    if not np.isclose(recorded, requested, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"ld_cache was built with ld_ridge={recorded:g}, not the "
            f"requested ld_ridge={requested:g}; rebuild it via ld_out= "
            "(CLI --ld-out)")


def _reanchor_for_fit(ss, reference_variants, tracker):
    """Re-stamp ``ss`` coordinates from the cache by identifier, tracking the drops.

    The rows it cannot anchor (identifier absent from the cache, held at
    several loci, or missing) are removed; with ``--qc-out`` they carry the
    ``reanchor_dropped`` reason and every later stage keeps indexing the right
    raw rows.
    """
    from .prepare import _reanchor_on_identifier
    anchored, log, keep = _reanchor_on_identifier(
        ss, reference_variants, label="LD cache", warning_stacklevel=4,
        return_keep=True)
    if tracker is not None:
        tracker.mark_post_qc(np.flatnonzero(~keep), REANCHOR_DROPPED)
        tracker.alive_raw = tracker.alive_raw[keep]
    return anchored, log


def _alignment_critical_verdict(coverage, params):
    """``None`` when the alignment can carry a genome-wide estimand.

    Otherwise ``(scale, cause, remedy)`` for the two refusal shapes: a
    suspected genome-build mismatch (the reference holds the unmatched rows'
    identifiers at *different* coordinates), or an aligned panel too small a
    part of the reference to carry a genome-wide estimand. Reads the shared
    :func:`~ldpred3.harmonize.reference_coverage` diagnosis rather than
    re-deriving it, so a CLI run, a bipred run and a SMARTpred run refuse the
    same input.
    """
    matched = int(coverage["n_matched"])
    n_cache = int(coverage["n_cache"])
    frac_ref = float(coverage["frac_of_reference"])
    scale = (f"matched {matched:,} of {n_cache:,} reference variants "
             f"({frac_ref:.1%})")
    if coverage.get("build_mismatch_suspected"):
        elsewhere = int(coverage.get("n_unmatched_id_elsewhere") or 0)
        return (
            scale,
            f"{elsewhere:,} unmatched rows carry an identifier the reference "
            "holds at different coordinates, which is a genome-build mismatch "
            "(e.g. GRCh38 statistics against a GRCh37 reference)",
            "supply statistics on the reference's build or a reference on "
            "the statistics' build")
    if (frac_ref < params["critical_coverage_fraction"]
            or float(coverage["frac_of_sumstats"])
            < params["critical_match_fraction"]):
        if coverage["reason"] == "target_reference_intersection":
            return (scale, "the alignment falls below the configured coverage "
                    "threshold after intersecting the GWAS and LD reference "
                    "with the target", "check which target variants share "
                    "identifiers, coordinates and alleles with the reference")
        return (
            scale,
            "the alignment falls below the configured coverage threshold; "
            "this can also occur when a genome-wide GWAS covers a sparse "
            "subset of a much denser reference",
            "check the genome build, the identifier column, and whether the "
            "deposit covers the genome or only its significant hits. After "
            "verifying genome-wide coverage, use alignment_check=False "
            "(CLI: --no-alignment-check) to accept the sparse subset")
    return None


def _check_alignment_severity(coverage, alignment_check, alignment_check_params,
                              *, stacklevel=2):
    """Refuse (or, opted out, warn on) a critically misaligned panel.

    Harmonisation's coverage warning describes a thin alignment and lets the
    operator decide; this valve is the point where description stops being
    enough, because the numbers a fit on such a panel reports are the ones
    most likely to be believed. With ``alignment_check=False`` the same
    verdict is a warning and the fit proceeds -- the library records and
    warns, and quarantine enforcement stays with applications.
    """
    params = dict(_ALIGNMENT_CRITICAL_DEFAULTS)
    if alignment_check_params is not None:
        if not isinstance(alignment_check_params, Mapping):
            raise TypeError("alignment_check_params must be a mapping or None")
        unknown = sorted(set(alignment_check_params) - set(params))
        if unknown:
            raise ValueError("unsupported alignment_check_params: "
                             + ", ".join(unknown))
        params.update(alignment_check_params)
    for name, value in params.items():
        if (isinstance(value, (bool, np.bool_))
                or not np.isfinite(value) or not 0 < value <= 1):
            raise ValueError(f"{name} must be a finite fraction in (0, 1]")
    verdict = _alignment_critical_verdict(coverage, params)
    if verdict is None:
        return
    scale, cause, remedy = verdict
    detail = f"{scale}. {cause[0].upper() + cause[1:]}; {remedy}."
    if alignment_check:
        raise ValueError(
            f"refusing to fit -- {detail} Pass alignment_check=False / "
            "--no-alignment-check to fit this panel anyway.")
    warnings.warn(
        f"alignment severity: {detail} Fitting anyway because "
        "alignment_check=False.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )


def _fixed_indices(requested, ids, rows):
    """Resolve lead IDs after the final QC, imputation and panel alignment."""
    found = dict.fromkeys(requested)
    for j, row in enumerate(rows):
        key = ids[row]
        if key in found:
            if found[key] is not None:
                raise ValueError(f"fixed_effects ID {key!r} is ambiguous after QC")
            found[key] = j
    for key, j in found.items():
        if j is None:
            raise ValueError(f"fixed_effects ID {key!r} is absent after QC")
    return list(found.values())


def _run_ldpred3_prs_impl(
        sumstats, plink=None, *, method="auto", block_size=500,
        n_eff=None, ld_prefix=None, ld_ridge=0.0,
        ld_cache=None, ld_out=None,
        sample_path=None, ld_sample_path=None, subset_to_sumstats=True,
        qc=True, qc_params=None, qc_out=None, sd_check=True,
        sd_check_params=None,
        af_check=True, af_check_params=None,
        alignment_check=True, alignment_check_params=None,
        impute_n=False, impute_n_params=None,
        impute_missing=False, impute_missing_params=None,
        dentist=None, dentist_params=None, ld_likelihood="report", g_sensitivity=None,
        ld_shrink=False, ld_shrink_params=None,
        ld_lowrank=False, ld_lowrank_params=None,
        ld_stream=False,
        ld_int8=None,
        annotations=None, funct_params=None,
        auto_chains=1, ldsc_init=False, gc_correct=None,
        ldsc_chi2_cap=True, alpha=None, estimate_alpha=False,
        auto_update=None, variance_prior=None, fixed_effects=None, fixed_effects_c=None,
        infer=False, infer_params=None, infer_r2=True, keep_draws=0,
        progress=None, sumstats_build=None, reanchor_on_identifier=False,
        sumstats_cols=None, info_correct=False, score=True,
        prepared_target=None, lr8_score_bits=None, _block_leases=None,
        **ldpred3_kwargs):
    """Fit GWAS summary statistics and optionally score a PLINK/BGEN target.

    Full contract: docs/pipeline.md. ``sumstats`` is a file path; ``plink`` is
    a PLINK prefix, BGEN path, or ``PreparedTarget``. ``method`` selects auto,
    grid, inf, funct, lassosum2 or laplace; model controls pass through as
    keywords (functional controls may use ``funct_params``). Annotations align
    by variant ID; a cache-bound panel binds by row; in-memory arrays use
    target-file variant order. The per-variant ``prior_weights`` (grid/auto)
    and ``penalty_factors`` (lassosum2) follow the same target-file order and
    are aligned to the fitted variants by variant ID, so a reordered LD cache
    or QC drop cannot move a variant's prior onto another SNP. ``progress``
    receives event dicts from the multi-chain auto estimator only and never
    changes a result.

    LD comes from the target in blocks of at most ``block_size``, unless
    ``ld_prefix`` supplies a panel or ``ld_cache`` a validated cache.
    ``ld_out`` writes a cache (reference-wide unless ``subset_to_sumstats``);
    ``ld_stream`` writes it memory-mappable. ``ld_int8``/``ld_lowrank`` select
    D8/LR storage: automatic formats fall back for incompatible consumers,
    forced formats raise. ``ld_ridge``/``ld_shrink`` must match a cache's
    recorded values.

    ``sumstats_build`` is checked against the cache identity record before
    reading: a mismatch refuses the fit; no record warns.
    ``reanchor_on_identifier`` takes each row's locus from the cache variant
    with the same identifier (not a liftover); failures are dropped and
    counted in ``qc_log["reanchor"]``. Both need ``ld_cache``.

    Order: harmonise, alignment-severity valve (``alignment_check``), QC,
    SD/AF checks, optional N imputation, optional DENTIST, then fit.
    ``*_params`` keywords override the matching :mod:`ldpred3.qc` call.
    ``dentist=True`` screens up front. It runs before ``gc_correct``,
    so its cutoff is conservative on a deflated GWAS. Its exclusions affect
    trait-subset ``ld_out`` caches and preclude reference-wide cache writing.
    ``qc_out`` writes the per-variant terminal QC table before sampling.

    ``impute_missing`` (needs ``ld_cache``) adds the cache variants that have
    no usable statistic to the fit, with standardized effects imputed from
    the typed variants of their LD block (:mod:`ldpred3.impute`). It runs
    last, after every screen and after LDSC, so no check sees an imputed
    value. Variants the AF, SD or DENTIST screens removed, and those below
    the QC ``min_maf`` in the reference, are not imputed.
    ``impute_missing_params`` takes ``min_imp_r2`` and ``ridge``. The result
    marks them in ``imputed`` / ``imp_r2``; see docs/imputation.md.
    A scalar ``n_eff`` anchors a per-variant N median downward only; see
    ``qc_log["n_eff"]``.

    ``alpha`` sets the MAF slab prior; ``estimate_alpha`` fits it in
    multi-chain auto. ``ldsc_init`` initialises h2; ``seed=None`` draws and
    reports a root seed (multi-chain funct requires an explicit seed).
    ``gc_correct`` controls the low-intercept genomic-control diagnostic:
    ``None`` (default) reports the LDSC intercept without rescaling SEs,
    ``True`` opts in to reversing an assumed genomic-control deflation, and
    ``False`` skips the diagnostic. A low intercept alone does not establish
    prior genomic control (LD-dependent effect variance or reference mismatch
    can also lower it), so the reversal is opt-in.
    ``auto_chains > 1`` averages quality-filtered chains. ``infer`` reports
    h2, p and the historical signed-r2 diagnostic, whose quantiles are not
    calibrated accuracy intervals; ``infer_r2=False`` skips that work.
    ``auto_update``/``variance_prior`` follow
    :func:`ldpred3_auto_infer`; ``infer_params`` overrides top-level settings
    in multi-chain fits.
    Experimental single-chain global Auto accepts ``fixed_effects="auto"``
    or a sequence of variant IDs. IDs must match uniquely after QC.
    ``fixed_effects_c`` sets the final cutoff in predictive SDs after background adjustment (default 6).

    Additional multi-chain auto controls accepted via ``**ldpred3_kwargs``
    include ``seed``, ``burn_in``, ``num_iter``, ``sample_every``, ``h2_init``,
    ``h2_bounds`` (legacy), ``p_init_range``, ``p_prior``,
    ``shrink_corr``, ``allow_jump_sign``, ``qc_frac``, ``qc_quantile``
    and ``diagnose_null``. The pipeline supplies ``af`` from the LD reference
    for MAF-dependent priors. The joint scale move (``scale_move=True``) runs
    only with independent Gibbs and constant N within each LD block.
    For early stopping use ``stop_on_convergence``, ``stop_check_every``,
    ``stop_min_retained``, ``stop_max_rhat``, ``stop_min_ess_bulk``,
    ``stop_min_ess_tail`` and ``stop_max_rel_mcse``.

    ``score=False`` returns effects on the LD-reference scale without target
    scoring. With ``ld_cache`` and ``score=False``, ``plink`` may be omitted.
    By default, ``ld_likelihood="report"`` profiles the observed discovery
    contrasts after filtering, using the bounded discovery LDSC h². QC
    records the estimate or the reason it is unavailable. Use ``"off"``
    to skip profiling or ``"shrink"`` to require and apply the estimate
    to the fit. The LD cache and imputation keep their original matrices.
    In shrink mode Auto also checks G on that original LD. If G is
    undefined, it keeps the likelihood fit. Above 5 an experimental rule
    compares 1%, 3% and 10% shrinkage unless ``g_sensitivity=False``.
    By default the high-G branch first screens observed z once with the
    primary shrinkage (``dentist=False`` skips this). The initial fit also
    competes if the panel is unchanged. The smallest finite positive G
    on the retained original LD determines all exported results. Ties
    favour less shrinkage. The grid's standardized weights and
    diagnostics are in ``sensitivity_weights`` and ``qc_log["g_sensitivity"]``.
    Global auto and funct accept ``lr8_score_bits=16`` or ``8`` for optional
    Rust sweeps on D8, D32 and contiguous LR8 blocks.

    Returns
    -------
    PRSResult
        Aligned effects, variant metadata, QC logs and, when requested, target
        scores with frozen dosage mean/SD.
    """
    if method == "lassosum2":
        if (ldpred3_kwargs.get("validation_beta") is not None
                or (ldpred3_kwargs.get("lfdr") is not None
                    and np.ndim(ldpred3_kwargs["lfdr"]) != 0)):
            raise ValueError(
                "per-variant lassosum selection data must be aligned after QC; "
                "use lassosum2 on harmonised arrays, or supply an externally "
                "chosen s_seq/lambda_seq to the pipeline")
    if info_correct:
        raise ValueError("info_correct was removed: multiplying standardized effects by sqrt(INFO) "
                         "is not a valid general dosage correction; filter with min_info instead")
    if sample_path is not None and plink is not None and not (
            isinstance(plink, PreparedTarget) and plink.format == "bgen"
            or str(plink).lower().endswith(".bgen")):
        raise ValueError("sample_path is for BGEN only; PLINK uses its .fam file")
    if isinstance(plink, PreparedTarget):
        if prepared_target is not None and prepared_target is not plink:
            raise ValueError("plink and prepared_target name different prepared targets")
        prepared_target = plink
        plink = prepared_target.path
    if prepared_target is not None:
        if not prepared_target.matches(
                plink if plink is not None else prepared_target.path,
                sample_path=sample_path):
            raise ValueError(
                "plink or sample_path does not match the prepared target")
        plink = prepared_target.path
        if sample_path is None:
            sample_path = prepared_target.sample_path

    requested_method = method
    spec = resolve_method(method, annotations)
    method = spec.name
    if method != requested_method:
        warnings.warn(
            f"annotations were given with method={requested_method!r}; fitting "
            "method='funct' (an annotation-informed prior, not auto). Pass "
            "method='funct' explicitly to silence this warning.",
            UserWarning, stacklevel=3)  # caller -> run_ldpred3_prs -> impl
    auto_chains = _integer_at_least("auto_chains", auto_chains, 1)
    update_controls = {}
    if auto_update is not None:
        update_controls["auto_update"] = auto_update
    if variance_prior is not None:
        update_controls["variance_prior"] = variance_prior
    infer_updates = {
        key: value for key, value in (infer_params or {}).items()
        if key in ("auto_update", "variance_prior")
    }
    if method != "auto" and (update_controls or infer_updates):
        raise ValueError("auto_update/variance_prior apply only to method='auto'")
    multi_auto = method == "auto" and (infer or auto_chains > 1)
    if fixed_effects is not None:
        if method != "auto" or multi_auto or not ldpred3_kwargs.get("global_hyper", True):
            raise ValueError("fixed_effects requires single-chain global Auto without infer")
        if not isinstance(fixed_effects, str):
            fixed_effects = tuple(fixed_effects)
            if (not fixed_effects or any(not isinstance(key, str) or not key for key in fixed_effects)
                    or len(set(fixed_effects)) != len(fixed_effects)):
                raise ValueError("fixed_effects needs unique variant IDs")
        elif fixed_effects != "auto":
            raise ValueError("fixed_effects must be 'auto' or a sequence of variant IDs")
    if fixed_effects_c is not None:
        from ._common import _finite_control
        if fixed_effects != "auto":
            raise ValueError("fixed_effects_c requires fixed_effects='auto'")
        ldpred3_kwargs["c"] = _finite_control("fixed_effects_c", fixed_effects_c, lower=0.)
    check_g = method == "auto" and ld_likelihood == "shrink"
    if g_sensitivity is not None:
        if not isinstance(g_sensitivity, (bool, np.bool_)):
            raise ValueError("g_sensitivity must be True, False or None")
        if not check_g:
            raise ValueError("g_sensitivity requires method='auto' and ld_likelihood='shrink'")
    if lr8_score_bits is not None:
        if method != "funct":
            from ._rust import require_rust
            require_rust(lr8_score_bits, method, ldpred3_kwargs.get("global_hyper", True))
        ldpred3_kwargs["lr8_score_bits"] = lr8_score_bits
    if multi_auto:
        # Resolve the shared worker budget before LD construction and stopping
        # checks; infer_params wins without being forwarded a second time.
        infer_params = dict(infer_params or {})
        ldpred3_kwargs["ncores"] = _integer_at_least(
            "ncores", infer_params.pop("ncores", ldpred3_kwargs.get("ncores", 1)), 1)
        if infer_params.get("lr8_score_bits") is not None:
            # The driver checks this too, but only once the LD exists.
            from ._rust import require_rust
            require_rust(infer_params["lr8_score_bits"], method)
    keep_draws = _integer_at_least("keep_draws", keep_draws, 0)
    if keep_draws > 0 and not infer:
        raise ValueError(
            "keep_draws requires infer=True: effect draws exist only on the "
            "multi-chain auto path")
    if infer_updates and not multi_auto:
        raise ValueError("auto-update controls in infer_params require "
                         "infer=True or auto_chains>1")
    stop_requested = bool(
        (infer_params or {}).get("stop_on_convergence",
                                 ldpred3_kwargs.get("stop_on_convergence")))
    if stop_requested:
        # ldpred3_auto_infer repeats this check, but only once the LD
        # reference exists; on a genome-wide run that is hours later.
        if not multi_auto:
            raise ValueError("stop_on_convergence requires the multi-chain "
                             "auto estimator (infer=True or auto_chains>1)")
        # Fewer cores than chains is fine: the chains share the cores sweep
        # by sweep, but they must run as concurrent threads.
        planned_ncores = int(ldpred3_kwargs.get("ncores", 1))
        if planned_ncores < 2:
            raise ValueError(
                "stop_on_convergence runs the chains as concurrent threads "
                f"that meet at shared checkpoints, so ncores ({planned_ncores}) "
                "must be at least 2")
        from .infer import _check_first_checkpoint
        schedule = {key: ldpred3_kwargs[key] for key in ("num_iter", "stop_min_retained")
                    if key in ldpred3_kwargs}
        schedule.update((key, value) for key, value in (infer_params or {}).items()
                        if key in ("num_iter", "stop_min_retained"))
        _check_first_checkpoint(
            _integer_at_least("stop_min_retained", schedule.get(
                "stop_min_retained", DEFAULT_STOP_MIN_RETAINED), 4),
            _integer_at_least("num_iter", schedule.get("num_iter", DEFAULT_AUTO_NUM_ITER), 1))
    if method == "auto":
        from ._auto_updates import validate_auto_update
        effective = dict(ldpred3_kwargs)
        effective.update(update_controls)
        effective.setdefault("estimate_alpha", estimate_alpha)
        if multi_auto:
            effective.update(infer_params or {})
        effective_update = effective.get("auto_update", DEFAULT_AUTO_UPDATE)
        validate_auto_update(
            effective_update, effective.get("variance_prior"),
            estimate_alpha=effective.get("estimate_alpha", False),
            p_prior=effective.get("p_prior", (1.0, 1.0)))
        if keep_draws > 0 and effective_update == "ldpred2-mle":
            # The posterior bundle refuses these draws for the same reason.
            raise ValueError(
                "keep_draws does not support auto_update='ldpred2-mle': its "
                "empirical-Bayes draws are not joint-posterior samples (choose "
                "'independent-gibbs' or 'legacy'; interpretation depends on "
                "the update and settings)")
        if (effective_update != "legacy"
                and not ldpred3_kwargs.get("global_hyper", True)):
            raise ValueError("non-legacy auto_update requires global_hyper=True; "
                             "its variance prior is defined across fitted variants")
        ldpred3_kwargs.update(update_controls)
    if ldsc_init and not spec.supports_ldsc_init:
        raise ValueError(f"ldsc_init is not supported for method='{method}'")
    if not isinstance(score, (bool, np.bool_)):
        raise TypeError("score must be a boolean")
    score = bool(score)
    if plink is None:
        if ld_cache is None or score:
            raise ValueError("omitting plink requires ld_cache and score=False")
        if sample_path is not None:
            raise ValueError("sample_path requires a target genotype file")
    if method == "funct":
        # Resolve both documented parameter routes before genotype or LD I/O so
        # conflicts, typos and controls belonging to another model fail cheaply.
        funct_params = _normalize_funct_params(funct_params, ldpred3_kwargs)
        if funct_params.get("lr8_score_bits") is not None:
            from ._rust import require_rust
            require_rust(funct_params["lr8_score_bits"], method)
        _validate_funct_chains(
            funct_params.get("n_chains", 1), funct_params.get("num_iter", DEFAULT_AUTO_NUM_ITER),
            funct_params.get("seed"))
        ldpred3_kwargs = {
            key: value for key, value in ldpred3_kwargs.items()
            if key not in _FUNCT_PARAMETER_NAMES
        }
        if (isinstance(annotations, (str, os.PathLike))
                and "annotation_names" in funct_params):
            raise ValueError(
                "annotation_names is only valid for an in-memory annotations "
                "array; file column names come from the table header")
    # Worker budget for LD construction and the LD-consistency screen. The
    # functional route has just moved its ncores into funct_params.
    ncores = (funct_params if method == "funct" else ldpred3_kwargs).get(
        "ncores", 1)
    if ldsc_init:
        if (method == "auto"
                and ldpred3_kwargs.get("h2_init") is not None):
            raise ValueError(
                "ldsc_init cannot be combined with an explicit h2_init")
        if (method == "funct"
                and funct_params.get("h2_init") is not None):
            raise ValueError(
                "ldsc_init cannot be combined with an explicit h2_init")
        if (method in ("grid", "inf", "laplace")
                and ldpred3_kwargs.get("h2") is not None):
            raise ValueError(
                "ldsc_init cannot be combined with an explicit h2")
    ld_ridge = _validate_ld_ridge(ld_ridge, name="ld_ridge")
    fit_options = effective if method == "auto" else ldpred3_kwargs
    _check_ld_likelihood(ld_likelihood, ridge=ld_ridge, shrunk=ld_shrink,
                         shrink_corr=fit_options.get("shrink_corr", 1.0))
    # Dispatch below tests identity (``is True`` / ``is not False``), so an
    # accepted value must be exactly None, True or False: 1 or np.True_ would
    # otherwise pass a membership test yet silently run as report-only.
    if gc_correct is not None and not isinstance(gc_correct, (bool, np.bool_)):
        raise ValueError(
            "gc_correct must be None (report the LDSC intercept, the default), "
            "True (opt in to reversing an assumed genomic-control deflation) "
            "or False (skip the diagnostic)")
    if gc_correct is not None:
        gc_correct = bool(gc_correct)
    if method != "auto" and auto_chains != 1:
        raise ValueError("auto_chains applies only to method='auto'")
    # A seed on a closed-form fit is a no-op; reject it before IO, like the
    # other no-op options.
    if ldpred3_kwargs.get("seed") is not None and method in ("inf", "lassosum2"):
        raise ValueError(
            f"seed applies only to stochastic methods (auto, grid, laplace, "
            f"funct); method={method!r} is deterministic")
    # ``alpha=None`` means "unset": the MAF-dependent default applies where the
    # prior exists (auto/grid) and the flat prior everywhere else, so a fit with
    # method='inf' or 'lassosum2' is not refused for a default nobody chose.
    # An explicit value is still validated against the method below.
    alpha_explicit = alpha is not None
    if alpha is None:
        alpha = DEFAULT_MAF_ALPHA if method in ("auto", "grid") else -1.0
    alpha = _fixed_maf_alpha(alpha)
    if alpha_explicit and alpha != -1.0 and method not in ("auto", "grid"):
        raise ValueError("alpha (the MAF-dependent prior) applies to "
                         "method='auto' or 'grid' only")
    if estimate_alpha:
        if method != "auto":
            raise ValueError("estimate_alpha applies to method='auto' only")
        if not (infer or auto_chains > 1):
            raise ValueError(
                "estimate_alpha needs the multi-chain auto estimator "
                "(infer=True or auto_chains>1); the single-chain sampler takes "
                "a fixed alpha")
    if infer and not spec.supports_inference:
        raise ValueError("infer=True applies only to method='auto'")
    if not isinstance(infer_r2, (bool, np.bool_)):
        raise TypeError("infer_r2 must be a boolean")
    if not infer_r2 and not infer:
        raise ValueError("infer_r2=False requires infer=True; PGS-only fits "
                         "already skip predictive-r2 samples")
    if ld_stream and ld_out is None:
        raise ValueError("ld_stream=True requires ld_out=...; it controls the "
                         "construction and format of a cache being written")
    sumstats_build = _check_reference_options(
        ld_cache, ld_prefix, ld_sample_path, sumstats_build,
        reanchor_on_identifier)
    if ld_cache is not None and not subset_to_sumstats:
        raise ValueError(
            "subset_to_sumstats=False applies only when building fresh LD")
    if (ld_cache is not None and ld_out is not None
            and os.path.realpath(os.fspath(ld_cache))
            == os.path.realpath(os.fspath(ld_out))):
        raise ValueError(
            "ld_out cannot overwrite ld_cache; use a different output path")
    impute_missing_params = _imputation_options(
        impute_missing, impute_missing_params, ld_cache)
    # Cache rows the reference-consistency screens removed; never imputed.
    screened_rows = []
    # Positions of this fit's variants in the LD panel, when the blocks came
    # from a cache. Lets LD-score regression use the panel's own scores and M.
    panel_index = None
    reference_wide_cache = bool(
        ld_cache is None and ld_out is not None and not subset_to_sumstats)
    enable_grid = check_g and (g_sensitivity is None or bool(g_sensitivity))
    conditional_screen = enable_grid and dentist is None
    dentist = _check_dentist_option(dentist, ld_out, subset_to_sumstats)

    if method == "grid":
        p = ldpred3_kwargs.get("p")
        if p is None:
            raise ValueError("method='grid' requires p=...; use method='auto' to "
                             "estimate the causal fraction")
        if isinstance(p, (bool, np.bool_)) or not np.isfinite(p) or not 0 < p <= 1:
            raise ValueError("p must be in (0, 1]")
        h2 = ldpred3_kwargs.get("h2")
        if h2 is None and not ldsc_init:
            raise ValueError("method='grid' requires h2=... or ldsc_init=True; "
                             "use method='auto' to estimate heritability")
        if (h2 is not None and (isinstance(h2, (bool, np.bool_))
                                or not np.isfinite(h2) or h2 <= 0)):
            raise ValueError("h2 must be > 0")
    elif method in ("inf", "laplace"):
        h2 = ldpred3_kwargs.get("h2")
        if method == "inf" and h2 is None and not ldsc_init:
            raise ValueError("method='inf' requires h2=... or ldsc_init=True; "
                             "the low-level fit cannot infer a genome-wide "
                             "heritability from each block independently")
        if (h2 is not None and (isinstance(h2, (bool, np.bool_))
                                or not np.isfinite(h2) or h2 <= 0)):
            raise ValueError("h2 must be > 0")
    if ld_shrink:
        ld_shrink_params = _normalize_shrink_params(ld_shrink_params)
    cache_meta = None
    identity = None
    if _block_leases is None:
        _block_leases = []
    # A cache opened here from a path belongs to this run: once a subset
    # replaces its blocks (and the panel LD scores are memoised), they are
    # released. A caller's PreparedLDCache is never modified.
    cache_owned = False
    if ld_cache is not None:
        if not isinstance(ld_cache, PreparedLDCache):
            if (isinstance(ld_cache, (str, os.PathLike))
                    and os.path.isfile(reference_record_path(ld_cache))):
                # The identity check below hashes the payload sidecars the
                # load is about to validate; scan them alongside it.
                _start_payload_binding(ld_cache)
            ld_cache = prepare_ld_cache(ld_cache)
            _block_leases.append(ld_cache)
            cache_owned = True
        cache_meta = _cache_reference_metadata(ld_cache)
        if impute_missing:
            # Refuse before reading the summary statistics.
            _require_imputable_ld(ld_cache)
        record = read_reference_record(ld_cache)
        identity = _identity_report(
            record, check_sumstats_build(sumstats_build, record, ld_cache.path))
    # PLINK dosages are block-readable even when building fresh in-sample LD.
    # Do not couple bounded genotype I/O to the optional output-cache format:
    # the full samples-by-variants matrix can dwarf every D8 LD block combined.
    # The MAF-dependent prior uses the same block-readable reference frequencies.
    is_bgen_target = str(plink).lower().endswith(".bgen")
    # PLINK can always defer target dosage to the streamed scorer. BGEN with a
    # cache or external panel is metadata-only even when scoring: the scorer
    # streams selected columns instead of materialising n_samples × n_variants.
    stream_target = (
        not is_bgen_target
        or ld_prefix is not None
        or ld_cache is not None
    )
    tracker = _VariantStatusTracker() if qc_out is not None else None
    prepared = _prepare_prs_inputs(
        sumstats, plink, n_eff=n_eff, sumstats_cols=sumstats_cols, qc=qc,
        qc_params=qc_params, subset_to_sumstats=subset_to_sumstats,
        tracker=tracker,
        sample_path=sample_path, ld_prefix=ld_prefix,
        ld_sample_path=ld_sample_path,
        prepared_target=prepared_target,
        cache_meta=cache_meta, ld_cache=ld_cache,
        alignment_check=alignment_check,
        alignment_check_params=alignment_check_params,
        metadata_only_target=stream_target,
        # PLINK references are block-readable whichever target format is scored.
        stream_ld=(ld_cache is None),
        reference_wide=reference_wide_cache,
        reanchor_on_identifier=reanchor_on_identifier,
        whole_target=impute_missing)
    if ld_cache is not None:
        *prepared, (order, cache_index) = prepared
    if reference_wide_cache:
        (geno, h, ss_src, target_dos, ld_dos, chrom,
         qc_log, wide_ld) = prepared
    else:
        (geno, h, ss_src, target_dos, ld_dos, chrom,
         qc_log) = prepared
    del prepared
    if isinstance(geno, Genotypes):
        # Aligned dosages (including any views) now own their buffers. The
        # original decoded matrix is no longer needed solely for its tables.
        geno = _FitMetadata(geno.variants, geno.samples, geno.source_index, geno.n_total)
    if identity is not None:
        qc_log["reference_identity"] = identity
    from ._kernels import _env_switch_on
    from ._numba import FAST_MATH
    qc_log["method"] = {"requested": requested_method, "resolved": method}
    qc_log["numerical_policy"] = {
        "numba": bool(HAVE_NUMBA), "fast_math": bool(FAST_MATH),
        "requested": {name: _env_switch_on(env) for name, env in (
            ("lr8_f32_dot", "LDPRED3_LR8_F32_DOT"),
            ("infer_lockstep", "LDPRED3_INFER_LOCKSTEP"))},
        "lr8_f32_dot": False, "infer_lockstep": False}
    if score and len(geno.samples) < 2:
        raise ValueError("fit-and-score target scaling needs at least two samples; "
                         "fit with score=False and apply frozen weights to an individual")
    # Harmonisation is finished and nothing later reads its ID-index memo
    # (cache alignment and annotation matching take their own paths). These
    # tables were built for this run, so the memo (~0.3 GB on a 1.4M-variant
    # reference) need not ride through the fit. A caller's prepared target
    # keeps its memo for reuse.
    if (prepared_target is None
            or geno.variants is not getattr(prepared_target, "variants", None)):
        _release_harmonize_index(geno.variants)
    if cache_meta is not None:
        _release_harmonize_index(cache_meta.variants)

    # An array has one row per original target variant (cache row for a
    # cache-only fit). Validate that contract now. h.var_index carries the
    # row selection through cache reordering, QC and imputation.
    in_memory_annotations = (annotations is not None
                             and not isinstance(annotations, (str, os.PathLike)))
    if in_memory_annotations:
        annotations = np.asarray(annotations)
        if (annotations.ndim not in (1, 2) or annotations.shape[0] == 0
                or (annotations.ndim == 2 and annotations.shape[1] == 0)):
            raise ValueError(
                "annotations must be a non-empty 1D or 2D matrix")
        if annotations.shape[0] != geno.n_total:
            raise ValueError(
                "in-memory annotations must have one row per variant in the "
                f"original target file ({geno.n_total}); got {annotations.shape[0]}")
    # Per-variant model inputs share that contract; check their length now,
    # before LD construction, and align them to the fitted variants below.
    for _key in ("prior_weights", "penalty_factors"):
        _value = ldpred3_kwargs.get(_key)
        if _value is None:
            continue
        _value = np.asarray(_value, dtype=float)
        if _value.shape != (geno.n_total,):
            raise ValueError(
                f"{_key} must have one entry per variant in the original "
                f"target file ({geno.n_total}); got shape {_value.shape}. "
                "It is aligned to the fitted variants by variant ID, like "
                "in-memory annotations.")
        ldpred3_kwargs[_key] = _value
    if ld_prefix is None and ld_cache is None:
        _warn_small_insample_ld(
            _ld_reference_n(ld_dos), block_size, qc_log, stacklevel=3)

    # Per-variant INFO aligned to the current harmonised set (via the source-row
    # map), for the INFO-aware SD-consistency diagnostic;
    # None when no INFO column present.
    def _info_now():
        if ss_src is None or h.src_index is None:
            return None
        vals = np.asarray(ss_src.info, float)[h.src_index]
        return vals if np.any(np.isfinite(vals)) else None

    def _gwas_af_now():
        """Reported effect-allele frequency, re-oriented to the counted allele.

        ``None`` when the sumstats carry no usable frequency column, which is
        common enough that its absence must not be an error.
        """
        if ss_src is None or h.src_index is None:
            return None
        vals = gwas_af_on_counted_allele(ss_src.eaf, h.src_index, h.flipped)
        return vals if np.any(np.isfinite(vals)) else None

    cached_reference_af = None
    cached_n_ref = None
    cached_shrinkage = None
    cached_ridge = None
    cache_handle = None
    blocks = None
    applied_shrinkage = None
    fresh_stream_cache = False
    laplace_ldsc = method == "laplace" and ldpred3_kwargs.get("h2") is None
    # The intercept diagnostic runs unless explicitly disabled (gc_correct=
    # False); reversing it is opt-in (gc_correct=True). ldsc_init and laplace
    # need the regression regardless.
    profile_ld = ld_likelihood != "off"
    need_ldsc = ldsc_init or gc_correct is not False or laplace_ldsc or profile_ld
    # The block collection this run may destroy once a subset replaces it.
    releasable_blocks = None
    panel_scores_needed = False
    # LD Score regression's record of the r^2 each current row lost when the
    # run removed variants from its cache block (_track_removed_ld_r2). It is
    # valid only for the block list in removed_r2_blocks; any other change of
    # `blocks` leaves LDSC to rescore those blocks.
    removed_r2 = removed_r2_blocks = None
    # Per row of `blocks`, the factor a ridge or shrinkage put on its
    # off-diagonal LD, set once the LD is final and
    # subset with the blocks; LD Score regression divides it back out.
    ld_offdiag_keep = None

    def _subset_run_blocks(selection):
        """Subset the working LD, releasing what the run owns once replaced."""
        nonlocal blocks, releasable_blocks, removed_r2, removed_r2_blocks
        nonlocal ld_offdiag_keep
        if ld_offdiag_keep is not None:
            ld_offdiag_keep = ld_offdiag_keep[
                _normalise_ld_selection(selection, ld_offdiag_keep.size)]
        if (panel_scores_needed and blocks is releasable_blocks
                and blocks is cache_handle.blocks):
            # Full-panel scores must outlive the owned cache's block list,
            # even if a later DENTIST check rejects the fit.
            cache_handle.panel_ld_scores()
        # The removed variants' LD is read before the subset can release it.
        tracked = (_track_removed_ld_r2(blocks, selection, removed_r2, ncores)
                   if removed_r2 is not None and removed_r2_blocks is blocks
                   else None)
        subset = _subset_ld_with_lease(
            blocks, selection, _block_leases, releasable=releasable_blocks)
        if subset is not blocks:
            releasable_blocks = subset
        blocks = subset
        removed_r2 = tracked
        removed_r2_blocks = blocks if tracked is not None else None

    if ld_cache is not None:
        # Cached LD is authoritative: align the harmonised variants to its column
        # order. Input-dependent QC still runs below: a cache is reusable LD, not
        # permission to skip checks against the current summary statistics.
        # ld_cache was opened (and its provenance required) above.
        cache_handle = ld_cache
        blocks = cache_handle.blocks
        cached_ids = cache_handle.variant_ids
        cache_metadata = cache_handle.metadata
        cached_n_ref = cache_metadata["n_ref"]
        if impute_missing and cached_n_ref is not None:
            cached_n_ref = _integer_at_least("n_ref", cached_n_ref, 1)
        cached_shrinkage = cache_metadata["shrinkage"]
        cached_ridge = cache_metadata["ridge"]
        _check_ld_likelihood(ld_likelihood, ridge=cached_ridge,
                             shrunk=cached_shrinkage is not None)
        # Mirrors the LDSC branch below: the panel scores are read when LDSC
        # runs and the cache is not shrunk locally in this run.
        panel_scores_needed = need_ldsc and not (ld_shrink and cached_shrinkage is None)
        if panel_scores_needed:
            removed_r2 = np.zeros(len(cached_ids))
            removed_r2_blocks = blocks
        # Imputation takes its LD from the whole cache after the screens, so
        # the cache's own blocks must outlive the typed subset.
        if cache_owned and not impute_missing:
            releasable_blocks = blocks
        _check_cache_ridge(cached_ridge, ld_ridge)

        dropped_cache = 0 if order is None else len(h) - len(order)
        qc_log["n_drop_absent_ld_cache"] = dropped_cache
        if dropped_cache:
            if tracker is not None:
                tracker.mark_harmonized(
                    h, np.setdiff1d(np.arange(len(h)), order),
                    ABSENT_LD_CACHE)
            warnings.warn(f"dropping {dropped_cache} harmonised variants absent from ld_cache",
                          RuntimeWarning, stacklevel=2)

        if order is None:
            cached_reference_af = cache_metadata["reference_af"]
            panel_index = np.arange(len(cached_ids), dtype=np.int64)
        else:
            cached_reference_af = cache_metadata["reference_af"][cache_index]
            panel_index = cache_index
            h = _subset_harmonized(h, order)
            target_dos, ld_dos = _subset_aligned_dosages(
                target_dos, ld_dos, order)
            chrom = chrom[order]

    # Compute reference frequencies at most once and keep them aligned through
    # any subsequent filters. This avoids repeated full-panel float conversions
    # for impute-N, SD QC, and cache output.
    reference_af = cached_reference_af
    if ((not score or impute_n is not False or sd_check or af_check)
            and reference_af is None and ld_dos is not None):
        # A fit-only result still exports weights; its AF/SD scale must not
        # depend on whether an unrelated QC screen computed frequencies.
        reference_af = allele_frequency(ld_dos, chunk_size=block_size)

    def _take_aligned(selection, *, subset_blocks=False):
        """Apply one variant selection, in one order, to every aligned object."""
        nonlocal h, target_dos, ld_dos, chrom, reference_af, panel_index
        selection = np.asarray(selection)
        if subset_blocks:
            indices = (np.flatnonzero(selection) if selection.dtype == np.bool_
                       else selection)
            _subset_run_blocks(indices)
        h = _subset_harmonized(h, selection)
        target_dos, ld_dos = _subset_aligned_dosages(
            target_dos, ld_dos, selection)
        chrom = chrom[selection]
        if reference_af is not None:
            reference_af = reference_af[selection]
        if panel_index is not None:
            panel_index = panel_index[selection]

    # Allele-frequency concordance runs first, because an inverted allele
    # corrupts `reference_af` for that variant and both of the checks below
    # consume it: impute_n reads N off 1/(se^2 * 2f(1-f)), and the SD check
    # compares against sqrt(2f(1-f)). Catching an orientation error here gives
    # the accurate diagnosis; letting it through gives two vaguer ones.
    if af_check:
        af_gwas = _gwas_af_now()
        if af_gwas is None:
            qc_log["af_concordance"] = {"skipped": "no usable eaf column"}
        else:
            # A subtraction on [0, 1] can put a decimal tie one rounding
            # error above the limit. Resolve it before counting valve failures.
            af_params = dict(af_check_params or {})
            limit = float(af_params.get("max_af_diff", .1))
            if 0 < limit < 1:
                af_params["max_af_diff"] = min(1., limit + np.finfo(float).eps)
            keep_af, af_log, _ = af_concordance_mask(af_gwas, reference_af, **af_params)
            if "not_applied_reason" in af_log:
                af_log["not_applied_reason"] = af_log["not_applied_reason"].replace(
                    str(af_log["max_af_diff"]), str(limit))
            af_log["max_af_diff"] = limit
            qc_log["af_concordance"] = af_log
            n_check = _frequency_diagnostics(
                af_gwas, reference_af, h.se, h.n_eff, chrom, keep_af, af_log)
            qc_log["n_from_se"] = n_check
            if n_check.get("warned"):
                warnings.warn(
                    f"Constant N but {n_check['n_low']:,} of {n_check['n_testable']:,} "
                    f"variants ({n_check['fraction_low']:.1%}) have relative precision "
                    f"below {n_check['low_ratio']:.0%} from GWAS SE and EAF. "
                    "Check per-variant sample sizes, imputation quality and effect "
                    "scale. This diagnostic changes no sample sizes.",
                    UserWarning, stacklevel=2)
            if not af_log["applied"] or af_log["mirrored"]:
                # Warn, not only log: the valve refusing on an ancestry or
                # orientation mismatch is the check's most important outcome
                # and must reach API callers.
                reason = af_log.get("not_applied_reason") or (
                    f"GWAS and reference allele frequencies are {AF_ANTI_CORRELATED} "
                    f"(corr={af_log['af_corr']}): the frequency column or the "
                    "allele orientation is mirrored.")
                warnings.warn("allele-frequency concordance: " + reason,
                              UserWarning, stacklevel=2)
            if keep_af.sum() == 0:
                raise ValueError("all variants failed the allele-frequency "
                                 "concordance check")
            if not keep_af.all():
                if tracker is not None:
                    tracker.mark_harmonized_mask(h, keep_af, AF_DIFF)
                if impute_missing:
                    screened_rows.append(panel_index[~keep_af])
                _take_aligned(keep_af)

    # Per-variant effective-N imputation is an input correction and must precede
    # SD consistency, which explicitly uses N. Running it afterwards can discard
    # a variant under a bad reported global N before the repaired N can rescue it.
    # A scalar the caller passed is authoritative arithmetic, not a file-wide
    # placeholder to be refined; auto declines it. `n_eff` is the resolved
    # argument, a number when the caller gave one and a column name or None
    # otherwise.
    n_supplied = False
    if n_eff is not None and not isinstance(n_eff, str):
        try:
            n_supplied = float(n_eff) > 0.0
        except (TypeError, ValueError, OverflowError):
            n_supplied = False
    apply_impute, impute_reason = should_impute_n(
        impute_n, h.n_eff, n_from_caller=n_supplied)
    if apply_impute:
        # Where the panel fills missing EAF, imputation and the SD check
        # share 2f(1-f). Neither can then detect a frequency mismatch.
        af_entry = qc_log.get("af_concordance")
        # The guard counts only when the check actually covered the frequency
        # axis. Key presence is not that: af_concordance_mask writes "applied"
        # on both paths, and sets it False exactly when its valve refused on an
        # ancestry/orientation mismatch -- the case this warning exists for.
        # applied=True with too few testable variants tested nothing, and a
        # mirrored panel is invisible to the SD check either way.
        af_guarded = (af_check and isinstance(af_entry, dict)
                      and af_entry.get("applied") is True
                      and not af_entry.get("mirrored")
                      and af_entry.get("valve_active"))
        if not af_guarded:
            af_guard_reason = (
                "no af_concordance check ran" if not isinstance(af_entry, dict)
                else "af_check disabled" if not af_check
                else af_entry.get("not_applied_reason")
                or ("the frequency column or the allele orientation is mirrored"
                    if af_entry.get("mirrored") else
                    "too few testable variants for the concordance valve"))
            warnings.warn(
                "imputing per-variant effective N without the "
                f"allele-frequency {AF_CONCORDANCE_GUARD}. Where panel "
                "frequencies substitute for missing EAF, SD checks may "
                "miss a GWAS-vs-panel frequency mismatch. Map "
                "an EAF column (sumstats_cols={'eaf': ...} / --column "
                f"eaf=COL) to keep the frequency axis covered. ({af_guard_reason})",
                UserWarning, stacklevel=2)
        finite_n = h.n_eff[np.isfinite(h.n_eff)]
        if not finite_n.size or finite_n.max() <= 0:
            raise ValueError("no usable sample size: N imputation needs a finite positive anchor")
        n_total = float(finite_n.max())
        # Re-index after the AF exclusions. Noise in a small panel can
        # inflate the upper information quantile and depress every estimate.
        freq = _gwas_af_now()
        if freq is None:
            freq, n_panel = reference_af, len(h)
        else:
            missing = ~((freq > 0) & (freq < 1))
            n_panel = int(missing.sum())
            if n_panel:
                np.copyto(freq, reference_af, where=missing)
        n_imp, n_log = impute_n_eff(h.se, freq, n_total, **(impute_n_params or {}))
        n_log["n_panel_af"] = n_panel
        n_log["af_source"] = ("gwas" if not n_panel else
                              "panel" if n_panel == len(h) else "mixed")
        n_log["applied"] = True
        n_log["reason"] = impute_reason
        # Per-run and machine-readable: Python dedupes warnings by (message,
        # module, lineno), so in a batch of traits only the first would warn.
        n_log["af_guarded"] = bool(af_guarded)
        if not af_guarded:
            n_log["af_guard_reason"] = af_guard_reason
        qc_log["impute_n"] = n_log
        h.n_eff = n_imp
    else:
        qc_log["impute_n"] = {"applied": False, "reason": impute_reason}

    # Fail here, not three checks later: with no resolvable sample size the
    # first consumer to trip is the SD-consistency check (NaN implied SD), and
    # its "all variants failed" message names neither the cause nor a remedy.
    # Imputation is not a rescue in this corner -- it scales relative Ns to the
    # file's own maximum, which does not exist when nothing finite was read.
    if not np.any(np.isfinite(h.n_eff) & (h.n_eff > 0)):
        imputed = bool(qc_log.get("impute_n", {}).get("applied"))
        raise ValueError(
            "no usable sample size: the summary statistics carry no finite, "
            "positive per-variant N and no scalar n_eff was supplied, so "
            "effects cannot be standardized. Map an N column "
            "(sumstats_cols={'n_eff': ...} / --column n_eff=COL), pass "
            "n_eff= / --n-eff"
            + ("; imputation already ran and found no finite reported N to "
               "anchor its scale"
               if imputed else
               ", or enable impute_n=True / --impute-n to reconstruct "
               "per-variant N from the standard errors (imputation needs at "
               "least one finite reported N as its anchor)")
            + ".")

    # SD-consistency QC: compare the *current* sumstats-implied SD to reference-
    # panel SD. A cache is safely principal-subset when a current trait variant
    # fails; its coordinate/allele/transform provenance was already validated.
    if sd_check:
        # chrom is supplied by the pipeline so the anchor splits autosomes from
        # sex chromosomes; sd_check_params must not repeat it (a duplicate
        # keyword would raise, which is the loud failure wanted here).
        sd_reasons = (np.zeros(len(h), dtype=np.int8)
                      if tracker is not None else None)
        keep_sd, sd_log, _ = sd_consistency_mask(
            h.beta, h.se, h.n_eff, reference_af, info=_info_now(), chrom=chrom,
            **(sd_check_params or {}), reasons=sd_reasons)
        qc_log["sd_consistency"] = sd_log
        if keep_sd.sum() == 0:
            raise ValueError("all variants failed the SD-consistency check")
        if not keep_sd.all():
            if tracker is not None:
                tracker.mark_harmonized_codes(h, sd_reasons)
            if impute_missing:
                screened_rows.append(panel_index[~keep_sd])
            _take_aligned(keep_sd)

    if ld_cache is not None:
        # Alignment, AF and SD QC compose in panel_index without touching LD.
        # Materialize once before DENTIST or another numerical LD consumer.
        if len(panel_index) != len(cached_ids):
            _subset_run_blocks(panel_index)
        actual_repr = _actual_ld_representation(blocks)
        qc_log["ld_repr_actual"] = actual_repr
        # Preserve the established coarse cache labels for diagnostics readers;
        # the companion field above carries the exact D8/D32/LR8 layout.
        coarse = {"int8": "int8", "lr8": "lr8", "float32-lowrank": "lowrank"}
        qc_log["ld_repr"] = "cached-" + "+".join(sorted(
            {coarse.get(kind, "dense") for kind in actual_repr.split("+") if kind}))

    if ld_cache is None:
        if not reference_wide_cache:
            build_dos = ld_dos
            build_chrom = chrom
            build_variant_index = h.var_index
        else:
            build_dos = wide_ld.dosage
            build_variant_index = np.asarray(
                wide_ld.target_index, dtype=np.int64)
            build_chrom = geno.variants.chrom[build_variant_index]
            qc_log["ld_cache_library"] = {
                "n_variants": int(len(build_variant_index)),
                "n_dropped_duplicate_keys": int(
                    wide_ld.n_dropped_duplicate_keys),
                "universe": ("target" if ld_prefix is None
                             else "target_reference_intersection"),
            }
            del wide_ld
        build_n = int(build_dos.shape[0])
        cache_reference_af = None
        if ld_out is not None and not dentist:
            from .ld import _validate_cache_output_ids
            _validate_cache_output_ids(geno.variants.id[build_variant_index])
        ld_kw, use_int8 = _select_ld_representation(
            ld_int8, ld_shrink, ld_lowrank, block_size, ld_lowrank_params,
            qc_log, ld_ridge=ld_ridge, method=method)
        ld_kw["execution_log"] = qc_log.setdefault("ld_build_execution", {})
        # Stream directly to a new cache unless DENTIST may remove variants
        # before that cache is published.
        fresh_stream_cache = bool(ld_stream and ld_out is not None and not dentist)
        if fresh_stream_cache:
            reference_n = build_n
            # Here build_dos is ld_dos, and _take_aligned has applied every
            # QC selection to reference_af with it. From integer calls each
            # column's frequency is exact, so that is this pass's result.
            cache_reference_af = (
                reference_af if (not reference_wide_cache
                                 and reference_af is not None
                                 and len(reference_af) == build_dos.shape[1]
                                 and _exact_allele_frequency(build_dos))
                else allele_frequency(build_dos, chunk_size=block_size))
            block_iter = compute_ld_blocks(
                build_dos, chrom=build_chrom, block_size=block_size,
                ridge=ld_ridge,
                ncores=ncores, _iterator=True,
                **ld_kw)
            if ld_shrink:
                requested_shrinkage = dict(ld_shrink_params)

                def _shrunk(source):
                    for block in source:
                        yield shrink_ld_blocks(
                            [block], reference_n,
                            **requested_shrinkage)[0]

                block_iter = _shrunk(block_iter)
                applied_shrinkage = requested_shrinkage
            _save_ld_blocks_mmap_stream(
                ld_out, block_iter, geno.variants.id[build_variant_index],
                reference_af=cache_reference_af, n_ref=reference_n,
                shrinkage=applied_shrinkage, ridge=ld_ridge,
                counted_allele=geno.variants.a1[build_variant_index],
                other_allele=geno.variants.a2[build_variant_index],
                chrom=geno.variants.chrom[build_variant_index],
                pos=geno.variants.pos[build_variant_index],
                ld_scores=True)
            blocks, _ = load_ld_blocks(ld_out, validate="metadata")
            if hasattr(blocks, "close"):
                _block_leases.append(blocks)
        else:
            blocks = compute_ld_blocks(
                build_dos, chrom=build_chrom, block_size=block_size,
                ridge=ld_ridge,
                ncores=ncores, **ld_kw)
        if reference_wide_cache and cache_reference_af is None:
            cache_reference_af = allele_frequency(build_dos, chunk_size=block_size)
        # DENTIST can replace ld_dos with a smaller allocation. The library
        # writer also needs only AF and metadata once the blocks exist.
        del build_dos
        # Freshly built LD belongs to this run like an owned cache does.
        releasable_blocks = blocks
        actual_repr = _actual_ld_representation(blocks)
        qc_log["ld_repr_actual"] = actual_repr
        has_lowrank = bool({"lr8", "float32-lowrank"} & set(actual_repr.split("+")))
        # Coarse labels for diagnostics readers (ld_repr_actual has the exact
        # layout): any low-rank block labels the run, even with dense blocks.
        if ld_kw.get("_quantize_factors"):
            # Shrinkage keeps factors as LR8 but dense blocks in float32.
            qc_log["ld_repr"] = actual_repr
        elif use_int8:
            qc_log["ld_repr"] = "int8+lr8" if has_lowrank else "int8"
        else:
            qc_log["ld_repr"] = (
                "float32-lowrank" if has_lowrank else "float32-dense")
        if ld_kw.get("lowrank") and not has_lowrank:
            if "ld_lowrank_unreachable" not in qc_log:
                # Every eligible factor lost the size test against its dense
                # block. ld-build prints the same note; the fit must not be
                # silent about a requested representation that never engaged.
                note = (
                    f"no block was stored as a factor at block_size={block_size}: "
                    "the low-rank form is larger than the dense block it "
                    "would replace, so every block fell back to dense. LR8 "
                    "pays off for wide blocks; raise block_size / --block-size "
                    "or drop ld_lowrank / --ld-lowrank.")
                qc_log["ld_lowrank_no_factor"] = note
                warnings.warn(note, UserWarning, stacklevel=3)

    if dentist:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = h.beta / h.se
        dt_kw = {"ncores": ncores}
        dt_kw.update(dentist_params or {})
        keep_dt, dt_log = dentist_outlier_mask(blocks, z, **dt_kw)
        qc_log["dentist"] = dt_log
        if not np.any(keep_dt):
            raise ValueError("all variants failed the DENTIST check")
        if not np.all(keep_dt):
            if tracker is not None:
                tracker.mark_harmonized_mask(h, keep_dt, DENTIST_OUTLIER)
            if impute_missing:
                screened_rows.append(panel_index[~keep_dt])
            _take_aligned(keep_dt, subset_blocks=True)

    # Optional size-aware spectral shrinkage applies to loaded and newly computed
    # LD alike. It converts dense int8 to float32 and rescales LR8 factors
    # without changing their codes.
    if applied_shrinkage is None:
        applied_shrinkage = cached_shrinkage
    if ld_shrink:
        n_ref = cached_n_ref if cached_n_ref is not None else build_n
        requested_shrinkage = dict(ld_shrink_params)
        if fresh_stream_cache:
            # Each block was transformed immediately before it was written.
            applied_shrinkage = requested_shrinkage
        elif cached_shrinkage is not None:
            same = (int(cached_shrinkage["min_block"])
                    == int(requested_shrinkage["min_block"])
                    and np.isclose(cached_shrinkage["max_shrink"],
                                   requested_shrinkage["max_shrink"])
                    and np.isclose(cached_shrinkage["intensity"],
                                   requested_shrinkage["intensity"]))
            if not same:
                raise ValueError(
                    "ld_cache already contains spectrally-shrunk LD with "
                    f"parameters {cached_shrinkage}, not the requested "
                    f"{requested_shrinkage}; rebuild the cache from raw LD")
        else:
            shrunk = shrink_ld_blocks(blocks, n_ref, **requested_shrinkage)
            if blocks is releasable_blocks:
                releasable_blocks = shrunk
            blocks = shrunk
            applied_shrinkage = requested_shrinkage
    if ld_shrink or cached_shrinkage is not None:
        sizes = [int(np.asarray(idx).shape[0]) for _, idx in blocks]
        qc_log["ld_shrink"] = {
            "n_ref": int(n_ref if ld_shrink else cached_n_ref),
            "n_blocks": len(blocks),
            "max_block": int(max(sizes)) if sizes else 0,
            "reused": cached_shrinkage is not None,
            "requested": bool(ld_shrink),
            "parameters": (requested_shrinkage if ld_shrink
                           else dict(cached_shrinkage)),
        }
    # Each fitted block is a principal subset of one source block. Spectral
    # shrinkage was applied at the original width; its factor follows every
    # subset, including a later expansion to typed plus imputed cache rows.
    source_shrink_keep = None
    shrink_keep_inferred = False
    if cached_shrinkage is not None:
        shrink_keep_inferred = cache_metadata.get(
            "shrink_keep_inferred", "shrink_keep" not in cache_metadata)
        qc_log["ld_shrink"]["shrink_keep_inferred"] = shrink_keep_inferred
        if shrink_keep_inferred and need_ldsc:
            warnings.warn(
                "LD-score regression uses shrinkage factors inferred from legacy "
                "cache block widths. If variants were removed after shrinkage, "
                "rebuild this cache from the original reference for accurate LD scores.",
                UserWarning, stacklevel=3)
        panel_sizes = getattr(cache_handle, "_block_sizes", None)
        if panel_sizes is None:
            panel_sizes = [len(idx) for _, idx in cache_handle.blocks]
        panel_ends = np.cumsum(panel_sizes)
        source_shrink_keep = cache_metadata.get("shrink_keep")
        if source_shrink_keep is None:
            # Older caches recorded only the transform recipe and their widths.
            source_shrink_keep = _block_shrink_keep(
                panel_sizes, cached_n_ref, cached_shrinkage)

    def _current_shrink_keep():
        if source_shrink_keep is not None:
            first = np.fromiter((idx[0] for _, idx in blocks), dtype=np.int64,
                                count=len(blocks))
            return source_shrink_keep[
                np.searchsorted(panel_ends, panel_index[first], side="right")]
        if applied_shrinkage is not None:
            return _block_shrink_keep([len(idx) for _, idx in blocks],
                                      n_ref, applied_shrinkage)
        return None

    applied_ridge = cached_ridge if cached_ridge is not None else ld_ridge
    if need_ldsc and (applied_ridge or applied_shrinkage is not None):
        sizes = [len(idx) for _, idx in blocks]
        shrink_keep = _current_shrink_keep()
        if shrink_keep is None:
            ld_offdiag_keep = np.full(sum(sizes), 1.0 - applied_ridge)
        else:
            ld_offdiag_keep = np.repeat((1.0 - applied_ridge) * shrink_keep, sizes)

    def _save_current_ld():
        """Write the current blocks with the variant map and AF in their row order."""
        nonlocal reference_af
        if reference_wide_cache:
            save_variant_index, save_af = build_variant_index, cache_reference_af
            reference_n = build_n
        else:
            if reference_af is None:
                reference_af = allele_frequency(ld_dos, chunk_size=block_size)
            save_variant_index, save_af = h.var_index, reference_af
            reference_n = cached_n_ref if cached_n_ref is not None else ld_dos.shape[0]
        save_ld_blocks(ld_out, blocks, geno.variants.id[save_variant_index],
                       mmap=ld_stream, reference_af=save_af,
                       n_ref=reference_n, shrinkage=applied_shrinkage,
                       ridge=applied_ridge, shrink_keep=_current_shrink_keep(),
                       shrink_keep_inferred=shrink_keep_inferred,
                       counted_allele=geno.variants.a1[save_variant_index],
                       other_allele=geno.variants.a2[save_variant_index],
                       chrom=geno.variants.chrom[save_variant_index],
                       pos=geno.variants.pos[save_variant_index],
                       ld_scores=True)

    if ld_out is not None and not (fresh_stream_cache or impute_missing):
        _save_current_ld()

    if reference_wide_cache:
        # The persisted object remains reference-wide; the current model sees
        # only its trait intersection, in cache/block order. This is a principal
        # subset, so every retained LD entry and transform is unchanged.
        fit_cache_index = _positions_in_sorted_universe(
            build_variant_index, h.var_index)
        keep_fit = fit_cache_index >= 0
        if not np.any(keep_fit):
            raise ValueError(
                "no harmonised trait variants are eligible for the "
                "reference-wide LD cache")
        if not keep_fit.all():
            # The trait∩library loss is a real drop from the fit: record it
            # in the ledger and the log like the external-LD path does,
            # before the rows leave -- otherwise they would vanish after
            # qc_out was written, and "kept" would no longer mean fitted.
            if tracker is not None:
                tracker.mark_harmonized_mask(h, keep_fit,
                                             LD_REFERENCE_INTERSECT)
            qc_log["n_drop_ld_reference_intersect"] = int((~keep_fit).sum())
            warnings.warn(
                f"{int((~keep_fit).sum())} harmonised variants are absent from "
                "the reference-wide LD library (duplicate reference keys or "
                "loci the library dropped); they are dropped from the fit "
                "(qc_out reason: ld_reference_intersect)",
                RuntimeWarning, stacklevel=2)
            _take_aligned(keep_fit)
            fit_cache_index = fit_cache_index[keep_fit]
        fit_order = np.argsort(fit_cache_index, kind="stable")
        fit_cache_index = fit_cache_index[fit_order]
        _take_aligned(fit_order)
        _subset_run_blocks(fit_cache_index)
        panel_index = fit_cache_index
        reference_af = cache_reference_af[fit_cache_index]
        qc_log["ld_cache_library"]["n_fit_variants"] = int(len(h))

    def write_ledger():
        # Write before fitting, and refresh after any conditional exclusions.
        nonlocal tracker
        if tracker is not None:
            tracker.write(qc_out)
            qc_log["qc_out"] = {"path": str(qc_out), "n_rows": int(len(tracker.codes)),
                                "counts": qc_status_counts(tracker.codes)}
            if not conditional_screen or screened:
                tracker = None

    screened = False
    screen_ld = None
    write_ledger()
    ldsc_reference_n = (cached_n_ref if cached_n_ref is not None else
                        _ld_reference_n(ld_dos) if need_ldsc else None)
    observed_se = h.se if conditional_screen else None
    rng_seed, funct_params, infer_params, ldpred3_kwargs = (
        _resolve_pipeline_seed(
            method, auto_chains=auto_chains, infer=infer,
            funct_params=funct_params, infer_params=infer_params,
            ldpred3_kwargs=ldpred3_kwargs))

    def prepare_panel(ldpred3_kwargs, annotations):
        """Recompute all panel-dependent quantities if the screen removes rows."""
        nonlocal h, blocks, releasable_blocks, removed_r2, removed_r2_blocks
        nonlocal chrom, panel_index, reference_af, ld_dos, target_dos
        beta_std, _ = standardize_betas(h.beta, h.se, h.n_eff)

        # Optionally seed the sampler's heritability from LD Score regression (the
        # bigsnpr workflow): h2_init for auto, the fixed h2 for inf/grid. LD scores
        # handle dense, int8 and low-rank blocks through the representation layer.
        if need_ldsc:
            from .ldsc import (LDSC_H2_FLOOR, ldsc_chi2_keep, ldsc_h2,
                               _chisq_from_standardized)

            def _regress(chi):
                """LD-score regression on the rows the cap keeps.

                The high-chi-square exclusion is ldpred3's per-variant policy and what
                SMARTpred applies: a few very large chi-squares at high LD scores
                otherwise dominate the slope, which is the heritability.
                ``ldsc_chi2_cap=False`` regresses every informative fitted variant.
                """
                # PLDSC checks that each label forms one run in regression
                # order. Carry the fitted partition through both row filters.
                block_ids = np.empty(beta_std.size, dtype=np.int32)
                for label, (_, idx) in enumerate(blocks):
                    block_ids[idx] = label
                n_eff = h.n_eff
                if informative is not None:
                    if not informative.any():
                        raise ValueError("LD-score regression has no informative rows: "
                                         "ridge or shrinkage erased all off-diagonal LD")
                    chi = chi[informative]
                    block_ids = block_ids[informative]
                    if chi.size < 2:
                        raise ValueError("LD-score regression needs at least two informative "
                                         "rows after excluding fully ridged or shrunk LD")
                    if np.ndim(n_eff):
                        n_eff = n_eff[informative]
                scores, count = ell, m_snps
                if ldsc_chi2_cap:
                    keep_chi, cap = ldsc_chi2_keep(chi, n_eff)
                    n_kept = int(keep_chi.sum())
                    qc_log["ldsc_chi2_cap"] = {
                        "applied": n_kept >= 2,
                        "cap": float(np.max(cap)),
                        "cap_min": float(np.min(cap)), "cap_max": float(np.max(cap)),
                        "n_excluded": chi.size - n_kept,
                        "n_regression_variants": n_kept,
                    }
                    if n_kept >= 2:
                        count = beta_std.size
                        if n_kept < chi.size:
                            chi, scores = chi[keep_chi], ell[keep_chi]
                            block_ids = block_ids[keep_chi]
                            if np.ndim(n_eff):
                                n_eff = n_eff[keep_chi]
                else:
                    qc_log["ldsc_chi2_cap"] = {"applied": False}
                return ldsc_h2(chi, scores, n_eff, m_snps=count, ncores=ncores,
                               ld_block_ids=block_ids)
            # Scores sum r^2 over the fitted variants and M is their count, the
            # model the fit itself uses (_fit_variant_ld_scores). Stored panel
            # scores are reused only for blocks the fit covers completely, and
            # only where provably aligned: variants can drop between the block
            # subset and here, and a stale index would be silently wrong if the
            # lengths matched. `ldsc_scores` is "panel" when every block reused
            # them (full coverage), else "fit subset".
            m_snps = None
            informative = None
            correction = "not_applied_no_n_ref"
            locally_shrunk_cache = bool(
                cache_handle is not None and ld_shrink
                and cached_shrinkage is None)
            reference_n = ldsc_reference_n
            panel_ell = None
            if (panel_index is not None and cache_handle is not None
                    and not locally_shrunk_cache
                    and len(panel_index) == beta_std.shape[0]):
                panel_ell = cache_handle.panel_ld_scores()
            raw_ell, score_width, score_blocks = _fit_variant_ld_scores(
                blocks, panel_scores=panel_ell,
                panel_block_sizes=(cache_handle._panel_block_sizes
                                   if panel_ell is not None else None),
                panel_index=panel_index,
                removed_r2=removed_r2 if removed_r2_blocks is blocks else None,
                ncores=ncores)
            del panel_ell
            # A conditional screen can take one more principal subset. Keep
            # the removed mass so the same mask gives the same LDSC start
            # as an upfront screen, including roundoff that can affect Gibbs
            # draws. Imputation replaces the typed panel before screening.
            if not (conditional_screen and not screened and not impute_missing
                    and removed_r2_blocks is blocks):
                removed_r2 = removed_r2_blocks = None
            qc_log["ldsc_scores"] = (
                "panel" if not score_blocks["panel_less_removed"]
                and not score_blocks["rescored"] else "fit subset")
            qc_log["ldsc_score_blocks"] = score_blocks
            if ld_offdiag_keep is not None:
                # Scores of ridged or shrunk LD understate the panel's r^2 by the
                # known factor c^2 per block (block-width dependent under
                # shrinkage): 4x at alpha=0.5, which a 500-variant block on a
                # 503-person panel reaches. Undo it before the finite-reference
                # correction, which assumes raw sample r^2.
                if ld_offdiag_keep.shape != raw_ell.shape:
                    raise ValueError("LD shrinkage factors do not align with the fitted variants")
                c2 = np.square(ld_offdiag_keep)
                live = c2 > 0.0
                n_erased = int(live.size - np.count_nonzero(live))
                qc_log["ldsc_n_erased"] = n_erased
                qc_log["ldsc_ld_transform_undone"] = n_erased == 0
                if n_erased:
                    informative = live
                    m_snps = beta_std.size
                    raw_ell, score_width, c2 = raw_ell[live], score_width[live], c2[live]
                raw_ell = 1.0 + (raw_ell - 1.0) / c2
                del c2, live
            ell = raw_ell
            if raw_ell.size == 0:
                correction = "skipped_no_informative_rows"
            elif reference_n and reference_n > 2:
                correction = "applied"
                ell = raw_ell - (score_width - raw_ell) / (reference_n - 2.0)
            if correction == "applied" and (
                    not np.all(np.isfinite(ell)) or np.any(ell <= 0)):
                # The correction assumes an exact sample Gram matrix from n_ref
                # individuals; on represented LD a wide block can push a fitted
                # score to zero or below, which ldsc_h2 must reject. Fall back to
                # the uncorrected scores for the whole regression rather than
                # fail the fit over a scale check.
                ell = raw_ell
                correction = "skipped_nonpositive_corrected_scores"
            del raw_ell, score_width
            qc_log["ldsc_finite_reference_correction"] = correction
            qc_log["ldsc_n_ref"] = reference_n
            # Both the panel cache and the fit-subset route score r^2 inside the
            # same block partition; between-block LD is omitted by construction.
            qc_log["ldsc_scores_within_block"] = True
            chisq = _chisq_from_standardized(beta_std, h.n_eff)
            # A constant LD score cannot identify slope and intercept. Only
            # fail the fit when the regression determines a model parameter.
            ldsc_required = ldsc_init or laplace_ldsc or ld_likelihood == "shrink"

            def _try_regress(chi, label):
                try:
                    return _regress(chi), None
                except (ValueError, FloatingPointError) as exc:
                    if ldsc_required:
                        raise
                    warnings.warn(
                        f"LD-score regression ({label}) failed: {exc}. "
                        "The fit continues without this diagnostic.",
                        UserWarning, stacklevel=3)
                    return None, exc

            ldsc_res, ldsc_err = _try_regress(chisq, "diagnostic")
            post_gc_err = None
            if ldsc_res is None and gc_correct is not False:
                qc_log["gc_correction"] = {"applied": False, "error": str(ldsc_err)}
            if ldsc_res is not None:
                qc_log["ldsc_intercept"] = float(ldsc_res.intercept)
                qc_log["ldsc_intercept_se"] = float(ldsc_res.intercept_se)
                # If genomic control inflated the SEs, it divided both the LDSC
                # slope and intercept by lambda. A low intercept alone cannot
                # distinguish that operation from LD-dependent effect variance
                # (polygenic signal concentrated in high-LD regions) or reference
                # mismatch, so reversing it is opt-in (gc_correct=True); the
                # default (None) reports the intercept without rescaling.
                if gc_correct is not False:
                    gc_factor = genomic_control_factor(
                        ldsc_res.intercept, ldsc_res.intercept_se,
                        n_variants=ell.size)
                    apply_gc = gc_correct is True and gc_factor < 1.0
                    if apply_gc:
                        h.se = h.se * gc_factor
                        beta_std, _ = standardize_betas(h.beta, h.se, h.n_eff)
                        chisq = _chisq_from_standardized(beta_std, h.n_eff)
                        # The original h² no longer describes the rescaled effects.
                        ldsc_res, post_gc_err = _try_regress(chisq, "after GC")
                    gc_log = qc_log["gc_correction"] = {
                        "applied": apply_gc,
                        "se_factor": float(gc_factor),
                        "lambda": (float(1.0 / gc_factor ** 2)
                                   if gc_factor > 0 else 1.0),
                        "mode": "reversal" if gc_correct is True else "report_only",
                    }
                    if post_gc_err is not None:
                        gc_log["error"] = str(post_gc_err)
                    else:
                        gc_log["intercept_after"] = float(ldsc_res.intercept)
                    if gc_factor < 1.0:
                        if apply_gc:
                            qc_log["gc_correction"]["assumption"] = "prior_genomic_control"
                            message = (
                                f"The LDSC intercept was {qc_log['ldsc_intercept']:.4f}. "
                                f"GWAS standard errors were multiplied by {gc_factor:.4f} assuming prior "
                                "genomic control. LD-dependent effect variance or reference "
                                "mismatch can also lower the intercept.")
                            if _gc_ancestry_mismatch_hint(qc_log.get("af_concordance"), True):
                                qc_log["gc_correction"]["ancestry_mismatch_warning"] = True
                                message += " Allele-frequency concordance suggests reference mismatch."
                            warnings.warn(message + " Check the GWAS provenance or compare "
                                          "gc_correct=False / --no-gc-correct.", UserWarning,
                                          stacklevel=3)
                        else:
                            # Report-only default: surface the low intercept and its
                            # ambiguity, but do not rescale the standard errors.
                            message = (
                                f"The LDSC intercept was {qc_log['ldsc_intercept']:.4f} "
                                f"(SE {qc_log['ldsc_intercept_se']:.4f}). This can indicate prior "
                                "genomic control, but LD-dependent effect variance or reference "
                                "mismatch can also lower the intercept. Standard errors were "
                                "NOT rescaled; pass gc_correct=True / --gc-correct to reverse "
                                "an assumed genomic-control deflation.")
                            if _gc_ancestry_mismatch_hint(qc_log.get("af_concordance"), True):
                                qc_log["gc_correction"]["ancestry_mismatch_warning"] = True
                                message += " Allele-frequency concordance suggests reference mismatch."
                            warnings.warn(message, UserWarning, stacklevel=3)
            if ldsc_res is not None:
                h2_ldsc = float(min(max(ldsc_res.h2, LDSC_H2_FLOOR), 1.0))
                if ldsc_init:
                    qc_log["ldsc_h2_init"] = h2_ldsc
                    if method == "auto":
                        ldpred3_kwargs["h2_init"] = h2_ldsc
                    elif method == "funct":
                        if ldsc_res.h2 <= LDSC_H2_FLOOR:
                            raise ValueError(
                                "funct --ldsc-init: LDSC h2 is at or below its numerical "
                                "floor; this is an unsafe empirical-Bayes starting "
                                "point. Omit --ldsc-init and compare dispersed starts.")
                        funct_params["h2_init"] = h2_ldsc
                    elif method in ("inf", "grid", "laplace"):
                        ldpred3_kwargs["h2"] = h2_ldsc
                else:
                    # GC diagnostics estimate h2 as a by-product, but must not silently
                    # change model initialization unless ldsc_init was requested.
                    qc_log["ldsc_h2"] = h2_ldsc
                if laplace_ldsc:
                    # This is a fixed shrinkage parameter, not merely a sampler start.
                    # Reuse the cap, reference M and corrected inputs above; leaving h2
                    # unset makes the block fitter repeat LDSC on an uncapped subset.
                    ldpred3_kwargs["h2"] = h2_ldsc
        if method == "laplace":
            qc_log["laplace_h2"] = {
                "value": float(ldpred3_kwargs["h2"]),
                "source": "ldsc" if laplace_ldsc else "explicit",
            }

        # Freeze the profile before imputation. A reconstructed association
        # cannot serve as independent evidence for the LD used to reconstruct it.
        fit_ridge = 0.0
        if profile_ld:
            from .ld_likelihood import _LikelihoodUnavailable, _PIPELINE_GEOMETRY_CACHE
            if ldsc_err is not None:
                profile = dict(status="skipped", reason=f"LD Score regression failed: {ldsc_err}")
            elif post_gc_err is not None:
                profile = dict(status="skipped", reason=f"LD Score regression after GC rescaling failed: {post_gc_err}")
            else:
                try:
                    geometry_cache = (_PIPELINE_GEOMETRY_CACHE if cache_handle is not None
                                      else None)
                    profile = estimate_ld_shrinkage(
                        blocks, beta_std, h.n_eff, h2=h2_ldsc, ncores=ncores,
                        _geometry_cache=geometry_cache)
                    profile.update(status="ok", h2_source="discovery_ldsc")
                except (_LikelihoodUnavailable, FloatingPointError, MemoryError) as exc:
                    if ld_likelihood == "shrink":
                        raise
                    profile = dict(status="skipped", reason=str(exc))
                    warnings.warn(f"Skipping LD likelihood diagnostic: {exc}", UserWarning, stacklevel=3)
            if ld_likelihood == "shrink":
                fit_ridge = profile["shrinkage"]
            qc_log["ld_likelihood"] = dict(
                profile, mode=ld_likelihood, applied_shrinkage=fit_ridge,
                n_observed=len(h), n_ref=ldsc_reference_n)
            if profile.get("at_upper_bound") and profile["n_informative_blocks"]:
                warnings.warn(
                    "LD likelihood peaks at the upper grid boundary. Check allele "
                    "alignment, sample overlap and reference compatibility before "
                    "interpreting this fit.", UserWarning, stacklevel=3)

        # Summary-statistic imputation runs last: QC, DENTIST and LDSC have seen
        # observed statistics only, and beta_std carries any GC rescale.
        imputed_mask = imputed_r2 = None
        if impute_missing:
            from allelign import is_ambiguous
            from .impute import _imputation_diagnostics, impute_sumstats_blocks
            if (len(panel_index) != len(h) or target_dos is not None
                    or ld_dos is not None
                    or (len(panel_index) > 1 and np.any(np.diff(panel_index) <= 0))):
                raise RuntimeError(
                    "impute_missing: the fitted variants are not bound to the LD "
                    "cache in cache order")
            n_cache = len(cached_ids)
            available = np.ones(n_cache, dtype=bool)
            available[panel_index] = False
            if screened_rows:
                available[np.concatenate(screened_rows)] = False
            n_screened = int(n_cache - len(h) - available.sum())
            # The QC frequency floor is a statement about variants, not about
            # statistics: a reference variant below it is not imputed back in.
            maf_floor = _imputation_maf_floor(qc, qc_params)
            n_below_maf = 0
            cache_af = cache_metadata.get("reference_af")
            if maf_floor > 0.0 and cache_af is not None:
                cache_af = np.asarray(cache_af, dtype=float)
                common = np.minimum(cache_af, 1.0 - cache_af) >= maf_floor
                n_below_maf = int(np.count_nonzero(available & ~common))
                available &= common
                del common
            candidate_rows = np.flatnonzero(available)
            del available
            # Exported weights use the same strand rule for both cache-only
            # fits and fits with a target. Cache alleles are already uppercase.
            a1, a2 = cache_metadata["counted_allele"], cache_metadata["other_allele"]
            ambiguous = np.fromiter((is_ambiguous(a1[j], a2[j]) for j in candidate_rows),
                                    dtype=bool, count=candidate_rows.size)
            n_ambiguous = int(ambiguous.sum())
            if n_ambiguous:
                candidate_rows = candidate_rows[~ambiguous]
            del ambiguous
            if plink is None:
                # A cache-only fit: the variant table is the cache's own.
                candidate_vars = candidate_rows
                n_not_in_target = 0
            else:
                n_before = len(candidate_rows)
                candidate_rows, candidate_vars = _cache_rows_in_target(
                    geno.variants, h.var_index, cached_ids, cache_metadata,
                    candidate_rows)
                n_not_in_target = n_before - len(candidate_rows)
            imp_ridge = impute_missing_params["ridge"]
            imp_log = {
                "applied": False, "n_reference": int(n_cache),
                "n_typed": int(len(h)), "n_candidates": int(len(candidate_rows)),
                "n_excluded_screened": n_screened,
                "n_excluded_below_min_maf": n_below_maf,
                "n_excluded_ambiguous": n_ambiguous,
                "min_maf": maf_floor,
                "n_not_in_target": int(n_not_in_target),
                "ridge": float(imp_ridge),
                "min_imp_r2": float(impute_missing_params["min_imp_r2"]),
                "n_imputed": 0,
            }
            imputed_mask = np.zeros(len(h), dtype=bool)
            imputed_r2 = np.ones(len(h))
            imputation = None
            if candidate_rows.size:
                # Impute straight from the cache's blocks, so the only LD this
                # stage materialises is the set the fit will use.
                typed_cache = np.zeros(n_cache, dtype=bool)
                typed_cache[panel_index] = True
                wanted = np.zeros(n_cache, dtype=bool)
                wanted[candidate_rows] = True
                beta_cache = np.zeros(n_cache)
                beta_cache[panel_index] = beta_std
                n_cache_eff = np.full(n_cache, float(h.n_eff[0]))
                n_cache_eff[panel_index] = h.n_eff
                imputation = impute_sumstats_blocks(
                    beta_cache, cache_handle.blocks, typed_cache, n_cache_eff,
                    min_imp_r2=impute_missing_params["min_imp_r2"],
                    ridge=imp_ridge, impute_mask=wanted, ncores=ncores, n_ref=cached_n_ref)
                imp_log.update(imputation.log)
                del typed_cache, wanted, beta_cache, n_cache_eff
            else:
                imp_log.update(_imputation_diagnostics(cached_n_ref, ()))
            if imputation is not None and imputation.imputed.any():
                rows = np.flatnonzero(imputation.keep)
                typed_final = imputation.typed_mask[rows]
                imputed_mask = ~typed_final
                # The typed-only LD has served the screens and LDSC; release it
                # before the fitted set is taken from the cache.
                if blocks is releasable_blocks and blocks is not cache_handle.blocks:
                    blocks.clear()
                blocks = _subset_ld_with_lease(
                    cache_handle.blocks, rows, _block_leases)
                releasable_blocks = (None if blocks is cache_handle.blocks
                                     else blocks)
                if ld_shrink and cached_shrinkage is None:
                    # The fit's LD is the requested shrinkage of the variants it
                    # fits, as without imputation.
                    shrunk = shrink_ld_blocks(blocks, n_ref, **requested_shrinkage)
                    if blocks is releasable_blocks:
                        releasable_blocks = shrunk
                    blocks = shrunk

                def _spread(values, fill):
                    out = np.full(len(rows), fill, dtype=np.asarray(values).dtype)
                    out[typed_final] = values
                    return out

                var_index = _spread(h.var_index, 0)
                var_index[imputed_mask] = candidate_vars[np.isin(
                    candidate_rows, rows[imputed_mask], assume_unique=True)]
                h = Harmonized(
                    var_index=var_index, beta=_spread(h.beta, np.nan),
                    se=_spread(h.se, np.nan), n_eff=imputation.n_eff[rows],
                    flipped=_spread(h.flipped, False),
                    src_index=(None if h.src_index is None
                               else _spread(h.src_index, -1)),
                    log=h.log)
                beta_std = imputation.beta_hat[rows]
                imputed_r2 = imputation.imp_r2[rows]
                chrom = geno.variants.chrom[var_index]
                panel_index = rows
                if reference_af is not None:
                    reference_af = cache_metadata["reference_af"][rows]
                if applied_shrinkage is not None:
                    qc_log["ld_shrink"].update(
                        n_blocks=len(blocks), max_block=max(len(idx) for _, idx in blocks))
                imp_log["applied"] = True
            del imputation
            qc_log["impute_missing"] = imp_log
            if ld_out is not None and not screened:
                # The accepted variants and the transformed LD now match the fit.
                _save_current_ld()

        # MAF-dependent slab prior (Privé et al. 2023): slab variance scales by
        # [2f(1-f)]^(1+alpha); alpha=-1 is flat and passes no slab weights (the flat
        # sampler bit for bit). f is the
        # LD-reference frequency: target AF is the wrong population under
        # --ld-prefix/--ld-cache, and a monomorphic target column is 0 or 1.
        effective_alpha, effective_estimate_alpha = alpha, estimate_alpha
        if multi_auto:
            overrides = infer_params or {}
            effective_alpha = overrides.get("alpha", alpha)
            effective_estimate_alpha = overrides.get("estimate_alpha", estimate_alpha)
        # The inference bag wins at dispatch. Prepare frequencies for that actual
        # prior, not for a superseded top-level request: a flat start may be
        # overridden by alpha estimation, or a MAF prior may be overridden to flat.
        needs_maf = (effective_estimate_alpha
                     or effective_alpha is not None and float(effective_alpha) != -1.0)
        if needs_maf:
            if reference_af is None:
                if ld_dos is None:
                    raise ValueError(
                        "the effective MAF-dependent prior needs "
                        "LD-reference allele frequencies; they were not stored on "
                        "the cache and no reference dosages are loaded. Rebuild "
                        "the cache with frequencies, or pass alpha=-1 "
                        "(--alpha -1) for the flat prior.")
                reference_af = allele_frequency(ld_dos, chunk_size=block_size)
            ldpred3_kwargs["af"] = _reference_af_for_maf_prior(reference_af)
        # All reference dosage consumers have finished. Scoring needs only the
        # final target selection and a fit-only run needs neither matrix.
        ld_dos = None
        if not score:
            target_dos = None
        if alpha != -1.0 or estimate_alpha:
            if estimate_alpha:
                # alpha is then the sampler's starting value, not a fixed exponent.
                ldpred3_kwargs["alpha"] = alpha
                ldpred3_kwargs["estimate_alpha"] = True
                qc_log["maf_prior_alpha"] = "estimated"
                qc_log["maf_prior_alpha_requested_start"] = float(alpha)
                qc_log["maf_prior_alpha_configured_start"] = float(alpha)
            else:
                ldpred3_kwargs["alpha"] = alpha
                qc_log["maf_prior_alpha"] = float(alpha)

        n_eff_report = qc_log.get("n_eff")
        if isinstance(n_eff_report, dict):
            # Recomputed on the final panel: AF concordance, N imputation, the
            # SD check, DENTIST and the cache alignment can all have subset --
            # or, for imputation, replaced -- h.n_eff since preparation. This
            # reports the final fitted distribution.
            n_eff_report["impute_n"] = qc_log.get("impute_n")
            n_eff_report["fitted"] = _n_eff_fitted_stats(h.n_eff)

        if fixed_effects is not None:
            ldpred3_kwargs["fixed_effects"] = (
                "auto" if fixed_effects == "auto" else
                _fixed_indices(fixed_effects, geno.variants.id, h.var_index))
            reference_n = cached_n_ref if ld_cache is not None else build_n
            if reference_n is not None:
                ldpred3_kwargs["n_ref"] = reference_n
        if multi_auto:
            # A scoring cohort can differ from the panel that supplied the LD.
            reference_n = cached_n_ref if ld_cache is not None else build_n
            if reference_n is not None:
                supplied = infer_params.get("n_ref")
                if supplied is not None and _integer_at_least("n_ref", supplied, 1) != reference_n:
                    raise ValueError("infer_params n_ref conflicts with the fitted LD panel size")
                infer_params["n_ref"] = reference_n
        # A cache-bound annotation panel binds to the LD cache, not the scoring
        # target: panel_index already carries each fitted variant's cache row
        # through every aligned selection above. The length guard is the LDSC
        # one -- a stale index falls back to target binding, never misaligns.
        panel_binding = None
        if (cache_handle is not None and panel_index is not None
                and len(panel_index) == len(h)):
            panel_binding = (cache_handle, panel_index)
        elif (ld_cache is None and isinstance(annotations, (str, os.PathLike))
              and len(geno.variants) != geno.n_total):
            from .annotations import is_annotation_panel
            if is_annotation_panel(annotations):
                # Bind the whole file, but never expand the dosage selection.
                if prepared_target is not None:
                    full = prepared_target.variants
                elif is_bgen_target:
                    from .bgen_io import _read_bgen
                    full = _read_bgen(plink, sample_path=sample_path, metadata_only=True,
                                      deferred_alleles={}).variants
                else:
                    full = _read_plink_metadata(plink).variants
                panel_binding = (full, _original_rows(geno, h.var_index))
        if in_memory_annotations:
            annotations = annotations[_original_rows(geno, h.var_index)]
        # Per-variant model inputs (grid/auto ``prior_weights``, lassosum2
        # ``penalty_factors``) are supplied in original target-file order (cache
        # order for a cache-only fit), the same contract as in-memory annotations.
        # Cache reordering, QC and the reference-wide intersection have permuted
        # and subset the fitted rows since input, so follow the variants through
        # the same row map instead of passing the vectors through in input order:
        # a reordered LD cache must not move a variant's prior onto another SNP.
        for _key in ("prior_weights", "penalty_factors"):
            if ldpred3_kwargs.get(_key) is not None:   # length checked on entry
                ldpred3_kwargs[_key] = ldpred3_kwargs[_key][
                    _original_rows(geno, h.var_index)]

        def fit_at(ridge):
            nonlocal screen_ld
            # A fit writes its own diagnostics, including nested numerical policy.
            log = deepcopy(qc_log) if enable_grid else qc_log
            # Always start from the same QC panel. Only one private copy lives
            # at a time, even when the primary is itself a grid point.
            fit_blocks = blocks
            if ridge:
                from .ld_likelihood import _check_fit_memory
                _check_fit_memory(blocks)
                fit_blocks = [(_ridge_block(R, ridge), idx) for R, idx in blocks]
                if not check_g and blocks is releasable_blocks:
                    blocks.clear()
            if profile_ld:
                log["ld_likelihood"]["fit_ld_repr"] = _actual_ld_representation(fit_blocks)
                log["ld_likelihood"]["applied_shrinkage"] = ridge
            if conditional_screen and not screened:
                # The trigger is known only after sampling. Keep the primary
                # fitting LD until then so a screen need not rebuild it.
                screen_ld = fit_blocks
            result = _fit_effects(
                method, fit_blocks, beta_std, h, geno, log,
                annotations=annotations,
                funct_params=funct_params,
                auto_chains=auto_chains, infer=infer, infer_params=infer_params,
                infer_r2=infer_r2, keep_draws=keep_draws,
                progress=progress, ldpred3_kwargs=ldpred3_kwargs,
                panel_binding=panel_binding)
            beta = result[0]
            if not np.all(np.isfinite(beta)):
                n_bad = int(beta.size - np.isfinite(beta).sum())
                raise FloatingPointError(
                    f"model fit produced {n_bad} non-finite adjusted effect(s); no PRS "
                    "was written. Check the LD cache/representation, input QC and model "
                    "hyper-parameters")
            return result, log

        return fit_at, fit_ridge, imputed_mask, imputed_r2

    fit_at, fit_ridge, imputed_mask, imputed_r2 = prepare_panel(ldpred3_kwargs.copy(), annotations)
    result, log = fit_at(fit_ridge)
    sensitivity_weights = None
    if check_g:
        audit = _g_trigger(blocks, result[0], fit_ridge, log, ncores,
                           enabled=enable_grid, screen=conditional_screen)
        if enable_grid and audit["triggered"]:
            if conditional_screen:
                # The primary may contain imputed rows and GC-adjusted errors.
                # Only original observations can provide independent QC evidence.
                typed = (np.flatnonzero(~imputed_mask) if imputed_mask is not None
                         else slice(None))
                keep, dt = _screen_high_g(
                    screen_ld, typed, h.beta[typed] / observed_se, fit_ridge,
                    ncores, dentist_params, _block_leases)
                screen_ld = None
                screened = True
                qc_log["dentist"] = log["dentist"] = dt
                if not keep.all():
                    if not keep.any():
                        raise ValueError("all variants failed the DENTIST check")
                    # Discard imputed statistics. A rejected observation must
                    # never re-enter through imputation on the smaller panel.
                    if tracker is not None:
                        observed = _subset_harmonized(h, typed) if impute_missing else h
                        tracker.mark_harmonized_mask(observed, keep, DENTIST_OUTLIER)
                        del observed
                    if impute_missing:
                        screened_rows.append(panel_index[typed][~keep])
                    _take_aligned(typed[keep] if impute_missing else keep, subset_blocks=True)
                    h.se = observed_se[keep]
                    if reference_wide_cache:
                        qc_log["ld_cache_library"]["n_fit_variants"] = int(len(h))
                    write_ledger()
                    audit["primary_profile"] = log["ld_likelihood"]
                    result = log = None  # even a matching ridge needs a new fit
                    fit_at, _, imputed_mask, imputed_r2 = prepare_panel(
                        ldpred3_kwargs.copy(), annotations)
            primary = (result, log) if result is not None else None
            result = log = None
            result, log, sensitivity_weights = _select_g_fit(
                blocks, audit, fit_at, primary, ncores)
            del primary
        log["g_sensitivity"] = audit
    del fit_at, screen_ld, observed_se, tracker, removed_r2, removed_r2_blocks
    beta_adj, enrichment, inference, annot_extras, effect_draws = result
    qc_log = log
    # Both screening routes use the original z. Attribute any rescaling
    # to the exported fit, including a screen which kept every observation.
    if gc_correct is True and "dentist" in qc_log:
        dt_log = qc_log["dentist"]
        dt_log["screened_before_gc_correction"] = True
        if qc_log["gc_correction"]["applied"]:
            factor = qc_log["gc_correction"]["se_factor"]
            dt_log["gc_se_factor_applied_after"] = factor
            dt_log["sensitivity_note"] = (
                "DENTIST used the original z-scores. They were scaled by "
                f"1/{factor:.4f} for the fit, so this drop count is "
                "conservative relative to the fitted scale")
    # Fitting is the last consumer of LD and the aligned annotation copy.
    # Release only run-owned collections; a caller's prepared cache remains
    # reusable. Reverse lease order keeps borrowed mappings alive until the
    # final subset has dropped its views.
    if blocks is releasable_blocks:
        blocks.clear()
    blocks = releasable_blocks = annotations = None
    _close_block_leases(_block_leases)
    _block_leases.clear()
    cache_handle = ld_cache = None
    scores = fit_mean = fit_sd = prs_sd = None
    sd_source = "empirical"
    if score:
        # Score and freeze fit-cohort standardization (per-variant mean/SD) in a
        # single pass. Above the float budget this runs in variant chunks.
        # The worker budget also shards the scoring kernels over samples.
        score_ncores = _scoring_ncores(ncores)
        if target_dos is None:
            n_tgt = len(geno.samples)
            chunk = _fit_score_chunk(n_tgt)
            source_rows = geno.source_index[h.var_index]
            draw_kwargs = ({"draws": effect_draws} if effect_draws is not None
                           and len(effect_draws) >= 2 else {})
            if is_bgen_target:
                scored = _score_bgen_streamed_with_stats(
                    plink, n_tgt, source_rows, beta_adj,
                    sample_path=sample_path, chunk=chunk,
                    ncores=score_ncores, **draw_kwargs)
            else:
                scored = _score_plink_streamed_with_stats(
                    plink, n_tgt, geno.n_total, source_rows, beta_adj,
                    chunk=chunk, ncores=score_ncores, **draw_kwargs)
            scores, fit_mean, fit_sd = scored[:3]
            if draw_kwargs:
                prs_sd = scored[3]
        else:
            n_tgt = target_dos.shape[0]
            scores, fit_mean, fit_sd = score_and_stats(
                target_dos, beta_adj, chunk=_fit_score_chunk(n_tgt),
                ncores=score_ncores)
        if not np.all(np.isfinite(scores)):
            n_bad = int(np.size(scores) - np.isfinite(scores).sum())
            raise FloatingPointError(
                f"scoring produced {n_bad} non-finite PRS value(s); no result "
                "was returned. Check genotype missingness and fitted weights")

        # PRS_SD: each individual's score SD across the kept draws, on the
        # ``scores`` scale (fit-cohort moments, missing calls at the fit mean).
        # Model-implied, uncalibrated; None without kept draws or scoring.
        if effect_draws is not None:
            if len(effect_draws) >= 2:
                draws_chunk = _fit_score_chunk(n_tgt)
                if target_dos is not None:
                    prs_sd = _score_draws_matrix(
                        target_dos, effect_draws, fit_mean, fit_sd,
                        draws_chunk)
                if not np.all(np.isfinite(prs_sd)):
                    warnings.warn(
                        "PRS_SD contains non-finite values; the kept draws "
                        "include degenerate chains or the target is "
                        "pathologically missing", RuntimeWarning,
                        stacklevel=2)
            else:
                warnings.warn(
                    "keep_draws retained fewer than 2 draws; PRS_SD is not "
                    "computed (a per-individual SD needs at least 2 draws)",
                    RuntimeWarning, stacklevel=2)

    if not score and reference_af is not None:
        fit_mean = 2.0 * reference_af
        fit_sd = np.sqrt(2.0 * reference_af * (1.0 - reference_af))
        sd_source = "hwe"
        qc_log["weight_scaling"] = "LD-reference AF; HWE SD approximation"

    gv = geno.variants
    # n_matched is the initial harmonised count; record how many actually
    # survived QC / SD-check / DENTIST / LD-cache alignment into the fit (and,
    # unless score=False, into target scoring).
    final_log = dict(h.log)
    final_log["n_final"] = int(len(h))
    if imputed_mask is not None:
        final_log["n_imputed"] = int(imputed_mask.sum())
    return PRSResult(
        scores=scores,
        sample_fid=geno.samples.fid,
        sample_iid=geno.samples.iid,
        beta_adjusted=beta_adj,
        var_index=_original_rows(geno, h.var_index),
        report=RunReport(
            method=method, harmonization=final_log, qc=qc_log,
            inference=inference, enrichment=enrichment,
            enrichment_sd=annot_extras["enrichment_sd"],
            funct_rhat=annot_extras["funct_rhat"], rng_seed=rng_seed),
        variant_id=gv.id[h.var_index],
        effect_allele=gv.a1[h.var_index],
        other_allele=gv.a2[h.var_index],
        chrom=gv.chrom[h.var_index],
        pos=gv.pos[h.var_index],
        af=(fit_mean / 2.0 if fit_mean is not None else None),
        sd=fit_sd,
        sd_source=sd_source,
        prs_sd=prs_sd,
        effect_draws=effect_draws,
        imputed=imputed_mask,
        imp_r2=imputed_r2,
        sensitivity_weights=sensitivity_weights,
    )


def _screen_high_g(blocks, typed, z, ridge, ncores, params, leases):
    """Screen once at the primary shrinkage, giving credit for its ridge."""
    if not isinstance(typed, slice) and len(typed) < sum(len(idx) for _, idx in blocks):
        blocks = _subset_ld_with_lease(blocks, typed, leases)
    options = dict(ncores=ncores, ridge=max(0., .01 - ridge))
    options.update(params or {})
    keep, log = dentist_outlier_mask(blocks, z, **options)
    return keep, dict(log, source="high_G", ld_shrinkage=ridge, ridge=options["ridge"])


def _g_record(blocks, w, lam, log, ncores, *, primary):
    """Measure cancellation on the unmodified LD of this fit's variants."""
    from ._common import genetic_variance
    from .diagnostics import _auto_stability
    auto = log.get("auto_update", {})
    geometry = auto.get("effect_geometry") if lam == 0 else None
    if geometry:
        variance = geometry["represented_genetic_variance"]
        g = geometry["G"]
    else:
        norm2 = float(w @ w)
        variance = float(genetic_variance(blocks, w, ncores=ncores).sum())
        g = norm2 / variance if norm2 > 0 and variance > 0 else None
    if g is not None and (not np.isfinite(g) or g <= 0):
        g = None
    # Keep each candidate's joint check with that fit, even when screening
    # rebuilds the panel. Only G participates in the experimental grid.
    check = _auto_stability(g, log.get("convergence", {}), ld="original")
    log["auto_stability"] = check
    return dict(shrinkage=lam, primary=primary, **check, n_variants=len(w),
                score_variance=variance, h2=log.get("fixed_effects", auto).get("h2_est"), p=auto.get("p_est"),
                mixing=auto.get("single_chain_mixing"),
                convergence=log.get("convergence", {}).get("status"))


def _g_trigger(blocks, beta, ridge, log, ncores, *, enabled, screen):
    from .diagnostics import _G_THRESHOLD, _warn_high_g
    primary = _g_record(blocks, beta, ridge, log, ncores, primary=True)
    g = primary["G"]
    triggered = g is not None and g > _G_THRESHOLD
    if triggered or (g is None and np.any(beta)):
        _warn_high_g(g, log, original=True, refitting=enabled, screening=screen)
    return dict(G=g, threshold=_G_THRESHOLD, enabled=enabled, triggered=triggered,
                primary_shrinkage=ridge, primary=primary, fits=[],
                selection="likelihood", selected_G=g, selected_shrinkage=ridge)


def _select_g_fit(blocks, audit, fit_at, primary, ncores):
    """Keep the winning fit, including draws and inference, and all grid weights."""
    from .diagnostics import _G_GRID
    weights = {}
    winner = None
    best = (np.inf, np.inf)
    for lam in _G_GRID:
        try:
            if primary is not None and lam == audit["primary_shrinkage"]:
                result, log = primary
                row = audit["primary"].copy()
            else:
                result, log = fit_at(lam)
                row = _g_record(blocks, result[0], lam, log, ncores, primary=False)
            if row["G"] is None:
                raise FloatingPointError("no finite positive G on the original LD")
            weights[lam] = result[0]
            if (row["G"], lam) < best:
                best = (row["G"], lam)
                winner = (result, log)
            del result, log
        except (MemoryError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row = dict(shrinkage=lam, primary=False, error=str(exc))
            warnings.warn(f"G sensitivity fit at {lam:.0%} failed: {exc}",
                          RuntimeWarning, stacklevel=3)
        audit["fits"].append(row)
    # The likelihood fit is eligible even off the grid, but only on the
    # same variants. A screen that drops rows has already cleared primary.
    if primary is not None and (audit["G"], audit["primary_shrinkage"]) < best:
        return primary[0], primary[1], weights
    if winner is None:
        raise FloatingPointError("no valid minimum-G grid fit; no weights were exported")
    g, lam = best
    audit.update(selection="minimum_G", selected_G=g, selected_shrinkage=lam)
    weights[lam] = weights[lam].copy()
    return winner[0], winner[1], weights


def run_ldpred3_prs(sumstats, plink=None, **options):
    """Replaced below by :func:`_run_ldpred3_prs_impl`'s docstring."""
    # The options are defined once, on _run_ldpred3_prs_impl; this wrapper
    # only owns the mmap leases and advertises that signature.
    leases = []
    try:
        return _run_ldpred3_prs_impl(
            sumstats, plink, _block_leases=leases, **options)
    except BaseException as error:
        # Inner sampler frames may retain ndarray views into an mmap lease.  The
        # finally block must unmap those files deterministically, but leaving the
        # views in a propagating traceback makes even formatting that traceback
        # unsafe (NumPy would read unmapped memory).  Keep the traceback's stack
        # and line numbers while dropping only its finished frames' locals.
        if leases:
            traceback.clear_frames(error.__traceback__)
        raise
    finally:
        _close_block_leases(leases)


def _public_signature(impl):
    import inspect
    signature = inspect.signature(impl)
    return signature.replace(parameters=[
        p for name, p in signature.parameters.items() if not name.startswith("_")])


run_ldpred3_prs.__doc__ = _run_ldpred3_prs_impl.__doc__
run_ldpred3_prs.__signature__ = _public_signature(_run_ldpred3_prs_impl)


def _funct_scheme_record(params, result):
    """Effective empirical-Bayes scheme for a funct pipeline fit.

    Funct is outside ``auto_update``. Record the inclusion link/update,
    realized-h2 feedback cadence, variance map, ridge, bounds and schedule
    so a later comparison is not inferred from defaults. Where the driver
    returned its own record (``result.update_scheme``), its resolved values,
    including the starting map ``theta_init``, replace the defaults here;
    ``mixing`` keeps the scalar R-hat and ESS without the traces.
    """
    import inspect
    from .funct import ldpred3_auto_funct_blocks

    signature = inspect.signature(ldpred3_auto_funct_blocks)
    effective = {}
    for name in ("learn", "learn_variance", "h2_init", "p_init", "burn_in",
                 "num_iter", "theta_every", "ridge", "h2_bounds",
                 "learn_theta", "n_chains", "seed", "annotation_start",
                 "ncores"):
        if name in params:
            effective[name] = params[name]
        else:
            default = signature.parameters[name].default
            if default is not inspect.Parameter.empty:
                effective[name] = default
    learn = effective.get("learn", "eb")
    use_probit = learn == "probit"
    annotation_start = effective.get("annotation_start")
    if annotation_start is None:
        # Matches the funct driver's annotation_start default.
        annotation_start = max(1, int(effective.get("burn_in", DEFAULT_AUTO_BURN_IN)) // 2)
    return _json_ready({
        "scheme": "empirical_bayes",
        "inclusion_link": "probit" if use_probit else "logistic",
        "inclusion_update": (
            "albert_chib_from_chunk_averaged_pip_bernoulli"
            if use_probit else "ridge_logistic_irls"),
        **{key: value for key, value in (getattr(result, "update_scheme", None) or {}).items()
           if key in ("annotation_moments", "sparse_annotation_bytes")},
        "scale_scheme": (
            "clamped_realized_h2_fed_back_at_theta_every; "
            "v=h2/sum(p_j*rel_j)"),
        "realized_h2_feedback": True,
        "learn_variance": bool(effective.get("learn_variance", False)),
        "theta_every": effective.get("theta_every"),
        "annotation_start": annotation_start,
        "ridge": effective.get("ridge"),
        "h2_bounds": effective.get("h2_bounds"),
        "learn_theta": bool(effective.get("learn_theta", True)),
        "n_chains": effective.get("n_chains"),
        "burn_in": effective.get("burn_in"),
        "num_iter": effective.get("num_iter"),
        "h2_init": effective.get("h2_init"),
        "p_init": effective.get("p_init"),
        "seed": effective.get("seed"),
        "ncores": effective.get("ncores"),
        "h2_est": None if result is None else float(result.h2_est),
        "phi": (None if result is None or result.phi is None
                else result.phi),
        "variance_enrichment": (None if result is None
                                else result.variance_enrichment),
        "diagnostics": getattr(result, "diagnostics", None),
        "mixing": _compact_mixing(getattr(result, "mixing", None)),
        **{key: value for key, value in (getattr(result, "update_scheme", None) or {}).items()
           if key != "execution"},
    })


def _compact_mixing(mixing):
    """Scalar R-hat and ESS per monitored quantity (h2, theta, phi), no traces.

    Strict JSON turns NaN and infinity into null, so ``status`` keeps whether
    a null R-hat meant constant chains at one value or at different values.
    """
    if not mixing:
        return None
    return {name: {stat: dict(getattr(summary, stat))
                   for stat in ("rhat", "ess_bulk", "ess_tail", "status", "degenerate")}
            for name, summary in mixing.items()}


def _normalize_funct_params(funct_params, ldpred3_kwargs):
    """Merge the functional driver's two public parameter routes strictly."""
    if funct_params is None:
        params = {}
    elif isinstance(funct_params, Mapping):
        params = dict(funct_params)
    else:
        raise TypeError("funct_params must be a mapping or None")

    unknown = sorted(set(params) - _FUNCT_PARAMETER_NAMES)
    if unknown:
        raise ValueError("unsupported funct_params: " + ", ".join(unknown))

    routed = {key: value for key, value in ldpred3_kwargs.items()
              if key in _FUNCT_PARAMETER_NAMES}
    ignored = set(ldpred3_kwargs) - set(routed) - _SAMPLER_ONLY_KWARGS
    if ignored:
        names = ", ".join(sorted(ignored))
        raise ValueError(
            f"unsupported keyword(s) for method='funct': {names}; pass only "
            "functional controls through funct_params or direct keywords")
    duplicate = sorted(set(params) & set(routed))
    if duplicate:
        raise ValueError(
            "functional control supplied both directly and in funct_params: "
            + ", ".join(duplicate))
    params.update(routed)
    return params


def _resolve_pipeline_seed(method, *, auto_chains, infer, funct_params,
                           infer_params, ldpred3_kwargs):
    """Pass one replayable root seed to the selected stochastic driver.

    The returned mappings are copies owned by this run. A stochastic route
    accepts ``None`` and receives one fresh uint32 root here, rather than
    kernels drawing unreported entropy.
    """
    if method == "funct":
        params = dict(funct_params or {})
        rng_seed = _resolve_stochastic_seed(params.get("seed"))
        params["seed"] = rng_seed
        return rng_seed, params, infer_params, ldpred3_kwargs

    if method == "auto" and (infer or int(auto_chains) > 1):
        params = dict(infer_params or {})
        requested = (params["seed"] if "seed" in params
                     else ldpred3_kwargs.get("seed"))
        rng_seed = _resolve_stochastic_seed(requested)
        params["seed"] = rng_seed
        return rng_seed, funct_params, params, ldpred3_kwargs

    if method in ("auto", "grid", "laplace"):
        kwargs = dict(ldpred3_kwargs)
        rng_seed = _resolve_stochastic_seed(kwargs.get("seed"))
        kwargs["seed"] = rng_seed
        return rng_seed, funct_params, infer_params, kwargs

    return None, funct_params, infer_params, ldpred3_kwargs


def _funct_design_is_exact(annotations):
    """Can funct skip a float64 copy without changing column means?

    All other reads upcast exactly. Bool and small native integer sums are
    exact below 2**37 rows. C-order float32 needs at least two columns after
    a possible intercept to avoid a different pairwise reduction order.
    """
    if not isinstance(annotations, np.ndarray):
        return False
    if annotations.dtype == np.bool_:
        return True
    if (annotations.dtype.kind in "iu" and annotations.dtype.itemsize <= 2
            and annotations.dtype.isnative):
        return True
    return (annotations.dtype == np.float32 and annotations.ndim == 2
            and annotations.shape[1] >= 3 and annotations.flags.c_contiguous)


def _original_rows(geno, var_index):
    """Rows of the original target file (cache order for --ld-cache) of ``var_index``."""
    var_index = np.asarray(var_index, dtype=np.int64)
    source = getattr(geno, "source_index", None)
    return var_index if source is None else np.asarray(source, dtype=np.int64)[var_index]


def _original_order(geno, values):
    """A target variant column in original-file order, every row present.

    An annotation panel is bound to its cache's full ID list; a target read
    with rows dropped cannot reproduce it, so it is refused here.
    """
    values = np.asarray(values)
    source = getattr(geno, "source_index", None)
    if source is None:
        return values
    source = np.asarray(source, dtype=np.int64)
    n_total = int(getattr(geno, "n_total", len(source)))
    if len(source) != n_total:
        raise ValueError(
            "an annotation panel needs every variant of the target it was built "
            f"for; this target keeps {len(source)} of {n_total} rows")
    out = np.empty(n_total, dtype=values.dtype)
    out[source] = values
    return out


def _fit_funct_effects(blocks, beta_std, h, geno, qc_log, annotations,
                       funct_params, panel_binding=None):
    """Align annotation inputs, fit funct, and summarize its diagnostics.

    ``panel_binding`` pairs the full LD cache or target variant table
    with the fitted rows in that reference. A complete target read can
    supply both directly.
    """
    annot_extras = {"enrichment_sd": None, "funct_rhat": None}
    from .funct import (block_constant_n, is_annotation_panel, ldpred3_auto_funct_blocks,
                        _prepare_compact_panel, read_annotations)
    from .annotations import _read_annotation_panel
    if annotations is None:
        raise ValueError("method='funct' requires annotations=<file or array>")
    # Both parameter routes were merged and checked before any I/O; copy,
    # because annotation_names is popped below.
    params = dict(funct_params)
    matched_ids = geno.variants.id[h.var_index]
    if isinstance(annotations, (str, os.PathLike)) and is_annotation_panel(annotations):
        # A cache-bound panel (<cache>.annotations.<name>.npz) holds one
        # row per variant of the cache it was built for; bind and slice it.
        # With --ld-cache that binding is the cache's, never the scoring
        # target's: the target read may keep fewer (or other) rows than the
        # cache, which is no obstacle to slicing panel rows by cache index.
        if panel_binding is not None:
            reference, panel_rows = panel_binding
            if isinstance(reference, VariantTable):
                panel_ids = reference.id
                coordinates = (reference.chrom, reference.pos)
            else:
                panel_ids = reference.variant_ids
                coordinates = (reference.metadata["chrom"], reference.metadata["pos"])
        else:
            panel_ids = _original_order(geno, geno.variants.id)
            panel_rows = _original_rows(geno, h.var_index)
            coordinates = (_original_order(geno, geno.variants.chrom),
                           _original_order(geno, geno.variants.pos))
        compact = (params.get("learn", "eb") == "eb" and params.get("learn_theta", True)
                   and not params.get("learn_variance", False))
        A, annot_names, annotation_log = _read_annotation_panel(
            annotations, panel_ids, panel_rows, coordinates=coordinates,
            return_metadata=True, prepare=_prepare_compact_panel if compact else None)
        qc_log["annotations"] = annotation_log
        params.pop("annotation_names", None)
    elif isinstance(annotations, (str, os.PathLike)):
        A, annot_names, annotation_log = read_annotations(
            annotations, matched_ids, return_metadata=True)
        qc_log["annotations"] = annotation_log
    else:
        # Skip the float64 copy where that is bit-identical.
        A = (annotations if _funct_design_is_exact(annotations)
             else np.asarray(annotations, dtype=float))
        annot_names = params.pop("annotation_names", None)
    fit_n, n_policy = block_constant_n(h.n_eff, blocks)
    ares = ldpred3_auto_funct_blocks(blocks, beta_std, fit_n, A,
                                     annotation_names=annot_names,
                                     **params)
    qc_log["funct"] = _funct_scheme_record(params, ares)
    qc_log["funct"]["n_eff_policy"] = n_policy
    execution = (getattr(ares, "update_scheme", None) or {}).get("execution", {})
    if execution:
        qc_log.setdefault("fit_execution", {}).update(_json_ready(execution))
    annot_extras["enrichment_sd"] = ares.enrichment_sd
    if ares.basic_split_rhat is not None:
        # Summarize the per-variant basic split-Rhat: the full length-m array
        # stays in the FunctResult, the PRSResult carries only plain-float
        # counts (JSON-friendly, no per-variant dump).
        rhat = np.asarray(ares.basic_split_rhat.rhat, dtype=float)
        valid = rhat[~np.isnan(rhat)]
        annot_extras["funct_rhat"] = {
            "median": (float(np.median(valid))
                       if valid.size else float("nan")),
            "frac_gt_1.05": (float(np.mean(valid > 1.05))
                             if valid.size else float("nan")),
            "n_valid": int(valid.size),
            "n_degenerate": int(np.count_nonzero(
                ares.basic_split_rhat.degenerate)),
        }
    return ares.beta_est, ares.enrichment, annot_extras


def _fit_auto_inference(blocks, beta_std, h, geno, qc_log, *, auto_chains,
                        infer, infer_params, progress, ldpred3_kwargs,
                        infer_r2, keep_draws):
    """Route multi-chain controls and record the fitted model's provenance."""
    inference = None
    # Multi-chain auto: validate effects, apply the relative fitted-range
    # filter and average retained chains. Effect draws are kept only for the
    # optional r2 interval or keep_draws; a PGS-only run keeps fitted effects
    # and chain QC but avoids O(chains * draws * variants) sample storage.
    from .infer import ldpred3_auto_infer, assess_convergence
    params = dict(infer_params or {})
    # Sampler controls passed to the high-level API reach the driver under
    # the same spelling; the explicit infer_params bag still wins on a clash.
    routable = _AUTO_INFER_PARAMETER_NAMES & set(ldpred3_kwargs)
    for key in routable:
        params.setdefault(key, ldpred3_kwargs[key])
    dropped = sorted(
        set(ldpred3_kwargs) - routable - _SAMPLER_ONLY_KWARGS)
    if dropped:
        raise TypeError(
            f"unsupported keyword(s) for multi-chain auto (auto_chains>1): "
            f"{dropped}. The multi-chain estimator fits through "
            f"ldpred3_auto_infer, which does not take them; they would "
            f"otherwise be silently ignored. Use auto_chains=1 for the "
            f"single-chain sampler's controls, or pass driver-specific "
            f"options in infer_params=.")
    if int(auto_chains) > 1:
        params["n_chains"] = int(auto_chains)
    # Only the multi-chain estimator reports; an explicit infer_params
    # entry still wins, as it does for every other control here.
    if progress is not None:
        params.setdefault("progress", progress)
    params["_estimate_r2"] = bool(infer and infer_r2)
    params["keep_draws"] = keep_draws
    if params.get("estimate_alpha", False):
        # ``infer_params`` deliberately wins on clashes. Preserve the
        # top-level request and separately record what reaches the sampler;
        # its result below supplies the post-clipping effective start.
        qc_log["maf_prior_alpha"] = "estimated"
        configured_value = params.get("alpha", -1.0)
        configured = (-1.0 if configured_value is None
                      else float(configured_value))
        qc_log.setdefault(
            "maf_prior_alpha_requested_start", configured)
        qc_log["maf_prior_alpha_configured_start"] = configured
    elif "alpha" in params:
        qc_log["maf_prior_alpha"] = float(params["alpha"])
        qc_log.pop("maf_prior_alpha_requested_start", None)
        qc_log.pop("maf_prior_alpha_configured_start", None)
    res = ldpred3_auto_infer(blocks, beta_std, h.n_eff,
                             ncores=ldpred3_kwargs.get("ncores", 1), **params)
    qc_log["numerical_policy"]["infer_lockstep"] = bool(res.sampling["infer_lockstep"])
    qc_log["fit_execution"] = _json_ready(res.sampling["execution"])
    effect_draws = (res.effect_draws if keep_draws > 0 else None)
    qc_log["allow_jump_sign"] = bool(params.get("allow_jump_sign", True))
    qc_log["auto_update"] = _json_ready(res.auto_update)
    if qc_log.get("ld_likelihood", {}).get("mode") == "shrink":
        qc_log["auto_update"].update(h2_est=res.h2_est, p_est=res.p_est)
    if "h2_at_floor" in (res.auto_update or {}):
        qc_log["h2_at_floor"] = res.auto_update["h2_at_floor"]
    beta_adj = res.beta_est
    if res.alpha is not None:
        # The sampler reports the post-override, post-clipping start. Keep
        # a compact copy in QC provenance even for PGS-only runs where the
        # optional inference report is not requested.
        qc_log["maf_prior_alpha_start"] = float(res.alpha["start"])
        qc_log["maf_prior_alpha_fit"] = _json_ready({
            key: value for key, value in res.alpha.items()
            if key != "paths"
        })
    # Split-R-hat convergence assessment, shared with SMARTpred so a CLI
    # run and a web run read the same scalars the same way. The library
    # itself only warns and records -- it never refuses; enforcement is
    # the caller's opt-in (the CLI's --fail-on exit-code gate, SMARTpred's
    # quarantine).
    convergence = assess_convergence(res, n_variants=len(h))
    qc_log["convergence"] = convergence
    if getattr(res, "chain_filter", None):
        from .diagnostics import _auto_stability
        qc_log["chain_summary"] = res.chain_filter["chain_summary"]
        geometry = res.chain_filter["effect_geometry"]
        if not infer and "null_space" in geometry:
            qc_log["null_space"] = _json_ready(geometry["null_space"])
        qc_log["auto_stability"] = _auto_stability(geometry["G"], convergence, ld="fitting")
    for row in convergence["warnings"]:
        warnings.warn(row["message"], RuntimeWarning, stacklevel=4)
    if infer:
        inference = _inference_dict(res, r2_requested=infer_r2)
        imp = qc_log.get("impute_missing")
        if imp and imp["n_imputed"]:
            count = imp["n_imputed"]
            fraction = count / len(h)
            inference["imputation"] = {
                "n_imputed": count, "n_fitted": len(h), "fraction": fraction,
                "ridge": imp["ridge"], "min_imp_r2": imp["min_imp_r2"],
                "uncertainty_propagated": False,
            }
            if fraction > 0.05:
                warnings.warn(
                    f"{count} of {len(h)} fitted variants ({fraction:.1%}) have "
                    "imputed summary statistics. Inference intervals and effect "
                    "draws condition on these predictions and omit imputation "
                    "uncertainty.", RuntimeWarning, stacklevel=4)
        # No LD block spans a chromosome, so the pooled mean's plug-in
        # beta'R beta partitions exactly; its shares are also scaled to the
        # sampler's path-summary h2. The inference pass already formed the
        # pooled mean's per-block quadratic forms when it validated them, so
        # the split aggregates those (res.block_variances) and no LD block is
        # read again; a failure degrades to a warning and the key is
        # omitted, mirroring SMARTpred's report.
        chrom_labels = np.asarray(geno.variants.chrom[h.var_index])
        if chrom_labels.size:
            from .chromh2 import model_per_chromosome_h2
            try:
                rows, plugin_total = model_per_chromosome_h2(
                    blocks, beta_adj, chrom_labels, h2_total=res.h2_est,
                    ncores=ldpred3_kwargs.get("ncores", 1),
                    block_variances=res.block_variances)
                inference["h2_by_chromosome"] = _json_ready({
                    "method": ("ldpred3-auto posterior-mean quadratic "
                               "form"),
                    "computed_from": ("pooled per-block quadratic forms "
                                      "reused from the inference validation "
                                      "pass; no LD reread"),
                    "rows": rows,
                    "plugin_total": plugin_total,
                    "scaled_to": float(res.h2_est),
                })
            except (ValueError, MemoryError) as exc:
                warnings.warn(
                    "Per-chromosome model heritability was not computed: "
                    f"{exc}.", RuntimeWarning, stacklevel=4)
    return beta_adj, inference, effect_draws


def _record_auto_chain(res, qc_log, ldpred3_kwargs):
    """Report the chain on its own variant set and heritability scale."""
    from .diagnostics import _auto_stability, _chain_summary
    from .infer import CONVERGENCE_THRESHOLDS
    qc_log["auto_update"] = _json_ready({
        **res.auto_update,
        "h2_est": res.h2_est, "p_est": res.p_est,
        "h2_path": res.h2_path, "p_path": res.p_path,
        "n_iter": res.n_iter, "path_phase": "post_burn_in",
    })
    p_rb = getattr(res, "p_rao_blackwell_path", None)
    qc_log["chain_summary"] = [_chain_summary(
        res.h2_path, res.p_path if p_rb is None else p_rb,
        index=0, retained=True, p_init=ldpred3_kwargs.get("p_init", .02),
        p_init_effective=res.auto_update.get("p_init_effective"),
        threshold=CONVERGENCE_THRESHOLDS["rhat_warn"])]
    g = res.auto_update.get("effect_geometry", {}).get("G")
    qc_log["auto_stability"] = _auto_stability(g, {}, ld="fitting")
    if "h2_at_floor" in (res.auto_update or {}):
        qc_log["h2_at_floor"] = res.auto_update["h2_at_floor"]


def _record_fixed_fit(fit, qc_log, params, ids, rows, blocks, beta_std):
    """Keep the fitted score geometry separate from conditional chain diagnostics."""
    selected = fit.fixed_indices
    qc_log["fixed_effects"] = _json_ready(dict(
        variant_ids=ids[rows[selected]], fixed_indices=selected, beta_fixed=fit.beta_fixed,
        dropped_ids=ids[rows[fit.dropped_indices]], t=fit.t, chi2=fit.chi2, e=fit.e,
        x=fit.x, v=fit.v, tau2_screen=fit.tau2_screen, tau2_select=fit.tau2_select, refit_used=fit.refit_used, flagged_blocks=fit.flagged_blocks,
        slab_sd_units=fit.slab_sd_units, tau2=fit.tau2, n_ref=params.get("n_ref"),
        guard_ratio=fit.guard_ratio, h2_fixed=fit.h2_fixed, h2_random=fit.h2_random,
        h2_est=fit.h2_est, p_est=fit.p_est, pass2=fit.pass2 is not None,
        c=params.get("c", 6.) if fit.pass1 is not None else None))
    chain = fit.pass2 if selected.size else fit.pass1
    if chain is not None:
        _record_auto_chain(chain, qc_log, params)
    if selected.size:
        from ._common import genetic_variance
        from .diagnostics import _auto_stability, _effect_geometry
        update = qc_log.setdefault("auto_update", {})
        update["h2_target"] = "random"
        # The high-G trigger and ridge grid compare full exported weights.
        variance = genetic_variance(blocks, fit.beta_est, ncores=params.get("ncores", 1))
        geometry = _effect_geometry(fit.beta_est, beta_std, float(variance.sum()))
        update["effect_geometry"] = geometry
        qc_log["auto_stability"] = _auto_stability(geometry["G"], {}, ld="fitting")


def _fit_effects(method, blocks, beta_std, h, geno, qc_log, *, annotations,
                 funct_params, auto_chains, infer, infer_params, progress,
                 ldpred3_kwargs, infer_r2=True, keep_draws=0,
                 panel_binding=None):
    """Fit adjusted effects with the chosen model; the method-dispatch ladder.

    Returns ``(beta_adj, enrichment, inference, annot_extras, effect_draws)`` --
    ``enrichment`` is set only for ``method='funct'`` and ``inference`` only
    when the multi-chain auto path ran with ``infer=True``. ``effect_draws``
    are the retained effect draws (``keep_draws > 0``, multi-chain auto only;
    else None). Their interpretation depends on the update, LD and settings;
    see ``docs/posterior-bundle.md``. ``annot_extras`` is a dict with ``enrichment_sd``
    (probit fits) and ``funct_rhat`` (a split-Rhat summary dict for
    multi-chain fits); both stay None when the funct fit did not produce them.
    ``qc_log`` is updated in place (lassosum2 summary, and the multi-chain
    auto path's split-Rhat convergence assessment). A clipped standardized
    ``beta_hat`` is also recorded as ``qc_log["beta_hat_clip"]``.
    """
    from ._common import _beta_hat_clip_qc
    with _beta_hat_clip_qc(qc_log):
        enrichment = None
        inference = None
        effect_draws = None
        annot_extras = {"enrichment_sd": None, "funct_rhat": None}
        if method in ("auto", "grid", "laplace"):
            from ._sample_size import _sample_size_policy
            qc_log["n_eff_policy"] = _sample_size_policy(h.n_eff, blocks)
        from ._kernels import _lr8_f32_dot_enabled
        policy = qc_log.setdefault("numerical_policy", {})
        policy.update(
            lr8_f32_dot=bool(method in ("auto", "grid", "funct")
                             and _lr8_f32_dot_enabled()
                             and any(isinstance(R, LowRankLD) and R.U.dtype == np.int8
                                     for R, _ in blocks)),
            infer_lockstep=False)
        if method == "auto":
            requested = {
                key: value for key, value in ldpred3_kwargs.items()
                if key in ("auto_update", "variance_prior")
            }
            if requested:
                qc_log["auto_update_requested"] = _json_ready(requested)
        if method == "funct":
            beta_adj, enrichment, annot_extras = _fit_funct_effects(
                blocks, beta_std, h, geno, qc_log, annotations, funct_params,
                panel_binding=panel_binding)
        elif method == "lassosum2":
            from .lassosum import lassosum2
            # Penalised-regression PRS (sparse, L1) over the same D32/D8/low-rank
            # LD, never expanded. Per-variant selection data was refused on entry,
            # so this fits an externally chosen (s, λ) or selects with a scalar
            # lfdr. A *ragged* N (meta-analysis) penalises low-N variants harder
            # (Privé et al. HGG 2022); a constant N leaves the factors all-ones.
            # ncores runs the independent s paths in parallel over read-only LD.
            lkw = dict(ldpred3_kwargs or {})
            if "penalty_factors" not in lkw and float(np.ptp(np.asarray(h.n_eff))) > 0:
                from .lassosum import lassosum_penalty_factors
                lkw["penalty_factors"] = lassosum_penalty_factors(h.n_eff)
            lres = lassosum2(blocks, beta_std, **lkw)
            beta_adj = lres.beta_est
            qc_log["lassosum2"] = {"s": lres.best_s, "lambda": lres.best_lambda,
                                   "pseudoval": lres.best_score,
                                   "n_nonzero": lres.n_nonzero,
                                   "converged": bool(lres.converged),
                                   "max_kkt_violation": float(lres.max_kkt_violation),
                                   "penalty_factors": "penalty_factors" in lkw}
        elif method == "auto" and (infer or int(auto_chains) > 1):
            beta_adj, inference, effect_draws = _fit_auto_inference(
                blocks, beta_std, h, geno, qc_log, auto_chains=auto_chains,
                infer=infer, infer_params=infer_params, progress=progress,
                ldpred3_kwargs=ldpred3_kwargs, infer_r2=infer_r2,
                keep_draws=keep_draws)
        elif method == "auto" and ldpred3_kwargs.get("global_hyper", True):
            res = ldpred3_by_blocks(
                blocks, beta_std, h.n_eff, method=method, return_result=True,
                execution_log=qc_log.setdefault("fit_execution", {}), **ldpred3_kwargs)
            beta_adj = res.beta_est
            if ldpred3_kwargs.get("fixed_effects") is not None:
                _record_fixed_fit(res, qc_log, ldpred3_kwargs, geno.variants.id,
                                  h.var_index, blocks, beta_std)
            else:
                _record_auto_chain(res, qc_log, ldpred3_kwargs)
            qc_log["allow_jump_sign"] = bool(
                ldpred3_kwargs.get("allow_jump_sign", True))
        else:
            beta_adj = ldpred3_by_blocks(blocks, beta_std, h.n_eff, method=method,
                                         execution_log=qc_log.setdefault("fit_execution", {}),
                                         **ldpred3_kwargs)
            if method in ("auto", "grid"):
                qc_log["allow_jump_sign"] = bool(
                    ldpred3_kwargs.get("allow_jump_sign", True))
        rust = qc_log.get("fit_execution", {}).get("rust")
        if rust and rust["lr8_blocks"]:
            policy["lr8_score_bits"] = rust["score_bits"]
            n_lr8 = sum(isinstance(R, LowRankLD) and R.is_int8 for R, _ in blocks)
            policy["lr8_f32_dot"] = bool(_lr8_f32_dot_enabled() and n_lr8 > rust["lr8_blocks"])
        return beta_adj, enrichment, inference, annot_extras, effect_draws


def _subset_harmonized(h, mask):
    return Harmonized(
        var_index=h.var_index[mask], beta=h.beta[mask], se=h.se[mask],
        n_eff=h.n_eff[mask], flipped=h.flipped[mask],
        # Preserve the source-row map so per-variant source columns (INFO / AF)
        # stay pullable after QC subsetting (INFO for the SD-consistency check,
        # EAF for AF concordance).
        src_index=(h.src_index[mask] if h.src_index is not None else None),
        log=h.log)


def _variants_as_sumstats(variants):
    """Represent target variant alleles as finite pseudo-sumstats for joining."""
    m = len(variants)
    upper = lambda values: np.asarray(  # noqa: E731 - compact parallel fields
        [str(value).upper() for value in values], dtype=object)
    return Sumstats(
        id=np.asarray(variants.id), chrom=np.asarray(variants.chrom),
        pos=np.asarray(variants.pos), ea=upper(variants.a1),
        oa=upper(variants.a2), beta=np.zeros(m), se=np.ones(m),
        n_eff=np.ones(m), eaf=np.full(m, np.nan), info=np.full(m, np.nan))


def _aligned_reference_dosage(ref, ref_cols, recode):
    """Select reference columns and orient them to the target counted allele."""
    ref_cols = np.asarray(ref_cols, dtype=np.int64)
    recode = np.asarray(recode, dtype=bool)
    ref_dosage = getattr(ref, "dosage", None)
    if ref_dosage is None:
        return _PlinkDosageSource(
            ref.prefix, len(ref.samples), ref.n_total,
            ref.source_index[ref_cols], recode=recode)
    ld_dos = _take_dosage_columns(ref_dosage, ref_cols)
    if not np.any(recode):
        return ld_dos
    # Recode in the source dtype. PLINK's 0/1/2/-1 values are exactly closed
    # under 2-g; BGEN remains float32. Copy only when the selection is a view.
    if np.shares_memory(ld_dos, ref_dosage):
        ld_dos = ld_dos.copy()
    x = ld_dos[:, recode]
    # Preserve both missing conventions: negative PLINK sentinels stay negative
    # and NaN stays NaN. Turning -1 into 3 would silently bias reference LD.
    two = np.asarray(2, dtype=x.dtype)
    ld_dos[:, recode] = np.where(
        np.isfinite(x) & (x >= 0), two - x, x)
    return ld_dos


def _drop_duplicate_reference_keys(wide, variants):
    """Target-order a reference universe and exclude non-unique cache keys."""
    target_index = np.asarray(wide.target_index, dtype=np.int64)
    order = np.argsort(target_index, kind="stable")
    dosage = wide.dosage
    if not np.array_equal(order, np.arange(len(order), dtype=np.int64)):
        if dosage is not None:
            dosage = _take_dosage_columns(dosage, order)
        target_index = target_index[order]
    ids = np.asarray(variants.id[target_index]).astype(str)
    chrom = _normalize_chrom(variants.chrom[target_index], len(target_index))
    pos = np.asarray(variants.pos[target_index], dtype=np.int64)
    sort_order = np.lexsort((pos, chrom, ids))
    left, right = sort_order[:-1], sort_order[1:]
    adjacent_equal = ((ids[left] == ids[right])
                      & (chrom[left] == chrom[right])
                      & (pos[left] == pos[right]))
    duplicate = np.zeros(len(target_index), dtype=bool)
    if np.any(adjacent_equal):
        duplicate[left[adjacent_equal]] = True
        duplicate[right[adjacent_equal]] = True
    keep = ~duplicate
    dropped = int((~keep).sum())
    if dropped == 0:
        return _ReferenceWideLD(
            dosage=dosage, target_index=target_index,
            n_dropped_duplicate_keys=wide.n_dropped_duplicate_keys)
    if not np.any(keep):
        raise ValueError(
            "the reference-wide target/reference universe has no unique "
            "ID/coordinate keys")
    return _ReferenceWideLD(
        dosage=(None if dosage is None else _take_dosage_columns(dosage, np.flatnonzero(keep))),
        target_index=target_index[keep],
        n_dropped_duplicate_keys=(wide.n_dropped_duplicate_keys + dropped))


def _harmonize_for_fit(ss, variants, *, reasons=None, messages=None):
    """Apply the prepared-trait locus rule before counting or joining matches."""
    from .prepare import _locus_mismatch

    h = harmonize(ss, variants, reasons=reasons)
    # Bound the temporary Python chromosome labels on genome-wide panels.
    mismatch = np.empty(len(h), dtype=bool)
    for start in range(0, len(h), 65536):
        rows = slice(start, start + 65536)
        mismatch[rows] = _locus_mismatch(ss, variants, _subset_harmonized(h, rows))
    count = int(np.count_nonzero(mismatch))
    if not count:
        return h

    # A full-coordinate conflict is already "unmatched" in allelign.
    src = h.src_index[mismatch]
    if reasons is not None:
        from allelign.status import UNMATCHED
        reasons[src] = UNMATCHED
    h.log["n_locus_mismatch"] = count
    h.log["n_unmatched"] += count
    h.log["n_matched"] -= count
    h.log["n_flipped"] -= int(np.count_nonzero(h.flipped[mismatch]))
    if h.log["n_strand_flipped"]:
        from allelign.alleles import allele_orientation
        h.log["n_strand_flipped"] -= sum(
            allele_orientation(ss.ea[i].upper(), ss.oa[i].upper(),
                               variants.a1[j].upper(), variants.a2[j].upper())[1]
            for i, j in zip(src, h.var_index[mismatch]))
    message = (f"dropped {count:,} rsID match(es) whose known chromosome or "
               "position disagrees with the panel (possible mixed genome build)")
    if messages is None:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    elif message not in messages:
        messages.append(message)
    return _subset_harmonized(h, ~mismatch)


def _panel_locus_mismatch(target, target_rows, reference, ref_rows):
    """Conflicting known coordinates in a proposed target/reference join."""
    tpos, rpos = target.pos[target_rows], reference.pos[ref_rows]
    mismatch = (tpos > 0) & (rpos > 0) & (tpos != rpos)
    tc, rc = target.chrom[target_rows], reference.chrom[ref_rows]
    different = tc != rc
    if different.any():
        # Most panels already use the same labels. Resolve aliases only on
        # unequal rows, normalising each distinct label once.
        def canonical(labels):
            names, codes = _factorize(labels.tolist())
            names = [_norm_chrom(name) for name in names]
            return np.asarray(["" if name in ("0", ".", "NA") else name
                               for name in names])[codes]
        left, right = canonical(tc[different]), canonical(rc[different])
        mismatch[different] |= (left != "") & (right != "") & (left != right)
    return mismatch


def _reference_intersection(h, href, target, reference):
    """Join by GWAS row in target order, checking both panels' known loci."""
    ref_at_source = {int(src): i for i, src in enumerate(href.src_index)}
    ref_pos = np.fromiter((ref_at_source.get(int(src), -1) for src in h.src_index),
                          dtype=np.int64, count=len(h))
    del ref_at_source
    tmask = ref_pos >= 0
    if not np.any(tmask):
        raise ValueError(
            "LD reference shares no harmonised variants with the target "
            "(matching considers both IDs and normalized coordinates)")
    ref_pos = ref_pos[tmask]
    mismatch = _panel_locus_mismatch(target, h.var_index[tmask],
                                     reference, href.var_index[ref_pos])
    if mismatch.any():
        count = int(mismatch.sum())
        message = f"{count} shared GWAS row(s) have conflicting target and LD reference coordinates"
        if mismatch.all():
            raise ValueError(f"no shared loci remain: {message}")
        warnings.warn(f"dropping {message}", RuntimeWarning, stacklevel=2)
        tmask[tmask] = ~mismatch
        ref_pos = ref_pos[~mismatch]
    return tmask, ref_pos


def _intersected_reference_coverage(ss, variants, href, n_shared, *,
                                    n_reference=None, n_offered=None):
    # Diagnose GWAS/reference mismatches using the reference join. Rows lost
    # only on the target side provide no evidence of a GWAS build mismatch.
    coverage = _reference_coverage(ss, variants, href, n_reference=n_reference,
                                   n_matched=n_shared, n_offered=n_offered)
    if coverage["reason"] == "sparse_sumstats" and n_shared < len(href):
        coverage["reason"] = "target_reference_intersection"
    return coverage


def _alignment_coverage_message(coverage):
    if coverage["reason"] == "target_reference_intersection":
        return (f"alignment: only {coverage['n_matched']:,} of {coverage['n_cache']:,} "
                f"LD-reference variants remain after intersecting with the target "
                f"({coverage['frac_of_reference']:.1%}).")
    return coverage_message(coverage, label="alignment")


def _full_reference_matches(target, reference):
    """Whole-panel matches for a reference-wide cache, including untyped rows."""
    matched = harmonize(_variants_as_sumstats(target), reference)
    mismatch = _panel_locus_mismatch(target, matched.src_index, reference, matched.var_index)
    return _subset_harmonized(matched, ~mismatch) if mismatch.any() else matched


def _external_ld_dosage(ss, geno, h, *, vids, variant_positions, ld_prefix,
                        ld_sample_path, stream_ld=False,
                        reference_wide=False, reference=None):
    """LD dosages aligned and allele-recoded to the harmonised target variants.

    With no external panel, in-sample LD == the target dosages. With an
    ``ld_prefix`` panel: load it, restrict both panels to their shared variants,
    and recode reference dosages to ``2 - dosage`` wherever the panel counts the
    opposite allele to the target/beta (detected via the harmonisation flip
    flags, so strand flips are handled too). Returns
    ``(h, target_dos, ld_dos, chrom)`` -- ``h`` / ``target_dos`` may be re-subset
    to the shared variants. With ``reference_wide=True``, append a
    :class:`_ReferenceWideLD` covering the full target universe (in-sample) or
    the full allele-compatible target x reference intersection (external LD).
    ``reference`` is ``(metadata, harmonized)`` for the panel when the caller
    already read and matched it (the coverage check); a PLINK panel then
    decodes only its selected BED rows and is never matched twice.
    """
    source_dos = getattr(geno, "dosage", None)
    target_dos = (None if source_dos is None else
                  _take_dosage_columns(source_dos, h.var_index))
    chrom = geno.variants.chrom[h.var_index]
    if ld_prefix is None:
        if target_dos is None and stream_ld:
            ld_source = _PlinkDosageSource(
                geno.prefix, len(geno.samples), geno.n_total,
                geno.source_index[h.var_index])
            result = (h, None, ld_source, chrom)
        else:
            result = (h, target_dos, target_dos, chrom)
        if not reference_wide:
            return result
        if source_dos is None:
            full_dos = _PlinkDosageSource(
                geno.prefix, len(geno.samples), geno.n_total,
                geno.source_index)
        else:
            full_dos = source_dos
        wide = _ReferenceWideLD(
            dosage=full_dos,
            target_index=np.arange(len(geno.variants), dtype=np.int64))
        wide = _drop_duplicate_reference_keys(wide, geno.variants)
        return (*result, wide)

    is_bgen = str(ld_prefix).lower().endswith(".bgen")
    lazy_ref = stream_ld and not is_bgen
    ref, href = reference if reference is not None else (None, None)
    if ref is None or (is_bgen and not lazy_ref):
        # A BGEN panel decodes through its own reader (new variant table).
        ref = (_read_plink_metadata(ld_prefix, variant_ids=vids,
                                    variant_positions=variant_positions)
               if lazy_ref else
               load_genotypes(ld_prefix, sample_path=ld_sample_path,
                              variant_ids=vids, variant_positions=variant_positions))
        href = None
    elif not lazy_ref:
        ref = Genotypes(
            dosage=read_bed(ref.prefix + ".bed", len(ref.samples), ref.n_total,
                            variant_idx=(None if ref.source_index.size == ref.n_total
                                         else ref.source_index)),
            variants=ref.variants, samples=ref.samples,
            source_index=ref.source_index, n_total=ref.n_total)
    ref.variants.freeze()
    if href is None:
        href = _harmonize_for_fit(ss, ref.variants)
    # The sumstats source row is the stable join key across panels. Target,
    # reference and GWAS IDs may all differ while chrom:pos + alleles agree; raw
    # genotype-ID intersection would throw away those valid coordinate matches.
    tmask, ref_pos = _reference_intersection(h, href, geno.variants, ref.variants)
    h = _subset_harmonized(h, tmask)
    target_dos = (None if source_dos is None else
                  _take_dosage_columns(source_dos, h.var_index))
    chrom = geno.variants.chrom[h.var_index]
    ref_cols = href.var_index[ref_pos]
    recode = h.flipped != href.flipped[ref_pos]
    ld_dos = _aligned_reference_dosage(ref, ref_cols, recode)
    result = (h, target_dos, ld_dos, chrom)
    if not reference_wide:
        return result

    # Alleles and IDs are those of the scoring target; the helper below also
    # restores canonical target order after this reference-ordered join.
    # Palindromic pairs are deliberately excluded:
    # without an external frequency convention their strand/orientation cannot
    # be established safely across two independent filesets.
    hall = _full_reference_matches(geno.variants, ref.variants)
    if len(hall) == 0:
        raise ValueError(
            "LD reference shares no allele-compatible variants with the full "
            "target fileset")
    wide = _ReferenceWideLD(
        dosage=_aligned_reference_dosage(ref, hall.var_index, hall.flipped),
        target_index=np.asarray(hall.src_index, dtype=np.int64))
    wide = _drop_duplicate_reference_keys(wide, geno.variants)
    return (*result, wide)


def _prepare_prs_inputs(sumstats, plink, *, n_eff, sumstats_cols, qc, qc_params,
                        subset_to_sumstats, sample_path, ld_prefix,
                        ld_sample_path, metadata_only_target=False,
                        stream_ld=False, reference_wide=False,
                        prepared_target=None, cache_meta=None, ld_cache=None,
                        alignment_check=True, alignment_check_params=None,
                        tracker=None, reanchor_on_identifier=False,
                        whole_target=False):
    """Read -> sumstats-QC -> harmonise -> external-LD preamble.

    ``whole_target`` keeps every target variant's metadata, not only those
    the GWAS names, so variants to impute can be bound to target columns.

    Resolves the GWAS file, the target genotypes, the effect-allele
    harmonisation and the LD reference dosages (in-sample or an external panel,
    allele-recoded). Returns ``(geno, h, ss, target_dos, ld_dos, chrom,
    qc_log)``, plus the validated alignment indices when using cached LD or
    the full reference dosages when building a reference-wide cache.
    """
    ss, qc_log, _rescale, _n_raw = _read_sumstats_for_fit(
        sumstats, n_eff, sumstats_cols, qc, qc_params, tracker=tracker)
    if qc and len(ss) == 0:
        raise ValueError("all GWAS variants were removed by sumstats QC")
    n_offered = None
    coverage_variants = None if cache_meta is None else cache_meta.variants
    if reanchor_on_identifier:
        if coverage_variants is None:
            raise ValueError("reanchor_on_identifier needs an LD cache's variants")
        n_offered = len(ss)
        ss, qc_log["reanchor"] = _reanchor_for_fit(ss, coverage_variants, tracker)
        if len(ss) == 0:
            raise ValueError(
                "re-anchoring dropped every GWAS row: none of their identifiers "
                "is held exactly once by the LD cache, so there is nothing to "
                "anchor on; check the identifier column and the cache's variant "
                "IDs")
    n_eff_block = qc_log["n_eff"]

    # Select candidate columns by both ID and coordinate in the initial bounded
    # read, so harmonisation's position fallback needs no second dosage load.
    if subset_to_sumstats and not whole_target:
        vids, variant_positions = _sumstats_variant_selectors(ss)
    else:
        vids = variant_positions = None
    if plink is None:
        geno = cache_meta
    elif prepared_target is not None:
        geno = prepared_target.select(
            variant_ids=vids, variant_positions=variant_positions)
        if not metadata_only_target:
            if prepared_target.format == "plink":
                # Metadata selection is already complete. Decode only the
                # selected BED rows without rereading BIM/FAM.
                index = geno.source_index
                variant_index = (
                    None if geno.variants is prepared_target.variants else index)
                dosage = read_bed(
                    geno.prefix + ".bed", len(geno.samples), geno.n_total,
                    variant_idx=variant_index)
                geno = Genotypes(
                    dosage=dosage, variants=geno.variants,
                    samples=geno.samples, source_index=index,
                    n_total=geno.n_total)
            else:
                # BGEN blocks are variable-length. A dosage-requiring fit must
                # stream/decode them, but the reusable selector still preserves
                # the exact source-column contract.
                geno = load_genotypes(
                    plink, sample_path=sample_path,
                    variant_ids=vids, variant_positions=variant_positions)
    elif metadata_only_target:
        geno = _load_genotype_metadata(
            plink, sample_path=sample_path, variant_ids=vids,
            variant_positions=variant_positions)
    else:
        geno = load_genotypes(
            plink, sample_path=sample_path, variant_ids=vids,
            variant_positions=variant_positions)

    coverage_n = ref_meta = None
    if coverage_variants is None and ld_prefix is not None:
        # Read only candidate metadata, retaining the full-file denominator.
        # A genome-wide reference must not stay resident just to count rows.
        # The LD step below reuses this read and its harmonisation.
        ref_meta = _load_genotype_metadata(
            ld_prefix, sample_path=ld_sample_path, variant_ids=vids,
            variant_positions=variant_positions)
        coverage_variants, coverage_n = ref_meta.variants, ref_meta.n_total
    geno.variants.freeze()
    if coverage_variants is not None:
        coverage_variants.freeze()
    # Blocks are cut in file order, so a target that is not grouped by
    # chromosome with non-decreasing positions silently degrades every LD
    # estimate downstream; refuse it here rather than after the fit.
    _verify_genomic_order(
        geno.variants.chrom, geno.variants.pos, geno.variants.id,
        label="LD-cache panel" if plink is None else "target panel")
    h_reasons = (np.zeros(len(ss), dtype=np.int8)
                 if tracker is not None else None)
    h = _harmonize_for_fit(ss, geno.variants, reasons=h_reasons)
    if tracker is not None:
        tracker.absorb_post_qc_codes(h_reasons)
    if len(h) == 0:
        diag = diagnose_match(ss, geno.variants)
        raise ValueError(
            "no GWAS variants matched the genotypes after harmonisation. "
            f"Diagnosis: {diag['message']} "
            f"(rsID overlap {diag['rsid_overlap']}, position overlap "
            f"{diag['pos_overlap_normalized']}).")
    # Measure coverage against the full LD reference; a target already subset
    # to the GWAS would make every matched run look like complete coverage.
    if coverage_variants is None:
        coverage_variants = geno.variants
        coverage = reference_coverage(ss, coverage_variants, h,
                                     n_reference=getattr(geno, "n_total", None))
    else:
        h_cov = (h if coverage_variants is geno.variants
                 else _harmonize_for_fit(ss, coverage_variants))
        n_shared = len(h_cov)
        if ld_cache is not None:
            cache_alignment = _validated_cache_alignment(
                geno.variants, h.var_index, ld_cache.variant_ids,
                ld_cache.metadata, cache=ld_cache)
            order, _ = cache_alignment
            n_shared = len(h) if order is None else len(order)
        coverage = _intersected_reference_coverage(
            ss, coverage_variants, h_cov, n_shared, n_reference=coverage_n,
            n_offered=n_offered)
    message = _alignment_coverage_message(coverage)
    if message is not None:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    qc_log["reference_coverage"] = coverage
    # The warning above describes; this valve refuses. Same coverage dict and
    # therefore the same diagnosis -- the difference is that a build mismatch
    # or a critically thin panel produces numbers not worth having, so the
    # default is to stop here rather than after the sampler has run.
    _check_alignment_severity(
        coverage, alignment_check, alignment_check_params, stacklevel=2)

    # LD reference: external panel (matched + allele-recoded) or in-sample.
    n_harmonized = len(h)
    pre_intersect_src = (h.src_index.copy()
                         if tracker is not None and ld_prefix is not None
                         else None)
    prepared_ld = _external_ld_dosage(
        ss, geno, h, vids=vids, variant_positions=variant_positions,
        ld_prefix=ld_prefix, ld_sample_path=ld_sample_path,
        stream_ld=stream_ld, reference_wide=reference_wide,
        reference=None if ref_meta is None else (ref_meta, h_cov))
    if reference_wide:
        h, target_dos, ld_dos, chrom, wide_ld = prepared_ld
    else:
        h, target_dos, ld_dos, chrom = prepared_ld
    if ld_prefix is not None:
        if ref_meta is not None and len(h) < len(h_cov):
            # The early reference-only check still runs before decoding the
            # panel. The fit also needs adequate coverage after the join.
            coverage = _intersected_reference_coverage(
                ss, ref_meta.variants, h_cov, len(h), n_reference=ref_meta.n_total)
            qc_log["reference_coverage"] = coverage
            aligned_message = _alignment_coverage_message(coverage)
            if aligned_message is not None and aligned_message != message:
                warnings.warn(aligned_message, RuntimeWarning, stacklevel=2)
            _check_alignment_severity(coverage, alignment_check, alignment_check_params,
                                      stacklevel=2)
        # Restricting the harmonised set to the target ∩ reference
        # intersection can drop variants; record the loss like the other
        # preparation filters record theirs.
        qc_log["n_drop_ld_reference_intersect"] = n_harmonized - len(h)
        if pre_intersect_src is not None and len(h) < n_harmonized:
            tracker.mark_post_qc(
                np.setdiff1d(pre_intersect_src, h.src_index),
                LD_REFERENCE_INTERSECT)
    # The fitted summary tracks the harmonised panel entering the fit
    # stage; the run-level checks (AF concordance, N imputation, SD
    # consistency, DENTIST, cache alignment) refresh it on the final panel.
    n_eff_block["fitted"] = _n_eff_fitted_stats(h.n_eff)
    # ``ss`` is returned too: ``h.src_index`` maps each harmonised variant to its
    # (post-QC) source row, so callers can pull per-variant INFO / AF positionally
    # for the SD-consistency and AF-concordance checks.
    result = (geno, h, ss, target_dos, ld_dos, chrom, qc_log)
    if ld_cache is not None:
        return (*result, cache_alignment)
    return (*result, wide_ld) if reference_wide else result


def preflight_prs(sumstats, plink=None, *, n_eff=None, sample_path=None,
                  qc=True, qc_params=None, subset_to_sumstats=True,
                  sumstats_cols=None, ld_cache=None, ld_ridge=0.0,
                  ld_prefix=None, ld_sample_path=None, ld_out=None, dentist=False,
                  ld_likelihood="report",
                  alignment_check=True, alignment_check_params=None,
                  sumstats_build=None, reanchor_on_identifier=False,
                  impute_missing=False, impute_missing_params=None, method="auto"):
    """Fast preflight: detect columns, match IDs and preview harmonisation.

    Reads the sumstats and the (matched) genotype variants and runs QC +
    harmonisation, but does **not** compute LD or fit a model — so it returns in
    seconds and surfaces the usual late failures (wrong column mapping, IDs that
    don't line up, mass allele mismatch) up front. Returns a report ``dict`` with
    ``columns`` / ``missing`` / ``n_sumstats`` / ``qc`` / ``harmonize`` /
    ``warnings``; nothing is written. ``qc["n_eff"]`` reports the sample-size
    story the fit would see: the N column the file offered, the supplied
    scalar, the anchor transform record and the matched-panel N distribution.
    Without plink, ld_cache supplies a metadata-validated reference map.
    LD payload headers are checked, but numerical correlations are validated
    only when fitting. With both target and cache, matched target loci
    and counted alleles must agree with the cache. This checks basic QC and
    harmonization, not the later AF/SD checks, DENTIST, or model convergence.
    An external ld_prefix is checked by the same GWAS-source-row intersection
    as fitting, using metadata only; no reference dosages or LD are computed.
    The remaining arguments mean what they do in :func:`run_ldpred3_prs`;
    ld_ridge is only checked against the cache's recorded ridge. A declared
    sumstats_build that contradicts the cache's identity record is reported as
    ``build_error`` (the fit would refuse it), and reanchor_on_identifier
    previews the re-anchored statistics (``qc["reanchor"]``). For imputation
    it checks the method, parameters and cache representation. Match counts
    describe observed variants; tagging quality is computed during the fit.
    """
    _method_spec(method)
    _check_ld_likelihood(ld_likelihood, ridge=ld_ridge)
    _imputation_options(impute_missing, impute_missing_params, ld_cache)
    dentist = _check_dentist_option(dentist, ld_out, subset_to_sumstats)
    if plink is None and ld_cache is None:
        raise ValueError("preflight requires a target or ld_cache")
    sumstats_build = _check_reference_options(
        ld_cache, ld_prefix, ld_sample_path, sumstats_build,
        reanchor_on_identifier)
    if sample_path is not None and (plink is None or not str(plink).lower().endswith(".bgen")):
        raise ValueError("sample_path is for BGEN only; PLINK uses its .fam file")
    # The fit's own column resolution, so the reported map is the one read.
    route = _resolve_n_eff_route(sumstats, n_eff, sumstats_cols)
    header, mapping = route[2:]
    warnings = []
    missing = [f for f in ("ea", "oa") if f not in mapping]
    if "beta" not in mapping and "or" not in mapping:
        missing.append("beta/or")
    if not _has_file_n_eff(mapping) and n_eff is None:
        missing.append("n_eff (or pass n_eff=)")
    if missing:
        return {"columns": mapping, "header": header, "missing": missing,
                "warnings": ["could not resolve required columns; "
                             "pass them via sumstats_cols"]}

    # The same read, N anchor and QC as the fit; the report block's
    # ``fitted`` entry is filled in on the harmonised panel below.
    ss, qc_log, rescale_record, n_raw = _read_sumstats_for_fit(
        sumstats, n_eff, sumstats_cols, qc, qc_params, route=route)
    n_eff_block = qc_log["n_eff"]
    if rescale_record is not None:
        message = _n_eff_rescale_message(rescale_record)
        if message is not None:
            warnings.append(message)
    if len(ss) == 0:
        return {"columns": mapping, "header": header, "missing": [],
                "n_sumstats": n_raw, "n_after_qc": 0, "qc": qc_log,
                "warnings": warnings + ["all variants removed by sumstats QC"]}

    invalid_n = ~np.isfinite(ss.n_eff) | (ss.n_eff <= 0)
    n_invalid_n = int(invalid_n.sum())
    if n_invalid_n:
        warnings.append(
            f"{n_invalid_n} variant(s) have non-finite or non-positive N; "
            "the model requires N > 0")

    cache_variants = cache_metadata = identity = build_error = cache_layout = None
    if ld_cache is not None:
        owned = not isinstance(ld_cache, PreparedLDCache)
        if owned:
            cache_path = os.path.abspath(os.fspath(ld_cache))
            ids, metadata, cache_layout = _read_ld_cache_headers(cache_path)
            cache = PreparedLDCache(cache_path, [], ids, metadata,
                                    cache_layout["cache_fingerprint"],
                                    cache_layout["payload_signatures"])
        else:
            cache = ld_cache
        try:
            cache_variants = _cache_reference_metadata(cache).variants
            if impute_missing:
                _require_imputable_ld(cache)
            cache_metadata = cache.metadata
            _check_ld_likelihood(ld_likelihood, ridge=cache_metadata["ridge"],
                                 shrunk=cache_metadata["shrinkage"] is not None)
            _check_cache_ridge(cache_metadata["ridge"],
                               _validate_ld_ridge(ld_ridge, name="ld_ridge"))
            record = read_reference_record(cache)
            try:
                check = check_sumstats_build(sumstats_build, record, cache.path,
                                             notes=warnings)
            except BuildMismatchError as exc:
                # The fit refuses this declaration; report it so a --dry-run
                # gate fails the same input.
                build_error = str(exc)
                warnings.append(build_error)
                check = {"declared": sumstats_build,
                         "recorded": record["genome_build"], "status": "mismatch"}
            identity = _identity_report(record, check)
        finally:
            if owned:
                cache.close()
    n_offered = None
    if reanchor_on_identifier:
        n_offered = len(ss)
        ss, qc_log["reanchor"] = _reanchor_for_fit(ss, cache_variants, None)
        if len(ss) == 0:
            return {"columns": mapping, "header": header, "missing": [],
                    "n_sumstats": n_raw, "n_after_qc": 0, "qc": qc_log,
                    "build_error": build_error, "reference_identity": identity,
                    "warnings": warnings + [
                        "re-anchoring dropped every GWAS row: none of their "
                        "identifiers is held exactly once by the LD cache"]}
    if subset_to_sumstats and not impute_missing:
        vids, variant_positions = _sumstats_variant_selectors(ss)
    else:
        vids = variant_positions = None
    if plink is None:
        meta = None
        variants = cache_variants
        full_variant_count = len(variants)
    else:
        meta = _load_genotype_metadata(
            plink, sample_path=sample_path, variant_ids=vids,
            variant_positions=variant_positions)
        variants = meta.variants
        full_variant_count = meta.n_total
    order_error = None
    try:
        _verify_genomic_order(
            variants.chrom, variants.pos, variants.id,
            label="LD-cache panel" if plink is None else "target panel")
    except ValueError as exc:
        # The fit refuses this panel; report it here so a --dry-run gate
        # fails the same input it would refuse to fit.
        order_error = str(exc)
        warnings.append(order_error)
    h = _harmonize_for_fit(ss, variants, messages=warnings)
    reference_variants = href = None
    if ld_prefix is not None:
        ref_meta = _load_genotype_metadata(
            ld_prefix, sample_path=ld_sample_path, variant_ids=vids,
            variant_positions=variant_positions)
        reference_variants = ref_meta.variants
        href = _harmonize_for_fit(ss, reference_variants, messages=warnings)
        shared, ref_pos = _reference_intersection(h, href, variants, reference_variants)
        qc_log["ld_reference_alignment"] = {
            "n_reference": ref_meta.n_total, "n_matched_reference": len(href),
            "n_shared": int(shared.sum()), "n_dropped": int((~shared).sum()),
            "n_recoded": int(np.count_nonzero(h.flipped[shared]
                                              != href.flipped[ref_pos])),
        }
    if cache_metadata is not None:
        if len(h):
            order, _ = _validated_cache_alignment(
                variants, h.var_index, cache_variants.id, cache_metadata,
                cache=cache)
            if order is not None:
                qc_log["n_drop_absent_ld_cache"] = len(h) - len(order)
                h = _subset_harmonized(h, order)
        # With zero matches there is no alignment left to validate; the
        # coverage diagnosis below reports the refusal a dry run exists for.
        qc_log["ld_cache_alignment"] = {
            "n_cache": len(cache_variants), "n_matched": len(h)}
    # The fit's denominator: the panel after the reference intersection or
    # cache alignment, not the harmonised target alone.
    n_eff_block["fitted"] = _n_eff_fitted_stats(
        h.n_eff if reference_variants is None else h.n_eff[shared])
    cache_output_error = None
    n_ld_build_variants = None
    if ld_out is not None and not dentist:
        from .ld import _validate_cache_output_ids
        try:
            if subset_to_sumstats:
                chosen = h.var_index if reference_variants is None else h.var_index[shared]
            else:
                chosen = (np.arange(len(variants)) if reference_variants is None else
                          _full_reference_matches(variants, reference_variants).src_index)
                # The fit drops repeated ID/coordinate keys in its full library.
                wide = _drop_duplicate_reference_keys(_ReferenceWideLD(None, chosen), variants)
                chosen = wide.target_index
                if ld_cache is None:
                    n_ld_build_variants = len(chosen)
            _validate_cache_output_ids(variants.id[chosen])
        except ValueError as exc:
            cache_output_error = str(exc)
            warnings.append(cache_output_error)
    # BGEN can match either its variant ID or its rsID. Check the rows
    # actually joined, since an unrelated shared ID proves nothing here.
    def matched_by_id():
        aliases = getattr(variants, "alternate_id", None)
        for src, row in zip(h.src_index, h.var_index):
            key = ss.id[src]
            if (key and key != "." and (key == variants.id[row]
                    or (aliases is not None and key == aliases[row]))):
                return True
        return False

    if len(h) and not matched_by_id():
        warnings.append("sumstats IDs did not match genotype IDs; matched by "
                        "position instead (check ID conventions / build)")
    if h.log["n_matched"] == 0:
        warnings.append("no variants matched after harmonisation — check build "
                        "/ allele coding")
    elif h.log["n_dropped_mismatch"] > 0.5 * h.log["n_sumstats"]:
        warnings.append("over half of variants dropped as allele-mismatched — "
                        "likely a build or strand problem")
    # A thin alignment still produces numbers, and they are the numbers most
    # likely to be believed, though they describe only the few variants the
    # rows populate. Diagnose it here with the same thresholds and
    # the same reason vocabulary bipred uses, so a CLI run and a SMARTpred run
    # reach the same verdict on the same input.
    if cache_variants is not None:
        h_cov = h if plink is None else _harmonize_for_fit(ss, cache_variants, messages=warnings)
        coverage = _intersected_reference_coverage(
            ss, cache_variants, h_cov, len(h), n_offered=n_offered)
    elif reference_variants is not None:
        coverage = _intersected_reference_coverage(
            ss, ref_meta.variants, href, len(ref_pos), n_reference=ref_meta.n_total)
    else:
        coverage = reference_coverage(ss, variants, h,
                                     n_reference=full_variant_count)
    alignment_error = None
    try:
        _check_alignment_severity(coverage, alignment_check, alignment_check_params)
    except ValueError as exc:
        if not str(exc).startswith("refusing to fit"):
            raise
        alignment_error = str(exc)
        warnings.append(alignment_error)
    message = _alignment_coverage_message(coverage)
    if message is not None:
        warnings.append(message)
    # Sample counts for the resource predictor (--dry-run --resources): the
    # metadata reads already carry them; scoring and fresh-LD plans scale with
    # them. 0/None when the run has no such file.
    n_samples = 0
    if plink is not None:
        _samples = getattr(meta, "samples", None)
        n_samples = len(_samples.fid) if _samples is not None else 0
    ld_source = ref_meta if ld_prefix is not None else meta
    return {"columns": mapping, "header": header, "missing": [],
            "n_sumstats": n_raw, "n_after_qc": len(ss), "qc": qc_log,
            "n_invalid_n_eff": n_invalid_n,
            "n_genotype_variants_read": len(variants),
            "n_ld_build_variants": n_ld_build_variants,
            "ld_bgen_read_peak_bytes": getattr(ld_source, "eager_dosage_peak_bytes", None),
            "n_ld_reference_variants_read": (
                len(reference_variants) if reference_variants is not None else None),
            "n_samples": n_samples,
            "n_reference_samples": (
                len(ref_meta.samples.fid) if ld_prefix is not None else None),
            "harmonize": h.log, "reference_coverage": coverage,
            "alignment_error": alignment_error,
            "genomic_order_error": order_error, "build_error": build_error,
            "cache_output_error": cache_output_error,
            "reference_identity": identity, "ld_cache_layout": cache_layout,
            "warnings": warnings}
