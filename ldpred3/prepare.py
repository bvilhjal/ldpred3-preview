"""Align one GWAS to an LDpred3 LD cache, sparsely, in the cache's index space.

The sampler wants cache-ordered standardized effects and contiguous ``0..m-1``
blocks. A :class:`PreparedTrait` instead stays sparse in the full cache's index
space -- ``indices`` maps each aligned element to its cache row -- so QC,
harmonization and the LD-consistency screen run once per trait and the result
can be cached, subset, or paired with another trait later without redoing any
of it. ``prepare_trait_sumstats`` does the alignment; ``screen_prepared_trait``
applies :func:`ldpred3.qc.ld_consistency_screen` to a prepared trait and
returns a smaller one.

This module came from bipred, where it prepared each of a pair's traits. It
never held two-trait logic -- pairing lives in :mod:`bipred.prepare` and calls
these functions once per trait -- and SMARTpred's univariate pipeline had to
import the two-trait package to prepare a single GWAS. The move puts one-trait
preparation with the one-trait tools it is built from.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import warnings

import numpy as np

from . import _progress
from .annotations import _ascii_rows, _DIGEST_CHUNK, ids_sha256 as variant_ids_sha256
from .genotype_model import VariantTable
from allelign.align import (reanchor_on_identifier as _allelign_reanchor,
                            count_positional_only_matches as
                            _count_positional_only_matches)
from .harmonize import (
    _reference_coverage,
    coverage_message,
    _norm_chrom,
    harmonize,
)
from .ld import PreparedLDCache, prepare_ld_cache
from .ldpred3 import standardize_betas
from .qc import qc_sumstats
from .scale import n_eff_case_control
from .sumstats import (read_sumstats, detect_columns, _n_eff_scalar_value,
                       _rescale_or_constant_n, _warn_n_eff_rescale,
                       _n_eff_offered_stats, _n_eff_report_block, _n_eff_fitted_stats,
                       _has_file_n_eff, _n_eff_source_columns,
                       _sample_size_columns)

__all__ = ["PreparedTrait", "prepare_trait_sumstats", "screen_prepared_trait",
           "VARIANT_IDENTITY_VERSION", "variant_ids_sha256",
           "variant_identity_sha256", "validate_prepared_trait"]

VARIANT_IDENTITY_VERSION = 1


@dataclass
class PreparedTrait:
    """One GWAS aligned sparsely to the full LD-cache index space.

    ``indices`` is strictly increasing and maps every aligned element of
    ``beta_hat``, ``n_eff``, ``z``, and ``eaf`` to the corresponding variant
    in the full cache. Only usable variants are stored; missing and QC-dropped
    variants are absent rather than represented as zeros or NaNs. ``n_cache``
    records the full reference length. ``cache_ids_sha256`` records the
    complete, ordered variant-ID vector; ``log["cache_variants_sha256"]`` also
    binds each row's chromosome, position, and ordered alleles. Screening and
    pairing require both bindings.

    The object owns no LD memory and its arrays can be serialized directly.
    Traits without the full variant binding must be reprepared with
    :func:`prepare_trait_sumstats` before screening or pairing.
    """

    indices: np.ndarray
    beta_hat: np.ndarray
    n_eff: np.ndarray
    z: np.ndarray
    eaf: np.ndarray
    n_cache: int
    log: dict = field(default_factory=dict)
    cache_ids_sha256: str = ""

    def __len__(self):
        return len(self.indices)


def _decimal_rows(column):
    """Right-aligned decimal ASCII bytes and lengths for an integer chunk."""
    negative = column < 0
    magnitudes = column.astype(np.uint64)
    # Unsigned negation also handles the magnitude of the minimum int64.
    np.negative(magnitudes, out=magnitudes, where=negative)
    width = len(str(int(magnitudes.max()))) + int(negative.any())
    rows = np.empty((len(column), width), dtype=np.uint8)
    lengths = np.ones(len(column), dtype=np.intp)
    digits = np.empty_like(magnitudes)
    for j in range(width - 1, -1, -1):
        np.divmod(magnitudes, 10, out=(magnitudes, digits))
        rows[:, j] = digits + ord("0")
        lengths += magnitudes != 0
    lengths += negative
    rows[negative, width - lengths[negative]] = ord("-")
    return rows, lengths


def variant_identity_sha256(variants):
    """Version-1 identity of ordered IDs, loci and counted-allele orientation.

    ``variants`` exposes one-dimensional, equally sized ``id``, ``chrom``,
    ``pos``, ``a1`` and ``a2`` columns, as a :class:`VariantTable` does. The
    digest domain is ``ldpred3.variant-identity.v1`` followed by a NUL byte.
    Each column length and UTF-8 string length is an unsigned eight-byte
    little-endian prefix.
    Length prefixes distinguish fields even when an ID contains a separator.
    LD values and reference AF are outside this identity: it describes the
    rows the effects refer to, not a certificate for the LD operator.
    """
    import hashlib
    digest = hashlib.sha256(b"ldpred3.variant-identity.v1\0")
    n = None
    for name in ("id", "chrom", "pos", "a1", "a2"):
        column = np.asarray(getattr(variants, name))
        if column.ndim != 1 or (n is not None and len(column) != n):
            raise ValueError("variant identity columns must be aligned vectors")
        n = len(column)
        digest.update(n.to_bytes(8, "little"))
        kind = column.dtype.kind
        for lo in range(0, column.size, _DIGEST_CHUNK):
            piece = column[lo:lo + _DIGEST_CHUNK]
            packed = _decimal_rows(piece) if kind in "iu" else _ascii_rows(piece)
            if packed is not None:
                rows, lengths = packed
                width = rows.shape[1]
                out = np.empty((len(piece), 8 + width), dtype=np.uint8)
                out[:, :8] = lengths.astype("<u8").view(np.uint8).reshape(len(piece), 8)
                out[:, 8:] = rows
                keep = np.ones(out.shape, dtype=bool)
                # Decimal conversion writes from the units digit backwards.
                columns = np.arange(width)
                if kind in "iu":
                    keep[:, 8:] = columns >= width - lengths[:, None]
                else:
                    keep[:, 8:] = columns < lengths[:, None]
                digest.update(out[keep])
                continue
            if kind == "U":
                values = piece.tolist()
            else:
                values = piece
            parts = []
            append = parts.append
            for value in values:
                encoded = (value if kind == "U" else str(value)).encode("utf-8")
                append(len(encoded).to_bytes(8, "little"))
                append(encoded)
            digest.update(b"".join(parts))
    return digest.hexdigest()


# Older siblings import these names; both paths use the public implementation.
_cache_ids_sha256 = variant_ids_sha256
_cache_variants_sha256 = variant_identity_sha256


def _cache_variants(ids, meta):
    counted = meta.get("counted_allele")
    other = meta.get("other_allele")
    chrom = meta.get("chrom")
    pos = meta.get("pos")
    if counted is None or other is None or chrom is None or pos is None:
        raise ValueError(
            "ld_cache lacks allele/coordinate provenance; rebuild it with "
            "the current ldpred3 via ld_out= (CLI --ld-out)")
    ids = np.asarray(ids)
    return VariantTable(
        chrom=np.asarray(chrom), id=ids, cm=np.zeros(len(ids)),
        pos=np.asarray(pos), a1=np.asarray(counted), a2=np.asarray(other)).freeze()


def _open_cache(ld_cache):
    """Return ``(PreparedLDCache, owned_here)`` after the usual validation."""
    if isinstance(ld_cache, PreparedLDCache):
        if ld_cache.closed:
            raise ValueError("prepared LD cache is closed")
        return ld_cache, False
    return prepare_ld_cache(ld_cache), True


#: Attribute the memoised harmonization index is cached under, on the
#: ``PreparedLDCache`` object itself. Named rather than written as a literal
#: at each site: it used to be spelled ``_bipred_variant_table`` in bipred and
#: a consumer released it by that literal string, so renaming the attribute
#: here silently turned that release into a no-op and left the table -- about
#: half a gigabyte on a 1.4M-variant reference -- alive for the whole fit.
_VARIANT_TABLE_ATTR = "_prepared_variant_table"


def _release_cache_variant_table(cache):
    """Drop the memoised harmonization index, if one was built.

    Returns whether anything was freed.
    """
    if not hasattr(cache, _VARIANT_TABLE_ATTR):
        return False
    delattr(cache, _VARIANT_TABLE_ATTR)
    return True


def _cache_variant_table(cache):
    """Build the harmonization index once per reusable prepared cache."""
    variants = getattr(cache, _VARIANT_TABLE_ATTR, None)
    if variants is None:
        variants = _cache_variants(cache.variant_ids, cache.metadata)
        # PreparedLDCache is a mutable read-only-lifetime handle. Publishing a
        # duplicate build from concurrent callers is harmless; harmonize has
        # the same benign race for its own indices.
        setattr(cache, _VARIANT_TABLE_ATTR, variants)
    return variants


def _resolve_n_eff(n_eff, n_cases, n_controls, label):
    has_counts = n_cases is not None or n_controls is not None
    if has_counts:
        if n_cases is None or n_controls is None:
            raise ValueError(f"{label}: n_cases and n_controls must be given "
                             "together")
        if n_eff is not None:
            raise ValueError(
                f"{label}: pass either a scalar n_eff or n_cases/n_controls, "
                "not both")
        return n_eff_case_control(float(n_cases), float(n_controls))
    return n_eff



def _reanchor_on_identifier(sumstats, variants, *, label,
                            warning_stacklevel, return_keep=False):
    """Re-stamp each row with the one reference locus of its identifier.

    Not a chain-file liftover. Identifiers the reference lacks, holds at
    several loci, or that are missing are dropped. Returns ``(anchored, log)``,
    plus the kept-row mask when ``return_keep=True``.
    """
    return _allelign_reanchor(
        sumstats, variants, label=label, return_keep=return_keep,
        warning_stacklevel=warning_stacklevel + 1)


def _qc_rows_dropped(qc_log):
    """Rows removed by ``qc_sumstats`` before alignment, from its own counts."""
    if not isinstance(qc_log, dict):
        return 0
    try:
        return max(int(qc_log["n_input"]) - int(qc_log["n_kept"]), 0)
    except (KeyError, TypeError, ValueError):
        return 0


def _reference_overlap(sumstats, variants, harmonized, n_matched, *, label,
                       warning_stacklevel, reanchor_log=None,
                       n_invalid=0, qc_log=None):
    """Report coverage after preparation's re-anchoring and row filters."""
    n_rows = len(sumstats.id)
    reanchor_in = 0
    if isinstance(reanchor_log, dict) and reanchor_log.get("applied"):
        try:
            reanchor_in = int(reanchor_log.get("n_rows") or 0)
        except (TypeError, ValueError):
            pass
    qc_dropped = _qc_rows_dropped(qc_log)
    overlap = _reference_coverage(
        sumstats, variants, harmonized, n_matched=n_matched,
        n_offered=reanchor_in if reanchor_in > 0 else n_rows,
        n_invalid=n_invalid, n_qc_dropped=qc_dropped)
    if n_rows == 0 and reanchor_in > 0:
        overlap.update(
            reason="reanchor_dropped_all", diagnosed=True,
            n_dropped_absent_identifier=int(
                reanchor_log.get("n_dropped_absent_identifier") or 0),
            n_dropped_ambiguous_locus=int(
                reanchor_log.get("n_dropped_ambiguous_locus") or 0))
    message = coverage_message(
        overlap, label=label, n_invalid=n_invalid,
        n_harmonized=len(harmonized), n_qc_dropped=qc_dropped)
    if message is not None:
        warnings.warn(message, RuntimeWarning, stacklevel=warning_stacklevel)
    # Keep PreparedTrait's report schema, which does not store the shared
    # formatter's classification flag.
    overlap.pop("severe", None)
    return overlap


def _object_rows(column, index):
    """``np.asarray(column, dtype=object)[index]`` as a list, cheaply.

    An array is indexed before the object conversion, so a large reference
    converts only its matched rows; the elements are the same either way.
    Anything else goes through ``asarray(dtype=object)`` first, which keeps a
    list's own elements instead of letting NumPy infer (and coerce) a dtype.
    """
    if isinstance(column, np.ndarray):
        return column[index].astype(object).tolist()
    return np.asarray(column, dtype=object)[index].tolist()


#: Normalised chromosome labels that mean "unknown", not another chromosome:
#: blanks, missing-value tokens and PLINK's 0.
_UNKNOWN_CHROM = frozenset(("", "0", ".", "-", "NA", "N/A", "NAN", "NONE", "NULL"))


def _locus_mismatch(sumstats, variants, harmonized):
    """Rows whose rsID matched a reference variant at a different chrom/pos.

    ``harmonize`` rejects a unique rsID at the wrong locus only when both sides
    carry full coordinates. Here each coordinate is compared where both sides
    know it: a row without a position is still checked by chromosome, and a
    row with an unknown chromosome label (blank, ``NA``) by position.
    After liftover, incomplete reference coordinates remain conservative: the
    original position is checked because the lifted position is not exposed.
    """
    src_pos = np.asarray(sumstats.pos, dtype=np.int64)[harmonized.src_index]
    tgt_pos = np.asarray(variants.pos, dtype=np.int64)[harmonized.var_index]
    comparable = (src_pos > 0) & (tgt_pos > 0)
    src_chrom = _object_rows(sumstats.chrom, harmonized.src_index)
    tgt_chrom = _object_rows(variants.chrom, harmonized.var_index)
    # Normalise each distinct label once per side rather than twice per
    # matched row: a GWAS and a reference each carry a few dozen labels over
    # up to millions of matches. The maps stay per side so a label equal
    # across the two but spelled differently (``1`` vs ``1.0``) is still
    # normalised from its own text.
    src_norm = {raw: _norm_chrom(raw) for raw in set(src_chrom)}
    tgt_norm = {raw: _norm_chrom(raw) for raw in set(tgt_chrom)}
    # One integer code per normalised label; an unknown label (-1) never
    # disagrees with a known one.
    codes = {label: code for code, label in enumerate(
        sorted(set(src_norm.values()) | set(tgt_norm.values()))) if label not in _UNKNOWN_CHROM}
    src_code = {raw: codes.get(label, -1) for raw, label in src_norm.items()}
    tgt_code = {raw: codes.get(label, -1) for raw, label in tgt_norm.items()}
    src_codes = np.fromiter(map(src_code.__getitem__, src_chrom),
                            dtype=np.int64, count=len(harmonized))
    tgt_codes = np.fromiter(map(tgt_code.__getitem__, tgt_chrom),
                            dtype=np.int64, count=len(harmonized))
    known = (src_codes >= 0) & (tgt_codes >= 0)
    mismatch = (comparable & (src_pos != tgt_pos)) | (known & (src_codes != tgt_codes))
    if (harmonized.log.get("liftover") or {}).get("applied"):
        # A successful liftover changes source coordinates. With complete
        # coordinates on both sides, harmonize has already checked the lifted
        # locus; comparing it to the original build would discard the match.
        # Keep the extra check for incomplete coordinates on either side.
        mismatch &= ~(known & comparable)
    return mismatch


#: ``prepare_trait_sumstats`` policies for a scalar n_eff meeting a
#: per-variant N column: ``"rescale"`` anchors the column's median at the
#: scalar (downward only); ``"force"`` flattens every variant to the
#: scalar, the deliberate override for a distrusted column.
N_EFF_MODES = ("rescale", "force")


def _align_one(path, variants, *, n_eff, qc, qc_params, columns, label,
               reanchor_on_identifier=False, n_eff_mode="rescale"):
    try:
        columns = {} if columns is None else dict(columns)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: columns must be a field-to-column mapping") \
            from None
    column_log = dict(columns)
    columns = _sample_size_columns(columns, f"{label}: columns")
    column_n = columns.pop("n_eff", None)
    if isinstance(n_eff, str) and column_n is not None:
        # Two column bindings: a string n_eff selects one column,
        # columns["n_eff"] another -- that is an error. A *scalar* n_eff
        # does not conflict: the column supplies the pattern, the scalar its
        # median anchor.
        raise ValueError(
            f"{label}: n_eff names a column and columns['n_eff'] names "
            "another; pass one or the other")
    scalar_n = _n_eff_scalar_value(n_eff)  # None for None/str; else validated
    column_binding = column_n if column_n is not None else (
        n_eff if isinstance(n_eff, str) else None)
    detect = dict(columns)
    if column_binding is not None:
        detect["n_eff"] = column_binding
    _, mapping = detect_columns(path, **detect)
    has_file_n = _has_file_n_eff(mapping)
    rescale_target = None
    force_flatten = False
    if scalar_n is not None and n_eff_mode != "force":
        if has_file_n:
            # Direct N or counts supply the per-variant pattern and are read
            # without the scalar; the scalar anchors its median post-read.
            rescale_target = scalar_n
            read_n = column_binding
        else:
            read_n = scalar_n
    elif scalar_n is not None:
        # "force" still reads the offered N when there is a source -- the
        # report block shows what the file carried -- then flattens every
        # variant to the scalar below.
        read_n = column_binding if has_file_n else scalar_n
        force_flatten = has_file_n
    else:
        read_n = column_binding
    ss = read_sumstats(path, n_eff=read_n, **columns)
    n_columns = _n_eff_source_columns(ss, mapping)
    offered = _n_eff_offered_stats(
        ss.n_eff if n_columns else None, len(ss))
    rescale_record = None
    if rescale_target is not None:
        # Before QC so the filters and harmonisation see the rescaled N; a
        # column with no usable values falls back to the constant inside
        # the helper.
        rescale_record = _rescale_or_constant_n(ss, rescale_target)
        _warn_n_eff_rescale(rescale_record, stacklevel=4)
    elif scalar_n is not None and n_eff_mode == "force":
        if force_flatten:
            ss.n_eff = np.full(len(ss), scalar_n, dtype=float)
        rescale_record = {
            "method": "constant scalar (n_eff_mode='force')",
            "source_median": None,
            "target_effective_n": scalar_n,
            "factor": 1.0,
            "applied": True,
            "upward_scaling_refused": False,
            "n_usable": 0,
        }
    qc_log = {}
    effective_qc = {}
    if qc:
        try:
            effective_qc = {} if qc_params is None else dict(qc_params)
        except (TypeError, ValueError):
            raise ValueError("qc_params must be a mapping") from None
        keep, qc_log = qc_sumstats(ss, **effective_qc)
        ss = ss.subset(keep)
    elif ss.parse_log is not None:
        qc_log["sumstats_parse"] = dict(ss.parse_log)
    if rescale_record is not None:
        qc_log["n_eff_rescale"] = rescale_record
    reanchor_log = {"applied": False}
    if reanchor_on_identifier:
        ss, reanchor_log = _reanchor_on_identifier(
            ss, variants, label=label, warning_stacklevel=4)
    h = harmonize(ss, variants, drop_ambiguous=True)
    n_positional_only = _count_positional_only_matches(ss, variants, h)
    if n_positional_only:
        warnings.warn(
            f"{label}: {n_positional_only:,} matched row(s) carry an "
            "identifier the LD reference does not hold and were aligned on "
            "position alone, so each was bound to whatever reference variant "
            "sits at that coordinate with a compatible allele pair -- possibly "
            "a different variant than the identifier names. Check the "
            "identifier column and the genome build of both sides, or pass "
            "reanchor_on_identifier=True to anchor on identifier instead "
            "(which drops such rows rather than matching them positionally).",
            RuntimeWarning, stacklevel=3)
    beta = np.asarray(h.beta, dtype=float)
    se = np.asarray(h.se, dtype=float)
    n_vec = np.asarray(h.n_eff, dtype=float)
    eaf = np.full(len(h), np.nan)
    if len(h):
        src = ss.eaf[h.src_index] if h.src_index is not None else None
        if src is not None:
            eaf = np.where(h.flipped, 1.0 - src, src)
    ok = (np.isfinite(beta) & np.isfinite(se) & np.isfinite(n_vec)
          & (se > 0) & (n_vec > 0))
    n_invalid = int((~ok).sum()) if len(h) else 0
    n_locus_mismatch = 0
    if len(h) and h.src_index is not None:
        mismatch = _locus_mismatch(ss, variants, h)
        n_locus_mismatch = int(np.count_nonzero(mismatch & ok))
        ok = ok & ~mismatch
        if n_locus_mismatch:
            warnings.warn(
                f"{label}: dropped {n_locus_mismatch} rsID match(es) whose "
                "chrom/pos disagree with the LD reference (possible mixed "
                "genome build).",
                RuntimeWarning, stacklevel=3)
    overlap = _reference_overlap(
        ss, variants, h, int(ok.sum()), label=label, warning_stacklevel=3,
        reanchor_log=reanchor_log, n_invalid=n_invalid, qc_log=qc_log)
    indices = np.asarray(h.var_index, dtype=np.int64)[ok]
    # Keep this boundary correct even if an interoperability backend returns
    # matches in source-file order. Cache-order sorting makes later sparse
    # intersections deterministic; ``harmonize`` already guarantees unique
    # target indices, and pairing validates that invariant again.
    order = np.argsort(indices, kind="stable")
    indices = indices[order]
    std = np.empty(int(ok.sum()), dtype=float)
    if ok.any():
        std[:] = standardize_betas(beta[ok], se[ok], n_vec[ok])[0][order]
    # The fitted summary is the N vector the prepared trait carries:
    # post-transform, post-QC, harmonised, validity- and locus-filtered.
    qc_log["n_eff"] = _n_eff_report_block(
        file_column=n_columns.get("n_eff"), file_columns=n_columns, offered=offered,
        supplied_scalar=scalar_n, transform=rescale_record,
        impute_n=qc_log.get("impute_n"), fitted_n=n_vec[ok])
    return PreparedTrait(
        indices=np.ascontiguousarray(indices),
        beta_hat=np.ascontiguousarray(std),
        n_eff=np.ascontiguousarray(n_vec[ok][order]),
        z=np.ascontiguousarray((beta[ok] / se[ok])[order]),
        eaf=np.ascontiguousarray(np.asarray(eaf, dtype=float)[ok][order]),
        n_cache=int(len(variants.id)),
        log={
            "label": label, "columns": column_log, "qc_enabled": bool(qc),
            "qc_params": effective_qc, "qc": qc_log,
            "harmonize": dict(h.log),
            "n_harmonized": int(len(h)),
            "n_invalid": n_invalid,
            "n_positional_only": n_positional_only,
            "locus_check": "per_coordinate",
            "n_locus_mismatch": n_locus_mismatch,
            "n_matched": int(ok.sum()),
            "reference_overlap": overlap,
            "reanchor": reanchor_log,
            "cache_variants_sha256": _cache_variants_sha256(variants),
        },
        cache_ids_sha256=_cache_ids_sha256(variants.id),
    )


def _trait_label(trait, fallback):
    if isinstance(trait.log, dict):
        label = trait.log.get("label")
        if isinstance(label, str) and label:
            return label
    return fallback


def _require_usable(trait, fallback):
    if len(trait) == 0:
        message = (
            f"{_trait_label(trait, fallback)}: all GWAS variants were removed "
            "by sumstats QC or harmonization against the LD reference (no "
            "usable variant remains)")
        overlap = trait.log.get("reference_overlap") \
            if isinstance(trait.log, dict) else None
        reason = overlap.get("reason") if isinstance(overlap, dict) else None
        if reason == "build_mismatch":
            message += (
                f"; {overlap['n_unmatched_id_elsewhere']:,} rows carry an "
                "identifier the reference holds at different coordinates, so "
                "check the genome build of both sides before anything else")
        elif reason == "reanchor_dropped_all":
            message += (
                "; identifier re-anchoring dropped every row against the LD "
                f"reference ({overlap.get('n_dropped_absent_identifier', 0):,} "
                "identifiers absent from it). The reference was consulted; "
                "QC is not why nothing remains")
        elif reason == "no_rows_offered":
            message += (
                "; summary-statistics QC removed every row before alignment, "
                "so the reference was never consulted -- check the QC "
                "filters against the file's columns (a missing or unparsed "
                "sample-size, frequency, or standard-error column removes "
                "every row)")
        elif reason == "absent_identifiers":
            message += (
                f"; {overlap.get('n_unmatched_id_absent', 0):,} rows carry an "
                "identifier the reference does not hold, so the variant sets "
                "differ (check the build, the ancestry panel, and the "
                "identifier column)")
        elif reason == "rows_rejected_at_matched_locus":
            message += (
                f"; the {overlap.get('n_unmatched_rows', 0):,} unmatched rows "
                "are mostly at loci the reference does hold, so read the "
                "harmonize allele, strand, duplicate, and non-finite counts "
                "in the log")
        raise ValueError(message)


def _prepare_trait(cache, sumstats, *, n_eff, qc, qc_params, columns, label,
                   require_usable=True, reanchor_on_identifier=False,
                   n_eff_mode="rescale"):
    trait = _align_one(
        sumstats, _cache_variant_table(cache), n_eff=n_eff, qc=qc,
        qc_params=qc_params, columns=columns, label=label,
        reanchor_on_identifier=reanchor_on_identifier,
        n_eff_mode=n_eff_mode)
    if require_usable:
        _require_usable(trait, label)
    return trait


def prepare_trait_sumstats(
        ld_cache, sumstats, *, n_eff=None, n_cases=None, n_controls=None,
        columns=None, qc=True, qc_params=None, label="trait", progress=None,
        reanchor_on_identifier=False, n_eff_mode="rescale"):
    """QC, harmonize, and standardize one GWAS against a full LD cache.

    The returned :class:`PreparedTrait` stores only usable variants, with
    strictly increasing ``indices`` into the full cache. It can therefore be
    serialized once and paired repeatedly with other traits through
    :func:`bipred.prepare.pair_prepared_traits`; LD blocks are deliberately not retained.
    Use :func:`screen_prepared_trait` to apply the LD-consistency diagnostic
    to this trait's own principal reference panel before pairing.

    An rsID match must agree on each coordinate known on both sides.
    A different chromosome drops the row even when the position is missing.
    Chromosomes ``1`` and ``chr1`` agree. An unknown chromosome (blank, ``NA``
    or ``0``) leaves the position check in force. The trait log counts extra
    exclusions after harmonisation under ``n_locus_mismatch``.

    Pass either scalar ``n_eff`` or ``n_cases`` and ``n_controls`` (the two
    are combined into a single effective-N scalar). When a per-variant N
    column is also present -- detected or named via ``columns["n_eff"]`` --
    the scalar anchors that column's median, rescaling it *downward only*
    so the column's relative pattern is preserved; the transform is
    recorded under ``qc_log["n_eff_rescale"]`` and an upward rescale is
    refused with a warning. With no usable per-variant N the scalar applies
    as a constant. The composed ``qc_log["n_eff"]`` block reports what the
    file offered, the supplied scalar, the transform record and the fitted
    N distribution. ``n_eff_mode="force"`` flattens every variant to the
    scalar, for a deliberately distrusted column. ``columns`` maps
    canonical LDpred3 fields to file columns, and ``qc_params`` is passed to
    :func:`ldpred3.qc.qc_sumstats`. A path-loaded cache is closed before
    return. A caller-supplied :class:`ldpred3.interop.PreparedLDCache`
    remains caller-owned and reuses its cached harmonization index across
    traits.

    ``progress``, when given, receives two step events: loading the LD
    reference, then reading/QC/harmonizing/standardizing the trait.

    ``reanchor_on_identifier`` repairs a genome-build mismatch by taking each
    row's coordinates from the reference entry that carries its identifier;
    see :func:`_reanchor_on_identifier` for what it drops and why. It is off
    by default: a build mismatch should be seen, not absorbed. The log records
    the overlap fractions under ``reference_overlap`` either way.
    """
    if n_eff_mode not in N_EFF_MODES:
        raise ValueError(
            f"n_eff_mode must be one of {N_EFF_MODES}, not {n_eff_mode!r}")
    resolved_n = _resolve_n_eff(n_eff, n_cases, n_controls, label)
    _progress.validate(progress)
    _progress.report(progress, "load LD reference", 0, 2, unit="step")
    cache, owned = _open_cache(ld_cache)
    try:
        _progress.report(
            progress, f"read, QC, harmonize, and standardize {label}", 1, 2,
            unit="step")
        return _prepare_trait(
            cache, sumstats, n_eff=resolved_n, qc=qc, qc_params=qc_params,
            columns=columns, label=label,
            reanchor_on_identifier=reanchor_on_identifier,
            n_eff_mode=n_eff_mode)
    finally:
        if owned:
            cache.close()


def validate_prepared_trait(trait, n_cache, *, expected_ids_sha256,
                            expected_variants_sha256, label="trait"):
    """Validate a sparse trait against trusted identities of its full cache.

    Returns ``(indices, arrays, label)``. ``indices`` is int64 and ``arrays``
    maps ``beta_hat``, ``n_eff``, ``z`` and ``eaf`` to float64 array views or
    normalized copies. No input is mutated, LD is not loaded, and the
    expected digests must come from the reference rather than the trait.
    Empty traits are structurally valid; fit/screen callers set their own
    minimum count. Legacy traits without either recorded binding must be
    reprepared or explicitly attested by the caller before validation.
    """
    fallback = label
    if not isinstance(trait, PreparedTrait):
        raise TypeError(f"{fallback} must be a PreparedTrait")
    label = _trait_label(trait, fallback)
    if (isinstance(trait.n_cache, (bool, np.bool_))
            or not isinstance(trait.n_cache, (int, np.integer))):
        raise ValueError(f"{label}: n_cache must be an integer")
    if int(trait.n_cache) != n_cache:
        raise ValueError(
            f"{label}: prepared against {int(trait.n_cache):,} cache variants, "
            f"but this LD cache has {n_cache:,}")
    # Equal length is not identity: the digest binds the trait to this
    # cache's ordered variant IDs, so a different reference of the same size
    # cannot silently supply the LD its indices are read against.
    digest = getattr(trait, "cache_ids_sha256", "")
    if not isinstance(digest, str) or not digest:
        raise ValueError(
            f"{label}: cache_ids_sha256 is missing or empty, so the trait "
            "cannot be verified against this LD cache; reprepare it with "
            "prepare_trait_sumstats")
    if digest != expected_ids_sha256:
        raise ValueError(
            f"{label}: prepared against a different LD cache variant set "
            f"(cache_ids_sha256 {digest[:12]}..., this cache "
            f"{expected_ids_sha256[:12]}...); reprepare it against this cache")
    # IDs can be shared across genome builds and opposite counted alleles.
    # A legacy ID-only binding cannot establish the sign or locus of an effect.
    variant_digest = (trait.log.get("cache_variants_sha256")
                      if isinstance(trait.log, dict) else None)
    if not isinstance(variant_digest, str) or not variant_digest:
        raise ValueError(
            f"{label}: cache_variants_sha256 is missing or empty, so the "
            "trait's allele/coordinate binding cannot be verified; reprepare "
            "it with prepare_trait_sumstats")
    if variant_digest != expected_variants_sha256:
        raise ValueError(
            f"{label}: prepared against a different LD cache variant identity "
            "(ordered IDs, coordinates, or alleles differ); reprepare it "
            "against this cache")
    indices = np.asarray(trait.indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) \
            or np.issubdtype(indices.dtype, np.bool_):
        raise ValueError(f"{label}: indices must be a one-dimensional integer array")
    if len(indices) and (np.any(indices < 0) or np.any(indices >= n_cache)):
        raise ValueError(f"{label}: indices must lie in [0, {n_cache})")
    indices = indices.astype(np.int64, copy=False)
    if len(indices) > 1 and np.any(np.diff(indices) <= 0):
        raise ValueError(
            f"{label}: indices must be strictly increasing and unique")

    arrays = {}
    for name in ("beta_hat", "n_eff", "z", "eaf"):
        try:
            values = np.asarray(getattr(trait, name), dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{label}: {name} must be a numeric vector") \
                from None
        if values.ndim != 1 or len(values) != len(indices):
            raise ValueError(
                f"{label}: {name} must be one-dimensional and aligned with "
                "indices")
        arrays[name] = values
    if not np.all(np.isfinite(arrays["beta_hat"])):
        raise ValueError(f"{label}: beta_hat must be finite")
    if np.any(np.abs(arrays["beta_hat"]) >= 1.0):
        raise ValueError(
            f"{label}: beta_hat must satisfy |beta_hat| < 1 "
            "(ldpred3.standardize_betas returns values in (-1, 1); raw "
            "z-scores are not standardized effects)")
    if (not np.all(np.isfinite(arrays["n_eff"]))
            or np.any(arrays["n_eff"] <= 0)):
        raise ValueError(f"{label}: n_eff must be finite and positive")
    if not np.all(np.isfinite(arrays["z"])):
        raise ValueError(f"{label}: z must be finite")
    eaf = arrays["eaf"]
    if np.any(np.isinf(eaf)):
        raise ValueError(f"{label}: eaf must be finite or NaN")
    finite_eaf = np.isfinite(eaf)
    if np.any((eaf[finite_eaf] < 0) | (eaf[finite_eaf] > 1)):
        raise ValueError(f"{label}: finite eaf values must lie in [0, 1]")
    return indices, arrays, label


def _validated_trait(trait, n_cache, fallback, *, expected_ids_sha256,
                     expected_variants_sha256):
    """Compatibility wrapper for siblings using the former private name."""
    return validate_prepared_trait(
        trait, n_cache, label=fallback, expected_ids_sha256=expected_ids_sha256,
        expected_variants_sha256=expected_variants_sha256)


def screen_prepared_trait(
        ld_cache, trait, *, rounds=4, window=1000, threshold=29.72,
        eigenvalue_floor=1e-3, seed=0, ncores=1, verbose=False,
        progress=None):
    """Screen one prepared GWAS against its exact principal LD panel.

    The sparse trait is validated against ``ld_cache`` and its cache indices
    select the corresponding rows inside each source block. The complete
    principal panel is never materialized: the diagnostic forms only its
    window-sized submatrices. It receives the raw, harmonized GWAS z vector—not
    standardized ``beta_hat``—and the returned :class:`PreparedTrait` contains
    only retained rows. The input is never mutated and the returned object owns
    no LD memory.

    ``rounds``, ``window``, ``threshold``, ``eigenvalue_floor``, ``seed``,
    ``ncores``, and ``verbose`` are forwarded to
    :func:`ldpred3.qc.ld_consistency_screen`. ``progress`` receives that
    function's per-block events, labelled with the trait's recorded label. A
    path-loaded ordinary or memory-mapped cache is closed before return.
    Fewer than two retained variants is an error because no bivariate panel
    can subsequently be formed.
    """
    from .qc import _ld_consistency_screen_selected

    _progress.validate(progress)
    cache, owned = _open_cache(ld_cache)
    try:
        n_cache = int(len(cache.variant_ids))
        indices, arrays, label = _validated_trait(
            trait, n_cache, "trait",
            expected_ids_sha256=_cache_ids_sha256(cache.variant_ids),
            expected_variants_sha256=_cache_variants_sha256(
                _cache_variant_table(cache)))
        n_input = int(len(indices))
        if n_input < 2:
            raise ValueError(
                f"{label}: LD-consistency screening needs at least two "
                "variants")

        options = {
            "rounds": rounds, "window": window, "threshold": threshold,
            "eigenvalue_floor": eigenvalue_floor, "seed": seed,
            "ncores": ncores, "verbose": verbose,
        }
        stats = {}
        keep = np.asarray(_ld_consistency_screen_selected(
            cache.blocks, indices, arrays["z"], **options, progress=progress,
            progress_label=f"LD consistency screen, {label}",
            stats_out=stats))
        if keep.dtype != np.bool_ or keep.shape != (n_input,):
            raise ValueError(
                f"{label}: LD-consistency screen returned an invalid mask")
        n_kept = int(keep.sum())
        if n_kept < 2:
            raise ValueError(
                f"{label}: LD-consistency screening left fewer than two "
                "variants")

        log = deepcopy(trait.log) if isinstance(trait.log, dict) else {}
        n_eff = np.ascontiguousarray(arrays["n_eff"][keep])
        qc = log.get("qc")
        report = qc.get("n_eff") if isinstance(qc, dict) else None
        if isinstance(report, dict) and "fitted" in report and n_kept < n_input:
            report["fitted"] = _n_eff_fitted_stats(n_eff)
        log["screen"] = True
        log["ld_consistency_screen"] = {
            "n_input": n_input,
            "n_tested": int(stats.get("n_tested", n_input)),
            "n_untested": int(stats.get("n_untested", 0)),
            "n_kept": n_kept,
            "n_dropped": n_input - n_kept,
            "parameters": dict(options),
        }
        return PreparedTrait(
            indices=np.ascontiguousarray(indices[keep], dtype=np.int64),
            beta_hat=np.ascontiguousarray(arrays["beta_hat"][keep]),
            n_eff=n_eff,
            z=np.ascontiguousarray(arrays["z"][keep]),
            eaf=np.ascontiguousarray(arrays["eaf"][keep]),
            n_cache=n_cache, log=log,
            cache_ids_sha256=getattr(trait, "cache_ids_sha256", ""))
    finally:
        # The selected-row screen is synchronous: every worker and source view
        # has gone out of scope before an mmap owner is released here.
        if owned:
            cache.close()
