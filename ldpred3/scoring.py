"""Apply fitted effects or saved weights to streamed PLINK/BGEN targets."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import shutil
import tempfile
import warnings

import numpy as np

from ._common import _integer_at_least
from ._numba import HAVE_NUMBA
from .bgen_io import iter_bgen_dosage, read_bgen
from .genotype_io import read_bed, read_bed_packed, strip_ext
from allelign import (diagnose_match, harmonize_weights,
                      normalize_chrom as _norm_chrom)
from .prs import (score_and_stats, prs_score_accumulate,
                  _score_int8_variant_major,
                  _score_packed_variant_major, _score_and_stats_packed_variant_major,
                  _standardize_packed_variant_major)
from .target import _read_plink_metadata, _sumstats_variant_selectors
from .weights import read_weights

__all__ = ["ScoreResult", "score_from_weights"]


@dataclass
class ScoreResult:
    """Output of :func:`score_from_weights`."""

    scores: np.ndarray
    sample_fid: np.ndarray
    sample_iid: np.ndarray
    n_weights: int
    n_matched: int
    weight_mass_matched: float = 1.0
    """Share of the weights' squared mass that matched the target.

    ``sum(w_matched^2) / sum(w^2)``. It is the linkage-equilibrium reading of
    retained score variance (``sum(w^2)`` in place of ``w' R w``), which is why
    it needs no LD. It is usually more informative than the matched count when
    weights are heterogeneous, but it is not a calibrated estimate of relative
    r² loss.
    """

    def standardize(self, *, ref_mean=None, ref_sd=None):
        """Put the PRS on an interpretable scale: ``(z, percentile)``.

        Thin bridge to :func:`ldpred3.scale.standardize_prs`.
        """
        from .scale import standardize_prs
        return standardize_prs(self.scores, ref_mean=ref_mean, ref_sd=ref_sd)

    def __repr__(self):
        return (f"ScoreResult(n_samples={len(self.scores)}, "
                f"n_matched={self.n_matched}/{self.n_weights}, "
                f"weight_mass_matched={self.weight_mass_matched:.4f})")


def _scoring_ncores(ncores):
    """Scoring threads from the fit's worker budget, 1 when unusable: threads
    cannot change a score, so a value the fit tolerated must not fail here."""
    if (isinstance(ncores, (int, np.integer))
            and not isinstance(ncores, (bool, np.bool_)) and ncores >= 1):
        return int(ncores)
    return 1


def _score_plink_streamed(prefix, n_samples, n_total, var_index, beta,
                          *, mean=None, sd=None, chunk=1000,
                          male=None, x_nonpar=None, ncores=1):
    """PRS over seek-read variant chunks of a ``.bed``, in-cohort or frozen.

    Peak memory is O(n_samples · chunk). ``male`` (per sample) and ``x_nonpar``
    (per matched variant) implement ``male_x_coding="01"``: male 1s on
    non-pseudoautosomal chrX are doubled before standardisation, touching 1s
    only (never 0, 2 or the -1 missing code). ``ncores`` shards samples over
    Numba threads; each sample still sums its variants in order, so scores do
    not depend on it.
    """
    bed = strip_ext(prefix) + ".bed"
    var_index = np.asarray(var_index, dtype=np.int64)
    if (male is None) != (x_nonpar is None):
        raise ValueError("male and x_nonpar must be given together")
    if male is not None:
        male = np.asarray(male, dtype=bool)
        x_nonpar = np.asarray(x_nonpar, dtype=bool)
        if male.shape != (n_samples,):
            raise ValueError("male must have one value per sample")
        if x_nonpar.shape != var_index.shape:
            raise ValueError("x_nonpar must have one value per variant")
    scores = np.zeros(n_samples)
    for s in range(0, var_index.size, chunk):
        cols = var_index[s:s + chunk]
        if HAVE_NUMBA and (male is None or not x_nonpar[s:s + chunk].any()):
            # Score the 2-bit codes directly: bit-identical to decoding, but
            # the chunk is never expanded 4x and then read twice more.
            _score_packed_variant_major(
                read_bed_packed(bed, n_samples, n_total, cols), n_samples,
                beta[s:s + chunk], scores,
                mean=None if mean is None else mean[s:s + chunk],
                sd=None if sd is None else sd[s:s + chunk], ncores=ncores)
            continue
        dos = read_bed(
            bed, n_samples, n_total, variant_idx=cols, sample_major=False)
        if male is not None:
            xq = x_nonpar[s:s + chunk]
            if xq.any():
                # Fancy-index both sides: a boolean-mask `*= 2` would corrupt
                # the -1 missing code to -2; `dos[ix]` reads a copy and the
                # assignment writes back in place, leaving 0/2/-1 untouched.
                ix = np.ix_(xq, male)
                dos[ix] = np.where(dos[ix] == 1, 2, dos[ix])
        # Decode and score in the BED's native variant-major order: no blocked
        # n_samples x chunk transpose and no floating genotype workspace.
        _score_int8_variant_major(
            dos, beta[s:s + chunk], scores,
            mean=None if mean is None else mean[s:s + chunk],
            sd=None if sd is None else sd[s:s + chunk], ncores=ncores)
    return scores


def _score_plink_streamed_with_stats(prefix, n_samples, n_total, var_index,
                                     beta, *, chunk=1000, ncores=1, draws=None):
    """Stream BED once; append PRS_SD to the return tuple when draws are given."""
    bed = strip_ext(prefix) + ".bed"
    var_index = np.asarray(var_index, dtype=np.int64)
    beta = np.asarray(beta, dtype=np.float64)
    if beta.ndim != 1 or beta.shape[0] != var_index.size:
        raise ValueError("beta must have one weight per variant")
    if chunk < 1:
        raise ValueError("chunk must be a positive integer")
    if draws is not None:
        if draws.ndim != 2 or draws.shape[1] != var_index.size:
            raise ValueError("draws must have one column per variant")
        chunk = _draw_score_chunk(n_samples, draws, chunk)
    with _draw_score_accumulator(n_samples, draws) as acc:
        # One standardized-dosage buffer for every chunk (see
        # _standardize_packed_variant_major); allocated on first use.
        workspace = None
        scores = np.zeros(n_samples)
        mean = np.empty(var_index.size)
        sd = np.empty(var_index.size)
        for start in range(0, var_index.size, chunk):
            stop = min(start + chunk, var_index.size)
            if HAVE_NUMBA:
                raw = read_bed_packed(bed, n_samples, n_total,
                                      var_index[start:stop])
                part, mean[start:stop], sd[start:stop] = \
                    _score_and_stats_packed_variant_major(
                        raw, n_samples, beta[start:stop], ncores=ncores)
                scores += part
                if acc is not None:
                    if workspace is None:
                        workspace = np.empty((min(chunk, var_index.size), n_samples))
                    g = _standardize_packed_variant_major(
                        raw, n_samples, mean[start:stop], sd[start:stop],
                        ncores=ncores, workspace=workspace)
                    _accumulate_standardized_draw_chunk(acc, g, draws[:, start:stop])
                    del g
                del raw
                continue
            dos = read_bed(
                bed, n_samples, n_total, variant_idx=var_index[start:stop],
                sample_major=False)
            part, mean[start:stop], sd[start:stop] = score_and_stats(
                np.ascontiguousarray(dos.T), beta[start:stop])
            scores += part
            if acc is not None:
                _accumulate_draw_chunk(
                    acc, dos.astype(np.float64).T, draws[:, start:stop],
                    mean[start:stop], sd[start:stop])
            del dos
        result = scores, mean, sd
        return result if acc is None else (*result, _draw_score_sd(acc))


_DRAW_SCORE_WORK_BYTES = 32 << 20
_DRAW_SCORE_ACC_BYTES = 64 << 20


@contextmanager
def _draw_score_accumulator(n, draws):
    """Bound streamed score heap; spill joint draws without rereading genotypes.

    A new temporary mapping is zero-filled by the filesystem. Updates and
    reductions still operate on row tiles, never an entire heap copy. Mapped
    pages can enter RSS, but are backed by scratch rather than anonymous RAM.
    """
    if draws is None:
        yield None
        return
    d = draws.shape[0]
    size = 8 * n * d
    if size <= _DRAW_SCORE_ACC_BYTES:
        yield np.zeros((n, d))
        return
    scratch = tempfile.gettempdir()
    # A preflight, not a reservation against other jobs sharing scratch.
    if size > int(shutil.disk_usage(scratch).free * 0.9):
        raise OSError(
            f"PRS_SD scoring needs {size} bytes of temporary disk space; "
            "free space or set TMPDIR to a larger scratch filesystem")
    with tempfile.TemporaryFile(prefix="ldpred3-prs-sd-", dir=scratch) as handle:
        acc = np.memmap(handle, dtype=np.float64, mode="w+", shape=(n, d))
        try:
            yield acc
        finally:
            acc._mmap.close()


def _draw_score_workspace_bytes(n, d, chunk):
    """Heap accumulator, bounded product/reduction workspace and dosage chunk."""
    return (min(8 * n * d, _DRAW_SCORE_ACC_BYTES) + 24 * n
            + max(8 * d, min(8 * n * d, _DRAW_SCORE_WORK_BYTES))
            + chunk * (16 * n + 12 * d))


def _draw_score_chunk(n, draws, chunk):
    """Fit the dosage chunk beside the accumulator in half the memory pool."""
    from ._memory_guard import available_memory_bytes, GIB

    chunk = min(_integer_at_least("chunk", chunk, 1), draws.shape[1])
    available = available_memory_bytes()
    if available is not None:
        d = draws.shape[0]
        fixed = _draw_score_workspace_bytes(n, d, 0) + draws.nbytes
        capacity = (int(available * 0.5) - fixed) // max(1, 16 * n + 12 * d)
        if capacity < 1:
            need = fixed + 16 * n + 12 * d
            raise MemoryError(
                f"PRS_SD scoring needs at least {need / GIB:.2f} GiB; "
                f"the memory budget is {available * 0.5 / GIB:.2f} GiB. "
                "Reduce --keep-draws or set LDPRED3_MEMORY_BYTES to the "
                "available job memory.")
        chunk = min(chunk, int(capacity))
    return max(1, chunk)


def _draw_score_row_chunk(d):
    return max(1, _DRAW_SCORE_WORK_BYTES // max(1, 8 * d))


def _draw_score_sd(acc):
    """Reduce rows without another samples-by-draws temporary."""
    out = np.empty(acc.shape[0])
    rows = _draw_score_row_chunk(acc.shape[1])
    for start in range(0, acc.shape[0], rows):
        out[start:start + rows] = acc[start:start + rows].std(axis=1, ddof=1)
    return out


def _accumulate_draw_chunk(acc, g, draws_slice, mu, sd):
    """Add one chunk's per-draw PRS contributions; mutates ``acc`` in place.

    ``g`` is the (n_samples, k) float64 dosage block with negative or NaN
    missing calls; missing calls are imputed to the fit-cohort mean and
    columns with a non-finite or degenerate SD contribute zero -- the same
    conventions as frozen scoring, so PRS_SD lives on the reported PRS scale.
    """
    miss = ~np.isfinite(g) | (g < 0)
    np.copyto(g, mu, where=miss)
    good = np.isfinite(sd) & (sd > 1e-12)
    g -= mu
    np.divide(g, sd, out=g, where=good)
    g[:, ~good] = 0.0
    _accumulate_standardized_draw_chunk(acc, g, draws_slice)


def _accumulate_standardized_draw_chunk(acc, g, draws_slice):
    """Accumulate already-standardized dosage using the same bounded GEMM."""
    effects = np.asarray(draws_slice, dtype=np.float64).T
    rows = _draw_score_row_chunk(acc.shape[1])
    for start in range(0, acc.shape[0], rows):
        acc[start:start + rows] += g[start:start + rows] @ effects


def _score_draws_matrix(dosage, draws, mean, sd, chunk):
    """Per-sample posterior PRS SD over an in-memory dosage matrix."""
    n, m = np.shape(dosage)
    d = draws.shape[0]
    if draws.shape[1] != m or mean.shape != (m,) or sd.shape != (m,):
        raise ValueError("draws/mean/sd must have one column per dosage column")
    chunk = _draw_score_chunk(n, draws, chunk)
    rows = _draw_score_row_chunk(d)
    # Whole GEMM row tiles preserve the original inner shapes and the order
    # of variant-chunk additions. Only the outer traversal changes.
    batch = rows * max(1, _DRAW_SCORE_ACC_BYTES // max(1, 8 * d * rows))
    out = np.empty(n)
    for first in range(0, n, batch):
        last = min(n, first + batch)
        acc = np.zeros((last - first, d))
        for start in range(0, m, chunk):
            g = np.array(dosage[first:last, start:start + chunk],
                         dtype=np.float64, copy=True)
            _accumulate_draw_chunk(acc, g, draws[:, start:start + chunk],
                                   mean[start:start + chunk],
                                   sd[start:start + chunk])
            del g
        out[first:last] = _draw_score_sd(acc)
        del acc
    return out


def _sorted_bgen_selection(var_index, beta):
    """``(order, sorted_index, sorted_beta)`` for one weight per BGEN index."""
    index = np.asarray(var_index, dtype=np.int64)
    beta = np.asarray(beta, dtype=np.float64)
    if index.ndim != 1 or beta.ndim != 1 or index.size != beta.size:
        raise ValueError("beta must have one weight per BGEN source index")
    order = np.argsort(index, kind="stable")
    sorted_index = index[order]
    if (sorted_index.size > 1
            and np.any(sorted_index[1:] <= sorted_index[:-1])):
        raise ValueError("BGEN source indices must be unique")
    return order, sorted_index, beta[order]


def _iter_sorted_bgen(path, sorted_index, *, sample_path, chunk):
    """Yield ``(slice, dosage)`` over ``sorted_index``, verifying the stream."""
    consumed = 0
    for item in iter_bgen_dosage(
            path, sorted_index, sample_path=sample_path, chunk=chunk):
        stop = consumed + item.source_index.size
        if not np.array_equal(item.source_index, sorted_index[consumed:stop]):
            raise RuntimeError("BGEN dosage stream lost a selected variant")
        yield slice(consumed, stop), item.dosage
        consumed = stop
    if consumed != sorted_index.size:
        raise RuntimeError("BGEN dosage stream ended before all variants")


def _score_bgen_streamed_with_stats(path, n_samples, var_index, beta, *,
                                    sample_path=None, chunk=1000, ncores=1,
                                    draws=None):
    """Stream BGEN once; append PRS_SD to the return tuple with draws."""
    order, sorted_index, sorted_beta = _sorted_bgen_selection(var_index, beta)
    if draws is not None:
        if draws.ndim != 2 or draws.shape[1] != order.size:
            raise ValueError("draws must have one column per variant")
        chunk = _draw_score_chunk(n_samples, draws, chunk)
    with _draw_score_accumulator(n_samples, draws) as acc:
        scores = np.zeros(n_samples)
        mean = np.empty(order.size)
        sd = np.empty(order.size)
        for sl, dosage in _iter_sorted_bgen(
                path, sorted_index, sample_path=sample_path, chunk=chunk):
            part, mean[sl], sd[sl] = score_and_stats(dosage, sorted_beta[sl],
                                                     ncores=ncores)
            scores += part
            if acc is not None:
                _accumulate_draw_chunk(
                    acc, np.array(dosage, dtype=np.float64, copy=True),
                    draws[:, order[sl]], mean[sl], sd[sl])
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size)
        result = scores, mean[inverse], sd[inverse]
        return result if acc is None else (*result, _draw_score_sd(acc))


def _score_bgen_streamed(path, n_samples, var_index, beta, *, sample_path=None,
                         mean=None, sd=None, chunk=1000, ncores=1):
    """Score selected raw BGEN positions without a full dosage matrix."""
    order, sorted_index, sorted_beta = _sorted_bgen_selection(var_index, beta)
    sorted_mean = None if mean is None else np.asarray(mean, dtype=float)[order]
    sorted_sd = None if sd is None else np.asarray(sd, dtype=float)[order]
    scores = np.zeros(n_samples)
    for sl, dosage in _iter_sorted_bgen(
            path, sorted_index, sample_path=sample_path, chunk=chunk):
        prs_score_accumulate(
            dosage, sorted_beta[sl], scores, standardize=True,
            mean=None if sorted_mean is None else sorted_mean[sl],
            sd=None if sorted_sd is None else sorted_sd[sl], ncores=ncores)
    return scores


def _any_nonautosomal(chrom):
    """True when any chromosome label normalises outside "1".."22"."""
    for c in chrom:
        s = _norm_chrom(c)
        if not (s.isdigit() and 1 <= int(s) <= 22):
            return True
    return False


#: Inclusive pseudoautosomal chrX coordinate ranges per genome build — PLINK's
#: own ``--split-x`` boundaries. A fileset that *was* split carries these
#: variants under the distinct codes ``25``/``XY``; one that was not carries
#: them as ``X``/``23`` alongside the genuinely hemizygous variants, and then
#: only the coordinate tells the two apart.
_PAR_RANGES = {
    "GRCh37": ((60_001, 2_699_520), (154_931_044, 155_260_560)),
    "GRCh38": ((10_001, 2_781_479), (155_701_383, 156_030_895)),
}

#: Union of both builds' ranges, used only to *detect* a possibly-PAR variant
#: when the build was not declared. Deliberately wider than either build: it
#: gates an actionable refusal, so over-inclusion costs an error message the
#: caller can answer, while under-inclusion would cost a silently wrong dosage.
_PAR_RANGES_ANY = ((10_001, 2_781_479), (154_931_044, 156_030_895))


def _in_par(pos, ranges):
    """Per-variant mask of positions inside any of ``ranges`` (inclusive)."""
    pos = np.asarray(pos, dtype=np.int64)
    out = np.zeros(pos.shape, dtype=bool)
    for lo, hi in ranges:
        out |= (pos >= lo) & (pos <= hi)
    return out


def _x_nonpar_mask(chrom, pos=None, par_ranges=None):
    """Per-variant mask of hemizygous (non-pseudoautosomal) chrX variants.

    ``X``/``23`` labels count; PLINK's pseudoautosomal ``25``/``XY`` do not.
    Raw labels are used (``chr`` dropped, case folded), not :func:`_norm_chrom`,
    which folds ``25``/``XY`` into ``X``: right for matching, wrong for ploidy.
    With ``pos`` and ``par_ranges``, ``X``/``23`` variants inside a
    pseudoautosomal range are excluded too, since an unsplit fileset labels
    all of chrX ``23``.
    """
    out = np.zeros(len(chrom), dtype=bool)
    for i, c in enumerate(chrom):
        s = str(c).strip()
        if s[:3].lower() == "chr":
            s = s[3:]
        if s.isdigit():
            s = str(int(s))  # match zero-padded aliases without folding PAR into X
        out[i] = s.upper() in ("X", "23")
    if pos is not None and par_ranges is not None:
        out &= ~_in_par(pos, par_ranges)
    return out


def score_from_weights(weights, plink, *, sample_path=None, scaling="frozen",
                       chunk=1000, sd_source=None, male_x_coding="02",
                       par_build=None, ncores=1):
    """Score a target cohort from a saved weights file — no LD, no refit.

    Weights are harmonised to the target's alleles and applied as a
    standardized score. ``scaling="frozen"`` (default) reuses the file's
    ``AF_REF``/``SD_REF`` so cohorts share one scale; ``"target"`` standardizes
    within this cohort (ranking only, not the deploy scale). Each scaling
    imputes missing genotypes at its own centre. ``sd_source`` declares
    ``SD_REF`` provenance in a legacy file without ``SD_SOURCE``.

    ``male_x_coding="01"`` doubles male non-PAR chrX 0/1 dosages to 0/2 before
    standardization (PLINK only; sex from ``.fam``). Combined with frozen
    scaling it warns, because frozen moments never saw doubling. PAR variants
    are never doubled: declare ``par_build`` to identify them by coordinate.
    Without it, X/23 positions in either build's PAR range are ambiguous and
    refused, including build-dependent boundaries in correctly split filesets.

    Targets stream in blocks of at most ``chunk`` variants. ``ncores`` splits
    samples over threads; scores are bit-identical at any value.
    """
    if (not isinstance(chunk, (int, np.integer))
            or isinstance(chunk, (bool, np.bool_)) or chunk < 1):
        raise ValueError("chunk must be a positive integer")
    if scaling not in ("target", "frozen"):
        raise ValueError("scaling must be 'target' or 'frozen'")
    if sample_path is not None and not str(plink).lower().endswith(".bgen"):
        raise ValueError("sample_path is for BGEN only; PLINK uses its .fam file")
    if male_x_coding not in ("01", "02"):
        raise ValueError("male_x_coding must be '01' or '02'")
    if par_build is not None and par_build not in _PAR_RANGES:
        raise ValueError("par_build must be 'GRCh37', 'GRCh38' or None")
    ncores = _integer_at_least("ncores", ncores, 1)
    wt = read_weights(
        weights, sd_source=sd_source,
        _warn_missing_sd_source=(scaling == "frozen"))
    if scaling == "frozen" and not wt.has_scale:
        raise ValueError("scaling='frozen' needs AF_REF/SD_REF columns; the "
                         "weights file was written without them (re-fit and "
                         "write_weights, or use scaling='target')")
    m = len(wt)

    # Match metadata first, then stream only the matched raw genotype columns.
    is_bgen = str(plink).lower().endswith(".bgen")
    if is_bgen and male_x_coding == "01":
        # BGEN sample tables carry no sex (bgen_io fills 0), so the male rows
        # cannot be identified; fail before any genotype reads.
        raise ValueError(
            "male_x_coding='01' requires per-sample sex information, which "
            "BGEN targets do not carry; only PLINK targets support it")
    weight_ids, weight_positions = _sumstats_variant_selectors(wt)
    if is_bgen:
        meta = read_bgen(plink, sample_path=sample_path, metadata_only=True,
                         variant_ids=weight_ids, variant_positions=weight_positions)
    else:
        meta = _read_plink_metadata(
            plink, variant_ids=weight_ids,
            variant_positions=weight_positions)
        n_total = meta.n_total
    h = harmonize_weights(wt, meta.variants)
    fid, iid = meta.samples.fid, meta.samples.iid
    n_samples = len(fid)
    if scaling == "target" and n_samples < 2:
        raise ValueError("target scaling needs at least two samples; use frozen scaling for an individual")
    if len(h) == 0:
        diag = diagnose_match(wt, meta.variants)
        raise ValueError("no weights matched the target genotypes. "
                         f"Diagnosis: {diag['message']}")

    male = x_nonpar = None
    if male_x_coding == "01":
        # PLINK only (BGEN was rejected above); unknown-sex samples stay 0/2.
        sex = np.asarray(meta.samples.sex)
        male = sex == 1
        n_unknown = int((sex == 0).sum())
        if n_unknown:
            warnings.warn(
                f"male_x_coding='01': {n_unknown} target samples have unknown "
                "sex (.fam code 0); their chrX dosages are left on the 0/2 "
                "assumption", RuntimeWarning, stacklevel=2)
        target_chrom = meta.variants.chrom[h.var_index]
        target_pos = meta.variants.pos[h.var_index]
        if par_build is None:
            # The union of both builds' PAR ranges also contains non-PAR
            # positions in each build, even after a correct PLINK split.
            x_nonpar = _x_nonpar_mask(target_chrom)
            n_ambiguous = int(
                (x_nonpar & _in_par(target_pos, _PAR_RANGES_ANY)).sum())
            if n_ambiguous:
                raise ValueError(
                    f"male_x_coding='01': {n_ambiguous} matched variants are "
                    "labelled X/23 yet lie in a pseudoautosomal coordinate "
                    "range in GRCh37 or GRCh38. Labels alone cannot resolve "
                    "these build-dependent boundaries, even in a split fileset. Declare the build as "
                    "par_build='GRCh37' or par_build='GRCh38' (CLI: "
                    "--par-build) to exclude pseudoautosomal variants by position.")
        else:
            x_nonpar = _x_nonpar_mask(
                target_chrom, target_pos, _PAR_RANGES[par_build])

    mean = sd = None
    if scaling == "frozen":
        # allelign has already aligned AF_REF/SD_REF to the counted allele,
        # including positional matches whose source and target IDs differ.
        if wt.sd_is_hwe:
            # SD_REF is sqrt(2f(1-f)) from a fit that never observed a cohort
            # (a documented producer opt-in): score, but warn.
            message = (
                "weights carry SD_SOURCE=hwe: SD_REF is the Hardy-Weinberg "
                "approximation sqrt(2f(1-f)), not an observed fit-cohort dosage "
                "SD. Frozen scaling therefore inherits the HWE assumption; use "
                "scaling='target' if the target's own moments are preferable.")
            if _any_nonautosomal(wt.chrom[h.src_index]):
                message += (
                    " The matched weights include sex-chromosome variants, for "
                    "which the approximation is misspecified: male hemizygosity "
                    "inflates or deflates the dosage SD by a constant factor "
                    "depending on the male coding, so frozen scaling is "
                    "especially approximate for those variants; "
                    "scaling='target' or empirical fit-cohort SDs are "
                    "preferable.")
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        sd = h.sd
        mean = 2.0 * h.af
        if male_x_coding == "01" and x_nonpar is not None and x_nonpar.any():
            warnings.warn(
                "male_x_coding='01' with scaling='frozen': the weights' "
                "AF_REF/SD_REF were recorded under the fit cohort's chrX "
                "coding (the fit applies no male rescaling), so frozen "
                "standardization of the doubled male non-PAR chrX dosages is "
                "approximate; scaling='target' uses this cohort's own "
                "moments instead.", RuntimeWarning, stacklevel=2)

    # Report both count and squared-weight mass. The latter exposes whether a
    # small unmatched set carries unusually large weights, but is only an
    # LD-free linkage-equilibrium proxy, not a calibrated accuracy-loss estimate
    # (see docs/validation.md).
    fraction = h.log["weight_mass_matched"]
    weight_mass_matched = float(fraction)
    if not np.any(wt.weight):
        warnings.warn("all weights are zero; the score is zero and matched weight mass is undefined",
                      RuntimeWarning, stacklevel=2)

    if is_bgen:
        raw_index = meta.source_index[h.var_index]
        scores = _score_bgen_streamed(
            plink, n_samples, raw_index, h.weight, sample_path=sample_path,
            mean=mean, sd=sd, chunk=chunk, ncores=ncores)
    else:
        bed_rows = meta.source_index[h.var_index]
        scores = _score_plink_streamed(plink, n_samples, n_total, bed_rows,
                                       h.weight, mean=mean, sd=sd, chunk=chunk,
                                       male=male, x_nonpar=x_nonpar,
                                       ncores=ncores)
    return ScoreResult(scores=scores, sample_fid=fid, sample_iid=iid,
                       n_weights=m, n_matched=len(h),
                       weight_mass_matched=weight_mass_matched)
