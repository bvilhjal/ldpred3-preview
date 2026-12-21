"""Genotype and sample QC for a PLINK reference panel, in Python.

    Order: ``--autosome``, ``--snps-only``, ``--keep``, ``--mind``, then
    ``--geno``, ``--maf``, ``--hwe`` over retained samples. Dosages always
    count BIM A1; ``.bim``/``.fam`` are filtered text lines, only ``.bed`` is
    re-encoded. HWE uses the exact test of Wigginton et al. (2005), autosomes
    only. Differences from PLINK: docs/guide.md.
"""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
import json
import os
from collections import namedtuple
from contextlib import ExitStack

import numpy as np

from . import __version__
from ._common import _finite_control
from ._numba import _jit, warn_no_numba
from .genotype_io import (_MatrixReader, _PlinkDosageSource, _bed_header_bytes, _pack_bed_rows,
                          read_bed_packed,
                          _read_plink_metadata, strip_ext)
from .harmonize import _norm_chrom, _factorize

__all__ = ["hwe_exact_pvalues", "panel_qc", "PanelQCResult",
           "AUTOSOMES", "ACGT_ALLELES"]

#: Chromosome labels kept by ``--autosome``, after :func:`_norm_chrom`.
AUTOSOMES = frozenset(str(c) for c in range(1, 23))

#: Alleles kept by ``--snps-only`` (PLINK's ``just-acgt``).
ACGT_ALLELES = frozenset("ACGT")

#: Relative slack when comparing a null probability against the observed one.
#: The recurrence that walks the support accumulates rounding over up to N/2
#: steps, so a tie must not be split by it. Far tighter than any threshold the
#: screen is used at.
_P_TOL = 1e-9

PanelQCResult = namedtuple("PanelQCResult", [
    "variant_keep",         # bool over the input's variants, in BIM order
    "sample_keep",          # bool over the input's samples, in FAM order
    "variant_index",        # input indices of the variants passing steps 1-2
    "sample_index",         # input indices of the retained samples, ascending
    "n_observed",           # per selected variant: samples with a call
    "missing_rate",         # per selected variant: fraction of retained samples missing
    "freq_a1",              # per selected variant: A1 frequency among observed calls
    "maf",                  # per selected variant: min(freq_a1, 1 - freq_a1)
    "hwe_p",                # per selected variant: exact p (1.0 when not tested)
    "sample_missing_rate",  # per input sample: over the selected variants, else NaN
    "counts",               # ordered (label, n_variants, n_samples) audit trail
])


@_jit
def _hwe_next_mass(mass, h, n, n_a, direction):
    """Step one feasible heterozygote count along the conditional HWE null."""
    hom_a = (n_a - h) // 2
    hom_b = n - h - hom_a
    if direction == 2:
        return mass * ((4.0 * hom_a * hom_b) / ((h + 2.0) * (h + 1)))
    return mass * ((float(h) * (h - 1)) / (4.0 * (hom_a + 1) * (hom_b + 1)))


@_jit
def _hwe_p_one(n_aa, n_ab, n_bb, midp):
    """Conditional two-sided HWE test, with half the tied mass for mid-P.

    Both tails and the observed table use the very same recurrence with
    mass one at the mode. Normalising their sum removes the unknown scale.
    Missing or monomorphic data carry no information and return one.
    """
    n = n_aa + n_ab + n_bb
    n_a = 2 * min(n_aa, n_bb) + n_ab
    if n_a == 0:
        return 1.0
    h_min, h_max = n_a % 2, n_a
    mode = int(n_a * ((2 * n - n_a) / (2.0 * n)))
    mode = max(h_min, mode - (mode - h_min) % 2)
    while mode + 2 <= h_max and _hwe_next_mass(1.0, mode, n, n_a, 2) > 1.0:
        mode += 2
    while mode - 2 >= h_min and _hwe_next_mass(1.0, mode, n, n_a, -2) > 1.0:
        mode -= 2
    if n_ab == mode and not midp:
        return 1.0

    observed = 1.0
    direction = 2 if n_ab > mode else -2
    for h in range(mode, n_ab, direction):
        observed = _hwe_next_mass(observed, h, n, n_a, direction)
        if observed == 0.0:
            return 0.0
    keep_hi = observed * (1.0 + _P_TOL)
    tie_lo = observed * (1.0 - _P_TOL)
    if keep_hi >= 1.0 and not midp:
        return 1.0

    total = 1.0
    extreme = 1.0 if keep_hi >= 1.0 else 0.0
    tied = extreme
    for direction in (-2, 2):
        end = h_min if direction == -2 else h_max
        mass = 1.0
        for h in range(mode, end, direction):
            mass = _hwe_next_mass(mass, h, n, n_a, direction)
            total += mass
            if mass <= keep_hi:
                previous = extreme
                extreme += mass
                if mass >= tie_lo:
                    tied += mass
                elif extreme == previous:
                    # Further terms decrease. They can no longer change the
                    # floating-point sum of this tail or its larger denominator.
                    break
    return min(1.0, max(0.0, (extreme - 0.5 * tied if midp else extreme) / total))


def _hwe_p_kernel(n_aa, n_ab, n_bb, testable, midp, out):
    """Exact HWE p-values for a block of variants; ``out`` is filled in place.

    ``testable`` marks the variants the diploid autosomal null applies to; the
    rest are left at 1.0 so no threshold can drop them.
    """
    for i in range(n_aa.shape[0]):
        out[i] = 1.0 if not testable[i] else _hwe_p_one(
            int(n_aa[i]), int(n_ab[i]), int(n_bb[i]), midp)
    return out


_hwe_p_kernel_jit = _jit(_hwe_p_kernel)


def hwe_exact_pvalues(n_hom_a1, n_het, n_hom_a2, *, testable=None, midp=False):
    """Exact HWE p-values from per-variant observed genotype counts.

    The three count arrays are equal-length integer vectors over the same
    variants, counting A1-homozygotes, heterozygotes and A2-homozygotes among
    non-missing calls. ``testable`` is an optional boolean mask; variants
    outside it get p = 1.0. ``midp`` selects the mid-p variant of the test.
    """
    n_aa = np.asarray(n_hom_a1)
    n_ab = np.asarray(n_het)
    n_bb = np.asarray(n_hom_a2)
    if n_aa.ndim != 1 or n_aa.shape != n_ab.shape or n_aa.shape != n_bb.shape:
        raise ValueError("the three genotype-count arrays must be "
                         "one-dimensional and of equal length")
    if not all(np.issubdtype(a.dtype, np.integer) for a in (n_aa, n_ab, n_bb)):
        raise ValueError("genotype counts must be integers")
    if np.any(n_aa < 0) or np.any(n_ab < 0) or np.any(n_bb < 0):
        raise ValueError("genotype counts must be non-negative")
    m = n_aa.shape[0]
    test = (np.ones(m, dtype=bool) if testable is None
            else np.asarray(testable, dtype=bool))
    if test.shape != (m,):
        raise ValueError("testable must carry one value per variant")
    warn_no_numba()
    out = np.empty(m, dtype=np.float64)
    return _hwe_p_kernel_jit(n_aa.astype(np.int64), n_ab.astype(np.int64),
                             n_bb.astype(np.int64), test, bool(midp), out)


def _is_acgt(allele):
    """True when one allele label is a single A/C/G/T character."""
    s = str(allele).strip().upper()
    return len(s) == 1 and s in ACGT_ALLELES


def _label_mask(labels, predicate):
    """Apply ``predicate`` once per distinct label, then broadcast back.

    A BIM has a handful of distinct chromosomes and alleles but millions of
    rows, so testing each row in Python would dominate an otherwise cheap
    metadata step.
    """
    arr = np.asarray(labels, dtype=object)
    if arr.size == 0:
        return np.zeros(0, dtype=bool)
    uniq, inverse = _factorize(arr)
    flags = np.fromiter((bool(predicate(value)) for value in uniq),
                        dtype=bool, count=len(uniq))
    return flags[inverse.reshape(-1)]


def _autosome_mask(chrom):
    """True where a BIM chromosome label normalises to 1-22."""
    return _label_mask(chrom, lambda c: _norm_chrom(c) in AUTOSOMES)


def _acgt_snp_mask(a1, a2):
    """True where both allele labels are single A/C/G/T characters."""
    return _label_mask(a1, _is_acgt) & _label_mask(a2, _is_acgt)


def _default_chunk(n_samples, budget=64 << 20, cap=4096):
    """Variants per decode block, so one slab stays near ``budget`` bytes."""
    return int(max(1, min(cap, budget // max(1, int(n_samples)))))


def _read_keep_list(path):
    """Parse a PLINK ``--keep`` file into ``(fid, iid)`` string pairs."""
    pairs = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(f"{path}:{lineno}: expected at least FID and "
                                 f"IID, got {len(fields)} field(s)")
            pairs.append((fields[0], fields[1]))
    if not pairs:
        raise ValueError(f"{path}: no samples listed")
    return pairs


def panel_qc(dosage, variants, samples, *, autosome=False, snps_only=False,
             keep_samples=None, mind=None, geno=None, maf=None, hwe=None,
             hwe_midp=False, chunk_size=None):
    """Screen a reference panel, returning the retained rows and statistics.

    ``dosage`` is either an ``(n_samples, n_variants)`` int8 matrix counting A1
    with ``-1`` for a missing call, or a block reader exposing ``shape``,
    ``read_columns(start, stop)`` and ``subset(index)`` -- the PLINK source
    ``ld-build`` uses -- so a biobank-scale panel is screened without ever
    materialising it. ``variants`` and ``samples`` are the aligned
    :class:`VariantTable` / :class:`SampleTable`.

    ``keep_samples`` is a strictly ascending index vector into ``samples``.
    ``mind`` and ``geno`` are upper bounds on a missing call rate, ``maf`` a
    lower bound on the minor allele frequency and ``hwe`` a lower bound on the
    exact-test p-value; a variant or sample at exactly the bound is *kept*.
    ``None`` leaves each screen off, so a bare call selects rather than filters.

    Returns a :class:`PanelQCResult`. ``variant_keep`` and ``sample_keep`` mask
    the *input* rows; the per-variant statistic arrays align to the variants
    that passed the metadata screens (steps 1-2) in BIM order, which
    ``variant_index`` maps back to input positions. ``sample_missing_rate`` is
    populated over every input sample only when ``mind`` is given, and is NaN
    otherwise, since computing it costs a decode pass of its own.
    """
    reader = dosage if hasattr(dosage, "read_columns") else _MatrixReader(dosage)
    n_total_samples, n_total_variants = reader.shape
    if len(variants) != n_total_variants:
        raise ValueError(f"variants describes {len(variants)} rows but the "
                         f"dosage source has {n_total_variants}")
    if len(samples) != n_total_samples:
        raise ValueError(f"samples describes {len(samples)} rows but the "
                         f"dosage source has {n_total_samples}")
    for name, value, upper in (("mind", mind, None), ("geno", geno, 1.0),
                               ("maf", maf, 1.0)):
        if value is not None:
            _finite_control(name, value, lower=0.0, upper=upper)
    if maf is not None and maf > 0.5:
        raise ValueError("maf must be in [0, 0.5]: it bounds the minor allele")
    if hwe is not None:
        _finite_control("hwe", hwe, lower=0.0, upper=1.0)
    if keep_samples is not None:
        keep_samples = np.asarray(keep_samples)
        if (keep_samples.ndim != 1
                or not np.issubdtype(keep_samples.dtype, np.integer)
                or np.issubdtype(keep_samples.dtype, np.bool_)):
            raise ValueError("keep_samples must be a one-dimensional integer "
                             "index vector")
        keep_samples = keep_samples.astype(np.int64, copy=False)
        if keep_samples.size and (keep_samples.min() < 0
                                  or keep_samples.max() >= n_total_samples):
            raise ValueError("keep_samples index out of range")
        if np.any(np.diff(keep_samples) <= 0):
            raise ValueError("keep_samples must be strictly ascending")
    chunk = (_default_chunk(n_total_samples) if chunk_size is None
             else int(chunk_size))
    if chunk < 1:
        raise ValueError("chunk_size must be a positive integer")

    autosome_flag = _autosome_mask(variants.chrom)
    select = autosome_flag if autosome else np.ones(n_total_variants, bool)
    counts = [("input", n_total_variants, n_total_samples)]
    if autosome:
        counts.append(("--autosome", int(select.sum()), n_total_samples))
    if snps_only:
        select = select & _acgt_snp_mask(variants.a1, variants.a2)
        counts.append(("--snps-only", int(select.sum()), n_total_samples))
    variant_index = np.flatnonzero(select)
    n_sel_variants = int(variant_index.size)
    if n_sel_variants == 0:
        raise ValueError("no variants remain after --autosome/--snps-only")

    sample_index = (np.arange(n_total_samples, dtype=np.int64)
                    if keep_samples is None else keep_samples)
    n_kept_samples = int(sample_index.size)
    if n_kept_samples == 0:
        raise ValueError("no samples remain after selection")
    counts.append(("--keep" if keep_samples is not None else "samples",
                   n_sel_variants, n_kept_samples))

    source = reader.subset(variant_index)
    all_rows = n_kept_samples == n_total_samples
    n_aa = np.zeros(n_sel_variants, dtype=np.int64)
    n_ab = np.zeros(n_sel_variants, dtype=np.int64)
    n_bb = np.zeros(n_sel_variants, dtype=np.int64)
    sample_missing = np.zeros(n_total_samples, dtype=np.int64)

    # --mind needs each sample's missingness over the selected variants, which
    # per-variant counts cannot supply once samples are dropped, so it costs a
    # decode pass of its own. Skipped entirely when the screen is off.
    if mind is not None:
        for start in range(0, n_sel_variants, chunk):
            stop = min(start + chunk, n_sel_variants)
            sample_missing += np.count_nonzero(
                source.read_columns(start, stop) < 0, axis=1)
        sample_missing_rate = sample_missing / float(n_sel_variants)
        retained = sample_missing_rate[sample_index] <= mind
        sample_index = sample_index[retained]
        n_kept_samples = int(sample_index.size)
        if n_kept_samples == 0:
            raise ValueError(f"no samples remain: every sample exceeds --mind "
                             f"{mind}")
        counts.append(("--mind", n_sel_variants, n_kept_samples))
        all_rows = n_kept_samples == n_total_samples
    else:
        sample_missing_rate = np.full(n_total_samples, np.nan)

    # Steps 5-7 share one pass: each is a per-variant function of the same
    # retained samples, so the surviving set is order-independent.
    for start in range(0, n_sel_variants, chunk):
        stop = min(start + chunk, n_sel_variants)
        block = source.read_columns(start, stop)
        if not all_rows:
            block = block[sample_index]
        n_aa[start:stop] = np.count_nonzero(block == 2, axis=0)
        n_ab[start:stop] = np.count_nonzero(block == 1, axis=0)
        n_bb[start:stop] = np.count_nonzero(block == 0, axis=0)

    n_observed = n_aa + n_ab + n_bb
    missing_rate = (n_kept_samples - n_observed) / float(n_kept_samples)
    allele_copies = 2 * n_observed
    a1_copies = 2 * n_aa + n_ab
    # Compute both allele counts before dividing so swapping A1/A2 preserves
    # MAF even at a decimal cutoff such as one minor allele in ten copies.
    minor_copies = np.minimum(a1_copies, allele_copies - a1_copies)
    with np.errstate(invalid="ignore"):
        freq_a1 = a1_copies / allele_copies
        maf_values = minor_copies / allele_copies

    survivors = np.ones(n_sel_variants, dtype=bool)
    if geno is not None:
        survivors &= ~(missing_rate > geno)
        counts.append(("--geno", int(survivors.sum()), n_kept_samples))
    if maf is not None:
        if maf > 0:
            survivors &= ~(np.nan_to_num(maf_values, nan=-1.0) < maf)
        counts.append(("--maf", int(survivors.sum()), n_kept_samples))
    if hwe is not None:
        testable = autosome_flag[variant_index]
        hwe_p = hwe_exact_pvalues(n_aa, n_ab, n_bb, testable=testable,
                                  midp=bool(hwe_midp))
        survivors &= ~(hwe_p < hwe)
        counts.append(("--hwe", int(survivors.sum()), n_kept_samples))
        n_untested = int(np.count_nonzero(~testable))
        if n_untested:
            counts.append(("hwe-skipped-non-autosomal", n_untested,
                           n_kept_samples))
    else:
        hwe_p = np.ones(n_sel_variants, dtype=np.float64)

    if not survivors.any():
        raise ValueError("no variants remain after --geno/--maf/--hwe")

    variant_keep = np.zeros(n_total_variants, dtype=bool)
    variant_keep[variant_index[survivors]] = True
    sample_keep = np.zeros(n_total_samples, dtype=bool)
    sample_keep[sample_index] = True
    counts.append(("final", int(variant_keep.sum()), n_kept_samples))
    return PanelQCResult(
        variant_keep=variant_keep, sample_keep=sample_keep,
        variant_index=variant_index, sample_index=sample_index,
        n_observed=n_observed, missing_rate=missing_rate, freq_a1=freq_a1,
        maf=maf_values, hwe_p=hwe_p, sample_missing_rate=sample_missing_rate,
        counts=counts)


def _filter_text_lines(in_path, out_path, keep_index):
    """Copy the ``keep_index``-th non-empty lines of a text file, verbatim.

    Blank lines are skipped in both the count and the copy, matching how
    :func:`read_bim` and :func:`read_fam` number rows, so a table index selects
    the line it was parsed from.
    """
    keep = np.asarray(keep_index, dtype=np.int64)
    if keep.size and np.any(np.diff(keep) <= 0):
        raise ValueError("keep_index must be strictly ascending")
    nxt = 0
    row = -1
    with open(in_path, encoding="utf-8") as src, \
            open(out_path, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row += 1
            if nxt < keep.size and row == keep[nxt]:
                dst.write(line if line.endswith("\n") else line + "\n")
                nxt += 1
    if nxt != keep.size:
        raise ValueError(f"{in_path}: expected {keep.size} rows, the file "
                         f"numbered {row + 1}")
    return int(keep.size)


#: Byte-wise A1 flip: codes 00 (hom A1) and 11 (hom A2) swap; 10 (het) and
#: 01 (missing) stay.
_FLIP_BYTE = np.array(
    [sum((3 - c if c in (0, 3) else c) << (2 * s)
         for s, c in enumerate(((b >> 0) & 3, (b >> 2) & 3,
                                (b >> 4) & 3, (b >> 6) & 3)))
     for b in range(256)], dtype=np.uint8)


def _copy_bed_rows(source, start, stop):
    """The packed rows :func:`_pack_bed_rows` would write, without decoding.

    With every sample kept, the output rows are the input's own 2-bit codes:
    recoded columns swap codes through :data:`_FLIP_BYTE`, and the final
    byte's padding samples are set to ``0b11`` as the packer writes them. A
    variant is 1 byte per 4 samples here instead of an int8 decode, a
    transpose and a re-encode (the packer ran at about 80 M genotypes/s).
    """
    raw = read_bed_packed(
        source.prefix + ".bed", source.n_samples, source.n_variants_total,
        source.variant_idx[start:stop])
    flip = np.asarray(source.recode[start:stop], dtype=bool)
    if flip.any():
        raw[flip] = _FLIP_BYTE[raw[flip]]
    tail = source.n_samples % 4
    if tail and raw.shape[0]:
        raw[:, -1] |= np.uint8((0xFF << (2 * tail)) & 0xFF)
    return raw


def _write_bed_streaming(out_path, source, sample_index, chunk):
    """Re-encode every column of ``source`` for ``sample_index`` into a ``.bed``.

    One ``chunk``-wide slab is held at a time, so peak memory does not scale
    with the panel.
    """
    all_rows = len(sample_index) == source.n_samples
    n = int(source.shape[1])
    packed = all_rows and isinstance(source, _PlinkDosageSource)
    with open(out_path, "wb") as handle:
        handle.write(_bed_header_bytes())
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            if packed:
                _copy_bed_rows(source, start, stop).tofile(handle)
                continue
            block = source.read_columns(start, stop)
            if not all_rows:
                block = np.ascontiguousarray(block[sample_index])
            _pack_bed_rows(block).tofile(handle)
    return n


def main(argv=None):
    """Run ``ldpred3 panel-qc``; ``argv`` excludes the subcommand name."""
    ap = argparse.ArgumentParser(
        prog="ldpred3 panel-qc", description=__doc__.splitlines()[0],
        allow_abbrev=False)
    ap.add_argument("--plink", required=True,
                    help="input PLINK reference prefix (.bed/.bim/.fam)")
    ap.add_argument("--out", required=True,
                    help="QC'ed PLINK prefix to write; refuses to overwrite")
    ap.add_argument("--keep", metavar="FILE",
                    help="whitespace-delimited FID IID list; retain only these "
                         "samples")
    ap.add_argument("--autosome", action="store_true",
                    help="drop variants outside chromosomes 1-22")
    ap.add_argument("--snps-only", action="store_true",
                    help="drop variants whose alleles are not both single "
                         "A/C/G/T (PLINK's --snps-only just-acgt)")
    ap.add_argument("--mind", type=float, default=None, metavar="F",
                    help="maximum per-sample missing call rate; samples above "
                         "it are dropped (default: off)")
    ap.add_argument("--geno", type=float, default=None, metavar="F",
                    help="maximum per-variant missing call rate (default: off)")
    ap.add_argument("--maf", type=float, default=None, metavar="F",
                    help="minimum minor allele frequency (default: off)")
    ap.add_argument("--hwe", type=float, default=None, metavar="P",
                    help="minimum exact Hardy-Weinberg p-value; variants "
                         "below it are dropped (default: off)")
    ap.add_argument("--hwe-midp", action="store_true",
                    help="use the mid-p variant of the exact HWE test")
    ap.add_argument("--chunk-size", type=int, default=None, metavar="N",
                    help="variants decoded per block; defaults to a 64 MiB "
                         "slab for the panel's sample count (at most 4096)")
    ap.add_argument("--report", metavar="JSON",
                    help="also write the per-step counts and thresholds as "
                         "JSON; refuses to overwrite")
    args = ap.parse_args(argv)

    out_prefix = strip_ext(args.out)
    panel_paths = [out_prefix + ext for ext in (".bed", ".bim", ".fam")]
    existing = [path for path in panel_paths if os.path.lexists(path)]
    if existing:
        ap.error(f"--out already exists ({', '.join(existing)}); choose a new "
                 "prefix")
    if args.report and os.path.lexists(args.report):
        ap.error(f"--report {args.report} already exists; choose a new path")
    from .cli import _check_output_paths
    _check_output_paths(ap, *(("--out", path) for path in panel_paths),
                        ("--report", args.report))
    screens = [flag for flag, value in (
        ("--keep", args.keep), ("--autosome", args.autosome),
        ("--snps-only", args.snps_only), ("--mind", args.mind),
        ("--geno", args.geno), ("--maf", args.maf), ("--hwe", args.hwe))
        if value is not None and value is not False]
    if not screens:
        ap.error("no screen requested; this would copy the panel unchanged. "
                 "Pass at least one of --keep, --autosome, --snps-only, "
                 "--mind, --geno, --maf, --hwe")

    in_prefix = strip_ext(args.plink)
    variants, samples, index, n_total = _read_plink_metadata(in_prefix)
    if len(index) != n_total:
        ap.error("internal error: the metadata read returned a variant subset")
    n_samples = len(samples)

    keep_index = None
    if args.keep:
        try:
            wanted = _read_keep_list(args.keep)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        positions = {(str(f), str(i)): k for k, (f, i)
                     in enumerate(zip(samples.fid, samples.iid))}
        matched = [positions[pair] for pair in wanted if pair in positions]
        unmatched = [pair for pair in wanted if pair not in positions]
        if unmatched:
            shown = ", ".join(f"{f} {i}" for f, i in unmatched[:5])
            print(f"WARNING: {len(unmatched)} --keep "
                  f"entr{'y' if len(unmatched) == 1 else 'ies'} not in the "
                  f".fam (first: {shown})", flush=True)
        keep_index = np.unique(np.asarray(matched, dtype=np.int64))
        if keep_index.size == 0:
            ap.error("--keep matched no sample in the .fam")

    print(f"LDpred3 {__version__}: panel QC for {n_samples:,} samples, "
          f"{n_total:,} variants; screens {', '.join(screens)}", flush=True)
    source = _PlinkDosageSource(in_prefix, n_samples, n_total,
                                np.arange(n_total, dtype=np.int64))
    try:
        result = panel_qc(source, variants, samples,
                          autosome=bool(args.autosome),
                          snps_only=bool(args.snps_only),
                          keep_samples=keep_index, mind=args.mind,
                          geno=args.geno, maf=args.maf, hwe=args.hwe,
                          hwe_midp=bool(args.hwe_midp),
                          chunk_size=args.chunk_size)
    except (ValueError, MemoryError) as exc:
        ap.error(str(exc))

    chunk = (args.chunk_size if args.chunk_size is not None
             else _default_chunk(n_samples))
    kept = np.flatnonzero(result.variant_keep)
    # Exclusive reservation also catches filesystem aliases (for example
    # .BED versus .bed on a case-insensitive volume) and concurrent writers.
    try:
        with ExitStack() as rollback:
            for path in panel_paths + ([args.report] if args.report else []):
                with open(path, "xb"):
                    pass
                rollback.callback(os.unlink, path)
            _filter_text_lines(in_prefix + ".bim", out_prefix + ".bim", kept)
            _filter_text_lines(in_prefix + ".fam", out_prefix + ".fam",
                               result.sample_index)
            # A fresh source over the surviving input columns, so the writer decodes
            # nothing it is about to discard.
            _write_bed_streaming(
                out_prefix + ".bed",
                _PlinkDosageSource(in_prefix, n_samples, n_total, kept),
                result.sample_index, chunk)
            if args.report:
                payload = {
                    "ldpred3_version": __version__,
                    "input": {"prefix": in_prefix, "n_variants": int(n_total),
                              "n_samples": int(n_samples)},
                    "screens": {"keep": args.keep, "autosome": bool(args.autosome),
                                "snps_only": bool(args.snps_only), "mind": args.mind,
                                "geno": args.geno, "maf": args.maf, "hwe": args.hwe,
                                "hwe_midp": bool(args.hwe_midp)},
                    "steps": [{"label": label, "n_variants": int(n_var),
                               "n_samples": int(n_smp)}
                              for label, n_var, n_smp in result.counts],
                    "output": {"prefix": out_prefix, "n_variants": int(kept.size),
                               "n_samples": int(result.sample_index.size)},
                }
                with open(args.report, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                    handle.write("\n")
            rollback.pop_all()
    except (OSError, ValueError) as exc:
        ap.error(f"failed writing {out_prefix}: {exc}")

    for label, n_var, n_smp in result.counts:
        print(f"  {label:<26} {n_var:>12,} variants  {n_smp:>9,} samples",
              flush=True)
    print(f"Wrote {out_prefix} with {kept.size:,} variants and "
          f"{result.sample_index.size:,} samples; allele order preserved")
    if args.report:
        print(f"Wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
