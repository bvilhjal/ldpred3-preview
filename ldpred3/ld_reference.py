"""Build a reusable LD reference from PLINK, without a GWAS or model fit.

The genotype source is read one block at a time. The output consists of an
NPZ variant map and its memory-mapped LD sidecars; keep these files together.
"""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
import csv
import os

import numpy as np

from . import __version__
from .genotype_io import _PlinkDosageSource, _read_plink_metadata
from .ld import (compute_ld_blocks, _block_bounds, _save_ld_blocks_mmap_stream,
                 _verify_genomic_order)
from .ld_repr import LowRankLD
from .prs import allele_frequency
from .reference_identity import build_argument, write_reference_record


def _read_block_map(path, variants):
    """Read exact BIM-order blocks, retaining only one integer group per SNP."""
    m = len(variants)
    if np.unique(variants.id).size != m:
        raise ValueError("--block-map requires unique SNP IDs in the PLINK BIM")
    groups = np.empty(m, dtype=np.int64)
    seen_blocks = set()
    current = current_chrom = None
    width = max_width = count = 0
    missing = {"", ".", "NA", "N/A", "NAN", "NONE", "NULL"}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = next(rows, [])
        if [field.strip() for field in header] != ["SNP", "BLOCK"]:
            raise ValueError("--block-map must be a TSV with header SNP\tBLOCK")
        for i, row in enumerate(rows):
            if len(row) != 2:
                raise ValueError(f"--block-map row {rows.line_num} needs SNP and BLOCK")
            snp, label = (field.strip() for field in row)
            if snp.upper() in missing or label.upper() in missing:
                raise ValueError(
                    f"--block-map row {rows.line_num} has a missing SNP ID or block label")
            if i >= m:
                raise ValueError("--block-map contains more rows than the PLINK BIM")
            if snp != str(variants.id[i]):
                raise ValueError(
                    f"--block-map row {rows.line_num} has SNP {snp!r}; expected "
                    f"{str(variants.id[i])!r} in exact PLINK BIM order")
            chrom = variants.chrom[i]
            if label != current:
                if label in seen_blocks:
                    raise ValueError(
                        f"--block-map block {label!r} is not contiguous; "
                        "block labels must be globally unique")
                seen_blocks.add(label)
                current, current_chrom, width = label, chrom, 0
            elif chrom != current_chrom:
                raise ValueError(f"--block-map block {label!r} crosses chromosomes")
            groups[i] = len(seen_blocks) - 1
            width += 1
            max_width = max(max_width, width)
            count += 1
    if count != m:
        raise ValueError(
            f"--block-map contains {count} rows; the PLINK BIM has {m}")
    return groups, len(seen_blocks), max_width


#: Default narrowest block eligible for an LR8 factor. Measured on realistic
#: LD at 200k-1M variants, LR8 fits 2.5-5.5x slower than D8 and builds 6-30x
#: slower for the same prediction r2, so the dense representation is preferred
#: wherever its memory is affordable. Blocks of a few thousand variants are
#: affordable dense (a 5,000-variant block is 25 MB as D8); the widest blocks
#: on an LD-informed partition are not, and those are what the factor is for.
LOWRANK_MIN_SIZE_DEFAULT = 5000


def main(argv=None):
    """Run ``ldpred3 ld-build``; ``argv`` excludes the subcommand name."""
    # prog is spelled out: dispatched by hand in cli.main, not an argparse
    # subparser, so the default would drop "ld-build" from usage and errors.
    ap = argparse.ArgumentParser(prog="ldpred3 ld-build",
                                 description=__doc__.splitlines()[0],
                                 allow_abbrev=False)
    ap.add_argument("--plink", required=True,
                    help="ancestry-matched PLINK reference prefix (.bed/.bim/.fam)")
    ap.add_argument("--out", required=True,
                    help="new LD cache path (.npz); refuses to overwrite")
    boundary = ap.add_mutually_exclusive_group()
    boundary.add_argument("--block-size", type=int,
                          help="maximum variants per chromosome-local block (default: 500)")
    boundary.add_argument("--block-map", metavar="FILE",
                          help="TSV with SNP and BLOCK columns in exact BIM order; "
                               "globally unique contiguous blocks are kept intact")
    ap.add_argument("--ncores", type=int, default=4,
                    help="maximum concurrent LD workspaces (default: 4)")
    ap.add_argument("--dense-tile-bytes", type=int, default=None,
                    help="aggregate float32 Gram-tile budget for D8 construction; "
                         "excludes genotype/output storage and LR8 factorization")
    layout = ap.add_mutually_exclusive_group()
    layout.add_argument("--ld-float32", action="store_true",
                        help="store D32 (dense float32) instead of the default D8")
    layout.add_argument("--ld-lowrank", action="store_true",
                        help="store LR8 (int8 low-rank factor + residual diagonal) "
                             "instead of the default D8: the memory-efficient "
                             "representation for wide blocks")
    ap.add_argument("--lowrank-variance", type=float, default=0.99,
                    metavar="FRACTION",
                    help="LR8 only: fraction of each block's spectrum to retain "
                         "(default: 0.99)")
    ap.add_argument("--lowrank-min-size", type=int, default=None,
                    metavar="INT",
                    help="LR8 only: narrowest block eligible for a factor; "
                         f"narrower blocks stay D8 (default: the smaller of "
                         f"--block-size and {LOWRANK_MIN_SIZE_DEFAULT}). Raise "
                         "it to keep the faster dense representation on "
                         "moderate blocks and pay LR8 only on the widest ones")
    ap.add_argument("--genome-build", type=build_argument, default=None,
                    metavar="GRCh37|GRCh38",
                    help="genome build of the reference panel's coordinates; "
                         "recorded in <out>.ldpred3-reference.json so a later "
                         "--sumstats-build can be checked against it")
    ap.add_argument("--ancestry", default=None, metavar="LABEL",
                    help="ancestry of the reference panel (EUR, AFR, EAS, ...), "
                         "recorded beside the build for consumers that need it")
    ap.add_argument("--no-ld-scores", action="store_true",
                    help="do not store panel LD scores in the cache; by default "
                         "they are computed as blocks stream past, so fits with "
                         "gc_correct/LDSC read them instead of recomputing them "
                         "in every process")
    args = ap.parse_args(argv)
    if args.dense_tile_bytes is not None:
        if args.dense_tile_bytes < 4:
            ap.error("--dense-tile-bytes must be at least 4")
        if args.ld_float32:
            ap.error("--dense-tile-bytes requires quantized D8 output")
    if args.lowrank_variance != 0.99 and not args.ld_lowrank:
        ap.error("--lowrank-variance applies only with --ld-lowrank")
    if not 0.0 < args.lowrank_variance <= 1.0:
        ap.error("--lowrank-variance must be in (0, 1]")
    if args.lowrank_min_size is not None and not args.ld_lowrank:
        ap.error("--lowrank-min-size applies only with --ld-lowrank")
    if args.lowrank_min_size is not None and args.lowrank_min_size < 1:
        ap.error("--lowrank-min-size must be positive")
    block_size = args.block_size if args.block_size is not None else 500
    if block_size < 1 or args.ncores < 1:
        ap.error("--block-size and --ncores must be positive")
    if os.path.exists(args.out):
        ap.error("--out already exists; reuse it with --ld-cache or choose a new path")

    variants, samples, index, n_total = _read_plink_metadata(args.plink)
    if len(samples) < 2 or len(variants) == 0:
        ap.error("LD construction needs at least two samples and one variant")
    # Blocks are cut in file order unless a map says otherwise; an unsorted
    # panel silently corrupts every default-built block. A block map keeps
    # its blocks intact, but fitting refuses an unsorted cache panel anyway
    # (the same check), so refuse it here rather than after the build.
    try:
        _verify_genomic_order(variants.chrom, variants.pos, variants.id,
                              label="LD panel")
    except ValueError as exc:
        ap.error(str(exc))
    if args.block_map:
        block_groups, n_blocks, max_width = _read_block_map(args.block_map, variants)
        block_size = max_width  # Never split a supplied block at the default 500.
        af_chunk_size = min(500, max_width)
    else:
        block_groups = variants.chrom
        widths = [stop - start for start, stop in _block_bounds(block_groups, block_size)]
        n_blocks, max_width = len(widths), max(widths)
        af_chunk_size = block_size
    source = _PlinkDosageSource(args.plink, len(samples), n_total, index)
    if args.ld_lowrank:
        representation = "LR8"
    elif args.ld_float32:
        representation = "D32"
    else:
        representation = "D8"
    # The smaller of the two: a flat LOWRANK_MIN_SIZE_DEFAULT against
    # `--block-size 500` would build no factors at all.
    lowrank_min_size = (min(block_size, LOWRANK_MIN_SIZE_DEFAULT)
                        if args.lowrank_min_size is None
                        else args.lowrank_min_size)
    ld_kw = ({"lowrank": True, "lowrank_variance": args.lowrank_variance,
              "lowrank_min_size": lowrank_min_size} if args.ld_lowrank else {})
    if args.dense_tile_bytes is not None:
        ld_kw["dense_tile_bytes"] = args.dense_tile_bytes
    print(f"LDpred3 {__version__}: {len(samples)} reference samples, "
          f"{len(variants)} variants; n_blocks={n_blocks}, max_block_size={max_width}, "
          f"ncores={args.ncores}, {representation} requested"
          + (f" for blocks >= {lowrank_min_size} variants, D8 below"
             if args.ld_lowrank else "")
          + "; streamed PLINK input",
          flush=True)
    af = allele_frequency(source, chunk_size=af_chunk_size)
    blocks = compute_ld_blocks(
        source, chrom=block_groups, block_size=block_size,
        ncores=args.ncores, quantize=not args.ld_float32,
        _iterator=True, **ld_kw)

    # A factor is retained only where it beats the dense block (rarely at small
    # --block-size), so tally what is really written, not what was requested.
    stored = {}

    def _counted(stream):
        for R, idx in stream:
            if isinstance(R, LowRankLD):
                key = "LR8" if R.is_int8 else "LR32"
            else:
                key = "D8" if getattr(R, "dtype", None) == np.int8 else "D32"
            stored[key] = stored.get(key, 0) + 1
            yield R, idx

    _save_ld_blocks_mmap_stream(
        args.out, _counted(blocks), variants.id, reference_af=af,
        n_ref=len(samples),
        counted_allele=variants.a1, other_allele=variants.a2,
        chrom=variants.chrom, pos=variants.pos,
        ld_scores=not args.no_ld_scores)
    layout = ", ".join(f"{n} {kind}" for kind, n in sorted(stored.items()))
    print(f"wrote {args.out} ({layout}); keep its LD sidecars in the same "
          "directory")
    if args.genome_build or args.ancestry:
        record = write_reference_record(
            args.out, genome_build=args.genome_build, ancestry=args.ancestry,
            source=os.path.basename(args.plink), labelled_by="ld-build")
        print(f"recorded genome build {args.genome_build or 'not given'}, "
              f"ancestry {args.ancestry or 'not given'} in {record}; keep it "
              "with the cache")
    else:
        print("NOTE: no --genome-build/--ancestry given, so the cache is "
              "unlabelled and --sumstats-build cannot be checked against it; "
              "record them with `ldpred3 ld-info --genome-build GRCh37 "
              f"--ancestry EUR {args.out}`.")
    if args.ld_lowrank and not any(k.startswith("LR") for k in stored):
        print("NOTE: no block was stored as a factor -- at this --block-size the "
              "low-rank form is larger than the dense block it would replace, so "
              "every block fell back to dense. LR8 pays off for wide blocks; "
              "raise --block-size or keep the D8 default.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
