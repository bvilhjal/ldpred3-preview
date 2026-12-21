"""The optional Hail boundary for :mod:`ldpred3.panukb`.

Hail reads its own format. The rest of the importer handles ordinary NumPy
arrays and local files, so transfers and cache assembly do not require Java.
"""

import gzip
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from .panukb import (_local, _lock, _read_json, _sha, create_plan, read_regions)


def runtime_options():
    cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    heap = os.environ.get("LDPRED3_HAIL_DRIVER_MEMORY", "2g")
    match = re.fullmatch(r"([1-9][0-9]*)([mg])", heap.lower())
    if cores < 1 or match is None:
        raise ValueError("Hail requires positive SLURM_CPUS_PER_TASK and driver memory such as 8g")
    heap_bytes = int(match[1]) * (2**20 if match[2] == "m" else 2**30)
    return cores, heap, heap_bytes


def init_hail():
    import hail as hl
    cores, heap, _ = runtime_options()
    scratch = Path(tempfile.gettempdir()).resolve()
    hl.init(master=f"local[{cores}]", default_reference="GRCh37", quiet=True,
            tmp_dir=str(scratch / "hail"), local_tmpdir=str(scratch),
            log=str(scratch / f"panukb-hail-{os.getpid()}.log"),
            spark_conf={"spark.driver.memory": heap,
                        "spark.local.dir": str(scratch),
                        "spark.driver.maxResultSize": "0"},
            idempotent=True)
    return hl


def _table_metadata(path):
    """Record the source format/version, without a second full table scan."""
    meta = path / "metadata.json.gz"
    with gzip.open(meta, "rt", encoding="utf-8") as handle:
        import json
        payload = json.load(handle)
    return {"path": str(path), "root_metadata_sha256": _sha(meta),
            "hail_version": payload.get("hail_version")}


def plan_from_hail(args):
    if not 0 < args.min_maf < 0.5 or not 0.8 <= args.min_info <= 1:
        raise ValueError("require 0 < min-maf < 0.5 and 0.8 <= min-info <= 1")
    if args.min_info > 0.8 and not args.variant_qc:
        raise ValueError("INFO stricter than the release filter requires --variant-qc")
    if args.variant_qc and args.min_info == 0.8:
        raise ValueError("--variant-qc is only used with --min-info greater than 0.8")
    index, work = _local(args.index), _local(args.work)
    regions = read_regions(_local(args.regions), args.chrom)
    matrix_metadata = _read_json(_local(args.matrix_metadata))
    with _lock(work / "plan.lock"):
        if (work / "plan.json").exists():
            raise ValueError("plan exists; use a new work directory to change inputs")
        hl = init_hail()
        ht = hl.read_table(str(index))
        if (set(ht.key) != {"locus", "alleles"}
                or ht.locus.dtype.reference_genome.name != "GRCh37"):
            raise ValueError("expected Pan-UKB locus/alleles keys on GRCh37")
        if not {"idx", "AF", "rsid"}.issubset(set(ht.row)):
            raise ValueError("Pan-UKB index requires idx, AF, and rsid")
        globals_ = hl.eval(ht.index_globals())
        if not {"pop", "n_samples"}.issubset(set(globals_)):
            raise ValueError("Pan-UKB index globals must include pop and n_samples")
        if globals_.pop != args.population or globals_.n_samples < 2:
            raise ValueError("index population/sample size does not match the request")
        ht = hl.filter_intervals(ht, [hl.parse_locus_interval(str(args.chrom), reference_genome="GRCh37")])
        source = {"matrix_url": f"https://pan-ukb-us-east-1.s3.amazonaws.com/ld_release/UKBB.{args.population}.ldadj.bm",
                  "index_url": f"s3://pan-ukb-us-east-1/ld_release/UKBB.{args.population}.ldadj.variant.ht",
                  "index": _table_metadata(index), "hail_reader_version": hl.__version__,
                  "regions_sha256": _sha(args.regions)}
        bases = hl.literal({"A", "C", "G", "T"})
        keep = hl.if_else(hl.len(ht.alleles) == 2,
                          bases.contains(ht.alleles[0]) & bases.contains(ht.alleles[1])
                          & (ht.alleles[0] != ht.alleles[1]), False)
        keep &= (ht.AF >= args.min_maf) & (ht.AF <= 1 - args.min_maf)
        if args.variant_qc:
            qc_path = _local(args.variant_qc)
            qc = hl.read_table(str(qc_path))
            if "info" not in qc.row:
                raise ValueError("variant QC table lacks the info column")
            keep &= qc[ht.key].info >= args.min_info
            source["variant_qc"] = _table_metadata(qc_path)
        stats = ht.aggregate(hl.struct(input_rows=hl.agg.count(),
                                       passing_rows=hl.agg.count_where(hl.or_else(keep, False))))
        ht = ht.filter(keep)
        # Export rather than collect millions of Python Row objects on the driver.
        ht = ht.key_by()
        ht = ht.select(idx=ht.idx, pos=ht.locus.position,
                                ref=ht.alleles[0], alt=ht.alleles[1], af=ht.AF,
                                rsid=hl.or_else(ht.rsid, ""))
        with tempfile.TemporaryDirectory(prefix="panukb-index-") as scratch:
            exported = str(Path(scratch) / "variants.tsv")
            ht.export(exported)
            import pandas as pd
            df = pd.read_csv(exported, sep="\t", keep_default_na=False,
                             dtype={"idx": "int64", "pos": "int64", "af": "float64",
                                    "ref": str, "alt": str, "rsid": str})
            variants = {k: df[k].to_numpy(dtype=str if k in ("ref", "alt", "rsid") else None)
                        for k in df.columns}
        source["selection_counts"] = dict(stats)
        return create_plan(work, variants, regions, matrix_metadata,
                           population=args.population, n_ref=int(globals_.n_samples),
                           chrom=args.chrom, source=source,
                           filters={"min_maf": args.min_maf, "min_info": args.min_info,
                                    "info_policy": "release_gt_0.8" if not args.variant_qc else "qc_ge_threshold",
                                    "variants": "biallelic_acgt_snps"},
                           max_block_variants=args.max_block_variants)


def matrix_reader(source_dir):
    init_hail()
    from hail.linalg import BlockMatrix
    matrix = BlockMatrix.read(str(_local(source_dir)))

    def read(indices):
        index = np.asarray(indices, dtype=np.int64).tolist()
        return matrix.filter(index, index).to_numpy()

    return read
