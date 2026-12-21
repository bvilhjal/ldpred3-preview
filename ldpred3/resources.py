"""Per-phase resource predictions for ``--dry-run --resources``.

    Uses runtime guard formulas where available and estimates the other
    workspaces from input dimensions. ``overall_peak_bytes`` is the max phase
    (workspaces freed between phases). ``retention_upper_bytes`` allows for
    the sum of modeled workspaces. Each estimate names its ``basis`` so it
    can be audited against the allocations it describes.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from ._memory_guard import (GIB, available_memory_bytes,
                                   dosage_matrix_bytes)
from ._common import _integer_at_least
from ._numba import HAVE_NUMBA
from .methods import DEFAULT_AUTO_BURN_IN, DEFAULT_AUTO_NUM_ITER

__all__ = ["RunResourcePlan", "predict_run_resources", "ld_cache_block_stats",
           "format_resource_report"]

#: Process baseline: python + numpy + numba with the Gibbs kernels warmed
#: peaks at 143 MB RSS (measured on macOS arm64, py3.14), plus BLAS/OpenMP
#: thread layers and allocator slack; rounded up to 224 MiB.
_PROCESS_BASE_BYTES = 224 << 20

#: One raw sumstats row: six float64 columns plus id/chrom/pos/ea/oa Python
#: strings in object arrays (~60-70 B each with the pointer). Allowance, not a
#: calibration target — the archived cells measure build/fit phases.
_SUMSTATS_ROW_BYTES = 400

#: One genotype-table variant row (VariantTable object arrays: id, chrom,
#: alleles, plus int64 pos/cm and the harmonisation index space).
_VARIANT_ROW_BYTES = 300

#: Sampler state per fitted variant per *concurrently running* chain: six
#: float64 vectors (curr_beta, avg_beta, Rb, prev_mean and two kernel scratch
#: vectors) = 48 B, plus per-chain provenance/path arrays and allocator
#: slack. Matches the 87 B/variant/running-chain figure SMARTpred calibrated
#: against tracemalloc; rounded up to 88.
_SAMPLER_BYTES_PER_VARIANT_PER_CHAIN = 88

#: Transient dense float32 workspace per sweep worker: k_max^2 * 4. For
#: compact (int8/low-rank) blocks this is the dequantised sweep copy; the
#: archived scaling cells show dense-float32 runs holding about the same
#: per-worker amount (BLAS/float64 cast transients), so every representation
#: is charged one k_max^2 float32 workspace per concurrent worker.
_EXPANSION_ITEMSIZE = 4

#: Output-file row allowances (bytes per written row, header excluded).
_WEIGHTS_ROW_BYTES = 56          # ID CHR POS A1 A2 WEIGHT AF_REF SD_REF SD_SOURCE
_PGS_ROW_BYTES = 52              # rsID chr_name chr_position alleles weight AF
_SCORES_ROW_BYTES = 32           # FID IID PRS [Z PCT]
_DIAGNOSTICS_BYTES = 1 << 20

#: Itemsize of a stored LD payload element per representation kind.
_LD_PAYLOAD_BYTES = {"d32": 4, "float32": 4, "d8": 1, "int8": 1, "sd8": 1,
                     "lr8": 1, "lr32": 4, "mixed": 4}


@dataclass
class RunResourcePlan:
    """Everything a prediction needs — counts a dry run knows, no genotypes.

    ``ld_block_sizes`` / ``ld_payload_bytes`` describe the LD the fit will
    read: exact per-block sizes and payload when an ``--ld-cache`` exists (see
    :func:`ld_cache_block_stats`), else ``None`` and the predictor falls back
    to the ``block_size_cap`` bound for a fresh build.
    """

    n_sumstats_rows: int = 0
    n_reference_variants: int = 0      # target (or LD-prefix) variant rows
    n_fitted: int = 0                  # matched/harmonised variants (m)
    ncores: int = 1
    # LD source
    ld_cache: bool = False
    ld_block_sizes: np.ndarray = None
    ld_payload_bytes: int = None       # exact resident payload, if known
    ld_representation: str = "d8"      # d32|float32|d8|int8|sd8|lr8|lr32
    fresh_build: bool = False
    n_ref: int = None                  # LD individuals (fresh build)
    block_size_cap: int = 500
    ld_quantize: bool = True           # int8 storage for the fresh build
    ld_out: bool = False               # a fresh cache will be persisted
    subset_scratch: bool = False       # trait subsetting writes a scratch copy
    # QC
    dentist: bool | None = None  # conditional only in Auto shrink mode
    # Sampler / inference
    method: str = None                 # the fitted model, when known
    n_chains: int = 1
    concurrent_chains: int = None      # default: min(n_chains, max(ncores, 1))
    infer: bool = False
    infer_r2: bool = False
    keep_draws: int = 0
    num_iter: int = DEFAULT_AUTO_NUM_ITER
    burn_in: int = DEFAULT_AUTO_BURN_IN
    sample_every: int = None           # None: inference's automatic spacing
    stop_on_convergence: bool = False
    burnin_sample_every: int = 0
    dense_sampler: bool = False        # dense chains buffer draws in RAM
    # Scoring
    score: bool = False
    n_samples: int = 0
    score_chunk: int = 1000
    target_is_bgen: bool = False
    bgen_eager: bool = False           # in-sample BGEN dosages stay resident
    # Outputs
    write_weights: bool = False
    weights_format: str = "ldpred3"    # ldpred3|pgs
    write_scores: bool = False
    write_diagnostics: bool = False
    funct_annotations: dict = None    # headers of --annotations, including input dtype
    funct_learn: str = "eb"
    funct_learn_variance: bool = False
    funct_theta_every: int = 1
    ld_max_dense_block: int = None
    ld_max_factor_elements: int = None
    ld_has_lr8: bool = None
    n_ld_build_variants: int = None    # full library for a reference-wide export
    ld_shrink: bool = False            # a local shrink can turn D8 into D32
    ld_bgen_variants: int = None       # decoded columns before target/reference alignment
    ld_bgen_ref_flips: int = None      # recoded typed columns, external BGEN only
    ld_bgen_read_peak_bytes: int = None  # dosage buffers across decoding and compaction
    ld_likelihood: str = "report"
    g_sensitivity: bool = True
    ld_stream: bool = False           # shrink one fresh block as it is written


def ld_cache_block_stats(path):
    """Exact resident block geometry from metadata and bounded NPY headers.

    Reads no LD array values and creates no mappings. Dense arrays retain
    their stored dtype; low-rank residuals occupy float32 as in the loader.
    Correlations still need the fitting loader's full numerical validation.
    Also reports representation, largest dense and factor dimensions, and
    whether the payload uses memory-mapped sidecars.
    """
    from .ld import _read_ld_cache_headers
    _ids, _metadata, stats = _read_ld_cache_headers(path)
    return stats


def _payload_bound(m, k_cap, representation):
    """Upper bound on resident LD payload for a fresh build (Σk ≤ m, k ≤ cap).

    Σ k² is maximised when every block is full, giving cap·m element slots.
    Low-rank factors have at most k columns, with the representation's own
    itemsize. The exact figure needs the block split and retained ranks.
    """
    per = _LD_PAYLOAD_BYTES.get(representation.lower(), 1)
    slots = min(int(k_cap), max(1, int(m))) * max(0, int(m))
    auxiliary = 8 if representation.lower() == "lr8" else 4
    return int(slots) * per + max(0, int(m)) * auxiliary


def _ld_output_disk_bytes(payload, n_variants, n_blocks):
    """Approximate total cache size, including the variant map, scores and archive."""
    # The numerical payload has a geometry bound. ZIP members, variant
    # identifier lengths and metadata compression depend on the actual data.
    return int(payload * 1.05) + 64 * n_variants + 512 * n_blocks + (8 << 10)


def _phase(name, peak=0, scratch=0, disk=0, basis=""):
    return {"phase": name, "peak_bytes": int(peak), "scratch_bytes": int(scratch),
            "disk_bytes": int(disk), "basis": basis}


def _funct_annotation_work_bytes(p, m, columns, live_chains, groups):
    """Fit-time annotation caches and learner scratch over possible routes."""
    from .funct import (_DESIGN_CACHE_MAX_BYTES, _FUSED_REFRESH_MAX_K, _GRAM_CHUNK,
                        _GRAM_FLOAT32, _LOCKSTEP_BATCHED_UPDATES, _PROBIT_GRAM_MAX_BYTES,
                        _WIDE_ROWS_FUSED, _compact_candidate, _GRAM_PIPELINE_MIN_K,
                        _GRAM_PIPELINE_MIN_TILES, _GRAM_PIPELINE_MAX_BYTES)
    from ._funct_curvature import (SPARSE_MAX_BYTES, COMPACT_MAX_BYTES,
                                   _MOMENT_PART_MAX_BYTES, _MOMENT_PART_ROWS)
    from ._funct_execution import _LOCKSTEP_SLOTS

    rows = min(m, _GRAM_CHUNK)
    tile = 8 * rows * columns
    k = columns + 1                            # fit also has an intercept
    matrix = 8 * k * k
    eb = p.funct_learn == "eb"
    variance = p.funct_learn_variance
    batched = groups and eb and _LOCKSTEP_BATCHED_UPDATES and not variance
    singleton = p.n_chains % _LOCKSTEP_SLOTS == 1
    # Link/latent buffers and update temporaries, Hessians and their solves.
    learners = live_chains * ((16 + 16 * variance) * m + 4 * matrix + 128 * k)
    if not eb:
        learners += min(matrix, _PROBIT_GRAM_MAX_BYTES)

    # Wide streamed EB needs only its weighted tile. Narrow designs can
    # still need two tiles after constant columns drop out.
    narrow = 16 * rows * min(columns, _FUSED_REFRESH_MAX_K) * live_chains
    streamed = (2 if eb or variance else 1) * tile * live_chains
    if eb and not variance and _WIDE_ROWS_FUSED and _GRAM_FLOAT32:
        streamed = tile * live_chains
        if batched:
            # One standardized float32 tile and four weighted tiles per
            # group. A final singleton can need its own float64 tile.
            streamed = (4 * rows * columns * (1 + _LOCKSTEP_SLOTS) * groups
                        + tile * singleton)
        # A dense chain can overlap two tiles or hold a pair of line-search
        # vectors. The latter can also run after a batched Gram.
        extra = 16 * rows * live_chains if p.ncores > 1 else 0
        if (p.ncores >= 4 and columns >= _GRAM_PIPELINE_MIN_K
                and m >= _GRAM_CHUNK * _GRAM_PIPELINE_MIN_TILES):
            extra = max(extra, min(tile, _GRAM_PIPELINE_MAX_BYTES)
                        * (singleton if batched else live_chains))
        streamed = max(narrow, streamed + extra)

    cached_width = min(columns, _DESIGN_CACHE_MAX_BYTES // (8 * m))
    cached = (8 * m * cached_width + (tile * live_chains if eb or variance else 0)
              if cached_width > _FUSED_REFRESH_MAX_K else 0)
    if eb and _GRAM_FLOAT32 and columns > _FUSED_REFRESH_MAX_K:
        # A failed float32 Newton step retries with funct._eb_float64_gram:
        # a weighted tile of at most 4 MiB, row vectors and the k x k product
        # per chain, plus a standardized tile when the design is not cached.
        r = min(m, _GRAM_CHUNK, max(1, (8 << 20) // (16 * columns)))
        retry = 8 * (r * (columns + 12) + 2 * columns * columns) * live_chains
        streamed += retry + 8 * r * columns * live_chains
        if cached:
            cached += retry

    sparse = 0
    offsets = 8 * (m + 1)
    if eb and not variance and columns > _FUSED_REFRESH_MAX_K:
        # Sparsity is unknown before alignment and standardization. Allow
        # for the admitted CSR payload and packed float64 moment partials.
        index_bytes = 1 if columns <= 256 else 2 if columns <= 65_536 else 8
        if offsets < SPARSE_MAX_BYTES:
            sparse = min(SPARSE_MAX_BYTES, offsets + 16 * columns
                         + (8 + index_bytes) * (m * columns // 3))
        d = min(256, columns)
        if _compact_candidate(m, d) and offsets < COMPACT_MAX_BYTES:
            # Unknown density and binary mix. Allow every deviation to be
            # continuous, subject to the same absolute cap as the fitter.
            sparse = max(sparse, min(COMPACT_MAX_BYTES,
                                     offsets + 16 * d + 9 * (m * d // 3)))
        if m > _MOMENT_PART_ROWS:
            if batched:
                sparse += _MOMENT_PART_MAX_BYTES * groups
                sparse += _MOMENT_PART_MAX_BYTES // _LOCKSTEP_SLOTS * singleton
            else:
                sparse += _MOMENT_PART_MAX_BYTES // _LOCKSTEP_SLOTS * live_chains
    return max(tile, learners + max(cached, streamed, sparse))


def _funct_sampling_bytes(p, m, n_blocks, k_max):
    """Budget the two funct schedulers possible before the fit knows its LD cover."""
    from .funct import _funct_lockstep_available
    from ._funct_execution import (DEFAULT_LOCKSTEP_MAX_BYTES, _LOCKSTEP_SLOTS,
                                   _PIP_TRACE_MAX_SWEEPS, lockstep_geometry_bytes)
    from ._funct_sweep import _FACTOR_SCRATCH_ELEMENTS, _lowrank_chunk_jit

    n_chains = max(1, int(p.n_chains))
    ncores = max(1, int(p.ncores))
    columns = int(p.funct_annotations["columns"])
    variance = bool(p.funct_learn_variance)
    sweeps = int(p.num_iter) + int(p.burn_in)
    theta_every = int(p.funct_theta_every)
    chunk = min(theta_every, sweeps)
    traced = n_chains > 1
    # Both burn-in and retained paths reserve the full update count per
    # chain. Finalisation stacks them while the originals are still live.
    updates = sweeps // theta_every + 2
    paths = 8 * n_chains * (2 * sweeps + 4 * updates * (columns + 1) * (1 + variance))

    workers = p.concurrent_chains
    if workers is None:
        workers = min(n_chains, ncores) if hasattr(_lowrank_chunk_jit, "py_func") else 1
    # Currents, priors and moments including clipped-PIP temporaries,
    # full-size residual allowance, and per-block h2 paths and seeds.
    per_chain = (96 + 8 * variance) * m + n_blocks * (8 * chunk + 4)
    if traced:
        per_chain += (44 + 4 * min(_PIP_TRACE_MAX_SWEEPS, chunk)) * m
    ordinary = workers * per_chain + (80 * m if traced else 0)
    ordinary += _funct_annotation_work_bytes(p, m, columns, workers, 0)

    groups = 0
    grouped = 0
    has_lr8 = p.ld_has_lr8
    if has_lr8 is None:
        has_lr8 = p.ld_representation in ("lr8", "mixed")
    if has_lr8 and _funct_lockstep_available(n_chains):
        groups = min(ncores, (n_chains + _LOCKSTEP_SLOTS - 1) // _LOCKSTEP_SLOTS)
        live_chains = min(n_chains, _LOCKSTEP_SLOTS * groups)
        # Budget both schedules. Post-preflight filtering and actual factor
        # ranks can affect whether a group fits and how many run at once.
        group_state = lockstep_geometry_bytes(m, m, n_blocks, chunk, variance)
        grouped = min(DEFAULT_LOCKSTEP_MAX_BYTES, groups * group_state)
        grouped += _funct_annotation_work_bytes(p, m, columns, live_chains, groups)

    # Per block thread: vector workspaces and, for LR8, at most one widened
    # factor per ordinary worker. Allow both workspace types in mixed groups.
    factor_elements = p.ld_max_factor_elements
    if factor_elements is None:
        factor_elements = k_max * k_max
    factor = 4 * min(_FACTOR_SCRATCH_ELEMENTS, factor_elements) if has_lr8 else 0
    vector_bytes = (192 if groups else 64) * k_max * (1 + variance)
    kernels = ncores * (vector_bytes + 8 * chunk + factor)
    schedule = f"{workers} ordinary chain worker(s)"
    if groups:
        schedule += (f" or up to {groups} four-slot LR8 group(s) with a "
                     f"{DEFAULT_LOCKSTEP_MAX_BYTES >> 20} MiB state allowance")
    return max(ordinary, grouped) + kernels + paths, schedule, paths


def predict_run_resources(plan):
    """Per-phase peak-RAM / scratch / disk predictions for one planned run.

    Returns a dict with ``phases`` (list of :func:`_phase` dicts, run order),
    ``overall_peak_bytes``, ``retention_upper_bytes``, ``scratch_bytes``,
    ``disk_bytes`` and a ``host`` block (available memory, free scratch disk)
    for the CLI to compare against. Pure arithmetic; raises only on an
    internally inconsistent plan.
    """
    from .infer import _infer_r2_resource_estimate, _resolve_sample_every
    from .ld import _dense_ld_build_peak_bytes
    from .qc import _dentist_block_peak_bytes

    p = plan
    keep_draws = _integer_at_least("keep_draws", p.keep_draws, 0)
    m = max(0, int(p.n_fitted))
    build_count = (max(0, int(p.n_ld_build_variants))
                   if p.fresh_build and p.n_ld_build_variants is not None else m)
    sample_every = _resolve_sample_every(
        p.sample_every, p.num_iter, keep_draws=keep_draws,
        n_chains=p.n_chains, stop_on_convergence=p.stop_on_convergence)
    phases = []

    # --- LD geometry: exact from a cache, bounded for a fresh build ---------
    if p.ld_block_sizes is not None and len(p.ld_block_sizes):
        sizes = np.asarray(p.ld_block_sizes, dtype=np.int64)
        k_max = int(sizes.max())
        sum_k2 = int((sizes ** 2).sum())
        n_blocks = int(len(sizes))
        geom_basis = f"{n_blocks} cached blocks (k_max={k_max}, Σk²={sum_k2})"
    else:
        k_max = max(1, min(int(p.block_size_cap), max(1, build_count)))
        sum_k2 = k_max * build_count
        n_blocks = math.ceil(build_count / k_max)
        geom_basis = (f"{build_count:,} variants at --block-size {k_max} (block split unknown "
                      "before the build)")
    if p.ld_payload_bytes is not None:
        payload = int(p.ld_payload_bytes)
        payload_basis = f"exact cache payload ({geom_basis})"
    else:
        payload = _payload_bound(build_count, k_max, p.ld_representation)
        payload_basis = f"payload bound for {p.ld_representation} ({geom_basis})"
    build_width = k_max
    logical_payload = payload
    if str(p.ld_representation).lower() == "sd8":
        # Streamed caches are mmap'd sidecars: page rounding per block mapping
        # plus mapping overhead sit on top of the logical payload (the
        # archived SD8 fit cells run ~5% above their D8 twins).
        payload = int(payload * 1.05) + (48 << 20)
        payload_basis += " + 5% / 48 MiB mmap mapping allowance"

    base = _PROCESS_BASE_BYTES

    # --- 1. read & harmonise -------------------------------------------------
    harm = (int(p.n_sumstats_rows) * _SUMSTATS_ROW_BYTES
            + int(p.n_reference_variants) * _VARIANT_ROW_BYTES
            + m * 64)
    phases.append(_phase(
        "read & harmonise", base + harm,
        basis=(f"{int(p.n_sumstats_rows):,} sumstats rows x "
               f"{_SUMSTATS_ROW_BYTES} B + {int(p.n_reference_variants):,} "
               f"variant rows x {_VARIANT_ROW_BYTES} B (allowances) + process "
               f"base {base / GIB:.2f} GiB")))

    # --- 2. LD construction (fresh builds only) ------------------------------
    dosage_phase_start = len(phases)
    retained_bgen_bytes = 0
    build_bgen_bytes = qc_copy_bytes = 0
    build_ws = 0
    if p.fresh_build:
        n_ref = int(p.n_ref or 0)
        if n_ref > 0:
            build_ws = _dense_ld_build_peak_bytes(
                n_ref, k_max, bool(p.ld_quantize))
            ws_basis = (f"_dense_ld_build_peak_bytes(n_ref={n_ref}, "
                        f"k_max={k_max}, quantize={bool(p.ld_quantize)})")
        else:
            # No declared reference size: bound the standardisation stage with
            # the samples the run will read anyway.
            build_ws = 6 * max(1, int(p.n_samples or 1)) * k_max
            ws_basis = "6·n_samples·k_max standardisation bound (n_ref unknown)"
        workers = max(1, int(p.ncores))
        build_work_bytes = build_ws * workers
        bgen_basis = ""
        raw_bgen_rows = p.ld_bgen_variants
        if raw_bgen_rows is None and p.bgen_eager:
            raw_bgen_rows = build_count
        if raw_bgen_rows is not None:
            samples = n_ref or int(p.n_samples or 0)
            raw_bgen_bytes = dosage_matrix_bytes(samples, int(raw_bgen_rows))
            bgen_basis = " + BGEN source dosages"
            read_peak = p.ld_bgen_read_peak_bytes
            phases.append(_phase(
                "BGEN dosage matrix", base + (raw_bgen_bytes if read_peak is None else read_peak),
                basis=(f"eager LD source: {samples:,} samples x {raw_bgen_rows:,} "
                       "selected BGEN columns as float32. "
                       + ("Decoded matrix size only; selector metadata unavailable."
                          if read_peak is None else
                          "Includes the decoded column, transpose staging and "
                          "overlapping matrices during growth or compaction. "
                          "Probability decoding also uses record-dependent workspace."))))
            typed_bytes = dosage_matrix_bytes(samples, m)
            # A contiguous subset can keep the whole decoded allocation live.
            # Each irregular QC selection briefly also holds its replacement.
            qc_copy_bytes = typed_bytes
            build_bgen_bytes = raw_bgen_bytes
            if p.n_ld_build_variants is not None:
                # A full in-sample library in file order shares the source.
                # Otherwise the library or typed selection can be a separate
                # copy while the other still references the full allocation.
                wide_bytes = (0 if p.bgen_eager and build_count == raw_bgen_rows
                              else dosage_matrix_bytes(samples, build_count))
                build_bgen_bytes += max(typed_bytes, wide_bytes)
                bgen_basis += " and possible aligned dosage copy"
            # Export or a MAF-dependent fit can compute AF while LD is live.
            build_work_bytes = max(build_work_bytes, samples * build_count)
            bgen_basis += "; allow for the reference AF mask"
            if p.bgen_eager and p.score:
                retained_bgen_bytes = raw_bgen_bytes
            if p.ld_bgen_ref_flips is not None:
                # An irregular selection copies float32 columns. Each flip
                # can also hold x, 2-x, the where result, and its bool mask.
                align_ws = typed_bytes + 13 * samples * p.ld_bgen_ref_flips
                if p.n_ld_build_variants is not None:
                    # Typed LD remains live while the full intersection is
                    # oriented, before duplicate keys are dropped.
                    wide = min(raw_bgen_rows, p.n_reference_variants)
                    align_ws = max(align_ws, typed_bytes + 17 * samples * wide)
                phases.append(_phase(
                    "BGEN reference alignment", base + raw_bgen_bytes + align_ws,
                    basis=("source matrix plus possible selected float32 copies and "
                           "allele-recoding arrays; contiguous unflipped columns "
                           "share the source. A reference-wide export also retains "
                           "the typed selection while aligning the full panel.")))
            phases.append(_phase(
                "BGEN dosage QC", base + build_bgen_bytes + qc_copy_bytes,
                basis=("aligned dosage (including a possible source view) plus "
                       "a replacement float32 selection during filtering"
                       + (" while the reference-wide panel is live"
                          if p.n_ld_build_variants is not None else ""))))
        ld_disk = (_ld_output_disk_bytes(logical_payload, build_count, n_blocks)
                   if p.ld_out else 0)
        phases.append(_phase(
            "LD construction",
            base + payload + build_bgen_bytes + build_work_bytes,
            disk=ld_disk,
            basis=(f"accumulating payload ({payload_basis}) + {workers} "
                   f"concurrent block workspace(s) x {build_ws / GIB:.2f} GiB "
                   f"[{ws_basis}]"
                   + bgen_basis
                   + (f"; --ld-out ~{ld_disk / GIB:.2f} GiB including "
                      "estimated variant metadata and archive overhead"
                      if p.ld_out else "")
                   + ("; low-rank eigensolver route NOT covered by the dense "
                      "formula" if "lr" in str(p.ld_representation).lower()
                      else ""))))
        # Reference-wide LD can stay resident through a principal subset, but
        # a fitting worker can touch at most the trait's remaining variants.
        k_max = min(k_max, max(1, m))

    resident_base = base + retained_bgen_bytes
    # --- 3. DENTIST ----------------------------------------------------------
    high_g = p.method == "auto" and p.ld_likelihood == "shrink" and p.g_sensitivity
    d = min(keep_draws, int(p.n_chains) * math.ceil(int(p.num_iter) / sample_every))
    # A primary on the grid and the best completed alternative can overlap
    # the current fit. All use the caller's draw and inference settings.
    earlier_draws = 2 * 4 * m * d if high_g else 0
    if p.dentist and m:
        workers = max(1, int(p.ncores))
        per_worker = _dentist_block_peak_bytes(k_max)
        phases.append(_phase(
            "DENTIST", base + build_bgen_bytes + payload
            + max(per_worker * workers, qc_copy_bytes),
            basis=(f"resident LD ({payload_basis}) + {workers} worker(s) x "
                   f"{per_worker / GIB:.2f} GiB "
                   f"[_dentist_block_peak_bytes(k_max={k_max}) = 5.2 x 4k²]"
                   + ("; BGEN dosage remains live; a replacement selection can "
                      "peak after the workers finish" if qc_copy_bytes else ""))))

    source_payload = payload
    if p.ld_shrink and build_count:
        # _ridge_block holds a float64 working block while the float32
        # results accumulate beside the source. LR8 reuses U and only
        # replaces the residual, unless subsetting can force dense blocks.
        streamed = p.fresh_build and p.ld_stream
        factor_only = (p.ld_representation == "lr8" and p.ld_cache
                       and p.ld_block_sizes is not None
                       and m == sum(p.ld_block_sizes) and not p.dentist)
        if factor_only:
            extra, work = 4 * m, 16 * build_width
            detail = "shared LR8 factors and replacement residuals"
        else:
            extra = 4 * min(sum_k2, build_count * build_width)
            if p.ld_representation in ("lr32", "mixed"):
                extra += 4 * build_count
            work = 8 * build_width**2
            detail = "float32 fitting copy bound and one float64 block"
        if streamed:
            work += 4 * build_width**2
            detail = "one source and float64 working block at a time during export"
        else:
            payload += extra
            payload_basis += " + spectrally shrunk LD"
        phases.append(_phase(
            "LD spectral shrinkage", base + build_bgen_bytes + harm + payload + work,
            basis=f"resident inputs and LD + {detail}"))

    if p.ld_likelihood != "off" and m:
        # Contrast space has one dimension per window. Bound rank by block
        # width when only the nominal representation is known.
        from .ld_likelihood import _workspace_bytes
        lowrank = p.ld_representation in ("lr8", "lr32", "mixed")
        rank = k_max if lowrank else 0
        workers = min(n_blocks, max(1, int(p.ncores)))
        workspace = workers * _workspace_bytes(k_max, rank)
        phases.append(_phase(
            "LD likelihood", base + build_bgen_bytes + payload + workspace,
            basis=f"resident LD and up to {workers} projected covariance workspaces "
                  "at 128 variants per window"))
        if p.ld_likelihood == "shrink":
            # The input cache is immutable. Budget for a private D32 copy
            # or a compact factor of at most full rank, plus a working block.
            elements = min(sum_k2, m*k_max)
            extra = 4 * elements + 8 * m
            payload += extra
            payload_basis += " + upper bound for likelihood-shrunk LD"
            if high_g and p.dentist is None:
                workers = min(n_blocks, max(1, int(p.ncores)))
                phases.append(_phase(
                    "DENTIST", resident_base + payload + 4 * m * d
                    + max(workers * _dentist_block_peak_bytes(k_max), qc_copy_bytes),
                    basis=f"conditional G > 5 screen on shrunk LD with up to {workers} workers"))
            phases.append(_phase(
                "LD likelihood shrinkage", base + build_bgen_bytes + payload + 8*k_max*k_max,
                basis="resident and fitting LD plus a float64 block"))

    # --- 4. Gibbs sampling ---------------------------------------------------
    if p.concurrent_chains is None:
        concurrent = min(max(1, int(p.n_chains)), max(1, int(p.ncores)))
    else:
        concurrent = max(1, int(p.concurrent_chains))
    expansion = int(p.ncores) * k_max * k_max * _EXPANSION_ITEMSIZE
    funct_shared_bytes = 0
    if p.method == "funct" and m and p.funct_annotations is not None:
        anno = p.funct_annotations
        columns, itemsize = anno["columns"], anno["itemsize"]
        aligned = m * columns * itemsize
        if anno["panel_bytes"] is not None:
            read_ws = anno["panel_bytes"] + 8 * min(m, 8192) * columns + 16 * m
            read_basis = "full panel payload and alignment buffers"
        else:
            read_ws = 160 * m + 8 * min(m, 8192) * columns
            read_basis = "text ID index and alignment buffers"
        fit_base = resident_base + payload + harm + aligned
        funct_shared_bytes = harm + aligned
        design_basis = f"{m:,} rows x up to {columns} float{8 * itemsize} columns (includes missing indicator)"
        phases.append(_phase(
            "annotation alignment", fit_base + read_ws,
            basis=f"resident inputs and LD + {design_basis} + {read_basis}"))

        dense_max = p.ld_max_dense_block
        if dense_max is None:
            dense_max = 0 if p.ld_representation in ("lr8", "lr32") else k_max
        factor_max = p.ld_max_factor_elements
        if factor_max is None:
            factor_max = k_max**2 if p.ld_representation in ("lr8", "lr32", "mixed") else 0
        # The support check is serial before chains start. Dense singular
        # blocks can need eigenvectors. Only zero-residual LR rows can
        # require widening and a least-squares solve.
        validation = max(40 * dense_max**2, 32 * factor_max)
        phases.append(_phase(
            "LD likelihood checks", fit_base + validation,
            basis=("resident inputs, LD and aligned annotations + serial float64 "
                   f"spectrum/support allowance ({dense_max:,} maximum dense block size, "
                   f"{factor_max:,} maximum factor entries). "
                   "The factor allowance assumes zero-residual rows may need a solve.")))
        ws, schedule, paths = _funct_sampling_bytes(p, m, n_blocks, k_max)
        phases.append(_phase(
            "sampling", fit_base + ws,
            basis=(f"resident inputs and LD ({payload_basis}) + {design_basis} + "
                   f"{p.funct_learn}{' with variance learning' if p.funct_learn_variance else ''} "
                   "annotation cache/CSR and update workspaces + sampler, PIP and seed state "
                   f"for {schedule} + {paths / GIB:.3f} GiB scalar paths "
                   "and bounded per-thread block scratch. "
                   "Planning estimate from dimensions and options.")))
    else:
        sampler = m * _SAMPLER_BYTES_PER_VARIANT_PER_CHAIN * concurrent
        partial = (" Annotation dimensions are required to include funct "
                   "workspaces and chain groups." if p.method == "funct" and m else "")
        if high_g:
            from .diagnostics import _G_GRID
            sampler += 8 * m * len(_G_GRID) + earlier_draws
            partial += (f" Up to {len(_G_GRID)} serial high-G refits reuse the LD "
                        "workspace and retain one float64 weight per variant per fit."
                        + (" Includes up to two earlier draw sets." if d else ""))
        phases.append(_phase(
            "sampling", resident_base + payload + sampler + expansion,
            basis=(f"resident LD ({payload_basis}) + {concurrent} concurrent "
                   f"chain(s) x m x {_SAMPLER_BYTES_PER_VARIANT_PER_CHAIN} B "
                   f"sampler state + {int(p.ncores)} sweep worker(s) x k_max² x "
                   f"{_EXPANSION_ITEMSIZE} B transient block workspace.{partial}")))

    if m and (p.infer or (p.method == "auto" and p.n_chains > 1)):
        from .infer import _FITTED_RANGE_WORK_BYTES
        # All completed vectors and scalar paths survive until pooling.
        # Allow h2, p, alpha, variance, expected h2 and causal counts.
        chains = int(p.n_chains)
        paths = 6 * 8 * chains * (int(p.burn_in) + int(p.num_iter))
        effects = 8 * m * chains
        grams = 8 * n_blocks * chains**2
        # _fitted_block_bytes at full rank. The block pass finishes before
        # block_grams[:, selected][:, :, selected] makes two indexing copies.
        workers = min(n_blocks, max(1, int(p.ncores)))
        block_work = workers * (32 * chains * k_max
                                + min(_FITTED_RANGE_WORK_BYTES, 8 * k_max**2))
        selection = 8 * m + 2 * grams  # pooled mean and every chain retained
        phases.append(_phase(
            "Auto chain filtering", resident_base + harm + payload + earlier_draws
            + effects + paths + grams + max(block_work, selection),
            basis=(f"resident inputs and LD + {chains} completed effect vectors "
                   f"and scalar paths + {n_blocks} block Gram matrices of "
                   f"{chains} x {chains} doubles + larger of block work and "
                   "pooling with both selection copies (all chains kept)")))

    # --- 5. cross-draw r2 diagnostic (multi-chain inference with draws) ------
    if p.infer and (p.infer_r2 or keep_draws) and m:
        est = _infer_r2_resource_estimate(
            m, int(p.n_chains), int(p.num_iter), sample_every,
            sample_itemsize=4,
            dense_ncores=(int(p.ncores) if p.dense_sampler else 0),
            burn_in=int(p.burn_in),
            burnin_sample_every=int(p.burnin_sample_every),
            estimate_r2=bool(p.infer_r2))
        phases.append(_phase(
            "cross-draw r2 diagnostic" if p.infer_r2 else "effect draw scratch",
            resident_base + payload + est["memory_peak_bytes"] + earlier_draws,
            scratch=est["disk_required_bytes"],
            basis=("resident LD + _infer_r2_resource_estimate("
                   f"m={m}, chains={int(p.n_chains)}, num_iter="
                   f"{int(p.num_iter)}, sample_every={sample_every}, "
                   f"burn_in={int(p.burn_in)}): "
                   f"{est['sample_scratch_bytes'] / GIB:.2f} GiB of float32 "
                   f"draws, {est['cross_matrix_bytes'] / GIB:.2f} GiB of raw "
                   "cross matrices; the same estimate the run-time guard "
                   + ("enforces (1.25x page cache, 4x cross, 64 MiB headroom)"
                      if p.infer_r2 else
                      "enforces (streamed draw sinks reserve disk; dense saved "
                      "draws retain their RAM allowance; 64 MiB headroom)"))))

    # Selection materializes the retained float32 matrix before fitting
    # returns and LD is released, even without scoring or the r2 diagnostic.
    if keep_draws and m:
        phases.append(_phase(
            "kept effect draws", resident_base + payload + 4 * m * d + earlier_draws,
            basis=(f"resident LD ({payload_basis}) + up to {d} retained "
                   "float32 effect draws x fitted variants"
                   + (" and two earlier draw sets" if high_g else ""))))

    # --- 6. scoring ----------------------------------------------------------
    if p.score and p.n_samples:
        score_chunk = min(max(m, 1), max(1, int(p.score_chunk)))
        eager_score_bytes = (dosage_matrix_bytes(int(p.n_samples), m)
                             if p.bgen_eager and not retained_bgen_bytes else 0)
        if p.target_is_bgen and p.bgen_eager:
            # Fancy-indexed or sliced BGEN columns can be non-C-contiguous.
            # Folded scoring copies one float32 chunk; without Numba, the
            # previous float64 chunk can overlap the next one and its masks.
            item_bytes = 4 if HAVE_NUMBA else (18 if m > score_chunk else 10)
            score_ws = (eager_score_bytes + item_bytes * int(p.n_samples) * score_chunk
                        + 96 * m + 16 * int(p.n_samples))
            score_basis = (f"resident eager BGEN dosages + bounded scoring chunk "
                           f"({score_chunk} columns, {item_bytes} B per dosage) "
                           "and score/moment vectors")
        elif p.target_is_bgen or not HAVE_NUMBA:
            score_ws = int(p.n_samples) * score_chunk * 4 * 2 + m * 8
            score_basis = (f"streamed scoring: n_samples x chunk"
                           f"({score_chunk}) float32 workspace x 2 + "
                           "float64 weights")
        else:
            score_ws = -(-int(p.n_samples) // 4) * score_chunk + m * 8
            score_basis = (f"streamed scoring: packed BED chunk({score_chunk}) "
                           "+ float64 weights")
        phases.append(_phase(
            "scoring", resident_base + score_ws,
            basis=f"LD released after fitting; {score_basis}"))
        if keep_draws:
            from .scoring import _DRAW_SCORE_ACC_BYTES, _draw_score_workspace_bytes
            draw_ws = _draw_score_workspace_bytes(
                int(p.n_samples), d, score_chunk)
            accumulator = 8 * int(p.n_samples) * d
            mapped = (accumulator if not p.bgen_eager
                      and accumulator > _DRAW_SCORE_ACC_BYTES else 0)
            phases.append(_phase(
                "posterior score SD",
                resident_base + eager_score_bytes + 4 * m * d + draw_ws + mapped,
                scratch=mapped,
                basis=(f"LD released after fitting; {d} retained float32 effect draws + "
                       "bounded score heap, product/reduction workspace and dosage chunk"
                       + ("; includes the full mapped score accumulator's possible "
                          "residency and scratch" if mapped else ""))))

    # --- 7. outputs (disk only) ----------------------------------------------
    out_disk = 0
    out_parts = []
    if p.ld_cache and p.ld_out:
        # A principal subset can expand an LR8 block to float32 when fewer
        # rows survive than its rank. Local shrinkage can likewise expand D8.
        d8 = p.ld_representation in ("d8", "int8", "sd8") and not p.ld_shrink
        export_kind = "d8" if d8 else "d32"
        export_payload = _payload_bound(m, k_max, export_kind)
        if p.ld_payload_bytes is not None:
            expansion = 1 if d8 or p.ld_representation in ("d32", "float32", "lr32") else 4
            export_payload = min(export_payload, expansion * logical_payload)
        out_disk += _ld_output_disk_bytes(export_payload, m, min(n_blocks, m))
        out_parts.append(f"LD cache export over up to {m:,} fitted rows "
                         f"({export_kind.upper()} numerical payload bound plus "
                         "estimated variant metadata and archive overhead)")
    if p.write_weights:
        per = (_PGS_ROW_BYTES if str(p.weights_format).lower() == "pgs"
               else _WEIGHTS_ROW_BYTES)
        out_disk += m * per
        out_parts.append(f"weights {m:,} rows x {per} B")
    if p.write_scores and p.n_samples:
        out_disk += int(p.n_samples) * _SCORES_ROW_BYTES
        out_parts.append(f"scores {int(p.n_samples):,} rows x "
                         f"{_SCORES_ROW_BYTES} B")
    if p.write_diagnostics:
        out_disk += _DIAGNOSTICS_BYTES
        out_parts.append("diagnostics ~1 MB")
    if out_parts:
        phases.append(_phase("outputs", disk=out_disk,
                             basis="; ".join(out_parts)))

    # --- scratch: trait subsetting of a cache + r2 draws ---------------------
    scratch_total = sum(ph["scratch_bytes"] for ph in phases)
    if p.subset_scratch and p.ld_cache:
        # _DiskSubsetWriter copies the trait-intersected blocks to a temp dir.
        sub = int(source_payload * 1.05)
        scratch_total += sub
        phases.append(_phase(
            "LD trait subsetting", peak=base + source_payload, scratch=sub,
            basis=("scratch copy of the trait-intersected cache blocks "
                   "(_DiskSubsetWriter free-space preflight)")))

    overall = max((ph["peak_bytes"] for ph in phases), default=base)
    funct_phases = ("annotation alignment", "LD likelihood checks", "sampling")
    # Count the resident genotypes once while summing transient workspaces.
    workspaces = sum(max(0, ph["peak_bytes"]
                          - (resident_base if i >= dosage_phase_start else base)
                          - (0 if ph["phase"] in ("scoring", "posterior score SD")
                             else payload)
                          - (funct_shared_bytes if ph["phase"] in funct_phases else 0))
                     for i, ph in enumerate(phases))
    try:
        available = available_memory_bytes()
    except (OSError, ValueError):
        available = None
    try:
        import shutil
        import tempfile
        free_disk = int(shutil.disk_usage(
            os.environ.get("TMPDIR") or tempfile.gettempdir()).free)
    except (OSError, ValueError):
        free_disk = None

    return {
        "phases": phases,
        "overall_peak_bytes": int(overall),
        "retention_upper_bytes": int(resident_base + payload + funct_shared_bytes + workspaces),
        "scratch_bytes": int(scratch_total),
        "disk_bytes": int(scratch_total
                          + sum(ph["disk_bytes"] for ph in phases)),
        "ld_payload_bytes": int(payload),
        "ld_payload_basis": payload_basis,
        "host": {
            "available_memory_bytes": available,
            "free_scratch_disk_bytes": free_disk,
            "memory_pool_fraction": 0.5,   # the guards' default share
        },
    }


def format_resource_report(prediction):
    """Human-readable lines for the CLI ``--dry-run --resources`` report."""
    lines = []
    host = prediction["host"]
    avail = host.get("available_memory_bytes")
    free = host.get("free_scratch_disk_bytes")
    for ph in prediction["phases"]:
        parts = [f"  {ph['phase']:<20}"]
        if ph["peak_bytes"]:
            parts.append(f"peak {ph['peak_bytes'] / GIB:7.2f} GiB")
        else:
            parts.append(f"peak {'—':>7}")
        if ph["scratch_bytes"]:
            parts.append(f"scratch {ph['scratch_bytes'] / GIB:6.2f} GiB")
        if ph["disk_bytes"]:
            parts.append(f"disk {ph['disk_bytes'] / GIB:6.2f} GiB")
        lines.append("  ".join(parts))
        lines.append(f"      basis: {ph['basis']}")
    lines.append("")
    frac = host.get("memory_pool_fraction", 0.5)
    overall = prediction["overall_peak_bytes"]
    upper = prediction["retention_upper_bytes"]
    lines.append(f"  predicted run peak: {overall / GIB:.2f} GiB "
                 f"(max over phases; freed workspaces returned)")
    lines.append(f"  retention upper bound: {upper / GIB:.2f} GiB "
                 "(nothing freed is returned)")
    if avail:
        budget = int(avail * frac)
        verdict = ("modeled peak and retention within budget" if upper <= budget else
                   "modeled peak above budget" if overall > budget else
                   "modeled peak within budget if workspaces are returned")
        lines.append(f"  host memory pool: {avail / GIB:.2f} GiB available; "
                     f"reference guard share {frac:.0%} = {budget / GIB:.2f} GiB -> "
                     f"{verdict}")
    else:
        lines.append("  host memory pool: unknown (no Slurm/cgroup/physical "
                     "limit readable)")
    if free is not None:
        need = prediction["disk_bytes"]
        lines.append(f"  scratch+output disk need: {need / GIB:.2f} GiB vs "
                     f"{free / GIB:.2f} GiB free at TMPDIR"
                     + ("  -> OVER" if need > 0.9 * free else ""))
    return lines
