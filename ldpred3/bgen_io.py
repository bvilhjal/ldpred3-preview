"""
BGEN genotype reader (NumPy + stdlib ``zlib`` only).

Supports the common case found in UK-Biobank-style imputed data:

* BGEN **v1.2, layout 2**
* compression: **none** or **zlib** (zstd is not supported; the error names a
  recompression command)
* **biallelic, unphased, diploid** variants

For each variant the per-sample genotype probabilities ``(P(AA), P(AB), P(BB))``
are decoded and reduced to an A1 **dosage** ``2*P(AA) + P(AB)`` -- counting the
*first* listed allele, to match the PLINK reader's convention. Dosages are
continuous in ``[0, 2]``; missing samples become ``NaN``. The reader returns the
same :class:`~genotype_io.Genotypes` bundle as the PLINK reader, with a
``float32`` dosage matrix.

A restricted :func:`write_bgen` (integer dosages -> one-hot probabilities)
is provided so the format round-trips in tests without an external tool.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import struct
import warnings
import zlib

import numpy as np

from .genotype_model import VariantTable, SampleTable, Genotypes, _position_int
from .harmonize import _norm_chrom

__all__ = ["BgenDosageBlock", "iter_bgen_dosage", "read_bgen", "write_bgen"]

_MAGIC = b"bgen"


def _require_dosage_budget(n_samples, n_variants, *, path, live_bytes=0):
    """Check all eager dosage matrices that coexist during this allocation."""
    from ._memory_guard import (GIB, available_memory_bytes,
                                       dosage_matrix_bytes, memory_guard_reason)
    needed = live_bytes + dosage_matrix_bytes(n_samples, n_variants)
    available = available_memory_bytes()
    reason = memory_guard_reason(
        needed, available, 0.5,
        label=(f"eager BGEN dosage matrix for {n_samples:,} samples × "
               f"{n_variants:,} variants"),
        pool="available memory")
    if reason is None:
        return
    raise MemoryError(
        f"{reason}. Combined BGEN fit-and-score materialises float32 "
        f"dosage storage (~{needed / GIB:.1f} GiB at allocation) before LD, "
        "DENTIST, or the sampler. Build or reuse an LD cache, fit with "
        "`--ld-cache ... --no-score`, then score separately; or set "
        "LDPRED3_MEMORY_BYTES to the job allocation if the host total is "
        f"larger than the request. Source: {path}")

# Python cost of one positional placeholder identifier (string plus the
# references held by both identifier lists and the sample table), roughly.
_PLACEHOLDER_ID_BYTES = 100


def _require_placeholder_budget(n_samples, *, path):
    """Refuse a header sample count whose placeholder IDs will not fit.

    The count is an unchecked 32-bit header field; nothing else bounds it
    before the positional identifiers are built.
    """
    from ._memory_guard import available_memory_bytes, memory_guard_reason
    reason = memory_guard_reason(
        n_samples * _PLACEHOLDER_ID_BYTES, available_memory_bytes(), 0.5,
        label=f"placeholder sample identifiers for {n_samples:,} samples",
        pool="available memory")
    if reason is not None:
        raise MemoryError(
            f"{reason}. The BGEN header's sample count is implausible for this "
            f"host; check the file, or pass sample_path= / --sample. Source: {path}")


# One compact float32 input or output buffer for the dosage iterator. The
# iterator stages variant-major and transposes once, so its own peak is about
# twice this budget plus one decompressed variant. Downstream float64 scoring
# may retain the yielded output and allocate another 2x-sized block.
_STREAM_BUFFER_BYTES = 32_000_000


def _staged_columns(n_samples, capacity):
    if n_samples < 1000:
        return 0
    return min(capacity, max(1, min(256, 4_000_000 // (4 * n_samples))))


def _grown_capacity(capacity, n_variants):
    return min(n_variants, max(1, 2 * capacity))


def _eager_dosage_peak_bytes(n_samples, n_variants, capacity, selected):
    """Peak float32 dosage buffers for the selection seen on a metadata scan."""
    staging = _staged_columns(n_samples, capacity)
    # The decoded column and transpose stage coexist with both matrices during
    # growth. Final compaction releases the column and stage before copying.
    working = staging + int(selected > 0)
    peak = capacity + working
    if capacity != selected:
        # A tight memory guard can retry with an exact matrix and a one-column
        # iterator (previous output, staging buffer and newly decoded column).
        peak = max(peak, selected + min(selected, 2) + int(selected > 0))
    while capacity < selected:
        grown = _grown_capacity(capacity, n_variants)
        peak = max(peak, capacity + grown + working)
        capacity = grown
    if 0 < selected < capacity:
        peak = max(peak, capacity + selected)
    return 4 * n_samples * peak


@dataclass
class _BgenMetadata:
    """Metadata-only BGEN target with original variant-column positions."""

    variants: VariantTable
    samples: SampleTable
    source_index: np.ndarray
    n_total: int
    path: str
    alternate_id: np.ndarray
    eager_dosage_peak_bytes: int


@dataclass(frozen=True)
class BgenDosageBlock:
    """One file-ordered block from :func:`iter_bgen_dosage`.

    ``source_index`` contains raw zero-based BGEN variant positions and
    ``dosage`` is a C-contiguous ``(n_samples, n_variants)`` float32 matrix.
    Missing calls are ``NaN`` and non-missing values retain the BGEN dosage
    probabilities rather than being rounded to hard calls.
    """

    source_index: np.ndarray
    dosage: np.ndarray


@dataclass(frozen=True)
class _BgenHeader:
    n_variants: int
    n_samples: int
    compression: int
    sample_fid: list
    sample_iid: list


@dataclass(frozen=True)
class _BgenVariantRecord:
    index: int
    id: str
    alternate_id: str
    chrom: str
    pos: int
    alleles: tuple
    payload_length: int


def _read_exact(fh, n, path):
    raw = fh.read(n)
    if len(raw) != n:
        raise ValueError(f"{path}: truncated BGEN (wanted {n} bytes)")
    return raw


def _read_u16(fh, path):
    return struct.unpack("<H", _read_exact(fh, 2, path))[0]


def _read_u32(fh, path):
    return struct.unpack("<I", _read_exact(fh, 4, path))[0]


def _read_string(fh, path):
    return _read_exact(fh, _read_u16(fh, path), path).decode()


def _read_bgen_header(fh, path, sample_path):
    """Parse one header and leave ``fh`` at the first variant record."""
    offset = _read_u32(fh, path)
    header_len = _read_u32(fh, path)
    n_variants = _read_u32(fh, path)
    n_samples = _read_u32(fh, path)
    magic = _read_exact(fh, 4, path)
    if magic not in (_MAGIC, b"\x00\x00\x00\x00"):
        raise ValueError(f"{path}: not a BGEN file (bad magic {magic!r})")
    fh.seek(4 + header_len - 4)
    flags = _read_u32(fh, path)
    compression = flags & 0x3
    layout = (flags >> 2) & 0xF
    has_sample_ids = (flags >> 31) & 0x1
    if layout != 2:
        raise NotImplementedError(f"{path}: only BGEN layout 2 is supported")

    sample_fid = sample_iid = None
    if has_sample_ids:
        fh.seek(4 + header_len)
        _read_u32(fh, path)                  # sample-ID block length
        embedded_n = _read_u32(fh, path)
        if embedded_n != n_samples:
            raise ValueError(
                f"{path}: embedded sample count {embedded_n} does not match "
                f"BGEN header count {n_samples}")
        sample_iid = [_read_string(fh, path) for _ in range(embedded_n)]
        # A BGEN sample-identifier block has one identifier per person, unlike
        # Oxford .sample, which carries separate ID_1/ID_2 columns.
        sample_fid = list(sample_iid)
        if sample_path is not None:
            _read_sample_file(sample_path, n_samples)
            warnings.warn("BGEN has embedded sample IDs; the explicit .sample file "
                          "was validated but its IDs are ignored", UserWarning, stacklevel=3)
    if sample_iid is None:
        if sample_path is None:
            _require_placeholder_budget(n_samples, path=path)
        sample_fid, sample_iid = _read_sample_file(sample_path, n_samples)
    fh.seek(4 + offset)
    return _BgenHeader(
        n_variants=n_variants, n_samples=n_samples,
        compression=compression, sample_fid=sample_fid,
        sample_iid=sample_iid)


def _read_bgen_variant_record(fh, path, index):
    alternate_id = _read_string(fh, path)
    rsid = _read_string(fh, path)
    variant_id = rsid or alternate_id
    chrom = _read_string(fh, path)
    pos = _read_u32(fh, path)
    n_alleles = _read_u16(fh, path)
    alleles = tuple(
        _read_exact(fh, _read_u32(fh, path), path).decode()
        for _ in range(n_alleles)
    )
    payload_length = _read_u32(fh, path)
    return _BgenVariantRecord(
        index=index, id=variant_id, alternate_id=alternate_id,
        chrom=chrom, pos=pos, alleles=alleles,
        payload_length=payload_length)


def _read_bgen_payload_length(fh, path):
    """Skip one variant's metadata and return its probability payload length.

    Length fields are still validated by exact reads; the caller seeks over or
    reads the payload.
    """
    for _ in range(3):                         # variant ID, rsID, chromosome
        fh.seek(_read_u16(fh, path), 1)
    fh.seek(4, 1)                              # position
    n_alleles = _read_u16(fh, path)
    for _ in range(n_alleles):
        fh.seek(_read_u32(fh, path), 1)
    return _read_u32(fh, path)


def _read_bgen_dosage(fh, path, header, payload_length):
    payload = _read_exact(fh, payload_length, path)
    if header.compression != 0:
        if len(payload) < 4:
            raise ValueError(f"{path}: truncated BGEN probability block")
        expected = struct.unpack_from("<I", payload, 0)[0]
        payload = _decompress(header.compression, payload[4:], expected)
    return _decode_probs_to_dosage(payload, header.n_samples)


def _decompress(comp, raw, expected_len):
    """Inflate one compressed probability block (the caller skips ``comp == 0``)."""
    if comp == 1:
        out = zlib.decompress(raw)
        if len(out) != expected_len:
            raise ValueError(f"BGEN block decompressed to {len(out)} bytes, "
                             f"expected {expected_len} (corrupt block?)")
        return out
    if comp == 2:
        raise NotImplementedError(
            "this BGEN uses zstd (SNP block) compression, which is not currently "
            "supported. Recompress to zlib or no compression, e.g. "
            "`plink2 --bgen in.bgen ref-first --export bgen-1.2 bits=8 --out out` "
            "or `qctool -g in.bgen -og out.bgen -bgen-compression zlib`, then rerun.")
    raise ValueError(f"unknown BGEN compression flag {comp}")


def _decode_probs_to_dosage(block, n_samples):
    """Decode one layout-2 unphased diploid biallelic genotype block -> dosage."""
    if len(block) < 10 + n_samples:
        raise ValueError("truncated BGEN probability block")
    n = struct.unpack_from("<I", block, 0)[0]
    k = struct.unpack_from("<H", block, 4)[0]
    # bytes 6, 7 = min / max ploidy (unused: only diploid is supported);
    # the per-sample ploidy/missing bytes start at offset 8.
    if n != n_samples:
        raise ValueError("variant sample count disagrees with header")
    if k != 2:
        raise NotImplementedError("only biallelic variants are supported")
    ploidy_miss = np.frombuffer(block, np.uint8, count=n_samples, offset=8)
    off = 8 + n_samples
    phased = block[off]
    nbits = block[off + 1]
    off += 2
    if phased != 0:
        raise NotImplementedError("only unphased variants are supported")
    if not 1 <= nbits <= 32:
        # 0 would decode every sample to NaN, which the fit then imputes
        # away; the specification allows 1..32 bits per probability.
        raise ValueError(f"BGEN probability bit depth {nbits} is not in 1..32")
    ploidy = ploidy_miss & 0x3F
    missing = (ploidy_miss & 0x80) != 0
    # Missing samples still store ploidy-dependent probability fields. Skipping
    # their ploidy check would shift the next sample's decoding boundary.
    if np.any(ploidy != 2):
        raise NotImplementedError("only diploid samples are supported")

    n_values = 2 * n_samples            # (Z-1)=2 stored probs per sample
    max_probability = (1 << nbits) - 1
    byte_aligned = nbits in (8, 16)
    if byte_aligned:
        # Byte-aligned fast path (the common UK-Biobank encodings): read the
        # probability fields directly as unsigned little-endian integers instead
        # of unpacking every bit into a huge (n_values, nbits) matrix and doing a
        # matmul. Bit-for-bit identical to the generic path below.
        dt = np.uint8 if nbits == 8 else np.dtype("<u2")
        if (len(block) - off) // (nbits // 8) < n_values:
            raise ValueError("truncated BGEN probability block")
        ints = np.frombuffer(block, dtype=dt, count=n_values, offset=off)
    else:
        bits = np.unpackbits(
            np.frombuffer(block, np.uint8, offset=off), bitorder="little")
        need = n_values * nbits
        if bits.size < need:
            raise ValueError("truncated BGEN probability block")
        vals = bits[:need].reshape(n_values, nbits).astype(np.uint64)
        weights = (np.uint64(1) << np.arange(nbits, dtype=np.uint64))
        ints = vals @ weights
    pairs = ints.reshape(n_samples, 2)
    # The implicit third probability must be non-negative. Widen before
    # adding, then reuse the checked sum for the byte-aligned dosage.
    total = np.add(pairs[:, 0], pairs[:, 1], dtype=np.uint32 if byte_aligned else np.uint64)
    if np.any((total > max_probability) & ~missing):
        raise ValueError("BGEN genotype probabilities sum to more than one")
    if byte_aligned:
        # 2*pAA+pAB is exact in uint32 here; round the dosage once.
        total += pairs[:, 0]
        dosage = total.astype(np.float32) / np.float32(max_probability)
    else:
        probs = pairs.astype(np.float64) / float(max_probability)
        dosage = (2.0 * probs[:, 0] + probs[:, 1]).astype(np.float32)
    dosage[missing] = np.nan
    return dosage


def iter_bgen_dosage(path, source_index, *, sample_path=None, chunk=256):
    """Yield selected BGEN dosage columns in one memory-bounded file scan.

    Parameters
    ----------
    path : path-like
        BGEN v1.2/layout-2 file.
    source_index : array-like of int
        Strictly increasing, unique zero-based positions in the original BGEN
        variant stream. :class:`ldpred3.PreparedTarget` selections and
        :attr:`ldpred3.PRSResult.var_index` use this coordinate system.
    sample_path : path-like, optional
        Oxford ``.sample`` file when sample IDs are not embedded. It is checked
        while parsing the header, although yielded blocks contain dosages only.
    chunk : int, default 256
        Maximum selected variants per block. The effective width is also capped
        so each compact staging/output buffer is at most about 32 MB; this keeps
        the default safe for very large cohorts.

    Yields
    ------
    BgenDosageBlock
        File positions plus a C-contiguous float32 dosage matrix. The file is
        scanned once; unmatched probability blocks are seeked over and selected
        blocks are decoded exactly once. Workspace is
        ``O(n_samples * chunk)`` plus one compressed variant payload.

    Notes
    -----
    The iterator deliberately consumes raw file positions rather than IDs.
    Metadata matching belongs in :func:`ldpred3.prepare_target`; keeping that
    concern separate prevents every downstream score from rescanning and
    rematching the BGEN metadata.
    """
    if (not isinstance(chunk, (int, np.integer))
            or isinstance(chunk, (bool, np.bool_)) or chunk < 1):
        raise ValueError("chunk must be a positive integer")
    if isinstance(source_index, np.ndarray):
        raw_index = source_index
    else:
        try:
            raw_index = np.asarray(list(source_index))
        except TypeError:
            raw_index = np.asarray(source_index)
    if (raw_index.ndim != 1
            or not np.issubdtype(raw_index.dtype, np.integer)
            or np.issubdtype(raw_index.dtype, np.bool_)):
        raise ValueError("source_index must be a one-dimensional integer array")
    index = raw_index.astype(np.int64, copy=False)
    if np.any(index < 0):
        raise ValueError("source_index values must be non-negative")
    if index.size > 1 and np.any(index[1:] <= index[:-1]):
        raise ValueError("source_index must be strictly increasing and unique")

    with open(path, "rb") as fh:
        header = _read_bgen_header(fh, path, sample_path)
        if index.size and index[-1] >= header.n_variants:
            raise ValueError(
                f"source_index {int(index[-1])} is outside a BGEN with "
                f"{header.n_variants} variants")
        if index.size == 0:
            return

        selected_at = 0
        memory_width = max(
            1, _STREAM_BUFFER_BYTES // (np.dtype(np.float32).itemsize
                                       * max(header.n_samples, 1)))
        capacity = min(int(chunk), memory_width, index.size)
        # A decoded variant is contiguous. Stage in that native orientation,
        # then transpose/copy once per chunk. This avoids the expensive strided
        # C-order column stores that read_bgen's large-cohort path also avoids.
        stage = np.empty(
            (capacity, header.n_samples), dtype=np.float32, order="C")
        block_start = 0
        n_block = 0
        for variant_at in range(header.n_variants):
            payload_length = _read_bgen_payload_length(fh, path)
            if variant_at != index[selected_at]:
                fh.seek(payload_length, 1)
                continue

            stage[n_block] = _read_bgen_dosage(
                fh, path, header, payload_length)
            n_block += 1
            selected_at += 1
            complete = n_block == capacity or selected_at == index.size
            if complete:
                block_index = index[block_start:selected_at]
                block_dosage = np.ascontiguousarray(stage[:n_block].T)
                # Drop the staging reference before yielding so a consumer's
                # float64 preparation overlaps only the compact output, not two
                # compact matrices. The transpose copy's transient remains
                # bounded by two `_STREAM_BUFFER_BYTES` buffers.
                stage = None
                block_index.flags.writeable = False
                block_dosage.flags.writeable = False
                yield BgenDosageBlock(block_index, block_dosage)
                block_start = selected_at
                n_block = 0
                if selected_at == index.size:
                    return
                capacity = min(
                    int(chunk), memory_width, index.size - selected_at)
                stage = np.empty(
                    (capacity, header.n_samples), dtype=np.float32, order="C")


def _read_counted_bgen_subset(path, sample_path, wanted, wanted_pos):
    """Read an exact-sized result when a speculative allocation exceeds the budget."""
    metadata = read_bgen(path, sample_path, wanted, wanted_pos, metadata_only=True)
    n, m = len(metadata.samples), len(metadata.variants)
    _require_dosage_budget(n, m, path=path)
    dosage = np.empty((n, m), dtype=np.float32)
    offset = 0
    # One decoded column at a time keeps the retry's workspace independent of
    # panel width, including when the selected matrix just fits.
    for block in iter_bgen_dosage(path, metadata.source_index, sample_path=sample_path, chunk=1):
        dosage[:, offset] = block.dosage[:, 0]
        offset += 1
    return Genotypes(dosage=dosage, variants=metadata.variants, samples=metadata.samples,
                     source_index=metadata.source_index, n_total=metadata.n_total)


def read_bgen(path, sample_path=None, variant_ids=None, variant_positions=None,
              *, metadata_only=False):
    """Read a BGEN v1.2 (layout 2) file into a :class:`Genotypes` bundle.

    ``sample_path`` (an Oxford ``.sample`` file) supplies family/individual IDs
    from ``ID_1``/``ID_2`` when the BGEN itself has no embedded identifier block.

    ``variant_positions`` may accompany ``variant_ids``; variants matching
    either selector are decoded. Position matching uses the same chromosome
    normalisation as harmonisation, so coordinate fallback remains a single
    scan in the usual case. If a speculative allocation exceeds the dosage
    budget, count the matching records and decode an exact-sized selection.

    ``variant_ids`` (an iterable of rsIDs / variant IDs) keeps only the matching
    variants: the file is **streamed** — read incrementally and ``seek``-ed past
    the genotype block of every unwanted variant — so neither the whole file nor
    the unwanted probability blocks are ever held in memory. Reading the GWAS
    SNPs from a biobank-scale BGEN stays memory-bounded by the wanted subset.
    With ``metadata_only=True`` matching probability blocks are seeked over too;
    the returned private bundle has sample/variant tables and original BGEN
    column indices, but no dosage matrix.
    """
    return _read_bgen(path, sample_path, variant_ids, variant_positions,
                      metadata_only=metadata_only)


def _read_bgen(path, sample_path=None, variant_ids=None, variant_positions=None,
               *, metadata_only, deferred_alleles=None):
    """Prepared targets index unsupported records so selection can reject them."""
    if not isinstance(metadata_only, (bool, np.bool_)):
        raise ValueError("metadata_only must be a boolean")
    wanted = ({str(value) for value in variant_ids
               if str(value).strip() not in ("", ".")}
              if variant_ids is not None else None)
    wanted_pos = None
    if variant_positions is not None:
        wanted_pos = set()
        for chrom, pos in variant_positions:
            if str(chrom).strip():
                pos = _position_int(pos)
                if pos > 0:
                    wanted_pos.add((_norm_chrom(chrom), pos))
    keep_all = wanted is None and wanted_pos is None

    chrom, vid, posn, a1, a2, source_index = [], [], [], [], [], []
    alternate_id = []

    with open(path, "rb") as fh:                   # buffered: small reads are cheap
        header = _read_bgen_header(fh, path, sample_path)
        n_variants = header.n_variants
        n_samples = header.n_samples

        # IDs and coordinates usually describe the same requested variants, so
        # start at the larger selector cardinality rather than their sum. Grow
        # only if the selectors prove disjoint or metadata contains duplicates.
        capacity = (n_variants if keep_all else min(
            n_variants, max(len(wanted or ()), len(wanted_pos or ()))))
        if not metadata_only:
            try:
                _require_dosage_budget(n_samples, capacity, path=path)
            except MemoryError:
                if keep_all:
                    raise
                return _read_counted_bgen_subset(path, sample_path, wanted, wanted_pos)
        dosage = (None if metadata_only else
                  np.empty((n_samples, capacity), dtype=np.float32))
        n_kept = 0

        # Decoded columns are staged in a C-contiguous (CH, n_samples) buffer
        # and block-transposed into `dosage`: a direct `dosage[:, j] = col`
        # store strides n_variants*4 bytes and was 31-33% of read_bgen. CH is
        # a byte budget (a fixed 256 would stage ~500 MB at UK-Biobank sample
        # sizes; CH=64 captures ~90% of the win). Below ~1000 samples the
        # strided store is cheap, so tiny cohorts keep the direct path.
        stage_ch = 0 if metadata_only else _staged_columns(n_samples, capacity)
        stage = (np.empty((stage_ch, n_samples), dtype=np.float32)
                 if stage_ch else None)
        n_staged = 0
        stage_at = 0                               # first dosage column staged

        def _flush_stage():
            """Transpose staged columns into `dosage`. Must run before anything
            reads or reallocates `dosage`."""
            nonlocal n_staged
            if n_staged:
                dosage[:, stage_at:stage_at + n_staged] = stage[:n_staged].T
                n_staged = 0

        for v in range(n_variants):
            record = _read_bgen_variant_record(fh, path, v)
            keep = (keep_all
                    or (wanted is not None
                        and (record.id in wanted
                             or record.alternate_id in wanted))
                    or (wanted_pos
                        and (_norm_chrom(record.chrom), record.pos)
                        in wanted_pos))
            if keep:
                biallelic = len(record.alleles) == 2
                if not biallelic and deferred_alleles is not None and metadata_only:
                    deferred_alleles[v] = len(record.alleles)
                elif not biallelic:
                    raise NotImplementedError(
                        f"{path}: variant {v + 1} ({record.id!r}) has "
                        f"{len(record.alleles)} alleles; only biallelic variants "
                        "are supported. Split multiallelic records before "
                        "reading BGEN metadata or dosages.")
                if metadata_only:
                    fh.seek(record.payload_length, 1)
                else:
                    col = _read_bgen_dosage(
                        fh, path, header, record.payload_length)
                if not metadata_only and n_kept == capacity:
                    # Duplicate IDs/coordinates can match more rows than the
                    # selector cardinality: grow geometrically. Flushing first
                    # makes the copy below carry decoded, not uninitialised,
                    # columns.
                    _flush_stage()
                    new_capacity = _grown_capacity(capacity, n_variants)
                    try:
                        _require_dosage_budget(n_samples, new_capacity, path=path,
                                               live_bytes=dosage.nbytes)
                    except MemoryError:
                        # Discard the speculative buffer before re-reading. The
                        # actual union can still fit even when doubling cannot.
                        dosage = stage = col = None
                        return _read_counted_bgen_subset(path, sample_path, wanted, wanted_pos)
                    grown = np.empty((n_samples, new_capacity), dtype=np.float32)
                    grown[:, :n_kept] = dosage
                    dosage = grown
                    del grown
                    capacity = new_capacity
                if not metadata_only:
                    if stage is None:
                        dosage[:, n_kept] = col
                    else:
                        if n_staged == 0:
                            stage_at = n_kept
                        stage[n_staged] = col
                        n_staged += 1
                        if n_staged == stage_ch:
                            _flush_stage()
                    del col
                n_kept += 1
                vid.append(record.id); chrom.append(record.chrom)
                posn.append(record.pos)
                alternate_id.append(record.alternate_id)
                # Never present the first two alleles of a multiallelic
                # record as if they described a biallelic dosage.
                a1.append(record.alleles[0] if biallelic else "")
                a2.append(record.alleles[1] if biallelic else "")
                source_index.append(v)
            else:
                fh.seek(record.payload_length, 1)  # skip block, never read it
        # Seeking past EOF succeeds. A final skipped payload needs this
        # extent check because there is no subsequent record header to read.
        if fh.tell() > os.fstat(fh.fileno()).st_size:
            raise ValueError(f"{path}: truncated BGEN probability payload")

    # Load-bearing: without this the last partial batch is never written and
    # the returned matrix ends in undecoded columns.
    _flush_stage()
    stage = None
    assert n_staged == 0, "bgen: staged dosage columns were never flushed"
    if metadata_only:
        pass
    elif n_kept == 0:
        # Do not let a zero-width view retain an unmatched selector's allocation.
        dosage = np.empty((n_samples, 0), dtype=np.float32)
    elif n_kept != capacity:
        # Missing selectors make the upper bound loose. Compact once at the end;
        # the common full/all-found paths retain their single allocation.
        try:
            _require_dosage_budget(n_samples, n_kept, path=path, live_bytes=dosage.nbytes)
        except MemoryError:
            dosage = stage = None
            return _read_counted_bgen_subset(path, sample_path, wanted, wanted_pos)
        dosage = np.ascontiguousarray(dosage[:, :n_kept])

    samples = SampleTable(
        fid=np.array(header.sample_fid, dtype=object),
        iid=np.array(header.sample_iid, dtype=object),
        sex=np.zeros(n_samples, dtype=np.int64),
        pheno=np.full(n_samples, np.nan))
    alternate_id = np.asarray(alternate_id, dtype=object)
    variants = VariantTable(
        chrom=np.array(chrom, dtype=object),
        id=np.array(vid, dtype=object),
        cm=np.zeros(n_kept),
        pos=np.array(posn, dtype=np.int64),
        a1=np.array(a1, dtype=object),
        a2=np.array(a2, dtype=object),
        alternate_id=alternate_id)
    original = np.asarray(source_index, dtype=np.int64)
    if metadata_only:
        return _BgenMetadata(
            variants=variants, samples=samples, source_index=original,
            n_total=n_variants, path=str(path),
            alternate_id=alternate_id, eager_dosage_peak_bytes=_eager_dosage_peak_bytes(
                n_samples, n_variants, capacity, n_kept))
    return Genotypes(
        dosage=dosage, variants=variants, samples=samples,
        source_index=original, n_total=n_variants)


def _read_sample_file(sample_path, n_samples):
    if sample_path is None:
        # No embedded sample block and no .sample file (the standard UK Biobank
        # layout). Positional placeholders keep the read working, but they look
        # like real identifiers in the scores file and cannot be joined to a
        # phenotype -- say so rather than letting them pass for the real thing.
        warnings.warn(
            f"BGEN carries no embedded sample identifiers and no sample_path "
            f"was given; falling back to positional placeholders "
            f"sample_0..sample_{n_samples - 1}. These are row numbers, not "
            f"identifiers: pass sample_path= / --sample to join the scores to "
            f"a phenotype.", UserWarning, stacklevel=3)
        ids = [f"sample_{i}" for i in range(n_samples)]
        return ids, list(ids)
    fids, iids = [], []
    # UTF-8 with surrogate escapes, as PLINK .fam files are read.
    with open(sample_path, encoding="utf-8", errors="surrogateescape") as fh:
        lines = [ln.split() for ln in fh if ln.strip()]
    # Oxford .sample: 2 header rows, then ID_1 ID_2 ... per sample.
    for f in lines[2:]:
        fids.append(f[0])
        iids.append(f[1] if len(f) > 1 else f[0])
    if len(iids) != n_samples:
        raise ValueError(".sample file sample count disagrees with BGEN")
    return fids, iids


# --------------------------------------------------------------------------- #
# Minimal writer (integer dosages -> one-hot probabilities) for tests.
# --------------------------------------------------------------------------- #
def write_bgen(path, dosage, variants, samples, *, nbits=8, compression=1):
    """Write a restricted BGEN v1.2/layout-2 file (for tests / round-tripping).

    ``dosage`` counts A1 and must be integer 0/1/2 or NaN (missing); each call
    is encoded as one-hot genotype probabilities.
    """
    n_samples, n_variants = dosage.shape
    maxv = (1 << nbits) - 1

    sample_block = struct.pack("<I", n_samples)
    for iid in samples.iid:
        b = str(iid).encode()
        sample_block += struct.pack("<H", len(b)) + b
    sample_block = struct.pack("<I", len(sample_block) + 4) + sample_block

    variant_bytes = b""
    alternate = getattr(variants, "alternate_id", None)
    for v in range(n_variants):
        raw_alt = None if alternate is None else alternate[v]
        alt = b"" if raw_alt is None else str(raw_alt).encode()
        rs = str(variants.id[v]).encode()
        ch = str(variants.chrom[v]).encode()
        al1 = str(variants.a1[v]).encode()
        al2 = str(variants.a2[v]).encode()
        vb = (struct.pack("<H", len(alt)) + alt +
              struct.pack("<H", len(rs)) + rs +
              struct.pack("<H", len(ch)) + ch +
              struct.pack("<I", int(variants.pos[v])) +
              struct.pack("<H", 2) +
              struct.pack("<I", len(al1)) + al1 +
              struct.pack("<I", len(al2)) + al2)

        ploidy = np.full(n_samples, 2, dtype=np.uint8)
        col = dosage[:, v].astype(float)
        miss = ~np.isfinite(col) | (col < 0)
        ploidy[miss] |= 0x80
        # one-hot probs: dosage 2->(1,0), 1->(0,1), 0->(0,0); missing->(0,0)
        d = np.where(miss, 0, col).astype(int)
        p0 = (d == 2).astype(np.uint64) * maxv
        p1 = (d == 1).astype(np.uint64) * maxv
        vals = np.empty(2 * n_samples, dtype=np.uint64)
        vals[0::2] = p0
        vals[1::2] = p1
        bitrows = ((vals[:, None] >> np.arange(nbits, dtype=np.uint64)) & 1
                   ).astype(np.uint8)
        prob_bytes = np.packbits(bitrows.reshape(-1), bitorder="little").tobytes()

        block = (struct.pack("<I", n_samples) + struct.pack("<H", 2) +
                 bytes([2, 2]) + ploidy.tobytes() + bytes([0, nbits]) +
                 prob_bytes)
        if compression == 1:
            comp = zlib.compress(block)
            gb = struct.pack("<I", len(comp) + 4) + struct.pack("<I", len(block)) + comp
        else:
            gb = struct.pack("<I", len(block)) + block
        variant_bytes += vb + gb

    header = (struct.pack("<I", 20) + struct.pack("<I", n_variants) +
              struct.pack("<I", n_samples) + _MAGIC +
              struct.pack("<I", (1 << 31) | (2 << 2) | (compression & 0x3)))
    offset = len(header) + len(sample_block)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", offset))
        fh.write(header)
        fh.write(sample_block)
        fh.write(variant_bytes)
