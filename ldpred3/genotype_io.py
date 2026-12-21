"""
Genotype file readers for the PRS pipeline (NumPy-only, no third-party deps).

Currently implemented:

* PLINK 1 binary filesets (``.bed`` / ``.bim`` / ``.fam``) -- the de-facto
  standard hard-call genotype format, and what ``bigsnpr`` ingests.

The reader returns a :class:`Genotypes` bundle: a dosage matrix of shape
``(n_samples, n_variants)`` plus aligned variant and sample tables. Dosages
count the **A1 allele** (the 5th column of the ``.bim``); missing calls are
encoded as ``-1``. Effect-allele alignment against GWAS summary statistics is
handled later, during harmonisation, so this layer stays a faithful, lossless
view of the file.

A minimal :func:`write_plink` is included so the format can be round-tripped in
tests without an external PLINK install.
"""

from __future__ import annotations

import contextlib
import itertools
import os
from pathlib import Path
import shutil
import stat
import tempfile
import warnings

import numpy as np

from .genotype_model import VariantTable, SampleTable, Genotypes, _position_int
from ._numba import HAVE_NUMBA
from .harmonize import _norm_chrom, _query_locus, _rows
from .prs import _packed_allele_frequency, allele_frequency

__all__ = [
    "VariantTable",
    "SampleTable",
    "Genotypes",
    "read_bim",
    "read_fam",
    "read_bed",
    "read_plink",
    "write_plink",
    "strip_ext",
]

# PLINK 1 .bed magic number and SNP-major mode byte.
_BED_MAGIC = bytes([0x6C, 0x1B])
_BED_SNP_MAJOR = 0x01

# Decode table: a packed 2-bit PLINK code -> A1 dosage.
#   0b00 = homozygous A1      -> 2
#   0b01 = missing            -> -1
#   0b10 = heterozygous       -> 1
#   0b11 = homozygous A2      -> 0
_CODE_TO_DOSAGE = np.array([2, -1, 1, 0], dtype=np.int8)
# Reverse map (A1 dosage + missing) -> 2-bit code, for writing.
_DOSAGE_TO_CODE = {2: 0b00, 1: 0b10, 0: 0b11, -1: 0b01}

# Same map as a lookup table indexed by ``dosage + 1``, so a whole dosage
# matrix can be coded in one gather.
_CODE_LUT = np.zeros(4, dtype=np.uint8)
for _d, _c in _DOSAGE_TO_CODE.items():
    _CODE_LUT[_d + 1] = _c

# (256, 4) lookup: each byte holds 4 samples, sample 0 in the lowest two bits.
_BYTE_TO_DOSAGES = np.empty((256, 4), dtype=np.int8)
for _b in range(256):
    for _s in range(4):
        _BYTE_TO_DOSAGES[_b, _s] = _CODE_TO_DOSAGE[(_b >> (2 * _s)) & 0b11]
# uint32 view of the same table: gathers all 4 samples of a byte in one word.
_BYTE_TO_DOSAGES32 = _BYTE_TO_DOSAGES.view(np.uint32).ravel()

# PLINK does not mandate an encoding. Metadata text is decoded as UTF-8, and
# any other byte survives as a lone surrogate, so a Latin-1 or cp1252 ID reads
# without error and is written back (by write_plink and the score writer) as
# the same bytes. Valid UTF-8 decodes exactly as with a strict codec.
_TEXT_ENCODING = {"encoding": "utf-8", "errors": "surrogateescape"}

# Rows per np.loadtxt call in read_bim: bounds the structured staging array.
_BIM_CHUNK_ROWS = 1 << 14
# Share of available memory an eager BED decode may take, as for BGEN.
_BED_MEMORY_FRACTION = 0.5


@contextlib.contextmanager
def _atomic_path(path):
    """Yield a private sibling path; publish it whole at ``path`` on success.

    The staged file sits in a unique ``mkdtemp`` directory beside ``path``,
    so concurrent writers never share it and ``os.replace`` stays on one
    filesystem. A file created there gets the process umask (``mkstemp``
    would leave 0600); an existing destination keeps its permission bits. It
    is fsynced before the replace. On any exception nothing is published and
    the staging directory is removed. stdlib only: allelign's
    ``atomic_output`` first shipped in allelign 0.3.2.
    """
    path = Path(path)
    directory = tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        temporary = Path(directory) / path.name
        yield temporary
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISREG(mode):
                os.chmod(temporary, stat.S_IMODE(mode))
        os.replace(temporary, path)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@contextlib.contextmanager
def _atomic_output(path, mode="w", *, newline="\n"):
    """Open a handle whose contents replace ``path`` only once complete.

    Text mode writes UTF-8 (surrogate-escaped bytes kept, as the readers
    decode them) with ``newline`` line ends on every platform.
    """
    with _atomic_path(path) as temporary:
        options = {} if "b" in mode else {**_TEXT_ENCODING, "newline": newline}
        with open(temporary, mode, **options) as handle:
            yield handle


def _read_bed_header(fh, path):
    """Validate and consume a PLINK BED header from an open binary file."""
    magic = fh.read(2)
    mode = fh.read(1)
    if magic != _BED_MAGIC:
        raise ValueError(f"{path}: not a PLINK .bed file (bad magic)")
    if mode != bytes([_BED_SNP_MAJOR]):
        raise ValueError(f"{path}: only SNP-major .bed files are supported")


def _validate_bed_file(path, n_samples, n_variants):
    """Validate BED header and exact payload size without decoding dosage."""
    bytes_per_variant = (n_samples + 3) // 4
    expected = 3 + bytes_per_variant * n_variants
    with open(path, "rb") as fh:
        _read_bed_header(fh, path)
        fh.seek(0, 2)
        actual = fh.tell()
    if actual != expected:
        raise ValueError(
            f"{path}: expected {expected - 3} genotype bytes for "
            f"{n_variants} variants x {n_samples} samples, got {actual - 3}")


def strip_ext(prefix):
    """Allow callers to pass either ``foo`` or ``foo.bed`` as a PLINK prefix.

    Accepts :class:`os.PathLike` (``pathlib.Path``) and always returns
    ``str``, since callers build ``prefix + ".bed"``-style paths from it.
    """
    prefix = os.fspath(prefix)
    for ext in (".bed", ".bim", ".fam"):
        if prefix.endswith(ext):
            return prefix[: -len(ext)]
    return prefix


def read_bim(path):
    """Read a PLINK ``.bim`` variant table into a :class:`VariantTable`.

    Text columns are ``object`` arrays of ``str``: fixed-width Unicode would
    pad every ID to the longest one. The file is decoded as UTF-8; other
    bytes are kept as surrogate escapes (see ``write_plink``).
    """
    # Preserve the text fields and Python's numeric syntax. In particular,
    # int rejects fractional positions that loadtxt can otherwise truncate.
    dtype = np.dtype("O,O,f8,i8,O,O")
    parts = [[] for _ in dtype.names]
    chroms = {}    # a 12M-row table has ~30 distinct labels: share the strings
    first = 0
    with open(path, **_TEXT_ENCODING) as fh, warnings.catch_warnings():
        warnings.filterwarnings("ignore", "loadtxt: input contained no data")
        # Parse in chunks: a whole-file structured array plus its column
        # copies was a transient 96 bytes/row on top of the strings.
        while lines := list(itertools.islice(fh, _BIM_CHUNK_ROWS)):
            try:
                rows = np.loadtxt(lines, dtype=dtype, comments=None, encoding=None,
                                  usecols=range(6), converters={2: float, 3: int}, ndmin=1)
            except ValueError as exc:
                raise ValueError(
                    f"{path}: expected 6 columns with numeric cM and integer position "
                    f"(lines {first + 1}-{first + len(lines)}): {exc}") from exc
            first += len(lines)
            del lines
            chrom = rows["f0"].copy()
            chrom[:] = [chroms.setdefault(label, label) for label in chrom]
            parts[0].append(chrom)
            for part, name in zip(parts[1:], dtype.names[1:]):
                part.append(rows[name].copy())
            del rows, chrom
    # Independent contiguous columns let a caller release fields separately.
    columns = []
    for part, name in zip(parts, dtype.names):
        columns.append(np.concatenate(part) if part else np.empty(0, dtype[name]))
        part.clear()
    return VariantTable(*columns)


def read_fam(path):
    """Read a PLINK ``.fam`` sample table into a :class:`SampleTable`.

    Decoded as UTF-8; other bytes are kept as surrogate escapes, so IDs
    written by a Latin-1 or cp1252 tool read and round-trip unchanged.
    """
    fid, iid, sex, pheno = [], [], [], []
    with open(path, **_TEXT_ENCODING) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            f = line.split()
            if len(f) < 6:
                raise ValueError(f"{path}: expected 6 columns, got {len(f)}")
            fid.append(f[0]); iid.append(f[1])
            try:                      # non-numeric (e.g. "NA") -> 0, PLINK's
                sex.append(int(f[4]))  # own unknown-sex code. Only
            except ValueError:         # male_x_coding="01" scoring reads sex,
                sex.append(0)          # and it leaves unknowns on 0/2 coding,
                                       # so a converted fileset should not fail.
            try:
                pheno.append(float(f[5]))
            except ValueError:        # non-numeric (e.g. "NA") -> NaN. Note the
                pheno.append(np.nan)  # numeric -9 missing code parses as -9.0
    return SampleTable(
        fid=np.array(fid, dtype=object),
        iid=np.array(iid, dtype=object),
        sex=np.array(sex, dtype=np.int64),
        pheno=np.array(pheno, dtype=float),
    )


def read_bed(path, n_samples, n_variants, variant_idx=None, *,
             sample_major=True):
    """Decode a PLINK 1 ``.bed`` file into an ``int8`` dosage matrix.

    By default returns an array of shape ``(n_samples, n_kept)`` counting A1,
    with ``-1`` for missing. ``n_samples`` and ``n_variants`` come from the
    matching ``.fam`` and ``.bim``.

    ``variant_idx`` (an array of variant positions into ``0..n_variants-1``)
    reads **only those variants** by seeking to their fixed-stride byte offsets,
    so a HapMap3-sized subset of a biobank ``.bed`` is read without touching the
    rest of the file. ``None`` reads every variant.

    ``sample_major=False`` is an internal scoring layout: return
    ``(n_kept, n_samples)`` in the BED's native variant-major order. It avoids
    a full blocked transpose when a kernel can consume that order directly.

    A sample-major read decodes the whole selection at once, peaking near
    2.25 times the returned matrix. One that would exceed half the available
    memory (``LDPRED3_MEMORY_BYTES``, else the cgroup/Slurm limit, else RAM)
    raises :class:`MemoryError` before reading.
    """
    if not isinstance(sample_major, (bool, np.bool_)):
        raise ValueError("sample_major must be boolean")
    if sample_major:
        n_kept = n_variants if variant_idx is None else np.size(variant_idx)
        _require_bed_budget(n_samples, n_kept, path=path)
    return _decode_bed(path, n_samples, n_variants, variant_idx,
                       sample_major=sample_major)


def _bed_decode_peak_bytes(n_samples, n_kept):
    """Peak bytes of a sample-major decode: packed rows, uint32 LUT gather
    (four bytes per packed byte) and the transposed int8 matrix."""
    bytes_per_variant = (int(n_samples) + 3) // 4
    return int(n_kept) * (5 * bytes_per_variant + int(n_samples))


def _require_bed_budget(n_samples, n_kept, *, path):
    """Refuse an eager decode whose peak does not fit the memory budget."""
    from ._memory_guard import (GIB, available_memory_bytes,
                                       memory_guard_reason)
    needed = _bed_decode_peak_bytes(n_samples, n_kept)
    reason = memory_guard_reason(
        needed, available_memory_bytes(), _BED_MEMORY_FRACTION,
        label=(f"eager PLINK decode of {int(n_samples):,} samples x "
               f"{int(n_kept):,} variants"),
        pool="available memory")
    if reason is None:
        return
    raise MemoryError(
        f"{reason}. read_bed decodes the whole selection at once (~{needed / GIB:.1f} "
        "GiB peak: packed rows, a 4-byte-per-call lookup buffer and the int8 "
        "matrix). Restrict the read to the variants you need (variant_ids= / "
        "variant_positions=), build or reuse an LD cache (--ld-cache) so the "
        "reference panel is never decoded in full, or set LDPRED3_MEMORY_BYTES "
        f"to the job allocation if the host total is larger than the request. Source: {path}")


def _decode_bed(path, n_samples, n_variants, variant_idx=None, *,
                sample_major=True):
    """:func:`read_bed` without the memory guard (callers that bound chunks)."""
    raw = read_bed_packed(path, n_samples, n_variants, variant_idx)
    nv, bytes_per_variant = raw.shape
    # Expand each byte to its 4 samples, then trim padding to n_samples.
    dos = _BYTE_TO_DOSAGES32[raw].view(np.int8).reshape(nv, bytes_per_variant * 4)
    dos = dos[:, :n_samples]
    if not sample_major:
        # When n_samples is divisible by four this is already the owned,
        # contiguous decode buffer. Otherwise copy only to discard the final
        # byte's at-most-three padding calls; this is still not a transpose.
        return np.ascontiguousarray(dos)
    if nv * n_samples < (1 << 20):
        return np.ascontiguousarray(dos.T)    # -> (n_samples, n_kept)
    out = np.empty((n_samples, nv), dtype=np.int8)
    for _i in range(0, nv, 1024):
        out[:, _i:_i + 1024] = dos[_i:_i + 1024].T
    return out


def read_bed_packed(path, n_samples, n_variants, variant_idx=None):
    """The selected variants' raw 2-bit BED rows, ``(n_kept, ceil(n/4))`` uint8.

    Internal: the scoring kernels read these codes directly, so a chunk is
    never expanded into a 4x larger int8 matrix that the moments and score
    kernels would each read again. :func:`read_bed` decodes these rows, so
    the header check and seek coalescing here serve both.
    """
    bytes_per_variant = (n_samples + 3) // 4
    with open(path, "rb") as fh:
        _read_bed_header(fh, path)
        if variant_idx is None:
            raw = np.fromfile(fh, dtype=np.uint8)
            expected = bytes_per_variant * n_variants
            if raw.size != expected:
                raise ValueError(
                    f"{path}: expected {expected} genotype bytes for "
                    f"{n_variants} variants x {n_samples} samples, got {raw.size}")
            nv = n_variants
            raw = raw.reshape(nv, bytes_per_variant)
        else:
            idx = np.asarray(variant_idx, dtype=np.int64)
            if idx.size and (idx.min() < 0 or idx.max() >= n_variants):
                raise ValueError("variant_idx out of range")
            nv = idx.size
            raw = np.empty((nv, bytes_per_variant), dtype=np.uint8)
            # Coalesce consecutive requested columns into one read. Metadata-
            # first harmonisation commonly selects long genomic runs; issuing a
            # seek/fromfile call per SNP turns that into millions of tiny reads.
            run_start = 0
            breaks = np.flatnonzero(np.diff(idx) != 1) + 1
            for run_stop in np.append(breaks, nv):
                if run_stop == run_start:
                    continue
                first = int(idx[run_start])
                n_run = int(run_stop - run_start)
                fh.seek(3 + first * bytes_per_variant)
                block = np.fromfile(
                    fh, dtype=np.uint8, count=n_run * bytes_per_variant)
                if block.size != n_run * bytes_per_variant:
                    raise ValueError(f"{path}: truncated at variant {first}")
                raw[run_start:run_stop] = block.reshape(
                    n_run, bytes_per_variant)
                run_start = int(run_stop)
    return raw


class _MatrixReader:
    """Adapt an in-memory ``(n, m)`` int8 dosage matrix to the streaming API
    of :class:`_PlinkDosageSource` (panel QC and LD-split read either)."""

    def __init__(self, dosage):
        self.dosage = np.asarray(dosage)
        if self.dosage.ndim != 2:
            raise ValueError("dosage must be a two-dimensional matrix")

    @property
    def n_samples(self):
        return self.dosage.shape[0]

    @property
    def shape(self):
        return self.dosage.shape

    def read_columns(self, start, stop):
        return self.dosage[:, start:stop].copy()

    def subset(self, index):
        return _MatrixReader(self.dosage[:, np.asarray(index, dtype=np.int64)])


class _PlinkDosageSource:
    """Block-readable view of selected, optionally recoded PLINK columns.

    The ordinary :func:`read_plink` API returns a compact in-memory dosage
    matrix.  LD construction with an on-disk cache has a different lifetime:
    each genomic block is standardized, converted to LD, written, and then
    discarded.  Keeping the complete reference panel alive during that process
    only raises the peak.  This internal source records the original BIM rows
    and decodes just the requested slice when :meth:`read_columns` is called.

    ``recode`` marks columns whose counted allele must be flipped.  Missing
    PLINK calls remain ``-1``; only observed 0/1/2 dosages become ``2-g``.
    """

    __slots__ = ("prefix", "n_samples", "n_variants_total",
                 "variant_idx", "recode")

    def __init__(self, prefix, n_samples, n_variants_total, variant_idx,
                 recode=None):
        self.prefix = strip_ext(str(prefix))
        self.n_samples = int(n_samples)
        self.n_variants_total = int(n_variants_total)
        idx = np.asarray(variant_idx)
        if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer)
                or np.issubdtype(idx.dtype, np.bool_)):
            raise ValueError("variant_idx must be a one-dimensional integer vector")
        idx = idx.astype(np.int64, copy=False)
        if (idx.size and (idx.min() < 0
                          or idx.max() >= self.n_variants_total)):
            raise ValueError("variant_idx out of range")
        self.variant_idx = idx
        if recode is None:
            self.recode = np.zeros(idx.size, dtype=bool)
        else:
            recode = np.asarray(recode)
            if recode.shape != idx.shape:
                raise ValueError("recode must have one value per selected variant")
            self.recode = recode.astype(bool, copy=False)

    @property
    def shape(self):
        return self.n_samples, int(self.variant_idx.size)

    def read_columns(self, start, stop):
        """Decode selected columns ``[start:stop]`` into one owned matrix."""
        start, stop = int(start), int(stop)
        if start < 0 or stop < start or stop > self.shape[1]:
            raise IndexError("dosage column slice is out of range")
        # Column chunks are sized by the LD planner's own memory budget.
        out = _decode_bed(
            self.prefix + ".bed", self.n_samples, self.n_variants_total,
            variant_idx=self.variant_idx[start:stop])
        flip = self.recode[start:stop]
        if np.any(flip):
            values = out[:, flip]
            out[:, flip] = np.where(values >= 0, np.int8(2) - values, values)
        return out

    def subset(self, index):
        """Return another lazy source selecting columns in ``index`` order."""
        index = np.asarray(index)
        if index.dtype == bool:
            if index.shape != (self.shape[1],):
                raise ValueError("dosage mask has the wrong length")
            index = np.flatnonzero(index)
        if (index.ndim != 1 or not np.issubdtype(index.dtype, np.integer)
                or np.issubdtype(index.dtype, np.bool_)):
            raise ValueError("dosage column index must be one-dimensional")
        index = index.astype(np.int64, copy=False)
        if index.size and (index.min() < 0 or index.max() >= self.shape[1]):
            raise IndexError("dosage column index is out of range")
        return type(self)(
            self.prefix, self.n_samples, self.n_variants_total,
            self.variant_idx[index], self.recode[index])

    def read_packed_columns(self, start, stop):
        """Selected columns ``[start:stop]`` as raw 2-bit BED rows.

        ``(stop - start, ceil(n_samples / 4))`` uint8, undecoded and without
        ``recode`` applied: a quarter of :meth:`read_columns`' bytes.
        """
        start, stop = int(start), int(stop)
        if start < 0 or stop < start or stop > self.shape[1]:
            raise IndexError("dosage column slice is out of range")
        return read_bed_packed(
            self.prefix + ".bed", self.n_samples, self.n_variants_total,
            variant_idx=self.variant_idx[start:stop])

    def allele_frequency(self, chunk_size=4096):
        """Compute frequencies while holding only ``chunk_size`` columns.

        With Numba the calls are counted straight off the 2-bit codes, never
        decoded; the values are identical to the decoded route's.
        """
        try:
            chunk_size = int(chunk_size)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("chunk_size must be a positive integer") from None
        if chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        out = np.empty(self.shape[1], dtype=np.float64)
        for start in range(0, self.shape[1], chunk_size):
            stop = min(start + chunk_size, self.shape[1])
            if HAVE_NUMBA:
                out[start:stop] = _packed_allele_frequency(
                    self.read_packed_columns(start, stop), self.n_samples,
                    self.recode[start:stop])
            else:
                out[start:stop] = allele_frequency(
                    self.read_columns(start, stop))
        return out


def _select_variant_indices(variants, variant_ids, variant_positions):
    """BIM-row indices matching either an ID or normalized coordinate."""
    # str() once per value -- the blank/"." filter and the stored key both use
    # it -- over a list, where str() of a str is free (see ``_rows``).
    wanted = {value for value in map(
        str, () if variant_ids is None else _rows(variant_ids))
        if value.strip() not in ("", ".")}
    # Every row's ID is tested, so read the column as a list once: indexing a
    # NumPy array boxes a fresh scalar per element. ``np.str_`` and ``str``
    # hash and compare alike, so set membership is unchanged.
    v_id = _rows(variants.id)
    # The coordinate set is only consulted for a BIM row whose ID missed, so
    # it is built on the first miss rather than up front: when every row
    # matches by ID (a reference already subset to the GWAS) the
    # O(sumstats) coordinate pass is skipped entirely. ``variant_positions``
    # is still iterated at most once, so a one-shot iterator is safe.
    wanted_pos = None
    # Chromosome labels are normalised once per distinct label, not per row;
    # separate memos per side, so a label that compares equal across the two
    # but prints differently (``1`` vs ``1.0``) keeps its own spelling.
    bim_memo = {}
    out = []
    for i in range(len(variants)):
        if v_id[i] in wanted:
            out.append(i)
            continue
        if wanted_pos is None:
            wanted_pos = _coordinate_set(variant_positions)
            if wanted_pos:
                v_chrom, v_pos = _rows(variants.chrom), _rows(variants.pos)
        if not wanted_pos:
            continue
        raw = v_chrom[i]
        norm = bim_memo.get(raw)
        if norm is None:
            norm = bim_memo[raw] = _norm_chrom(raw)
        if (norm, int(v_pos[i])) in wanted_pos:
            out.append(i)
    return np.asarray(out, dtype=np.int64)


def _coordinate_set(variant_positions):
    """Normalised ``(chrom, pos)`` keys of the usable requested coordinates."""
    memo = {}
    wanted_pos = set()
    add = wanted_pos.add
    for chrom, pos in (() if variant_positions is None else variant_positions):
        # ``_query_locus`` memoises both the blank-label test and the
        # normalised label per distinct label; a blank label skips the int().
        usable, norm = _query_locus(chrom, memo)
        if not usable:
            continue
        pos = _position_int(pos)
        if pos > 0:
            add((norm, pos))
    return wanted_pos


def _read_plink_metadata(prefix, variant_ids=None, variant_positions=None):
    """Read PLINK tables, check the BED size, and keep selected BIM rows.

    The size check matters to every caller: a seek-subset read derives
    bytes_per_variant from the .fam row count, so a .fam that disagrees with
    the .bed would otherwise mis-seek every column instead of failing.
    """
    prefix = strip_ext(prefix)
    variants = read_bim(prefix + ".bim")
    samples = read_fam(prefix + ".fam")
    n_total = len(variants)
    _validate_bed_file(prefix + ".bed", len(samples), n_total)
    if variant_ids is None and variant_positions is None:
        source_index = np.arange(n_total, dtype=np.int64)
    else:
        source_index = _select_variant_indices(
            variants, variant_ids, variant_positions)
        if source_index.size != n_total:
            variants = variants.subset(source_index)
    return variants, samples, source_index, n_total


def read_plink(prefix, variant_ids=None, variant_positions=None):
    """Read a PLINK 1 fileset given a path prefix (with or without ext).

    ``variant_ids`` and ``variant_positions`` restrict the read to variants
    matching either selector. Positions are ``(chromosome, base-pair)`` pairs;
    chromosome labels are normalised as in harmonisation. Restricted reads seek
    directly to the requested BED columns, in file order, instead of decoding
    the full fileset.
    """
    prefix = strip_ext(prefix)
    variants, samples, idx, n_total = _read_plink_metadata(
        prefix, variant_ids, variant_positions)
    # A full selection is always arange(n_total): read it without seeking.
    dosage = read_bed(prefix + ".bed", len(samples), n_total,
                      variant_idx=None if idx.size == n_total else idx)
    return Genotypes(
        dosage=dosage, variants=variants, samples=samples, source_index=idx,
        n_total=n_total)


def _bed_header_bytes():
    """The three-byte PLINK 1 SNP-major ``.bed`` preamble."""
    return _BED_MAGIC + bytes([_BED_SNP_MAJOR])


def _pack_bed_rows(dosage):
    """Pack ``(n_samples, n_variants)`` A1 dosages into SNP-major 2-bit rows.

    Returns ``(n_variants, ceil(n_samples / 4))`` uint8. The final byte's
    unused high samples keep dosage 0 -> code ``0b11`` (hom A2); the reader
    trims to ``n_samples``, so the padding never reaches a caller.
    """
    n_samples, n_variants = dosage.shape
    bytes_per_variant = (n_samples + 3) // 4
    out = np.zeros((n_variants, bytes_per_variant), dtype=np.uint8)
    padded = np.zeros((n_variants, bytes_per_variant * 4), dtype=np.int8)
    padded[:, :n_samples] = dosage.T
    codes = _CODE_LUT[padded + 1]             # (n_variants, 4*bpv) 2-bit codes
    for s in range(4):
        out |= codes[:, s::4] << np.uint8(2 * s)
    return out


def write_plink(prefix, dosage, variants, samples):
    """Write a PLINK 1 fileset (for tests / round-tripping).

    ``dosage`` is ``(n_samples, n_variants)`` counting A1 with ``-1`` missing.
    ``variants`` / ``samples`` are :class:`VariantTable` / :class:`SampleTable`.

    The ``.bim`` and ``.fam`` are *regenerated* from those tables, so this is
    not a lossless copy of an input fileset: the cM column is reformatted with
    ``%g`` and the pedigree columns are written as ``0 0`` (the tables do not
    carry them). Callers that must preserve those bytes exactly -- a QC pass
    that re-emits a real panel -- should filter the original text lines and use
    :func:`_pack_bed_rows` for the ``.bed`` alone.
    """
    prefix = strip_ext(prefix)
    n_samples, n_variants = dosage.shape
    if len(variants) != n_variants or len(samples) != n_samples:
        raise ValueError("dosage shape does not match variant/sample tables")

    # UTF-8 with surrogate escapes, as read_bim/read_fam decode, so IDs read
    # from a non-UTF-8 fileset are written back as their original bytes.
    with open(prefix + ".bim", "w", **_TEXT_ENCODING, newline="\n") as fh:
        for i in range(n_variants):
            fh.write(f"{variants.chrom[i]}\t{variants.id[i]}\t{variants.cm[i]:g}\t"
                     f"{variants.pos[i]}\t{variants.a1[i]}\t{variants.a2[i]}\n")
    with open(prefix + ".fam", "w", **_TEXT_ENCODING, newline="\n") as fh:
        for i in range(n_samples):
            ph = samples.pheno[i]
            ph_s = "-9" if np.isnan(ph) else f"{ph:g}"
            fh.write(f"{samples.fid[i]}\t{samples.iid[i]}\t0\t0\t"
                     f"{samples.sex[i]}\t{ph_s}\n")

    with open(prefix + ".bed", "wb") as fh:
        fh.write(_bed_header_bytes())
        _pack_bed_rows(dosage).tofile(fh)
