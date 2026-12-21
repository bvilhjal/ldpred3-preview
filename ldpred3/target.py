"""Reusable, metadata-only genotype targets for multi-trait fitting.

``prepare_target`` validates one PLINK or BGEN target and retains its variant
and sample tables.  Trait-specific selections then use sorted NumPy indices;
they do not rescan the genotype file or allocate a Python dictionary per
variant.  Dosages are deliberately not owned by this object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os

import numpy as np

from .bgen_io import _read_bgen
from .genotype_io import (
    _read_plink_metadata as _read_plink_file_metadata,
    strip_ext,
)
from .genotype_model import _position_int
from .harmonize import _norm_chrom

__all__ = ["PreparedTarget", "prepare_target"]


@dataclass(eq=False)
class _PreparedTargetView:
    """A file-ordered metadata subset consumed by the PRS pipeline."""

    variants: object
    samples: object
    source_index: np.ndarray
    n_total: int
    path: str
    format: str
    prefix: str = None


def _readonly(array):
    array = np.asarray(array)
    array.flags.writeable = False
    return array


def _freeze_table(table):
    """Make a reader-owned parallel-array table safe to share across fits."""
    for value in vars(table).values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False


def _string_queries(values):
    if values is None:
        return np.empty(0, dtype=object)
    if isinstance(values, np.ndarray):
        raw = values
    else:
        raw = np.asarray(list(values), dtype=object)
    if raw.ndim != 1:
        raise ValueError("variant_ids must be one-dimensional")
    # Reader semantics are exact string matching after excluding absent IDs.
    out = np.asarray([str(value) for value in raw], dtype=object)
    if out.size:
        keep = np.fromiter(
            (value.strip() not in ("", ".") for value in out),
            dtype=bool, count=out.size)
        out = out[keep]
    return np.unique(out)


def _coordinate_queries(values):
    if values is None:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.int64)
    if hasattr(values, "chrom") and hasattr(values, "pos"):
        chrom = np.asarray(values.chrom)
        pos = np.asarray(values.pos)
    else:
        pairs = list(values)
        if not pairs:
            return np.empty(0, dtype=object), np.empty(0, dtype=np.int64)
        try:
            chrom, pos = zip(*pairs)
        except (TypeError, ValueError):
            raise ValueError(
                "variant_positions must contain (chromosome, position) pairs"
            ) from None
        chrom = np.asarray(chrom)
        pos = np.asarray(pos)
    if chrom.ndim != 1 or pos.ndim != 1 or len(chrom) != len(pos):
        raise ValueError(
            "variant_positions must contain (chromosome, position) pairs")

    normalized = []
    positions = []
    for raw_chrom, raw_pos in zip(chrom, pos):
        if not str(raw_chrom).strip():
            continue
        this_pos = _position_int(raw_pos)
        if this_pos <= 0:
            continue
        normalized.append(_norm_chrom(raw_chrom))
        positions.append(this_pos)
    return (np.asarray(normalized, dtype=object),
            np.asarray(positions, dtype=np.int64))


def _mark_sorted_ranges(mask, order, starts, stops):
    """Mark all original rows covered by disjoint sorted-space intervals."""
    keep = starts < stops
    if not np.any(keep):
        return
    starts = starts[keep]
    stops = stops[keep]
    if np.all(stops - starts == 1):
        mask[order[starts]] = True
        return
    delta = np.zeros(len(order) + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, stops, -1)
    np.cumsum(delta, dtype=np.int32, out=delta)
    mask[order[delta[:-1] != 0]] = True


@dataclass(eq=False, repr=False)
class PreparedTarget:
    """Validated target metadata reusable across read-only trait fits.

    Construct with :func:`prepare_target`.  The object owns ordinary NumPy
    metadata arrays, not file handles, mappings, or dosages; it therefore has
    no close operation and may be shared by concurrent read-only fits.  Do not
    replace its backing genotype/sample files while it is in use.

    Selection is O(m) bits plus bounded integer work arrays and retains file
    order and original source-column indices.
    """

    path: str
    format: str
    variants: object
    samples: object
    source_index: np.ndarray
    n_total: int
    sample_path: str = None
    alternate_id: np.ndarray = None
    _deferred_alleles: dict = field(default_factory=dict, repr=False)
    _id_order: np.ndarray = field(init=False, repr=False)
    _id_sorted: np.ndarray = field(init=False, repr=False)
    _alternate_order: np.ndarray = field(init=False, repr=False, default=None)
    _alternate_sorted: np.ndarray = field(init=False, repr=False, default=None)
    _coord_order: np.ndarray = field(init=False, repr=False)
    _coord_chrom: np.ndarray = field(init=False, repr=False)
    _coord_pos: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        n = len(self.variants)
        source_index = np.asarray(self.source_index, dtype=np.int64)
        if source_index.shape != (n,):
            raise ValueError("prepared target source_index has the wrong length")
        if n != self.n_total or not np.array_equal(
                source_index, np.arange(self.n_total, dtype=np.int64)):
            raise ValueError("prepare_target requires the complete target metadata")
        self.source_index = _readonly(source_index)
        _freeze_table(self.variants)
        _freeze_table(self.samples)

        ids = np.asarray(self.variants.id)
        self._id_order = _readonly(np.argsort(ids, kind="stable"))
        self._id_sorted = _readonly(ids[self._id_order])

        if self.alternate_id is not None:
            alternate = np.asarray(self.alternate_id)
            if alternate.shape != (n,):
                raise ValueError("prepared BGEN alternate IDs have the wrong length")
            useful = np.any((alternate != "") & (alternate != ids))
            if useful:
                self.alternate_id = _readonly(alternate)
                self._alternate_order = _readonly(
                    np.argsort(alternate, kind="stable"))
                self._alternate_sorted = _readonly(
                    alternate[self._alternate_order])
            else:
                self.alternate_id = None

        chrom = np.asarray(
            [_norm_chrom(value) for value in self.variants.chrom], dtype=str)
        pos = np.asarray(self.variants.pos, dtype=np.int64)
        order = np.lexsort((pos, chrom))
        self._coord_order = _readonly(order)
        self._coord_chrom = _readonly(chrom[order])
        self._coord_pos = _readonly(pos[order])

    @property
    def n_variants(self):
        """Number of variants in the target file (``n_total``; prepared metadata is complete)."""
        return self.n_total

    @property
    def n_samples(self):
        """Number of target samples."""
        return len(self.samples)

    def select(self, *, variant_ids=None, variant_positions=None):
        """Return file-ordered target metadata matching either selector."""
        mask = None
        if variant_ids is None and variant_positions is None:
            index = self.source_index
            variants = self.variants
        else:
            mask = np.zeros(self.n_total, dtype=bool)
            ids = _string_queries(variant_ids)
            if ids.size:
                _mark_sorted_ranges(
                    mask, self._id_order,
                    np.searchsorted(self._id_sorted, ids, side="left"),
                    np.searchsorted(self._id_sorted, ids, side="right"))
                if self._alternate_sorted is not None:
                    _mark_sorted_ranges(
                        mask, self._alternate_order,
                        np.searchsorted(
                            self._alternate_sorted, ids, side="left"),
                        np.searchsorted(
                            self._alternate_sorted, ids, side="right"))

            query_chrom, query_pos = _coordinate_queries(variant_positions)
            coordinate_starts = []
            coordinate_stops = []
            for this_chrom in np.unique(query_chrom):
                target_left = np.searchsorted(
                    self._coord_chrom, this_chrom, side="left")
                target_right = np.searchsorted(
                    self._coord_chrom, this_chrom, side="right")
                if target_left == target_right:
                    continue
                wanted_pos = np.unique(query_pos[query_chrom == this_chrom])
                sorted_pos = self._coord_pos[target_left:target_right]
                starts = target_left + np.searchsorted(
                    sorted_pos, wanted_pos, side="left")
                stops = target_left + np.searchsorted(
                    sorted_pos, wanted_pos, side="right")
                coordinate_starts.append(starts)
                coordinate_stops.append(stops)
            if coordinate_starts:
                _mark_sorted_ranges(
                    mask, self._coord_order,
                    np.concatenate(coordinate_starts),
                    np.concatenate(coordinate_stops))
            index = np.flatnonzero(mask).astype(np.int64, copy=False)
            variants = self.variants.subset(index)
            _freeze_table(variants)

        for i, count in self._deferred_alleles.items():
            if mask is None or mask[i]:
                raise NotImplementedError(
                    f"{self.path}: variant {i + 1} ({self.variants.id[i]!r}) has "
                    f"{count} alleles; only biallelic variants are supported. "
                    "Split multiallelic records before selecting them.")
        return _PreparedTargetView(
            variants=variants, samples=self.samples,
            source_index=_readonly(np.asarray(index, dtype=np.int64)),
            n_total=self.n_total, path=self.path, format=self.format,
            prefix=self.path if self.format == "plink" else None)

    def matches(self, path, *, sample_path=None):
        """Whether a pipeline path refers to this exact prepared target."""
        raw = os.path.abspath(os.fspath(path))
        candidate = (raw if raw.lower().endswith(".bgen")
                     else strip_ext(raw))
        if candidate != self.path:
            return False
        if sample_path is None:
            return True
        return (self.sample_path is not None
                and os.path.abspath(os.fspath(sample_path)) == self.sample_path)

    def __fspath__(self):
        return self.path

    def __repr__(self):
        return (f"PreparedTarget(path={self.path!r}, format={self.format!r}, "
                f"n_samples={self.n_samples}, n_variants={self.n_total})")


def prepare_target(path, *, sample_path=None):
    """Read and validate PLINK/BGEN target metadata once for repeated fits.

    PLINK validates the BIM/FAM tables and exact BED payload length without
    decoding genotypes.  BGEN streams variant metadata and seeks over every
    probability block without decoding it.  Trait selection subsequently
    happens entirely in memory; genotype dosage remains owned by later scoring
    or in-sample-LD operations.

    BGEN rows with other than two alleles retain their IDs and coordinates,
    with empty biallelic allele fields. Selecting one raises an error.
    """
    raw = os.path.abspath(os.fspath(path))
    if raw.lower().endswith(".bgen"):
        sample = (None if sample_path is None
                  else os.path.abspath(os.fspath(sample_path)))
        deferred = {}
        metadata = _read_bgen(raw, sample_path=sample, metadata_only=True,
                              deferred_alleles=deferred)
        return PreparedTarget(
            path=raw, format="bgen", variants=metadata.variants,
            samples=metadata.samples, source_index=metadata.source_index,
            n_total=metadata.n_total, sample_path=sample,
            alternate_id=metadata.alternate_id, _deferred_alleles=deferred)

    prefix = strip_ext(raw)
    variants, samples, source_index, n_total = _read_plink_file_metadata(prefix)
    return PreparedTarget(
        path=prefix, format="plink", variants=variants, samples=samples,
        source_index=source_index, n_total=n_total)


@dataclass
class _PlinkMetadata:
    """Metadata-only PLINK target plus its original BIM row numbers."""

    variants: object
    samples: object
    source_index: np.ndarray
    n_total: int
    prefix: str


def _read_plink_metadata(path, *, variant_ids=None, variant_positions=None):
    """Read/validate PLINK metadata without decoding the BED payload."""
    variants, samples, source_index, n_total = _read_plink_file_metadata(
        str(path), variant_ids, variant_positions)
    return _PlinkMetadata(
        variants.freeze(), samples, source_index, n_total, strip_ext(str(path)))


class _VariantCoordinateSelector:
    """Reusable coordinate iterator backed by existing sumstats arrays."""

    __slots__ = ("chrom", "pos")

    def __init__(self, chrom, pos):
        self.chrom = chrom
        self.pos = pos

    def __iter__(self):
        return ((chrom, pos) for chrom, pos in zip(self.chrom, self.pos)
                if str(chrom).strip() and int(pos) > 0)


def _sumstats_variant_selectors(sumstats):
    """Allocation-light ID/coordinate selectors for a bounded genotype read."""
    return (np.asarray(sumstats.id),
            _VariantCoordinateSelector(sumstats.chrom, sumstats.pos))
