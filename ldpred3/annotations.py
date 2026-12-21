"""Shared annotation panels and text tables, aligned to LD-cache variants.

A panel stores binary columns compactly and assembles a float32 matrix only
for selected variants. Its versioned format and ordered-ID binding are shared
by LDpred3-funct and GWFM; model-specific standardization and priors remain
with their respective samplers.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import tarfile
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import __version__
from .harmonize import _norm_chrom

__all__ = ["AnnotationPanel", "BASELINE_LD_V22", "PANEL_SCHEMA",
           "build_annotation_panel", "ids_sha256", "positions_sha256", "load_annotation_panel",
           "read_annotations", "read_annotation_panel", "is_annotation_panel",
           "MISSING_COLUMN"]

#: The annotation set SBayesRC's published pipeline fits with.
BASELINE_LD_V22 = "baselineLD_v2.2"

PANEL_SCHEMA = 1

#: Column name of the indicator :meth:`AnnotationPanel.matrix` appends for
#: variants without an annotation row.
MISSING_COLUMN = "missing_annotation"

# Archive members; dot-files (macOS ``__MACOSX/._*`` copies) never match.
_ANNOT_MEMBER = re.compile(r"(?:^|/)(?!\.)[^/]+\.annot\.gz$")
_ANNOT_LEADING = ("CHR", "BP", "SNP", "CM")
#: SBayesRC's annotation table (annot_baseline2.2.txt): rsID, an all-ones
#: intercept, then the annotations; no positions.
_SNP_LEADING = ("SNP", "Intercept")
_TABLE_MEMBER = re.compile(r"(?:^|/)(?!\.)[^/]*annot[^/]*\.(?:txt|tsv)(?:\.gz)?$")
_MATCH_NONE, _MATCH_ID, _MATCH_POSITION = 0, 1, 2
# Build-time precedence of one row for a cache variant: a later row replaces
# an earlier one only with a higher rank.
_RANK_POSITION, _RANK_ID_MOVED, _RANK_ID = 1, 2, 3
_PANEL_KEYS = frozenset({"schema", "name", "names", "kinds", "binary",
                         "continuous", "matched_by", "ids_sha256",
                         "n_variants", "summary"})


_DIGEST_CHUNK = 8192


def _id_strings(ids):
    # NumPy decodes byte IDs on conversion. Bound the temporary Unicode array
    # for object and byte arrays with variable-length identifiers.
    for lo in range(0, ids.size, _DIGEST_CHUNK):
        yield from ids[lo:lo + _DIGEST_CHUNK].astype(str, copy=False).tolist()


def _ascii_rows(column):
    """Fixed-width ASCII bytes and encoded lengths, or None for other text."""
    if column.dtype.kind != "U":
        return None
    dtype = np.dtype("u4").newbyteorder(column.dtype.byteorder)
    codes = np.ascontiguousarray(column).view(dtype).reshape(len(column), -1)
    if codes.max(initial=0) > 127:
        return None
    # str_len ignores trailing Unicode padding but includes embedded NULs.
    return codes.astype(np.uint8), np.char.str_len(column)


def ids_sha256(ids) -> str:
    """Identity of a variant-ID vector: the hash a panel is bound to."""
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError("variant IDs must be one-dimensional")
    digest = hashlib.sha256()
    for lo in range(0, ids.size, _DIGEST_CHUNK):
        piece = ids[lo:lo + _DIGEST_CHUNK]
        ascii_rows = _ascii_rows(piece)
        if ascii_rows is None:
            for value in _id_strings(piece):
                # Recover the original bytes of non-UTF-8 PLINK metadata.
                digest.update(value.encode("utf-8", "surrogateescape"))
                digest.update(b"\n")
            continue
        rows, lengths = ascii_rows
        width = rows.shape[1]
        out = np.empty((len(piece), width + 1), dtype=np.uint8)
        out[:, :width] = rows
        out[np.arange(len(piece)), lengths] = ord("\n")
        digest.update(out[np.arange(width + 1) <= lengths[:, None]])
    return digest.hexdigest()


def positions_sha256(chrom, pos):
    """Digest ordered loci using the chromosome spelling used for matching."""
    chrom, pos = np.asarray(chrom), np.asarray(pos)
    if pos.ndim != 1 or chrom.shape != pos.shape:
        raise ValueError("panel chromosomes and positions must be aligned vectors")
    digest = hashlib.sha256(b"ldpred3.annotation-positions.v1\0")
    for lo in range(0, pos.size, _DIGEST_CHUNK):
        hi = lo + _DIGEST_CHUNK
        raw = chrom[lo:hi].astype(str, copy=False)
        positions = pos[lo:hi]
        if positions.dtype.kind == "i" or (
                positions.dtype.kind == "u" and int(positions.max()) < 2**63):
            labels, index = np.unique(raw, return_inverse=True)
            ascii_rows = _ascii_rows(np.array([_norm_chrom(c) for c in labels.tolist()]))
            if ascii_rows is not None:
                rows, lengths = ascii_rows
                width = rows.shape[1]
                n = len(positions)
                out = np.empty((n, 4 + width + 8), dtype=np.uint8)
                lengths = lengths[index]
                out[:, :4] = lengths.astype("<u4").view(np.uint8).reshape(n, 4)
                out[:, 4:4 + width] = rows[index]
                out[:, 4 + width:] = positions.astype("<i8").view(np.uint8).reshape(n, 8)
                keep = np.ones(out.shape, dtype=bool)
                keep[:, 4:4 + width] = np.arange(width) < lengths[:, None]
                digest.update(out[keep])
                continue
        for c, p in zip(raw.tolist(), positions.tolist()):
            label = _norm_chrom(c).encode("utf-8")
            digest.update(len(label).to_bytes(4, "little"))
            digest.update(label)
            digest.update(int(p).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def _cache_variants(ld_cache):
    """``(ids, chrom, pos)`` of a cache given as a path or a prepared cache."""
    if hasattr(ld_cache, "variant_ids") and hasattr(ld_cache, "metadata"):
        meta = ld_cache.metadata
        return (np.asarray(ld_cache.variant_ids).astype(str),
                np.asarray(meta["chrom"]).astype(str),
                np.asarray(meta["pos"]).astype(np.int64))
    path = Path(ld_cache)
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        if not {"ids", "chrom", "pos"} <= names:
            raise ValueError(
                f"{path} carries no variant ids/chrom/pos arrays; pass a "
                "prepared LDpred3 cache instead")
        return (np.asarray(archive["ids"]).astype(str),
                np.asarray(archive["chrom"]).astype(str),
                np.asarray(archive["pos"]).astype(np.int64))


def _open_text(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8")


def _annotation_sources(source):
    """Yield ``(label, path_or_member, opener)`` for every annotation file.

    ``source`` is a directory, a list of ``.annot.gz`` (or SBayesRC table)
    paths, a ``.tgz`` / ``.tar.gz`` archive such as the S-LDSC distribution,
    whose members are streamed without extraction, a single table, or a
    ``.zip`` holding one, such as SBayesRC's ``annot_baseline2.2.zip``.
    """
    if isinstance(source, (list, tuple)):
        for path in source:
            path = Path(path)
            yield path.name, str(path), (lambda p=path: _open_text(p))
        return
    source = Path(source)
    if source.is_dir():
        for path in sorted(source.glob("*.annot.gz")):
            yield path.name, str(path), (lambda p=path: _open_text(p))
        return
    if source.is_file() and tarfile.is_tarfile(source):
        with tarfile.open(source, "r:*") as archive:
            members = [member for member in archive.getmembers()
                       if member.isfile() and _ANNOT_MEMBER.search(member.name)]
            members.sort(key=lambda member: member.name)
            for member in members:
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                # Decompress the member as a text stream; the tar is read once.
                handle = io.TextIOWrapper(gzip.GzipFile(fileobj=stream),
                                          encoding="utf-8")
                yield member.name, f"{source}::{member.name}", (lambda h=handle: h)
        return
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            members = sorted(name for name in archive.namelist()
                             if _TABLE_MEMBER.search(name) or _ANNOT_MEMBER.search(name))
            for member in members:
                stream = archive.open(member)
                if member.endswith(".gz"):
                    stream = gzip.GzipFile(fileobj=stream)
                handle = io.TextIOWrapper(stream, encoding="utf-8")
                yield member, f"{source}::{member}", (lambda h=handle: h)
        return
    if source.is_file():
        yield source.name, str(source), (lambda p=source: _open_text(p))
        return
    raise FileNotFoundError(f"annotation source {source} does not exist")


def _index_rows(ids):
    """Keep the common unique ID at the cost of a single dictionary entry."""
    index, repeated = {}, {}
    for i, value in enumerate(ids):
        first = index.setdefault(value, i)
        if first != i:
            repeated.setdefault(first, [first]).append(i)
    return index, repeated


def _flush_rows(values, pending, label):
    if not pending:
        return
    with np.errstate(over="ignore"):
        try:
            batch = np.asarray([row for _, row in pending.values()], dtype=np.float32)
        except ValueError:
            # Recover the physical line number only on a failed batch.
            for line, row in pending.values():
                try:
                    np.asarray(row, dtype=np.float32)
                except ValueError as exc:
                    raise ValueError(f"{label} line {line}: invalid annotation value: {exc}") from exc
            raise
    finite = np.isfinite(batch).all(axis=1)
    if not finite.all():
        line, _ = list(pending.values())[int(finite.argmin())]
        raise ValueError(f"{label} line {line}: annotation values must be finite in float32")
    values[np.fromiter(pending, dtype=np.int64, count=len(pending))] = batch
    pending.clear()


def build_annotation_panel(ld_cache, source, out_path, *, name=BASELINE_LD_V22,
                           drop_columns=("base",), match_positions=True,
                           progress=None) -> dict:
    """Build and save the annotation panel of ``ld_cache``'s variants.

    ``source`` is the baselineLD distribution: a directory of
    ``baselineLD.<chr>.annot.gz`` files, a list of them, or the ``.tgz``. It
    may instead be SBayesRC's annotation table (``annot_baseline2.2.txt``, or
    the ``.zip`` it ships in): ``SNP``, an all-ones ``Intercept``, then the
    same baseline-LD v2.2 columns. Every annotation column except
    ``drop_columns`` (``base`` is the constant S-LDSC carries as an intercept,
    and a table's ``Intercept`` is always dropped; the samplers supply
    their own intercept) becomes a panel column, in file
    order. A cache variant is matched by rsID, then -- when
    ``match_positions`` and the file has positions (not SBayesRC's table) --
    by chromosome and position, and the match kind is recorded.

    With ``match_positions`` and positions in the file, an rsID row is also
    checked against the cache's locus, and rows rank, best first: rsID at the
    cache's chromosome and position, rsID at another or unparsable position on
    the same chromosome (another build or a merged rsID; ``n_id_moved`` counts
    these variants and ``n_id_moved_rows`` counts all such source rows), then
    position alone. A row replaces an earlier match only with
    a higher rank, so source order cannot let a stray row win over the exact
    one; among equal ranks the first row wins. ``n_duplicate_rows`` counts
    discarded rows, including superseded matches. An rsID row on another
    chromosome is not an ID match (``n_id_other_chromosome`` counts these
    rows), though it can still match by position. Both counts warn. Pass
    ``match_positions=False`` for a source on another genome build: rsIDs
    alone then decide, and the first matching row wins. Repeated cache IDs
    require a unique exact locus, otherwise the builder skips the row and
    warns (``n_ambiguous_id_rows``).

    Writes a compressed NPZ at ``out_path`` and returns its summary:
    ``n_variants``, ``n_columns``, ``n_matched_id``, ``n_matched_position``,
    ``n_id_moved``, ``n_id_other_chromosome``, ``n_missing``, ``coverage``,
    ``positions_sha256`` (whenever positions were compared) and the source
    files with their SHA-256.
    Source digests cover the full decompressed UTF-8 text, including the
    header, with universal newlines. Older summaries without
    ``content_sha256_scope`` hashed only the data rows.
    ``progress``, when given, receives ``{"file", "rows"}`` after each file.
    """
    ids, chrom, pos = _cache_variants(ld_cache)
    n = int(ids.size)
    index, repeated = _index_rows(ids.tolist())
    repeated_loci = {}
    n_ambiguous = 0
    position_index = None
    cache_chrom = cache_pos = None
    drop = set(drop_columns or ())
    names = None
    values = None
    matched_by = np.zeros(n, dtype=np.uint8)
    rank = np.zeros(n, dtype=np.uint8)
    n_other_chromosome = n_moved_rows = n_duplicates = 0
    chrom_memo = {}
    sources = []
    for label, location, opener in _annotation_sources(source):
        handle = opener()
        rows_seen = 0
        pending = {}
        digest = hashlib.sha256()
        try:
            header_line = handle.readline()
            digest.update(header_line.encode("utf-8"))
            header = header_line.rstrip("\n").split("\t")
            if tuple(header[:4]) == _ANNOT_LEADING:
                id_col, first, has_pos = 2, 4, True
            elif tuple(header[:2]) == _SNP_LEADING:
                id_col, first, has_pos = 0, 2, False
                drop.add("Intercept")
            else:
                raise ValueError(
                    f"{label}: expected columns {' '.join(_ANNOT_LEADING)} "
                    f"(S-LDSC .annot) or {' '.join(_SNP_LEADING)} (SBayesRC "
                    f"table) first, got {header[:4]}")
            if has_pos and match_positions and position_index is None:
                # Built on first use: ~190 B per variant SBayesRC's table never needs.
                position_index = {}
                cache_chrom = [_norm_chrom(c) for c in chrom.tolist()]
                cache_pos = pos.tolist()
                for i, key in enumerate(zip(cache_chrom, cache_pos)):
                    position_index.setdefault(key, i)
                for first_row, rows in repeated.items():
                    loci = repeated_loci[first_row] = {}
                    for row in rows:
                        key = (cache_chrom[row], cache_pos[row])
                        loci[key] = None if key in loci else row
            check_locus = has_pos and position_index is not None
            file_names = header[first:]
            file_keep = [k for k, column in enumerate(file_names)
                         if column not in drop]
            file_selected = [file_names[k] for k in file_keep]
            if names is None:
                names = file_selected
                values = np.zeros((n, len(names)), dtype=np.float32)
            elif file_selected != names:
                raise ValueError(
                    f"{label}: annotation columns differ from the first file")
            for line in handle:
                rows_seen += 1
                digest.update(line.encode("utf-8"))
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 1 and not parts[0].strip():
                    continue
                if len(parts) < len(header):
                    raise ValueError(f"{label} line {rows_seen + 1}: expected {len(header)} "
                                     f"annotation fields, got {len(parts)}")
                i = index.get(parts[id_col])
                row_rank = _RANK_ID
                locus = None
                if check_locus:
                    label_chrom = chrom_memo.get(parts[0])
                    if label_chrom is None:
                        label_chrom = chrom_memo[parts[0]] = _norm_chrom(parts[0])
                    try:
                        locus = (label_chrom, int(parts[1]))
                    except ValueError:
                        locus = None
                    if i in repeated:
                        i = repeated_loci[i].get(locus)
                        if i is None:
                            n_ambiguous += 1
                            continue
                    # A position that does not parse cannot confirm the locus.
                    if i is not None and (locus is None
                                          or locus != (cache_chrom[i], cache_pos[i])):
                        if label_chrom == cache_chrom[i]:
                            row_rank = _RANK_ID_MOVED
                            n_moved_rows += 1
                        else:
                            n_other_chromosome += 1
                            i = None
                    if i is None and locus is not None:
                        i = position_index.get(locus)
                        row_rank = _RANK_POSITION
                elif i in repeated:
                    n_ambiguous += 1
                    continue
                if i is None:
                    continue
                if rank[i]:
                    # One row loses on every collision, even a replacement.
                    n_duplicates += 1
                    if rank[i] >= row_rank:
                        continue
                rank[i] = row_rank
                matched_by[i] = (_MATCH_POSITION if row_rank == _RANK_POSITION
                                 else _MATCH_ID)
                pending[i] = (rows_seen + 1, [parts[first + k] for k in file_keep])
                if len(pending) >= 65_536:
                    _flush_rows(values, pending, label)
            _flush_rows(values, pending, label)
        finally:
            handle.close()
        sources.append({"file": label, "location": location, "rows": rows_seen,
                        "content_sha256": digest.hexdigest(),
                        "content_sha256_scope": "full-text-utf8-lf"})
        if progress is not None:
            progress({"file": label, "rows": rows_seen})
    if names is None:
        raise ValueError("no baselineLD annotation file was found in the source")
    found = matched_by > 0
    n_moved = int((rank == _RANK_ID_MOVED).sum())
    if n_ambiguous:
        warnings.warn(
            f"skipped {n_ambiguous} ambiguous annotation row(s) for repeated "
            "cache IDs without a unique matching locus", UserWarning, stacklevel=2)
    if n_duplicates:
        warnings.warn(
            f"discarded {n_duplicates} duplicate annotation row(s) for cache variants. "
            "The best match wins, with ties going to the first row.",
            UserWarning, stacklevel=2)
    if n_moved_rows or n_other_chromosome:
        warnings.warn(
            f"annotation rsIDs disagree with the cache's loci: {n_moved_rows} row(s) "
            f"had another or unreadable position on the same chromosome "
            f"({n_moved} variant(s) retained these matches) and "
            f"{n_other_chromosome} row(s) naming another chromosome were not used "
            "by rsID. Check that the source and the cache share a genome build, "
            "or pass match_positions=False to match by rsID alone.",
            UserWarning, stacklevel=2)
    n_position = int((matched_by == _MATCH_POSITION).sum())
    n_id = int((matched_by == _MATCH_ID).sum())
    if n_position and n_position >= n_id:
        warnings.warn(
            f"{n_position}/{n_position + n_id} matched variants rely on position alone. "
            "Check that annotation and cache IDs use the same convention and genome build.",
            UserWarning, stacklevel=2)
    is_binary = np.array([bool(np.all((values[:, j] == 0.0) | (values[:, j] == 1.0)))
                          for j in range(values.shape[1])])
    kinds = np.where(is_binary, "binary", "continuous")
    # Cast column by column: ``values[:, is_binary]`` would be a full float32 copy.
    binary = np.empty((n, int(is_binary.sum())), dtype=np.uint8)
    for k, j in enumerate(np.flatnonzero(is_binary)):
        binary[:, k] = values[:, j]
    summary = {
        "name": name, "schema": PANEL_SCHEMA, "n_variants": n,
        "n_columns": int(len(names)),
        "n_binary": int(is_binary.sum()),
        "n_continuous": int((~is_binary).sum()),
        "n_matched_id": n_id,
        "n_matched_position": n_position,
        "n_duplicate_rows": n_duplicates,
        "n_id_moved_rows": n_moved_rows,
        "n_id_moved": n_moved,
        "n_ambiguous_id_rows": n_ambiguous,
        "n_id_other_chromosome": int(n_other_chromosome),
        # The cache's loci decided rsID matches as well as positional ones.
        "positions_sha256": (positions_sha256(chrom, pos) if position_index is not None
                             else None),
        "n_missing": int((~found).sum()),
        "coverage": float(found.mean()) if n else 0.0,
        "drop_columns": sorted(drop),
        "sources": sources,
        "built_with": f"ldpred3 {__version__}",
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from .genotype_io import _atomic_output
    # A unique staging file: concurrent builders of one panel never share it,
    # and a failed build leaves neither a partial panel nor a stray file.
    with _atomic_output(out_path, "wb") as handle:
        np.savez_compressed(
            handle,
            schema=np.int64(PANEL_SCHEMA), name=np.array(name),
            names=np.array(names), kinds=kinds,
            binary=binary,
            continuous=np.ascontiguousarray(values[:, ~is_binary], dtype=np.float32),
            matched_by=matched_by,
            ids_sha256=np.array(ids_sha256(ids)),
            n_variants=np.int64(n),
            summary=np.array(json.dumps(summary)))
    return summary


@dataclass
class AnnotationPanel:
    """A loaded annotation panel: every column for every cache variant.

    ``names`` and ``kinds`` (``binary`` / ``continuous``) are parallel;
    ``matched_by`` is 0 for a variant with no annotation row, 1 for an rsID
    match, 2 for a positional match. Columns are held as ``uint8`` and
    ``float32`` blocks; :meth:`matrix` assembles the ``float32`` design a fit
    consumes for a subset of variants.
    """

    name: str
    names: np.ndarray
    kinds: np.ndarray
    matched_by: np.ndarray = field(repr=False)
    ids_sha256: str
    n_variants: int
    summary: dict
    _binary: np.ndarray = field(repr=False)
    _continuous: np.ndarray = field(repr=False)

    @property
    def found(self):
        """Boolean mask of cache variants matched to an annotation row."""
        return self.matched_by > 0

    @property
    def coverage(self) -> float:
        """Fraction of cache variants matched to an annotation row (0 if empty)."""
        return float(self.found.mean()) if self.n_variants else 0.0

    @property
    def binary_names(self):
        """Names of the binary (``uint8``) columns, in panel order."""
        return [str(n) for n, k in zip(self.names, self.kinds) if k == "binary"]

    def matrix_names(self, indices=None, *, missing_indicator=True) -> list:
        """Column names of :meth:`matrix` for the same arguments."""
        names = [str(v) for v in self.names]
        if missing_indicator and self._needs_missing_column(indices):
            names.append(MISSING_COLUMN)
        return names

    def _needs_missing_column(self, indices):
        indices = _panel_rows(indices, self.n_variants)
        found = self.found if indices is None else self.found[indices]
        return bool((~found).any())

    def matrix(self, indices=None, *, missing_indicator=True) -> np.ndarray:
        """The ``float32`` ``(m, d)`` design for ``indices`` (all variants when None).

        Binary and continuous columns return to file order. When any selected
        variant has no annotation row and ``missing_indicator`` is set, a
        trailing ``missing_annotation`` column marks those rows; their other
        columns are zero. A design with no missing rows gets no such column,
        so a panel that covers the fit exactly reproduces the source columns.
        """
        indices = _panel_rows(indices, self.n_variants)
        extra = missing_indicator and self._needs_missing_column(indices)
        return self._matrix(indices, extra)

    def _matrix(self, indices, extra):
        """Keep the missing column consistent across tiles of a selection."""
        m = self.n_variants if indices is None else indices.size
        d = int(self.names.size)
        out = np.empty((m, d + extra), dtype=np.float32)
        is_binary = self.kinds == "binary"
        binary_columns = np.flatnonzero(is_binary)
        continuous_columns = np.flatnonzero(~is_binary)
        # Row bands avoid a second selected design beside the result.
        for lo in range(0, m, 8_192):
            hi = min(m, lo + 8_192)
            take = slice(lo, hi) if indices is None else indices[lo:hi]
            out[lo:hi, binary_columns] = self._binary[take]
            out[lo:hi, continuous_columns] = self._continuous[take]
        if extra:
            matches = self.matched_by if indices is None else self.matched_by[indices]
            out[:, d] = matches == _MATCH_NONE
        return out

    def categories(self, index, *, exclude_suffixes=(".flanking.500",),
                   exclude_prefixes=("MAFbin",)) -> list:
        """Names of the binary annotations that are 1 for one cache variant.

        Flanking-window and MAF-bin columns are excluded by default because
        they describe position relative to a feature, or frequency, rather
        than a functional category a reader wants listed.
        """
        index = int(index)
        if not self.found[index]:
            return []
        binary_names = self.binary_names
        row = self._binary[index]
        out = []
        for value, column in zip(row.tolist(), binary_names):
            if not value:
                continue
            if any(column.endswith(s) for s in exclude_suffixes):
                continue
            if any(column.startswith(p) for p in exclude_prefixes):
                continue
            out.append(column)
        return out


def load_annotation_panel(path, *, variant_ids=None,
                          name: Optional[str] = None) -> AnnotationPanel:
    """Load a panel written by :func:`build_annotation_panel`.

    ``variant_ids`` checks the ordered IDs. When the builder compared the
    source's positions with the cache, it also recorded
    ``summary["positions_sha256"]`` for comparison with the target cache's
    ordered chromosomes and positions.
    ``name`` checks the annotation set.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        missing = _PANEL_KEYS - set(archive.files)
        if missing:
            raise ValueError(f"{path} is not an annotation panel: missing {sorted(missing)}")
        schema = _panel_integer(archive["schema"], "schema", path)
        if schema != PANEL_SCHEMA:
            raise ValueError(f"{path}: annotation panel schema {schema} is not {PANEL_SCHEMA}")
        panel_name = _panel_scalar(archive["name"], "name", path)
        if name is not None and panel_name != name:
            raise ValueError(f"{path} holds {panel_name!r}, not {name!r}")
        names = np.asarray(archive["names"]).astype(str)
        kinds = np.asarray(archive["kinds"]).astype(str)
        binary = np.asarray(archive["binary"])
        continuous = np.asarray(archive["continuous"])
        matched_by = np.asarray(archive["matched_by"])
        digest = _panel_scalar(archive["ids_sha256"], "ids_sha256", path)
        n = _panel_integer(archive["n_variants"], "n_variants", path)
        summary = json.loads(_panel_scalar(archive["summary"], "summary", path))
    if (n < 0 or names.ndim != 1 or kinds.shape != names.shape
            or matched_by.shape != (n,) or not isinstance(summary, dict)):
        raise ValueError(f"{path}: inconsistent panel arrays")
    if np.any((kinds != "binary") & (kinds != "continuous")):
        raise ValueError(f"{path}: unknown annotation column kind")
    n_binary = int(np.count_nonzero(kinds == "binary"))
    if (binary.shape != (n, n_binary)
            or continuous.shape != (n, names.size - n_binary)):
        raise ValueError(f"{path}: panel blocks do not match its column names")
    if (not np.issubdtype(matched_by.dtype, np.integer)
            or np.any((matched_by < 0) | (matched_by > _MATCH_POSITION))):
        raise ValueError(f"{path}: invalid panel match kinds")
    if (np.issubdtype(binary.dtype, np.complexfloating)
            or (not np.issubdtype(binary.dtype, np.number)
                and binary.dtype != np.bool_)):
        raise ValueError(f"{path}: binary annotations must be numeric")
    if (not np.issubdtype(continuous.dtype, np.number)
            or np.issubdtype(continuous.dtype, np.complexfloating)):
        raise ValueError(f"{path}: continuous annotations must be numeric")
    # Validate in bounded bands before casts can conceal invalid values.
    for lo in range(0, n, 8_192):
        b, c = binary[lo:lo + 8_192], continuous[lo:lo + 8_192]
        missing = matched_by[lo:lo + 8_192] == _MATCH_NONE
        if np.any((b != 0) & (b != 1)):
            raise ValueError(f"{path}: binary annotations must contain only zero or one")
        if (not np.all(np.isfinite(c))
                or np.any(np.abs(c) > np.finfo(np.float32).max)):
            raise ValueError(f"{path}: annotation values must be finite")
        if np.any(b[missing] != 0) or np.any(c[missing] != 0):
            raise ValueError(f"{path}: unmatched annotation rows must be zero")
    if variant_ids is not None:
        given = np.asarray(variant_ids)
        if given.ndim != 1 or given.size != n or ids_sha256(given) != digest:
            raise ValueError(
                f"{path} was built for a different set of variants than this "
                "LD cache; rebuild the panel for this cache generation")
    return AnnotationPanel(
        name=panel_name, names=names, kinds=kinds,
        matched_by=matched_by.astype(np.uint8, copy=False),
        ids_sha256=digest, n_variants=n, summary=summary,
        _binary=binary.astype(np.uint8, copy=False),
        _continuous=continuous.astype(np.float32, copy=False))


def _panel_scalar(value, label, path):
    value = np.asarray(value)
    if value.size != 1:
        raise ValueError(f"{path}: panel {label} must be scalar")
    return str(value.reshape(-1)[0])


def _panel_integer(value, label, path):
    value = np.asarray(value)
    if value.size != 1 or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"{path}: panel {label} must be an integer scalar")
    return int(value.reshape(-1)[0])


def _panel_rows(indices, n):
    if indices is None:
        return None
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError("annotation panel rows must be one-dimensional")
    if indices.dtype == np.bool_:
        if indices.size != n:
            raise ValueError("annotation panel row mask has the wrong length")
        return np.flatnonzero(indices)
    if not indices.size:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("annotation panel rows must be integers")
    if indices.min() < 0 or indices.max() >= n:
        raise ValueError("annotation panel rows out of range")
    return indices


def is_annotation_panel(path):
    """Recognize panel-shaped NPZ files; the loader validates their schema.

    Recognition deliberately includes incomplete or future panels, so a
    pipeline reports the schema error instead of parsing binary NPZ as text.
    """
    if not str(path).endswith(".npz"):
        return False
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {"names", "kinds", "ids_sha256"} <= set(archive.files)
    except (OSError, ValueError):
        return False


def read_annotation_panel(path, variant_ids, rows, *, return_metadata=False,
                          missing_indicator=True, coordinates=None):
    """Read selected rows. When binding a fit, pass its full ordered (chrom, pos).

    Coordinates must match the loci the builder checked rows against
    (``positions_sha256``). Panels built from rsIDs alone record none and need
    only their ordered ID digest.
    """
    return _read_annotation_panel(path, variant_ids, rows, return_metadata=return_metadata,
                                  missing_indicator=missing_indicator, coordinates=coordinates)


def _read_annotation_panel(path, variant_ids, rows, *, return_metadata=False,
                           missing_indicator=True, coordinates=None, prepare=None):
    """Offer the bound rows to the fitter before expanding a dense matrix."""
    panel = load_annotation_panel(path, variant_ids=variant_ids)
    if coordinates is not None:
        digest = panel.summary.get("positions_sha256")
        # Before 0.11.9 even complete ID coverage could hide a wrong-locus
        # match. Only a current builder can attest to an ID-only source.
        if ("n_id_other_chromosome" not in panel.summary
                or "positions_sha256" not in panel.summary
                or (digest is None and np.any(panel.matched_by == _MATCH_POSITION))):
            raise ValueError(
                f"{path}: annotation panel lacks coordinate provenance; "
                "rebuild it for this reference")
        if digest is not None and digest != positions_sha256(*coordinates):
            raise ValueError(
                f"{path}: annotation panel coordinates differ from the bound "
                "variants; rebuild the panel for this reference")
    rows = _panel_rows(rows, panel.n_variants)
    if rows is None:
        rows = np.arange(panel.n_variants)
    found = panel.matched_by[rows] > 0
    if rows.size and not found.any():
        raise ValueError(
            f"{path}: none of {rows.size} selected variants matched the "
            "annotation panel; check the annotation IDs and genome build")
    names = panel.matrix_names(rows, missing_indicator=missing_indicator)
    matrix = None if prepare is None else prepare(panel, rows, names)
    if matrix is None:
        matrix = panel.matrix(rows, missing_indicator=missing_indicator)
    if not return_metadata:
        return matrix, names
    metadata = {
        "path": str(path), "panel": panel.name,
        "annotation_names": names,
        "n_annotation_columns": len(names),
        "n_target": int(rows.size), "n_matched": int(found.sum()),
        "n_missing": int((~found).sum()),
        "coverage": float(found.mean()) if rows.size else 0.0,
        "missing_indicator": bool(missing_indicator) and not bool(found.all()),
        "ids_sha256": panel.ids_sha256,
    }
    return matrix, names, metadata


_ID_ALIASES = ("snp", "rsid", "rs", "id", "variant_id", "markername", "snpid", "hm_rsid")
_COORDINATE_COLUMNS = {"chr", "chrom", "chromosome", "bp", "pos", "position",
                       "base_pair_location", "cm"}


def _annotation_table_header(fh, path):
    first = fh.readline().rstrip("\n")
    if not first:
        raise ValueError(f"{path}: annotation file is empty")
    delim = "\t" if "\t" in first else ("," if "," in first else None)
    header = first.split(delim)
    lower = [h.strip().lower() for h in header]
    id_col = next((i for i, h in enumerate(lower) if h in _ID_ALIASES), None)
    if id_col is None:
        raise ValueError(f"{path}: no SNP-id column found in header {header}. "
                         f"Accepted names: {', '.join(_ID_ALIASES)}")
    dropped_at = [i for i, h in enumerate(lower) if h in _COORDINATE_COLUMNS]
    annot_cols = [i for i in range(len(header)) if i != id_col and i not in dropped_at]
    if not annot_cols:
        raise ValueError(f"{path}: annotation file has no annotation columns")
    return (delim, id_col, annot_cols, [header[i] for i in annot_cols],
            [header[i] for i in dropped_at])


def _annotation_resource_stats(path):
    """Size the aligned design and full panel read from headers alone."""
    if is_annotation_panel(path):
        from .ld import _npz_payload_header
        with np.load(path, allow_pickle=False) as archive:
            names, _, _ = _npz_payload_header(archive, "names", "annotation panel")
            if len(names) != 1:
                raise ValueError(f"{path}: panel column names must be a vector")
            # Budget the stored arrays and any simultaneous dtype conversions.
            read_bytes = 0
            for key, dtype in (("binary", np.uint8), ("continuous", np.float32),
                               ("matched_by", np.uint8)):
                shape, stored, size = _npz_payload_header(archive, key, "annotation panel")
                read_bytes += size
                if stored != dtype:
                    read_bytes += math.prod(shape) * np.dtype(dtype).itemsize
        return {"columns": names[0] + 1, "itemsize": 4, "panel_bytes": read_bytes}
    op = gzip.open if str(path).endswith((".gz", ".bgz")) else open
    with op(path, "rt") as fh:
        _, _, cols, _, _ = _annotation_table_header(fh, path)
    # The reader allocates the extra column before knowing the coverage.
    return {"columns": len(cols) + 1, "itemsize": 8, "panel_bytes": None}


def _flush_table_rows(pending, A, filled, delim, cols):
    """Parse distinct target rows together. Return the number left unmatched."""
    k = len(cols)
    # loadtxt strips the ASCII file/group/record/unit separators as
    # whitespace even inside delimited fields. float() rejects them.
    batch = None
    if delim is None or not any("\x1c" in s or "\x1d" in s or "\x1e" in s or "\x1f" in s
                                for s in pending.values()):
        try:
            batch = np.loadtxt(pending.values(), delimiter=delim, comments=None,
                               usecols=cols, ndmin=2)
        except ValueError:
            pass
    if batch is None:
        # Keep float() syntax (including underscores) and reject only the
        # malformed rows of a ragged or non-numeric batch.
        bad = 0
        for r, line in pending.items():
            fields = line.rstrip("\n").split(delim)
            try:
                values = [float(fields[i]) for i in cols]
            except (IndexError, ValueError):
                bad += 1
                continue
            if not all(map(math.isfinite, values)):
                bad += 1
                continue
            A[r, :k] = values
            filled[r] = True
    else:
        rows = np.fromiter(pending, dtype=np.intp, count=len(pending))
        valid = np.isfinite(batch).all(axis=1)
        bad = int(len(rows) - valid.sum())
        if bad:
            rows, batch = rows[valid], batch[valid]
        A[rows, :k] = batch
        filled[rows] = True
    pending.clear()
    return bad


def read_annotations(path, variant_ids, *, return_metadata=False,
                     missing_indicator=True):
    """Read a per-SNP annotation table, aligned to ``variant_ids``.

    Accepts tab, comma, or whitespace delimiters and optional gzip compression.
    Chromosome, position and cM columns are dropped and recorded in any
    order, including the S-LDSC ``CHR BP SNP CM`` header.
    Missing IDs receive zeros; under 50% coverage warns and zero matches fails.
    Each occurrence of a target ID receives the first valid source row.
    Malformed rows and later duplicates are ignored with a warning.
    With ``missing_indicator=True`` (the default) and incomplete coverage, a
    trailing ``missing_annotation`` column is appended that is 1.0 exactly on
    unmatched variants, so systematic missingness becomes its own category
    instead of a spurious "in no category" signal.

    Returns ``(A, names)`` with ``A`` of shape ``(len(variant_ids), K)`` and
    ``names`` the annotation column headers. With ``return_metadata=True``, a
    third dictionary records the file path, column names, matched/zero-filled
    target counts, coverage, target-row parse/duplicate counts, whether the
    missing indicator was appended, and the ``ids_sha256`` digest of the
    target IDs. The parse/duplicate counts cover rows carrying a requested
    target ID, not the whole file.
    """
    name = str(path)
    op = gzip.open if name.endswith((".gz", ".bgz")) else open
    malformed = duplicates = 0
    variant_ids = np.asarray(variant_ids)
    if variant_ids.ndim != 1:
        raise ValueError("variant_ids must be one-dimensional")
    # UTF-8 with surrogate escapes, as PLINK metadata is read, so an ID with
    # non-UTF-8 bytes matches the same bytes in a .bim.
    with op(path, "rt", encoding="utf-8", errors="surrogateescape") as fh:
        delim, id_col, annot_cols, names, dropped_coordinate_columns = (
            _annotation_table_header(fh, path))

        # Stream the table; parse numeric fields only for target IDs.
        row_of, repeated = _index_rows(_id_strings(variant_ids))
        K = len(annot_cols)
        # Room for the missing indicator up front: column_stack would hold a
        # second full (m, K+1) copy while A is alive.
        A = np.zeros((len(variant_ids), K + 1 if missing_indicator else K))
        filled = np.zeros(len(variant_ids), dtype=bool)
        pending = {}
        batch_rows = max(1, min(512, 32_768 // K))
        for line in fh:
            if line == "\n":
                continue
            fields = line.rstrip("\n").split(delim, id_col + 1)
            if id_col >= len(fields):
                continue
            key = fields[id_col]
            r = row_of.get(key)
            if r is None:
                continue
            # A second row can win if the first was malformed.
            if r in pending:
                malformed += _flush_table_rows(pending, A, filled, delim, annot_cols)
            if filled[r]:
                duplicates += 1
            elif not key:
                malformed += 1
            else:
                pending[r] = line
                if len(pending) >= batch_rows:
                    malformed += _flush_table_rows(pending, A, filled, delim, annot_cols)
        if pending:
            malformed += _flush_table_rows(pending, A, filled, delim, annot_cols)
    for first, rows in repeated.items():
        if filled[first]:
            A[rows[1:]] = A[first]
            filled[rows[1:]] = True
    matched = int(filled.sum())
    if matched == 0:
        if malformed:
            raise ValueError(
                f"{path}: no valid annotation rows for the target IDs. "
                f"Rejected {malformed} malformed row(s) or rows with non-finite values")
        raise ValueError(
            f"{path}: none of {len(variant_ids)} target variant IDs matched the "
            "annotation table; check the ID column and genome build")
    coverage = matched / len(variant_ids) if len(variant_ids) else 0.0
    messages = []
    if dropped_coordinate_columns:
        coords = "/".join(dropped_coordinate_columns)
        kind = "S-LDSC " if coords.lower() == "chr/bp/cm" else ""
        messages.append(f"dropped {kind}coordinate columns {coords}")
    if malformed:
        messages.append(f"ignored {malformed} malformed row(s) or rows with non-finite values")
        if matched < len(variant_ids):
            messages.append("targets without a valid row are zero-filled"
                            + (" and marked missing_annotation" if missing_indicator else ""))
    if duplicates:
        messages.append(f"ignored {duplicates} duplicate-ID row(s) after the first")
    if coverage < 0.5:
        messages.append(
            f"low target coverage: {matched}/{len(variant_ids)} variants matched")
    if messages:
        warnings.warn(f"{path}: " + "; ".join(messages), UserWarning,
                      stacklevel=2)
    n_missing = len(variant_ids) - matched
    appended = bool(missing_indicator) and n_missing > 0
    if appended:
        A[~filled, K] = 1.0
        names = list(names) + [MISSING_COLUMN]
    elif A.shape[1] != K:
        A = _drop_last_column(A)
    metadata = {
        "path": name,
        "annotation_names": list(names),
        "dropped_coordinate_columns": dropped_coordinate_columns,
        "n_annotation_columns": int(A.shape[1]),
        "n_target": int(len(variant_ids)),
        "n_matched": int(matched),
        "n_matched_id": int(matched),
        "n_zero_filled": int(n_missing),
        "n_missing": int(n_missing),
        "coverage": float(coverage),
        "missing_indicator": appended,
        "ids_sha256": ids_sha256(variant_ids),
        "n_malformed_rows": int(malformed),
        "n_duplicate_rows": int(duplicates),
        "n_duplicate_target_ids": len(variant_ids) - len(row_of),
    }
    return (A, names, metadata) if return_metadata else (A, names)


_COMPACT_ROWS = 8_192


def _drop_last_column(A):
    """Drop the last column of a C-contiguous owning ``A`` in place.

    Rows move forward over the flat buffer a block at a time (a destination
    never reaches a later block's source), so the transient is one block, not
    a second matrix; ``resize`` then trims the tail.
    """
    m, width = A.shape
    k = width - 1
    flat = A.reshape(-1)
    for lo in range(0, m, _COMPACT_ROWS):
        hi = min(lo + _COMPACT_ROWS, m)
        flat[lo * k:hi * k] = A[lo:hi, :k].reshape(-1)
    del flat
    A.resize((m, k), refcheck=False)
    return A
