"""Download VIPRS references and convert local magenpy Zarr v2 LD blocks.

The source stores consecutive strict-upper-triangle entries, quantized to
signed int8 / 127. Its metadata/maf is the frequency of A1, not necessarily
the minor allele. We preserve both conventions, and preserve block boundaries.
LR8 is a new PSD approximation; D8 preserves the released quantized values.
See docs/ld-importers.md#3-viprs for provenance, resource bounds and limitations.
"""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
from http.client import IncompleteRead
import io
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np

from . import __version__
from ._memory_guard import available_memory_bytes, self_current_rss_bytes
from .ld import _save_ld_blocks_mmap_stream, load_ld_blocks, read_ld_cache_metadata
from .reference_identity import write_reference_record
from .ld_repr import (
    _LR8_F32_MIN_SIZE, _LR8_F32_SUBSET_EIGH_MIN_SIZE, _SUBSET_EIGH_MAX_RANK_FRACTION,
    _SUBSET_EIGH_MIN_SIZE, LowRankLD, _f32_cutoff_is_ambiguous, _finalize_lowrank,
    dequantize_ld, _select_rank, _trim_factor_to_unit_diagonal, _ppca_eigenvalues, _isolated_rows, ld_matmul, lowrank_ld)
from .panukb import _check_file, _identity, _json, _local, _lock, _read_json, _sha


RECORD = "14614207"
# Immutable Zenodo record: filenames, compressed bytes, provider MD5.
PANELS = {
    "EUR-18m": ("EUR_18m_variants.tar.gz", 20632308030, "e935cb6f5ede6f9cc20ef386eaea8152"),
    "EUR-hm3": ("EUR.tar.gz", 309648007, "41826edf74f9cc14b3e97024119ad2e6"),
    "AFR-hm3": ("AFR.tar.gz", 228483483, "77e9c6c62ea36f88c894694e68611d99"),
    "AMR-hm3": ("AMR.tar.gz", 260714249, "18c8130e167ce8cc404693524c74571e"),
    "CSA-hm3": ("CSA.tar.gz", 357707945, "38958331db0aba28edbd0eeec924d92a"),
    "EAS-hm3": ("EAS.tar.gz", 272306342, "783ad30af1557875acc1ab6e7c32897e"),
    "MID-hm3": ("MID.tar.gz", 359387275, "79a8ece6420d2a0d579d4fef1626a953"),
}
ARRAYS = ("matrix/data", "matrix/indptr", "metadata/snps", "metadata/a1",
          "metadata/a2", "metadata/maf", "metadata/bp")


def _digests(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            md5.update(chunk); sha.update(chunk)
    return {"bytes": Path(path).stat().st_size, "md5": md5.hexdigest(),
            "sha256": sha.hexdigest()}


def _verify_archive(path, panel):
    _, size, md5 = PANELS[panel]
    result = _digests(path)
    if result["bytes"] != size or result["md5"] != md5:
        raise ValueError(f"archive size/MD5 mismatch for {panel}: {path}")
    return result


def download_file(url, path, *, size, md5, retries=3):
    """Resume an HTTP transfer, then check the entire provider checksum."""
    if size < 1 or retries < 1 or not re.fullmatch(r"[0-9a-f]{32}", md5):
        raise ValueError("invalid download size, checksum or retry count")
    path = _local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial, receipt = Path(str(path) + ".part"), Path(str(path) + ".download.json")
    identity = {"url": url, "expected_bytes": size, "expected_md5": md5}
    with _lock(str(path) + ".lock"):
        if path.exists():
            result = _digests(path)
            if result["bytes"] != size or result["md5"] != md5:
                raise ValueError("existing archive checksum mismatch; choose a new destination")
            # Same endpoint rule as the partial branch below: the receipt is the
            # campaign's provenance record, so a rerun naming a different mirror
            # must not silently re-attribute bytes it never fetched.
            if receipt.exists():
                stored_url = _read_json(receipt).get("url")
                if stored_url is not None and stored_url != url:
                    raise ValueError(
                        "archive already downloaded from a different endpoint "
                        f"({stored_url}); use a new download directory rather than "
                        "re-attributing these bytes to the current --mirror")
            _json(receipt, {**identity, **result, "complete": True})
            return path
        if partial.exists() and (not receipt.exists() or
                any(_read_json(receipt).get(k) != v for k, v in identity.items())):
            raise ValueError("partial download belongs to different inputs; use a new directory")
        _json(receipt, {**identity, "complete": False})
        for attempt in range(retries):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == size:
                break
            if offset > size:
                raise ValueError("partial download is larger than the expected archive")
            request = Request(url, headers={"Range": f"bytes={offset}-",
                                            "Accept-Encoding": "identity",
                                            "User-Agent": "LDpred3-VIPRS-importer"})
            try:
                with urlopen(request, timeout=45) as response:
                    status = response.status
                    if status == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                             response.headers.get("Content-Range", ""))
                        if not match or int(match[1]) != offset or int(match[3]) != size or not offset <= int(match[2]) < size:
                            raise ValueError("invalid HTTP Content-Range; refusing to append")
                        expected_end = int(match[2]) + 1
                    elif status == 200:
                        # A server ignoring Range returned a fresh entire representation.
                        offset, expected_end = 0, size
                    else:
                        raise OSError(f"unexpected HTTP status {status}")
                    with open(partial, "ab" if offset else "wb") as handle:
                        progress = handle.tell() // (256 << 20)
                        for chunk in iter(lambda: response.read(8 << 20), b""):
                            if handle.tell() + len(chunk) > expected_end:
                                raise ValueError("HTTP response exceeds its declared range")
                            handle.write(chunk)
                            if handle.tell() // (256 << 20) > progress:
                                progress = handle.tell() // (256 << 20)
                                print(f"download: {handle.tell() / 2**30:.2f} / {size / 2**30:.2f} GiB", flush=True)
                        handle.flush(); os.fsync(handle.fileno())
                        if handle.tell() != expected_end or expected_end != size:
                            raise OSError("incomplete HTTP transfer; partial data retained")
                break
            except (OSError, IncompleteRead):
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        result = _digests(partial)
        if result["bytes"] != size or result["md5"] != md5:
            partial.unlink()  # An owned, complete but corrupt temporary file cannot resume.
            raise ValueError("download checksum mismatch; discarded corrupt partial archive")
        os.replace(partial, path)
        _json(receipt, {**identity, **result, "complete": True})
    return path


def download(panel, out_dir, *, mirror="auto"):
    """Fetch one pinned ``PANELS`` archive into ``out_dir``, checking size and MD5."""
    name, size, md5 = PANELS[panel]
    if mirror == "auto":
        mirror = "zenodo" if panel == "EUR-18m" else "github"
    if mirror == "github":
        if panel == "EUR-18m":
            raise ValueError("the pinned GitHub release has no verified EUR-18m mirror")
        url = f"https://github.com/shz9/viprs/releases/download/v0.1.2/{name}"
    elif mirror == "zenodo":
        url = f"https://zenodo.org/records/{RECORD}/files/{name}?download=1"
    else:
        raise ValueError("unknown mirror")
    return download_file(url, _local(out_dir) / name, size=size, md5=md5)


def _chroms(chrom):
    if chrom is None:
        return None
    result = sorted(set(int(c) for c in chrom))
    if not result or any(c < 1 or c > 22 for c in result):
        raise ValueError("chromosomes must be autosomes 1 through 22")
    return result


def unpack(archive, out_dir, *, panel, chrom=None):
    """Verify a pinned archive and atomically extract regular files only."""
    archive, out_dir = _local(archive), _local(out_dir)
    selected = _chroms(chrom)
    if out_dir.exists():
        raise ValueError("unpack destination already exists; choose a new directory")
    archive_record = _verify_archive(archive, panel)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with _lock(str(out_dir) + ".lock"):
        temporary = Path(tempfile.mkdtemp(prefix=out_dir.name + ".tmp-", dir=out_dir.parent))
        try:
            files, seen = [], set()
            with tarfile.open(archive, "r|gz") as bundle:
                for member in bundle:
                    name = PurePosixPath(member.name)
                    if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                        raise ValueError("unsafe archive path")
                    if not (member.isdir() or member.isfile()) or member.issparse():
                        raise ValueError("archive links, sparse files and special files are forbidden")
                    if member.isdir():
                        continue
                    key = str(name)
                    if key in seen or key == "viprs-unpack.json":
                        raise ValueError("duplicate or reserved archive filename")
                    seen.add(key)
                    chromosomes = [int(p[4:]) for p in name.parts if re.fullmatch(r"chr_\d+", p)]
                    if selected is not None and not any(c in selected for c in chromosomes):
                        continue
                    target = temporary.joinpath(*name.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    digest, count = hashlib.sha256(), 0
                    with bundle.extractfile(member) as source, open(target, "xb") as dest:
                        for chunk in iter(lambda: source.read(8 << 20), b""):
                            dest.write(chunk); digest.update(chunk); count += len(chunk)
                    if count != member.size:
                        raise ValueError("truncated archive member")
                    files.append({"path": key, "bytes": count, "sha256": digest.hexdigest()})
            if not files:
                raise ValueError("archive contained no files for the selected chromosomes")
            _json(temporary / "viprs-unpack.json", {"panel": panel, "record": RECORD,
                "archive": archive_record, "chromosomes": selected, "files": files})
            if out_dir.exists():
                raise ValueError("unpack destination already exists")
            os.rename(temporary, out_dir)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return out_dir


def _zarr():
    try:
        import zarr
    except ModuleNotFoundError as exc:
        if exc.name != "zarr":
            # zarr is installed but its own import chain failed -- the classic
            # case is numcodecs/blosc built against another NumPy ABI. Saying
            # "not installed" sends the user to a reinstall that changes nothing.
            raise
        raise ValueError('install the converter dependencies: pip install ".[viprs]"') from None
    if not zarr.__version__.startswith("2."):
        raise ValueError("VIPRS conversion requires Zarr v2 (zarr>=2.16,<3)")
    return zarr


def _store_files(root):
    """Reject missing chunks before Zarr can silently substitute fill values."""
    required = [root / ".zattrs"]
    for folder in (root, root / "matrix", root / "metadata"):
        if _read_json(folder / ".zgroup") != {"zarr_format": 2}:
            raise ValueError("expected a Zarr v2 directory group")
        required.append(folder / ".zgroup")
    for name in ARRAYS:
        folder = root / name
        metadata = _read_json(folder / ".zarray")
        shape, chunks = metadata["shape"], metadata["chunks"]
        if metadata.get("zarr_format") != 2 or len(shape) != 1 or len(chunks) != 1 or chunks[0] < 1 or shape[0] < 0:
            raise ValueError(f"expected a one-dimensional Zarr v2 array: {name}")
        dtype = np.dtype(metadata["dtype"])
        filters = metadata.get("filters") or []
        if any(f != {"id": "vlen-utf8"} for f in filters) or (dtype.hasobject and filters != [{"id": "vlen-utf8"}]):
            raise ValueError(f"unsupported/unsafe Zarr object codec: {name}")
        compressor = metadata.get("compressor")
        if compressor is not None and compressor.get("id") != "blosc":
            raise ValueError(f"unsupported Zarr compressor: {name}")
        required.append(folder / ".zarray")
        required.extend(folder / str(i) for i in range((shape[0] + chunks[0] - 1) // chunks[0]))
    records = []
    for path in sorted(set(required)):
        if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != root.parent):
            raise ValueError(f"symlinks are not allowed in a source store: {path}")
        if not path.is_file():
            raise ValueError(f"missing required Zarr file/chunk: {path}")
        records.append({"path": path.relative_to(root).as_posix(),
                        "bytes": path.stat().st_size, "sha256": _sha(path)})
    return records


def block_ranges(indptr, n_variants, n_data):
    """A block ends where every row's implicit upper triangle ends."""
    ptr = np.asarray(indptr)
    if ptr.dtype.kind != "i" or ptr.shape != (n_variants + 1,) or ptr[0] != 0 or ptr[-1] != n_data or np.any(np.diff(ptr) < 0):
        raise ValueError("invalid upper-triangle row pointers")
    ends = np.arange(1, n_variants + 1, dtype=np.int64) + np.diff(ptr)
    start = 0
    while start < n_variants:
        end = int(ends[start])
        if not start < end <= n_variants or not np.all(ends[start:end] == end):
            raise ValueError("source is not a complete block-diagonal upper triangle")
        yield start, end
        start = end


def read_store(root, *, min_maf):
    """Validate one chromosome's Zarr store; return its metadata, block ranges and keep mask."""
    root = Path(root)
    files = _store_files(root)
    attrs = _read_json(root / ".zattrs")
    if attrs.get("LD estimator") != "block" or attrs.get("Genome build") != "GRCh37":
        raise ValueError("expected block-estimator LD on GRCh37")
    chrom, n_ref = attrs.get("Chromosome"), attrs.get("Sample size")
    if isinstance(chrom, bool) or not isinstance(chrom, int) or not 1 <= chrom <= 22:
        raise ValueError("invalid source chromosome")
    if isinstance(n_ref, bool) or not isinstance(n_ref, int) or n_ref < 2:
        raise ValueError("invalid source Sample size")
    if attrs.get("Ancestry") not in ("AFR", "AMR", "CSA", "EAS", "EUR", "MID"):
        raise ValueError("unrecognized source Ancestry")
    group = _zarr().open_group(str(root), mode="r")
    if group["matrix/data"].dtype != np.int8:
        raise ValueError("only the released signed-int8 LD encoding is supported")
    meta = {key: np.asarray(group["metadata/" + name][:]) for key, name in
            (("id", "snps"), ("a1", "a1"), ("a2", "a2"), ("af", "maf"), ("pos", "bp"))}
    n = len(meta["id"])
    if n == 0 or any(a.shape != (n,) for a in meta.values()):
        raise ValueError("inconsistent or empty variant metadata")
    for key in ("id", "a1", "a2"):
        meta[key] = _source_strings(meta[key])
    if np.any(meta["id"] == "") or len(set(meta["id"].tolist())) != n:
        raise ValueError("empty or duplicate source SNP identifiers")
    if meta["pos"].dtype.kind not in "iu" or np.any(meta["pos"] <= 0) or np.any(np.diff(meta["pos"].astype(np.int64)) < 0):
        raise ValueError("source positions must be positive, sorted GRCh37 coordinates")
    af = meta["af"]
    if af.dtype.kind != "f" or np.any(~np.isfinite(af)) or np.any((af < 0) | (af > 1)):
        raise ValueError("invalid A1 allele frequencies")
    ptr = group["matrix/indptr"][:]
    ranges = list(block_ranges(ptr, n, len(group["matrix/data"])))
    keep = (np.isin(meta["a1"], list("ACGT")) & np.isin(meta["a2"], list("ACGT")) &
            (meta["a1"] != meta["a2"]) & (af > 0) & (af < 1) &
            (np.minimum(af, 1 - af) >= min_maf))
    return {"root": root, "files": files, "source_id": _identity(files), "attrs": attrs,
            "group": group, "meta": meta, "ptr": ptr, "ranges": ranges, "keep": keep}


def _source_strings(values):
    """A source text column as ``str`` values, not padded to one width.

    Released stores hold vlen-utf8 object columns. ``astype(str)`` would pad
    every value to the chromosome's longest (one long indel ID made U60, 240
    bytes per ID), so an all-``str`` object column is kept as it is; any
    other column converts as before.
    """
    if values.dtype == object and all(isinstance(value, str) for value in values):
        return values
    return values.astype(str, copy=False)


def _narrow(strings):
    """Kept strings at their own width, not the source column's (U151+ from long indel IDs)."""
    if strings.dtype == object:
        width = max(map(len, strings), default=1)
    else:
        width = int(np.char.str_len(strings).max(initial=1))
    return strings.astype(f"U{max(1, width)}")


def _release_source_metadata(store):
    """Drop a converted chromosome's per-variant arrays (metadata, mask, row pointers)."""
    for key in ("meta", "keep", "ptr", "ranges"):
        store.pop(key, None)


def _read_variant_ids(path):
    """Stripped non-empty lines of a plain or gzipped ID list, and the file's SHA-256.

    Streamed in 64 KiB text blocks: no whole copy of the raw bytes, the
    decoded text or a list of its lines. ``str.splitlines`` on each block,
    carrying an unterminated last line into the next, splits exactly where
    splitting the whole text did.
    """
    digest = hashlib.sha256()
    wanted = set()
    with open(path, "rb") as raw:
        for chunk in iter(lambda: raw.read(1 << 20), b""):
            digest.update(chunk)
        raw.seek(0)
        compressed = raw.read(2) == b"\x1f\x8b"
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw, mode="rb") if compressed else raw
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
            carry = ""
            while block := text.read(1 << 16):
                lines = (carry + block).splitlines(keepends=True)
                carry = lines.pop() if lines[-1].splitlines()[0] == lines[-1] else ""
                wanted.update(item for line in lines if (item := line.strip()))
            if carry.strip():
                wanted.add(carry.strip())
    return wanted, digest.hexdigest()


def read_block(store, start, end, selected):
    """Decode only one original block, retaining arbitrary selected columns."""
    ptr = store["ptr"]
    flat = np.asarray(store["group"]["matrix/data"][int(ptr[start]):int(ptr[end])])
    # min() rather than any(flat == -128): no boolean copy of the source triangle.
    if flat.size and flat.min() == -128:
        raise ValueError("source contains forbidden -128 int8 correlations")
    result = np.empty((len(selected), len(selected)), dtype=np.int8)
    for row, i in enumerate(selected):
        values = flat[int(ptr[i] - ptr[start]) + selected[row + 1:] - i - 1]
        result[row, row + 1:] = values
        result[row + 1:, row] = values
    np.fill_diagonal(result, 127)
    return result


def _workspace(k, raw_bytes, chunk_bytes, lowrank):
    # LR conversion keeps the int8 source (1 byte/pair) and reduces one decoded
    # block in place; the float32 attempt is freed before any float64 retry.
    # The widest stage is a float64 attempt, where the m x r MRRR
    # eigenvectors (r up to m) sit beside the float64 reflectors: 17
    # bytes/pair plus the bounded back-transformation buffer. The float32
    # stages take at most 13 (the same vectors beside float32 reflectors, or
    # ?syevd: block, then its 8-byte/pair workspace). Dense conversion needs at most the float64
    # full-PSD block, which LAPACK reduces without a copy: 9 bytes/pair.
    # Products and serialization use bounded buffers. Source triangle/chunk
    # buffers and a 1-GiB reserve are counted separately.
    pairs = (17 * k * k + _BACK_TRANSFORM_BYTES) if lowrank else 9 * k * k
    estimate = pairs + raw_bytes + 4 * chunk_bytes + (1 << 30)
    try:
        estimate += self_current_rss_bytes()
    except (OSError, RuntimeError):
        pass
    budget = available_memory_bytes()
    if budget is not None and estimate > .85 * budget:
        raise ValueError(f"estimated workspace {estimate / 2**30:.1f} GiB exceeds 85% of "
                         f"the {budget / 2**30:.1f} GiB memory budget; request more RAM")
    return estimate


def _concat_memory_check(arrays):
    """Budget the genome-wide metadata concatenation in ``assemble``."""
    parts = sum(chunk.nbytes for column in arrays.values() for chunk in column)
    # Live per-block lists, the concatenated copy, and the sort np.unique makes
    # of the widest column.
    widest = max((sum(c.nbytes for c in column) for column in arrays.values()),
                 default=0)
    estimate = 2 * parts + widest
    try:
        estimate += self_current_rss_bytes()
    except (RuntimeError, OSError):
        pass
    budget = available_memory_bytes()
    if budget is not None and estimate > 0.85 * budget:
        raise ValueError(f"estimated metadata workspace {estimate / 2**30:.1f} GiB "
                         f"exceeds 85% of the {budget / 2**30:.1f} GiB memory budget; "
                         "assemble fewer chromosomes per run or request more RAM")
    return estimate


def _psd(q, full=False):
    from scipy.linalg import eigh
    if full:
        # No gather: np.ix_ over arange(len(q)) copies the whole block for
        # nothing, on top of the float64 widening this already needs.
        matrix = np.divide(q, 127.0, dtype=np.float64)
        n = len(q)
    else:
        idx = np.unique(np.linspace(0, len(q) - 1, min(256, len(q)), dtype=int))
        matrix = q[np.ix_(idx, idx)].astype(np.float64) / 127
        n = len(idx)
    # matrix is private and exactly symmetric, so its transpose is the same
    # matrix in Fortran order: LAPACK reduces it in place rather than in a
    # second 8-byte/pair copy.
    value = float(eigh(matrix.T, subset_by_index=(0, 0), eigvals_only=True,
                       check_finite=False, overwrite_a=True)[0])
    return {"checked_variants": n, "full_block": n == len(q), "min_eigenvalue": value}


# Eigenvectors pass through LAPACK's back-transformation this many bytes at a time.
_BACK_TRANSFORM_BYTES = 64 << 20


def _decode(q, out):
    """Decode as D8 in float32 row bands, widening only after rounding."""
    rows = max(1, (32 << 20) // (4 * len(q)))
    for lo in range(0, len(q), rows):
        out[lo:lo + rows] = dequantize_ld(q[lo:lo + rows])
    return out


def _lapack_size(value):
    # Workspace queries report a float; round up past any float32 rounding.
    return int(np.float64(value) * (1 + 2.0 ** -20)) + 1


def _dstemr_top(d, e, r):
    """Ascending top ``r`` eigenpairs of the tridiagonal ``(d, e)`` by float64 MRRR.

    SciPy's ``dstemr`` wrapper allocates and fills an m x m eigenvector array
    whatever ``r`` is: 2.1 GB beside the reflectors at m = 16k. This calls the
    same LAPACK routine through the pointer SciPy exports for Cython, with an
    m x r array; the results are bit-identical. Returns None where LAPACK
    reports an error or finds fewer than ``r`` values.
    """
    import ctypes as c
    from scipy.linalg import cython_lapack
    capsule = cython_lapack.__pyx_capi__["dstemr"]
    c.pythonapi.PyCapsule_GetName.restype, c.pythonapi.PyCapsule_GetName.argtypes = c.c_char_p, [c.py_object]
    c.pythonapi.PyCapsule_GetPointer.restype = c.c_void_p
    c.pythonapi.PyCapsule_GetPointer.argtypes = [c.py_object, c.c_char_p]
    i, f, p = c.POINTER(c.c_int), c.POINTER(c.c_double), c.c_void_p
    dstemr = c.CFUNCTYPE(None, c.c_char_p, c.c_char_p, i, p, p, f, f, i, i, i, p, p, i, i, p, i, p, i, p, i, i)(
        c.pythonapi.PyCapsule_GetPointer(capsule, c.pythonapi.PyCapsule_GetName(capsule)))
    m = len(d)
    d, e_n = np.array(d, dtype=np.float64), np.zeros(m)
    e_n[:m - 1] = e
    w, Z, isuppz = np.empty(m), np.empty((m, r), order="F"), np.empty(2 * r, dtype=np.int32)
    n, il, iu, nzc, found, info, tryrac = (c.c_int(v) for v in (m, m - r + 1, m, r, 0, 0, 1))
    zero, ref, ptr = c.c_double(0.), c.byref, lambda x: x.ctypes.data_as(p)

    def call(work, iwork, lwork, liwork):
        dstemr(b"V", b"I", ref(n), ptr(d), ptr(e_n), ref(zero), ref(zero), ref(il), ref(iu), ref(found),
               ptr(w), ptr(Z), ref(n), ref(nzc), ptr(isuppz), ref(tryrac),
               ptr(work), ref(c.c_int(lwork)), ptr(iwork), ref(c.c_int(liwork)), ref(info))

    work, iwork = np.empty(1), np.empty(1, dtype=np.int32)
    call(work, iwork, -1, -1)
    if not info.value:
        work, iwork = np.empty(_lapack_size(work[0])), np.empty(int(iwork[0]), dtype=np.int32)
        call(work, iwork, len(work), len(iwork))
    return None if info.value or found.value != r else (w[:r], Z)


def _apply_reflectors(ormqr, a, tau, V):
    """``V <- Q V`` for the reflectors ``?sytrd(lower)`` left in ``a``.

    This is ``?ormtr``, which SciPy does not wrap: ``?ormqr`` on rows 2..m of
    ``V``, with the reflectors stored from ``A(2,1)`` at leading dimension m.
    That submatrix is a contiguous Fortran array of shape (m, m-1) starting one
    element into ``a``, so no copy is made; LAPACK reads only its first m-1
    rows. f2py needs a contiguous ``C``, so columns go through one bounded
    buffer instead of a second copy of ``V``.
    """
    m, n = V.shape
    reflectors = a.reshape(-1, order="F")[1:1 + m * (m - 1)].reshape((m, m - 1), order="F")
    width = max(1, min(n, _BACK_TRANSFORM_BYTES // (V.itemsize * m)))
    chunk = np.empty((m - 1, width), dtype=V.dtype, order="F")
    _, work, info = ormqr("L", "N", reflectors, tau, chunk, -1)
    lwork = _lapack_size(work[0])
    for lo in range(0, n, width):
        part = chunk[:, :min(width, n - lo)]
        part[...] = V[1:, lo:lo + width]
        part, _, info = ormqr("L", "N", reflectors, tau, part, lwork, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(f"?ormqr back-transformation failed (info={info})")
        V[1:, lo:lo + width] = part


def _tridiagonal_eigh(q, buf, variance):
    """Descending ``(w, V, total)`` of the decoded block, reduced to tridiagonal once.

    ``ld_repr._exact_eigh_descending`` runs the O(m^3) Householder reduction
    twice (a values-only ``?syevr`` for the rank, then ``?syevr``/``?syevd``
    for the vectors), each on a private LAPACK copy. Here ``?sytrd`` runs once,
    in place on ``buf``; ``?sterf`` gives the spectrum, and the retained vectors
    come from float64 MRRR (bisection plus inverse iteration if it fails),
    back-transformed with the reflectors left in ``buf``. Above a third of the
    block float32 keeps the full ``ssyevd``. A branch that needs the block again
    re-decodes the exact source ``q`` into ``buf``. Rank selection, the float32
    ambiguity tests and the subset boundary check are the two-pass route's, and
    None is returned exactly where it falls back to float64. The factors agree
    with it to rounding, not byte for byte: optimized LAPACKs need not run the
    reference stages.
    """
    from scipy.linalg import eigh, lapack
    m, f32 = len(q), buf.dtype == np.float32

    def routine(name):
        return getattr(lapack, ("s" if f32 else "d") + name)

    _decode(q, buf)
    # buf is exactly symmetric: its transpose is the same matrix in the
    # Fortran order f2py hands to LAPACK without copying.
    a, d, e, tau, info = routine("sytrd")(
        buf.T, lower=1, overwrite_a=1,
        lwork=_lapack_size(routine("sytrd_lwork")(m, lower=1)[0]))
    if info:
        raise np.linalg.LinAlgError(f"?sytrd failed (info={info})")
    w, info = routine("sterf")(d, e)
    if info:
        raise np.linalg.LinAlgError(f"?sterf failed (info={info})")
    w = np.maximum(w[::-1], 0.0).astype(np.float64)
    total = float(w.sum())
    r = _select_rank(w, total, variance, m)
    if f32 and _f32_cutoff_is_ambiguous(w, total, variance, r, variance_selected=True):
        return None
    high_rank = r > _SUBSET_EIGH_MAX_RANK_FRACTION * m
    V, transformed = None, False
    if high_rank and f32:
        del a
        _decode(q, buf)
        w, V = eigh(buf.T, overwrite_a=True, check_finite=False, driver="evd")
        w, V, transformed = w[m - r:], V[:, m - r:], True
    if V is None:
        # MRRR in float64, also for a float32 tridiagonal. Inverse iteration
        # reorthogonalizes every group of eigenvalues closer than 1e-3 ||T||,
        # serially: LD spectra put most retained values in one group, which
        # cost 60 s against MRRR's 6 at m = 6.5k and stalled the 12k MHC block.
        pairs = _dstemr_top(d, e, r)
        if pairs is not None:
            w, V = pairs[0], pairs[1].astype(buf.dtype, copy=False)
    if V is None:
        found, w, iblock, isplit, info = routine("stebz")(d, e, 2, 0., 0., m - r + 1, m, 0., "B")
        if not info and found == r:
            w = w[:r]
            V, info = routine("stein")(d, e, w, iblock, isplit)
            if info:
                V = None
    if V is None:
        # The two-pass route's subset solvers on a freshly decoded block: ?syevr,
        # then ?syevx where ?syevr reports an internal error.
        del a
        try:
            _decode(q, buf)
            w, V = eigh(buf.T, subset_by_index=[m - r, m - 1], check_finite=False,
                        driver="evr", overwrite_a=True)
        except np.linalg.LinAlgError:
            _decode(q, buf)
            w, V = eigh(buf.T, subset_by_index=[m - r, m - 1], check_finite=False,
                        driver="evx", overwrite_a=True)
        transformed = True
    if not transformed:
        order = np.argsort(w, kind="stable")   # bisection orders by split block
        if np.any(order != np.arange(r)):
            w, V = w[order], V[:, order]
        _apply_reflectors(routine("ormqr"), a, tau, V)
        del a
    w = np.maximum(w[::-1], 0.0)
    if f32:
        # The two-pass route's boundary check: the subset eigenvalues must
        # still straddle the variance target that the values-only pass chose.
        w = w.astype(np.float64)
        target = variance * total
        before = float(np.sum(w[:-1], dtype=np.float64))
        if not before < target <= before + float(w[-1]):
            return None
    return w, V[:, ::-1], total


def _repair_and_rotate(U, w, total, m, *, trim_floor, rotate, rotation_seed):
    """Make every row of ``U`` fit the unit diagonal, then optionally rotate.

    ``U``'s columns are the selected scaled eigenvectors in descending order,
    with ``w`` and ``total`` as in :func:`_tridiagonal_eigh`. Plain trimming
    (:func:`_trim_factor_to_unit_diagonal`) drops trailing modes until every
    row fits; on a strongly indefinite block nearly every row overshoots, and
    the rank can collapse to a few dozen modes. With ``trim_floor`` F > 0,
    trimming never goes below the rank holding fraction F of the positive
    mass. Rows still over unit norm at that rank are rescaled to unit norm,
    which keeps the factor PSD with a unit diagonal. Blocks whose trimming
    stops above the floor are returned exactly as plain trimming leaves them.

    ``rotate`` multiplies the repaired factor by a seeded random orthogonal
    matrix. ``U U^T`` is unchanged, but each row's mass is spread over all
    columns, so the largest entry -- which sets LR8's single scale -- shrinks
    and rounding error with it. It must follow the repair, which relies on
    the columns being ordered eigenvectors. Returns ``(U, info)``.
    """
    info = {"selected_rank": int(U.shape[1]), "trimmed_rank": None, "floor_rank": None,
            "rows_rescaled": 0, "rotated": False}
    trimmed = _trim_factor_to_unit_diagonal(U)        # slices; U itself is unchanged
    info["trimmed_rank"] = int(trimmed.shape[1])
    if trim_floor > 0:
        info["floor_rank"] = r_floor = _select_rank(w, total, trim_floor, m)
        if trimmed.shape[1] < r_floor:
            trimmed = np.array(U[:, :r_floor])
            norm2 = np.einsum("ij,ij->i", trimmed, trimmed, dtype=np.float64)
            over = norm2 > 1.0
            info["rows_rescaled"] = int(over.sum())
            trimmed[over] /= np.sqrt(norm2[over]).astype(trimmed.dtype)[:, None]
    U = trimmed
    if rotate and U.shape[1] > 1:
        r = U.shape[1]
        Q = np.linalg.qr(np.random.default_rng(rotation_seed).standard_normal((r, r)))[0]
        U = U @ Q.astype(U.dtype, copy=False)
        # Rotation preserves row norms only to rounding; renormalize the few
        # rows it pushed over one, so finalization's own trim stays a no-op.
        norm2 = np.einsum("ij,ij->i", U, U, dtype=np.float64)
        over = norm2 > 1.0
        U[over] /= np.sqrt(norm2[over]).astype(U.dtype)[:, None]
        info["rotated"] = True
    return U, info


def _lowrank_block(q, *, variance, quantize, trim_floor=0.0, rotate=False, rotation_seed=0,
                   precision="auto"):
    """``lowrank_ld(q / 127, method="exact")``, reducing to tridiagonal once.

    Returns the factor and a record of the solver and row repair. Blocks below
    the two-pass size thresholds take ``lowrank_ld`` itself (one LAPACK call
    there) unless a floor or rotation is requested. Larger blocks go through
    :func:`_tridiagonal_eigh`, starting in the precision ``lowrank_ld`` would
    choose; a rejected float32 attempt is freed before the float64 retry. The
    rank, eigenvalue floor and finalization are ``lowrank_ld``'s; ``trim_floor``
    and ``rotate`` are described in :func:`_repair_and_rotate`.

    ``precision="float64"`` skips the float32 attempt. On large, strongly
    indefinite blocks that attempt is almost always rejected (every one of
    EUR-18m chromosome 5's 110 blocks at MAF >= 2e-4), so it only costs time;
    where it would have been rejected the result is identical.
    """
    m = len(q)
    f32 = precision == "auto" and quantize and variance < 1 and m >= _LR8_F32_MIN_SIZE
    single = m < (_LR8_F32_SUBSET_EIGH_MIN_SIZE if f32 else _SUBSET_EIGH_MIN_SIZE)
    plain = trim_floor == 0 and not rotate
    if m < 2 or (single and plain):
        corr = _decode(q, np.empty((m, m), dtype=np.float32 if precision == "auto" else np.float64))
        return (lowrank_ld(corr, variance=variance, method="exact", quantize=quantize),
                {"solver": "lowrank_ld"})
    buf = np.empty((m, m), dtype=np.float32 if f32 else np.float64)
    spectrum = _tridiagonal_eigh(q, buf, variance)
    if spectrum is None:
        del buf
        buf = np.empty((m, m), dtype=np.float64)
        spectrum = _tridiagonal_eigh(q, buf, variance)
    info = {"solver": f"tridiagonal {buf.dtype}"}
    del buf
    w, V, total = spectrum
    r = _select_rank(w, total, variance, m)
    sqrt_wk = np.sqrt(_ppca_eigenvalues(w, r, total, m, 1e-6))
    if V.dtype == np.float32:
        sqrt_wk = sqrt_wk.astype(np.float32)
    U = V[:, :r] * sqrt_wk
    del V, spectrum
    if not plain:
        U, repair = _repair_and_rotate(U, w, total, m, trim_floor=trim_floor, rotate=rotate,
                                       rotation_seed=rotation_seed)
        info.update(repair)
    del w
    if quantize:
        U[_isolated_rows(q)] = 0.0
    return _finalize_lowrank(U, m, quantize=quantize), info


def _version(name):
    # A provenance helper must not be what ends the run: numcodecs is probed but
    # not declared in the extra, and scipy is only needed later, by the PSD
    # check and the LR eigensolver.
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _runtime():
    return {"ldpred3": __version__, "python": sys.version.split()[0],
            "numpy": np.__version__, "scipy": _version("scipy"), "zarr": _version("zarr"),
            "numcodecs": _version("numcodecs"), "code": {name: _sha(Path(__file__).with_name(name))
                for name in ("viprs.py", "panukb.py", "ld.py", "ld_repr.py")}}


def _cache_files(path):
    with np.load(path, allow_pickle=False) as z:
        paths = [path] + [path.parent / str(z[key][0]) for key in ("payload_file", "payload_file_i8") if key in z]
    return [{"path": p.name, "bytes": p.stat().st_size, "sha256": _sha(p)} for p in paths]


def _verified_checkpoint(work, block, plan_id):
    path = work / "blocks" / (block["name"] + ".json")
    if not path.exists():
        return None
    record = _read_json(path)
    if record.get("plan_id") != plan_id or not all(_check_file(path.parent / f["path"], f) for f in record["files"]):
        raise ValueError(f"checkpoint identity/checksum mismatch: {path}")
    return record


def convert(source, work, *, chrom=None, layout="lr8", min_maf=2e-4, variance=.995, trim_floor=None, lr8_rotate=None, lr_precision="auto",
            max_block_variants=20000, seed=1, full_psd=False, allow_indefinite=False, variants=None):
    """``variants``, a text file with one variant ID per line (gzip allowed), keeps only
    those IDs in addition to the MAF and allele filters, e.g. the variants an annotation
    set covers. Its SHA-256 and size enter the conversion settings and restart identity."""
    source, work = _local(source), _local(work)
    requested = _chroms(chrom)
    # Defaults, measured on EUR-18m chr5 (docs/ld-importers.md#3-viprs): floor
    # the trim at 70% of the positive mass, and rotate every LR8 factor.
    if trim_floor is None:
        trim_floor = min(.7, variance) if layout.startswith("lr") else 0.0
    if lr8_rotate is None:
        lr8_rotate = layout == "lr8"
    if (layout not in ("d8", "d32", "lr8", "lr32") or not 0 <= trim_floor <= variance
            or (lr8_rotate and layout != "lr8") or lr_precision not in ("auto", "float64")) or not 0 <= min_maf < .5 or not 0 < variance <= 1 or max_block_variants < 1 or seed < 0:
        raise ValueError("invalid conversion settings")
    _zarr()
    runtime = _runtime()
    roots = [p.parent for p in source.rglob(".zgroup") if (p.parent / "matrix/data/.zarray").exists()]
    # Filter before parsing: discovery is recursive, so an unrelated or
    # non-autosomal store in the same tree must not abort a chromosome-scoped
    # run -- and an absent or non-integer Chromosome attribute belongs to
    # read_store's precise error, not to an unhandled KeyError in a sort key.
    selected = []
    for root in roots:
        c = _read_json(root / ".zattrs").get("Chromosome")
        if requested is None or c in requested:
            selected.append((root, c))
    def _order(item):
        try:
            return (0, int(item[1]))
        except (TypeError, ValueError):
            return (1, 0)
    selected.sort(key=_order)
    stores = [read_store(root, min_maf=min_maf) for root, _ in selected]
    variant_list = None
    if variants is not None:
        path = _local(variants)
        # A set, not a NumPy string array: NumPy pads every ID to the longest one, and a few
        # long indel IDs made EUR-18m's 13.5M-ID list a 16 GB array kept alive all conversion.
        wanted, digest = _read_variant_ids(path)
        if not wanted:
            raise ValueError("--variants lists no variant IDs")
        variant_list = {"file": path.name, "sha256": digest, "n_ids": len(wanted)}
        for s in stores:
            ids = s["meta"]["id"]
            s["keep"] &= np.fromiter((x in wanted for x in ids), bool, len(ids))
        del wanted
    found = [s["attrs"]["Chromosome"] for s in stores]
    if not stores or len(set(found)) != len(found) or (requested is not None and set(found) != set(requested)):
        raise ValueError("missing or duplicate requested chromosome stores")
    if len({s["attrs"]["Ancestry"] for s in stores}) != 1:
        raise ValueError("cannot mix source ancestries")
    unpack_manifest = source / "viprs-unpack.json"
    provenance = None
    if unpack_manifest.exists():
        provenance = _read_json(unpack_manifest)
        manifest = {f["path"]: f for f in provenance["files"]}
        for s in stores:
            for f in s["files"]:
                key = (s["root"].relative_to(source) / f["path"]).as_posix()
                if manifest.get(key) != {**f, "path": key}:
                    raise ValueError("source differs from verified unpack manifest")
        provenance = {k: v for k, v in provenance.items() if k != "files"}
    descriptors = []
    for s in stores:
        c = s["attrs"]["Chromosome"]
        for number, (start, end) in enumerate(s["ranges"]):
            take = np.flatnonzero(s["keep"][start:end]) + start
            if not len(take):
                continue
            if len(take) > max_block_variants:
                raise ValueError(f"chr{c} block {number} has {len(take)} retained variants; increase --max-block-variants with adequate RAM; blocks are never split")
            descriptors.append({"name": f"c{c:02d}-b{number:05d}", "chrom": c,
                "source_start": start, "source_end": end, "size": len(take),
                "selected_sha256": hashlib.sha256(take.astype("<i8").tobytes()).hexdigest()})
    if not descriptors:
        raise ValueError("no variants survived filtering")
    plan = {"format": 1, "runtime": runtime,
        "settings": {"layout": layout, "min_maf": min_maf, "variance": variance, "trim_floor": trim_floor, "lr8_rotate": lr8_rotate, "lr_precision": lr_precision,
            "max_block_variants": max_block_variants, "seed": seed, "full_psd": full_psd,
            "allow_indefinite": allow_indefinite, "variants": variant_list},
        "sources": [{"source_id": s["source_id"], "attrs": s["attrs"],
                     "source_variants": len(s["keep"]), "retained_variants": int(s["keep"].sum())} for s in stores],
        "archive_provenance": provenance, "blocks": descriptors}
    plan_id = _identity(plan)
    work.mkdir(parents=True, exist_ok=True)
    with _lock(work / "convert.lock"):
        if (work / "conversion.json").exists() and _read_json(work / "conversion.json").get("plan_id") != plan_id:
            raise ValueError("conversion inputs/settings/code changed; use a new work directory")
        _json(work / "conversion.json", {**plan, "plan_id": plan_id})
        _json(work / "source-files.json", [{"chrom": s["attrs"]["Chromosome"], "files": s["files"]} for s in stores])
        (work / "blocks").mkdir(exist_ok=True)
        by_chrom = {s["attrs"]["Chromosome"]: s for s in stores}
        # Descriptors are grouped by chromosome. Free each chromosome's variant
        # metadata when the next one starts, so only one is held at a time.
        planned = {b["chrom"] for b in descriptors}
        for c, s in by_chrom.items():
            if c not in planned:
                _release_source_metadata(s)
        held = None
        for b in descriptors:
            if held is not None and held is not by_chrom[b["chrom"]]:
                _release_source_metadata(held)
            held = by_chrom[b["chrom"]]
            if _verified_checkpoint(work, b, plan_id) is not None:
                print(f"convert: {b['name']} verified, reused", flush=True)
                continue
            s = by_chrom[b["chrom"]]
            start, end = b["source_start"], b["source_end"]
            take = np.flatnonzero(s["keep"][start:end]) + start
            estimate = _workspace(len(take), int(s["ptr"][end] - s["ptr"][start]),
                                  s["group"]["matrix/data"].chunks[0], layout.startswith("lr"))
            t0 = time.monotonic()
            q = read_block(s, start, end, take)
            diagnostic = _psd(q, full_psd)
            if layout.startswith("d") and not allow_indefinite:
                # A 256-point subsample cannot certify a block: evenly spaced
                # variants are nearly in linkage equilibrium, so the sampled
                # principal submatrix stays comfortably positive while the full
                # block's smallest eigenvalue is driven negative by int8
                # rounding. Refuse to let the cheap check clear a dense cache.
                if not diagnostic["full_block"]:
                    raise ValueError(
                        f"{b['name']}: a dense layout needs --full-psd to certify "
                        f"positive semi-definiteness ({diagnostic['checked_variants']} "
                        f"of {len(take)} variants were checked, which cannot detect "
                        "block-level indefiniteness); pass --full-psd, choose LR8/LR32, "
                        "or accept the risk with --allow-indefinite")
                if diagnostic["min_eigenvalue"] < -1e-5:
                    raise ValueError(f"{b['name']}: indefinite quantized LD; use LR8/LR32 or explicitly --allow-indefinite for a dense baseline")
            solver = lowrank_info = None
            if layout == "d8":
                matrix = q
            elif layout == "d32":
                matrix = _decode(q, np.empty(q.shape, dtype=np.float32))
            else:
                matrix, lowrank_info = _lowrank_block(
                    q, variance=variance, quantize=layout == "lr8", trim_floor=trim_floor,
                    rotate=lr8_rotate, rotation_seed=(seed, b["chrom"], start), precision=lr_precision)
                solver = lowrank_info.pop("solver")
            probe_rng = np.random.default_rng(seed + start + b["chrom"])
            error = 0.0  # D8 retains q itself; no approximation to probe.
            if layout != "d8":
                probes = probe_rng.standard_normal((len(take), 4))
                expected = ld_matmul(q, probes)
                error = float(np.linalg.norm(ld_matmul(matrix, probes) - expected) / max(np.linalg.norm(expected), 1e-30))
                del probes, expected
            path = work / "blocks" / (b["name"] + ".npz")
            meta = s["meta"]
            _save_ld_blocks_mmap_stream(path, [(matrix, np.arange(len(take)))], _narrow(meta["id"][take]),
                reference_af=meta["af"][take], n_ref=s["attrs"]["Sample size"],
                counted_allele=_narrow(meta["a1"][take]), other_allele=_narrow(meta["a2"][take]),
                chrom=np.repeat(str(b["chrom"]), len(take)), pos=meta["pos"][take])
            _json(path.with_suffix(".json"), {**b, "plan_id": plan_id, "files": _cache_files(path),
                "n_ref": s["attrs"]["Sample size"], "source_psd_check": diagnostic,
                "rank": matrix.rank if isinstance(matrix, LowRankLD) else None,
                "lowrank_solver": solver, "lowrank_repair": lowrank_info,
                "relative_probe_product_error": error, "estimated_workspace_bytes": estimate,
                "elapsed_seconds": time.monotonic() - t0})
            print(f"convert: {b['name']}, {len(take)} variants, {layout.upper()} complete", flush=True)
            del matrix, q, meta
    return plan


def assemble(work_dirs, output, *, n_ref_policy="require-equal"):
    """Join verified converted chromosomes into one mmap LD cache; returns the report."""
    output = _local(output)
    if n_ref_policy not in ("require-equal", "min"):
        raise ValueError("invalid n_ref policy")
    entries, plans = [], []
    for directory in work_dirs:
        work = _local(directory)
        plan = _read_json(work / "conversion.json")
        plan_id = plan.pop("plan_id")
        if _identity(plan) != plan_id:
            raise ValueError("conversion plan identity mismatch")
        plans.append({**plan, "plan_id": plan_id})
        for b in plan["blocks"]:
            record = _verified_checkpoint(work, b, plan_id)
            if record is None:
                raise ValueError(f"incomplete conversion: {b['name']}")
            entries.append((work / "blocks" / (b["name"] + ".npz"), record))
    if not entries:
        raise ValueError("no converted blocks supplied")
    entries.sort(key=lambda x: (x[1]["chrom"], x[1]["source_start"]))
    first = plans[0]
    chromosomes = [s["attrs"]["Chromosome"] for p in plans for s in p["sources"]]
    if len(set(chromosomes)) != len(chromosomes):
        raise ValueError("provide each chromosome only once")
    if any(p["settings"] != first["settings"] or p["runtime"] != first["runtime"] for p in plans):
        raise ValueError("cannot assemble different conversion policies or runtimes")
    if len({(s["attrs"]["Ancestry"], s["attrs"]["Genome build"]) for p in plans for s in p["sources"]}) != 1:
        raise ValueError("cannot assemble different ancestries/builds")
    panels = {(p["archive_provenance"] or {}).get("panel") for p in plans}
    if len(panels) != 1:
        raise ValueError("cannot assemble different reference panels/provenance")
    counts = {r["n_ref"] for _, r in entries}
    if len(counts) != 1 and n_ref_policy == "require-equal":
        raise ValueError(f"source Sample sizes differ: {sorted(counts)}; use chromosome caches or explicitly --n-ref-policy min")
    n_ref = min(counts)
    arrays = {key: [] for key in ("id", "reference_af", "counted_allele", "other_allele", "chrom", "pos")}
    for path, _ in entries:
        ids, meta = read_ld_cache_metadata(path)
        arrays["id"].append(ids)
        for key in arrays:
            if key != "id":
                arrays[key].append(meta[key])
    # Refuse rather than be OOM-killed at the end of a multi-hour conversion:
    # the per-block lists stay live while concatenate builds the full arrays,
    # and np.unique below sorts a third copy of the id column. Every other
    # numeric stage in both importers checks a budget before allocating,
    # except the per-block LD scores computed while saving (float64 copies of
    # each factor), which are not budgeted here.
    _concat_memory_check(arrays)
    arrays = {k: _narrow(np.concatenate(v)) if np.asarray(v[0]).dtype.kind == "U" else np.concatenate(v)
              for k, v in arrays.items()}
    if len(np.unique(arrays["id"])) != len(arrays["id"]):
        raise ValueError("duplicate SNP identifiers across converted blocks")
    def blocks():
        offset = 0
        for path, record in entries:
            mapped, ids = load_ld_blocks(path)
            try:
                if len(mapped) != 1 or len(ids) != record["size"]:
                    raise ValueError("invalid checkpoint dimensions")
                yield mapped[0][0], np.arange(offset, offset + len(ids))
                offset += len(ids)
            finally:
                mapped.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with _lock(str(output) + ".lock"):
        if output.exists() or Path(str(output) + ".viprs.json").exists():
            raise ValueError("output already exists; choose a new cache path")
        _save_ld_blocks_mmap_stream(output, blocks(), arrays.pop("id"), n_ref=n_ref,
                                   ld_scores=True, **arrays)
        report = {"format": 1, "utc": datetime.now(timezone.utc).isoformat(),
            "n_ref": n_ref, "n_ref_policy": n_ref_policy, "n_ref_is_approximation": len(counts) > 1,
            "source_n_ref_values": sorted(counts), "plans": plans,
            "blocks": [r for _, r in entries], "files": _cache_files(output),
            "source_encoding": "strict upper triangle, signed int8 / 127, implicit unit diagonal",
            "counted_allele": "source A1", "frequency": "source metadata/maf is A1 frequency",
            "cross_block_ld_available": False,
            "approximation": "LR layouts project/truncate the quantized source and enforce PSD/unit diagonal; variance is a target, not an error guarantee"}
        _json(str(output) + ".viprs.json", report)
        panel = (first["archive_provenance"] or {}).get("panel")
        write_reference_record(
            output, genome_build=first["sources"][0]["attrs"]["Genome build"],
            ancestry=first["sources"][0]["attrs"]["Ancestry"],
            source=f"VIPRS {panel}" if panel else "VIPRS",
            labelled_by="ld-import-viprs")
    return report


def main(argv=None):
    """Run ``ldpred3 ld-import-viprs``; ``argv`` excludes the subcommand name."""
    # prog is spelled out: dispatched by hand in cli.main, not an argparse
    # subparser, so the default would drop "ld-import-viprs" from usage and
    # errors. The nested stage parsers inherit it.
    parser = argparse.ArgumentParser(prog="ldpred3 ld-import-viprs",
                                     description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="download a pinned archive with resume and MD5 verification")
    p.add_argument("--panel", choices=PANELS, default="EUR-18m")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mirror", choices=("auto", "zenodo", "github"), default="auto")
    p = sub.add_parser("unpack", help="verify and safely unpack a local archive")
    p.add_argument("--panel", choices=PANELS, default="EUR-18m")
    p.add_argument("--archive", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--chrom", type=int, nargs="+")
    p = sub.add_parser("convert", help="convert local Zarr stores into restartable native blocks")
    p.add_argument("--source", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--chrom", type=int, nargs="+")
    p.add_argument("--layout", choices=("lr8", "lr32", "d8", "d32"), default="lr8")
    p.add_argument("--min-maf", type=float, default=2e-4,
                   help="drop SNPs with MAF below this (default 2e-4: minor allele count about 145 in "
                        "the 362,063-sample EUR panels; rarer LD is poorly represented at low rank)")
    p.add_argument("--variance", type=float, default=.995)
    p.add_argument("--variants", metavar="FILE",
                   help="keep only the variant IDs listed in FILE (one per line, gzip allowed), "
                        "e.g. those an annotation set covers; recorded in the conversion settings")
    p.add_argument("--max-block-variants", type=int, default=20000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--full-psd", action="store_true")
    p.add_argument("--allow-indefinite", action="store_true")
    p.add_argument("--trim-floor", type=float, default=None,
                   help="LR: never trim below the rank holding this fraction of positive "
                        "eigenvalue mass; rescale rows still over unit norm (default 0.7, "
                        "capped at --variance; 0 restores plain trimming)")
    p.add_argument("--lr8-rotate", action=argparse.BooleanOptionalAction, default=None,
                   help="LR8: rotate the repaired factor before quantization, lowering rounding "
                        "error (default on for lr8)")
    p.add_argument("--lr-precision", choices=("auto", "float64"), default="auto",
                   help="LR eigensolve: try float32 first (auto) or go straight to float64, "
                        "which saves the usually rejected float32 pass on large indefinite blocks")
    p.add_argument("--out", help="also assemble this work directory into a native cache")
    p.add_argument("--n-ref-policy", choices=("require-equal", "min"), default="require-equal")
    p = sub.add_parser("assemble", help="stream completed chromosome checkpoints into one cache")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-ref-policy", choices=("require-equal", "min"), default="require-equal")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "download":
            print(download(**args))
        elif command == "unpack":
            print(unpack(**args))
        elif command == "convert":
            output, n_ref_policy = args.pop("out"), args.pop("n_ref_policy")
            convert(**args)
            if output:
                assemble([args["work"]], output, n_ref_policy=n_ref_policy)
        else:
            assemble(args["work"], args["out"], n_ref_policy=args["n_ref_policy"])
    except (ValueError, OSError) as exc:
        parser.exit(2, f"VIPRS import: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
