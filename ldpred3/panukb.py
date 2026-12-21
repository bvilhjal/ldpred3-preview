"""Import Pan-UKB LD in four restartable stages: plan, stage, extract, assemble.

Only plan, extract and the boundary audit need Hail. Stage is suitable
for a cluster frontend; the numerical stages require local inputs. The source
is a covariate-adjusted Gram matrix, stored as an upper triangle. We normalize
its residual variances explicitly, retaining the original diagonal alongside
each float32 block. See docs/ld-importers.md#4-pan-ukb for the scientific contract.
"""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.client import IncompleteRead
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

import numpy as np

from . import __version__
from .ld import _save_ld_blocks_mmap_stream
from .reference_identity import write_reference_record
from .ld_repr import LowRankLD, lowrank_ld, ld_matmul
from ._memory_guard import available_memory_bytes, self_current_rss_bytes
from ._provenance import canonical_sha256, file_sha256


POPS = ("AFR", "AMR", "CSA", "EAS", "EUR", "MID")
RADIUS = 10_000_000
FORMAT = 1


# Plan and file identities; the names are what viprs and the tests import.
_sha = file_sha256
_identity = canonical_sha256


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@contextmanager
def _atomic(path, mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, mode) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _json(path, value):
    with _atomic(path) as handle:
        handle.write((json.dumps(value, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n").encode())


@contextmanager
def _lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError(f"lock exists: {path}; remove it only after confirming "
                         "that its writer has stopped") from None
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(f"pid={os.getpid()}\n")
        yield
    finally:
        path.unlink()


def _runtime():
    optional = {}
    for name in ("hail", "scipy"):
        try:
            optional[name] = version(name)
        except PackageNotFoundError:
            optional[name] = None
    return {"ldpred3": __version__, "numpy": np.__version__, **optional,
            "python": sys.version.split()[0],
            "ld_io_sha256": _sha(Path(__file__).with_name("ld.py")),
            "ld_repr_sha256": _sha(Path(__file__).with_name("ld_repr.py")),
            "importer_sha256": _code_identity(),
            "utc": datetime.now(timezone.utc).isoformat()}


def _code_identity():
    return _identity({name: _sha(Path(__file__).with_name(name))
                      for name in ("panukb.py", "_panukb_hail.py")})


def _memory_check(k, *, hail_block_size=None, lowrank=False):
    """Conservative workspace estimate, not a peak-memory measurement."""
    budget = available_memory_bytes()
    estimate = (80 if lowrank else 48) * k * k + (1 << 30)
    try:
        estimate += self_current_rss_bytes()
    except (RuntimeError, OSError):
        pass
    if hail_block_size is not None:
        from ._panukb_hail import runtime_options
        cores, _, heap = runtime_options()
        estimate += heap + 32 * cores * hail_block_size**2
    if budget is not None and estimate > 0.85 * budget:
        raise ValueError(f"estimated workspace {estimate / 2**30:.1f} GiB exceeds "
                         f"85% of the {budget / 2**30:.1f} GiB memory budget; "
                         "request more RAM or revise the block plan")
    return estimate


def _local(path):
    if "://" in str(path):
        raise ValueError("numerical stages require local files; stage downloads first")
    return Path(path).resolve()


def read_regions(path, chrom):
    """Read disjoint BED intervals (zero-based start, exclusive end)."""
    regions = []
    names = set()
    with open(path, encoding="utf-8-sig") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip() or line.startswith(("#", "track ", "browser ")):
                continue
            fields = line.split()
            if len(fields) not in (3, 4):
                raise ValueError(f"BED line {lineno}: expected 3 or 4 columns")
            try:
                c = int(fields[0].removeprefix("chr"))
                start, end = int(fields[1]), int(fields[2])
            except ValueError:
                raise ValueError(f"BED line {lineno}: expected numeric autosome/start/end; "
                                 "remove any column header") from None
            if not 1 <= c <= 22 or not 0 <= start < end:
                raise ValueError(f"BED line {lineno}: invalid autosomal interval")
            if c != chrom:
                continue
            name = fields[3] if len(fields) == 4 else f"{c}:{start}-{end}"
            if name in names:
                raise ValueError(f"duplicate BED block name: {name}")
            names.add(name)
            regions.append({"name": name, "chrom": str(c), "start": start, "end": end})
    regions.sort(key=lambda r: r["start"])
    if not regions:
        raise ValueError(f"no BED intervals on chromosome {chrom}")
    if any(a["end"] > b["start"] for a, b in zip(regions, regions[1:])):
        raise ValueError("BED intervals overlap")
    return regions


def matrix_parts(metadata):
    """Decode Hail's column-major GridPartitioner, without decoding LD tiles."""
    required = {"blockSize", "nRows", "nCols", "maybeFiltered", "partFiles"}
    if set(metadata) != required:
        raise ValueError("unrecognized Hail BlockMatrix metadata schema")
    bs, n, nc = (metadata[k] for k in ("blockSize", "nRows", "nCols"))
    if any(type(x) is not int or x < 1 for x in (bs, n, nc)) or n != nc:
        raise ValueError("source BlockMatrix must be square with a positive block size")
    nb = (n + bs - 1) // bs
    names = metadata["partFiles"]
    filtered = metadata["maybeFiltered"]
    indices = range(nb * nb) if filtered is None else filtered
    if len(indices) != len(names):
        raise ValueError("Hail partition indices and part files have different lengths")
    previous = -1
    for index, name in zip(indices, names):
        if type(index) is not int or not previous < index < nb * nb:
            raise ValueError("Hail partition indices must be unique, sorted, and in bounds")
        if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("unsafe Hail part filename")
        previous = index
    if len(set(names)) != len(names):
        raise ValueError("duplicate Hail part filenames")
    return bs, nb, dict(zip(indices, names))


def required_parts(indices, metadata):
    """Sorted Hail part files holding every tile among ``indices``; raises on a gap."""
    bs, nb, parts = matrix_parts(metadata)
    tiles = np.unique(np.asarray(indices, dtype=np.int64) // bs)
    needed = []
    for col in tiles:
        for row in tiles:
            key = int(row + col * nb)
            if key in parts:
                needed.append(parts[key])
            elif row <= col:
                raise ValueError("source lacks an upper-triangle tile within a planned "
                                 "block; check indices and the 10 Mb source radius")
    return sorted(needed)


def create_plan(work, variants, regions, matrix_metadata, *, population, n_ref,
                chrom, source, filters, max_block_variants=20_000):
    """Plan a single chromosome from already filtered, source-indexed variants.

    This NumPy boundary is also the oracle-facing interface for synthetic
    fixtures. Hail only supplies the columns; all index and interval checks
    happen here before any LD is downloaded.
    """
    work = Path(work)
    if (work / "plan.json").exists():
        raise ValueError("plan already exists; use a new work directory for changed inputs")
    matrix_parts(matrix_metadata)
    if population not in POPS or type(n_ref) is not int or n_ref < 2 or not 1 <= chrom <= 22:
        raise ValueError("invalid population or reference sample size")
    if max_block_variants < 1:
        raise ValueError("max_block_variants must be positive")
    columns = ("idx", "pos", "ref", "alt", "af", "rsid")
    v = {k: np.asarray(variants[k]) for k in columns}
    m = len(v["idx"])
    if not m or any(a.ndim != 1 or len(a) != m for a in v.values()):
        raise ValueError("variant columns must be nonempty equal-length vectors")
    for key in ("idx", "pos"):
        if not np.issubdtype(v[key].dtype, np.integer):
            raise ValueError(f"{key} must contain integers")
    order = np.argsort(v["idx"], kind="stable")
    v = {key: a[order] for key, a in v.items()}
    if (v["idx"][0] < 0 or v["idx"][-1] >= matrix_metadata["nRows"]
            or np.any(np.diff(v["idx"]) <= 0) or v["pos"][0] < 1
            or np.any(np.diff(v["pos"]) < 0)):
        raise ValueError("variant indices/positions must agree with source order and bounds")
    if (not np.all(np.isfinite(v["af"])) or np.any(v["af"] <= 0)
            or np.any(v["af"] >= 1)):
        raise ValueError("reference ALT frequencies must be finite and polymorphic")
    for key in ("ref", "alt"):
        v[key] = np.asarray(v[key], dtype=str)
        if not np.all(np.isin(v[key], ["A", "C", "G", "T"])):
            raise ValueError("only biallelic A/C/G/T SNP records are supported")
    if np.any(v["ref"] == v["alt"]):
        raise ValueError("REF and ALT must differ")
    ids = np.asarray([f"{chrom}:{p}:{r}:{a}" for p, r, a in
                      zip(v["pos"], v["ref"], v["alt"])])
    if len(np.unique(ids)) != m:
        raise ValueError("duplicate canonical variants")
    v["id"] = ids
    blocks, take, offset = [], [], 0
    previous_end = -1
    for region in regions:
        if (region["chrom"] != str(chrom) or region["start"] < previous_end
                or not 0 <= region["start"] < region["end"]):
            raise ValueError("regions must be disjoint and ordered on the requested chromosome")
        previous_end = region["end"]
        lo = int(np.searchsorted(v["pos"], region["start"], side="right"))
        hi = int(np.searchsorted(v["pos"], region["end"], side="right"))
        if hi == lo:
            continue
        k = hi - lo
        if k > max_block_variants:
            raise ValueError(f"block {region['name']} has {k} variants, exceeding "
                             f"--max-block-variants {max_block_variants}; inspect LD "
                             "and resources before changing this limit")
        if int(v["pos"][hi - 1] - v["pos"][lo]) >= RADIUS:
            raise ValueError(f"block {region['name']} spans >=10 Mb; internal source "
                             "correlations may have been truncated")
        files = required_parts(v["idx"][lo:hi], matrix_metadata)
        blocks.append({**region, "offset": offset, "size": k, "parts": files})
        take.append(np.arange(lo, hi))
        offset += k
    if not blocks:
        raise ValueError("no variants overlap the supplied BED intervals")
    selected = np.concatenate(take)
    chosen = {key: a[selected] for key, a in v.items()}
    # A small deterministic cross-boundary sample makes omitted LD inspectable.
    # It cannot certify independence or detect every long-range association.
    boundaries = []
    for number, (left, right) in enumerate(zip(blocks, blocks[1:])):
        a = np.arange(left["offset"], left["offset"] + left["size"])
        b = np.arange(right["offset"], right["offset"] + right["size"])
        a = a[chosen["pos"][a] > left["end"] - 1_000_000]
        b = b[chosen["pos"][b] <= right["start"] + 1_000_000]
        item = {"left": number, "right": number + 1}
        if not len(a) or not len(b):
            item["skip_reason"] = "no selected variants within 1 Mb on both sides"
        elif chosen["pos"][b[-1]] - chosen["pos"][a[0]] >= RADIUS:
            item["skip_reason"] = "boundary diagnostic would exceed source radius"
        else:
            a = a[np.linspace(0, len(a) - 1, min(len(a), 128), dtype=int)]
            b = b[np.linspace(0, len(b) - 1, min(len(b), 128), dtype=int)]
            index = np.concatenate((a, b))
            item.update(indices=index.tolist(), n_left=len(a),
                        parts=required_parts(chosen["idx"][index], matrix_metadata))
        boundaries.append(item)
    work.mkdir(parents=True, exist_ok=True)
    with _atomic(work / "variants.npz") as handle:
        np.savez(handle, **chosen)
    _json(work / "source-metadata.json", matrix_metadata)
    plan = {"format": FORMAT, "population": population, "n_ref": n_ref,
            "chrom": str(chrom), "genome_build": "GRCh37", "source": source,
            "source_radius_bp": RADIUS, "filters": filters, "blocks": blocks,
            "boundary_probes": boundaries,
            "n_variants": offset, "n_filtered_variants_outside_regions": m - offset,
            "variants_sha256": _sha(work / "variants.npz"),
            "matrix_metadata_sha256": _identity(matrix_metadata),
            "runtime": _runtime(),
            "dense_float32_bytes": sum(4 * b["size"] ** 2 for b in blocks),
            "n_source_tiles": len({p for b in blocks + boundaries for p in b.get("parts", [])})}
    plan["plan_id"] = _identity(plan)
    _json(work / "plan.json", plan)
    return plan


def load_plan(work, *, load_variants=True):
    """Return ``(work, plan, variants, matrix)`` after verifying the plan's checksums."""
    work = _local(work)
    plan = _read_json(work / "plan.json")
    if plan.get("format") != FORMAT:
        raise ValueError("unsupported Pan-UKB plan version")
    identity = {key: value for key, value in plan.items() if key != "plan_id"}
    if plan.get("plan_id") != _identity(identity):
        raise ValueError("plan checksum mismatch")
    if _sha(work / "variants.npz") != plan["variants_sha256"]:
        raise ValueError("variant map checksum mismatch")
    matrix = _read_json(work / "source-metadata.json")
    if _identity(matrix) != plan["matrix_metadata_sha256"]:
        raise ValueError("source matrix metadata checksum mismatch")
    variants = {}
    if load_variants:
        with np.load(work / "variants.npz", allow_pickle=False) as z:
            variants = {key: z[key] for key in z.files}
    return work, plan, variants, matrix


def _check_file(path, record):
    return (path.is_file() and path.stat().st_size == record["bytes"]
            and _sha(path) == record["sha256"])


def stage(work_dirs, destination, *, source_url=None, workers=4):
    """Download each required tile once; reuse only checksum-verified files."""
    if not work_dirs or not 1 <= workers <= 16:
        raise ValueError("provide plans and stage workers in [1, 16]")
    loaded = [load_plan(w, load_variants=False) for w in work_dirs]
    first = loaded[0][1]
    if any(p["matrix_metadata_sha256"] != first["matrix_metadata_sha256"]
           or p["population"] != first["population"] for _, p, _, _ in loaded):
        raise ValueError("stage plans must use the same population and source matrix")
    base = source_url or first["source"]["matrix_url"]
    if urlparse(base).scheme not in ("http", "https", "file"):
        raise ValueError("source URL must use http, https, or file")
    dest = _local(destination)
    dest.mkdir(parents=True, exist_ok=True)
    parts = sorted({name for _, p, _, _ in loaded
                    for b in p["blocks"] + p["boundary_probes"] for name in b.get("parts", [])})
    existing = dest / "metadata.json"
    if existing.exists() and _identity(_read_json(existing)) != first["matrix_metadata_sha256"]:
        raise ValueError("staging directory belongs to a different matrix")
    _json(existing, loaded[0][3])
    (dest / "parts").mkdir(exist_ok=True)
    (dest / ".receipts").mkdir(exist_ok=True)

    def fetch(name):
        path = dest / "parts" / name
        receipt = dest / ".receipts" / (name + ".json")
        with _lock(str(receipt) + ".lock"):
            url = base.rstrip("/") + "/parts/" + quote(name)
            if receipt.exists():
                record = _read_json(receipt)
                if record["url"] != url:
                    raise ValueError("staged source URL changed; use a new source directory")
                if _check_file(path, record):
                    return record["bytes"]
            last_error = None
            for attempt in range(3):
                try:
                    digest, size = hashlib.sha256(), 0
                    request = Request(url, headers={"Accept-Encoding": "identity"})
                    with urlopen(request, timeout=120) as response, _atomic(path) as output:
                        length = response.headers.get("Content-Length")
                        etag = response.headers.get("ETag")
                        for chunk in iter(lambda: response.read(8 << 20), b""):
                            output.write(chunk); digest.update(chunk); size += len(chunk)
                        # The tile's own digest becomes the receipt's authority, so a
                        # truncated body would certify itself. The Pan-UKB parts publish
                        # no checksums, making the declared length the only independent
                        # witness -- refuse rather than record a hash of partial bytes.
                        if length is None:
                            raise OSError(
                                "tile served without Content-Length, so completeness "
                                "cannot be verified and the recorded checksum would "
                                "certify whatever arrived; use a source mirror that "
                                "sends Content-Length")
                        if size != int(length):
                            raise OSError("incomplete tile download")
                    _json(receipt, {"url": url, "bytes": size, "etag": etag,
                                    "declared_bytes": int(length),
                                    "sha256": digest.hexdigest()})
                    return size
                except (OSError, IncompleteRead) as exc:
                    last_error = exc
                    if attempt < 2:
                        time.sleep(2 ** attempt)
            raise last_error

    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, size in enumerate(pool.map(fetch, parts), 1):
            total += size
            print(f"stage: {i}/{len(parts)} tiles verified", flush=True)
    # Hail requires this marker. This is an intentionally PARTIAL source mirror:
    # metadata remains unchanged, so accessing an unstaged tile fails explicitly.
    with _atomic(dest / "_SUCCESS"):
        pass
    _json(dest / "panukb-staging.json", {
        "partial_mirror": True, "matrix_metadata_sha256": first["matrix_metadata_sha256"],
        "last_stage_plan_ids": [p["plan_id"] for _, p, _, _ in loaded],
        "last_stage_tiles": len(parts), "last_stage_bytes": total})
    return total


def _verify_parts(source_dir, names, verified):
    for name in names:
        if name not in verified:
            receipt = _read_json(source_dir / ".receipts" / (name + ".json"))
            if not _check_file(source_dir / "parts" / name, receipt):
                raise ValueError(f"source tile checksum mismatch: {name}")
            verified.add(name)


def audit_boundaries(work, source_dir, *, reader=None):
    """Report sampled cross-block correlations, without an acceptance threshold."""
    work, plan, variants, matrix = load_plan(work)
    source_dir = _local(source_dir)
    if _identity(_read_json(source_dir / "metadata.json")) != plan["matrix_metadata_sha256"]:
        raise ValueError("staged matrix does not match the plan")
    verified, rows = set(), []
    for probe in plan["boundary_probes"]:
        row = {key: probe[key] for key in ("left", "right")}
        if "skip_reason" in probe:
            row["skip_reason"] = probe["skip_reason"]
        else:
            _verify_parts(source_dir, probe["parts"], verified)
            _memory_check(len(probe["indices"]), hail_block_size=matrix["blockSize"])
            if reader is None:
                from ._panukb_hail import matrix_reader
                reader = matrix_reader(source_dir)
            corr, _ = normalize_upper(reader(variants["idx"][probe["indices"]]))
            n = probe["n_left"]
            cross = corr[:n, n:]
            row.update(n_pairs=cross.size, max_abs_r=float(np.max(np.abs(cross))),
                       mean_r_squared=float(np.mean(cross.astype(np.float64)**2)),
                       n_abs_r_gt_0_1=int(np.sum(np.abs(cross) > 0.1)))
        rows.append(row)
    result = {"plan_id": plan["plan_id"], "runtime": _runtime(), "boundaries": rows,
              "scope": "up to 128 evenly spaced SNPs per side within 1 Mb; diagnostic only"}
    _json(work / "boundary-audit.json", result)
    return result


def normalize_upper(raw):
    """Recover residual correlations without an extra square float64 buffer."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or not raw.shape[0]:
        raise ValueError("LD block must be nonempty and square")
    k = raw.shape[0]
    diagonal = np.diag(raw).astype(np.float64, copy=True)
    if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0) or np.any(diagonal > 1 + 1e-5):
        raise ValueError("invalid residual variances; expected finite diagonal in (0, 1]")
    sd = np.sqrt(diagonal)
    result = np.empty((k, k), dtype=np.float32)
    for i in range(k):
        if not np.all(np.isfinite(raw[i])) or np.any(np.abs(raw[i, :i]) > 1e-10):
            raise ValueError("expected a finite upper-triangle Pan-UKB block")
        row = raw[i, i:] / (sd[i] * sd[i:])
        if np.any(np.abs(row) > 1 + 1e-5):
            raise ValueError("normalization gives correlations outside [-1, 1]")
        row = np.clip(row, -1, 1)
        result[i, i:] = row
        result[i:, i] = row
    np.fill_diagonal(result, 1)
    return result, diagonal


def _psd_diagnostic(matrix, full=False):
    k = matrix.shape[0]
    if full:
        from scipy.linalg import eigh
        # float64: float32 eigh's error of order eps32*||A|| is several times
        # the -1e-5 gate below at k in the thousands, so it would reject blocks
        # PSD to machine precision that the (upcast) sampled branch accepts.
        value = float(eigh(np.asarray(matrix, dtype=np.float64),
                           subset_by_index=(0, 0), eigvals_only=True,
                           check_finite=False)[0])
        n = k
    else:
        index = np.unique(np.linspace(0, k - 1, min(k, 256), dtype=int))
        value = float(np.linalg.eigvalsh(matrix[np.ix_(index, index)].astype(np.float64))[0])
        n = len(index)
    if value < -1e-5:
        raise ValueError(f"indefinite normalized source block (checked minimum eigenvalue {value:g}); "
                         "inspect the source and block boundaries")
    return {"checked_variants": n, "full_block": n == k, "min_eigenvalue": value}


def extract(work, source_dir, *, block=None, reader=None, full_psd=False):
    """Write each planned block (or one) as residual correlations plus diagonal; resumable."""
    work, plan, variants, matrix = load_plan(work)
    source_dir = _local(source_dir)
    if _identity(_read_json(source_dir / "metadata.json")) != plan["matrix_metadata_sha256"]:
        raise ValueError("staged matrix does not match the plan")
    selected = range(len(plan["blocks"])) if block is None else [block]
    if block is not None and not 0 <= block < len(plan["blocks"]):
        raise ValueError("block number outside this plan")
    policy = {"plan_id": plan["plan_id"], "normalization": "residual-correlation",
              "full_psd": full_psd, "importer_sha256": _code_identity()}
    fingerprint = _identity(policy)
    verified = set()
    for number in selected:
        b = plan["blocks"][number]
        stem = work / "blocks" / f"{number:06d}"
        done = stem.with_suffix(".json")
        with _lock(str(stem) + ".lock"):
            if done.exists():
                record = _read_json(done)
                if record["extraction_id"] != fingerprint:
                    raise ValueError("extraction policy/code changed; use a new work directory")
                if all(_check_file(work / f["path"], f) for f in record["files"]):
                    print(f"extract: block {number} verified, reused", flush=True)
                    continue
                raise ValueError(f"extracted block {number} checksum mismatch")
            _verify_parts(source_dir, b["parts"], verified)
            workspace = _memory_check(b["size"], hail_block_size=matrix["blockSize"])
            if reader is None:
                from ._panukb_hail import matrix_reader
                reader = matrix_reader(source_dir)
            start = b["offset"]
            indices = variants["idx"][start:start + b["size"]]
            t0 = time.monotonic()
            raw = reader(indices)
            if np.shape(raw) != (b["size"], b["size"]):
                raise ValueError("Hail returned the wrong submatrix shape")
            corr, diagonal = normalize_upper(raw)
            del raw
            psd = _psd_diagnostic(corr, full_psd)
            files = []
            for suffix, value in ((".npy", corr), (".diag.npy", diagonal)):
                path = Path(str(stem) + suffix)
                with _atomic(path) as handle:
                    np.save(handle, value, allow_pickle=False)
                files.append({"path": str(path.relative_to(work)),
                              "bytes": path.stat().st_size, "sha256": _sha(path)})
            _json(done, {"extraction_id": fingerprint, "policy": policy,
                         "block": number, "size": b["size"], "files": files,
                         "residual_diagonal_min": float(diagonal.min()),
                         "residual_diagonal_max": float(diagonal.max()),
                         "psd_check": psd, "elapsed_seconds": time.monotonic() - t0,
                         "estimated_workspace_bytes": workspace,
                         "runtime": _runtime()})
            print(f"extract: block {number}, {b['size']} variants complete", flush=True)


def assemble(work_dirs, output, *, layout="d32", variance=0.995,
             lowrank_min_size=5000, ridge=0.0, seed=1):
    """Join extracted chromosomes into one mmap LD cache in ``layout``; returns the report."""
    output = _local(output)
    if not work_dirs:
        raise ValueError("provide at least one plan")
    if output.exists() or Path(str(output) + ".panukb.json").exists():
        raise ValueError("output already exists; choose a new cache path")
    if layout not in ("d32", "d8", "lr32", "lr8") or not 0 < variance <= 1:
        raise ValueError("invalid layout or variance target")
    if not 0 <= ridge <= 1 or lowrank_min_size < 1 or seed < 0:
        raise ValueError("invalid ridge, lowrank-min-size, or seed")
    loaded = sorted([load_plan(w) for w in work_dirs], key=lambda x: int(x[1]["chrom"]))
    first = loaded[0][1]
    if len({p["chrom"] for _, p, _, _ in loaded}) != len(loaded):
        raise ValueError("provide at most one plan per chromosome")
    for _, p, _, _ in loaded:
        for key in ("population", "n_ref", "genome_build", "matrix_metadata_sha256", "filters"):
            if p[key] != first[key]:
                raise ValueError(f"plans have inconsistent {key}")
    metadata = {key: np.concatenate([v[key] for _, _, v, _ in loaded])
                for key in ("id", "ref", "alt", "af", "pos")}
    chrom = np.concatenate([np.repeat(p["chrom"], p["n_variants"]) for _, p, _, _ in loaded])
    report = {"runtime": _runtime(), "population": first["population"],
              "genome_build": "GRCh37", "n_ref": first["n_ref"],
              "plan_ids": [p["plan_id"] for _, p, _, _ in loaded],
              "plan_sources": [p["source"] for _, p, _, _ in loaded],
              "source": first["source"], "filters": first["filters"],
              "normalization": "residual-correlation", "layout": layout,
              "lowrank_variance_target": variance, "lowrank_min_size": lowrank_min_size,
              "ridge": ridge, "seed": seed, "blocks": [],
              "summary_scale_note": "Unit residual-SD correlations; validate compatibility "
                                    "with the GWAS and dosage/HWE effect scaling.",
              "boundary_ld_validated": False, "boundary_audits": []}
    for work, plan, _, _ in loaded:
        path = work / "boundary-audit.json"
        if path.exists():
            audit = _read_json(path)
            if audit["plan_id"] != plan["plan_id"]:
                raise ValueError("boundary audit belongs to another plan")
            report["boundary_audits"].append(audit)

    def blocks():
        offset = 0
        for work, plan, _, _ in loaded:
            for number, b in enumerate(plan["blocks"]):
                stem = work / "blocks" / f"{number:06d}"
                done = _read_json(stem.with_suffix(".json"))
                if done["policy"]["plan_id"] != plan["plan_id"]:
                    raise ValueError("extracted block belongs to another plan")
                if done["policy"]["importer_sha256"] != _code_identity():
                    raise ValueError("extracted block uses different importer code")
                if not all(_check_file(work / f["path"], f) for f in done["files"]):
                    raise ValueError(f"extracted block checksum mismatch: {stem}")
                workspace = _memory_check(b["size"], lowrank=layout.startswith("lr"))
                corr = np.load(str(stem) + ".npy", allow_pickle=False)
                if corr.shape != (b["size"], b["size"]) or corr.dtype != np.float32:
                    raise ValueError("invalid extracted float32 block")
                if ridge:
                    corr *= np.float32(1 - ridge)
                    np.fill_diagonal(corr, 1)
                t0 = time.monotonic()
                if layout.startswith("lr") and b["size"] >= lowrank_min_size:
                    stored = lowrank_ld(corr, variance=variance, quantize=layout == "lr8",
                                        random_state=seed + offset)
                elif layout == "d8":
                    stored = np.rint(corr * 127).astype(np.int8)
                else:
                    stored = corr
                # D32 (and lr* blocks below lowrank_min_size) store `corr` itself;
                # probing would compare a product with itself and publish an
                # error of 0.0 that cannot fail.
                if stored is corr:
                    error = relative_error = None
                else:
                    probes = np.random.default_rng(seed + offset).standard_normal(
                        (b["size"], 4)).astype(np.float32)
                    expected = ld_matmul(corr, probes)
                    actual = ld_matmul(stored, probes)
                    error = float(np.linalg.norm(actual - expected))
                    relative_error = error / max(float(np.linalg.norm(expected)), 1e-30)
                report["blocks"].append({"chrom": plan["chrom"], "name": b["name"],
                    "size": b["size"], "source_block_sha256": done["files"][0]["sha256"],
                    "rank": stored.rank if isinstance(stored, LowRankLD) else None,
                    "stored": ("LR8" if stored.is_int8 else "LR32") if isinstance(stored, LowRankLD)
                              else ("D8" if stored.dtype == np.int8 else "D32"),
                    "relative_probe_product_error": relative_error,
                    "psd_check_before_compression": done["psd_check"],
                    "estimated_workspace_bytes": workspace,
                    "elapsed_seconds": time.monotonic() - t0})
                yield stored, np.arange(offset, offset + b["size"], dtype=np.int64)
                offset += b["size"]
                print(f"assemble: {plan['chrom']} {b['name']} complete", flush=True)
                del corr, stored

    with _lock(str(output) + ".lock"):
        if output.exists():
            raise ValueError("output already exists")
        _save_ld_blocks_mmap_stream(output, blocks(), metadata["id"],
            reference_af=metadata["af"], n_ref=first["n_ref"],
            counted_allele=metadata["alt"], other_allele=metadata["ref"],
            chrom=chrom, pos=metadata["pos"], ridge=ridge, ld_scores=True)
        with np.load(output, allow_pickle=False) as z:
            paths = [output] + [output.parent / str(z[key][0])
                                for key in ("payload_file", "payload_file_i8") if key in z]
        report["files"] = [{"path": path.name, "bytes": path.stat().st_size,
                            "sha256": _sha(path)} for path in paths]
        _json(str(output) + ".panukb.json", report)
        write_reference_record(
            output, genome_build=report["genome_build"],
            ancestry=first["population"], source=f"Pan-UKB {first['population']} LD",
            labelled_by="ld-import-panukb")
    return report


def main(argv=None):
    """Run ``ldpred3 ld-import-panukb``; ``argv`` excludes the subcommand name."""
    # prog is spelled out: dispatched by hand in cli.main, not an argparse
    # subparser, so the default would drop "ld-import-panukb" from usage and
    # errors. The nested stage parsers inherit it.
    ap = argparse.ArgumentParser(prog="ldpred3 ld-import-panukb",
                                 description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="select variants and required source tiles (local Hail inputs)")
    p.add_argument("--index", required=True, help="local Pan-UKB variant.ht directory")
    p.add_argument("--matrix-metadata", required=True, help="downloaded BlockMatrix metadata.json")
    p.add_argument("--regions", required=True, help="GRCh37 BED, 3 or 4 columns, no header")
    p.add_argument("--work", required=True)
    p.add_argument("--population", choices=POPS, default="EUR")
    p.add_argument("--chrom", type=int, required=True, choices=range(1, 23))
    p.add_argument("--min-maf", type=float, default=0.01)
    p.add_argument("--min-info", type=float, default=0.8,
                   help="0.8 uses the release's INFO>0.8 filter; stricter values require --variant-qc")
    p.add_argument("--variant-qc", help="local full_variant_qc_metrics.ht for stricter INFO filtering")
    p.add_argument("--max-block-variants", type=int, default=20_000)
    p = sub.add_parser("stage", help="download selected tiles on the frontend; no Hail")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--source-url", help="alternative HTTP(S) or file:// source BlockMatrix root")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("extract", help="normalize local source blocks (Hail; restartable)")
    p.add_argument("--work", required=True)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--block", type=int, help="zero-based block number for Slurm arrays")
    p.add_argument("--full-psd-check", action="store_true",
                   help="compute each entire block's smallest eigenvalue (expensive)")
    p = sub.add_parser("audit", help="sample correlations across proposed block boundaries (Hail)")
    p.add_argument("--work", required=True)
    p.add_argument("--source-dir", required=True)
    p = sub.add_parser("assemble", help="write a native mapped LDpred3 cache; no Hail")
    p.add_argument("--work", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layout", choices=("d32", "d8", "lr32", "lr8"), default="d32")
    p.add_argument("--lowrank-variance", type=float, default=0.995,
                   help="spectral mass target for lr8 and lr32 (default: %(default)s)")
    p.add_argument("--lowrank-min-size", type=int, default=5000)
    p.add_argument("--ridge", type=float, default=0)
    p.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        if args.command == "plan":
            from ._panukb_hail import plan_from_hail
            plan = plan_from_hail(args)
            print(f"planned {plan['n_variants']:,} variants, {len(plan['blocks'])} blocks, "
                  f"{plan['n_source_tiles']:,} source tiles; D32 payload "
                  f"{plan['dense_float32_bytes'] / 2**30:.2f} GiB")
        elif args.command == "stage":
            total = stage(args.work, args.source_dir, source_url=args.source_url, workers=args.workers)
            print(f"verified {total / 2**30:.2f} GiB of selected source tiles")
        elif args.command == "extract":
            extract(args.work, args.source_dir, block=args.block, full_psd=args.full_psd_check)
        elif args.command == "audit":
            audit_boundaries(args.work, args.source_dir)
            print(f"wrote {args.work}/boundary-audit.json")
        else:
            assemble(args.work, args.out, layout=args.layout, variance=args.lowrank_variance,
                     lowrank_min_size=args.lowrank_min_size, ridge=args.ridge, seed=args.seed)
            print(f"wrote {args.out}; keep its LD sidecars and .panukb.json report together")
    except (ValueError, OSError, ImportError) as exc:
        ap.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
