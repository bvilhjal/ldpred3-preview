"""Identity of an LD reference: genome build, ancestry and origin.

An LD cache is a block of numbers until something says which genome assembly
and ancestry it describes. ldpred3 records that in ``<cache>.ldpred3-reference.json``,
a small sidecar bound to the cache generation the way the LD-score sidecar is:
by the variant-ID digest, the file size, the NPZ directory fingerprint and,
for an mmap cache, content digests of the payload sidecars. A rebuilt
or replaced cache therefore invalidates its record instead of inheriting its
labels. Caches built before the record existed carry none and stay readable;
``ldpred3 ld-info --genome-build ... --ancestry ... CACHE`` labels them.

The record is what lets a declared summary-statistics build be *checked* against
the reference (``--sumstats-build``) rather than inferred from a thin alignment,
and what lets a consumer read the reference's ancestry instead of guessing it
from a file name.
"""

from __future__ import annotations

import json
import os
import warnings

import numpy as np
# Build spellings and the mismatch error are allelign's, so a caller catching
# either package's BuildMismatchError catches both.
from allelign.build import BuildMismatchError, normalize_build

__all__ = ["BuildMismatchError", "RECORD_SUFFIX", "build_argument", "normalize_build",
           "reference_record_path",
           "write_reference_record", "read_reference_record",
           "check_sumstats_build", "describe_cache"]

RECORD_SUFFIX = ".ldpred3-reference.json"
RECORD_FORMAT = "ldpred3-reference-1"
_KIND_NAMES = {0: "D32", 1: "D8", 2: "LR32", 3: "LR8"}


def build_argument(text):
    """``type=`` for an argparse genome-build option."""
    import argparse
    try:
        return normalize_build(text, name="build")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _label(value, name):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    if len(text) > 200:
        raise ValueError(f"{name} is too long (limit 200 characters)")
    return text


def reference_record_path(cache_path):
    """Where the identity record of ``cache_path`` lives."""
    return os.fspath(cache_path) + RECORD_SUFFIX


def write_reference_record(cache_path, *, genome_build=None, ancestry=None,
                           source=None, labelled_by="ldpred3", ids=None,
                           n_ref=None):
    """Write the identity record beside an existing cache; returns its path.

    At least one of ``genome_build`` and ``ancestry`` is required. ``ids`` and
    ``n_ref`` are read from the cache when not given (a writer that already
    holds them can pass them to skip the read). Call it after the cache is
    fully written: the record binds to that generation.
    """
    from . import __version__
    from .ld import (_cache_binding, _payload_binding, _read_ld_cache_headers,
                     _same_payload_generation)
    from .weights import _atomic_text
    path = os.fspath(cache_path)
    build = normalize_build(genome_build)
    ancestry = _label(ancestry, "ancestry")
    source = _label(source, "source")
    if build is None and ancestry is None:
        raise ValueError("a reference record needs a genome build or an ancestry")
    layout = None
    if ids is None or n_ref is None:
        cache_ids, metadata, layout = _read_ld_cache_headers(path)
        ids = cache_ids if ids is None else ids
        n_ref = metadata.get("n_ref") if n_ref is None else n_ref
    binding = _cache_binding(path, ids, include_payload=False)
    if layout is not None and layout["cache_fingerprint"] != binding["cache_fingerprint"]:
        raise ValueError("LD cache generation changed while reading the reference metadata")
    binding["payload_binding"] = _payload_binding(path)
    if layout is not None and not _same_payload_generation(layout["payload_signatures"]):
        raise ValueError("LD cache generation changed while binding the reference metadata")
    record = {"format": RECORD_FORMAT, "genome_build": build,
              "ancestry": ancestry, "source": source,
              "n_ref": None if n_ref is None else int(n_ref),
              "n_variants": int(len(ids)), **binding,
              "labelled_by": _label(labelled_by, "labelled_by"),
              "ldpred3_version": __version__}
    target = reference_record_path(path)
    with _atomic_text(target) as handle:
        handle.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return target


def read_reference_record(cache):
    """The identity record of ``cache`` (a path or a ``PreparedLDCache``), or ``None``.

    The record is returned as a dict with ``status`` added: ``"bound"`` when it
    was written for exactly this cache generation, ``"stale"`` when the cache
    has been rebuilt or replaced since (its labels must not be trusted). A
    missing record gives ``None``; an unreadable one warns and gives ``None``.
    """
    if hasattr(cache, "variant_ids"):
        path, ids = os.fspath(cache.path), cache.variant_ids
    else:
        path, ids = os.fspath(cache), None
    record_path = reference_record_path(path)
    if not os.path.isfile(record_path):
        return None
    try:
        with open(record_path, encoding="utf-8") as handle:
            record = json.load(handle)
        if not isinstance(record, dict) or record.get("format") != RECORD_FORMAT:
            raise ValueError(f"not an {RECORD_FORMAT} record")
        record["genome_build"] = normalize_build(record.get("genome_build"))
        if ids is None:
            from .ld import _read_ld_cache_headers
            ids, _, layout = _read_ld_cache_headers(path)
            loaded = layout["cache_fingerprint"]
            signatures = layout["payload_signatures"]
        else:
            loaded = getattr(cache, "_cache_fingerprint", None)
            signatures = getattr(cache, "_payload_signatures", ())
        # A failed metadata binding already proves this record stale. Only
        # otherwise eligible records need a scan of the numerical sidecars.
        from .ld import _cache_binding, _payload_binding_matches
        current = _cache_binding(path, ids, include_payload=False)
        bound = (loaded == current["cache_fingerprint"]
                 and all(record.get(key) == value for key, value in current.items())
                 and _payload_binding_matches(path, record.get("payload_binding"), signatures))
    except (OSError, ValueError) as error:
        warnings.warn(f"ignoring unreadable LD reference record {record_path!r}: "
                      f"{error}", RuntimeWarning, stacklevel=3)
        return None
    record["status"] = "bound" if bound else "stale"
    record["path"] = record_path
    return record


def check_sumstats_build(declared, record, cache_path, *, notes=None):
    """Stop summary statistics declared on another build than the LD cache's.

    ``declared`` is what the caller says the statistics' build is (``None``
    skips the check). A cache with no usable record cannot be checked: that
    warns rather than refuses, since old caches carry no record (the message
    goes to ``notes`` when a list is given, for callers that report their own
    warnings). Returns a short dict for ``qc_log``, or ``None`` when nothing
    was declared.
    """
    def warn(message):
        if notes is not None:
            notes.append(message)
        else:
            warnings.warn(message, RuntimeWarning, stacklevel=4)

    if declared is None:
        return None
    declared = normalize_build(declared, name="summary-statistics build")
    name = os.path.basename(os.fspath(cache_path))
    recorded = None if record is None else record.get("genome_build")
    if recorded is None:
        warn(
            f"the declared summary-statistics build {declared} cannot be checked: "
            f"LD cache {name} records no genome build. Label it once with "
            f"`ldpred3 ld-info --genome-build {declared} {cache_path}` if that is "
            "its build.")
        return {"declared": declared, "recorded": None, "status": "unchecked"}
    if record["status"] != "bound":
        warn(
            f"the declared summary-statistics build {declared} cannot be checked: "
            f"the identity record of LD cache {name} was written for a different "
            "cache generation and is ignored; relabel the cache with "
            "`ldpred3 ld-info`.")
        return {"declared": declared, "recorded": None, "status": "unchecked_stale"}
    if recorded != declared:
        raise BuildMismatchError(
            f"summary statistics are declared {declared} but LD cache {name} is "
            f"{recorded} (labelled by {record.get('labelled_by') or 'unknown'}). "
            f"Lift the statistics over to {recorded} (UCSC liftOver, CrossMap or "
            "bcftools +liftover) and update --sumstats-build after conversion, "
            "or use an LD cache on the declared statistics build. "
            "--reanchor-on-identifier does not override conflicting build declarations.")
    return {"declared": declared, "recorded": recorded, "status": "match"}


def _chromosome_summary(chrom):
    if chrom is None or len(chrom) == 0:
        return "unknown"
    seen = list(dict.fromkeys(str(c) for c in chrom))
    numbers = sorted(int(c) for c in seen if c.isdigit())
    others = [c for c in seen if not c.isdigit()]
    parts = []
    start = prev = None
    for value in numbers + [None]:
        if value is not None and prev is not None and value == prev + 1:
            prev = value
            continue
        if start is not None:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    return ",".join(parts + others)


def describe_cache(path):
    """Summary of an LD cache from its header only; no LD values are parsed
    (checking an identity record's binding hashes mmap payload files)."""
    from .ld import (_LD_SCORES_MEMBER, _load_cache_header, _read_integer_vector, _payload_names)
    path = os.fspath(path)
    with np.load(path, allow_pickle=False) as z:
        schema, is_mmap, ids, sizes, metadata, _ = _load_cache_header(z)
        kinds = (_read_integer_vector(z, "kinds", len(sizes))
                 if is_mmap or schema >= 2 or "kinds" in z
                 else np.zeros(len(sizes), dtype=np.int64))
        scores_stored = _LD_SCORES_MEMBER in z
    counts = {}
    for kind in kinds.tolist():
        name = _KIND_NAMES.get(int(kind), f"kind{kind}")
        counts[name] = counts.get(name, 0) + 1
    return {"path": path, "schema": int(schema), "mmap": bool(is_mmap),
            "n_variants": int(len(ids)), "n_blocks": int(len(sizes)),
            "max_block": int(np.max(sizes)) if len(sizes) else 0,
            "stored_as": counts, "n_ref": metadata.get("n_ref"),
            "ridge": metadata.get("ridge"),
            "shrunk": bool(metadata.get("shrinkage") is not None),
            "provenance_complete": bool(metadata.get("provenance_complete")),
            "chromosomes": _chromosome_summary(metadata.get("chrom")),
            "ld_scores_stored": bool(scores_stored),
            "size_bytes": int(os.path.getsize(path) + sum(
                os.path.getsize(os.path.join(os.path.dirname(path), p)) for p in _payload_names(path))),
            "identity": read_reference_record(path)}
