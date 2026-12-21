"""Summarize an LD cache and record its genome build and ancestry."""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
import json

from .reference_identity import (build_argument, describe_cache,
                                 write_reference_record)


def _lines(info):
    n_ref = info["n_ref"]
    stored = ", ".join(f"{n:,} {kind}" for kind, n in sorted(info["stored_as"].items()))
    out = [f"LD cache: {info['path']}",
           f"  {info['n_variants']:,} variants in {info['n_blocks']:,} blocks "
           f"(largest {info['max_block']:,}); chromosomes {info['chromosomes']}",
           f"  stored as {stored or 'no blocks'}; schema {info['schema']}"
           f"{', memory-mapped' if info['mmap'] else ''}; "
           f"{info['size_bytes'] / 2**20:,.1f} MiB",
           f"  reference N {n_ref if n_ref is not None else 'not recorded'}; "
           f"ridge {info['ridge'] if info['ridge'] is not None else 'not recorded'}; "
           f"{'shrunk' if info['shrunk'] else 'not shrunk'}; provenance "
           f"{'complete' if info['provenance_complete'] else 'incomplete'}; "
           f"LD scores {'stored' if info['ld_scores_stored'] else 'not stored'}"]
    rec = info["identity"]
    if rec is None:
        out.append("  identity: unlabelled; record it with `ldpred3 ld-info "
                   "--genome-build GRCh37 --ancestry EUR CACHE`")
    else:
        parts = [f"genome build {rec['genome_build'] or 'not recorded'}",
                 f"ancestry {rec['ancestry'] or 'not recorded'}"]
        if rec.get("source"):
            parts.append(f"source {rec['source']}")
        state = ("bound to this cache" if rec["status"] == "bound" else
                 "STALE: written for a different cache generation, so these "
                 "labels are not trusted; relabel with `ldpred3 ld-info`")
        out.append(f"  identity: {', '.join(parts)} (labelled by "
                   f"{rec.get('labelled_by') or 'unknown'}; {state})")
    return out


def main(argv=None):
    """Run ``ldpred3 ld-info``; ``argv`` excludes the subcommand name."""
    ap = argparse.ArgumentParser(prog="ldpred3 ld-info",
                                 description=__doc__.splitlines()[0],
                                 allow_abbrev=False)
    ap.add_argument("cache", help="LD cache (.npz)")
    ap.add_argument("--genome-build", type=build_argument, default=None,
                    metavar="GRCh37|GRCh38",
                    help="record the cache's genome build (hg19/b37 and hg38/b38 "
                         "are accepted); omitted fields keep an existing bound "
                         "record's value")
    ap.add_argument("--ancestry", default=None, metavar="LABEL",
                    help="record the cache's ancestry, e.g. EUR, AFR, EAS")
    ap.add_argument("--source", default=None, metavar="TEXT",
                    help="record where the reference comes from")
    ap.add_argument("--json", action="store_true",
                    help="print the summary as JSON instead of text")
    args = ap.parse_args(argv)
    labelling = [a for a in (args.genome_build, args.ancestry, args.source)
                 if a is not None]
    try:
        info = describe_cache(args.cache)
        if labelling:
            old = info["identity"] if (info["identity"] or {}).get("status") == "bound" else None
            keep = (lambda key: old[key] if old else None)
            write_reference_record(
                args.cache,
                genome_build=args.genome_build or keep("genome_build"),
                ancestry=args.ancestry or keep("ancestry"),
                source=args.source or keep("source"),
                labelled_by="ld-info", n_ref=info["n_ref"])
            info = describe_cache(args.cache)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    if args.json:
        print(json.dumps(info, indent=2, sort_keys=True, default=str))
    else:
        print("\n".join(_lines(info)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
