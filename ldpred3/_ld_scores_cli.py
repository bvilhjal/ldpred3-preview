"""Store panel LD scores beside an existing LD cache (``ldpred3 ld-scores``).

A cache written by ``ldpred3 ld-build`` already stores them. For an older
cache this writes ``<cache>.ldpred3-ldscores.npz`` once. The default LDSC
intercept diagnostic, ``--ldsc-init``, Laplace and opt-in ``--gc-correct``
can reuse those scores across fits.
"""

from __future__ import annotations

if __name__ == "__main__":
    from .cli import _blas_thread_defaults
    _blas_thread_defaults()

import argparse
import os
import time

from .ld import (_LD_SCORE_SIDECAR_SUFFIX, _sidecar_ld_scores, prepare_ld_cache,
                 write_ld_score_sidecar)


def main(argv=None):
    # prog is spelled out for the same reason as ld-build's: cli.main
    # dispatches this subcommand by hand.
    ap = argparse.ArgumentParser(prog="ldpred3 ld-scores",
                                 description=__doc__.splitlines()[0],
                                 allow_abbrev=False)
    ap.add_argument("--ld-cache", required=True,
                    help="existing LD cache (.npz); the sidecar is written "
                         "next to it and is used only by this cache generation")
    ap.add_argument("--force", action="store_true",
                    help="rewrite a valid sidecar or write one even when the "
                         "cache already stores its scores (which take precedence)")
    args = ap.parse_args(argv)
    start = time.perf_counter()
    try:
        path = args.ld_cache + _LD_SCORE_SIDECAR_SUFFIX
        if not args.force and os.path.isfile(path):
            with prepare_ld_cache(args.ld_cache, validate="metadata") as cache:
                if cache._stored_ld_scores is not None:
                    print(f"{args.ld_cache} already stores its panel LD scores")
                    return 0
                if _sidecar_ld_scores(cache) is not None:
                    print(f"{path} already holds this cache's panel LD scores")
                    return 0
        sidecar = write_ld_score_sidecar(args.ld_cache, force=args.force)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    if sidecar is None:
        print(f"{args.ld_cache} already stores its panel LD scores; no "
              "sidecar written (--force writes one anyway)")
        return 0
    print(f"wrote {sidecar} in {time.perf_counter() - start:.1f} s; keep it "
          "next to the cache (it is ignored once the cache is rewritten)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
