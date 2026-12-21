"""Argument parsing for the LDpred3 pipeline."""

from __future__ import annotations

import argparse
import importlib
import math
import os
import shlex
import sys
import time

from . import __version__
from .methods import (METHOD_SPECS, resolve_method, _select_ld_representation,
                      DEFAULT_MAF_ALPHA, DEFAULT_AUTO_UPDATE, DEFAULT_AUTO_BURN_IN,
                      DEFAULT_AUTO_NUM_ITER, DEFAULT_STOP_MIN_RETAINED)


def run_ldpred3_prs(*args, **kwargs):
    """Forward to :func:`ldpred3.pipeline.run_ldpred3_prs`."""
    from .pipeline import run_ldpred3_prs as run
    return run(*args, **kwargs)


def score_from_weights(*args, **kwargs):
    """Forward to :func:`ldpred3.scoring.score_from_weights`."""
    from .scoring import score_from_weights as score
    return score(*args, **kwargs)


def preflight_prs(*args, **kwargs):
    """Forward to :func:`ldpred3.pipeline.preflight_prs`."""
    from .pipeline import preflight_prs as preflight
    return preflight(*args, **kwargs)


def build_argument(text):
    """Forward to :func:`ldpred3.reference_identity.build_argument`."""
    from .reference_identity import build_argument as parse
    return parse(text)


#: Practical warning threshold, not a calibrated R2-loss estimate.
_WEIGHT_MASS_WARN = 0.05


def _blas_thread_defaults():
    """Set single-thread BLAS defaults before the CLI imports NumPy.

    Explicit shell settings take precedence. Python callers that have already
    imported NumPy must set these variables before starting their process.
    """
    if "numpy" not in sys.modules:
        for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ.setdefault(name, "1")


def _path_identity(path):
    """Identity of the file ``path`` names: its device/inode when it exists
    (so symlinks, hardlinks and case variants of one file agree), else its
    resolved absolute path -- case-folded where the platform's usual
    filesystem is case-insensitive, so two not-yet-created outputs that
    differ only in case still collide."""
    real = os.path.realpath(path)
    try:
        found = os.stat(real)
    except OSError:
        return real.casefold() if sys.platform in ("darwin", "win32") else real
    return (found.st_dev, found.st_ino)


def _check_output_paths(ap, *outputs, inputs=()):
    """Fail on unusable or colliding output paths before any expensive work.

    Outputs are written only after a fit (or scoring pass) finishes, so a
    missing or unwritable directory, two flags naming one file, or an
    output naming an input file must fail before the wait. Each argument
    is a ``(flag, path)`` pair; ``path`` is ``None`` when the option is
    not given. ``inputs`` pairs are claimed without writability checks:
    an output that resolves to one of them would destroy its own input.
    """
    claimed = {}
    for flag, path in inputs:
        if path is not None:
            claimed.setdefault(_path_identity(path), (flag, True, path))
    for flag, path in outputs:
        if path is None:
            continue
        if os.path.isdir(path):
            ap.error(f"{flag}={path} is a directory, not a writable file")
        directory = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(directory):
            ap.error(f"{flag}={path}: output directory {directory} does not "
                     "exist")
        if not os.access(directory, os.W_OK):
            ap.error(f"{flag}={path}: output directory {directory} is not "
                     "writable")
        key = _path_identity(path)
        if key in claimed:
            other_flag, is_input, other_path = claimed[key]
            if is_input:
                ap.error(f"{flag}={path} would overwrite the {other_flag} "
                         f"input file {other_path}; choose a different "
                         "output path")
            ap.error(f"{flag} and {other_flag} both write {other_path}; the "
                     "later write would silently replace the earlier one")
        claimed[key] = (flag, False, os.path.abspath(path))


def _cli_input_paths(args):
    """``(flag, path)`` for every file this invocation reads, PLINK
    prefixes expanded to the filesets they name."""
    entries = []

    def add(flag, path):
        if path:
            entries.append((flag, path))

    def add_prefix(flag, prefix):
        if prefix:
            from .genotype_io import strip_ext
            add(flag, prefix)
            if not prefix.lower().endswith(".bgen"):
                prefix = strip_ext(prefix)
                for suffix in (".bed", ".bim", ".fam"):
                    add(flag, prefix + suffix)

    add("--sumstats", args.sumstats)
    add("--weights", args.weights)
    add("--ld-cache", args.ld_cache)
    if args.ld_cache:
        from zipfile import BadZipFile
        from .ld import _LD_SCORE_SIDECAR_SUFFIX, _payload_names, _payload_path
        from .reference_identity import reference_record_path
        for sidecar in (reference_record_path(args.ld_cache),
                        args.ld_cache + _LD_SCORE_SIDECAR_SUFFIX):
            if os.path.isfile(sidecar):
                add("--ld-cache", sidecar)
        try:
            for name in _payload_names(args.ld_cache):
                add("--ld-cache", _payload_path(args.ld_cache, name))
        except (OSError, ValueError, BadZipFile):
            # The cache loader reports an unreadable manifest. Its own
            # path is still protected before the run reaches that point.
            pass
    add("--annotations", args.annotations)
    if args.fixed_effects != "auto":
        add("--fixed-effects", args.fixed_effects)
    add("--sample", args.sample)
    add("--bgen", args.bgen)
    add_prefix("--plink", args.plink)
    add_prefix("--ld-prefix", args.ld_prefix)
    return entries


def _write_scores(path, fids, iids, scores, percentiles=False, prs_sd=None):
    """Write FID/IID/PRS, optionally with standardized Z and percentile
    columns, and -- appended last -- the per-draw PRS_SD column when the fit
    retained effect draws."""
    lengths = {"fids": len(fids), "iids": len(iids), "scores": len(scores)}
    if prs_sd is not None:
        lengths["prs_sd"] = len(prs_sd)
    if len(set(lengths.values())) != 1:
        detail = ", ".join(f"{name}={size}" for name, size in lengths.items())
        raise ValueError(f"score columns must have equal lengths ({detail})")
    if any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("scores must contain only finite values")
    if prs_sd is not None and any(not math.isfinite(float(v)) for v in prs_sd):
        raise ValueError("prs_sd must contain only finite values")
    if percentiles:
        from .scale import standardize_prs
        z, pct = standardize_prs(scores)
    from .genotype_io import _atomic_output
    # Published whole (a killed job leaves the previous file, not a prefix of
    # rows), UTF-8 with "\n" on every platform; IDs read from non-UTF-8 PLINK
    # metadata are written back as their original bytes.
    with _atomic_output(path) as fh:
        fh.write("FID\tIID\tPRS" + ("\tZ\tPCT" if percentiles else "")
                 + ("\tPRS_SD" if prs_sd is not None else "") + "\n")
        for i, (fid, iid, s) in enumerate(zip(fids, iids, scores)):
            extra = ""
            if percentiles:
                extra = f"\t{z[i]:.4g}\t{pct[i]:.4g}"
            if prs_sd is not None:
                extra += f"\t{prs_sd[i]:.6g}"
            fh.write(f"{fid}\t{iid}\t{s:.6g}{extra}\n")


def _write_diagnostics(path, res, args, argv=None):
    """Write a JSON run summary."""
    import json

    from ._numba import FAST_MATH
    from ._results import _json_ready

    if argv is None:
        argv = sys.argv[1:]
    diag = {
        "ldpred3_version": __version__,
        "command": shlex.join(["ldpred3", *(str(value) for value in argv)]),
        # Provenance, not configuration: LDPRED3_FAST_MATH reassociates the
        # dense sweep, so a result produced under it must be identifiable as
        # one long after the shell that set the variable is gone.
        "fast_math": bool(FAST_MATH),
        "rng_seeds": _json_ready(getattr(args, "_resolved_rng_seeds", None)),
        "n_scores": 0 if res.scores is None else int(len(res.scores)),
        "n_weights": (int(len(res.beta_adjusted))
                      if getattr(res, "beta_adjusted", None) is not None else None),
        **_json_ready(res.report.to_dict()),
    }
    from .genotype_io import _atomic_output
    with _atomic_output(path) as fh:
        json.dump(diag, fh, indent=2, allow_nan=False)


# Mirror sumstats.COLUMN_ALIASES without importing NumPy for --help.
_COLUMN_FIELDS = ("id", "chrom", "pos", "ea", "oa", "beta", "or", "se",
                  "pval", "log10p", "n_eff", "n_cases", "n_controls", "eaf",
                  "info", "test")


#: ``--fail-on`` severity ordering, over ``assess_convergence`` statuses.
_VERDICT_TIERS = {"ok": 0, "warning": 1, "critical": 2}


def _chain_progress_printer(stream=None):
    """Report Gibbs progress on stderr (stdout stays the result) while a fit runs.

    The streamed-block sampler reports sweeps pooled over the chains; the dense
    sampler only whole chains, since one chain is one compiled call. The time
    left is extrapolated from the first counted unit, not the call start, which
    would fold in Numba compilation. A terminal line is rewritten in place; a
    redirected log gets one line per chain and per 10% of sweeps.
    """
    stream = sys.stderr if stream is None else stream
    state = {"t0": None, "done0": 0, "logged": -1, "chains": -1,
             "semantic": None}

    def eta_text(done, total):
        """``, about ...`` for the time left, or empty until a rate is known."""
        if state["t0"] is None or done <= state["done0"]:
            state["t0"], state["done0"] = time.monotonic(), done
            return ""
        elapsed = time.monotonic() - state["t0"]
        if elapsed <= 0.0 or done >= total:
            return ""
        seconds = elapsed / (done - state["done0"]) * (total - done)
        if seconds < 90.0:
            return f", about {max(5, int(round(seconds / 5.0)) * 5)}s left"
        minutes = int(round(seconds / 60.0))
        if minutes < 60:
            return f", about {minutes} min left"
        return f", about {minutes // 60}h {minutes % 60}m left"

    def report(event):
        done, total = event.get("done", 0), event.get("total", 0)
        if not total:
            step = event.get("step")
            if event.get("phase") != "postprocess" or not step:
                return
            if step == state["semantic"]:
                return
            state["semantic"] = step
            try:
                stream.write(f"auto-infer: {step}\n")
                stream.flush()
            except (OSError, ValueError):
                pass
            return
        try:
            tty = stream.isatty()
        except (AttributeError, ValueError):
            tty = False
        unit = event.get("unit", "chain")
        pct = 100.0 * done / total
        text = f"auto-infer: {unit} {done:,} of {total:,} ({pct:.0f}%)"
        chains, n_chains = event.get("chains_done"), event.get("chains_total")
        if unit == "sweep" and n_chains:
            text += f", {chains} of {n_chains} chains complete"
        text += eta_text(done, total)
        if not tty:
            # One line per chain, plus every tenth of the sweeps.
            decile = int(pct // 10)
            if not done or (decile == state["logged"]
                            and chains == state["chains"]):
                return
            state["logged"], state["chains"] = decile, chains
        try:
            if tty:
                stream.write("\r\033[K" + text
                             + ("\n" if done == total else ""))
            else:
                stream.write(text + "\n")
            stream.flush()
        except (OSError, ValueError):
            pass                             # a closed pipe must not kill a fit

    return report


def _parse_columns(pairs, ap):
    """Parse repeated ``FIELD=COL`` summary-statistic overrides."""
    out = {}
    for p in pairs or ():
        if "=" not in p:
            ap.error(f"--column expects FIELD=COL, got {p!r}")
        field, col = p.split("=", 1)
        field = field.strip().lower()
        if field not in _COLUMN_FIELDS:
            ap.error(f"--column FIELD must be one of {', '.join(_COLUMN_FIELDS)}; "
                     f"got {field!r}")
        if not col.strip():
            ap.error(f"--column {field}= needs a column name")
        # A bare digit string passes through; allelign's _build_colmap reads it
        # as a zero-based column index.
        out[field] = col.strip()
    return out


def _call_with_column_errors(ap, func, *args, **kwargs):
    """Turn a bad ``--column`` or a build mismatch into a concise CLI error."""
    from .reference_identity import BuildMismatchError
    from .sumstats import ColumnMappingError
    try:
        return func(*args, **kwargs)
    except (ColumnMappingError, BuildMismatchError) as exc:
        ap.error(str(exc))


def _convert_weights_format(ap, dest, source, *, fmt, genome_build=None,
                            sd_source=None):
    """Re-export a saved weights table in another ``--format`` (no fitting).

    The weights-mode converter behind ``--save-weights``: it lets any table in
    the ldpred3 format — including one multipgs wrote — become a PGS Catalog
    scoring file for plink2/pgsc_calc without going through a fit.
    """
    from .weights import (read_weights, write_weights,
                          write_pgs_scoring_file)
    try:
        wt = read_weights(source, sd_source=sd_source)
        if fmt == "pgs":
            write_pgs_scoring_file(dest, wt, genome_build=genome_build)
            print(f"wrote {len(wt)} PGS Catalog scoring rows to {dest} "
                  "(effect_weight = WEIGHT/SD_REF, raw allele-count scale)")
        else:
            if wt.has_scale and wt.sd_source is None:
                raise ValueError("legacy scale columns have no SD_SOURCE; declare "
                                 "--weights-sd-source hwe or empirical before re-export")
            write_weights(dest, id=wt.id, chrom=wt.chrom, pos=wt.pos,
                          effect_allele=wt.a1, other_allele=wt.a2,
                          weight=wt.weight, af=wt.af_ref, sd=wt.sd_ref,
                          sd_source=wt.sd_source or "empirical")
            print(f"wrote {len(wt)} weights to {dest}")
    except ValueError as exc:
        ap.error(str(exc))


def _reject_unsupported_weights_options(args, ap):
    """Allow scoring controls; reject every other non-default parser option.

    ``--save-weights``/``--format``/``--genome-build`` are allowed because they
    re-export the saved table without fitting. An allowlist stays small and
    makes new fit options fail closed. Defaults come from the parser itself,
    not a second list of hard-coded values.
    """
    scoring = {"help", "version", "weights", "plink", "bgen", "sample", "out",
               "scaling", "weights_sd_source", "male_x_coding", "par_build",
               "score_chunk", "prs_percentiles", "ncores",
               "save_weights", "format", "genome_build"}
    # get_default() can disagree with parsing when opposite actions share a
    # tri-state destination (e.g. --gc-correct/--no-gc-correct). Resolve it exactly
    # as argparse resolves the user's namespace.
    defaults = ap.parse_args([])
    unsupported = []
    for action in ap._actions:
        if (action.dest not in scoring
                and getattr(args, action.dest) != getattr(defaults, action.dest)):
            unsupported.extend(action.option_strings)
    if unsupported:
        ap.error("--weights scores from a saved weights file only; these "
                 "fit/LD/QC options are ignored: " + ", ".join(unsupported))


def _reject_fit_mode_scoring_options(args, ap):
    """Reject saved-weight scoring controls on a model-fitting run."""
    unsupported = [
        flag for dest, flag in (
            ("scaling", "--scaling"), ("score_chunk", "--score-chunk"),
            ("weights_sd_source", "--weights-sd-source"),
            ("male_x_coding", "--male-x-coding"), ("par_build", "--par-build"))
        if getattr(args, dest) is not None]
    if unsupported:
        ap.error("these options apply only with --weights: "
                 + ", ".join(unsupported))


def _build_parser():
    ap = argparse.ArgumentParser(
        description="Fit or apply an LDpred3 polygenic score.",
        allow_abbrev=False,
        epilog="Start with --dry-run. Subcommands (each with its own --help): "
               "panel-qc screens a reference panel, ld-build makes a reusable LD "
               "reference, ld-split chooses its LD-informed block boundaries, "
               "ld-info summarizes a cache and records its genome build and "
               "ancestry, ld-scores stores panel LD scores beside an older cache, "
               "and ld-import-panukb / ld-import-viprs convert public LD.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = ap.add_argument_group("inputs")
    model = ap.add_argument_group("model")
    ld = ap.add_argument_group("LD and performance")
    qc = ap.add_argument_group("QC")
    output = ap.add_argument_group("output and reuse")
    ap.add_argument("--version", action="version", version=f"ldpred3 {__version__}")
    inputs.add_argument("--sumstats", help="GWAS sumstats file")
    g = inputs.add_mutually_exclusive_group()
    g.add_argument("--plink", help="target PLINK prefix (.bed/.bim/.fam)")
    g.add_argument("--bgen", help="target BGEN file (.bgen)")
    inputs.add_argument("--sample", default=None, help="BGEN .sample file")
    inputs.add_argument("--column", action="append", default=None, metavar="FIELD=COL",
                    help="map a sumstats field to a column name or zero-based "
                         "index. Repeat for any of " + ", ".join(_COLUMN_FIELDS))
    model.add_argument("--method", default="auto", choices=tuple(METHOD_SPECS),
                    help="model (default: auto; annotations select funct)")
    model.add_argument("--rust", dest="lr8_score_bits", nargs="?", const=16, type=int,
                       choices=(8, 16), metavar="{8,16}",
                       help="use Rust for global auto or funct sweeps on D8, D32 and LR8, including lockstep. "
                            "LR8 scores are quantized: 16 bits (the default) is rounding-level in "
                            "tested fits; --rust 8 is approximate and can materially change sparse "
                            "posterior means and inclusion decisions")
    model.add_argument("--h2", type=float, default=None,
                    help="heritability for grid/inf; optional for laplace")
    model.add_argument("--p", type=float, default=None,
                    help="causal fraction required by --method grid")
    model.add_argument("--annotations", default=None,
                    help="per-variant annotations (funct): an ID-keyed table, or the "
                         "<cache>.annotations.<name>.npz panel built for --ld-cache")
    model.add_argument("--funct-learn", choices=("eb", "probit"), default=None,
                    help="annotation update: eb (default) or probit. Funct defaults "
                         "to h2_init=0.1 and p_init=0.02. To set h2 from LDSC, use --ldsc-init")
    model.add_argument("--funct-learn-variance", action="store_true", default=None,
                    help="also learn annotation-dependent effect variance")
    model.add_argument("--funct-theta-every", type=int, default=None, metavar="INT",
                    help="effect sweeps per annotation update (default: 1)")
    model.add_argument("--funct-ridge", type=float, default=None, metavar="FLOAT",
                    help="annotation-coefficient ridge (default: 5.0)")
    model.add_argument("--funct-chains", type=int, default=None, metavar="INT",
                    help="functional MCMC chains; >=2 requires --seed")
    model.add_argument("--funct-annotation-start", type=int, default=None,
                    metavar="INT",
                    help="begin map updates at the first chunk endpoint "
                         "at or after this sweep "
                         "(default: max(1, burn_in // 2))")
    model.add_argument("--seed", type=int, default=None, metavar="INT",
                    help="RNG seed in [0, 2^32 - 1]")
    model.add_argument("--lassosum-lambda", type=float, default=None,
                       help="externally chosen lassosum penalty; required for CLI lassosum2")
    model.add_argument("--lassosum-s", type=float, default=None,
                       help="externally chosen lassosum LD shrinkage in (0, 1]")
    model.add_argument("--burn-in", type=int, default=None, metavar="INT",
                    help=f"discarded sampler sweeps (default {DEFAULT_AUTO_BURN_IN} for "
                         "auto, --infer and funct, 100 for grid/laplace)")
    model.add_argument("--num-iter", type=int, default=None, metavar="INT",
                    help=f"retained sampler sweeps (default {DEFAULT_AUTO_NUM_ITER} for "
                         "auto, --infer and funct, 400 for grid/laplace)")
    ld.add_argument("--block-size", type=int, default=500,
                    help="max variants per LD block (default: 500)")
    inputs.add_argument("--n-eff", type=float, default=None,
                    help="effective sample size; anchors a detected "
                         "per-variant N column's median (downward rescale "
                         "only), or applies as a constant when no usable N "
                         "column exists")
    inputs.add_argument("--n-cases", type=float, default=None,
                    help="case count; use with --n-controls")
    inputs.add_argument("--n-controls", type=float, default=None,
                    help="control count (see --n-cases)")
    ld.add_argument("--ld-prefix", default=None,
                    help="external PLINK LD-reference prefix")
    ld.add_argument("--ld-ridge", type=float, default=0.0,
                    help="LD ridge fraction in [0, 1] (default: 0)")
    ld.add_argument("--ld-out", default=None,
                    help="save computed LD cache (.npz)")
    ld.add_argument("--ld-cache", default=None,
                    help="reuse an LD cache written by --ld-out")
    ld.add_argument("--no-subset-to-sumstats", action="store_true",
                    help="build reference-wide rather than trait-subset LD")
    ld.add_argument("--ncores", type=int, default=4,
                    help="workers where supported (default: 4)")
    qc.add_argument("--no-qc", action="store_true",
                    help="skip the file-only sumstats filters (qc.md Table 2: "
                         "finite beta, valid SE and N, duplicates, MAF, "
                         "INFO). SD, AF and alignment checks remain enabled "
                         "unless disabled separately. See --dentist for LD screening.")
    qc.add_argument("--min-maf", type=float, default=None, metavar="FLOAT",
                    help="summary-statistic MAF floor (QC default: 0.01)")
    qc.add_argument("--min-info", type=float, default=None, metavar="FLOAT",
                    help="summary-statistic INFO floor (QC default: 0.7)")
    qc.add_argument("--ld-likelihood", choices=("off", "report", "shrink"),
                    default="report", help="report estimated LD shrinkage from the discovery "
                    "GWAS (default), skip the check (off) or apply the estimate to the "
                    "fit (shrink). In shrink mode Auto uses an experimental rule when "
                    "G > 5 on the original LD. By default it screens once and compares "
                    "1%%, 3%% and 10%% shrinkage. The initial fit also competes if no "
                    "variants drop. Lowest positive G wins. Undefined G keeps the initial fit")
    qc.add_argument("--no-g-sensitivity", action="store_false", dest="g_sensitivity",
                    default=None, help="keep the initial Auto fit with --ld-likelihood shrink. "
                    "Check G but skip automatic screening and refits")
    qc.add_argument("--dentist", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="screen up front (incompatible with reference-wide --ld-out). "
                         "By default only Auto with --ld-likelihood shrink and G > 5 "
                         "screens before the grid. --no-dentist skips screening")
    qc.add_argument("--no-sd-check", action="store_true",
                    help="skip the SD-consistency QC")
    qc.add_argument("--sd-check-rule", choices=("ratio", "prive"),
                    default="ratio",
                    help="SD rejection rule: ratio (default) or prive")
    qc.add_argument("--no-af-check", action="store_true",
                    help="skip GWAS/reference allele-frequency QC")
    qc.add_argument("--sumstats-build", type=build_argument, default=None,
                    metavar="GRCh37|GRCh38",
                    help="genome build of the summary statistics, checked "
                         "against the --ld-cache's recorded build: a mismatch "
                         "refuses the fit, a cache with no record warns "
                         "(`ldpred3 ld-info` records one)")
    qc.add_argument("--reanchor-on-identifier", action="store_true",
                    help="take each row's chromosome and position from the "
                         "--ld-cache variant with the same identifier (not a "
                         "liftover); rows whose identifier the cache does not "
                         "hold exactly once are dropped. Needs --ld-cache")
    qc.add_argument("--no-alignment-check", action="store_true",
                    help="demote the alignment-severity refusal (genome-build "
                         "mismatch or a critically small aligned panel) to a "
                         "warning and fit anyway")
    qc.add_argument(
        "--no-ldsc-chi2-cap", dest="ldsc_chi2_cap", action="store_false",
        help="regress every fitted variant in the LD-score step (default: "
             "exclude chi-square above max(80, N/1000), so a few very large "
             "chi-squares cannot dominate the heritability slope)")
    gc = qc.add_mutually_exclusive_group()
    gc.add_argument("--gc-correct", dest="gc_correct", action="store_const",
                    const=True, default=None,
                    help="opt in to reversing an assumed genomic-control "
                         "deflation by rescaling SEs for a low LDSC intercept "
                         "(default: report the intercept without rescaling, "
                         "since a low intercept can also reflect LD-dependent "
                         "effect variance or reference mismatch)")
    gc.add_argument("--no-gc-correct", dest="gc_correct", action="store_const",
                    const=False,
                    help="skip the genomic-control intercept diagnostic")
    qc.add_argument("--max-af-diff", type=float, default=0.1,
                    help="maximum GWAS/reference AF difference (default: 0.1)")
    impute = qc.add_mutually_exclusive_group()
    impute.add_argument(
        "--impute-n", dest="impute_n", action="store_const", const=True,
        default=False,
        help="always impute per-variant N")
    impute.add_argument(
        "--impute-n-auto", dest="impute_n", action="store_const", const=None,
        help="impute only when the file reports one constant N that the "
             "caller did not supply")
    impute.add_argument(
        "--no-impute-n", dest="impute_n", action="store_const", const=False,
        help="keep the reported N (the default)")
    qc.add_argument(
        "--impute-missing", action="store_true",
        help="add --ld-cache variants that have no usable GWAS statistic to "
             "the fit, with marginal effects imputed from LD after every "
             "screen. Use --impute-n to estimate sample sizes")
    qc.add_argument(
        "--impute-min-r2", type=float, default=None, metavar="R2",
        help="with --impute-missing: drop variants imputed below this "
             "quality (default: 0.2)")
    qc.add_argument(
        "--impute-ridge", type=float, default=None, metavar="RIDGE",
        help="with --impute-missing: nugget on each typed LD block "
             "(default: 0.01)")
    ld.add_argument("--ld-shrink", action="store_true",
                    help="apply size-aware spectral LD shrinkage (dense blocks "
                         "use float32, LR8 factors stay compact)")
    ld.add_argument("--ld-lowrank", action="store_true",
                    help="compress eligible LD blocks (exact eigensolve of the "
                         "smaller Gram: n_ref x n_ref when n_ref < k, else R)")
    ld.add_argument("--ld-stream", action="store_true",
                    help="construct --ld-out as a memory-mappable cache")
    precision = ld.add_mutually_exclusive_group()
    precision.add_argument("--ld-int8", action="store_true",
                    help="require compact D8/LR8 LD (useful when a method's "
                         "compatibility default is float32)")
    precision.add_argument("--ld-float32", action="store_true",
                    help="use float32 LD instead of compact LD")
    precision.add_argument("--ld-dense", action="store_true",
                    help="force dense float32 LD (D32)")
    model.add_argument("--ldsc-init", action="store_true",
                    help="initialize h2 by LD Score regression")
    model.add_argument("--auto-chains", type=int, default=1,
                    help="auto chains to run and filter; with --infer, 1 "
                         "leaves inference's default of 16 in place")
    model.add_argument("--fixed-effects", metavar="auto|FILE",
                    help="experimental single-chain Auto with flat-prior leads. "
                         "Select automatically or give one variant ID per line")
    model.add_argument("--fixed-effects-c", type=float, metavar="C",
                    help="minimum background-adjusted effect in predictive SDs "
                         "for --fixed-effects auto (default 6)")
    model.add_argument("--auto-update", default=None,
                    choices=("legacy", "ldpred2-mle", "independent-gibbs"),
                    help=f"auto hyperparameter update (default: {DEFAULT_AUTO_UPDATE}). "
                         "ldpred2-mle uses LD-tempered counts and bootstrapped "
                         "slab-variance MLE; independent-gibbs samples an "
                         "independent slab variance and reports Rao-Blackwell "
                         "p. Neither changes the sign-change "
                         "policy")
    model.add_argument("--variance-prior", type=float, nargs=2,
                    metavar=("SHAPE", "RATE"), default=None,
                    help="positive inverse-gamma slab-variance prior for "
                         "--auto-update independent-gibbs; default shape 2, "
                         "rate 0.01 / number of fitted variants")
    model.add_argument("--no-scale-move", dest="scale_move", action="store_false",
                    default=None,
                    help="turn off the joint (beta, slab variance) scale move "
                         "that ends each independent-gibbs sweep when N is "
                         "constant within each block (on by default, can improve h2 mixing at low "
                         "power). auto only")
    model.add_argument("--allow-jump-sign", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="allow effect sign changes (default). "
                         "--no-allow-jump-sign opts into zeroing sign-flipping "
                         "draws, which changes the sampling distribution and "
                         "can bias polygenicity. auto/grid only")
    model.add_argument("--alpha", type=float, default=None,
                    help=f"MAF-dependent slab prior exponent (the selection "
                         f"coefficient; SBayesS calls it S): slab variance "
                         f"scales as [2f(1-f)]**(1+alpha), normalised to mean "
                         f"one. Default {DEFAULT_MAF_ALPHA}; -1 is the flat "
                         f"prior, below -1 puts more prior variance on rarer "
                         f"alleles. auto/grid only, including --infer and "
                         f"multi-chain auto; needs LD-reference allele "
                         f"frequencies")
    model.add_argument("--estimate-alpha", action="store_true",
                    help="fit the MAF-prior exponent from the data each sweep "
                         "instead of fixing it (bounds "
                         "[-1.5, 0.5]); --alpha then sets the starting value. "
                         "Multi-chain auto only (--infer or --auto-chains > 1); "
                         "not supported by independent-gibbs")
    model.add_argument("--infer", action="store_true",
                    help="report model-implied h2, p and r2 for auto")
    model.add_argument("--diagnose-null", action="store_true",
                    help="with --infer or --auto-chains > 1, audit near-null "
                         "effect content in LD blocks up to 512 variants; "
                         "adds eigendecompositions and records unassessed blocks")
    model.add_argument("--no-r2", dest="infer_r2", action="store_false",
                    help="with --infer, report h2/p/alpha and chain diagnostics "
                         "without the fixed-score or cross-draw r2 summaries; --keep-draws still allocates "
                         "effect-draw scratch")
    model.add_argument("--keep-draws", type=int, default=None, metavar="INT",
                    help="with --infer, retain INT >= 2 pooled post-burn-in "
                         "effect draws and append a per-individual PRS_SD "
                         "column to --out (no interval calibration is "
                         "established). Not with --auto-update ldpred2-mle")
    model.add_argument("--stop-on-convergence", action="store_true",
                    help="with --infer, halt every chain at one shared "
                         "checkpoint once R-hat, ESS and relative MCSE of h2 "
                         "and p meet their targets (default: off, fixed "
                         "--num-iter). Needs --ncores >= 2")
    model.add_argument("--stop-min-retained", type=int, default=None,
                       metavar="INT",
                       help="with --stop-on-convergence, first checkpoint "
                            "after this many retained sweeps (default: 100; "
                            "even and <= --num-iter)")
    output.add_argument("--dry-run", action="store_true",
                    help="check columns and harmonization without building LD or fitting")
    output.add_argument("--resources", action="store_true",
                    help="with --dry-run, also print per-phase peak-RAM, "
                         "scratch and disk predictions from the estimators "
                         "the run-time resource guards enforce")
    output.add_argument("--no-score", action="store_true",
                    help="fit weights/diagnostics only; with --ld-cache no target is required")
    output.add_argument("--save-weights", default=None,
                    help="write fitted weights")
    output.add_argument("--format", choices=("ldpred3", "pgs"),
                    default="ldpred3",
                    help="--save-weights file format: ldpred3 (default) "
                         "weights table, or pgs, a PGS Catalog scoring file "
                         "with effect_weight = WEIGHT/SD_REF per allele count")
    output.add_argument("--genome-build", choices=("GRCh37", "GRCh38"),
                    default=None,
                    help="coordinate build for the --format pgs header; "
                         "required explicitly with --format pgs, even when "
                         "the LD cache has a build identity record")
    output.add_argument("--weights", default=None,
                    help="score saved weights without fitting")
    output.add_argument("--scaling", choices=("target", "frozen"), default=None,
                    help="saved-weight scale: frozen (default) or target")
    output.add_argument("--weights-sd-source", choices=("empirical", "hwe"),
                    default=None,
                    help="SD_REF provenance for legacy weights without SD_SOURCE")
    output.add_argument("--male-x-coding", choices=("02", "01"), default=None,
                    help="male chrX dosage coding in the target: 02 standard "
                         "PLINK diploid-style (default); 01 hemizygous — male "
                         "X dosages 0/1 are doubled at scoring (PLINK targets "
                         "only)")
    output.add_argument("--par-build", choices=("GRCh37", "GRCh38"),
                    default=None,
                    help="target genome build, so pseudoautosomal chrX "
                         "variants are excluded by coordinate rather than by "
                         "label; only affects --male-x-coding 01, which "
                         "refuses an unsplit fileset without it")
    output.add_argument("--score-chunk", type=int, default=None,
                    help="target variants per --weights scoring chunk, PLINK "
                         "or BGEN (default: 1000)")
    output.add_argument("--prs-percentiles", action="store_true",
                    help="also write PRS Z score and in-cohort quantile")
    output.add_argument("--out", help="output scores file")
    output.add_argument("--qc-out", default=None,
                    help="write one row per parsed input variant with its "
                         "terminal QC status and drop reason "
                         "(ID CHR POS EA OA STATUS REASON), before the sampler "
                         "runs")
    output.add_argument("--imputed-out", default=None,
                    help="write reference tagging scores and fitted PRS weights "
                         "for imputed variants (ID CHR POS A1 A2 IMP_R2 WEIGHT)")
    output.add_argument("--diagnostics-out", default=None,
                    help="write JSON run diagnostics")
    output.add_argument("--fail-on", choices=("none", "warning", "critical"),
                    default="none",
                    help="exit 1, after writing all outputs, when the "
                         "convergence verdict reaches this tier (default: "
                         "none). Needs --method auto with --infer or "
                         "--auto-chains > 1")
    return ap


def _print_ld_qc(q):
    """Distinguish the initial training LD, a possible screen and the exported fit."""
    def percent(lam):
        return f"{100 * lam:.4g}%"

    screen = q.get("dentist")
    conditional = screen and screen.get("source") == "high_G"
    if screen and not conditional:
        print(f"DENTIST before fitting: {screen['n_input']:,} -> {screen['n_kept']:,} variants")
    profile = q.get("ld_likelihood")
    if not profile:
        return
    if profile["status"] == "skipped":
        print(f"LD likelihood skipped: {profile['reason']}")
        return
    audit = q.get("g_sensitivity")
    if audit:
        g = "undefined" if audit["G"] is None else f"{audit['G']:.5g}"
        print(f"Primary G on original LD = {g} "
              f"at {percent(audit['primary_shrinkage'])} shrinkage")
    if conditional:
        print(f"DENTIST after high G: {screen['n_input']:,} -> {screen['n_kept']:,} observed variants "
              f"at {percent(screen['ld_shrinkage'])} shrinkage")
    action = ("report only, estimate not applied" if profile["mode"] == "report"
              else f"applied {percent(profile['applied_shrinkage'])}")
    print(f"LD likelihood on {profile['n_contrasts']:,} discovery contrasts "
          f"({profile['n_observed']:,} observed variants, reference N {profile['n_ref']:,}), "
          f"estimated shrinkage {percent(profile['shrinkage'])}, {action}, "
          f"log likelihood gain {profile['gain']:.4g} nats")
    if not audit:
        return
    for row in audit["fits"]:
        value = f"failed ({row['error']})" if "error" in row else f"G = {row['G']:.5g}"
        label = " (primary)" if row["primary"] else ""
        print(f"  {percent(row['shrinkage'])} shrinkage{label}, {value}")
    if audit["selection"] == "minimum_G":
        print(f"Exporting {percent(audit['selected_shrinkage'])} shrinkage "
              f"with minimum G = {audit['selected_G']:.5g} on original LD")
    else:
        if not audit["enabled"]:
            reason = "refits disabled"
        elif audit["G"] is None:
            reason = "G undefined"
        elif not audit["triggered"]:
            reason = f"G at or below {audit['threshold']:g}"
        else:
            reason = "no grid fit ranked ahead on the same variants"
        print(f"Exporting {percent(audit['selected_shrinkage'])} shrinkage "
              f"from the likelihood fit ({reason})")


def _print_auto_diagnostics(q):
    """Report the exported fit, including chains excluded before pooling."""
    fixed = q.get("fixed_effects")
    if fixed:
        print(f"Fixed variants: {len(fixed['variant_ids'])}, h2={fixed['h2_est']:.4g} "
              f"(fixed {fixed['h2_fixed']:.4g}, random {fixed['h2_random']:.4g}). "
              "Chain summaries describe the random component.")
    check = q.get("auto_stability")
    if check:
        g = "unavailable" if check["G"] is None else f"{check['G']:.4g}"
        rh = check["rhat_h2"]
        rhat = "unavailable" if rh is None else f"{rh:.3f}"
        review = " (review fit)" if check["review"] else ""
        print(f"Auto fit: G={g} on {check['G_ld']} LD, "
              f"retained-chain R-hat(h2)={rhat}{review}")
    for row in q.get("chain_summary", []):
        state = "kept" if row["retained"] else "excluded"
        start = f"requested p={row['p_init']:.4g}"
        if "p_init_effective" in row:
            start += f", effective p={row['p_init_effective']:.4g}"
        parts = [f"  chain {row['index'] + 1} ({state}, {start})"]
        for name in ("h2", "p"):
            metric = row[name]
            estimate = metric.get("estimate")
            value = "unavailable" if estimate is None else f"{estimate:.4g}"
            if metric.get("possible_drift"):
                first, last = metric["half_means"]
                value += f" (possible drift, half means {first:.4g} to {last:.4g})"
            parts.append(f"{name}={value}")
        print("  ".join(parts))


def _chain_filter_line(inference):
    """Concise human-readable provenance for inference chain selection."""
    report = inference.get("chain_filter") or {}
    n_started = report.get("n_started", inference.get("n_chains"))
    n_retained = report.get("n_retained", inference.get("n_chains_kept"))
    n_finite = report.get("n_finite")
    counts = f"{n_retained}/{n_started} retained"
    if n_finite is not None:
        counts += f", {n_finite} finite"
    if not report:
        return f"  chain filter: {counts}; provenance unavailable"

    if report.get("threshold_applied"):
        threshold = report.get("threshold")
        frac = report.get("qc_frac")
        quantile = report.get("qc_quantile")
        rule = f"range(|R@beta|) > {threshold:.4g}"
        if frac is not None and quantile is not None:
            rule += f" ({frac:g} * q{quantile:g} of finite ranges)"
        return f"  chain filter: {counts}; applied {rule}"

    reason = report.get("selection_reason")
    if reason == "qc_disabled":
        detail = "relative threshold disabled; retained finite ranges"
    elif reason == "nonpositive_finite_max":
        detail = "threshold not applied: finite maximum <= 0"
    elif reason == "fewer_than_two_above_threshold":
        threshold = report.get("computed_threshold")
        n_above = report.get("n_above_threshold")
        detail = (f"threshold {threshold:.4g} not applied: {n_above} passed "
                  "(<2); retained finite ranges")
    elif reason == "no_finite_ranges":
        detail = "no finite fitted-effect ranges"
    else:
        detail = f"threshold not applied ({reason or 'unspecified fallback'})"
    return f"  chain filter: {counts}; {detail}"


def _r2_diagnostic_summary(inference):
    """Format a strict-JSON inference r2 without assuming it is available."""
    if not inference.get("r2_requested", True):
        return "not requested (--no-r2)"
    try:
        estimate = float(inference.get("r2_est"))
    except (TypeError, ValueError):
        estimate = float("nan")
    if not math.isfinite(estimate):
        return "unavailable (requires at least two usable retained-chain samples)"

    interval = inference.get("r2_ci")
    try:
        lo, hi = (float(value) for value in interval)
    except (TypeError, ValueError):
        return f"{estimate:.3f} (interval unavailable)"
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return f"{estimate:.3f} (interval unavailable)"
    return f"{estimate:.3f} {(round(lo, 3), round(hi, 3))} (95% cross-draw range; not an accuracy CI)"


def _n_eff_report_line(report):
    """One-line summary of a composed ``qc_log['n_eff']`` block, or None."""
    if not isinstance(report, dict):
        return None
    parts = []
    column = report.get("file_column")
    columns = report.get("file_columns") or {}
    if column:
        seg = f"per-variant column '{column}'"
    elif "n_cases" in columns and "n_controls" in columns:
        seg = (f"per-variant N derived from '{columns['n_cases']}' "
               f"and '{columns['n_controls']}'")
    else:
        seg = None
    if seg is not None:
        n_usable = report.get("file_n_usable")
        n_total = report.get("file_n_total")
        if n_usable is not None and n_total is not None:
            seg += f" ({n_usable:,} of {n_total:,} usable"
            median = report.get("file_median")
            if median is not None:
                seg += f"; median {median:,.6g}"
            seg += ")"
        parts.append(seg)
    else:
        parts.append("no per-variant N column")
    supplied = report.get("supplied_scalar")
    transform = report.get("transform")
    if not isinstance(transform, dict):
        transform = {}
    if supplied is not None:
        seg = f"supplied N {supplied:,.6g}"
        if transform.get("upward_scaling_refused"):
            seg += " (above the column median; upward rescale refused)"
        elif transform.get("method") == "downward median rescale":
            seg += f" (anchored: rescaled x{transform.get('factor', 1.0):.4g})"
        else:
            seg += " (applied as a constant)"
        parts.append(seg)
    fitted = report.get("fitted")
    if isinstance(fitted, dict) and fitted.get("median") is not None:
        seg = f"fitted median {fitted['median']:,.6g}"
        if fitted.get("min") is not None and fitted.get("max") is not None:
            seg += f" (min {fitted['min']:,.6g}-max {fitted['max']:,.6g})"
        impute = report.get("impute_n")
        if isinstance(impute, dict) and impute.get("applied"):
            seg += ", imputed"
        parts.append(seg)
    return "sample size: " + "; ".join(parts) if parts else None


#: Per-method sampler defaults, mirroring the pipeline's (see --burn-in /
#: --num-iter help): the resource predictor needs them when the flags are unset.
_METHOD_SAMPLER_DEFAULTS = {   # method -> (burn_in, num_iter)
    "auto": (DEFAULT_AUTO_BURN_IN, DEFAULT_AUTO_NUM_ITER),
    "grid": (100, 400), "laplace": (100, 400),
    "funct": (DEFAULT_AUTO_BURN_IN, DEFAULT_AUTO_NUM_ITER), "inf": (0, 0), "lassosum2": (0, 0),
}


def _sampler_schedule(args, method):
    burn_default, iter_default = _METHOD_SAMPLER_DEFAULTS[method]
    burn_in = args.burn_in if args.burn_in is not None else burn_default
    num_iter = args.num_iter if args.num_iter is not None else iter_default
    return burn_in, num_iter


def _fresh_ld_options(args, method):
    force = True if args.ld_int8 else False if args.ld_float32 or args.ld_dense else None
    return _select_ld_representation(force, args.ld_shrink, args.ld_lowrank,
                                     args.block_size, None, {},
                                     ld_ridge=args.ld_ridge, method=method)


def _resource_plan(args, rep):
    """Build a :class:`RunResourcePlan` from parsed args + a preflight report.

    The report supplies the counts a dry run already read (rows, matched
    variants, sample counts); everything else mirrors the defaults the
    pipeline would resolve for this flag combination, so the prediction
    describes the run these arguments would actually execute.
    """
    from .pipeline import _fit_score_chunk
    from .resources import RunResourcePlan, ld_cache_block_stats

    h = rep.get("harmonize") or {}
    qc = rep.get("qc") or {}
    m = int((qc.get("ld_cache_alignment") or h).get("n_matched") or 0)
    if "ld_reference_alignment" in qc:
        m = int(qc["ld_reference_alignment"]["n_shared"])
    n_samples = int(rep.get("n_samples") or 0)
    spec = resolve_method(args.method, args.annotations)
    method = spec.name

    sizes = payload = None
    stats = {}
    if args.ld_cache:
        # Preflight already read the cache headers; reuse that geometry.
        stats = rep.get("ld_cache_layout") or ld_cache_block_stats(args.ld_cache)
        sizes, payload, kind = (stats["sizes"], stats["payload_bytes"],
                                stats["kind"])
        if args.impute_missing:
            # Tagging quality is unknown until the fit. Every reference row
            # can survive into the fitted model and its exported LD cache.
            m = sum(int(size) for size in sizes)
        # Memory-mapped D8 is SD8, which carries a mapping allowance.
        representation = "sd8" if kind == "d8" and stats["mmap"] else kind
        quantize = kind in ("d8", "lr8")
    else:
        ld_options, quantize = _fresh_ld_options(args, method)
        representation = (("lr8" if quantize else "lr32")
                          if ld_options.get("lowrank") else
                          "d32" if not quantize else
                          # The fit reads a streamed D8 build back mapped.
                          "sd8" if args.ld_stream and not args.dentist else "d8")
        if ld_options.get("_quantize_factors"):
            representation, quantize = "mixed", False  # LR8 or dense D32

    infer = bool(args.infer) and method == "auto"
    n_chains = int(args.auto_chains)
    annotation_stats = None
    if method == "funct":
        n_chains = int(args.funct_chains or 1)
        if m:
            from .annotations import _annotation_resource_stats
            annotation_stats = _annotation_resource_stats(args.annotations)
    elif infer and n_chains <= 1:
        n_chains = 16                     # inference's own default
    burn_in, num_iter = _sampler_schedule(args, method)

    fresh_build = args.ld_cache is None
    ld_bgen_variants = None
    ld_bgen_ref_flips = None
    if fresh_build:
        if args.ld_prefix and str(args.ld_prefix).lower().endswith(".bgen"):
            ld_bgen_variants = rep.get("n_ld_reference_variants_read")
            ld_bgen_ref_flips = qc.get("ld_reference_alignment", {}).get("n_recoded", m)
        elif args.bgen and not args.ld_prefix:
            ld_bgen_variants = rep.get("n_genotype_variants_read")
    return RunResourcePlan(
        n_sumstats_rows=int(rep.get("n_sumstats") or 0),
        n_reference_variants=int(rep.get("n_genotype_variants_read") or 0),
        n_fitted=m, ncores=int(args.ncores),
        n_ld_build_variants=rep.get("n_ld_build_variants"),
        ld_bgen_variants=ld_bgen_variants,
        ld_bgen_read_peak_bytes=rep.get("ld_bgen_read_peak_bytes"),
        ld_bgen_ref_flips=ld_bgen_ref_flips,
        ld_shrink=args.ld_shrink and not stats.get("shrunk", False),
        ld_stream=fresh_build and args.ld_stream and not args.dentist,
        ld_likelihood=args.ld_likelihood,
        g_sensitivity=args.g_sensitivity is not False,
        ld_cache=bool(args.ld_cache), ld_block_sizes=sizes,
        ld_payload_bytes=payload, ld_representation=representation,
        fresh_build=fresh_build,
        n_ref=(rep.get("n_reference_samples") or n_samples or None),
        block_size_cap=int(args.block_size),
        ld_quantize=quantize,
        ld_out=bool(args.ld_out),
        subset_scratch=bool(args.ld_cache) and not args.no_subset_to_sumstats,
        dentist=(args.dentist if method == "auto" and args.ld_likelihood == "shrink"
                 else bool(args.dentist)),
        method=method, n_chains=n_chains, infer=infer,
        infer_r2=bool(infer and args.infer_r2),
        keep_draws=int(args.keep_draws or 0),
        num_iter=num_iter, burn_in=burn_in,
        stop_on_convergence=bool(infer and args.stop_on_convergence),
        dense_sampler=False,  # pipeline inference always uses the block sampler
        funct_annotations=annotation_stats,
        funct_learn=args.funct_learn or "eb",
        funct_learn_variance=bool(args.funct_learn_variance),
        funct_theta_every=args.funct_theta_every or 1,
        ld_max_dense_block=stats.get("max_dense_block"),
        ld_max_factor_elements=stats.get("max_factor_elements"),
        ld_has_lr8=stats.get("has_lr8"),
        score=(not args.no_score) and bool(args.plink or args.bgen),
        n_samples=n_samples,
        score_chunk=_fit_score_chunk(n_samples),
        target_is_bgen=bool(args.bgen),
        bgen_eager=bool(args.bgen) and fresh_build and not args.ld_prefix,
        write_weights=bool(args.save_weights), weights_format=args.format,
        write_scores=bool(args.out) and not args.no_score,
        write_diagnostics=bool(args.diagnostics_out))


def _run_preflight(ap, args, target, qc_params, col_overrides, method,
                   impute_missing_params):
    """Check the selected input metadata after model controls are validated."""
    if method == "funct" and not args.resources:
        # The resource plan already reads these headers.
        from zipfile import BadZipFile
        from .annotations import _annotation_resource_stats
        try:
            _annotation_resource_stats(args.annotations)
        except (OSError, EOFError, ValueError, BadZipFile) as exc:
            ap.error(f"--annotations: {exc}")
    rep = _call_with_column_errors(
        ap, preflight_prs, args.sumstats, target, n_eff=args.n_eff,
        sample_path=args.sample, qc=not args.no_qc,
        alignment_check=not args.no_alignment_check,
        qc_params=qc_params or None,
        ld_cache=args.ld_cache, ld_ridge=args.ld_ridge, ld_prefix=args.ld_prefix,
        subset_to_sumstats=not args.no_subset_to_sumstats,
        ld_out=args.ld_out, dentist=args.dentist, ld_likelihood=args.ld_likelihood,
        method=method, impute_missing=args.impute_missing,
        impute_missing_params=impute_missing_params,
        sumstats_build=args.sumstats_build,
        reanchor_on_identifier=args.reanchor_on_identifier,
        sumstats_cols=col_overrides or None)
    print("detected columns: "
          + ", ".join(f"{k}={v}" for k, v in rep["columns"].items()))
    if rep["missing"]:
        print("MISSING required columns: " + ", ".join(rep["missing"]))
        print("  header: " + ", ".join(rep["header"]))
        fields = [m.split("/")[0].split(" ")[0] for m in rep["missing"]]
        print("  map with --column, e.g. "
              + " ".join(f"--column {f}=<col>" for f in fields))
    if "harmonize" in rep:
        h = rep["harmonize"]
        print(f"sumstats: {rep['n_sumstats']} variants"
              + (f" -> {rep['n_after_qc']} after QC" if not args.no_qc else ""))
        destination = "LD reference" if target is None else "target"
        print(f"matched {h['n_matched']} / {h['n_sumstats']} to the {destination} "
              f"({h['n_flipped']} flipped, {h['n_dropped_ambiguous']} "
              f"ambiguous, {h['n_dropped_mismatch']} mismatched, "
              f"{h['n_unmatched']} unmatched)")
    n_line = _n_eff_report_line((rep.get("qc") or {}).get("n_eff"))
    if n_line:
        print(n_line)
    if rep.get("qc", {}).get("ld_cache_alignment"):
        aligned = rep["qc"]["ld_cache_alignment"]
        print(f"validated LD cache coordinates and alleles for "
              f"{aligned['n_matched']} matched variants")
    ident = rep.get("reference_identity")
    if ident:
        print("LD reference identity: genome build "
              f"{ident['genome_build'] or 'not recorded'}, ancestry "
              f"{ident['ancestry'] or 'not recorded'}"
              + ("" if ident["status"] in (None, "bound")
                 else " (record stale: not trusted)"))
    if rep.get("qc", {}).get("reanchor"):
        r = rep["qc"]["reanchor"]
        print(f"re-anchored on identifier: {r['n_anchored']} of {r['n_rows']} "
              f"rows ({r['n_moved']} moved; "
              f"{r['n_dropped_absent_identifier']} identifiers absent from the "
              f"cache, {r['n_dropped_ambiguous_locus']} at several loci, "
              f"{r['n_dropped_missing_identifier']} without one)")
    if rep.get("qc", {}).get("ld_reference_alignment"):
        aligned = rep["qc"]["ld_reference_alignment"]
        print(f"external LD reference: {aligned['n_shared']} shared variants "
              f"({aligned['n_dropped']} target matches excluded by the intersection)")
    for w in rep["warnings"]:
        print(f"WARNING: {w}")
    if args.resources:
        from zipfile import BadZipFile
        from .resources import (format_resource_report,
                                predict_run_resources)
        try:
            prediction = predict_run_resources(_resource_plan(args, rep))
        except (OSError, EOFError, ValueError, BadZipFile) as exc:
            ap.error(f"--resources: {exc}")
        print("resource prediction (per phase, using guard formulas where available):")
        for line in format_resource_report(prediction):
            print(line)
        if args.impute_missing:
            print("Fitting and output estimates allow every LD reference variant "
                  "to survive imputation. The imputation solver needs additional workspace.")
    # A dry-run is useful as a shell gate only if unusable inputs fail it.
    return int(bool(
        rep["missing"] or rep.get("n_after_qc") == 0
        or rep.get("n_invalid_n_eff", 0) or rep.get("alignment_error")
        or rep.get("genomic_order_error") or rep.get("build_error")
        or rep.get("cache_output_error")
        or ("harmonize" in rep and rep["harmonize"]["n_matched"] == 0)))


_SUBCOMMANDS = {
    "ld-import-viprs": "viprs", "ld-import-panukb": "panukb",
    "ld-build": "ld_reference", "panel-qc": "panel_qc", "ld-split": "ldsplit",
    "ld-scores": "_ld_scores_cli", "ld-info": "ld_info",
}


def main(argv=None):
    """Run the ``ldpred3`` command on ``argv`` (default ``sys.argv[1:]``).

    A leading subcommand name (``ld-build``, ``panel-qc``, ...) hands the
    remaining arguments to that module's own ``main``.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    # Argument converters can import NumPy too (for example genome builds).
    _blas_thread_defaults()
    if argv and argv[0] in _SUBCOMMANDS:
        # Each subcommand is a module with its own main(argv), loaded on use.
        module = importlib.import_module(f".{_SUBCOMMANDS[argv[0]]}", __package__)
        return module.main(argv[1:])
    ap = _build_parser()
    args = ap.parse_args(argv)
    from ._common import _resolve_stochastic_seed, _validate_funct_chains
    from .sumstats import _n_eff_rescale_message
    target = args.plink or args.bgen
    if args.bgen and not args.bgen.lower().endswith(".bgen"):
        ap.error("--bgen requires a filename ending in .bgen")
    if args.plink and args.plink.lower().endswith(".bgen"):
        ap.error("--plink requires a PLINK prefix; use --bgen for a .bgen file")
    if args.sample is not None and args.plink:
        ap.error("--sample applies only to --bgen; PLINK uses its .fam file")
    if args.ld_likelihood == "shrink" and (args.ld_shrink or args.ld_ridge):
        ap.error("--ld-likelihood shrink requires unshrunk LD. Omit --ld-shrink and --ld-ridge")
    if args.dentist and args.ld_out and args.no_subset_to_sumstats:
        ap.error("--dentist is trait-specific and cannot define a reference-wide "
                 "--ld-out cache; omit --dentist or --no-subset-to-sumstats")
    col_overrides = _parse_columns(args.column, ap)

    # Reject no-op flag combinations before any work: --weights scoring ignores
    # every fit/LD/QC option, so fail loudly rather than silently dropping them.
    if args.weights:
        _reject_unsupported_weights_options(args, ap)
    else:
        _reject_fit_mode_scoring_options(args, ap)
    # --format/--genome-build select the --save-weights format in both modes.
    if args.format == "pgs" and not args.save_weights:
        ap.error("--format applies to --save-weights; pass --save-weights PATH")
    if args.save_weights and args.format == "pgs" and args.genome_build is None:
        ap.error("--format pgs requires --genome-build GRCh37|GRCh38: the PGS "
                 "header needs an explicit coordinate-build declaration")
    if args.genome_build is not None and not (
            args.format == "pgs" and args.save_weights):
        ap.error("--genome-build declares the coordinate build of a "
                 "--format pgs --save-weights export")
    if args.resources and not args.dry_run:
        ap.error("--resources predicts a planned run's per-phase resources "
                 "and needs --dry-run (nothing is fitted or written)")
    if args.qc_out is not None and args.dry_run:
        ap.error("--qc-out is written by a fit; --dry-run writes nothing")
    if args.impute_missing and not args.ld_cache:
        ap.error("--impute-missing imputes --ld-cache variants; pass --ld-cache")
    if not args.impute_missing:
        for flag, value in (("--impute-min-r2", args.impute_min_r2),
                            ("--impute-ridge", args.impute_ridge),
                            ("--imputed-out", args.imputed_out)):
            if value is not None:
                ap.error(f"{flag} requires --impute-missing")
    if args.imputed_out is not None and args.dry_run:
        ap.error("--imputed-out is written by a fit; --dry-run writes nothing")
    if (args.sumstats_build or args.reanchor_on_identifier) and not args.ld_cache:
        ap.error("--sumstats-build and --reanchor-on-identifier use the "
                 "--ld-cache's identity record and identifiers; pass --ld-cache")
    if target is None:
        # A weights-mode conversion (--save-weights without --out) reads one
        # table and writes another; it never touches genotypes.
        conversion_only = bool(args.weights and args.save_weights
                               and not args.out)
        if not conversion_only and (
                not args.ld_cache or not (args.no_score or args.dry_run)):
            ap.error("provide --plink/--bgen, or --ld-cache with --no-score "
                     "(or --dry-run)")
        if args.sample is not None:
            ap.error("--sample requires a target genotype file")
    if args.ld_cache and (args.ld_lowrank or args.ld_int8 or args.ld_float32
                          or args.ld_dense or args.block_size != 500):
        ap.error("LD construction options --ld-lowrank/--ld-int8/"
                 "--ld-float32/--ld-dense/--block-size do not alter an "
                 "existing --ld-cache")
    if args.no_score:
        if args.keep_draws is not None:
            ap.error("--keep-draws writes PRS_SD while scoring; it cannot be used with --no-score")
        if args.out is not None or args.prs_percentiles:
            ap.error("--no-score cannot write --out or --prs-percentiles; "
                     "use --save-weights and/or --diagnostics-out")
        if not args.dry_run and not (args.save_weights or args.diagnostics_out):
            ap.error("--no-score requires --save-weights and/or --diagnostics-out")

    # Binary-trait effective N from case/control counts (the prepare API
    # refuses the scalar-plus-counts combination; the CLI matches it).
    if args.n_cases is not None or args.n_controls is not None:
        if args.n_cases is None or args.n_controls is None:
            ap.error("--n-cases and --n-controls must be given together")
        if args.n_eff is not None:
            ap.error("--n-eff cannot be combined with --n-cases/--n-controls")
        from .scale import n_eff_case_control
        for flag, value in (("--n-cases", args.n_cases), ("--n-controls", args.n_controls)):
            if not math.isfinite(value) or value <= 0:
                ap.error(f"{flag} must be finite and > 0")
        args.n_eff = n_eff_case_control(args.n_cases, args.n_controls)
        print(f"effective N (case/control) = {args.n_eff:.0f}")

    if args.score_chunk is not None and args.score_chunk < 1:
        ap.error("--score-chunk must be >= 1")
    if args.ncores < 1:
        ap.error("--ncores must be >= 1")

    # Mode 1: score directly from a saved weights file (no sumstats/LD/refit).
    # --save-weights re-exports the table in another --format; with it and no
    # --out this is a pure conversion, so a weights table can become a PGS
    # Catalog scoring file without any cohort to score.
    if args.weights:
        if not args.out and not args.save_weights:
            ap.error("--weights requires --out (or --save-weights to convert "
                     "the table to another --format)")
        _check_output_paths(ap, ("--out", args.out),
                            ("--save-weights", args.save_weights),
                            inputs=_cli_input_paths(args))
        if args.save_weights:
            _convert_weights_format(
                ap, args.save_weights, args.weights, fmt=args.format,
                genome_build=args.genome_build,
                sd_source=args.weights_sd_source)
        if not args.out:
            return
        sr = score_from_weights(args.weights, target, sample_path=args.sample,
                                scaling=args.scaling or "frozen",
                                chunk=(args.score_chunk
                                       if args.score_chunk is not None else 1000),
                                sd_source=args.weights_sd_source,
                                male_x_coding=args.male_x_coding or "02",
                                par_build=args.par_build, ncores=args.ncores)
        _write_scores(args.out, sr.sample_fid, sr.sample_iid, sr.scores,
                      percentiles=args.prs_percentiles)
        lost = 1.0 - sr.weight_mass_matched
        mass = (f"{100.0 * sr.weight_mass_matched:.1f}% of weight mass"
                if math.isfinite(sr.weight_mass_matched) else "weight mass undefined")
        print(f"matched {sr.n_matched} / {sr.n_weights} weights ({mass}); "
              f"wrote {len(sr.scores)} PRS to {args.out}")
        # The count alone is a poor guide: a weight vector is far from uniform,
        # so a small unmatched count can carry a large share of the score.
        if lost >= _WEIGHT_MASS_WARN:
            print(f"WARNING: unmatched weights carry {100.0 * lost:.1f}% of the "
                  "score's squared-weight mass. This is an LD-free diagnostic, "
                  "not an R2-loss estimate. Impute the target genotypes against "
                  "a reference panel covering these variants and score again.")
        return

    if not args.sumstats:
        ap.error("--sumstats is required (unless scoring with --weights)")
    if args.n_eff is not None and (not math.isfinite(args.n_eff) or args.n_eff <= 0):
        ap.error("--n-eff must be > 0")
    if not math.isfinite(args.ld_ridge) or not 0.0 <= args.ld_ridge <= 1.0:
        ap.error("--ld-ridge must be in [0, 1]")
    if args.ld_cache:
        # Ridge mismatch is a pure metadata disagreement. Catch it here so a
        # genome-wide run is not refused after the GWAS has been read and QC'ed.
        # An unreadable cache is left to the pipeline, which reports it with
        # the surrounding provenance context.
        from .ld import _read_cache_transforms
        try:
            cached_ridge, shrunk = _read_cache_transforms(args.ld_cache)
        except (OSError, ValueError):
            cached_ridge, shrunk = None, False
        if args.ld_likelihood == "shrink" and (cached_ridge or shrunk):
            ap.error("--ld-likelihood shrink requires unshrunk LD. Check --ld-cache")
        if cached_ridge is not None:
            if abs(cached_ridge - args.ld_ridge) > 1e-12:
                ap.error(
                    f"--ld-cache was built with ld_ridge={cached_ridge:g}, not "
                    f"the requested --ld-ridge {args.ld_ridge:g}; rebuild it via "
                    "--ld-out")
    if args.block_size < 1:
        ap.error("--block-size must be >= 1")
    if args.auto_chains < 1:
        ap.error("--auto-chains must be >= 1")
    if args.ld_lowrank and args.ld_dense:
        ap.error("--ld-lowrank and --ld-dense are mutually exclusive")
    if args.ld_stream and args.ld_out is None:
        ap.error("--ld-stream requires --ld-out (there is no cache to stream otherwise)")
    if args.ld_cache and args.ld_prefix:
        ap.error("pass either --ld-cache or --ld-prefix, not both")
    if args.ld_cache and args.no_subset_to_sumstats:
        ap.error("--no-subset-to-sumstats applies only when building fresh LD")
    if args.h2 is not None and (not math.isfinite(args.h2) or args.h2 <= 0):
        ap.error("--h2 must be > 0")
    if args.p is not None and (not math.isfinite(args.p) or not 0 < args.p <= 1):
        ap.error("--p must be in (0, 1]")
    if args.funct_theta_every is not None and args.funct_theta_every < 1:
        ap.error("--funct-theta-every must be >= 1")
    if args.funct_chains is not None and args.funct_chains < 1:
        ap.error("--funct-chains must be >= 1")
    if (args.funct_annotation_start is not None
            and args.funct_annotation_start < 1):
        ap.error("--funct-annotation-start must be >= 1")
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 1:
        ap.error("--seed must be in [0, 2^32 - 1]")
    if args.burn_in is not None and args.burn_in < 0:
        ap.error("--burn-in must be >= 0")
    if args.num_iter is not None and args.num_iter < 1:
        ap.error("--num-iter must be >= 1")
    if args.alpha is not None and not math.isfinite(args.alpha):
        ap.error("--alpha must be finite")
    if not math.isfinite(args.max_af_diff) or not 0 < args.max_af_diff <= 1:
        ap.error("--max-af-diff must be in (0, 1]")
    if args.funct_ridge is not None and (not math.isfinite(args.funct_ridge)
                                         or args.funct_ridge < 0):
        ap.error("--funct-ridge must be finite and >= 0")
    if args.min_maf is not None and (
            not math.isfinite(args.min_maf) or not 0 <= args.min_maf <= 0.5):
        ap.error("--min-maf must be in [0, 0.5]")
    if args.min_info is not None and (
            not math.isfinite(args.min_info) or not 0 <= args.min_info <= 1):
        ap.error("--min-info must be in [0, 1]")
    if args.no_qc and (args.min_maf is not None or args.min_info is not None):
        ap.error("--min-maf/--min-info cannot be combined with --no-qc")

    qc_params = {key: value for key, value in (
        ("min_maf", args.min_maf), ("min_info", args.min_info))
        if value is not None}

    if not args.dry_run and not args.no_score and not args.out:
        ap.error("--out is required")
    if not args.dry_run:
        # A dry run writes nothing; every other mode writes its outputs only
        # after the whole fit, so refuse unusable paths here, before any I/O.
        _check_output_paths(
            ap, *(("--out", args.out),) if not args.no_score else (),
            ("--save-weights", args.save_weights),
            ("--qc-out", args.qc_out),
            ("--imputed-out", args.imputed_out),
            ("--diagnostics-out", args.diagnostics_out),
            ("--ld-out", args.ld_out),
            inputs=_cli_input_paths(args))

    # Validate one configuration for both preflight and fitting, before I/O.
    try:
        spec = resolve_method(args.method, args.annotations)
        if not args.ld_cache:
            _fresh_ld_options(args, spec.name)
    except ValueError as exc:
        ap.error(str(exc))
    method = spec.name
    if args.g_sensitivity is False and (method != "auto" or args.ld_likelihood != "shrink"):
        ap.error("--no-g-sensitivity requires --method auto and --ld-likelihood shrink")
    if method != args.method:
        print("note: --annotations given, using --method funct")
    if args.lr8_score_bits is not None:
        from ._rust import require_rust
        try:
            require_rust(args.lr8_score_bits, method)
        except (ValueError, ImportError) as exc:
            ap.error(str(exc))
    effective_auto_update = args.auto_update or DEFAULT_AUTO_UPDATE
    if args.fixed_effects is not None and (method != "auto" or args.infer or args.auto_chains != 1):
        ap.error("--fixed-effects requires single-chain --method auto without --infer")
    if args.fixed_effects_c is not None and (args.fixed_effects != "auto"
            or not math.isfinite(args.fixed_effects_c) or args.fixed_effects_c < 0):
        ap.error("--fixed-effects-c requires --fixed-effects auto and a finite C >= 0")
    if args.diagnose_null and (method != "auto" or not (
            args.infer or args.auto_chains > 1)):
        ap.error("--diagnose-null requires --method auto and --infer or --auto-chains > 1")
    if args.fail_on != "none" and not (
            method == "auto" and (args.infer or args.auto_chains > 1)):
        ap.error("--fail-on gates the multi-chain auto convergence verdict; "
                 "it needs --method auto with --infer or --auto-chains > 1 "
                 "(no other fit records a verdict to gate on)")
    if method != "auto" and args.auto_chains != 1:
        ap.error("--auto-chains applies only to --method auto")
    if method != "auto" and (args.auto_update is not None
                              or args.variance_prior is not None):
        ap.error("--auto-update/--variance-prior apply only to --method auto")
    if args.variance_prior is not None:
        if effective_auto_update != "independent-gibbs":
            ap.error("--variance-prior requires --auto-update independent-gibbs")
        if any(not math.isfinite(value) or value <= 0
               for value in args.variance_prior):
            ap.error("--variance-prior SHAPE RATE must both be finite and > 0")
    if args.scale_move is not None and (
            method != "auto"
            or (method == "auto" and effective_auto_update != "independent-gibbs")):
        ap.error("--no-scale-move applies only to --method "
                 "auto with --auto-update independent-gibbs")
    if args.allow_jump_sign is not None and method not in ("auto", "grid"):
        ap.error("--allow-jump-sign/--no-allow-jump-sign apply only to "
                 "--method auto or grid")
    if args.ldsc_init and not spec.supports_ldsc_init:
        ap.error(f"--ldsc-init is not supported for --method {method}")
    if (args.alpha is not None and args.alpha != -1.0
            and method not in ("auto", "grid")):
        ap.error("--alpha applies only to --method auto or grid")
    if args.estimate_alpha:
        if method != "auto":
            ap.error("--estimate-alpha applies only to --method auto")
        if effective_auto_update == "independent-gibbs":
            ap.error("--estimate-alpha is not supported by independent-gibbs; "
                     "choose a fixed --alpha or explicitly select "
                     "--auto-update legacy or ldpred2-mle")
        if not (args.infer or args.auto_chains > 1):
            ap.error("--estimate-alpha needs --infer or --auto-chains > 1")
    requested_seed = args.seed
    if (method == "funct" and (args.funct_chains or 1) >= 2
            and requested_seed is None):
        ap.error("--funct-chains >= 2 requires --seed")

    requested_controls = (requested_seed is not None
                          or args.burn_in is not None
                          or args.num_iter is not None)
    if args.infer and not spec.supports_inference:
        ap.error("--infer applies only to --method auto")
    if not args.infer_r2 and not args.infer:
        ap.error("--no-r2 requires --infer; PGS-only fits already skip r2")
    if args.keep_draws is not None and not 2 <= args.keep_draws <= 100_000:
        ap.error("--keep-draws must be in [2, 100000]: PRS_SD is an SD "
                 "across draws")
    if args.keep_draws and not args.infer:
        ap.error("--keep-draws requires --infer (effect draws exist only on "
                 "the multi-chain auto path)")
    if args.keep_draws and args.auto_update == "ldpred2-mle":
        ap.error("--keep-draws does not support --auto-update ldpred2-mle: "
                 "its empirical-Bayes draws are not joint-posterior samples "
                 "(choose independent-gibbs or legacy; interpretation depends "
                 "on the update and settings)")
    if args.stop_on_convergence and not args.infer:
        ap.error("--stop-on-convergence requires --infer")
    if args.stop_on_convergence and args.ncores < 2:
        # The sampler would raise the same complaint, but only after the LD
        # reference is built; on a genome-wide run that is hours later. With
        # fewer cores than chains the chains share the cores sweep by sweep.
        ap.error("--stop-on-convergence runs the chains as concurrent threads "
                 f"that meet at shared checkpoints: --ncores {args.ncores} is "
                 "below 2. Raise --ncores")
    if args.stop_min_retained is not None and not args.stop_on_convergence:
        ap.error("--stop-min-retained requires --stop-on-convergence")
    if args.stop_on_convergence:
        # Refuse a first checkpoint past the schedule before LD construction,
        # in flag terms (the pipeline repeats it for Python callers).
        stop_min_retained = (args.stop_min_retained if args.stop_min_retained
                             is not None else DEFAULT_STOP_MIN_RETAINED)
        num_iter_resolved = (args.num_iter if args.num_iter is not None else DEFAULT_AUTO_NUM_ITER)
        if stop_min_retained > num_iter_resolved:
            ap.error(
                f"--stop-min-retained {stop_min_retained} cannot exceed "
                f"--num-iter {num_iter_resolved}; the first checkpoint would "
                "be past the requested schedule. Raise --num-iter or lower "
                "--stop-min-retained")
        if stop_min_retained % 2:
            ap.error("--stop-min-retained must be even")
        if stop_min_retained < 4:
            ap.error("--stop-min-retained must be >= 4")
    if requested_controls and not spec.stochastic:
        ap.error("--seed/--burn-in/--num-iter control stochastic samplers; "
                 f"--method {method} is deterministic")

    resolved_fit_seed = (
        _resolve_stochastic_seed(requested_seed)
        if spec.stochastic and not args.dry_run
        and (requested_seed is not None or args.diagnostics_out is not None)
        else None)
    args._resolved_rng_seeds = {
        "requested": requested_seed,
        "fit": resolved_fit_seed,
    }
    # Deterministic methods rejected --burn-in/--num-iter above.
    fit_controls = {key: value for key, value in (
        ("seed", resolved_fit_seed), ("burn_in", args.burn_in),
        ("num_iter", args.num_iter)) if value is not None}

    # Fixed-hyper-parameter (--h2/--p) validation + forwarding. grid, inf and
    # laplace read --h2; only grid reads --p, and requires it (it does not
    # estimate it).
    hp_kwargs = {}
    if args.p is not None and method != "grid":
        ap.error("--p only applies to --method grid (auto estimates the causal "
                 "fraction); drop --p or use --method grid")
    # laplace takes h2 as a plug-in for its shrinkage lambda and only falls back
    # to LD Score regression when none is given.
    if args.h2 is not None and method not in ("grid", "inf", "laplace"):
        ap.error("--h2 only applies to --method grid, inf or laplace (auto "
                 "estimates heritability); drop --h2")
    if args.ldsc_init and args.h2 is not None:
        ap.error("--ldsc-init cannot be combined with an explicit --h2")
    if method == "grid" and args.p is None:
        ap.error("--method grid needs --p (the fixed-hyper-parameter fit does not "
                 "estimate the causal fraction); pass --p, or use --method auto")
    if method == "grid" and args.h2 is None and not args.ldsc_init:
        ap.error("--method grid needs --h2 or --ldsc-init (it does not estimate "
                 "heritability); pass one, or use --method auto")
    if method == "inf" and args.h2 is None and not args.ldsc_init:
        ap.error("--method inf needs --h2 or --ldsc-init; pass one, or use "
                 "--method auto")
    if method == "lassosum2":
        if args.lassosum_lambda is None or args.lassosum_s is None:
            ap.error("lassosum2 needs externally chosen --lassosum-lambda and --lassosum-s; "
                     "use the Python grid with lfdr or validation_beta for selection")
        if not math.isfinite(args.lassosum_lambda) or args.lassosum_lambda <= 0:
            ap.error("--lassosum-lambda must be finite and positive")
        if not math.isfinite(args.lassosum_s) or not 0 < args.lassosum_s <= 1:
            ap.error("--lassosum-s must be in (0, 1]")
        hp_kwargs.update(lambda_seq=[args.lassosum_lambda], s_seq=[args.lassosum_s])
    elif args.lassosum_lambda is not None or args.lassosum_s is not None:
        ap.error("--lassosum-lambda and --lassosum-s apply only to lassosum2")
    if args.h2 is not None:
        hp_kwargs["h2"] = args.h2
    if args.p is not None:
        hp_kwargs["p"] = args.p

    # --funct-* knobs go into funct_params only when given (a default run passes
    # None). They mean nothing to another fit, so setting one without the funct
    # method is an error rather than a silently ignored flag.
    funct_params = {key: value for key, value in (
        ("learn", args.funct_learn), ("theta_every", args.funct_theta_every),
        ("ridge", args.funct_ridge), ("n_chains", args.funct_chains),
        ("annotation_start", args.funct_annotation_start)) if value is not None}
    if args.funct_learn_variance:
        funct_params["learn_variance"] = True
    if funct_params and method != "funct":
        ap.error("--funct-* options only apply to --method funct; drop them, "
                 "or supply --annotations (auto switches to funct)")
    if method == "funct":
        funct_params.update(fit_controls)
        burn_in, num_iter = _sampler_schedule(args, method)
        if (args.funct_annotation_start is not None
                and args.funct_annotation_start > burn_in + num_iter):
            ap.error("--funct-annotation-start must not exceed --burn-in + --num-iter")
        try:
            _validate_funct_chains(
                args.funct_chains if args.funct_chains is not None else 1,
                num_iter, requested_seed)
        except ValueError as exc:
            ap.error(str(exc).replace("num_iter", "--num-iter")
                     .replace("n_chains", "--funct-chains"))

    sampler_controls = ({}
                        if method in ("funct", "inf", "lassosum2")
                        else fit_controls)
    if args.lr8_score_bits is not None:
        sampler_controls["lr8_score_bits"] = args.lr8_score_bits
    if args.diagnose_null:
        sampler_controls["diagnose_null"] = True
    if args.allow_jump_sign is not None:
        sampler_controls["allow_jump_sign"] = args.allow_jump_sign
    if args.auto_update is not None:
        sampler_controls["auto_update"] = args.auto_update
    if args.fixed_effects is not None:
        if args.fixed_effects == "auto":
            sampler_controls.update(fixed_effects="auto", fixed_effects_c=args.fixed_effects_c)
        else:
            try:
                with open(args.fixed_effects, encoding="utf-8") as fh:
                    ids = [row.strip() for row in fh if row.strip()]
            except (OSError, UnicodeError) as exc:
                ap.error(f"--fixed-effects: {exc}")
            if not ids or len(set(ids)) != len(ids) or any(len(row.split()) != 1 for row in ids):
                ap.error("--fixed-effects needs one unique variant ID per line")
            sampler_controls["fixed_effects"] = ids
        if args.dry_run:
            print("Fixed effects are resolved after QC during fitting. "
                  "Resource estimates exclude conditioning and the refit.")
    if args.variance_prior is not None:
        sampler_controls["variance_prior"] = tuple(args.variance_prior)
    if args.scale_move is not None:
        sampler_controls["scale_move"] = False
    if args.stop_on_convergence:
        sampler_controls["stop_on_convergence"] = True
        if args.stop_min_retained is not None:
            sampler_controls["stop_min_retained"] = args.stop_min_retained
    # Compact LD is automatic for most methods. --ld-int8 can override a
    # method-specific compatibility default (currently fresh lassosum2).
    ld_int8 = (True if args.ld_int8 else
               False if args.ld_float32 or args.ld_dense else None)

    impute_missing_params = {key: value for key, value in (
        ("min_imp_r2", args.impute_min_r2), ("ridge", args.impute_ridge))
        if value is not None} or None
    if args.dry_run:
        if args.lr8_score_bits is not None:
            print(f"Requested Rust sweeps for D8, D32 and LR8 ({args.lr8_score_bits}-bit LR8 projections). "
                  "Block usage is resolved during fitting.")
            if args.resources:
                print("Resource estimates use the standard sampler.")
        return _run_preflight(ap, args, target, qc_params, col_overrides,
                              method, impute_missing_params)

    res = _call_with_column_errors(
        ap, run_ldpred3_prs,
        args.sumstats, target, method=method,
        block_size=args.block_size, n_eff=args.n_eff, sample_path=args.sample,
        ld_prefix=args.ld_prefix, ld_ridge=args.ld_ridge, ncores=args.ncores,
        ld_out=args.ld_out, ld_cache=args.ld_cache,
        subset_to_sumstats=not args.no_subset_to_sumstats,
        annotations=args.annotations,
        funct_params=funct_params or None,
        qc=not args.no_qc, qc_params=qc_params or None,
        qc_out=args.qc_out,
        sd_check=not args.no_sd_check,
        sd_check_params=({} if args.sd_check_rule == "ratio"
                         else {"rule": args.sd_check_rule}),
        af_check=not args.no_af_check,
        af_check_params={"max_af_diff": args.max_af_diff},
        alignment_check=not args.no_alignment_check,
        sumstats_build=args.sumstats_build,
        reanchor_on_identifier=args.reanchor_on_identifier,
        impute_n=args.impute_n,
        impute_missing=args.impute_missing,
        impute_missing_params=impute_missing_params,
        dentist=(args.dentist if method == "auto" and args.ld_likelihood == "shrink"
                 else bool(args.dentist)),
        ld_shrink=args.ld_shrink, ld_likelihood=args.ld_likelihood,
        g_sensitivity=args.g_sensitivity,
        ld_lowrank=args.ld_lowrank,            # int8 dense (D8) is the default
        ld_stream=args.ld_stream, ld_int8=ld_int8,
        auto_chains=args.auto_chains, ldsc_init=args.ldsc_init,
        gc_correct=args.gc_correct,
        alpha=args.alpha, estimate_alpha=args.estimate_alpha,
        infer=args.infer, infer_r2=args.infer_r2,
        keep_draws=args.keep_draws or 0,
        progress=_chain_progress_printer(),
        score=not args.no_score,
        sumstats_cols=col_overrides or None,
        ldsc_chi2_cap=args.ldsc_chi2_cap,
        **hp_kwargs, **sampler_controls)
    if args.lr8_score_bits is not None and res.qc_log["fit_execution"].get("rust"):
        rust = res.qc_log["fit_execution"]["rust"]
        print(f"Rust used {rust['blocks']}/{rust['total_blocks']} blocks "
              f"(D8={rust['d8_blocks']}, D32={rust['d32_blocks']}, LR8={rust['lr8_blocks']}, "
              f"workers per group={rust['threads']}, chains per sweep={rust['chains_per_sweep']})"
              + (f" with {rust['score_bits']}-bit LR8 projections ({rust['kernel']})"
                 if rust['lr8_blocks'] else ""))
    if method != args.method and res.qc_log is not None:
        # resolve_method turned --annotations with the default auto into
        # funct before the call; record what was asked for, as the Python
        # API does (res.qc_log is the report's own dict).
        res.qc_log["method"] = {"requested": args.method, "resolved": method}

    if args.save_weights:
        if args.format == "pgs":
            try:
                res.write_pgs_scoring_file(args.save_weights,
                                           genome_build=args.genome_build)
            except ValueError as exc:
                ap.error(str(exc))
            print(f"wrote {len(res.beta_adjusted)} PGS Catalog scoring rows to "
                  f"{args.save_weights} (effect_weight = WEIGHT/SD_REF, raw "
                  "allele-count scale)")
        else:
            res.write_weights(args.save_weights)
            print(f"wrote {len(res.beta_adjusted)} weights to "
                  f"{args.save_weights}")

    if not args.no_score:
        _write_scores(args.out, res.sample_fid, res.sample_iid, res.scores,
                      percentiles=args.prs_percentiles,
                      prs_sd=getattr(res, "prs_sd", None))
        if getattr(res, "prs_sd", None) is not None:
            print("PRS_SD column: score SD across the kept effect draws; "
                  "its interpretation depends on the update, LD and settings; "
                  "it is not a calibrated interval")

    q = res.qc_log if res.qc_log is not None else {}
    log = res.harmonize_log
    if "n_input" in q:
        filters = (("nonfinite", "invalid effect, SE or N"), ("duplicate", "duplicate"),
                   ("lowN", "low N"), ("lowMAF", "low MAF"), ("lowINFO", "low INFO"),
                   ("chisq_outlier", "high chi-square"))
        drops = ", ".join(f"{label} {count}" for key, label in filters
                          if (count := q.get("n_drop_" + key)))
        print(f"File QC: {q['n_input']} -> {q['n_kept']} variants"
              + (f" ({drops})" if drops else ""))
    print(f"matched {log['n_matched']} / {log['n_sumstats']} GWAS variants "
          f"({log['n_flipped']} flipped, {log['n_dropped_ambiguous']} ambiguous,"
          f" {log['n_dropped_mismatch']} mismatched, "
          f"{log['n_unmatched']} unmatched)")
    af = q.get("af_concordance")
    if af and af.get("skipped"):
        print(f"AF concordance skipped: {af['skipped']}")
    elif af:
        if af.get("applied"):
            print(f"AF concordance: {af.get('n_drop_af_diff', 0)} dropped of "
                  f"{af.get('n_testable', 0)} testable (corr {af.get('af_corr')})")
        else:
            print("WARNING: AF concordance not applied -- likely ancestry "
                  "mismatch or an inverted frequency column")
        if af.get("mirrored"):
            print("WARNING: GWAS/reference allele frequencies look mirrored")
        if af.get("fst_proxy") is not None:
            print(f"  GWAS/reference F_ST proxy={af['fst_proxy']:.5g} "
                  f"({af['n_fst']:,} autosomal variants before AF filtering, "
                  "uncorrected for sampling)")
    n_check = q.get("n_from_se", {})
    if "n_low" in n_check:
        label = "WARNING: " if n_check["warned"] else ""
        print(f"{label}Constant N: {n_check['n_low']:,} of {n_check['n_testable']:,} "
              f"variants ({n_check['fraction_low']:.1%}) below "
              f"{n_check['low_ratio']:.0%} relative precision from GWAS SE and EAF")
    sd = q.get("sd_consistency")
    if sd:
        print(f"SD check: {sd['n_input']} -> {sd['n_kept']} variants "
              f"({sd['n_drop_sd_inconsistent']} inconsistent, "
              f"{sd['n_drop_nonfinite_or_mono']} untestable)")
    _print_ld_qc(q)
    qc_out_record = q.get("qc_out")
    if qc_out_record:
        counts = qc_out_record["counts"]
        n_kept = counts.get("kept", 0)
        n_rows = qc_out_record["n_rows"]
        print(f"wrote per-variant QC status for {n_rows} input rows "
              f"({n_kept} kept, {n_rows - n_kept} dropped) to "
              f"{qc_out_record['path']}")
    imputation = q.get("impute_missing")
    if imputation:
        line = (f"imputed {imputation['n_imputed']} of "
                f"{imputation['n_candidates']} reference variants without a "
                "usable statistic")
        if imputation["n_imputed"]:
            line += f" (mean imp_r2 {imputation['imp_r2_mean']:.3f})"
        print(line + f"; ridge {imputation['ridge']:.4g}, "
              f"min imp_r2 {imputation['min_imp_r2']:g}")
        if args.imputed_out is not None:
            res.write_imputed(args.imputed_out)
            print(f"wrote {imputation['n_imputed']} imputed variants to "
                  f"{args.imputed_out}")
    rescale = q.get("n_eff_rescale")
    if rescale is not None:
        message = _n_eff_rescale_message(rescale)
        if message is not None:
            print(f"WARNING: {message}")
    n_line = _n_eff_report_line(q.get("n_eff"))
    if n_line:
        print(n_line)
    n_policy = q.get("n_eff_policy", {})
    if n_policy.get("n_blocks_varying", 0):
        print(f"  sampler N: per-variant values retained "
              f"(N varies within {n_policy['n_blocks_varying']} blocks; "
              "coordinate approximation)")
    if q.get("insample_ld_warning"):
        w = q["insample_ld_warning"]
        print(f"WARNING: in-sample LD uses n_ref={w['n_ref']} with "
              f"block_size={w['block_size']}; pass --ld-prefix for a larger "
              "or ancestry-matched panel")
    if log.get("n_final") is not None:
        print(f"Final fit: {log['n_final']:,} variants")
    if res.inference is not None:
        i = res.inference
        # Case/control effective N puts h2 on the observed scale of a balanced
        # sample; say so, since a bare value invites liability-scale comparison.
        # It comes from --n-cases/--n-controls or from per-variant case and
        # control count columns.
        n_report = (res.qc_log or {}).get("n_eff")
        n_columns = ((n_report.get("file_columns") or {})
                     if isinstance(n_report, dict) else {})
        case_control_n = (args.n_cases is not None
                          or ("n_cases" in n_columns and "n_controls" in n_columns))
        h2_scale = (" (observed scale, balanced case/control)"
                    if case_control_n else "")
        print(f"inferred h2={i['h2_est']:.3f} {tuple(round(x, 3) for x in i['h2_ci'])}"
              f"{h2_scale}"
              f"  p={i['p_est']:.4f} {tuple(round(x, 4) for x in i['p_ci'])}"
              "  signed cross-draw diagnostic r2="
              f"{_r2_diagnostic_summary(i)}")
        fixed = i.get("fixed_score_r2")
        if fixed and fixed["median"] is not None:
            lo, hi = fixed["ci"]
            print(f"  model-implied fixed-score r2={fixed['median']:.3f} "
                  f"(95% interval {lo:.3f} to {hi:.3f}, {fixed['n_draws']} draws, "
                  f"{fixed['status']})")
        elif fixed:
            print(f"  model-implied fixed-score r2 unavailable ({fixed['status']})")
        print(_chain_filter_line(i))
        # The intervals just printed pool the retained chains, so print the
        # mixing diagnostic beside them -- and say when it is unavailable
        # rather than letting its absence read as agreement.
        rh = i.get("rhat")
        if rh is None:
            print("  chain split-Rhat (conditional on retained subset): "
                  "unavailable (needs >=2 retained chains and >=4 "
                  "post-burn-in draws)")
        else:
            status = rh.get("status") or {}
            values = {}
            for name in ("h2", "p"):
                if status.get(name) == "infinite_disagreement":
                    values[name] = float("inf")
                elif status.get(name) == "no_within_path_scale":
                    values[name] = float("nan")
                else:
                    raw = rh.get(name)
                    values[name] = (float(raw) if raw is not None
                                    else float("nan"))
            print("  chain split-Rhat (conditional on retained subset): "
                  f"h2={values['h2']:.3f} p={values['p']:.3f} "
                  f"({rh['n_chains']} chains, half={rh['half_length']})")
            mix = i.get("mixing")
            if mix and mix.get("h2") and mix.get("p"):
                def _fmt_mix(name):
                    row = mix[name]
                    rhat = row.get("rhat")
                    bulk = row.get("ess_bulk")
                    tail = row.get("ess_tail")
                    mcse = row.get("mcse_mean")
                    sd = row.get("sd")
                    rhat_s = "NA" if rhat is None else f"{float(rhat):.3f}"
                    bulk_s = "NA" if bulk is None else f"{float(bulk):.0f}"
                    tail_s = "NA" if tail is None else f"{float(tail):.0f}"
                    if mcse is None or sd in (None, 0):
                        rel = "NA"
                    else:
                        rel = f"{float(mcse) / float(sd):.3f}"
                    return f"{name} Rhat={rhat_s} ESS={bulk_s}/{tail_s} MCSErel={rel}"
                print("  rank/folded mixing (conditional on retained subset): "
                      f"{_fmt_mix('h2')}; {_fmt_mix('p')}")
            schedule = i.get("sampling") or {}
            if schedule.get("stopped_early"):
                print("  sampling stopped early: "
                      f"{schedule.get('num_iter_used')}/"
                      f"{schedule.get('num_iter_requested')} retained sweeps "
                      f"({schedule.get('stop_reason')})")
    _print_auto_diagnostics(q)
    conv = q.get("convergence")
    if conv:
        for row in conv.get("warnings", []):
            severity = "CRITICAL" if row["critical"] else "WARNING"
            print(f"  {severity}: {row['message']}")
        note = ("" if conv.get("at_genome_scale", True) else
                " (fitted panel below the genome-scale floor)")
        print(f"  convergence assessment: {conv.get('status', 'ok')}{note}")
    if res.enrichment:
        sds = res.enrichment_sd or {}
        top = sorted(res.enrichment.items(), key=lambda kv: -abs(kv[1]))[:8]
        print("annotation coefficients (link scale, per annotation SD): "
              + ", ".join(f"{nm}={c:+.2f}±{sds[nm]:.2f}" if nm in sds
                          else f"{nm}={c:+.2f}" for nm, c in top))
        print("  fitted-prior associations; SDs are not calibrated confidence "
              "intervals or multiplicity-adjusted evidence")
    if method == "funct":
        fd = res.qc_log.get("funct", {}).get("diagnostics", {}) or {}
        if "sum_pip" in fd:
            print(f"funct inclusion mass: sum(PIP)={fd['sum_pip']:.3g}, "
                  f"mean(PIP)={fd['mean_pip']:.4g}; "
                  f"collapse suspected={fd['collapse_suspected']}. "
                  "PIPs are not calibrated for discovery.")
            priors = fd.get("final_sampling_prior") or []
            information = [p["mean_n_slab"] for p in priors if p is not None]
            if information:
                print("  final sampling prior, mean n*slab per chain: "
                      + ", ".join(f"{x:.3g}" for x in information))
        if not res.funct_rhat:
            print("  convergence not assessed across chains (single-chain fit)")
    if res.funct_rhat:
        r = res.funct_rhat
        print(f"funct split-Rhat: rhat>1.05 for {r['frac_gt_1.05']:.1%} of "
              f"{r['n_valid']} valid variants; {r['n_degenerate']} degenerate")
    if args.no_score:
        if res.qc_log.get("weight_scaling"):
            print("fit only: no target scores were computed; the weights carry "
                  "LD-reference AF with HWE SD (SD_SOURCE=hwe), which --weights "
                  "scores frozen by default")
        else:
            print("fit only: no target scores or AF/SD were computed; "
                  "apply saved weights with --scaling target")
    else:
        print(f"wrote {len(res.scores)} PRS to {args.out}")

    if args.diagnostics_out:
        _write_diagnostics(args.diagnostics_out, res, args, argv)
        print(f"wrote run diagnostics to {args.diagnostics_out}")

    if args.fail_on != "none":
        # Opt-in refusal. The verdict was recorded and printed above; this
        # only turns it into an exit code a script can gate on. Outputs are
        # written first on purpose: like SMARTpred's quarantine, the artifacts
        # stay available for the sensitivity reruns the verdict asks for.
        status = ((res.qc_log or {}).get("convergence") or {}).get("status")
        tier = _VERDICT_TIERS.get(status)
        if tier is None:
            print(f"--fail-on {args.fail_on}: no convergence verdict was "
                  "recorded, so the gate cannot pass; outputs above were "
                  "written, exiting 1")
            return 1
        if tier >= _VERDICT_TIERS[args.fail_on]:
            print(f"--fail-on {args.fail_on}: convergence assessment is "
                  f"'{status}'; outputs above were written, exiting 1")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
