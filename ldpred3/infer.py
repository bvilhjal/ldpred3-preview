"""Multi-chain LDpred3-auto inference (Privé et al., 2023).

On the standardized scale, retained chains estimate ``h2=beta.T R beta`` and
causal fraction ``p``. The explicit legacy update retains pooled medians;
``ldpred2-mle`` and independent Gibbs both use pooled means, while the
default independent update additionally Rao-Blackwellizes p.
The cross-draw ``r2`` diagnostic remains the median of ``b1.T R b2`` for draws from different
chains; it is signed and never clipped. Independent Gibbs also summarizes
the fixed fitted score's squared correlation under the model and working LD.
MLE paths are not posterior draws.

Chains start from log-spaced p values with independent ``SeedSequence``
children. Chain QC first rejects chains whose effects are non-finite or whose
block quadratic form ``beta_b.T R_b beta_b`` is materially negative, then
applies LDpred2-auto's relative range filter to ``range(|R @ beta|)``, an
allele-invariant version of its signed range. Block input
streams dense, low-rank, D8, or LR8 LD without materializing genome-wide dense
matrices; saved effect draws for the cross-draw r2 diagnostic are spilled to temporary files.
See ``docs/inference.md`` for the equations.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from functools import wraps
import math
import numbers
import os
import tempfile
import threading
import warnings

from .warning_markers import (
    DO_NOT_INTERPRET, DOUBTFUL_AGREEMENT, PROVISIONAL,
    RHAT_UNDEFINED, NO_BETWEEN_CHAIN,
)

import numpy as np

from ._kernels import (
    _LOCKSTEP_SLOTS, _prepare_d8_spans,
    _LR8_DEQUANTISE_MAX_TOTAL_BYTES,
    _active_nogil_dispatcher,
    _gibbs_blocks_stream_sample,
    _gibbs_blocks_stream_sample_group,
    _lockstep_eligible,
    _report_underdispersion,
    _underdispersion_reported,
    _gibbs_one_sweep_jit,
    _gibbs_one_sweep_lowrank_jit,
    _gibbs_kernel_sample_jit,
    _degenerate_conditional_error,
    _as_slab_weights,
    _flat_loghet,
    _ALPHA_MLE_LO,
    _ALPHA_MLE_HI,
)
from ._numba import HAVE_NUMBA
from ._auto_updates import (
    DEFAULT_AUTO_UPDATE, _MLE_ALPHA_BURN_IN, _rao_blackwell_p_interval, _rao_blackwell_p_path,
)
from ._common import (
    _as_n_vector, _block_indexer, _check_h2_p, _finite_control, _fixed_maf_alpha,
    _integer_at_least, _validate_beta_hat, _validate_boolean_controls,
    _validate_blocks, _validate_h2_bounds, _validate_ld_shape,
    _prep_corr, _prep_blocks,
    validate_block_fitted_effects,
)
from .diagnostics import (_chain_summary, _effect_geometry, _ld_psd_status, _warn_indefinite_gibbs_ld,
                          _rhat_status, basic_split_rhat, deterministic_chain_seeds, scalar_mixing,
                          stop_targets_met)
from .methods import DEFAULT_AUTO_BURN_IN, DEFAULT_AUTO_NUM_ITER, DEFAULT_STOP_MIN_RETAINED
from .ld_repr import LowRankLD, ld_matmul

__all__ = ["InferResult", "ldpred3_auto_infer", "assess_convergence",
           "CONVERGENCE_THRESHOLDS"]


_R2_SUMMARY = {
    "estimand": "signed_cross_draw_ld_product",
    "point_summary": "median",
    "interval_kind": "cross_draw_quantiles",
    "interval_probability": 0.95,
    "predictive_accuracy_calibration": "not_established",
}


@dataclass
class InferResult:
    """Pooled multi-chain estimates, nominal 95% within-model intervals and diagnostics.

    Field contracts: docs/api.md Table 3. ``r2_est``/``r2_ci`` summarize signed
    cross-draw LD products, not calibrated accuracy. ``fixed_score_r2``
    uses the posterior effect draws and holds the fitted score weights fixed.
    New fields are appended, keeping the positional order of earlier releases.
    """

    beta_est: np.ndarray            # posterior-mean effects (kept-chain average)
    h2_est: float                   # heritability, method-specific path summary
    h2_ci: tuple                    # (2.5%, 97.5%)
    p_est: float                    # polygenicity, method-specific path summary
    p_ci: tuple
    r2_est: float                   # signed cross-draw LD-product median
    r2_ci: tuple
    n_chains: int
    n_chains_kept: int
    rhat: dict = None               # basic split-Rhat over retained chains
    h2_paths: list = None           # per started chain, burn-in included
    p_paths: list = None
    kept: list = None
    burn_in: int = 0
    p_init: list = None
    r2_trace: dict = None
    chain_r2: object = None
    chain_filter: dict = None
    alpha: dict = None              # None unless estimate_alpha
    alpha_paths: list = None        # every started chain, every sweep
    auto_update: dict = None
    p_rao_blackwell_paths: list = None
    mixing: dict = None
    sampling: dict = None
    mixing_all: dict = None
    ld_validity: dict = None
    effect_draws: np.ndarray | _DiskBackedDraws = None
    draws: dict = None
    block_variances: np.ndarray = None  # pooled-mean beta_b' R_b beta_b per block
    r2_summary: dict = None
    fixed_score_r2: dict = None     # within-model squared correlation of beta_est's score
    finite_reference: dict = None  # LD panel size and GWAS/reference N ratios (original N)
    finite_ld: dict = None         # finite-reference LD adjustment record

    def __repr__(self):
        def ci(lo, hi):
            return f"({lo:.3g}, {hi:.3g})"
        rh = ""
        if self.rhat is not None:
            rh = (f", rhat[h2={self.rhat['h2']:.3f}, "
                  f"p={self.rhat['p']:.3f}]")
        if self.mixing is not None:
            def _ess(name):
                value = self.mixing.get(name, {}).get("ess_bulk")
                return "NA" if value is None or not np.isfinite(value) else f"{value:.0f}"
            rh += f", ess[h2={_ess('h2')}, p={_ess('p')}]"
        return (f"InferResult(h2={self.h2_est:.3f} {ci(*self.h2_ci)}, "
                f"p={self.p_est:.4g} {ci(*self.p_ci)}, "
                f"r2_cross_draw={self.r2_est:.3f} {ci(*self.r2_ci)}, "
                f"chains_kept={self.n_chains_kept}/{self.n_chains}{rh})")


#: Shared with ``smartpred._runner_convergence._CONVERGENCE_THRESHOLDS``.
#: Levels and how to read them: docs/inference.md Table 7.
CONVERGENCE_THRESHOLDS = {
    "rhat_warn": 1.50,
    "rhat_critical": 3.00,
    "minimum_chains_kept": 2,
    "minimum_variants_for_quarantine": 10_000,
    "max_rhat": 1.01,
    "min_ess_bulk_per_chain": 100,
    "min_ess_tail_per_chain": 100,
    "max_rel_mcse": 0.10,
    "finite_reference_ratio_warn": 5.0,
}


def _assess_mixing(mixing, thresholds):
    """Modern R-hat/ESS/MCSE checks per traced parameter (docs/inference.md Table 7)."""
    if not isinstance(mixing, Mapping):
        return {"status": "unavailable", "issues": ["modern mixing diagnostics unavailable"]}
    count = mixing.get("n_chains")
    if (isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer)) or count < 2):
        return {"status": "unavailable", "issues": ["fewer than two diagnostic chains"]}
    v_record = mixing.get("v") or {}
    moments = v_record.get("moment_status") or {}
    shape = moments.get("prior_shape") if isinstance(moments, Mapping) else None
    log_v_required = (
        isinstance(shape, numbers.Real) and not isinstance(shape, (bool, np.bool_))
        and 0.0 < shape <= 2.0
        and moments.get("under") == "stated_independent_gibbs_model"
        and moments.get("mean") == ("finite" if shape > 1.0 else "infinite")
        and moments.get("variance") == ("infinite" if shape > 1.0 else "undefined")
        and v_record.get("mcse_scale") == "log_v")
    issues = []
    names = ["h2", "p", *(key for key in ("v", "k", "alpha") if key in mixing)]
    if log_v_required or "log_v" in mixing:
        names.append("log_v")
    for name in names:
        record = mixing.get(name) or {}
        checks = {
            "rhat": (thresholds["max_rhat"], False),
            "ess_bulk": (thresholds["min_ess_bulk_per_chain"] * count, True),
            "ess_tail": (thresholds["min_ess_tail_per_chain"] * count, True),
        }
        failed = []
        for metric, (limit, minimum) in checks.items():
            value = record.get(metric)
            if (not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_))
                    or not math.isfinite(value) or value <= 0):
                failed.append(f"{metric} unavailable or degenerate")
            elif (value < limit if minimum else value > limit):
                failed.append(f"{metric}={value:.3g} {'<' if minimum else '>'} {limit:g}")
        if name != "v" or not log_v_required:
            mcse, sd = record.get("mcse_mean"), record.get("sd")
            if (any(not isinstance(x, numbers.Real) or isinstance(x, (bool, np.bool_))
                    or not math.isfinite(x) for x in (mcse, sd))
                    or mcse < 0 or sd <= 0):
                failed.append("relative MCSE unavailable or degenerate")
            elif mcse / sd > thresholds["max_rel_mcse"]:
                failed.append(f"relative MCSE={mcse / sd:.3g} > {thresholds['max_rel_mcse']:g}")
        if failed:
            issues.append(f"{name}: " + ", ".join(failed))
    return {"status": "failed" if issues else "passed", "issues": issues}


def _infer_field(infer, name):
    """Read ``name`` off an infer result object or a mapping, either way."""
    value = getattr(infer, name, None)
    if value is None and isinstance(infer, Mapping):
        value = infer.get(name)
    return value


def assess_convergence(infer, n_variants=None, *, thresholds=None):
    """Assess modern mixing diagnostics and severe basic split-Rhat disagreement.

    ``infer`` is an :class:`InferResult` or a mapping with ``rhat``,
    ``n_chains``, ``n_chains_kept`` and optionally ``mixing``, ``mixing_all``,
    ``ld_validity``, ``finite_reference`` and ``auto_update``. ``n_variants`` is the fitted panel
    size; ``thresholds`` overrides :data:`CONVERGENCE_THRESHOLDS` entries.

    Returns a dict with ``status`` (``"ok"``, ``"warning"`` or ``"critical"``),
    ``critical``, ``at_genome_scale``, ``warnings`` (``{"message",
    "critical"}`` rows, most severe first), ``rhat``, ``mixing_status``,
    ``all_chains_mixing_status``, ``ld_status`` and ``thresholds``.
    Policy: docs/inference.md Table 7.
    """
    t = dict(CONVERGENCE_THRESHOLDS)
    if thresholds is not None:
        unknown = sorted(set(thresholds) - set(t))
        if unknown:
            raise ValueError(
                "unsupported convergence threshold(s): " + ", ".join(unknown))
        t.update(thresholds)
    for key in ("max_rhat", "min_ess_bulk_per_chain", "min_ess_tail_per_chain",
                "max_rel_mcse", "finite_reference_ratio_warn"):
        t[key] = _finite_control(key, t[key], lower=1.0 if key == "max_rhat" else 0.0)
    warn, stop = t["rhat_warn"], t["rhat_critical"]
    floor = t["minimum_chains_kept"]
    at_scale = (n_variants is None
                or int(n_variants) >= t["minimum_variants_for_quarantine"])
    lead = (f"{DO_NOT_INTERPRET.capitalize()} this fit: " if at_scale
            else "Convergence is doubtful: ")
    tail = ("" if at_scale else
            " This is advisory below the genome-scale panel-size floor.")

    rows = []
    rhat = _infer_field(infer, "rhat") or {}
    n_chains = _infer_field(infer, "n_chains")
    kept = _integer_at_least("n_chains_kept", _infer_field(infer, "n_chains_kept"), 0)
    if kept < floor:
        reason = (f"There is {NO_BETWEEN_CHAIN} variance and split-R-hat is undefined"
                  if kept < 2 else f"The required minimum is {floor}")
        rows.append({
            "critical": at_scale,
            "message": (f"{lead}only {kept} of {n_chains} chains were retained. "
                        f"{reason}.{tail}"),
        })

    degenerate = rhat.get("degenerate") or {}
    statuses = rhat.get("status") or {}
    diagnostic_expected = kept >= floor
    values = {}
    no_scale = []
    for name in ("h2", "p"):
        raw = rhat.get(name)
        if raw is None and statuses.get(name) == "infinite_disagreement":
            # Strict JSON maps +inf to None; the per-field status is the
            # only record distinguishing maximal disagreement from no scale.
            raw = math.inf
        numeric = (isinstance(raw, numbers.Real)
                   and not isinstance(raw, bool))
        value = float(raw) if numeric else None
        if value is not None and (math.isfinite(value) or value == math.inf):
            # +inf is the defined result when constant split paths sit at
            # different levels: zero within-path variance and nonzero
            # between-path variance. It is maximal disagreement, not missing.
            values[name] = value
        elif bool(degenerate.get(name)) or diagnostic_expected:
            # A NaN degenerate result means there is no usable within-path
            # scale. A missing/non-finite result despite enough retained chains
            # is equally unable to support a between-chain agreement claim.
            no_scale.append(name)

    if no_scale:
        names = " and ".join(
            {"h2": "heritability", "p": "polygenicity"}[name]
            for name in no_scale)
        all_degenerate = all(bool(degenerate.get(name)) for name in no_scale)
        reason = (
            "a degenerate constant path provides no usable within-path scale"
            if all_degenerate else
            "no finite diagnostic with a usable within-path scale was returned")
        rows.append({
            "critical": at_scale,
            "message": (
                f"{lead}split-{RHAT_UNDEFINED.replace('r-hat', 'R-hat')} for the retained {names} "
                f"paths because {reason}. This supplies {NO_BETWEEN_CHAIN} agreement "
                f"evidence.{tail}"),
        })
    if values:
        worst_name, worst = max(values.items(), key=lambda item: item[1])
        label = {"h2": "heritability", "p": "polygenicity"}[worst_name]
        detail = ", ".join(
            f"R-hat({name})={'∞' if value == math.inf else f'{value:.3f}'}"
            for name, value in sorted(values.items()))
        if worst > stop:
            threshold_reading = (
                f"above {stop:g} the pooled estimates and intervals should "
                "not be interpreted" if at_scale else
                f"above the {stop:g} numerical stop threshold")
            rows.append({
                "critical": at_scale,
                "message": (
                    f"{lead}the retained chains disagree on the {label} "
                    f"({detail}; {threshold_reading}). Split-R-hat does not "
                    f"identify the cause or the direction of interval error.{tail}"),
            })
        elif worst > warn:
            rows.append({
                "critical": False,
                "message": (
                    f"The retained chains show {DOUBTFUL_AGREEMENT} on the "
                    f"{label} ({detail}; above {warn:g} the pooled estimate "
                    f"and interval are {PROVISIONAL}). Split-R-hat does not "
                    f"identify the cause.{tail}"),
            })
    if rows:
        rows[0]["message"] += (
            " Inspect the paths, GWAS/LD inputs and sensitivity to sampling "
            "settings and model assumptions.")
    retained_mixing = _assess_mixing(_infer_field(infer, "mixing"), t)
    all_mixing = _infer_field(infer, "mixing_all")
    all_assessment = _assess_mixing(all_mixing, t) if all_mixing is not None else None
    for label, assessment in (("Retained chains", retained_mixing),
                              ("All finite chains before range filtering", all_assessment)):
        if label.startswith("All") and assessment == retained_mixing:
            continue  # the same failures need only one warning
        if assessment is not None and assessment["status"] != "passed":
            rows.append({"critical": False, "message": (
                f"{label}: convergence is not established ("
                + "; ".join(assessment["issues"]) + "). Inspect traces and "
                "extend sampling or investigate starting-value and model sensitivity.")})
    ld_validity = _infer_field(infer, "ld_validity") or {}
    reference = _infer_field(infer, "finite_reference")
    if reference and reference["max_ratio"] >= t["finite_reference_ratio_warn"]:
        rows.append({"critical": False, "message": (
            "Finite-reference LD: the largest GWAS effective sample size "
            f"is {reference['max_ratio']:.3g} times the LD panel size "
            f"(n_ref={reference['n_ref']}). Inference conditions on this LD. "
            "Reference sampling error can bias architecture estimates and reduce "
            "interval coverage even when chains mix. Check sensitivity to a "
            "larger matched LD panel.")})
    update = _infer_field(infer, "auto_update") or {}
    if (update.get("n_eff_policy") or {}).get("n_blocks_varying", 0):
        rows.append({"critical": False, "message": (
            "Per-variant sample sizes were retained. With unequal N on correlated "
            "variants, the coordinate updates are an approximation, not exact "
            "joint posterior conditionals. Sample-overlap covariance is not "
            "modelled; passing mixing diagnostics does not validate the intervals.")})
    if update.get("method") == "independent-gibbs":
        ld_status = ld_validity.get("status", "unverified")
        if ld_status == "indefinite":
            rows.insert(0, {"critical": True, "message": (
                "Working LD is indefinite: the independent-Gibbs joint posterior "
                "is not valid with its unbounded slab-variance prior, even when "
                f"mixing diagnostics pass. {DO_NOT_INTERPRET.capitalize()} these estimates or "
                "intervals as posterior inference; rebuild or explicitly regularize "
                "the LD. No repair was applied to this fit.")})
        elif ld_status != "psd":
            rows.append({"critical": False, "message": (
                "Working LD positive semidefiniteness is unverified. The bounded "
                "audit leaves large/excess blocks and numerically unresolved "
                "eigenvalues unverified; passing mixing diagnostics does not "
                "establish posterior validity. Inspect ld_validity and the "
                "LD construction before interpreting posterior intervals.")})
        support_status = (ld_validity.get("summary_support") or {}).get("status")
        if support_status == "violated":
            rows.append({"critical": False, "message": (
                "Summary statistics lie outside the supported subspace of a "
                "singular LD block, so independent Gibbs has no proper posterior "
                "there. Treat its intervals as "
                "not interpretable; see ld_validity.summary_support.")})
        elif support_status == "unverified":
            rows.append({"critical": False, "message": (
                "Summary-statistic support compatibility is unverified for some LD "
                "blocks. PSD alone does not establish a proper posterior for a "
                "singular reference; inspect ld_validity.summary_support.")})
    critical = any(row["critical"] for row in rows)
    return {
        "status": "critical" if critical else "warning" if rows else "ok",
        "critical": critical,
        "at_genome_scale": at_scale,
        "warnings": rows,
        "rhat": values,
        "thresholds": t,
        "mixing_status": retained_mixing["status"],
        "all_chains_mixing_status": (all_assessment["status"] if all_assessment else "unavailable"),
        "ld_status": ld_validity.get("status", "unverified"),
        "finite_reference": reference,
    }


def _post_burn_in(path, burn_in):
    """Sampling draws from a path that may include burn-in.

    Full infer traces are ``burn_in + num_iter`` long; a diverged chain's
    length-1 NaN placeholder is returned as-is.
    """
    path = np.asarray(path, dtype=float)
    burn_in = int(burn_in)
    if path.size > burn_in > 0:
        return path[burn_in:]
    return path


_MIXING_FLOAT_FIELDS = ("rhat", "rhat_rank", "rhat_folded", "ess_bulk",
                        "ess_tail", "ess_mean", "mcse_mean", "sd")


def _mixing_report(mixing):
    """:class:`ScalarMixing` as the InferResult/JSON mapping, one row per quantity."""
    report = {
        "method": "vehtari2021_rank_folded_split",
        "n_chains": int(mixing.n_chains),
        "n_draws": int(mixing.n_draws),
        "half_length": int(mixing.half_length),
    }
    for name in mixing.rhat:
        row = {field: float(getattr(mixing, field)[name])
               for field in _MIXING_FLOAT_FIELDS}
        row.update(degenerate=bool(mixing.degenerate[name]),
                   status=mixing.status[name])
        report[name] = row
    return report


def _stack_retained_paths(paths, keep, burn_in, n):
    """Finite ``(n_keep, n)`` suffix or ``None`` if any retained path is bad."""
    stacked = np.array(
        [_post_burn_in(paths[c], burn_in)[-n:] for c in keep], dtype=float)
    if stacked.shape != (len(keep), n) or not np.all(np.isfinite(stacked)):
        return None
    return stacked


def _retained_h2_p(h2_paths, p_paths, keep, burn_in):
    """Common even-length finite h2/p suffixes, as ``(n, h2, p)``, or ``None``.

    Undefined -- fewer than two retained chains, fewer than four post-burn-in
    draws after making the length even, or a non-finite path -- gives ``None``.
    Split diagnostics need an equal, even number of draws per chain, so paths
    are trimmed from the *front*, dropping the sweeps closest to burn-in.
    """
    if len(keep) < 2:
        return None
    try:
        n = min(min(_post_burn_in(h2_paths[c], burn_in).size for c in keep),
                min(_post_burn_in(p_paths[c], burn_in).size for c in keep))
    except (IndexError, KeyError, TypeError):
        return None
    n -= n % 2
    if n < 4:
        return None
    h2 = _stack_retained_paths(h2_paths, keep, burn_in, n)
    p = _stack_retained_paths(p_paths, keep, burn_in, n)
    if h2 is None or p is None:
        return None
    return n, h2, p


def _chain_mixing(h2_paths, p_paths, keep, burn_in=0, extra=None,
                  variance_prior_shape=None):
    """Rank/folded split-Rhat, ESS and MCSE on retained scalar paths.

    ``p_paths`` is the method-specific p summary used by ``_chain_rhat``.
    Extra named path lists (slab variance, causal count, alpha) are included
    when every retained chain supplies a finite suffix of the common length.
    ``variance_prior_shape`` is supplied only for independent Gibbs. Positive
    posterior mass at K=0 retains the inverse-gamma prior's moment limits,
    even when that state was not visited. Shape <= 2 therefore uses log(v)
    for precision and marks raw-v variance-based diagnostics unavailable.
    Returns ``None`` when h2 or p cannot form the diagnostic.
    """
    keep = list(keep)
    retained = _retained_h2_p(h2_paths, p_paths, keep, burn_in)
    if retained is None:
        return None
    n, h2, p = retained
    traces = {"h2": h2, "p": p}
    for name, paths in (extra or {}).items():
        if paths is None:
            continue
        try:
            stacked = _stack_retained_paths(paths, keep, burn_in, n)
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if stacked is not None:
            traces[name] = stacked
    shape = variance_prior_shape
    if shape is not None:
        shape = _finite_control("variance_prior_shape", shape, lower=0.0)
        if shape == 0.0:
            raise ValueError("variance_prior_shape must be positive")
    use_log_v = shape is not None and shape <= 2.0 and "v" in traces
    if use_log_v:
        if np.any(traces["v"] <= 0.0):
            return None
        traces["log_v"] = np.log(traces["v"])
    try:
        mixing = scalar_mixing(traces)
    except (ValueError, FloatingPointError):
        return None
    report = _mixing_report(mixing)
    if shape is not None and "v" in report:
        report["v"]["moment_status"] = {
            "under": "stated_independent_gibbs_model", "prior_shape": shape,
            "mean": "finite" if shape > 1.0 else "infinite",
            "variance": ("finite" if shape > 2.0 else
                         "infinite" if shape > 1.0 else "undefined"),
        }
        report["v"]["mcse_scale"] = "log_v" if use_log_v else "v"
        if use_log_v:
            for field in ("sd", "ess_mean", "mcse_mean"):
                report["v"][field] = float("nan")
            report["log_v"]["transformation"] = "log(v)"
    return report


def _chain_rhat(h2_paths, p_paths, keep, burn_in=0):
    """Basic split-Rhat across retained h2 and chosen p-summary paths.

    The caller supplies sampled p for legacy/MLE and the conditional-mean path
    for independent Gibbs. ``None`` when :func:`_retained_h2_p` cannot form
    the diagnostic.
    """
    retained = _retained_h2_p(h2_paths, p_paths, list(keep), burn_in)
    if retained is None:
        return None
    _n, h2, p = retained
    try:
        res = basic_split_rhat({"h2": h2, "p": p})
    except (ValueError, FloatingPointError):
        return None
    values = {name: float(res.rhat[name]) for name in ("h2", "p")}
    return {**values,
            "n_chains": int(res.n_chains), "half_length": int(res.half_length),
            "degenerate": dict(res.degenerate),
            # RunReport's strict-JSON conversion maps NaN and infinity to
            # null. Preserve whether null meant an exactly constant no-scale
            # trace or constant chains parked at different values.
            "status": {name: _rhat_status(float(value))
                       for name, value in values.items()}}


_LD_MATMUL_PREPARE_MAX_BYTES = 64 << 20
_LD_MATMUL_CHUNK_BYTES = 32 << 20


def _prepare_ld_matmul(R, dtype, *,
                       max_bytes=_LD_MATMUL_PREPARE_MAX_BYTES):
    """Prepare one compact block once for repeated sample-row products.

    Modest D8 blocks and LR8 factors are widened once for speed. Larger
    payloads stay compact; the row product widens bounded column chunks.
    Float factors already in the sample dtype need no widening.
    """
    if isinstance(R, LowRankLD):
        if (R.U.dtype != np.dtype(dtype)
                and int(R.U.size) * np.dtype(dtype).itemsize > int(max_bytes)):
            return 3, R, R.residual_diag.astype(dtype, copy=False)
        factor_scale = np.dtype(dtype).type(R.scale)
        Uf = R.U.astype(dtype, copy=False)
        if R.scale != 1.0:
            # An LR8 cast already owns its float buffer; scale it in place rather
            # than allocating both a cast and a second multiplication result.
            Uf *= factor_scale
        return 1, Uf, R.residual_diag.astype(dtype, copy=False)
    if R.dtype == np.int8:
        widened_bytes = int(R.size) * np.dtype(dtype).itemsize
        if widened_bytes > int(max_bytes):
            return 2, R, None
    A = R.astype(dtype, copy=False)
    if R.dtype == np.int8:
        # The int8 cast owns this buffer; scaling in place avoids a second
        # widened k x k copy.
        A *= np.dtype(dtype).type(1.0 / 127.0)
    return 0, A, None


def _d8_matmul_rows(R, S, max_bytes=_LD_MATMUL_CHUNK_BYTES):
    """Multiply rows by D8 while widening at most ``max_bytes`` at a time."""
    rows, k = S.shape[0], R.shape[1]
    itemsize = S.dtype.itemsize
    step = max(1, min(k, int(max_bytes) // max(1, (R.shape[0] + rows)
                                                    * itemsize)))
    out = np.empty((rows, k), dtype=S.dtype)
    scale = np.dtype(S.dtype).type(1.0 / 127.0)
    for start in range(0, k, step):
        stop = min(start + step, k)
        columns = np.asarray(R[:, start:stop], dtype=S.dtype)
        columns *= scale
        out[:, start:stop] = S @ columns
        del columns
    return out


def _ld_matmul_rows(R, S, prepared=None):
    """Multiply a small row batch ``S`` by one native LD block."""
    kind, A, residual = (_prepare_ld_matmul(R, S.dtype)
                         if prepared is None else prepared)
    if kind == 1:
        return (S @ A) @ A.T + S * residual
    if kind == 2:
        return _d8_matmul_rows(A, S)
    if kind == 3:
        return _lowrank_matmul_rows(A, S, residual)
    return S @ A


def _lowrank_matmul_rows(R, S, residual):
    """Multiply with one widened factor tile and its projection at a time.

    Each rank tile covers all variants, with a one-column minimum as in
    the D8 path. Rank tiles are added in order, independent of block workers.
    The output and reconstruction temporary follow the sample-row budget.
    """
    k, rank = R.U.shape
    step = max(1, min(rank, _LD_MATMUL_CHUNK_BYTES
                      // max(1, (k + S.shape[0]) * S.dtype.itemsize)))
    out = np.zeros_like(S)
    scale = S.dtype.type(R.scale)
    for start in range(0, rank, step):
        columns = np.asarray(R.U[:, start:start + step], dtype=S.dtype)
        if R.scale != 1.0:
            columns *= scale
        projection = S @ columns
        out += projection @ columns.T
        del columns, projection
    out += S * residual
    return out


#: Heap ceiling for the widened rows used by multi-chain fitted-effect QC.
#: In particular, a D8 block is never converted into a complete float64
#: matrix merely to calculate ``range(|R @ beta|)``.
_FITTED_RANGE_WORK_BYTES = 32 << 20


def _fitted_block_bytes(R, idx, n_chains, itemsize, max_bytes):
    """Upper estimate of one block's working set in the fitted-effect pass."""
    k = int(np.asarray(idx).size)
    width = (int(np.asarray(R.U).shape[1]) if isinstance(R, LowRankLD)
             else k)
    return (3 * n_chains * k + n_chains * width) * itemsize + min(
        int(max_bytes), k * width * itemsize)


def _fitted_effect_diagnostics(blocks, S, *,
                               max_bytes=_FITTED_RANGE_WORK_BYTES, ncores=1):
    """Return per-chain ``|R @ beta|`` ranges and per-block chain Gram matrices.

    The range is ``max(|R @ beta_c|) - min(|R @ beta_c|)`` over variants. Using
    absolute fitted marginal effects makes it allele-invariant: recoding a SNP
    flips the sign of its fitted coordinate but not its magnitude, so chain
    selection cannot depend on which allele is counted (the signed range can).

    ``S`` contains one fitted effect vector per row. Dense blocks are widened
    by bounded LD-row chunks; low-rank factors are projected and reconstructed
    by the same bound. Only the small ``chains x block_size`` fitted product is
    retained, so D8/LR8 stay compact during chain filtering. Gram diagonals
    validate individual chains; their selected submatrices validate the pooled
    mean without another pass over LD.

    ``ncores > 1`` computes blocks on a thread pool
    (:func:`ldpred3._block_pool.ordered_block_map`) and folds them in block
    order; min/max and per-block Gram slots are order-free, so the result is
    bit-identical to the serial pass.
    """
    # Completed chains already own their effect vectors. Accept those rows
    # directly, gathering only one LD block instead of duplicating chains x M.
    if isinstance(S, np.ndarray):
        if S.ndim != 2:
            raise ValueError("fitted effects must be a two-dimensional chain array")
        n_chains, _ = S.shape
        dtype = S.dtype
    else:
        S = tuple(np.asarray(row) for row in S)
        if (not S or any(row.ndim != 1 or row.shape != S[0].shape
                         for row in S)):
            raise ValueError("fitted effects must be a two-dimensional chain array")
        n_chains = len(S)
        dtype = np.result_type(*(row.dtype for row in S))
    max_bytes = int(max_bytes)
    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")
    minima = np.full(n_chains, np.inf)
    maxima = np.full(n_chains, -np.inf)
    block_grams = np.empty((len(blocks), n_chains, n_chains), dtype=float)
    itemsize = np.dtype(dtype).itemsize

    def block_summary(block):
        R, idx = block
        idx = np.asarray(idx)
        k = idx.size
        # Public inference validates contiguous, increasing blocks. Preserve a
        # general fallback for this private helper, but avoid copying the
        # chains x block effect matrix on the usual path.
        indexer = _block_indexer(idx)
        B = (S[:, indexer] if isinstance(S, np.ndarray) else
             np.asarray([row[indexer] for row in S]))
        fitted = np.empty((n_chains, k), dtype=dtype)
        if isinstance(R, LowRankLD):
            U = np.asarray(R.U)
            rank = U.shape[1]
            row_bytes = max(1, (rank + n_chains) * itemsize)
            step = max(1, min(k, max_bytes // row_bytes))
            projection = np.zeros((n_chains, rank), dtype=dtype)
            scale = np.dtype(dtype).type(R.scale)

            def scaled_rows(start, stop):
                rows = np.asarray(U[start:stop], dtype=dtype)
                if R.scale != 1.0:
                    if np.shares_memory(rows, U):
                        rows = rows.copy()
                    rows *= scale
                return rows

            for start in range(0, k, step):
                stop = min(start + step, k)
                projection += B[:, start:stop] @ scaled_rows(start, stop)
            for start in range(0, k, step):
                stop = min(start + step, k)
                fitted[:, start:stop] = projection @ scaled_rows(start, stop).T
                fitted[:, start:stop] += (
                    B[:, start:stop]
                    * np.asarray(R.residual_diag[start:stop], dtype=dtype))
        else:
            arr = np.asarray(R)
            row_bytes = max(1, (k + n_chains) * itemsize)
            step = max(1, min(k, max_bytes // row_bytes))
            scale = np.dtype(dtype).type(
                1.0 / 127.0 if arr.dtype == np.int8 else 1.0)
            for start in range(0, k, step):
                stop = min(start + step, k)
                rows = np.asarray(arr[start:stop], dtype=dtype)
                if arr.dtype == np.int8:
                    # The cast owns ``rows``; scale without a second widened
                    # chunk, then form these output columns using LD symmetry.
                    rows *= scale
                fitted[:, start:stop] = B @ rows.T

        # Range of the absolute fitted marginal effects: recoding a SNP flips
        # the sign of its fitted coordinate, not its magnitude, so this range
        # is allele-invariant (the signed range is not). The Gram stays signed.
        abs_fitted = np.abs(fitted)
        return (np.min(abs_fitted, axis=1), np.max(abs_fitted, axis=1),
                B @ fitted.T)

    extremes = [minima, maxima]

    def fold(block_no, summary):
        low, high, gram = summary
        extremes[0] = np.minimum(extremes[0], low)
        extremes[1] = np.maximum(extremes[1], high)
        block_grams[block_no] = gram

    from ._block_pool import block_pool_workers, ordered_block_map
    ordered_block_map(
        block_summary, blocks, fold,
        workers=block_pool_workers(ncores, len(blocks)),
        cost=lambda block: _fitted_block_bytes(
            block[0], block[1], n_chains, itemsize, max_bytes))
    minima, maxima = extremes
    return maxima - minima, block_grams


def _mean_selected_effects(betas, keep, *, max_bytes=1 << 20):
    """Pool completed chains in bounded column tiles, in the original order."""
    m = betas[0].size
    dtype = np.result_type(*(betas[int(c)].dtype for c in keep))
    step = max(2, int(max_bytes) // (len(keep) * np.dtype(dtype).itemsize))
    result = np.empty(m, dtype=dtype)
    for start in range(0, m, step):
        stop = min(start + step, m)
        # Keep the reduction axis strided, even for a final single column, so
        # the mean rounds as over a chains x M array; a contiguous axis may
        # switch NumPy to pairwise summation.
        width = max(min(2, m), stop - start)
        tile = np.zeros((len(keep), width), dtype=dtype)
        for row, chain in enumerate(keep):
            tile[row, :stop - start] = betas[int(chain)][start:stop]
        result[start:stop] = tile.mean(axis=0)[:stop - start]
    return result


#: Heap ceiling for one block's ``R @ samples`` row batch.
_R2_ROW_BATCH_BYTES = 32 << 20
#: Exact running quantiles are evaluated on at most this many saved indices.
#: Capping prevents an O(n_saved)-fold replay of the growing pool.
_R2_TRACE_MAX_POINTS = 25
# Predictive-r2 stores every saved effect state before forming all pairwise
# cross-time products. The guard below budgets these two phases separately:
# file-backed samples may occupy page cache (1.25x), while the cross matrices
# coexist with the private scalar pool or pending block records (4x). Fixed
# headroom covers .npy headers, Python containers, and allocator rounding. Half the job
# allocation remains outside this incremental budget for LD, sampler state,
# Python, and the operating system; zero disables the corresponding guard.
_R2_SAMPLE_CACHE_NUMERATOR = 5
_R2_SAMPLE_CACHE_DENOMINATOR = 4
_R2_CROSS_PEAK_MULTIPLIER = 4
_R2_DISK_NUMERATOR = 21
_R2_DISK_DENOMINATOR = 20
_R2_RESOURCE_HEADROOM_BYTES = 64 << 20
_R2_MEMORY_FRACTION = 0.5
_R2_DISK_FRACTION = 0.9
# A pooled r2 block loop keeps each in-flight block's recorded cross-matrix
# additions, about one copy of the cross accumulators per block, until its
# in-order replay. The guard above budgets the cross phase at 4x and the
# accumulators take one, so records may fill two more copies plus a fixed
# allowance; that bounds the blocks in flight only when many rows are saved.
_R2_POOL_RECORD_BLOCKS = 2
_R2_POOL_RECORD_HEADROOM_BYTES = 64 << 20
# Without an explicit sample_every, a chain targets about 40 effect states
# for the cross-draw r2 diagnostic. Each state is an m-vector in a per-chain
# file and the cross products grow with the square of their count, so a
# longer run spaces its states out rather than saving more of them.
_R2_TARGET_SAVED_ROWS = 40
_R2_MIN_SAMPLE_EVERY = 5


def _resolve_sample_every(sample_every, num_iter, *, keep_draws=0, n_chains=1,
                          stop_on_convergence=False):
    """``sample_every`` as given, or the automatic spacing for None.

    The automatic spacing is 5, widened to ``num_iter // 40`` from 240
    retained sweeps, so a chain saves 40 to 47 states. With ``keep_draws``
    it widens only while the ``n_chains`` chains together still save at least
    ``keep_draws`` states. It stays 5 when stopping makes ``num_iter`` only a
    ceiling.
    """
    if sample_every is not None:
        return _integer_at_least("sample_every", sample_every, 1)
    if stop_on_convergence:
        return _R2_MIN_SAMPLE_EVERY
    spacing = int(num_iter) // _R2_TARGET_SAVED_ROWS
    if int(keep_draws) > 0:
        per_chain = -(-int(keep_draws) // max(1, int(n_chains)))
        spacing = min(spacing, int(num_iter) // per_chain)
    return max(_R2_MIN_SAMPLE_EVERY, spacing)


def _r2_row_batch(rows, k, itemsize):
    """How many sample rows to multiply at once against one k x k block."""
    per_row = max(1, int(k) * int(itemsize))
    return max(1, min(int(rows), _R2_ROW_BATCH_BYTES // per_row))


def _scaled_bytes(value, numerator, denominator):
    """Integer ceiling of ``value * numerator / denominator``."""
    return (int(value) * int(numerator) + int(denominator) - 1) // int(denominator)


def _burnin_rows(burn_in, every):
    """Saved coarse burn-in rows: one per ``every`` burn-in sweeps (0 = off)."""
    return int(burn_in) // int(every) if every else 0


def _saved_rows(num_iter, sample_every, burn_in, burnin_sample_every):
    """Rows of one chain's sample file: retained plus coarse burn-in rows."""
    return ((int(num_iter) + int(sample_every) - 1) // int(sample_every)
            + _burnin_rows(burn_in, burnin_sample_every))


def _infer_r2_resource_estimate(m, n_chains, num_iter, sample_every, *,
                                sample_itemsize, dense_ncores=0,
                                burn_in=0, burnin_sample_every=0,
                                estimate_r2=True):
    """Conservative incremental disk/RAM estimate for the cross-draw r2 diagnostic.

    ``dense_ncores`` counts dense chains that can simultaneously hold an
    in-memory saved-sample array before spilling it. Streamed block chains write
    directly to float32 memmaps and therefore pass zero. The cross-product
    phase always assumes that every started chain survives QC.

    ``burnin_sample_every`` > 0 adds coarse burn-in rows to every chain's
    sample file; they feed trace diagnostics only but occupy the same scratch
    and enter the cross matrices (per phase), so they are budgeted the same
    way as retained rows.

    With the r2 diagnostic disabled, streamed sample sinks reserve disk only.
    Dense kernels still allocate their saved-effect buffers on the heap;
    the final selected draws have their own guard in ``_select_kept_draws``.
    """
    m = int(m)
    n_chains = int(n_chains)
    n_saved = _saved_rows(num_iter, sample_every, burn_in, burnin_sample_every)
    itemsize = int(sample_itemsize)
    per_chain = n_saved * m * itemsize
    sample_scratch = n_chains * per_chain
    dense_concurrent = min(max(0, int(dense_ncores)), n_chains) * per_chain
    pair_count = n_chains * (n_chains - 1) // 2
    cross_matrices = (pair_count * n_saved * n_saved * itemsize
                      if estimate_r2 else 0)

    sample_phase = _scaled_bytes(
        (sample_scratch if estimate_r2 else 0) + dense_concurrent,
        _R2_SAMPLE_CACHE_NUMERATOR, _R2_SAMPLE_CACHE_DENOMINATOR,
    ) + _R2_RESOURCE_HEADROOM_BYTES
    cross_phase = (_scaled_bytes(
        sample_scratch,
        _R2_SAMPLE_CACHE_NUMERATOR, _R2_SAMPLE_CACHE_DENOMINATOR,
    ) + _R2_CROSS_PEAK_MULTIPLIER * cross_matrices
                   + _R2_RESOURCE_HEADROOM_BYTES) if estimate_r2 else 0
    # The fixed-score pass runs after the cross matrices are released. Count
    # Rw plus the largest possible block product and the bounded LD workspace.
    fixed_score_phase = (sample_scratch + 16 * m + _R2_RESOURCE_HEADROOM_BYTES
                         if estimate_r2 else 0)
    disk_required = (_scaled_bytes(
        sample_scratch, _R2_DISK_NUMERATOR, _R2_DISK_DENOMINATOR,
    ) + _R2_RESOURCE_HEADROOM_BYTES)
    return {
        "n_saved": n_saved,
        "sample_itemsize": itemsize,
        "sample_scratch_bytes": sample_scratch,
        "dense_concurrent_sample_bytes": dense_concurrent,
        "cross_matrix_bytes": cross_matrices,
        "sample_phase_peak_bytes": sample_phase,
        "cross_phase_peak_bytes": cross_phase,
        "memory_peak_bytes": max(sample_phase, cross_phase, fixed_score_phase),
        "disk_required_bytes": disk_required,
    }


def _resource_fraction(name, default):
    """Read a guard fraction, with the same zero-disables contract as DENTIST."""
    from ._memory_guard import env_fraction

    return env_fraction(name, default)


def _infer_r2_disk_available_bytes(path):
    """Free bytes on the saved-effect tempfile filesystem, or ``None``."""
    from ._memory_guard import _parse_memory_bytes

    override = _parse_memory_bytes(
        os.environ.get("LDPRED3_INFER_R2_DISK_BYTES"), default_unit="b")
    if override is not None:
        return override
    try:
        import shutil
        return int(shutil.disk_usage(path).free)
    except (AttributeError, OSError, ValueError):
        return None


_INFER_NO_R2_ADVICE = (
    "Use --no-r2 (infer_r2=False in the pipeline API) to keep fitted effects "
    "and h²/p/alpha diagnostics and avoid saved-effect scratch when "
    "--keep-draws is off. ")


def _check_infer_scratch(estimate, scratch_path, *, estimate_r2):
    """Check scratch space on the filesystem that will hold saved effects."""
    from ._memory_guard import GIB, memory_guard_reason

    fraction = _resource_fraction("LDPRED3_INFER_R2_DISK_FRACTION", _R2_DISK_FRACTION)
    if not fraction:
        return
    available = _infer_r2_disk_available_bytes(scratch_path)
    reason = memory_guard_reason(
        estimate["disk_required_bytes"], available, fraction,
        label=("predictive-r2 scratch reservation" if estimate_r2
               else "effect-draw scratch reservation"),
        pool=f"free scratch at {os.path.abspath(scratch_path)}")
    if reason is not None:
        predictive_advice = (" Disable burn-in predictive states (burnin_sample_every=0) "
                             "to reduce saved states."
                             if estimate_r2 else "")
        raise OSError(
            f"{reason}. Raw saved effects need "
            f"{estimate['sample_scratch_bytes'] / GIB:.2f} GiB; the disk "
            "estimate adds 5% plus 64 MiB headroom. "
            f"{_INFER_NO_R2_ADVICE if estimate_r2 else ''}"
            "Point TMPDIR at a "
            "disk-backed filesystem with sufficient free space/quota; "
            "reduce num_iter or n_chains/--auto-chains; or increase "
            f"sample_every in the Python API.{predictive_advice} "
            "LDPRED3_INFER_R2_DISK_BYTES can declare a known quota. Set "
            "LDPRED3_INFER_R2_DISK_FRACTION=0 only to disable this guard "
            "(scratch may fill during sampling).")


def _infer_draw_scratch_preflight(m, n_chains, num_iter, *, keep_draws=0,
                                  sample_every=None, burn_in=0, burnin_sample_every=0,
                                  estimate_r2=True, stop_on_convergence=False):
    """Check one fit's saved-effect scratch before preparing its LD."""
    if not estimate_r2 and not keep_draws:
        return
    sample_every = _resolve_sample_every(
        sample_every, num_iter, keep_draws=keep_draws, n_chains=n_chains,
        stop_on_convergence=stop_on_convergence)
    estimate = _infer_r2_resource_estimate(
        m, n_chains, num_iter, sample_every, sample_itemsize=4, burn_in=burn_in,
        burnin_sample_every=burnin_sample_every, estimate_r2=estimate_r2)
    _check_infer_scratch(estimate, tempfile.gettempdir(), estimate_r2=estimate_r2)


def _infer_r2_resource_preflight(m, n_chains, num_iter, sample_every, ncores,
                                 *, dense, scratch_path,
                                 burn_in=0, burnin_sample_every=0,
                                 estimate_r2=True):
    """Refuse saved-effect schedules likely to exhaust RAM or scratch.

    Compares :func:`_infer_r2_resource_estimate` with ``fraction * pool``:
    the memory peak against 50% of ``available_memory_bytes`` (the
    ``LDPRED3_MEMORY_BYTES`` override, else the smallest Slurm, cgroup or
    physical limit), and the scratch need against 90% of free space on the
    filesystem holding ``scratch_path`` (or ``LDPRED3_INFER_R2_DISK_BYTES``).
    The ``LDPRED3_INFER_R2_*_FRACTION`` variables change the fractions; zero,
    or an unknown pool, skips that check. Raises MemoryError or OSError.
    """
    from ._memory_guard import (GIB, available_memory_bytes,
                                       memory_guard_reason)

    # Both kernels store diagnostic effect samples as float32. Dense chains
    # still hold an in-memory sample buffer until it is spilled, whereas the
    # streamed-block kernel writes directly to its mapped sink.
    itemsize = 4
    estimate = _infer_r2_resource_estimate(
        m, n_chains, num_iter, sample_every, sample_itemsize=itemsize,
        dense_ncores=(ncores if dense else 0), burn_in=burn_in,
        burnin_sample_every=burnin_sample_every, estimate_r2=estimate_r2)
    memory_fraction = _resource_fraction(
        "LDPRED3_INFER_R2_MEMORY_FRACTION", _R2_MEMORY_FRACTION)
    if memory_fraction:
        available = available_memory_bytes()
        reason = memory_guard_reason(
            estimate["memory_peak_bytes"], available, memory_fraction,
            label=("predictive-r2 incremental peak" if estimate_r2
                   else "effect-draw incremental peak"),
            pool="available memory")
        if reason is not None:
            if not estimate_r2:
                raise MemoryError(
                    f"{reason}. Dense saved-effect buffers need "
                    f"{estimate['dense_concurrent_sample_bytes'] / GIB:.2f} GiB; "
                    "the RAM estimate adds 25% and 64 MiB headroom. Streamed "
                    "sinks reserve disk only, and selected --keep-draws heap "
                    "is guarded separately. Reduce dense ncores, num_iter "
                    "or n_chains/--auto-chains; increase sample_every; request "
                    "more Slurm --mem; or set "
                    "LDPRED3_INFER_R2_MEMORY_FRACTION=0 to disable this guard "
                    "(the job may swap or be OOM-killed).")
            raise MemoryError(
                f"{reason}. The preflight estimates "
                f"{estimate['sample_scratch_bytes'] / GIB:.2f} GiB of "
                f"{itemsize}-byte saved effects and "
                f"{estimate['cross_matrix_bytes'] / GIB:.2f} GiB of raw "
                "cross matrices; it allows 1.25x for mapped samples, 4x for "
                "cross/pooled/quantile arrays, up to 16 bytes per variant in "
                "the separate fixed-score pass, and 64 MiB fixed headroom. "
                f"{_INFER_NO_R2_ADVICE}"
                "Reduce num_iter, n_chains/--auto-chains, or dense ncores; "
                "increase sample_every in the Python API; disable burn-in "
                "predictive states (burnin_sample_every=0); request more "
                "Slurm --mem. LDPRED3_MEMORY_BYTES can "
                "declare the real job limit. Set "
                "LDPRED3_INFER_R2_MEMORY_FRACTION=0 only to disable "
                "this guard (the job may swap or be OOM-killed).")

    _check_infer_scratch(estimate, scratch_path, estimate_r2=estimate_r2)
    return estimate


def _r2_pair_rhat(paths):
    """Basic split-Rhat across disjoint-chain predictive-r2 paths.

    Rows must come from disjoint pairs of independently seeded chains. Serial
    dependence within a row remains, as in any MCMC trace; ``sample_every``
    supplies only the sampler's predeclared thinning. This is therefore an
    agreement check, not an ESS estimate or a convergence certificate.
    """
    if len(paths) < 2:
        return None
    n = min(np.asarray(path).size for path in paths)
    n -= n % 2
    if n < 4:
        return None
    values = np.asarray([np.asarray(path, dtype=float)[-n:]
                         for path in paths], dtype=float)
    if not np.all(np.isfinite(values)):
        return None
    try:
        result = basic_split_rhat({"r2": values})
    except (ValueError, FloatingPointError):
        return None
    value = float(result.rhat["r2"])
    return {
        "r2": value,
        "n_chain_pairs": int(result.n_chains),
        "half_length": int(result.half_length),
        "degenerate": bool(result.degenerate["r2"]),
        # Strict JSON replaces NaN/inf with null. Preserve their distinct
        # scientific meanings for services that serialize this result.
        "status": _rhat_status(float(value)),
    }


def _cross_pool_summary(matrices):
    """Exact median and interval using one private, disposable scalar pool."""
    pooled = np.empty(sum(v.size for v in matrices),
                      dtype=np.result_type(*(v.dtype for v in matrices)))
    offset = 0
    for values in matrices:
        # Square prefixes are generally strided. Copy straight into the pool,
        # rather than materialising a ravel of every prefix before concatenation.
        pooled[offset:offset + values.size].reshape(values.shape)[:] = values
        offset += values.size
    estimate = float(np.median(pooled, overwrite_input=True))
    interval = tuple(float(x) for x in np.quantile(
        pooled, [0.025, 0.975], overwrite_input=True))
    return estimate, interval


def _cumulative_pool(matrices, n, *, skip_last=False):
    """Median and 95% interval of each square-prefix pool of cross products.

    The pool at saved index ``t`` is ``{V[j, i]: V in matrices, i, j <= t}``:
    every different-chain product whose two draws were both saved by ``t``,
    so the pool at ``n - 1`` is the full scalar pool.
    Evaluated at every saved index, or at ``_R2_TRACE_MAX_POINTS`` evenly
    spaced ones. With ``skip_last`` the final entry is left for the caller,
    which already holds the full-pool value. Returns ``(indices, est, ci)``.
    """
    if n <= _R2_TRACE_MAX_POINTS:
        indices = np.arange(n, dtype=np.int64)
    else:
        indices = np.unique(np.rint(np.linspace(
            0, n - 1, _R2_TRACE_MAX_POINTS)).astype(np.int64))
    est = np.empty(indices.size, dtype=float)
    ci = np.empty((indices.size, 2), dtype=float)
    for out_index, saved_index in enumerate(
            indices[:-1] if skip_last else indices):
        stop = saved_index + 1
        est[out_index], ci[out_index] = _cross_pool_summary(
            [v[:stop, :stop] for v in matrices if v[:stop, :stop].size])
    return indices, est, ci


def _r2_trace_from_crosses(crosses, kept, *, burn_in, sample_every,
                           scalar_est, scalar_ci, burnin_crosses=None,
                           n_burnin_saved=0, burnin_sample_every=0):
    """Build a sweep-indexed view without changing the scalar r2 estimand.

    ``crosses[(a, b)][j, i]`` is ``beta_b[j].T R beta_a[i]`` for two
    different retained chains, restricted to retained rows. The cumulative
    path pools every such product in the available square prefix, so its
    final entry is the scalar result; it is not fed to Rhat, because its
    products share chains and cumulative summaries are nonstationary.

    The agreement paths pair retained chains from the outside of the
    log-spaced ``p_init`` order (lowest with highest, and so on), one row of
    matched saved-index products per pair, so no two rows share a chain; an
    odd middle chain is reported as unpaired. ``burnin_crosses`` (coarse
    burn-in rows only) form a separate leading ``burnin_*`` segment that never
    enters the retained estimand.
    """
    kept = [int(chain) for chain in kept]
    if not crosses or len(kept) < 2:
        return None

    n_saved = max(max(np.asarray(values).shape) for values in crosses.values())
    if n_saved < 1:
        return None

    cumulative_indices, cumulative_est, cumulative_ci = _cumulative_pool(
        [np.asarray(values) for values in crosses.values()], n_saved,
        skip_last=True)
    # Reuse the already-calculated scalar values. Besides avoiding a duplicate
    # full-pool quantile, this makes endpoint equality part of the API contract
    # rather than a floating-point coincidence.
    cumulative_est[-1] = float(scalar_est)
    cumulative_ci[-1] = np.asarray(scalar_ci, dtype=float)

    half = len(kept) // 2
    chain_pairs = [(kept[i], kept[-1 - i]) for i in range(half)]
    pair_paths = []
    for first, second in chain_pairs:
        if (first, second) in crosses:
            values = crosses[(first, second)]
        elif (second, first) in crosses:
            values = np.asarray(crosses[(second, first)]).T
        else:  # defensive: ``crosses`` should contain every retained pair
            return None
        pair_paths.append(np.asarray(np.diagonal(values), dtype=float).copy())

    retained_sweeps = 1 + np.arange(n_saved, dtype=np.int64) * int(sample_every)
    saved_sweeps = int(burn_in) + retained_sweeps
    unpaired = ([kept[half]] if len(kept) % 2 else [])
    trace = {
        **_R2_SUMMARY,
        "sample_every": int(sample_every),
        "burn_in": int(burn_in),
        # Both axes are one-based completed-sweep numbers. With burn_in=300
        # and sample_every=5 the first saved state is retained sweep 1,
        # absolute sweep 301, followed by 6/306, 11/311, and so on.
        "retained_sweeps": retained_sweeps,
        "saved_sweeps": saved_sweeps,
        "cumulative_saved_indices": cumulative_indices,
        "cumulative_retained_sweeps": retained_sweeps[cumulative_indices],
        "cumulative_saved_sweeps": saved_sweeps[cumulative_indices],
        "cumulative_est": cumulative_est,
        "cumulative_ci": cumulative_ci,
        "pair_paths": pair_paths,
        "chain_pairs": chain_pairs,
        "unpaired_chains": unpaired,
        "pairing": "outermost_retained_p_init",
        "pair_rhat": _r2_pair_rhat(pair_paths),
    }
    nb = int(n_burnin_saved)
    if burnin_crosses and nb:
        b_indices, b_est, b_ci = _cumulative_pool(
            [np.asarray(v) for v in burnin_crosses.values()], nb)
        burnin_sweeps_axis = (np.arange(1, nb + 1, dtype=np.int64)
                              * int(burnin_sample_every))
        trace.update({
            "burnin_sample_every": int(burnin_sample_every),
            "burnin_saved_sweeps": burnin_sweeps_axis,
            "burnin_cumulative_saved_indices": b_indices,
            "burnin_cumulative_saved_sweeps": burnin_sweeps_axis[b_indices],
            "burnin_cumulative_est": b_est,
            "burnin_cumulative_ci": b_ci,
        })
    return trace


def _r2_chain_shifted(mapped, kept, products, *, lag, window_sweeps, burn_in,
                      sample_every, burnin_sample_every, nb):
    """Rolling per-chain diagnostic from shifted LD products.

    ``products[chain][t]`` is ``beta(t)^T R beta(t + lag)``, accumulated by
    :func:`_r2_from_sample_files`: pairing saved states ``lag`` samples apart
    reduces serial dependence as the lag increases. Every state still
    conditions on the same GWAS sampling noise; separation does not cancel
    that noise. A trailing window mean gives one trajectory per chain over
    the combined burn-in + retained saved-sweep axis.

    Draws ``lag`` apart retain serial covariance, whose sign and size depend
    on the chain. This is a descriptive product diagnostic, not a calibrated
    predictive accuracy estimate.
    """
    n_rows = max(mapped[chain].shape[0] for chain in kept)
    axes = []
    if nb:
        axes.append(np.arange(1, nb + 1, dtype=np.int64)
                    * int(burnin_sample_every))
    axes.append(int(burn_in) + 1
                + np.arange(n_rows - nb, dtype=np.int64) * int(sample_every))

    sweeps = np.concatenate(axes)
    series, endpoints = {}, {}
    for chain in kept:
        path = _shifted_window_path(products[chain], lag, window_sweeps, sweeps)
        series[int(chain)] = path
        endpoints[int(chain)] = float(path[-1])
    return {
        "estimand": "signed_lagged_ld_product_window_mean",
        "predictive_accuracy_calibration": "not_established",
        "lag_saved_samples": lag,
        "window_sweeps": window_sweeps,
        # Nominal width at the retained cadence only. Burn-in can be sparser.
        "window_saved_samples": max(1, math.ceil(window_sweeps / sample_every)),
        "sample_every": int(sample_every),
        "burnin_sample_every": int(burnin_sample_every),
        "burn_in": int(burn_in),
        "saved_sweeps": sweeps,
        "n_saved_per_chain": {int(c): int(mapped[c].shape[0]) for c in kept},
        "series": series,
        "endpoint": endpoints,
    }


def _shifted_window_path(products, lag, window_sweeps, sweeps):
    """Average products whose later sweep falls in (t - window_sweeps, t]."""
    path = np.full(sweeps.size, np.nan)
    left = lag
    total = 0.0
    for right in range(lag, sweeps.size):
        while sweeps[right] - sweeps[left] >= window_sweeps:
            total -= products[left - lag]
            left += 1
        if left == right:
            total = 0.0
        total += products[right - lag]
        path[right] = total / (right - left + 1)
    return path


def _r2_block_bytes(R, rows_total, itemsize, *, row_batch=None):
    """Upper estimate of one block's predictive-r2 working set.

    Include preparation, bounded factor/projection tiles, row products and
    their temporaries, and every cross product this block contributes. A
    caller-supplied row batch overrides the usual byte ceiling; even without
    it the working set must hold at least one full variant row/column.
    """
    rows_total, itemsize = int(rows_total), int(itemsize)
    k = int(R.m if isinstance(R, LowRankLD)
            else np.asarray(R).shape[0])
    batch = (_r2_row_batch(rows_total, k, itemsize) if row_batch is None
             else min(rows_total, int(row_batch)))
    row_bytes = batch * k * itemsize
    if isinstance(R, LowRankLD):
        rank = int(R.U.shape[1])
        widened = k * rank * itemsize
        needs_cast = R.U.dtype != np.dtype(f"f{itemsize}")
        if needs_cast and widened > _LD_MATMUL_PREPARE_MAX_BYTES:
            step = max(1, min(rank, _LD_MATMUL_CHUNK_BYTES
                              // max(1, (k + batch) * itemsize)))
            prepared = k * itemsize
            middle = (k + batch) * step * itemsize
        else:
            prepared = (widened if needs_cast else 0) + k * itemsize
            middle = batch * rank * itemsize
        # Stack, reconstructed product, diagonal term and addition result on
        # the small-factor path; the tiled path uses at most three of these.
        rows = 4 * row_bytes
    else:
        widened = k * k * itemsize
        if R.dtype == np.int8 and widened > _LD_MATMUL_PREPARE_MAX_BYTES:
            prepared = max(_LD_MATMUL_CHUNK_BYTES, (k + batch) * itemsize)
        else:
            prepared = widened if R.dtype != np.dtype(f"f{itemsize}") else 0
        middle = 0
        rows = 2 * row_bytes
    return prepared + rows + middle + _r2_block_record_bytes(rows_total, itemsize)


def _r2_block_record_bytes(rows_total, itemsize):
    """Cross-product bytes one block contributes (and a pooled pass records)."""
    return int(rows_total) * int(rows_total) * int(itemsize) // 2


def _r2_pool_in_flight(rows_total, itemsize):
    """Most blocks a pooled r2 loop may hold recorded (see the constants)."""
    record = max(1, _r2_block_record_bytes(rows_total, itemsize))
    return _R2_POOL_RECORD_BLOCKS + _R2_POOL_RECORD_HEADROOM_BYTES // record


def _r2_from_sample_files(corr, blocks, sample_specs, keep, *, row_batch=None,
                          return_trace=False, burn_in=0, sample_every=1,
                          burnin_sample_every=0, shift_lag=1,
                          window_sweeps=100, progress=None, ncores=1):
    """Stream signed cross-chain predictive-r2 from on-disk samples.

    For retained chains ``a < c`` with saved retained rows ``S_a`` and ``S_c``,
    the cross matrix is ``S_c R S_a.T`` accumulated block by block; the
    estimate is the median, and the interval the 2.5/97.5% quantiles, of every
    entry of every such matrix (all draw-index pairs, including matched
    indices). Distinct chains avoid same-state posterior covariance and reduce
    serial dependence. They still share the same GWAS sampling noise. For
    independent posterior draws the product's expectation is mu.T R mu,
    where mu is the posterior mean; this identity does not justify its median
    or quantiles as a posterior accuracy estimate/interval. These are a signed
    cross-draw diagnostic. Samples are float32 and the products keep that
    precision, which the resource preflight budgets. Chains without saved rows
    are skipped; fewer than two such chains give NaN.

    Block and row batching bounds heap use. ``row_batch`` overrides the byte
    budget; changing it may alter only floating-point association. With
    ``return_trace=True`` also return the :func:`_r2_trace_from_crosses` trace
    (with its burn-in segment when ``burnin_sample_every`` saved burn-in rows)
    and, under ``chain_shifted``, the :func:`_r2_chain_shifted` series. The
    scalar estimate and the retained cumulative pool use retained rows only.

    With ``ncores > 1`` (and single-threaded reentrant BLAS) streamed blocks
    are multiplied on a thread pool and their additions replayed into the
    accumulators in block order, so the estimate, interval and trace are
    bit-identical to the serial pass; progress still reports from this thread.
    """
    mapped = {}
    try:
        sample_specs = list(sample_specs)
        kept = []
        for chain in keep:
            chain = int(chain)
            if chain < 0 or chain >= len(sample_specs):
                raise IndexError("retained inference chain index is out of range")
            spec = sample_specs[chain]
            # A diverged chain returns no sample descriptor and is removed by
            # the fitted-range filter. Do not let a dropped chain prevent the
            # retained chains from producing their predictive summary.
            if spec is None:
                continue
            if not isinstance(spec, _SampleFileSpec):
                raise TypeError("internal inference samples must be file descriptors")
            arr = np.load(spec.filename, mmap_mode="r", allow_pickle=False)
            mapped[chain] = arr  # close even if descriptor validation fails
            if (tuple(arr.shape) != tuple(spec.shape)
                    or arr.dtype.str != spec.dtype):
                raise ValueError("temporary inference sample file changed unexpectedly")
            if spec.used_rows is not None:
                if (isinstance(spec.used_rows, (bool, np.bool_))
                        or not isinstance(spec.used_rows, (int, np.integer))
                        or not 0 <= spec.used_rows <= arr.shape[0]):
                    raise ValueError("invalid used-row count in inference samples")
                arr = arr[:spec.used_rows]
            mapped[chain] = arr
            if arr.shape[0] > 0:
                kept.append(chain)

        # Every trace axis is one saved-row count shared across chains
        # (`_r2_trace_from_crosses` takes the largest cross dimension but pairs
        # diagonals; `_r2_chain_shifted` uses the maximum), so ragged chains
        # would misalign plotted paths rather than fail. One shared `num_iter`
        # makes counts equal; pin that so per-chain stopping cannot land silently.
        if kept:
            counts = {int(chain): int(mapped[chain].shape[0])
                      for chain in kept}
            if len(set(counts.values())) > 1:
                raise ValueError(
                    "retained inference chains saved unequal sample counts "
                    f"({counts}); the predictive-r2 trace axes assume one "
                    "shared saved-sweep axis across chains")

        pairs = [(ci, cj) for ii, ci in enumerate(kept)
                 for cj in kept[ii + 1:]]
        # Sample rows are burn-in first, retained after. The two phases never
        # share a cross matrix: the retained pool is exactly the scalar
        # estimand's, and the burn-in matrix feeds only its own trace segment.
        nb = _burnin_rows(burn_in, burnin_sample_every)
        phases = [((0, nb) if nb else None), (nb, None)]
        crosses = {}          # retained rows: scalar pool and cumulative path
        burnin_crosses = {}   # coarse burn-in rows: leading trace segment
        lag = shift_lag
        shifted_products = ({
            ci: np.zeros(max(0, mapped[ci].shape[0] - lag)) for ci in kept
        } if return_trace and pairs else None)

        def add_shifted_now(ci, start, stop, values):
            shifted_products[ci][start:stop] += values

        def add_cross_now(target, key, shape, dtype, columns, values):
            out = target.get(key)
            if out is None:
                out = target[key] = np.zeros(shape, dtype=dtype)
            if columns is None:
                out += values
            else:
                out[:, columns] += values

        def shifted_terms(ci, product, start, columns, add_shifted):
            if shifted_products is None:
                return
            stop = min(start + product.shape[0], shifted_products[ci].size)
            if stop > start:
                add_shifted(ci, start, stop, np.einsum(
                    "ij,ij->i", mapped[ci][start + lag:stop + lag, columns],
                    product[:stop - start]))

        def accumulate_shifted(ci, product, start, columns):
            shifted_terms(ci, product, start, columns, add_shifted_now)

        def _phase_bounds(chain, lo, hi):
            rows = mapped[chain].shape[0]
            return lo, (rows if hi is None else min(hi, rows))

        if blocks is not None:
            # One R @ S per block per phase over the stacked chains: a mean
            # block (k ~ 3.4k, 45 MB) is far past any cache, so a per-chain loop
            # would pay that memory-bound read ~n_chains times. Only the
            # batching changes, which may alter floating-point association.
            n_blocks = len(blocks)

            def block_products(R, idx, add_cross, add_shifted):
                """Hand every product one LD block contributes to two sinks.

                ``add_cross(target, key, shape, dtype, columns, values)`` adds to
                one pairwise cross matrix (``columns`` None for all of it) and
                ``add_shifted(ci, start, stop, values)`` to one chain's shifted
                products. Each element receives at most one addition per block, so
                applying the calls at once or replaying them later in block order
                gives the same accumulators bit for bit.
                """
                idx = np.asarray(idx)
                start = int(idx[0])
                k = int(R.m if isinstance(R, LowRankLD)
                        else np.asarray(R).shape[0])
                sl = slice(start, start + k)
                prepared_by_dtype = {}

                def prepared_for(dtype):
                    prepared = prepared_by_dtype.get(dtype)
                    if prepared is None:
                        prepared = prepared_by_dtype[dtype] = _prepare_ld_matmul(R, dtype)
                    return prepared

                for phase in phases:
                    if phase is None:
                        continue
                    lo, hi = phase
                    target = crosses if hi is None else burnin_crosses
                    # Only a chain with a later partner needs R @ S; the
                    # partners contribute their raw rows.
                    spans, stack, cursor = {}, [], 0
                    for ii, ci in enumerate(kept):
                        if not kept[ii + 1:]:
                            continue
                        ci_lo, ci_hi = _phase_bounds(ci, lo, hi)
                        if ci_hi <= ci_lo:
                            continue
                        rows = np.asarray(mapped[ci][ci_lo:ci_hi, sl])
                        spans[ci] = (cursor, cursor + rows.shape[0],
                                     ci_lo, ci_hi)
                        cursor += rows.shape[0]
                        stack.append(rows)
                    if not stack:
                        continue
                    dtypes = {rows.dtype for rows in stack}
                    budget = _r2_row_batch(cursor, k, min(
                        dtype.itemsize for dtype in dtypes))
                    if len(dtypes) > 1 or (row_batch is not None
                                           and cursor > int(row_batch)) \
                            or cursor > budget:
                        # Mixed dtypes, or a stack past the row budget: fall
                        # back to per-chain products, which is what the byte
                        # budget exists to bound.
                        chunks = [(ci, span) for ci, span in spans.items()]
                    else:
                        chunks = None
                    if chunks is None:
                        stacked = (stack[0] if len(stack) == 1
                                   else np.concatenate(stack, axis=0))
                        prepared = prepared_for(stacked.dtype)
                        product = _ld_matmul_rows(R, stacked, prepared)
                        pieces = {ci: product[s0:s1]
                                  for ci, (s0, s1, _lo, _hi) in spans.items()}
                    else:
                        # ``row_batch`` bounds live memory, not just each call:
                        # consume each product batch straight into the cross
                        # matrices (collecting batches would keep all alive).
                        for ci, (_s0, _s1, ci_lo, ci_hi) in chunks:
                            Si = mapped[ci]
                            prepared = prepared_for(Si.dtype)
                            step = (_r2_row_batch(
                                Si.shape[0], k, Si.dtype.itemsize)
                                if row_batch is None else int(row_batch))
                            ii = kept.index(ci)
                            later = kept[ii + 1:]
                            for i0 in range(ci_lo, ci_hi, step):
                                i1 = min(i0 + step, ci_hi)
                                Rbi = _ld_matmul_rows(
                                    R, np.asarray(Si[i0:i1, sl]), prepared)
                                shifted_terms(ci, Rbi, i0, sl, add_shifted)
                                for cj in later:
                                    cj_lo, cj_hi = _phase_bounds(cj, lo, hi)
                                    if cj_hi <= cj_lo:
                                        continue
                                    add_cross(
                                        target, (ci, cj), (cj_hi - cj_lo, ci_hi - ci_lo),
                                        np.result_type(mapped[cj].dtype, Si.dtype),
                                        slice(i0 - ci_lo, i1 - ci_lo),
                                        np.asarray(
                                            mapped[cj][cj_lo:cj_hi, sl])
                                        @ Rbi.T)
                                del Rbi
                        continue
                    # One GEMM per chain against every later chain's rows
                    # (contiguous in ``stacked``), not one per pair: at most
                    # two calls per chain and block, where C^2/2 tiny calls
                    # took 1.1 s single-threaded but 27.8 s with 4-thread
                    # OpenBLAS. The unstacked final chain gets the second call.
                    last = kept[-1]
                    last_lo, last_hi = _phase_bounds(last, lo, hi)
                    tail = (np.asarray(mapped[last][last_lo:last_hi, sl])
                            if last_hi > last_lo else None)
                    for ii, ci in enumerate(kept):
                        if ci not in spans:
                            continue
                        _s0, s1, ci_lo, ci_hi = spans[ci]
                        Rbi = pieces[ci]
                        shifted_terms(ci, Rbi, ci_lo, sl, add_shifted)
                        later = [cj for cj in kept[ii + 1:]
                                 if cj in spans or (cj == last
                                                    and tail is not None)]
                        if not later:
                            continue
                        cross = (stacked[s1:] @ Rbi.T
                                 if later[0] != last else None)
                        cross_tail = (tail @ Rbi.T if later[-1] == last
                                      else None)
                        for cj in later:
                            cj_lo, cj_hi = _phase_bounds(cj, lo, hi)
                            if cj == last:
                                values = cross_tail
                            else:
                                r0, r1 = spans[cj][:2]
                                values = cross[r0 - s1:r1 - s1]
                            add_cross(target, (ci, cj), (cj_hi - cj_lo, ci_hi - ci_lo),
                                      np.result_type(
                                          mapped[cj].dtype, mapped[ci].dtype),
                                      None, values)
                        del cross, cross_tail, values
                    Rbi = None
                    del pieces, product, stacked, tail
                if shifted_products is not None:
                    # Every earlier chain has already supplied its LD products
                    # to both summaries. Only the final chain has no cross-chain
                    # partner and therefore needs a separate multiplication.
                    ci = kept[-1]
                    S = mapped[ci]
                    prepared = prepared_for(S.dtype)
                    n = shifted_products[ci].size
                    step = (_r2_row_batch(max(1, n), k, S.dtype.itemsize)
                            if row_batch is None else int(row_batch))
                    for i0 in range(0, n, step):
                        Rbi = _ld_matmul_rows(
                            R, np.asarray(S[i0:min(i0 + step, n), sl]), prepared)
                        shifted_terms(ci, Rbi, i0, sl, add_shifted)
                        del Rbi
                # A local reference is as live as a cache entry. Drop both
                # before the next block and before scalar quantile work.
                prepared = None
                prepared_by_dtype.clear()

            from ._block_pool import block_pool_workers, ordered_block_map
            rows_total = sum(int(mapped[c].shape[0]) for c in kept)
            sample_dtypes = {mapped[c].dtype for c in kept}
            itemsize = max((dtype.itemsize for dtype in sample_dtypes), default=4)
            in_flight = _r2_pool_in_flight(rows_total, itemsize)
            workers = min(block_pool_workers(ncores, n_blocks), in_flight)
            if workers <= 1:
                for block_index, (R, idx) in enumerate(blocks):
                    block_products(R, idx, add_cross_now, add_shifted_now)
                    _report_r2_progress(progress, block_index + 1, n_blocks)
            else:
                # Blocks are independent; only the float32 ``+=`` into the shared
                # accumulators is order dependent. Workers record each block's
                # additions and this thread replays them in block order, so every
                # accumulator sees the serial sequence of operands.
                def record(block):
                    terms = []
                    block_products(
                        block[0], block[1],
                        lambda *args: terms.append((add_cross_now, args)),
                        lambda *args: terms.append((add_shifted_now, args)))
                    return terms

                def replay(block_index, terms):
                    for apply, args in terms:
                        apply(*args)
                    _report_r2_progress(progress, block_index + 1, n_blocks)

                ordered_block_map(
                    record, blocks, replay, workers=workers,
                    max_in_flight=in_flight,
                    # Mixed-dtype private callers can retain both prepared
                    # factors. Summing also conservatively budgets their work.
                    cost=lambda block: sum(_r2_block_bytes(
                        block[0], rows_total, dtype.itemsize, row_batch=row_batch)
                        for dtype in sample_dtypes))
        else:
            for phase in phases:
                if phase is None:
                    continue
                lo, hi = phase
                target = crosses if hi is None else burnin_crosses
                for ii, ci in enumerate(kept):
                    later = kept[ii + 1:]
                    if not later:
                        continue
                    ci_lo, ci_hi = _phase_bounds(ci, lo, hi)
                    if ci_hi <= ci_lo:
                        continue
                    Si = mapped[ci]
                    step = (_r2_row_batch(Si.shape[0], Si.shape[1],
                                          Si.dtype.itemsize)
                            if row_batch is None else int(row_batch))
                    for i0 in range(ci_lo, ci_hi, step):
                        i1 = min(i0 + step, ci_hi)
                        Rbi = np.asarray(Si[i0:i1]) @ corr
                        accumulate_shifted(ci, Rbi, i0, slice(None))
                        for cj in later:
                            cj_lo, cj_hi = _phase_bounds(cj, lo, hi)
                            if cj_hi <= cj_lo:
                                continue
                            out = target.get((ci, cj))
                            if out is None:
                                out = target[(ci, cj)] = np.zeros(
                                    (cj_hi - cj_lo, ci_hi - ci_lo),
                                    dtype=np.result_type(
                                        mapped[cj].dtype, mapped[ci].dtype))
                            out[:, i0 - ci_lo:i1 - ci_lo] = (
                                np.asarray(mapped[cj][cj_lo:cj_hi]) @ Rbi.T)
                        del Rbi
            if shifted_products is not None:
                ci = kept[-1]
                S = mapped[ci]
                n = shifted_products[ci].size
                step = (_r2_row_batch(max(1, n), S.shape[1], S.dtype.itemsize)
                        if row_batch is None else int(row_batch))
                for i0 in range(0, n, step):
                    Rbi = np.asarray(S[i0:min(i0 + step, n)]) @ corr
                    accumulate_shifted(ci, Rbi, i0, slice(None))
                    del Rbi
        if not pairs:
            empty = (float("nan"), (float("nan"), float("nan")))
            return (*empty, None) if return_trace else empty
        estimate, interval = _cross_pool_summary([crosses[pair] for pair in pairs])
        if not return_trace:
            return estimate, interval
        trace = _r2_trace_from_crosses(
            crosses, kept, burn_in=burn_in, sample_every=sample_every,
            scalar_est=estimate, scalar_ci=interval,
            burnin_crosses=burnin_crosses, n_burnin_saved=nb,
            burnin_sample_every=burnin_sample_every)
        if trace is not None:
            trace["chain_shifted"] = _r2_chain_shifted(
                mapped, kept, shifted_products, lag=shift_lag,
                window_sweeps=window_sweeps, burn_in=burn_in,
                sample_every=sample_every,
                burnin_sample_every=burnin_sample_every, nb=nb)
        return estimate, interval, trace
    finally:
        for arr in mapped.values():
            _close_memmap(arr)


@dataclass(frozen=True)
class _SampleFileSpec:
    """On-disk samples returned by one chain without copying them to parent RAM."""

    filename: str
    dtype: str
    shape: tuple
    used_rows: int = None  # initialized prefix; shape remains the on-disk shape


def _spill_chain_samples(samples, filename):
    """Write one chain's samples to ``filename`` and return a small descriptor."""
    samples = np.asarray(samples)
    shape = tuple(int(x) for x in samples.shape)
    mapped = np.lib.format.open_memmap(
        filename, mode="w+", dtype=samples.dtype, shape=shape)
    try:
        mapped[...] = samples
        mapped.flush()
    finally:
        _close_memmap(mapped)
    return _SampleFileSpec(os.path.abspath(filename), samples.dtype.str, shape)


def _fixed_score_r2(blocks, weights, specs, keep, burnin_rows, *,
                    auto_update, allow_jump_sign, n_policy, ld_validity, h2_pool):
    """Project saved effects onto the fixed fitted score under unit phenotype variance."""
    record = {"status": "available", "median": None, "ci": None,
              "n_draws": 0, "interval_probability": 0.95,
              "predictive_accuracy_calibration": "not_established"}
    if auto_update != "independent-gibbs":
        record["status"] = "requires_independent_gibbs"
    elif not allow_jump_sign:
        record["status"] = "sign_suppression"
    elif n_policy["n_blocks_varying"]:
        record["status"] = "varying_n_within_block"
    elif ld_validity["status"] == "indefinite":
        record["status"] = "indefinite_ld"
    elif np.max(h2_pool) > 1:
        record["status"] = "genetic_variance_exceeds_phenotype_variance"
    if record["status"] != "available":
        return record

    # One bounded compact-LD matrix-vector product per block. The following
    # contractions read the float32 sample files without widening K x M draws.
    rw = np.empty(weights.size, dtype=np.float64)
    for R, idx in blocks:
        sl = _block_indexer(idx)
        rw[sl] = ld_matmul(R, weights[sl], dequantize_dtype=np.float64)
    variance = float(weights @ rw)
    if not np.isfinite(variance) or variance <= 0:
        record["status"] = "undefined_score_variance"
        return record

    projections = []
    for c in keep:
        spec = specs[c]
        if spec is None:
            continue
        states = np.load(spec.filename, mmap_mode="r", allow_pickle=False)
        try:
            rows = states[burnin_rows:spec.used_rows]
            projections.append(np.einsum("ij,j->i", rows, rw, dtype=np.float64))
        finally:
            _close_memmap(states)
    n_draws = sum(x.size for x in projections)
    record["n_draws"] = n_draws
    if n_draws < 2:
        record["status"] = "too_few_draws"
        return record
    values = np.square(np.concatenate(projections)) / variance
    if not np.all(np.isfinite(values)):
        record["status"] = "nonfinite_projection"
        return record
    if np.max(values) > 1:
        record["status"] = "projection_exceeds_phenotype_variance"
        return record
    if (ld_validity["status"] != "psd"
            or ld_validity["summary_support"]["status"] != "compatible"):
        record["status"] = "conditional_on_unverified_ld"
    lo, median, hi = np.quantile(values, [0.025, 0.5, 0.975])
    record.update(median=float(median), ci=(float(lo), float(hi)))
    return record


class _DiskBackedDraws:
    """Private reader over selected rows of the existing sampler files."""

    dtype = np.dtype(np.float32)

    def __init__(self, specs, selected, m, scratch):
        self.shape = (len(selected), m)
        self._specs = specs
        self._selected = selected
        self._scratch = scratch
        self._mappings = {}

    def __len__(self):
        return self.shape[0]

    def read_columns(self, index):
        """Copy only the requested columns, in the order supplied by the caller."""
        if self._scratch is None:
            raise ValueError("retained draw reader is closed")
        if isinstance(index, slice):
            width = len(range(*index.indices(self.shape[1])))
        else:
            index = np.asarray(index)
            if index.ndim != 1 or index.dtype.kind not in "iu":
                raise IndexError("expected a column slice or an array of integer indices")
            width = len(index)
        draws = np.empty((self.shape[0], width), dtype=self.dtype)
        for i, (chain, row) in enumerate(self._selected):
            mapping = self._mappings.get(chain)
            if mapping is None:
                mapping = np.load(self._specs[chain].filename, mmap_mode="r", allow_pickle=False)
                self._mappings[chain] = mapping
            # Index the row and columns together. Gathering all selected
            # rows before taking the columns would copy the whole genome.
            draws[i] = mapping[row, index]
        return draws

    def close(self):
        for mapping in self._mappings.values():
            _close_memmap(mapping)
        self._mappings.clear()
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None


def _read_kept_draws(specs, selected, m):
    """Read the selected rows into the ordinary full-width result array."""
    need = len(selected) * m * np.dtype(np.float32).itemsize
    from ._memory_guard import available_memory_bytes, memory_guard_reason
    reason = memory_guard_reason(
        need, available_memory_bytes(),
        _resource_fraction("LDPRED3_KEEP_DRAWS_MEMORY_FRACTION", 0.5),
        label="kept effect draws", pool="available memory")
    if reason is not None:
        raise MemoryError(
            f"{reason}. Keeping {len(selected)} draws of {m} effects "
            f"needs about {need / (1 << 30):.2f} GiB of heap. Lower "
            "--keep-draws, or set LDPRED3_KEEP_DRAWS_MEMORY_FRACTION=0 "
            "to disable this guard (the process may swap or be killed).")
    draws = np.empty((len(selected), m), dtype=np.float32)
    offset = 0
    while offset < len(selected):
        chain = selected[offset][0]
        mapping = np.load(specs[chain].filename, mmap_mode="r")
        try:
            while offset < len(selected) and selected[offset][0] == chain:
                draws[offset] = mapping[selected[offset][1]]
                offset += 1
        finally:
            _close_memmap(mapping)
    return draws


def _select_kept_draws(specs, keep, n_draws, *, burn_in, burnin_sample_every,
                       sample_every, scratch=None):
    """Select equally spaced rows within each retained chain, then trim the pool.

    Returns ``(draws, meta)``: float32 ``draws`` of shape
    ``(n_selected, m)`` in the sampler's standardized-effect space, in
    retained-chain order, and a provenance dict. Burn-in rows (the coarse
    ``burnin_sample_every`` section, when written) are skipped; the evenly
    spaced rows come from the retained section only, and the pooled result is
    trimmed to ``n_draws`` when the per-chain rounding overshoots it.
    A single selected row per chain is its first post-burn-in saved state;
    trimming then spans retained-chain order, including its endpoints.
    With ``scratch``, return a reader over the same selected rows instead.
    """
    keep = [int(c) for c in keep]
    burnin_rows = _burnin_rows(burn_in, burnin_sample_every)
    per_chain = max(1, -(-int(n_draws) // len(keep)))
    selected, chain_ids, sweeps = [], [], []
    for chain in keep:
        spec = specs[chain]
        # Zero initialized rows is a count, not "unknown": never fall back to
        # the allocated shape, whose tail is uninitialized.
        used = (int(spec.shape[0]) if spec.used_rows is None
                else int(spec.used_rows))
        retained = max(0, used - burnin_rows)
        if retained == 0:
            continue
        take = min(per_chain, retained)
        rows = np.unique(np.linspace(burnin_rows, used - 1, take)
                         .astype(np.int64))
        selected.extend((chain, int(row)) for row in rows)
        chain_ids.extend([chain] * len(rows))
        sweeps.extend((int(burn_in) + 1
                       + (rows - burnin_rows) * int(sample_every)).tolist())
    chain_ids = np.asarray(chain_ids, dtype=np.int64)
    sweeps = np.asarray(sweeps, dtype=np.int64)
    if len(selected) > int(n_draws):
        rows = np.unique(np.linspace(0, len(selected) - 1, int(n_draws))
                         .astype(np.int64))
        selected = [selected[int(row)] for row in rows]
        chain_ids, sweeps = chain_ids[rows], sweeps[rows]
    # Choose rows before allocating: the only effect-sized heap array is the
    # ordinary return value, even when rounding would pool more than requested.
    m = int(specs[selected[0][0]].shape[1]) if selected else 0
    draws = (_read_kept_draws(specs, selected, m) if scratch is None
             else _DiskBackedDraws(specs, selected, m, scratch))
    meta = {
        "requested": int(n_draws),
        "n_draws": int(draws.shape[0]),
        "chains": {int(c): int(np.count_nonzero(chain_ids == c))
                   for c in np.unique(chain_ids)},
        "chain_index": chain_ids.tolist(),
        "sweep": sweeps.tolist(),
        "sweep_indexing": "one_based_including_burn_in",
        "sample_every": int(sample_every),
        "space": "standardized_effect",
        "dtype": str(draws.dtype),
        "spacing": "even_within_chain_then_even_over_chain_order",
        "single_row_per_chain": "first_post_burn_in_saved_state",
        "burn_in": int(burn_in),
    }
    return draws, meta


def _alpha_summary(alpha_paths, keep, burn_in, alpha_start, estimated,
                   *, use_mean=False, alpha_skips=None, mle_updates=None):
    """Pool the retained chains' MAF-exponent paths, or ``None`` if not fitted.

    Pooled over exactly the chains the chain filter kept, so ``alpha`` is
    conditional on the same selection as ``h2_est`` and ``p_est``.
    """
    if not estimated:
        return None
    retained = [(int(c), np.asarray(alpha_paths[int(c)], dtype=float)[int(burn_in):])
                for c in keep if alpha_paths[int(c)] is not None]
    retained = [(c, path) for c, path in retained if path.size and np.all(np.isfinite(path))]
    kept = [path for _, path in retained]
    if not kept:
        return {"est": None, "ci": (None, None), "paths": [], "n_chains": 0,
                "bounds": (_ALPHA_MLE_LO, _ALPHA_MLE_HI),
                "start": float(alpha_start),
                "status": "no retained chain produced a finite path"}
    pooled = np.concatenate(kept)
    extra = {}
    if alpha_skips is not None:
        extra["n_skipped"] = int(alpha_skips[[c for c, _ in retained]].sum())
    if mle_updates is not None:
        for name in ("noninformative", "scale_bound"):
            extra[f"n_{name}"] = sum(mle_updates[c][f"alpha_{name}_updates"]
                                    for c, _ in retained)
    if extra.get("n_skipped", extra.get("n_noninformative", 0)) == pooled.size:
        return {**extra, "est": None, "ci": (None, None), "paths": kept,
                "n_chains": len(kept), "bounds": (_ALPHA_MLE_LO, _ALPHA_MLE_HI),
                "start": float(alpha_start), "status": "no identified alpha updates"}
    lo, hi = (float(x) for x in np.quantile(pooled, [0.025, 0.975]))
    return {**extra, "est": float(np.mean(pooled) if use_mean else np.median(pooled)), "ci": (lo, hi),
            "paths": kept, "n_chains": len(kept),
            "bounds": (_ALPHA_MLE_LO, _ALPHA_MLE_HI),
            "start": float(alpha_start), "status": "ok",
            "point_summary": "mean" if use_mean else "median"}


def _infer_maf_prior(af, alpha, estimate_alpha, m):
    """Resolve the MAF-dependent prior into ``(slab_w, loghet, alpha_start)``.

    Three modes. Flat (``alpha=-1``, no estimation) returns all-None and the
    sampler is bit-identical to one without this option. Fixed returns the
    genome-wide mean-one weights and no ``loghet``, so nothing is re-fitted.
    Estimated returns ``loghet`` -- centred log heterozygosity -- and lets each
    chain re-fit ``alpha`` from its own causal effects every sweep, the way
    bigsnpr's ``use_MLE`` does; ``alpha`` is then the starting value only.
    """
    if estimate_alpha:
        if af is None:
            raise ValueError(
                "estimate_alpha=True requires af, the LD-reference allele "
                "frequency of each variant")
        af = np.asarray(af, dtype=float)
        if af.shape != (m,):
            raise ValueError(f"af must be a finite length-{m} vector")
        if not np.all(np.isfinite(af)) or np.any((af <= 0.0) | (af >= 1.0)):
            raise ValueError(
                "estimating the MAF exponent requires 0 < af < 1 for every "
                "variant; a monomorphic reference frequency has no slab weight")
        start = -1.0 if alpha is None else float(alpha)
        if not np.isfinite(start):
            raise ValueError("alpha must be a finite numeric value")
        start = min(max(start, _ALPHA_MLE_LO), _ALPHA_MLE_HI)
        loghet = np.log(2.0 * af * (1.0 - af))
        if m and _flat_loghet(loghet.min(), loghet.max()):
            raise ValueError("estimate_alpha requires variation in heterozygosity "
                             "2*af*(1-af) across variants; use a fixed alpha")
        loghet = np.ascontiguousarray(loghet - loghet.mean())
        return None, loghet, start
    return _infer_slab_weights(af, alpha, m), None, float(alpha)


def _check_first_checkpoint(stop_min_retained, num_iter):
    """Refuse a stopping rule whose first checkpoint is past the schedule."""
    if stop_min_retained > num_iter:
        raise ValueError(
            f"stop_min_retained ({stop_min_retained}) cannot exceed num_iter "
            f"({num_iter}); the first checkpoint would be past the requested "
            "schedule")


def _infer_slab_weights(af, alpha, m):
    """Normalise fixed MAF weights once genome-wide. A flat prior needs no vector."""
    from .ldpred3 import maf_slab_weights

    alpha = _fixed_maf_alpha(alpha)
    if alpha == -1.0:
        if af is None:
            return None
        # A supplied af with the flat default is almost certainly a caller who
        # expected it to do something; say so rather than ignoring it.
        raise ValueError(
            "af was given with alpha=-1.0 (the flat prior), which ignores it; "
            "pass alpha != -1 for a MAF-dependent prior, or drop af")
    if af is None:
        raise ValueError(
            "alpha != -1 (the MAF-dependent prior) requires af, the LD-reference "
            "allele frequency of each variant")
    af = np.asarray(af, dtype=float)
    if af.shape != (m,):
        raise ValueError(f"af must be a finite length-{m} vector")
    return maf_slab_weights(af, alpha)


#: How often a chain waiting for a core token re-checks ``halt``. A released
#: token is handed over at once; this bounds only the exit latency.
_TOKEN_POLL_SECONDS = 0.05
#: Share of the process memory pool that the extra live chains of an optional
#: token schedule may take (see :func:`_token_chain_extra_bytes`); above it the
#: fixed chain pool keeps running whole chains instead.
_TOKEN_MEMORY_FRACTION = 0.0625
#: Least ideal wall-clock gain (:func:`_token_schedule_gain`) for which an
#: optional token schedule holds its extra chains live. Smaller idle tails keep
#: the fixed pool and its memory: 16 chains on 3, 6 or 9 cores promise 1.125x,
#: and 16 on 6 measured 1.07x.
_TOKEN_MIN_IDEAL_GAIN = 1.15


class _CoreTokens:
    """Counting semaphore of core tokens, granted first come, first served.

    A releasing chain hands its token straight to the longest-waiting chain
    rather than returning it to a pool it could re-take at once. Without that
    hand-off the releasing thread, which still holds the GIL, usually wins:
    a few chains then monopolise the cores and the rest finish in a final
    under-filled wave, the idle tail this schedule exists to remove.
    """

    def __init__(self, n):
        self._lock = threading.Lock()
        self._free = max(1, int(n))
        self._waiting = deque()

    def acquire(self, cancelled):
        """Take a token; False if ``cancelled()`` turns true while waiting."""
        with self._lock:
            if cancelled():
                return False
            if self._free and not self._waiting:
                self._free -= 1
                return True
            granted = threading.Event()
            self._waiting.append(granted)
        while not granted.wait(_TOKEN_POLL_SECONDS):
            if cancelled():
                with self._lock:
                    if not granted.is_set():
                        self._waiting.remove(granted)
                        return False
                self.release()          # granted while giving up: pass it on
                return False
        if cancelled():
            self.release()
            return False
        return True

    def release(self):
        with self._lock:
            if self._waiting:
                self._waiting.popleft().set()
            else:
                self._free += 1


class _GateRead:
    """``allowed_until`` stand-in: ``int(view[0])`` is read before each sweep."""

    __slots__ = ("_gate",)

    def __init__(self, gate):
        self._gate = gate

    def __getitem__(self, index):
        return self._gate._allowed()


class _GateWrite:
    """``sweep_counter`` stand-in: ``view[slot] = n`` follows each sweep."""

    __slots__ = ("_gate",)

    def __init__(self, gate):
        self._gate = gate

    def __setitem__(self, slot, value):
        self._gate._finished(slot, value)


class _ChainSweepGate:
    """One chain's side of the core-token schedule.

    The streamed sampler reads ``allowed_until[0]`` before every sweep and
    stores ``sweep_counter[slot] = it + 1`` after it (see
    ``_gibbs_blocks_stream_sample``); :attr:`allowed_until` and
    :attr:`sweep_counter` stand in for both. The read takes a core token
    unless the chain is parked at the cooperative-stopping barrier; the store
    forwards the count and returns the token. A token is thus held for one
    sweep and its bookkeeping, never while waiting, so a chain parked at the
    checkpoint cannot starve the chains it waits for: the barrier and the
    tokens cannot deadlock. A read that finds the token still held means the
    previous grant did not start a sweep (the sampler parked), so the token
    goes back first. Draws depend only on the chain seed and variant index,
    so this schedule reaches no result.
    """

    def __init__(self, tokens, halt, barrier, counter, limit):
        self._tokens = tokens
        self._halt = halt           # shared int64[1]; nonzero ends every chain
        self._barrier = barrier     # shared allowed_until, or None
        self._counter = counter     # shared per-chain counts, or None
        self._limit = int(limit)    # sweeps in the whole schedule
        self._next = 0              # the sweep this chain runs next
        self._held = False
        self.allowed_until = _GateRead(self)
        self.sweep_counter = _GateWrite(self)

    def _halted(self):
        return int(self._halt[0]) != 0

    def _allowed(self):
        if self._held:
            self.release()
        limit = (self._limit if self._barrier is None
                 else int(self._barrier[0]))
        if self._next >= limit:
            return limit                # parked at the checkpoint: no token
        if self._tokens.acquire(self._halted):
            self._held = True
            return limit
        # Halted while waiting: the sampler sleeps, sees ``halt`` and returns.
        return self._next

    def _finished(self, slot, value):
        if self._counter is not None:
            self._counter[slot] = value
        self._next = int(value)
        self.release()

    def release(self):
        """Return the token if held (idempotent; also run when a chain ends)."""
        if self._held:
            self._held = False
            self._tokens.release()


def _chain_sweep_gate(context):
    """This chain's :class:`_ChainSweepGate`, or None off the token schedule."""
    tokens = context.get("core_tokens")
    if tokens is None:
        return None
    return _ChainSweepGate(
        tokens, context["halt"], context["allowed_until"],
        context["sweep_counter"],
        int(context["burn_in"]) + int(context["num_iter"]))


class _GroupSweepGate:
    """A lockstep group's side of the core-token schedule.

    The group driver holds one token per group sweep and asks only after its
    chains pass the stopping barrier, so a parked group holds none (see
    :class:`_ChainSweepGate`). ``acquire`` returns False once ``halt`` is
    raised while waiting.
    """

    def __init__(self, tokens, halt):
        self._tokens = tokens
        self._halt = halt

    def acquire(self):
        return self._tokens.acquire(lambda: int(self._halt[0]) != 0)

    def release(self):
        self._tokens.release()


def _failed_chain_result(work, context, exc):
    """Record a diverged chain and return its NaN result; re-raise anything else."""
    if not (isinstance(exc, (ValueError, FloatingPointError))
            and "diverged" in str(exc)):
        raise exc
    records = context["update_diagnostics"]
    errors = context.get("chain_errors")
    if errors is not None:
        errors[int(work[3])] = str(exc)
    if records is not None:
        records[int(work[3])].update(status="failed", error=str(exc))
    # Every update, legacy included, marks the chain here so the stopping
    # barrier stops waiting for it; legacy keeps no update records.
    chain_failed = context.get("chain_failed")
    if chain_failed is not None:
        chain_failed[int(work[3])] = 1
    # Drop this chain at QC (non-finite range) rather than failing the
    # whole multi-chain fit -- the same policy as bigsnpr returning NA.
    m = context["beta_hat"].shape[0]
    nan_beta = np.full(m, np.nan)
    nan_path = np.array([np.nan])
    return nan_beta, nan_path, nan_path, None, None


def _chain_run_in_context(work, context):
    """Run a chain against shared inputs, writing only its own slots.

    Each chain owns its counters, failure flag, diagnostics and live rows.
    A halt can wake chains waiting for a core token even on a fixed schedule.
    """
    gate = _chain_sweep_gate(context)
    try:
        return _chain_run_in_context_inner(work, context, gate)
    except (ValueError, FloatingPointError) as exc:
        return _failed_chain_result(work, context, exc)
    finally:
        # A chain that raised mid-sweep still holds its token.
        if gate is not None:
            gate.release()


def _open_chain_sink(w, sample_file):
    """A streamed chain's float32 sample memmap, or None without a file."""
    if sample_file is None:
        return None
    n_saved = _saved_rows(w["num_iter"], w["sample_every"], w["burn_in"],
                          w["burnin_sample_every"])
    return np.lib.format.open_memmap(
        sample_file, mode="w+", dtype=np.float32,
        shape=(n_saved, w["beta_hat"].shape[0]))


def _sink_samples(sink, samp, sample_file):
    """Flush ``sink`` and describe its initialized rows as a file spec."""
    sink.flush()
    used_rows = 0 if samp is None else int(np.asarray(samp).shape[0])
    # Keep the allocated file and expose only its initialized prefix.
    # Rewriting a halted chain would copy draws x M into RAM in every
    # finishing worker at once.
    return _SampleFileSpec(
        os.path.abspath(sample_file), sink.dtype.str,
        tuple(int(x) for x in sink.shape), used_rows=used_rows)


def _close_memmap(arr):
    """Close ``arr``'s file mapping, if it has an open one."""
    if arr is not None:
        mapping = getattr(arr, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()


def _slot_state(ctx, slot):
    """One chain slot's update record and live stopping traces (or None)."""
    def pick(name):
        return None if ctx[name] is None else ctx[name][slot]
    return dict(update_info=pick("update_diagnostics"), live_h2=pick("live_h2"),
                live_p=pick("live_p"), live_k=pick("live_k"))


def _stream_options(w):
    """Sampler keywords both streamed chain runners pass from one context."""
    return dict(
        burn_in=int(w["burn_in"]), num_iter=int(w["num_iter"]),
        h2_bounds=(float(w["lo"]), float(w["hi"])),
        sample_every=int(w["sample_every"]),
        allow_jump_sign=bool(w["allow_jump_sign"]),
        p_a=float(w["p_a"]), p_b=float(w["p_b"]),
        retain_samples=bool(w["estimate_r2"]),
        burnin_sample_every=int(w["burnin_sample_every"] or 0),
        slab_w=w["slab_w"], alpha0=float(w["alpha0"]),
        auto_update=w["auto_update"], variance_prior=w["variance_prior"],
        scale_move=w["scale_move"], mean_ld=w["mean_ld"], halt=w["halt"],
        d8_spans=w.get("d8_spans"), lr8_score_bits=w.get("lr8_score_bits"))


def _chain_group_run_in_context(group, context, *, slot_contexts=None, traits=None):
    """Run one lockstep unit, or a singleton through the separate runner.

    The group counterpart of :func:`_chain_run_in_context` (same ``context``,
    same per-chain results and failure records) through
    :func:`ldpred3._kernels._gibbs_blocks_stream_sample_group`. A diverged
    chain gets its NaN result while the rest of the group runs on. A singleton
    uses :func:`_chain_run_in_context` directly, avoiding four-slot work for
    one chain, and returns a one-item list to keep unit flattening unchanged.
    """
    if len(group) == 1:
        return [_chain_run_in_context(group[0], context)]
    w = context
    if slot_contexts is None:
        slot_contexts = [w] * len(group)
    tokens = w.get("core_tokens")
    gate = None if tokens is None else _GroupSweepGate(tokens, w["halt"])
    sinks = []
    try:
        specs = []
        for (_p, seed, sample_file, slot), owner in zip(group, slot_contexts):
            sinks.append(_open_chain_sink(owner, sample_file))
            slot = int(slot)
            specs.append(dict(
                p=float(_p), seed=int(seed), sample_sink=sinks[-1],
                sweep_slot=slot, sweep_counter=owner["sweep_counter"],
                **_slot_state(owner, slot)))
        outcomes = _gibbs_blocks_stream_sample_group(
            w["blocks"], w["beta_hat"], w["n"], float(w["h2_init"]), specs,
            ncores=int(w["chain_ncores"]), sweep_gate=gate, traits=traits,
            execution_logs=[owner["execution_logs"][work[3]]
                            for owner, work in zip(slot_contexts, group)],
            allowed_until=w["allowed_until"], chain_failed=w["chain_failed"],
            **_stream_options(w))
        results = []
        for work, owner, sink, outcome in zip(group, slot_contexts, sinks, outcomes):
            if isinstance(outcome, BaseException):
                results.append(_failed_chain_result(work, owner, outcome))
                continue
            avg, h2p, pp, samp = outcome
            if sink is not None:
                samp = _sink_samples(sink, samp, work[2])
            results.append((avg, h2p, pp, samp, None))
        return results
    finally:
        for sink in sinks:
            _close_memmap(sink)


def _chain_run_in_context_inner(work, w, gate=None):
    p_init, seed, sample_file, slot = work
    skips = None if w["alpha_skips"] is None else w["alpha_skips"][slot]
    if w["blocks"] is not None:                    # streaming block-diagonal path
        sink = _open_chain_sink(w, sample_file)
        alpha_token = (_MLE_ALPHA_BURN_IN.set(w["burn_in"])
                       if w["loghet"] is not None and w["auto_update"] == "ldpred2-mle"
                       else None)
        try:
            alpha_path = None
            _out = _gibbs_blocks_stream_sample(
                w["blocks"], w["beta_hat"], w["n"], float(w["h2_init"]),
                float(p_init), seed=int(seed), sample_sink=sink,
                ncores=int(w["chain_ncores"]),
                execution_log=w["execution_logs"][slot],
                sweep_counter=(w["sweep_counter"] if gate is None
                               else gate.sweep_counter),
                allowed_until=(w["allowed_until"] if gate is None
                               else gate.allowed_until),
                sweep_slot=int(slot),
                dequant_max_total_bytes=w["dequant_max_total_bytes"],
                loghet=w["loghet"], alpha_skips=skips, **_stream_options(w),
                **_slot_state(w, int(slot)))
            if len(_out) == 5:
                avg, h2p, pp, samp, alpha_path = _out
            else:
                avg, h2p, pp, samp = _out
            if sink is not None:
                samp = _sink_samples(sink, samp, sample_file)
        finally:
            if alpha_token is not None:
                _MLE_ALPHA_BURN_IN.reset(alpha_token)
            _close_memmap(sink)
    else:
        try:
            out = _gibbs_kernel_sample_jit(
                w["corr"], w["beta_hat"], w["n"], float(w["h2_init"]),
                float(p_init), int(w["burn_in"]), int(w["num_iter"]),
                float(w["lo"]), float(w["hi"]), int(seed),
                int(w["sample_every"]), bool(w["allow_jump_sign"]),
                float(w["p_a"]), float(w["p_b"]),
                # slab_w scales the causal slab variance (the MAF-dependent
                # alpha / S prior); inclusion stays one shared p.
                _as_slab_weights(w["slab_w"], w["beta_hat"].shape[0]),
                # loghet is a length-m vector when the exponent is
                # estimated and a length-1 placeholder otherwise: the
                # compiled kernel needs a concrete array type either way.
                (w["loghet"] if w["loghet"] is not None else np.zeros(1)),
                bool(w["loghet"] is not None), float(w["alpha0"]),
                bool(w["estimate_r2"]), skips)
        except (ZeroDivisionError, OverflowError) as exc:
            # As on the streamed path: this chain is dropped, not the fit.
            raise _degenerate_conditional_error() from exc
        avg, h2p, pp, samp, alpha_path = out
    if sample_file is not None and not isinstance(samp, _SampleFileSpec):
        samp = _spill_chain_samples(samp, sample_file)
    return avg, h2p, pp, samp, alpha_path


def _infer_threads_available():
    """Whether dense chains can safely run concurrently in shared memory."""
    return _active_nogil_dispatcher(_gibbs_kernel_sample_jit)


def _infer_block_threads_available():
    """Whether streamed-block sweeps release the GIL for shared-LD threads."""
    return (_active_nogil_dispatcher(_gibbs_one_sweep_jit)
            and _active_nogil_dispatcher(_gibbs_one_sweep_lowrank_jit))


def _report_chains(progress, done, total):
    """Emit one chain-completion event, or nothing when unreported.

    The fallback unit for legacy dense input, whose whole chain is one
    compiled call; :func:`_report_sweeps` serves every input with a counter.
    """
    if progress is None:
        return
    progress({"step": "auto-infer Gibbs chains", "done": int(done),
              "total": int(total), "unit": "chain", "phase": "fit"})


def _report_sweeps(progress, counter, sweeps_each, chains_done, n_chains):
    """Emit one sweep-level event pooled over every chain.

    ``counter`` holds each chain's finished-sweep count, so its sum against
    ``n_chains * sweeps_each`` advances even while every chain is mid-run.
    Called from the dispatching thread, never a chain, so callbacks need no
    locking.
    """
    if progress is None:
        return
    total = int(n_chains) * int(sweeps_each)
    progress({"step": "auto-infer Gibbs sweeps",
              "done": min(int(counter.sum()), total), "total": total,
              "unit": "sweep", "phase": "fit",
              "chains_done": int(chains_done), "chains_total": int(n_chains)})


def _report_r2_progress(progress, done, total):
    """Announce predictive-R2 cross-product progress by LD block.

    This step takes minutes at genome scale; per-block work varies with k, so
    the percentage is approximate.
    """
    if progress is not None and total:
        progress({"step": "compute cross-draw R\u00b2 diagnostics",
                  "phase": "postprocess", "done": int(done),
                  "total": int(total), "unit": "LD block"})


def _report_postprocess(progress, step):
    """Announce a post-sampler step as a phase boundary.

    Chain filtering and the r2 diagnostic can take well over a minute at genome
    scale, so a finished sweep counter is not left on screen meanwhile.
    """
    if progress is not None:
        progress({"step": str(step), "phase": "postprocess"})


#: How often the dispatching thread stops waiting to report progress. Chains
#: run for minutes, so this is a cheap clock read against a long sleep.
_CHAIN_TICK_SECONDS = 1.0


def _infer_block_threads_per_chain(ncores, n_chains, threaded_chains,
                                   streaming):
    """Numba threads each streamed chain may use for its block sweeps.

    Chains take the core budget first (one per concurrently running chain);
    cores left over go to the fused, thread-count-invariant block sweep inside
    each chain, as :func:`ldpred3._funct_sweep._funct_execution` does for
    funct. Concurrent parallel regions need a thread-safe Numba layer (OpenMP
    or TBB); under workqueue, concurrent chains keep one thread each.
    """
    if not streaming or not HAVE_NUMBA:
        return 1
    import numba
    budget = min(int(ncores), int(numba.config.NUMBA_NUM_THREADS))
    workers = min(int(n_chains), budget) if threaded_chains else 1
    threads = max(1, budget // max(1, workers))
    if threads > 1 and workers > 1:
        numba.get_num_threads()          # resolve the backend before chains start
        if numba.threading_layer() not in ("omp", "tbb"):
            return 1
    return threads


def _run_chain_threads(work, ncores, context, on_done=None, on_tick=None,
                       tick_seconds=None, max_workers=None, order=None,
                       runner=None, chain_counts=None):
    """Run chains against one shared read-only context in a thread pool.

    Results come back in input order, so pooling does not depend on
    scheduling. ``on_done`` (once per finished chain) and ``on_tick`` (every
    ``tick_seconds``, default about a second) run **on the calling thread**,
    never a pool worker, so reporters need no locking; waiting with a timeout
    rather than draining ``as_completed`` is what allows mid-chain reports. If
    the dispatcher leaves early (a chain raised, or an interrupt) it raises
    ``halt`` first, so chains parked at the stopping barrier return.
    ``max_workers`` defaults to ``min(ncores, len(work))``; the core-token
    schedule raises it to every chain. ``order`` is the first-in first-out
    submission order (a permutation of ``work`` indices); it never changes a
    chain's result. ``runner`` (default :func:`_chain_run_in_context`) runs
    one work item; with lockstep groups, ``chain_counts[i]`` chains finish
    with item ``i``.
    """
    import contextvars
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    tick = (_CHAIN_TICK_SECONDS if tick_seconds is None
            else float(tick_seconds))
    if max_workers is None:
        max_workers = min(int(ncores), len(work))
    with ThreadPoolExecutor(max_workers=int(max_workers)) as executor:
        submit = range(len(work)) if order is None else [int(i) for i in order]
        if sorted(submit) != list(range(len(work))):
            raise ValueError("order must be a permutation of the chain indices")
        run = _chain_run_in_context if runner is None else runner
        # Each chain runs in a copy of the caller's context, so context
        # variables the caller set (_underdispersion_reported) reach it.
        futures = {executor.submit(contextvars.copy_context().run, run,
                                   work[index], context): index
                   for index in submit}
        results = [None] * len(work)
        pending, finished = set(futures), 0
        try:
            while pending:
                done, pending = wait(
                    pending, timeout=tick,
                    return_when=FIRST_COMPLETED)
                for future in done:
                    index = futures[future]
                    results[index] = future.result()
                    finished += (1 if chain_counts is None
                                 else int(chain_counts[index]))
                    if on_done is not None:
                        on_done(finished)
                if on_tick is not None:
                    on_tick(finished)
        except BaseException:
            # Leaving the executor block joins every worker. Chains parked
            # at the cooperative-stopping barrier wait for a dispatcher
            # tick that will never come once this loop is gone, so release
            # them: an error in one chain, or Ctrl-C here, must surface as
            # an exception rather than a hang.
            halt = context.get("halt")
            if halt is not None:
                halt[0] = 1
            for future in futures:
                future.cancel()
            raise
        return results


def _token_chain_extra_bytes(blocks, m, n_chains, workers, arena_bytes, *,
                             estimate_alpha=False):
    """Extra resident bytes when every chain is live instead of ``workers``.

    Each streamed chain holds float64 current effects, running mean and,
    unless every block is low-rank, the ``R beta`` accumulator: 24 bytes per
    variant, 16 on an all-low-rank cover. Fixed slab weights are shared;
    estimating alpha adds a private 8-byte weight per variant. Low-rank blocks add
    their factor scores (8 bytes per rank) and LR8 widening its arena
    (``arena_bytes``, the per-chain split of the fixed process budget).
    """
    lowrank = [R for R, _ in blocks if isinstance(R, LowRankLD)]
    per_chain = (16 if lowrank and len(lowrank) == len(blocks) else 24) * int(m)
    if estimate_alpha:
        per_chain += 8 * int(m)
    per_chain += 8 * sum(int(np.asarray(R.U).shape[1]) for R in lowrank)
    if any(R.is_int8 for R in lowrank):
        per_chain += int(arena_bytes or 0)
    return max(0, int(n_chains) - int(workers)) * per_chain


def _token_schedule_gain(n_chains, workers):
    """Ideal wall clock of whole-chain waves over token sharing.

    Waves of ``workers`` chains take ``ceil(n_chains / workers)`` chain
    lengths; sharing ``workers`` cores sweep by sweep takes
    ``n_chains / workers``.
    """
    n_chains, workers = int(n_chains), int(workers)
    return -(-n_chains // workers) * workers / n_chains


def _token_schedule_fits(extra_bytes):
    """Whether the optional token schedule's extra live chains fit in memory."""
    from ._memory_guard import available_memory_bytes
    available = available_memory_bytes()
    return (available is None
            or int(extra_bytes) <= _TOKEN_MEMORY_FRACTION * int(available))


def _select_chains_with_provenance(ranges, qc, qc_frac, qc_quantile):
    """Select chains and describe the relative ``|R @ beta|`` range filter.

    ``ranges[c] = max(|R @ beta_c|) - min(|R @ beta_c|)``, already NaN for a
    chain that failed fitted-effect validation. Absolute fitted marginal
    effects are allele-invariant, so the selection cannot depend on which
    allele is counted. With ``qc`` on and a positive largest finite range, the
    threshold is ``qc_frac * quantile(finite ranges, qc_quantile)`` (NumPy
    linear interpolation) and chains with a strictly larger range are kept.
    The rule is LDpred2-auto's, applied to absolute rather than signed fitted
    effects: a chain whose fitted marginal effects have collapsed
    towards zero is dropped even if it is finite. Apply
    the threshold only with at least two survivors; otherwise retain all
    finite chains. If none is finite, return all so the caller reports failure.
    ``selection_reason`` names the branch taken.
    """
    ranges = np.asarray(ranges, dtype=float)
    finite = np.isfinite(ranges)
    computed_threshold = None
    threshold = None
    n_above = None
    reason = "no_finite_ranges"
    if not finite.any():
        keep = np.arange(ranges.shape[0])
    else:
        keep = np.where(finite)[0]
        if not qc:
            reason = "qc_disabled"
        elif ranges[finite].max() <= 0:
            reason = "nonpositive_finite_max"
        else:
            computed_threshold = float(
                qc_frac * np.quantile(ranges[finite], qc_quantile))
            candidate = np.where(
                finite & (ranges > computed_threshold))[0]
            n_above = int(candidate.size)
            if candidate.size >= 2:
                keep = candidate
                threshold = computed_threshold
                reason = "relative_range_threshold"
            else:
                reason = "fewer_than_two_above_threshold"
    retained = np.zeros(ranges.shape[0], dtype=bool)
    retained[keep] = True
    provenance = {
        "metric": "range_of_abs_fitted_marginal_effects_R_beta",
        "enabled": bool(qc),
        "qc_frac": float(qc_frac),
        "qc_quantile": float(qc_quantile),
        "threshold_applied": threshold is not None,
        "threshold": threshold,
        "computed_threshold": computed_threshold,
        "selection_reason": reason,
        "n_started": int(ranges.size),
        "n_finite": int(np.count_nonzero(finite)),
        "n_above_threshold": n_above,
        "n_retained": int(keep.size),
        "ranges": ranges.copy(),
        "finite": finite.copy(),
        "retained": retained,
        "rhat_conditional_on": "retained",
    }
    return keep, provenance


#: Default chain count for multi-chain inference. The CLI's ``--infer`` route
#: and ``run_ldpred3_prs(infer=True)`` use it when ``auto_chains`` stays at 1.
DEFAULT_INFER_CHAINS = 16


def _finish_inference(fit, completed=None):
    """Resume a prepared fit through its usual chain selection and posterior summaries."""
    try:
        fit.send(completed)
    except StopIteration as done:
        return done.value
    raise RuntimeError("unexpected second chain dispatch in auto inference")


def _single_inference(steps):
    """Ordinary fits dispatch their own chains. A paired fit supplies the finished chains."""
    @wraps(steps)
    def single(*args, **kwargs):
        with closing(steps(*args, **kwargs)) as fit:
            next(fit)
            return _finish_inference(fit)
    single.__kwdefaults__ = steps.__kwdefaults__
    return single


@_single_inference
def ldpred3_auto_infer(corr, beta_hat, n_eff, *, n_chains=DEFAULT_INFER_CHAINS, n_ref=None,
                       p_init_range=(1e-5, 0.1), h2_init=0.1,
                       burn_in=DEFAULT_AUTO_BURN_IN, num_iter=DEFAULT_AUTO_NUM_ITER,
                       sample_every=None, ncores=1,
                       allow_jump_sign=True,
                       shrink_corr=1.0, h2_bounds=(1e-4, 1.0), p_prior=(1.0, 1.0),
                       qc=True, qc_frac=0.95, qc_quantile=0.95, seed=None,
                       progress=None, af=None, alpha=-1.0,
                       estimate_alpha=False, auto_update=DEFAULT_AUTO_UPDATE,
                       variance_prior=None, scale_move=True, diagnose_null=False,
                       _estimate_r2=True, lr8_score_bits=None,
                       keep_draws=0, _keep_draws_on_disk=False,
                       burnin_sample_every=0, r2_shift_lag=1,
                       r2_window_sweeps=100,
                       stop_on_convergence=False, stop_check_every=50,
                       stop_min_retained=DEFAULT_STOP_MIN_RETAINED, stop_max_rhat=1.01,
                       stop_min_ess_bulk=100, stop_min_ess_tail=100,
                       stop_max_rel_mcse=0.10, finite_ld=None,
                       finite_ld_options=None):
    """Infer h2 and p, with signed cross-draw diagnostics, using auto chains.

    Schedule, stopping and interpretation: docs/inference.md.

    Parameters
    ----------
    corr : ndarray (m, m) or list of (R, idx)
        Dense LD or streaming ``(R, index)`` blocks tiling ``0..m-1``.
    beta_hat : array_like (m,)
        Standardized marginal GWAS effects.
    n_eff : array_like or float
        Sample size, scalar or per variant, retained unchanged. Unequal N on
        correlated variants uses approximate coordinate updates; the policy is
        recorded in ``auto_update.n_eff_policy``.
    n_ref : int or None
        Sample count used to estimate LD. When known, the result records the
        fitted GWAS/reference N ratios for the finite-reference advisory in
        ``assess_convergence``. Leave unset for population LD or unknown N.
    lr8_score_bits : {8, 16} or None
        Select native Rust sweeps for D8, D32 and contiguous LR8. The value
        controls the working LR8 projection precision. Fixed-slab chains can
        share LD rows in groups of up to four.
    n_chains : int, default 16
        Chains started from log-spaced initial p. The count matters mainly for
        chain selection: the filter compares each chain's ``|R @ beta|`` range
        against a cross-chain quantile.
    p_init_range : (lo, hi), default (1e-5, 0.1)
        Log-spaced initial polygenicities, one per chain. Does not cap sampled
        p. Ranges up to 1 are supported for sensitivity checks.
    h2_init : float, default 0.1
        Initial heritability shared by all chains.
    af : array_like (m,) or None, default None
        LD-reference allele frequencies in variant order. Required for a
        non-flat or estimated MAF exponent.
    alpha : float, default -1.0
        Fixed MAF exponent, or its starting value when estimated. The slab
        variance is proportional to ``(2*af*(1-af))**(1+alpha)``.
    estimate_alpha : bool, default False
        Re-estimate alpha during sampling. ``independent-gibbs`` requires fixed alpha
        (``estimate_alpha=False``).
    burn_in, num_iter : int, default 300 and 700
        Per-chain burn-in and retained sweeps. Check scalar mixing when
        interpreting the posterior summaries.
    sample_every : int or None, default None
        Retained sweeps between the effect states saved for the r2 diagnostic and
        ``keep_draws``. None means 5, widened to ``num_iter // 40`` from 240
        retained sweeps so that a chain saves 40 to 47 states. ``keep_draws``
        caps the widening so the chains together save at least that many
        states; ``stop_on_convergence`` keeps 5. Scalar h2/p paths,
        summaries, ``rhat`` and ``mixing`` use every sweep.
    diagnose_null : bool, default False
        Record a near-null projection audit in
        ``chain_filter['effect_geometry']`` (blocks of at most 512; larger
        blocks unassessed). See ``diagnostics.ld_null_space``.
    burnin_sample_every : int, default 0
        If positive (streamed input only), store one effect state per this
        many burn-in sweeps. Feeds traces only, never pooled estimates.
    keep_draws : int, default 0
        Retain this many pooled post-burn-in effect draws on the result as
        ``effect_draws``. Posterior reading requires the independent-Gibbs
        model and valid LD; no interval calibration is established. See
        docs/posterior-bundle.md.
    r2_shift_lag : int, default 1
        Separation, in saved samples, between paired draws of the per-chain
        LD-product diagnostic series.
    r2_window_sweeps : float, default 100
        Trailing window, in sweeps, averaged into each point of that series.
    progress : callable or None
        Called from the calling thread with event dicts. Never changes a result.
    ncores : int, default 1
        Maximum concurrent chains. Results do not depend on it; see
        docs/inference.md Table 1.
    allow_jump_sign : bool, default True
        False zeros sign-flipping draws. That heuristic changes the sampling
        distribution and can bias p.
    shrink_corr : float, default 1.0
        Dense off-diagonal LD shrinkage; one means none.
    h2_bounds : (float, float)
        Legacy clamp for per-sweep h²; rejected by the other updates.
    p_prior : (float, float), default (1.0, 1.0)
        ``Beta(a+n_causal, b+m-n_causal)`` update. At low power absolute p is
        prior-sensitive. MLE requires ``(1, 1)``.
    auto_update : {"legacy", "ldpred2-mle", "independent-gibbs"}
        Hyperparameter update. Shared LD sweeps; R RNG streams are not
        reproduced.
    variance_prior : (shape, rate) or None
        Independent Gibbs only. None resolves to ``(2, 0.01/m)``.
    scale_move : bool, default True
        With independent Gibbs and constant N within each block, end each
        sweep with the joint ``(beta, v)`` scale move of :func:`ldpred3.ldpred3_auto`.
    qc : bool, default True
        Apply the relative fitted-range chain filter. Fitted-effect validation
        runs regardless.
    qc_frac, qc_quantile : float, default 0.95 and 0.95
        Retain fitted-effect ranges above
        ``qc_frac*quantile(ranges, qc_quantile)`` when two survive.
    seed : int or None
        Root of the ``SeedSequence`` seeding the chains. None is irreproducible.
    stop_on_convergence : bool, default False
        Halt all chains at a shared checkpoint once the ``stop_*`` targets for
        h2 and p are met. Requires the streaming sampler and ``ncores >= 2``.
        Checkpoints are logged in ``sampling["checkpoints"]``.
    stop_check_every, stop_min_retained : int
        Checkpoint spacing and earliest stopping length (even, ignored unless
        stopping is enabled).
    stop_max_rhat, stop_min_ess_bulk, stop_min_ess_tail, stop_max_rel_mcse
        Mixing targets. ESS floors are per contributing chain.
    finite_ld : ldpred3.finite_ld.FiniteLD or None, default None
        Experimental finite-reference adjustment. It supplies the LD, so
        pass ``corr=None`` and leave ``shrink_corr`` at 1. The fit uses its
        regularised blocks and a reduced fitting N per block; the record,
        with the original N, is ``result.finite_ld``. ``finite_reference``
        still compares the original N with the reference size.
    finite_ld_options : dict or None, default None
        Keyword arguments for :meth:`FiniteLD.adjust_univariate`:
        ``effect_moment``, ``risk`` and ``local_signal``.

    Returns
    -------
    InferResult
        Nominal within-model intervals, including ``fixed_score_r2`` for
        eligible independent-Gibbs fits. Signed cross-draw r2 may be negative.
        ``chain_filter`` records chain selection; scalar summaries and
        ``rhat`` are conditional on its retained mask.
    """
    if lr8_score_bits is not None:
        from ._rust import require_rust, supports_blocks
        require_rust(lr8_score_bits)
    n_chains = _integer_at_least("n_chains", n_chains, 2)
    if n_ref is not None:
        n_ref = _integer_at_least("n_ref", n_ref, 1)
    from ._auto_updates import validate_auto_update
    validate_auto_update(auto_update, variance_prior,
                         estimate_alpha=estimate_alpha, p_prior=p_prior)
    if not isinstance(scale_move, (bool, np.bool_)):
        raise ValueError("scale_move must be a boolean")
    burn_in = _integer_at_least("burn_in", burn_in, 0)
    num_iter = _integer_at_least("num_iter", num_iter, 1)
    if sample_every is not None:
        sample_every = _integer_at_least("sample_every", sample_every, 1)
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable or None, got "
                        f"{type(progress).__name__}")
    ncores = _integer_at_least("ncores", ncores, 1)

    try:
        p_lo, p_hi = (float(x) for x in p_init_range)
    except (TypeError, ValueError):
        raise ValueError("p_init_range must contain exactly two numbers") from None
    if not (np.isfinite(p_lo) and np.isfinite(p_hi)
            and 0.0 < p_lo <= p_hi <= 1.0):
        raise ValueError("p_init_range must satisfy 0 < lower <= upper <= 1")
    _check_h2_p(h2=h2_init)

    lo, hi = _validate_h2_bounds(h2_bounds, h2_init)
    if auto_update != "legacy" and (lo, hi) != (1e-4, 1.0):
        raise ValueError("h2_bounds only applies to auto_update='legacy'; new "
                         "methods estimate slab variance independently of realized h2")

    try:
        p_a, p_b = (float(x) for x in p_prior)
    except (TypeError, ValueError):
        raise ValueError("p_prior must contain exactly two numbers") from None
    if (not np.isfinite(p_a) or not np.isfinite(p_b)
            or p_a <= 0.0 or p_b <= 0.0):
        raise ValueError("p_prior=(a, b) must be positive (an improper a<=0 "
                         "prior can collapse p to 0)")
    try:
        shrink_corr = float(shrink_corr)
        qc_frac = float(qc_frac)
        qc_quantile = float(qc_quantile)
    except (TypeError, ValueError):
        raise ValueError("shrink_corr, qc_frac and qc_quantile must be numbers") from None
    if not np.isfinite(shrink_corr) or not 0.0 <= shrink_corr <= 1.0:
        raise ValueError("shrink_corr must be in [0, 1]")
    if not np.isfinite(qc_frac) or not 0.0 <= qc_frac <= 1.0:
        raise ValueError("qc_frac must be in [0, 1]")
    if not np.isfinite(qc_quantile) or not 0.0 <= qc_quantile <= 1.0:
        raise ValueError("qc_quantile must be in [0, 1]")
    _validate_boolean_controls(stop_on_convergence=stop_on_convergence,
                               allow_jump_sign=allow_jump_sign, diagnose_null=diagnose_null)
    burnin_sample_every = _integer_at_least("burnin_sample_every", burnin_sample_every, 0)
    r2_shift_lag = _integer_at_least("r2_shift_lag", r2_shift_lag, 1)
    r2_window_sweeps = _finite_control("r2_window_sweeps", r2_window_sweeps)
    if r2_window_sweeps <= 0:
        raise ValueError("r2_window_sweeps must be positive")
    stop_on_convergence = bool(stop_on_convergence)
    stop_check_every = _integer_at_least("stop_check_every", stop_check_every, 2)
    stop_min_retained = _integer_at_least(
        "stop_min_retained", stop_min_retained, 4)
    if stop_check_every % 2 or stop_min_retained % 2:
        raise ValueError("stop_check_every and stop_min_retained must be even")
    stop_max_rhat = _finite_control("stop_max_rhat", stop_max_rhat, lower=1.0)
    stop_min_ess_bulk = _finite_control(
        "stop_min_ess_bulk", stop_min_ess_bulk, lower=1.0)
    stop_min_ess_tail = _finite_control(
        "stop_min_ess_tail", stop_min_ess_tail, lower=1.0)
    stop_max_rel_mcse = _finite_control(
        "stop_max_rel_mcse", stop_max_rel_mcse, lower=0.0)
    if stop_on_convergence:
        _check_first_checkpoint(stop_min_retained, num_iter)
    keep_draws = _integer_at_least("keep_draws", keep_draws, 0)
    sample_every_auto = sample_every is None
    sample_every = _resolve_sample_every(
        sample_every, num_iter, keep_draws=keep_draws, n_chains=n_chains,
        stop_on_convergence=stop_on_convergence)

    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    m = beta_hat.shape[0]
    # MAF-dependent slab prior, normalised once genome-wide (_infer_slab_weights).
    slab_w, loghet, alpha_start = _infer_maf_prior(af, alpha, estimate_alpha, m)
    if auto_update == "ldpred2-mle" and loghet is not None:
        # The factor-two MLE variance bounds live in raw heterozygosity
        # coordinates. Centering is harmless for an unbounded likelihood,
        # but not for those bounds when alpha changes.
        loghet = np.ascontiguousarray(np.log(2.0 * np.asarray(af) * (1.0-np.asarray(af))))
    if m == 0:
        raise ValueError("beta_hat must contain at least one variant")
    blocks = None
    mean_ld = 1.0
    finite_ld_record = None
    n = _as_n_vector(n_eff, m)
    n_input = n
    if finite_ld_options is not None and finite_ld is None:
        raise ValueError("finite_ld_options requires finite_ld")
    if finite_ld is not None:
        from .finite_ld import FiniteLD
        if not isinstance(finite_ld, FiniteLD):
            raise TypeError(
                "finite_ld must be a ldpred3.finite_ld.FiniteLD instance")
        if corr is not None:
            raise ValueError(
                "finite_ld supplies the LD; pass corr=None with finite_ld")
        if shrink_corr != 1.0:
            raise ValueError(
                "finite_ld already regularises the LD; leave shrink_corr at 1")
        if finite_ld.m != m:
            raise ValueError("finite_ld must cover the same variants as beta_hat")
        finite_ld = finite_ld.with_n_ref(n_ref)
        n_ref = finite_ld.n_ref
        adjusted_blocks, n_fit, finite_ld_record = finite_ld.adjust_univariate(
            beta_hat, n, **dict(finite_ld_options or {}))
        validated = _validate_blocks(adjusted_blocks, m, contiguous=True,
                                     ncores=ncores)
        if auto_update == "ldpred2-mle":
            from .ldsc import _mean_ld_score
            mean_ld = _mean_ld_score(validated)
        blocks = _prep_blocks(validated, shrink_corr)
        corr = None
        n = n_fit
    elif isinstance(corr, (list, tuple)):        # (R, idx) blocks
        # Kernels use idx[0]+offset, so require contiguous exact coverage.
        validated = _validate_blocks(corr, m, contiguous=True, ncores=ncores)
        if auto_update == "ldpred2-mle":
            from .ldsc import _mean_ld_score
            mean_ld = _mean_ld_score(validated)
        blocks = _prep_blocks(validated, shrink_corr)
    else:
        arr = np.asarray(corr)
        # Avoid abs overflow for unsupported signed-integer correlation arrays.
        if (np.issubdtype(arr.dtype, np.signedinteger)
                and arr.dtype != np.int8
                and (np.any(arr < -1) or np.any(arr > 1))):
            raise ValueError("LD correlations must lie in [-1, 1]")
        _validate_ld_shape(corr, m)
        if auto_update != "legacy" or lr8_score_bits is not None:
            if auto_update == "ldpred2-mle":
                from .ldsc import _mean_ld_score
                mean_ld = _mean_ld_score([(corr, np.arange(m))])
            # Reuse the same streaming sweep for dense and compact inputs;
            # legacy keeps its original compiled RNG and dispatch unchanged.
            blocks = _prep_blocks([(corr, np.arange(m))], shrink_corr)
        else:
            corr = _prep_corr(corr, shrink_corr)
    from ._sample_size import _sample_size_policy
    from ._likelihood import _check_summary_support
    working_blocks = blocks if blocks is not None else [(corr, np.arange(m))]
    n_policy = _sample_size_policy(n, working_blocks)
    support_minima = {}
    summary_support = (_check_summary_support(
        working_blocks, beta_hat, n=n, dense_minima=support_minima)
        if auto_update == "independent-gibbs" else None)
    if burnin_sample_every and blocks is None:
        raise ValueError("burnin_sample_every requires the streaming block "
                         "path; pass blocks, or leave it 0 for retained-only "
                         "predictive samples")
    want_draws = bool(_estimate_r2) or keep_draws > 0

    # Log-spaced starts, both ends included, so agreement tests that they are
    # forgotten. Record the root entropy so unseeded fits can be replayed.
    p_inits = np.exp(np.linspace(np.log(p_lo), np.log(p_hi), n_chains))
    if seed is None:
        seed = np.random.SeedSequence().entropy
    seeds = deterministic_chain_seeds(seed, n_chains).tolist()
    update_diagnostics = ([{"status": "pending"} for _ in range(n_chains)]
                          if auto_update != "legacy" else None)
    execution_logs = [{} for _ in range(n_chains)]
    chain_errors = [None] * n_chains

    # Predictive r2 and kept draws read the saved states of every chain,
    # K * S * M float32 values, from per-chain .npy files under one
    # temporary directory (streamed chains write a memmap sink directly; dense
    # chains spill their buffer on return) and are read back memory-mapped.
    # The preflight checks RAM and scratch before any chain starts; the
    # directory is removed in the ``finally`` below, even on failure.
    sample_tmp = (tempfile.TemporaryDirectory(prefix="ldpred3-infer-")
                  if want_draws else None)
    try:
        if sample_tmp is not None:
            _infer_r2_resource_preflight(
                m, n_chains, num_iter, sample_every, ncores,
                dense=blocks is None, scratch_path=sample_tmp.name,
                burn_in=burn_in, burnin_sample_every=burnin_sample_every,
                estimate_r2=bool(_estimate_r2))
        sample_files = ([os.path.join(sample_tmp.name, f"chain-{i}.npy")
                         for i in range(n_chains)]
                        if sample_tmp is not None else [None] * n_chains)
        sweeps_each = int(burn_in) + int(num_iter)
        work = list(zip(p_inits, seeds, sample_files, range(n_chains)))
        # Lockstep (docs/inference.md): chain c runs in slot c % 4 of group
        # c // 4, so its result depends on its index alone; groups are then
        # the scheduled unit below.
        all_rust = lr8_score_bits is not None and supports_blocks(blocks)
        if lr8_score_bits is not None:
            from . import _kernels
            can_group = (all_rust and _kernels._INFER_LOCKSTEP
                         and _kernels._env_switch_on("LDPRED3_INFER_LOCKSTEP"))
        else:
            can_group = blocks is not None and _lockstep_eligible(blocks)
        lockstep = n_chains > 1 and loghet is None and can_group
        unit_size = _LOCKSTEP_SLOTS if lockstep else 1
        units = ([work[i:i + unit_size] for i in range(0, n_chains, unit_size)]
                 if lockstep else work)
        n_units = len(units)
        use_threaded_chains = (
            ncores > 1 and n_chains > 1
            and (_infer_threads_available() if blocks is None
                 else all_rust or _infer_block_threads_available()))
        allowed_until = halt = live_h2 = live_p = live_k = None
        stop_state = {"reason": "disabled", "checkpoints": []}
        if stop_on_convergence:
            if blocks is None:
                raise ValueError(
                    "stop_on_convergence requires the streaming block sampler; "
                    "legacy dense compiled chains cannot halt between sweeps")
            if not use_threaded_chains:
                raise ValueError(
                    "stop_on_convergence needs concurrent GIL-releasing chain "
                    "threads (ncores>=2 and GIL-releasing streaming kernels)")
            stop_state["reason"] = "max_iter"
            allowed_until = np.array(
                [int(burn_in) + int(stop_min_retained)], dtype=np.int64)
            halt = np.zeros(1, dtype=np.int64)
            live_h2 = np.full((n_chains, sweeps_each), np.nan)
            live_p = np.full((n_chains, sweeps_each), np.nan)
            live_k = (np.full((n_chains, sweeps_each), -1, dtype=np.int64)
                      if auto_update == "independent-gibbs" else None)
        chain_failed = (np.zeros(n_chains, dtype=np.int8)
                        if halt is not None else None)
        # Mid-chain sweep counts: streamed blocks only, and only when someone
        # listens or cooperative stopping needs checkpoints.
        counter = (np.zeros(n_chains, dtype=np.int64)
                   if ((progress is not None and blocks is not None)
                       or halt is not None) else None)
        # Each streamed chain owns one LR8 widening arena. Split the fixed
        # process budget over the configured chains, rather than over whichever
        # subset happens to run concurrently. That keeps widening versus the
        # direct-int8 fallback independent of ``ncores`` (a scheduling choice)
        # while bounding every possible concurrent subset by the same cap.
        dequant_budget = (
            _LR8_DEQUANTISE_MAX_TOTAL_BYTES // n_chains
            if blocks is not None else None)
        chain_workers = min(int(ncores), n_units)
        if (lockstep and use_threaded_chains and not stop_on_convergence
                and chain_workers > 1):
            # Each running group holds four chains live. Where those chains,
            # beyond the per-chain pool's, would not fit, fewer groups run
            # with more threads each.
            if not _token_schedule_fits(_token_chain_extra_bytes(
                    blocks, m, min(n_chains, unit_size * chain_workers),
                    min(int(ncores), n_chains), 0)):
                chain_workers = max(1, min(n_units, int(ncores) // unit_size))
        chain_ncores = (max(1, ncores // chain_workers) if all_rust
                        else _infer_block_threads_per_chain(
                            ncores, chain_workers, use_threaded_chains, blocks is not None))
        # Core tokens (docs/inference.md Table 1): a fixed pool of whole chains
        # (or groups) leaves a last-wave idle tail when the workers do not
        # divide them, and a stopping checkpoint cannot wait for unstarted
        # chains. Without stopping, the tokens must also promise
        # _TOKEN_MIN_IDEAL_GAIN and fit.
        use_core_tokens = bool(
            use_threaded_chains and blocks is not None
            and chain_workers < n_units
            and (stop_on_convergence or n_units % chain_workers))
        if use_core_tokens and not stop_on_convergence:
            use_core_tokens = (
                _token_schedule_gain(n_units, chain_workers)
                >= _TOKEN_MIN_IDEAL_GAIN
                and _token_schedule_fits(_token_chain_extra_bytes(
                    blocks, m, n_chains, unit_size * chain_workers,
                    0 if lockstep else dequant_budget,
                    estimate_alpha=loghet is not None)))
        chain_halt = halt
        if use_threaded_chains and blocks is not None and chain_halt is None:
            # Waiting chains poll this, so an error or interrupt in the
            # dispatcher can release them (see _run_chain_threads).
            chain_halt = np.zeros(1, dtype=np.int64)
        alpha_skips = (np.zeros((n_chains, 1), dtype=np.int64)
                       if loghet is not None and auto_update == "legacy" else None)
        # Shared read-only by every chain; see _chain_run_in_context.
        context = dict(
            corr=corr if blocks is None else None, beta_hat=beta_hat, n=n,
            h2_init=float(h2_init), burn_in=int(burn_in),
            num_iter=int(num_iter), lo=float(lo), hi=float(hi),
            sample_every=int(sample_every),
            allow_jump_sign=bool(allow_jump_sign), blocks=blocks, p_a=p_a,
            d8_spans=_prepare_d8_spans((R for R, _ in blocks), burn_in + num_iter) if blocks else {},
            p_b=p_b, estimate_r2=bool(want_draws), sweep_counter=counter,
            dequant_max_total_bytes=dequant_budget,
            burnin_sample_every=burnin_sample_every, slab_w=slab_w,
            loghet=loghet, alpha0=alpha_start, auto_update=auto_update, alpha_skips=alpha_skips,
            variance_prior=variance_prior, mean_ld=mean_ld,
            scale_move=scale_move,
            update_diagnostics=update_diagnostics,
            execution_logs=execution_logs, lr8_score_bits=lr8_score_bits,
            chain_errors=chain_errors,
            allowed_until=allowed_until, halt=chain_halt, live_h2=live_h2,
            live_p=live_p, live_k=live_k, chain_ncores=chain_ncores,
            chain_failed=chain_failed,
            core_tokens=(_CoreTokens(chain_workers) if use_core_tokens
                         else None))

        def report(chains_done):
            if counter is None:
                _report_chains(progress, chains_done, n_chains)
            else:
                # After a cooperative halt the schedule ends at the checkpoint,
                # so report against that rather than the requested total.
                total = (int(allowed_until[0])
                         if halt is not None and int(halt[0]) else sweeps_each)
                _report_sweeps(progress, counter, total, chains_done, n_chains)

        def _release_window():
            """Evaluate the cooperative stopping barrier; dispatcher thread only.

            Chains park at ``allowed_until`` (first ``burn_in +
            stop_min_retained``, then every ``stop_check_every`` sweeps). Once
            every chain has arrived or been recorded as failed, compute
            rank/folded R̂, ESS and MCSE of the live chains' h2 and p over all
            retained sweeps so far, trimmed to an even count (p is the
            Rao-Blackwell path ``(a + K) / (a + b + m)`` for independent Gibbs,
            else sampled p). If the targets are met, raise ``halt`` so every
            chain stops at the same sweep; otherwise release to the next
            checkpoint, or finish at ``num_iter``. Fewer than two live chains
            release straight to ``num_iter``; non-finite or degenerate traces
            skip a checkpoint.
            """
            if halt is None or int(halt[0]) != 0:
                return
            target = int(allowed_until[0])
            failed = {int(i) for i in np.flatnonzero(chain_failed)}
            if update_diagnostics is not None:
                failed.update(i for i, record in enumerate(update_diagnostics)
                              if record.get("status") == "failed")
            ready = [i for i in range(n_chains) if int(counter[i]) >= target]
            if len(failed.union(ready)) < n_chains:
                return
            active = [i for i in ready if i not in failed]
            if len(active) < 2:
                allowed_until[0] = sweeps_each
                return
            n_post = target - int(burn_in)
            n_post -= n_post % 2
            if n_post < 4:
                allowed_until[0] = min(sweeps_each,
                                       target + int(stop_check_every))
                return
            rows = np.asarray(active, dtype=np.int64)
            h2 = np.asarray(live_h2[rows, int(burn_in):int(burn_in) + n_post],
                            dtype=float)
            if live_k is not None:
                counts = live_k[rows, int(burn_in):int(burn_in) + n_post]
                p = (float(p_a) + counts.astype(float)) / (
                    float(p_a) + float(p_b) + float(m))
            else:
                p = np.asarray(live_p[rows, int(burn_in):int(burn_in) + n_post],
                               dtype=float)
            nxt = min(sweeps_each, target + int(stop_check_every))
            n_active = len(active)
            record = {"retained": int(n_post), "n_chains_active": n_active,
                      "status": "evaluated", "met": False}
            stop_state["checkpoints"].append(record)
            if (h2.shape[0] < 2 or not np.all(np.isfinite(h2))
                    or not np.all(np.isfinite(p))):
                record["status"] = "skipped_nonfinite"
                allowed_until[0] = nxt
                return
            try:
                mixing_now = scalar_mixing({"h2": h2, "p": p})
            except (ValueError, FloatingPointError):
                record["status"] = "skipped_degenerate"
                allowed_until[0] = nxt
                return
            # ESS floors are per contributing chain; the checkpoint sees the
            # live chains, before the post-hoc fitted-range filter.
            met = stop_targets_met(
                mixing_now, max_rhat=stop_max_rhat,
                min_ess_bulk=stop_min_ess_bulk * n_active,
                min_ess_tail=stop_min_ess_tail * n_active,
                max_rel_mcse=stop_max_rel_mcse)
            record["met"] = bool(met)
            for name in ("h2", "p"):
                record[name] = {
                    key: float(getattr(mixing_now, key)[name])
                    for key in ("rhat", "ess_bulk", "ess_tail", "mcse_mean",
                                "sd")}
            if met:
                halt[0] = 1
                stop_state["reason"] = "criteria_met"
            elif nxt <= target:
                halt[0] = 1
                stop_state["reason"] = "max_iter"
            else:
                allowed_until[0] = nxt

        def on_tick(chains_done):
            if progress is not None:
                report(chains_done)
            if halt is not None:
                _release_window()

        if auto_update == "ldpred2-mle":
            # Once per fit, from the caller's thread; the chains then stay
            # silent (they would warn once each, from worker threads).
            _report_underdispersion(beta_hat, n, n_input if finite_ld is not None else None)
        report(0)
        paired_execution = None
        try:
            completed = yield work, context, report
            if completed is not None:
                results, paired_execution = completed
            elif use_threaded_chains:
                callback = (on_tick if (progress is not None or halt is not None)
                            else None)
                thread_kw = dict(on_done=callback, on_tick=callback)
                if halt is not None:
                    thread_kw["tick_seconds"] = 0.05
                if use_core_tokens:
                    thread_kw["max_workers"] = n_units
                elif lockstep:
                    thread_kw["max_workers"] = chain_workers
                # Largest starting p first: those chains carry the most nonzero
                # effects through burn-in and are usually slowest, so in index
                # (ascending p) order they would form a final wave that sets the
                # makespan. Seeds and results stay tied to the chain index.
                unit_p = (np.array([max(c[0] for c in u) for u in units])
                          if lockstep else p_inits)
                thread_kw["order"] = np.argsort(-unit_p, kind="stable")
                if lockstep:
                    thread_kw.update(runner=_chain_group_run_in_context,
                                     chain_counts=[len(u) for u in units])
                with _underdispersion_reported():
                    results = _run_chain_threads(units, ncores, context, **thread_kw)
                if lockstep:
                    results = [r for group in results for r in group]
            else:
                results = []
                with _underdispersion_reported():
                    for u in units:
                        if lockstep:
                            results.extend(_chain_group_run_in_context(u, context))
                        else:
                            results.append(_chain_run_in_context(u, context))
                        report(len(results))
        finally:
            context.clear()             # release the shared arrays

        _report_postprocess(progress, "aggregate completed chains")
        betas, h2_paths, p_paths, alpha_paths = [], [], [], []
        samples = [] if want_draws else None
        for avg_beta, h2_path, p_path, bsamp, alpha_path in results:
            betas.append(avg_beta)
            h2_paths.append(h2_path)
            p_paths.append(p_path)
            alpha_paths.append(alpha_path)
            if samples is not None:
                samples.append(bsamp)

        _report_postprocess(progress, "filter and pool completed chains")
        # Chain QC: compute fitted ranges and blockwise quadratic forms in one
        # bounded pass over LD. Every completed chain must satisfy the same
        # represented-LD postcondition as single-chain auto before it may enter
        # the relative range filter or pooled result.
        #
        # Screening order. (1) In-sweep, in the kernels: every update aborts
        # on a non-finite or |beta_j| > 1e3 effect; the non-legacy updates also
        # abort on a non-finite or < -1e-10 realized beta'R beta, and
        # ldpred2-mle on sum(beta**2) > 2 * sum(beta_hat**2), floored at
        # 2 * sum(1/n) when mean chi^2 < 1 (_ldpred2_mle_norm_limit).
        # An aborted chain returns NaN effects. (2) Here, for every update: finite effects,
        # finite block variances and norms, and beta_b'R_b beta_b >= -tol_b
        # (validate_block_fitted_effects), using the Gram diagonals. (3) The
        # relative range filter on the survivors. (4) The pooled mean is
        # validated again with the retained Gram submatrix; failure aborts.
        validation_blocks = (blocks if blocks is not None else
                             [(corr, np.arange(m, dtype=np.int64))])
        ranges, block_grams = _fitted_effect_diagnostics(
            validation_blocks, betas, ncores=ncores)
        fitted_valid = np.ones(n_chains, dtype=bool)
        fitted_errors = [None] * n_chains
        for chain, beta in enumerate(betas):
            try:
                validate_block_fitted_effects(
                    validation_blocks, beta, model="ldpred3_auto_infer chain",
                    _block_variances=block_grams[:, chain, chain])
            except FloatingPointError as exc:
                fitted_valid[chain] = False
                fitted_errors[chain] = str(exc)
                ranges[chain] = np.nan
                if update_diagnostics is not None:
                    record = update_diagnostics[chain]
                    if record.get("status") != "failed":
                        record.update(status="failed", error=str(exc))
        if not np.any(fitted_valid):
            first = next(error for error in fitted_errors if error is not None)
            first = next((error for error in chain_errors if error is not None), first)
            if update_diagnostics is not None:
                first = next((record["error"] for record in update_diagnostics
                              if record.get("error")), first)
            # Headline the cause: a diverged chain (recorded as such by
            # _failed_chain_result) is not a fitted-effect validation failure.
            cause = ("diverged" if "diverged" in first
                     else "failed fitted-effect validation")
            raise FloatingPointError(
                f"all LDpred3-auto chains {cause}; auto_update={auto_update}: {first}")
        keep, chain_filter = _select_chains_with_provenance(
            ranges, qc, qc_frac, qc_quantile)
        chain_filter["fitted_effect_validation"] = {
            "model": "ldpred3_auto_infer chain",
            "n_valid": int(np.count_nonzero(fitted_valid)),
            "valid": fitted_valid.copy(),
            "errors": fitted_errors,
        }
        keep_set = {int(i) for i in keep}

        beta_est = _mean_selected_effects(betas, keep)
        selected = np.asarray(keep, dtype=np.int64)
        weights = np.full(selected.size, 1.0 / selected.size)
        selected_grams = block_grams[:, selected][:, :, selected]
        pooled_variances = np.einsum(
            "i,bij,j->b", weights, selected_grams, weights)
        beta_est = validate_block_fitted_effects(
            validation_blocks, beta_est, model="ldpred3_auto_infer",
            _block_variances=pooled_variances)
        genetic_variance = float(np.sum(pooled_variances))
        chain_filter["effect_geometry"] = _effect_geometry(
            beta_est, beta_hat, genetic_variance, diagnose_null=diagnose_null)
        audited_eigenvalues = None
        if diagnose_null:
            from .diagnostics import ld_null_space
            null = ld_null_space(validation_blocks, beta_est)
            chain_filter["effect_geometry"]["null_space"] = null
            audited_eigenvalues = {i: row["min_eigenvalue"]
                                  for i, row in enumerate(null["blocks"]) if row["assessed"]}
            if null["n_blocks_unassessed"]:
                warnings.warn(
                    f"null-space audit left {null['n_blocks_unassessed']} blocks "
                    "above 512 variants unassessed; the reported share is a lower bound. "
                    "Use diagnostics.ld_null_space with an explicit max_block_size "
                    "for a larger audit.", RuntimeWarning, stacklevel=2)
            if null["near_null_share"] > 0.5:
                warnings.warn(
                    "more than half the fitted effect norm lies in near-null "
                    "LD directions; inspect LD conditioning and portability",
                    RuntimeWarning, stacklevel=2)
        ld_validity = _ld_psd_status(validation_blocks,
                                     eigenvalues=audited_eigenvalues,
                                     support_minima=support_minima)
        if summary_support is not None:
            ld_validity["summary_support"] = summary_support
        if auto_update == "independent-gibbs":
            _warn_indefinite_gibbs_ld(ld_validity)
        # Only the pooled effects and small trace/QC summaries survive. In
        # particular, do not overlap all completed chains with predictive-R²
        # scratch. Loop variables also hold the final chain's effect vector.
        del results, betas, avg_beta, beta, block_grams, selected_grams

        p_rao_blackwell_paths = None
        if auto_update == "independent-gibbs":
            p_rao_blackwell_paths = []
            for chain, record in enumerate(update_diagnostics):
                counts = record.get("causal_count_path")
                if counts is None:
                    path = np.array([np.nan])
                else:
                    path = _rao_blackwell_p_path(counts, m, p_a, p_b)
                    record["p_rao_blackwell_path"] = path
                    record["p_rao_blackwell_path_kind"] = (
                        "conditional_mean_given_causal_count")
                p_rao_blackwell_paths.append(path)

        # Scalar summaries pool every retained chain's post-burn-in sweeps
        # into one sample (a chain with a longer path would weigh more; the
        # shared schedule makes them equal). Legacy keeps LDpred2-auto's
        # median; the other updates report the mean. Intervals are pooled
        # 2.5/97.5% quantiles, except independent Gibbs p: its point estimate
        # averages E[p | K_s] and its interval inverts the mixture of the
        # exact Beta(a + K_s, b + m - K_s) conditionals, removing Beta-draw
        # noise without changing the chain.
        h2_pool = np.concatenate(
            [_post_burn_in(h2_paths[c], burn_in) for c in keep])
        p_summary_paths = (p_rao_blackwell_paths
                           if p_rao_blackwell_paths is not None else p_paths)
        p_summary_pool = np.concatenate(
            [_post_burn_in(p_summary_paths[c], burn_in) for c in keep])
        point_summary = np.median if auto_update == "legacy" else np.mean
        chain_filter["chain_summary"] = [
            _chain_summary(hp[burn_in:], pp[burn_in:], index=i, retained=i in keep_set,
                           p_init=float(p_inits[i]), point=point_summary,
                           p_init_effective=(update_diagnostics[i].get("p_init_effective")
                                             if update_diagnostics is not None else None),
                           threshold=CONVERGENCE_THRESHOLDS["rhat_warn"])
            for i, (hp, pp) in enumerate(zip(h2_paths, p_summary_paths))]
        h2_est = float(point_summary(h2_pool))
        h2_ci = tuple(float(x) for x in np.quantile(
            h2_pool, [0.025, 0.975]))
        p_est = float(point_summary(p_summary_pool))
        if auto_update == "independent-gibbs":
            count_pool = np.concatenate([
                np.asarray(update_diagnostics[c]["causal_count_path"])[burn_in:]
                for c in keep])
            p_ci = tuple(float(x) for x in _rao_blackwell_p_interval(
                count_pool, m, p_a, p_b))
        else:
            p_ci = tuple(float(x) for x in np.quantile(
                p_summary_pool, [0.025, 0.975]))

        # Each chain spills thinned draws to a separate file. Cross-products
        # stream by LD block and bounded row batch, and every temporary mapping
        # is closed before cleanup.
        fixed_score_r2 = None
        if samples is None or not _estimate_r2:
            r2_est, r2_ci = float("nan"), (float("nan"), float("nan"))
            r2_trace = None
        else:
            _report_postprocess(progress, "compute cross-draw R² diagnostics")
            r2_est, r2_ci, r2_trace = _r2_from_sample_files(
                corr if blocks is None else None, blocks, samples, keep,
                return_trace=True, burn_in=burn_in,
                sample_every=sample_every,
                burnin_sample_every=burnin_sample_every,
                shift_lag=r2_shift_lag, window_sweeps=r2_window_sweeps,
                progress=progress, ncores=ncores)
            fixed_score_r2 = _fixed_score_r2(
                validation_blocks, beta_est, samples, keep,
                _burnin_rows(burn_in, burnin_sample_every),
                auto_update=auto_update, allow_jump_sign=allow_jump_sign,
                n_policy=n_policy, ld_validity=ld_validity, h2_pool=h2_pool)

        effect_draws = draws_meta = None
        if keep_draws > 0:
            effect_draws, draws_meta = _select_kept_draws(
                samples, keep, keep_draws, burn_in=burn_in,
                burnin_sample_every=burnin_sample_every,
                sample_every=sample_every,
                scratch=sample_tmp if _keep_draws_on_disk else None)

        _report_postprocess(progress, "finalize inference summaries")
        rhat = _chain_rhat(
            h2_paths, p_summary_paths, keep, burn_in=burn_in)
        extra_mixing = {}
        if update_diagnostics is not None:
            def _kept_update_paths(key):
                paths = [record.get(key) for record in update_diagnostics]
                if any(paths[int(i)] is None for i in keep):
                    return None
                return paths
            variance_paths = _kept_update_paths("variance_path")
            if variance_paths is not None:
                extra_mixing["v"] = variance_paths
            count_paths = _kept_update_paths("causal_count_path")
            if count_paths is not None:
                extra_mixing["k"] = count_paths
        if loghet is not None:
            extra_mixing["alpha"] = alpha_paths
        variance_shape = (update_diagnostics[int(keep[0])]["variance_prior"]["shape"]
                          if auto_update == "independent-gibbs" else None)
        mixing = _chain_mixing(
            h2_paths, p_summary_paths, keep, burn_in=burn_in,
            extra=extra_mixing, variance_prior_shape=variance_shape)
        finite_chains = [i for i, (hp, pp) in enumerate(zip(h2_paths, p_summary_paths))
                         if all(_post_burn_in(path, burn_in).size >= 4
                                and np.all(np.isfinite(_post_burn_in(path, burn_in)))
                                for path in (hp, pp))]
        if finite_chains == list(keep):
            mixing_all = None if mixing is None else dict(mixing)
        else:
            mixing_all = _chain_mixing(h2_paths, p_summary_paths, finite_chains,
                                       burn_in=burn_in, extra=extra_mixing,
                                       variance_prior_shape=variance_shape)
        if mixing_all is not None:
            mixing_all.update(conditional_on="all_finite_chains_before_range_filter",
                              chain_indices=finite_chains)
        used_lengths = []
        for path in h2_paths:
            post = _post_burn_in(path, burn_in)
            if post.size >= 4 and np.all(np.isfinite(post)):
                used_lengths.append(int(post.size))
        num_iter_used = (int(min(used_lengths)) if used_lengths
                         else int(num_iter))
        from . import __version__
        sampling = {
            "sampler": "ldpred3_auto_infer",
            "sampler_version": __version__,
            "infer_lockstep": bool(lockstep),
            "ld_layout": {"kind": "native"},
            "seed": seed,
            "chain_seeds": seeds,
            "chain_errors": chain_errors,
            "burn_in": int(burn_in),
            "num_iter_requested": int(num_iter),
            "num_iter_used": num_iter_used,
            "stopped_early": bool(num_iter_used < int(num_iter)),
            "sample_every": int(sample_every),
            "sample_every_auto": bool(sample_every_auto),
            "stop_on_convergence": bool(stop_on_convergence),
            "stop_reason": stop_state["reason"],
            "execution": {
                "ncores_requested": int(ncores),
                "chain_workers": int(chain_workers) if use_threaded_chains else 1,
                "chains_per_group": unit_size,
                "singleton_fallback": bool(
                    lockstep and n_chains % _LOCKSTEP_SLOTS == 1),
                "core_tokens": use_core_tokens,
                "block_threads_requested": chain_ncores,
                "chains": execution_logs,
                "limits": ({"nogil_chain_kernel_unavailable": True}
                           if ncores > 1 and n_chains > 1 and not use_threaded_chains
                           else {}),
            },
        }
        if lr8_score_bits is not None:
            records = [log["rust"] for log in execution_logs if "rust" in log]
            if records:
                sampling["execution"]["rust"] = dict(records[0],
                    threads=max(r["threads"] for r in records),
                    chains_per_sweep=max(r["chains_per_sweep"] for r in records))
        if paired_execution is not None:
            sampling["execution"].update(paired_execution)
        if HAVE_NUMBA:
            from numba import config
            sampling["execution"]["numba_thread_cap"] = int(config.NUMBA_NUM_THREADS)
        if stop_on_convergence:
            sampling.update(
                stop_check_every=int(stop_check_every),
                stop_min_retained=int(stop_min_retained),
                stop_max_rhat=float(stop_max_rhat),
                stop_min_ess_bulk=float(stop_min_ess_bulk),
                stop_min_ess_tail=float(stop_min_ess_tail),
                stop_max_rel_mcse=float(stop_max_rel_mcse),
                ess_floor_scope="per_contributing_chain",
                quantities=["h2", "p"],
                checkpoint_chains="live_chains_before_range_filter",
                checkpoints=list(stop_state["checkpoints"]),
            )
        chain_r2 = None
        if r2_trace is not None and r2_trace.get("chain_shifted") is not None:
            # One endpoint per *started* chain; dropped chains keep NaN.
            chain_r2 = np.full(n_chains, np.nan)
            for chain, value in r2_trace["chain_shifted"]["endpoint"].items():
                chain_r2[int(chain)] = float(value)
        if rhat is not None:
            rhat["conditional_on"] = "retained_after_chain_filter"
        if mixing is not None:
            mixing["conditional_on"] = "retained_after_chain_filter"
        common_update = {}
        if update_diagnostics is not None:
            # Model settings are shared; keep one top-level copy for stable
            # single/multichain report consumers, and retain every chain's
            # status and scalar paths for auditability.
            common_update = next((record.copy() for record in update_diagnostics
                                  if "method" in record), {})
            for key in ("variance_path", "expected_h2_path", "causal_count_path",
                        "p_rao_blackwell_path", "status", "error",
                        "no_causal_updates", "alpha_noninformative_updates",
                        "alpha_scale_bound_updates", "scale_move_attempts",
                        "scale_move_accepted", "p_init_requested", "p_init_effective",
                        "h2_init_requested", "h2_init_effective", "initial_variance",
                        "h2_at_floor"):
                common_update.pop(key, None)
        result = InferResult(
            beta_est=beta_est,
            h2_est=h2_est, h2_ci=h2_ci,
            p_est=p_est, p_ci=p_ci,
            r2_est=r2_est, r2_ci=r2_ci,
            n_chains=n_chains, n_chains_kept=int(len(keep)),
            # Original GWAS N: finite_ld lowers only the fitting precision.
            finite_reference=(None if n_ref is None else {
                "n_ref": n_ref, "min_ratio": float(n_input.min()) / n_ref,
                "max_ratio": float(n_input.max()) / n_ref}),
            rhat=rhat,
            h2_paths=[np.asarray(p, dtype=float) for p in h2_paths],
            p_paths=[np.asarray(p, dtype=float) for p in p_paths],
            p_rao_blackwell_paths=(
                [np.asarray(p, dtype=float) for p in p_rao_blackwell_paths]
                if p_rao_blackwell_paths is not None else None),
            kept=[int(i) in keep_set for i in range(n_chains)],
            burn_in=int(burn_in),
            p_init=[float(x) for x in p_inits],
            r2_trace=r2_trace,
            chain_r2=chain_r2,
            chain_filter=chain_filter,
            alpha=_alpha_summary(alpha_paths, keep, burn_in,
                                 alpha_start, loghet is not None,
                                 use_mean=auto_update != "legacy", alpha_skips=alpha_skips,
                                 mle_updates=(update_diagnostics
                                              if auto_update == "ldpred2-mle" else None)),
            alpha_paths=([None if path is None
                          else np.asarray(path, dtype=float)
                          for path in alpha_paths]
                         if loghet is not None else None),
            auto_update={
                **common_update,
                "method": auto_update,
                "n_eff_policy": n_policy,
                "point_summary": ("pooled_post_burn_in_median" if auto_update == "legacy"
                                  else "pooled_post_burn_in_mean"),
                "p_point_summary": (
                    "rao_blackwellized_pooled_post_burn_in_mean"
                    if auto_update == "independent-gibbs" else
                    ("pooled_post_burn_in_median" if auto_update == "legacy"
                     else "pooled_post_burn_in_mean")),
                "p_interval_summary": (
                    "rao_blackwellized_beta_mixture_quantiles"
                    if auto_update == "independent-gibbs"
                    else "pooled_sampled_p_quantiles"),
                "p_rhat_path": ("conditional_mean_given_causal_count"
                                 if auto_update == "independent-gibbs"
                                 else "sampled_p"),
                "p_path_kind": ("sampled_full_conditional"
                                if auto_update == "independent-gibbs"
                                else "sampled_update"),
                "p_prior": (p_a, p_b),
                "mean_ld": mean_ld if auto_update == "ldpred2-mle" else None,
                "allow_jump_sign": bool(allow_jump_sign),
                "shrink_corr": shrink_corr,
                "alpha_start": float(alpha_start),
                "estimate_alpha": bool(estimate_alpha),
                "chains": update_diagnostics,
                "n_failed": int(np.count_nonzero(~fitted_valid)),
                "fitted_effect_errors": fitted_errors,
                "conditional_on": "retained_after_chain_filter",
                **({"h2_at_floor": int(sum(
                    1 for rec in (update_diagnostics or [])
                    if rec and rec.get("h2_at_floor")))}
                   if auto_update == "ldpred2-mle" else {}),
            },
            mixing=mixing,
            sampling=sampling,
            mixing_all=mixing_all,
            ld_validity=ld_validity,
            effect_draws=effect_draws,
            draws=draws_meta,
            block_variances=pooled_variances,
            r2_summary=dict(_R2_SUMMARY),
            fixed_score_r2=fixed_score_r2,
            finite_ld=finite_ld_record,
        )
        if _keep_draws_on_disk and effect_draws is not None:
            # The consumer closes the reader after using it. Until we have a
            # result to hand off, this fit still owns scratch on every error.
            sample_tmp = None
    finally:
        if sample_tmp is not None:
            sample_tmp.cleanup()
    return result
