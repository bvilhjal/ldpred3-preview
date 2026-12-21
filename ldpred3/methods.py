"""Small, authoritative registry for the fitted PRS models."""

from __future__ import annotations

from dataclasses import dataclass

# Pipeline/CLI fits know reference AF; direct samplers retain the flat -1.
DEFAULT_MAF_ALPHA = -0.75
DEFAULT_AUTO_UPDATE = "independent-gibbs"
DEFAULT_AUTO_BURN_IN = 300
DEFAULT_AUTO_NUM_ITER = 700
DEFAULT_STOP_MIN_RETAINED = 100

@dataclass(frozen=True)
class MethodSpec:
    """Capabilities used by the Python pipeline and command line."""

    name: str
    stochastic: bool = False
    requires_annotations: bool = False
    prefer_dense_ld: bool = False
    supports_inference: bool = False
    supports_ldsc_init: bool = True


METHOD_SPECS = {
    "auto": MethodSpec("auto", stochastic=True, supports_inference=True),
    "grid": MethodSpec("grid", stochastic=True),
    "inf": MethodSpec("inf"),
    "funct": MethodSpec("funct", stochastic=True, requires_annotations=True),
    # Fresh lassosum2 builds default to float32 LD; an explicitly requested or
    # cached D8/LR8 representation is consumed without a float32 expansion.
    "lassosum2": MethodSpec(
        "lassosum2", prefer_dense_ld=True, supports_ldsc_init=False),
    "laplace": MethodSpec("laplace", stochastic=True),
}


def _method_spec(method):
    spec = METHOD_SPECS.get(method)
    if spec is None:
        raise ValueError(
            "method must be one of: " + ", ".join(sorted(METHOD_SPECS)))
    return spec


def resolve_method(method, annotations=None):
    """Resolve annotation shorthand and return the matching specification."""
    if annotations is not None:
        if method == "auto":
            method = "funct"
        elif method != "funct":
            raise ValueError(
                "annotations requires method='funct' (method='auto' switches "
                "to funct automatically)")
    spec = _method_spec(method)
    if spec.requires_annotations and annotations is None:
        raise ValueError("method='funct' requires annotations=<file or array>")
    return spec


__all__ = ["METHOD_SPECS", "MethodSpec", "resolve_method"]


# Half the int8 LD quantisation step: correlations map to [-127, 127], so a
# perturbation below 1/254 rounds to zero.
_Q8_STEP_HALF = 254.0


def _select_ld_representation(ld_int8, ld_shrink, ld_lowrank, block_size,
                              ld_lowrank_params, qc_log, ld_ridge=0.0,
                              method=None):
    """Choose fresh LD storage; D8 is the compatible default."""
    int8_blockers = []
    # Shrinkage rescales LR8 factors exactly, but a dense fallback needs
    # float32. An explicit --ld-int8 requires compact storage throughout.
    if ld_shrink and (not ld_lowrank or ld_int8):
        int8_blockers.append("--ld-shrink (transformed dense LD is float32)")
    # A ridge below half the int8 step would be rounded straight back out while
    # the cache metadata records it as applied: like --ld-shrink, it needs a
    # float32 payload.
    if 0.0 < float(ld_ridge) < 1.0 / _Q8_STEP_HALF:
        int8_blockers.append(
            f"--ld-ridge {float(ld_ridge):g} (below the int8 step ~"
            f"{1.0 / _Q8_STEP_HALF:.4f}; it would be rounded away)")
    if ld_int8 and int8_blockers:            # ld_int8 is True -> explicit force
        raise ValueError("--ld-int8 is incompatible with: "
                         + ", ".join(int8_blockers))
    default_blockers = int8_blockers + (
        [f"method='{method}' (fresh-build compatibility default)"]
        if method is not None and METHOD_SPECS[method].prefer_dense_ld else [])
    use_int8 = bool(ld_int8) or (ld_int8 is None and not default_blockers)
    params = dict(ld_lowrank_params or {})
    params.setdefault("lowrank_min_size", block_size)
    if use_int8:
        ld_kw = dict(quantize=not ld_shrink, lowrank=bool(ld_lowrank), **params)
        if ld_shrink:
            ld_kw["_quantize_factors"] = True
    elif ld_lowrank:
        ld_kw = dict(lowrank=True, **params)
    else:
        ld_kw = {}
    if ld_int8 is None and default_blockers:  # default int8 fell back to float32
        qc_log["ld_int8_fallback"] = ", ".join(default_blockers)
    if ld_kw.get("lowrank") and ld_kw["lowrank_min_size"] > block_size:
        qc_log["ld_lowrank_unreachable"] = (
            f"lowrank_min_size={ld_kw['lowrank_min_size']} exceeds "
            f"block_size={block_size}; LD stays dense")
    return ld_kw, use_int8
