"""LDpred3 models and an end-to-end PRS pipeline, imported lazily."""

import importlib

__version__ = "0.11.32+preview.1"

# public name -> submodule it lives in
_EXPORTS = {
    "ldpred3": [
        "standardize_betas", "ldpred3_grid", "ldpred3_auto",
        "ldpred3_by_blocks", "maf_slab_weights", "AutoResult",
    ],
    "fixed_effects": ["ldpred3_auto_fixed", "FixedEffectsResult"],
    "_inf": ["ldpred3_inf"],
    "laplace": ["ldpred3_laplace"],
    "ld_repr": [
        "block_diagonal_ld", "optimal_ld_blocks",
        "shrink_ld_blocks", "LowRankLD", "lowrank_ld",
        "lowrank_ld_from_factor", "dequantize_ld", "dense_ld",
        "lowrank_row_scales", "ld_matmul", "ld_crossproducts",
    ],
    "pipeline": [
        "run_ldpred3_prs", "preflight_prs", "load_genotypes",
    ],
    "scoring": ["score_from_weights", "ScoreResult"],
    "_results": ["PRSResult", "RunReport"],
    "weights": ["write_weights", "read_weights", "WeightsTable",
                "write_pgs_scoring_file", "PGS_BUILDS"],
    "posterior": ["PosteriorBundle", "PosteriorScores", "read_posterior_bundle",
                  "write_posterior_bundle"],
    "genotype_io": ["VariantTable"],
    "infer": ["ldpred3_auto_infer", "InferResult", "assess_convergence",
              "CONVERGENCE_THRESHOLDS"],
    "_paired_infer": ["iter_auto_infer_pair"],
    "chromh2": ["ldsc_per_chromosome_h2", "model_per_chromosome_h2"],
    "funct": ["ldpred3_auto_funct", "ldpred3_auto_funct_blocks", "FunctResult",
              "read_annotations"],
    "_sample_size": ["block_constant_n"],
    "impute": ["impute_sumstats_blocks", "ImputeResult"],
    "sumstats": ["rescale_n_eff"],
    "diagnostics": [
        "PIPBasicSplitRHat", "BasicSplitRHatResult",
        "deterministic_chain_seeds",
        "scalar_mixing", "ScalarMixing",
    ],
    "ld_likelihood": ["estimate_ld_shrinkage"],
    "finite_ld": ["FiniteLD", "correlation_moments", "gaussian_moments",
                  "regularize", "fit_noise", "pilot_moment"],
    "ldsc": ["ld_scores", "ldsc_h2", "LDSCResult"],
    "scale": ["n_eff_case_control", "h2_liability", "standardize_prs"],
    "lassosum": ["lassosum2", "Lassosum2Result"],
    "ld": [
        "compute_ld_blocks", "save_ld_blocks", "load_ld_blocks", "read_ld_cache_metadata",
        "PreparedLDCache", "prepare_ld_cache", "subset_ld_blocks",
    ],
    "ldsplit": ["windowed_ld", "WindowedLD"],
    "panel_qc": ["hwe_exact_pvalues", "PanelQCResult"],
    "target": ["PreparedTarget", "prepare_target"],
    "prepare": ["PreparedTrait", "prepare_trait_sumstats", "screen_prepared_trait"],
    "interop": ["validate_block_fitted_effects"],
    "bgen_io": ["BgenDosageBlock", "iter_bgen_dosage"],
    "resources": ["RunResourcePlan", "predict_run_resources",
                  "ld_cache_block_stats", "format_resource_report"],
}

# name -> module, for the lazy loader
_NAME_TO_MODULE = {name: mod for mod, names in _EXPORTS.items() for name in names}

# Public submodules, resolvable as attributes and listed so ``import *``
# covers them. Private underscore modules are deliberately absent.
_SUBMODULES = [
    "bgen_io", "chromh2", "cli", "diagnostics", "funct",
    "genotype_io", "genotype_model", "harmonize", "impute", "infer", "interop",
    "finite_ld", "fixed_effects", "laplace", "lassosum", "ld", "ld_reference", "ld_repr", "ldpred3",
    "ld_likelihood", "ldsc", "ldsplit", "methods", "panel_qc", "panukb", "pipeline", "prepare",
    "posterior", "prs", "qc", "reference_identity", "resources", "scale",
    "scoring", "shim", "sumstats", "target", "viprs", "weights",
]

__all__ = ["__version__", *_NAME_TO_MODULE, *_SUBMODULES]


def __getattr__(name):
    """Import the owning submodule on first access (PEP 562)."""
    mod = _NAME_TO_MODULE.get(name)
    if mod is None:
        if name in _SUBMODULES:
            obj = importlib.import_module(f".{name}", __name__)
            globals()[name] = obj
            return obj
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    obj = getattr(importlib.import_module(f".{mod}", __name__), name)
    globals()[name] = obj          # cache so subsequent access skips __getattr__
    return obj


def __dir__():
    return sorted(__all__)
