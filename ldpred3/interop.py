"""Stable, NumPy-level interoperability surface for sibling packages.

This module contains the small set of contracts needed to align summary
statistics, consume any supported LD representation safely, reuse validated LD
caches, prepare scoring targets, and exchange weight tables.
Sibling packages should import these names instead of LDpred3's private
helpers or Numba kernels: private internals may change, whereas the objects
and functions collected here follow the public package version.
"""

from .genotype_model import VariantTable
from .bgen_io import iter_bgen_dosage
from ._common import validate_block_fitted_effects
from ._sample_size import block_constant_n
from .harmonize import harmonize
from .ld import (
    PreparedLDCache,
    load_ld_blocks,
    prepare_ld_cache,
    subset_ld_blocks,
)
from .ld_repr import (
    LowRankLD,
    dense_ld,
    dequantize_ld,
    ld_matmul,
    ld_crossproducts,
)
from .ldpred3 import standardize_betas
from .sumstats import Sumstats, read_sumstats
from .prepare import (VARIANT_IDENTITY_VERSION, variant_ids_sha256,
                      variant_identity_sha256, validate_prepared_trait)
from .reference_identity import read_reference_record
from .target import PreparedTarget, prepare_target
from .weights import read_weights, write_weights

__all__ = [
    "VariantTable", "Sumstats", "read_sumstats", "harmonize",
    "standardize_betas", "LowRankLD", "dequantize_ld",
    "dense_ld", "ld_matmul", "ld_crossproducts", "load_ld_blocks",
    "validate_block_fitted_effects", "block_constant_n",
    "PreparedLDCache", "prepare_ld_cache", "subset_ld_blocks",
    "VARIANT_IDENTITY_VERSION", "variant_ids_sha256",
    "variant_identity_sha256", "validate_prepared_trait",
    "PreparedTarget", "prepare_target",
    "iter_bgen_dosage", "read_reference_record",
    "read_weights", "write_weights",
]
