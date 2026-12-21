"""Harmonise summary statistics to a variant table — provided by allelign.

The aligned ``beta`` counts the genotype's A1 allele. Matching, strand and
coverage rules live in :mod:`allelign.align`; ldpred3 re-exports the names
its modules and siblings use. :func:`harmonize` keeps ldpred3's ``reasons=``
keyword for the per-row status codes.
"""

from __future__ import annotations

import numpy as np

from allelign.align import (                                     # noqa: F401
    BUILD_MISMATCH_FRACTION,
    REFERENCE_COVERAGE_WARN,
    SEVERE_REFERENCE_COVERAGE,
    Harmonized,
    _CACHE_ATTR,
    _INDEX_CACHE_LOCK,
    _ReferenceLoci,
    _factorize,
    _query_locus,
    _reference_coverage,
    _rows,
    _variant_indices,
    coverage_message,
    diagnose_match,
    harmonize as _allelign_harmonize,
    reference_coverage,
)
from allelign.alleles import normalize_chrom as _norm_chrom      # noqa: F401

__all__ = ["Harmonized", "harmonize", "diagnose_match",
           "reference_coverage", "REFERENCE_COVERAGE_WARN",
           "SEVERE_REFERENCE_COVERAGE", "BUILD_MISMATCH_FRACTION",
           "variant_indices"]

#: Public spelling of ``_variant_indices`` for existing callers.
variant_indices = _variant_indices


def harmonize(sumstats, variants, *, drop_ambiguous=True, reasons=None):
    """Align ``sumstats`` to ``variants`` (see :func:`allelign.harmonize`).

    ``reasons`` is an optional caller-allocated int8 array of
    ``len(sumstats)`` status codes (:mod:`ldpred3._qc_status`): every dropped
    row is stamped with its terminal drop reason and matched rows stay 0.
    """
    if reasons is not None:
        reasons = np.asarray(reasons)
        if reasons.shape != (len(sumstats),) or reasons.dtype != np.int8:
            raise ValueError(
                f"reasons must be an int8 array of length {len(sumstats)}")
    return _allelign_harmonize(sumstats, variants,
                               drop_ambiguous=drop_ambiguous, status=reasons)
