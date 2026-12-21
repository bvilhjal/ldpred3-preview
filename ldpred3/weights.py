"""Read/write the weights table — provided by allelign.

Format and PGS Catalog export live in :mod:`allelign.weights`. ldpred3 keeps
its ``_warn_missing_sd_source=`` spelling and stamps its version into an
export's ``#source=`` header.
"""
from __future__ import annotations

from allelign._common import atomic_text as _atomic_text            # noqa: F401
from allelign import weights as _allelign_weights
from allelign.weights import PGS_BUILDS, WeightsTable, write_weights  # noqa: F401

__all__ = ["WeightsTable", "write_weights", "read_weights",
           "write_pgs_scoring_file", "PGS_BUILDS"]


def read_weights(path, *, sd_source=None, _warn_missing_sd_source=True):
    """Parse a weights file into a :class:`WeightsTable` (alleles upper-cased).

    See :func:`allelign.read_weights`: scale columns without ``SD_SOURCE``
    read as ``sd_source=None`` with a warning (bipred wrote HWE SDs there
    before 2026-08); ``sd_source="hwe"`` declares such a file.
    """
    return _allelign_weights.read_weights(
        path, sd_source=sd_source,
        warn_missing_sd_source=_warn_missing_sd_source)


def write_pgs_scoring_file(path, wt, *, genome_build, pgs_id=None,
                           trait_reported=None):
    """Write a weights table as a PGS Catalog scoring file. Returns ``path``.

    See :func:`allelign.write_pgs_scoring_file`. ``genome_build`` must be
    declared explicitly. The header's ``#source=`` names this ldpred3 version.
    allelign 0.3.2 and later export the effect-allele frequency as
    ``allelefrequency_effect``. Earlier versions use ``AF``.
    """
    from . import __version__
    return _allelign_weights.write_pgs_scoring_file(
        path, wt, genome_build=genome_build, pgs_id=pgs_id,
        trait_reported=trait_reported, source=f"ldpred3 {__version__}")
