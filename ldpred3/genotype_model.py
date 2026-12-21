"""Shared genotype data model for the file readers.

Genotype bundle shared by the PLINK (:mod:`ldpred3.genotype_io`) and BGEN
(:mod:`ldpred3.bgen_io`) readers; dosages count the A1 (first-listed) allele.

NumPy-only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["VariantTable", "SampleTable", "Genotypes"]


def _position_int(value):
    """Return an integer coordinate, rejecting booleans and fractional values."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("variant positions must be integers")
    try:
        position = int(value)
        if not isinstance(value, (str, bytes)) and value != position:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("variant positions must be integers") from None
    return position


@dataclass
class VariantTable:
    """Per-variant metadata shared by PLINK/BGEN readers (parallel arrays).

    Mutable by default. Call :meth:`freeze` for cached read-only matching
    across traits; mutable tables are matched against their current contents.
    """

    chrom: np.ndarray   # str
    id: np.ndarray      # str (rsID or chr:pos:a1:a2)
    cm: np.ndarray      # float, genetic position (centimorgans); 0 if absent
    pos: np.ndarray     # int, base-pair position
    a1: np.ndarray      # str, first/counted allele (effect allele in many GWAS)
    a2: np.ndarray      # str, second allele
    # Optional second identifier carried by formats such as BGEN, whose
    # variant-identifying data block contains both a variant ID and an rsID.
    # It participates in matching but the primary ``id`` remains the identifier
    # written to fitted weights and diagnostics.
    alternate_id: np.ndarray = None

    def __len__(self):
        return len(self.id)

    def freeze(self):
        """Mark matching columns read-only, without copying, and return self.

        The caller transfers these arrays to read-only use, including any
        existing aliases. Replace a column to edit it; replacing or thawing a
        column disables its old matching cache. Call ``freeze`` again after
        editing a thawed column; manually restoring its NumPy writeability
        flag cannot notify the cache. ``subset`` creates a mutable table
        again. No genotype payload is frozen or copied.
        """
        was_writable = False
        for name in ("chrom", "id", "pos", "a1", "a2", "alternate_id"):
            column = getattr(self, name)
            if column is not None:
                column = np.asarray(column)
                was_writable |= column.flags.writeable
                column.flags.writeable = False
                setattr(self, name, column)
        if was_writable:
            from .harmonize import _CACHE_ATTR, _INDEX_CACHE_LOCK
            with _INDEX_CACHE_LOCK:
                self.__dict__.pop(_CACHE_ATTR, None)
        return self

    def subset(self, idx):
        """Return a new VariantTable keeping only the rows in ``idx``."""
        idx = np.asarray(idx)
        return VariantTable(
            chrom=self.chrom[idx], id=self.id[idx], cm=self.cm[idx],
            pos=self.pos[idx], a1=self.a1[idx], a2=self.a2[idx],
            alternate_id=(None if self.alternate_id is None
                          else self.alternate_id[idx]))


@dataclass
class SampleTable:
    """Per-sample metadata, columns of a ``.fam`` file (parallel arrays)."""

    fid: np.ndarray     # str, family ID
    iid: np.ndarray     # str, individual ID
    sex: np.ndarray     # int
    pheno: np.ndarray   # float

    def __len__(self):
        return len(self.iid)


@dataclass
class Genotypes:
    """A genotype matrix with aligned variant/sample tables.

    ``dosage`` has shape ``(n_samples, n_variants)`` and counts the A1 allele:
    ``int8`` with ``-1`` for missing calls from PLINK, ``float32`` with ``NaN``
    from BGEN.
    """

    dosage: np.ndarray
    variants: VariantTable
    samples: SampleTable
    # Original file-column positions when a reader returned a selected subset.
    # ``None`` is accepted for third-party/in-memory bundles and means identity.
    source_index: np.ndarray = None
    # Number of variants in the source file before selection.  Readers set this
    # explicitly; in-memory callers default to the variants they supplied.
    n_total: int = None

    def __post_init__(self):
        if self.n_total is None:
            self.n_total = len(self.variants)

    @property
    def n_samples(self):
        """Number of samples (rows of ``dosage``)."""
        return self.dosage.shape[0]

    @property
    def n_variants(self):
        """Number of variants held (columns of ``dosage``), after any selection."""
        return self.dosage.shape[1]
