"""The functional logistic update, exposed to sibling samplers via shim.

This adapter owns a chain's scratch. The objective, trust cap,
line search and sparse moments remain the functions used by LDpred3-funct.
The caller supplies validated standardization and posterior inclusion targets;
it owns the sampling schedule and the interpretation of those targets.
"""

import numpy as np

from . import funct
from ._funct_curvature import SparseAnnotations, _checked_standardization, design_key


def _check_design(raw, active, means, scales, sparse):
    """Refuse non-finite designs and a sparse copy built from another design.

    A NaN annotation would otherwise make every step non-finite, so the map
    silently keeps its starting coefficients for the whole fit. The sparse
    copy must match the key and the rows: the link comes from ``raw`` and the
    moments from the copy, so a permuted panel would pair each variant's
    target with another variant's annotations. Returns the design as arrays
    (``active`` int64, ``means``/``scales`` float64).
    """
    raw = np.asarray(raw)
    active, means, scales = _checked_standardization(raw, active, means, scales)
    if not (raw.dtype == np.bool_ or raw.dtype.kind in "iuf"):
        raise ValueError("annotations must be real numeric or boolean")
    if raw.dtype.kind == "f":
        for lo in range(0, raw.shape[0], funct._GRAM_CHUNK):
            if not np.all(np.isfinite(raw[lo:lo + funct._GRAM_CHUNK, active])):
                raise ValueError("active annotation columns must be finite (no NaN/inf)")
    if sparse is None:
        return raw, active, means, scales
    if not isinstance(sparse, SparseAnnotations):
        raise ValueError("sparse must come from SparseAnnotations.from_standardized")
    if (sparse.offsets.size != raw.shape[0] + 1 or sparse.centre.size != np.size(active)
            or sparse.design_key != design_key(raw, active, means, scales)
            or not sparse.encodes(raw, active, scales)):
        raise ValueError("sparse was built from a different annotation design; build it "
                         "from the same raw, active, means and scales")
    return raw, active, means, scales


class LogisticAnnotationLearner:
    """One chain's ridge-logistic EB update on a virtual standardized design.

    ``raw``, ``active``, ``means`` and ``scales`` follow
    ``SparseAnnotations.from_standardized``. They must remain unchanged.
    A fit can share ``sparse`` across chains; scratch is local.
    No genome-by-annotation standardized copy is retained.
    """

    def __init__(self, raw, active, means, scales, *, slope_precision,
                 intercept_precision, sparse=None):
        raw, active, means, scales = _check_design(raw, active, means, scales, sparse)
        self.prepared = funct._PreparedFunctAnnotations(
            raw=raw, active_idx=active, means=means, scales=scales,
            names=[], dropped=[], sparse=sparse)
        self.ridge = float(slope_precision)
        intercept = float(intercept_precision)
        if (not np.isfinite(self.ridge) or self.ridge <= 0
                or not np.isfinite(intercept) or intercept < 0):
            raise ValueError("logistic precisions must be finite; slope > 0, intercept >= 0")
        self.penalty = np.ones(active.size + 1)
        self.penalty[0] = intercept / self.ridge
        shape = (min(raw.shape[0], funct._GRAM_CHUNK), active.size)
        self.buffer = (np.empty(shape) if funct._needs_design_chunk(
            self.prepared, "eb", True, False) else None)
        self.weighted = np.empty(shape) if self.prepared.sparse is None else None
        self.link = np.empty(raw.shape[0])
        self.telemetry = funct._FunctTelemetry()

    def update(self, target, coefficients):
        """One ascent-checked update; targets may be fractional conditional PIPs."""
        target = np.asarray(target)
        coefficients = np.asarray(coefficients)
        if (target.shape != (self.prepared.m,)
                or coefficients.shape != (self.prepared.K,)
                or not np.all(np.isfinite(coefficients))
                or not np.all(np.isfinite(target))
                or np.any(target < 0) or np.any(target > 1)):
            raise ValueError("finite coefficients and one target in [0, 1] per row required")
        funct._design_matvec(self.prepared, coefficients, self.link, self.buffer)
        self.link[:] = funct._sigmoid(self.link)
        self.telemetry.n_theta_updates += 1
        return funct._update_theta_eb(
            self.prepared, target, coefficients, self.ridge, self.penalty,
            self.buffer, self.weighted, self.telemetry, self.link)
