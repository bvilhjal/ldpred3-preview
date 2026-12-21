"""Numerical admissibility of represented summary-statistic likelihoods.

Storage validation (shape, symmetry and the LD diagonal) precedes these
checks. Dense payloads represent ``factor_scale * payload``; factor payloads
represent ``scale**2 * U @ U.T + diag(residual_diag)``. The factor's positive
scale does not change its column space. Check the values used by the sampler,
after dtype conversion or quantization, rather than an earlier reference.
"""

import numpy as np

try:  # optional: factorise the working copy in place
    from scipy.linalg.lapack import dpotrf as _dpotrf
except ImportError:
    _dpotrf = None

__all__ = ["validate_dense_psd", "validate_summary_support"]

#: Diagonal shift of the positive-definite certificate, in spectrum tolerances.
#: It covers the Cholesky backward error and the row-sum bound on the largest
#: eigenvalue, so a certified block also clears the eigensolver's own test.
_PD_CERTIFICATE_MARGIN = 64


def _certified_positive_definite(matrix, factor_scale):
    """Whether one Cholesky factorisation proves the block is not singular.

    The represented operator minus ``_PD_CERTIFICATE_MARGIN`` tolerances on its
    diagonal factorises only if every eigenvalue exceeds that shift. Then the
    spectrum check would accept the block and report it non-singular, at about
    a thirtieth of the eigensolver's cost. A failed factorisation proves
    nothing; the caller then computes the spectrum.
    """
    k = matrix.shape[0]
    bound = 0.0                     # largest absolute row sum >= largest |eigenvalue|
    for lo in range(0, k, 512):
        bound = max(bound, float(np.abs(matrix[lo:lo + 512]).sum(axis=1).max()))
    bound *= factor_scale
    if not np.isfinite(bound):
        return False
    tolerance = 32 * np.finfo(float).eps * k * max(1.0, bound)
    work = matrix * factor_scale
    work.flat[::k + 1] -= _PD_CERTIFICATE_MARGIN * tolerance
    if _dpotrf is not None:
        # The transposed view is Fortran-ordered, so LAPACK overwrites ``work``.
        # Its upper triangle is the lower triangle the eigensolver reads.
        return _dpotrf(work.T, lower=0, clean=0, overwrite_a=1)[1] == 0
    try:
        np.linalg.cholesky(work)
    except np.linalg.LinAlgError:
        return False
    return True


def validate_dense_psd(payload, factor_scale=1.0, start=0):
    """Reject a non-PSD dense LD operator; return whether it is singular.

    Only float64 eigensolver roundoff is tolerated. In particular, float32
    or int8 storage error does not turn a negative direction into a valid
    covariance. ``start`` identifies the block in an error message.
    """
    matrix = np.asarray(payload, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("dense LD payload must be a nonempty square matrix")
    factor_scale = float(factor_scale)
    if not np.isfinite(factor_scale) or factor_scale <= 0:
        raise ValueError("dense LD factor_scale must be finite and positive")
    # Both LAPACK paths read one triangle, but sweeps use whole rows.
    # Check the represented operator once, with bounded comparison scratch.
    for lo in range(0, len(matrix), 256):
        hi = lo + 256
        if not np.array_equal(matrix[lo:hi, :hi], matrix.T[lo:hi, :hi]):
            raise ValueError(f"dense LD block starting at variant {start} must be symmetric")
    if _certified_positive_definite(matrix, factor_scale):
        return False
    try:
        eigenvalues = np.linalg.eigvalsh(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"dense LD block starting at variant {start} has no convergent "
            "eigendecomposition") from error
    represented = eigenvalues * factor_scale
    largest = max(1.0, float(np.max(np.abs(represented))))
    tolerance = 32 * np.finfo(float).eps * matrix.shape[0] * largest
    minimum = float(represented[0])
    if not np.all(np.isfinite(represented)):
        raise ValueError("dense LD spectrum must contain only finite values")
    if minimum < -tolerance:
        raise ValueError(
            f"dense LD block starting at variant {start} is not positive "
            f"semidefinite (minimum represented eigenvalue {minimum:.6g}); "
            "rebuild or project the LD reference before fitting")
    return bool(np.any(np.abs(represented) <= tolerance))


def validate_summary_support(payload, beta_hat, *, residual_diag=None, start=0):
    """Require summaries in the range of a storage-validated PSD operator.

    For dense LD, ``payload`` is the matrix; callers can skip this check when
    :func:`validate_dense_psd` returns false. For factor LD, pass ``U`` and
    ``residual_diag``. Only zero-residual rows constrain the summaries, so no
    dense LD matrix is formed. Positive global payload scales do not affect
    the range. The check is trait-dependent and must precede sampling.
    """
    payload = np.asarray(payload)
    target = np.asarray(beta_hat, dtype=np.float64)
    if payload.ndim != 2 or target.shape != (payload.shape[0],):
        raise ValueError("summary statistics must match the LD payload rows")
    if not np.all(np.isfinite(target)):
        raise ValueError("summary statistics must contain only finite values")
    eps = np.finfo(float).eps
    if residual_diag is not None:
        residual_diag = np.asarray(residual_diag)
        if residual_diag.shape != target.shape:
            raise ValueError("residual_diag must match the LD payload rows")
        zero = np.flatnonzero(residual_diag == 0.0)
        if not zero.size:
            return
        factor = np.asarray(payload[zero], dtype=np.float64)
        target = target[zero]
        coef = np.linalg.lstsq(
            factor, target, rcond=32 * eps * max(factor.shape))[0]
        residual = np.linalg.norm(target - factor @ coef)
    else:
        if payload.shape[0] != payload.shape[1] or not payload.size:
            raise ValueError("dense LD payload must be a nonempty square matrix")
        matrix = np.asarray(payload, dtype=np.float64)
        values, vectors = np.linalg.eigh(matrix)
        tolerance = 32 * eps * matrix.shape[0] * max(1., np.max(np.abs(values)))
        residual = np.linalg.norm(vectors[:, np.abs(values) <= tolerance].T @ target)
        if residual > 1e-12 + 1e-8 * np.linalg.norm(target):
            # A numerically null eigenvalue can still be positive. Auto and
            # grid accept a block whose Cholesky factor exists; so does funct.
            try:
                np.linalg.cholesky(matrix)
                return
            except np.linalg.LinAlgError:
                pass
    if residual > 1e-12 + 1e-8 * np.linalg.norm(target):
        raise ValueError(
            f"summary statistics are outside the supported subspace of "
            f"singular LD block starting at variant {start} "
            f"(null-space residual {residual:.6g}); use compatible "
            "summaries/LD or explicitly regularize the LD before fitting")
