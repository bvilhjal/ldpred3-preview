"""Closed-form infinitesimal LDpred3 model."""

import warnings

import numpy as np

from . import _lapack
from ._numba import HAVE_NUMBA, _jit
from ._common import (
    _as_n_vector, _block_indexer, _check_h2_p, _validate_beta_hat, _validate_ld_shape,
    _validate_fitted_effects, validate_block_fitted_effects,
)
from .ld_repr import LowRankLD, dequantize_ld

try:  # optional acceleration; NumPy-only installations retain their solver
    from scipy.linalg.lapack import dpotrf as _dpotrf, dpotrs as _dpotrs
    from scipy.linalg.blas import dsyrk as _dsyrk
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover - optional-dependency CI environment
    _HAVE_SCIPY = False


def _tri_substitute(L, b):
    """Forward/back substitution against a Cholesky factor in one pass.

    NumPy's ~2m tiny row dots cost more than the O(m^3) factorisation at the
    default block width (k=500: 0.87 vs 0.64 ms); this compiled O(m^2) pass is
    negligible. Sequential accumulation matches the row-dot arithmetic to
    working precision.
    """
    m = b.shape[0]
    x = np.empty(m, dtype=np.float64)
    for i in range(m):
        s = b[i]
        for p in range(i):
            s -= L[i, p] * x[p]
        x[i] = s / L[i, i]
    # Reverse substitution needs only the already-solved entries above i.
    for i in range(m - 1, -1, -1):
        s = x[i]
        for p in range(i + 1, m):
            s -= L[p, i] * x[p]
        x[i] = s / L[i, i]
    return x


_tri_substitute_jit = _jit(_tri_substitute)


def _dense_is_symmetric(corr):
    m = corr.shape[0]
    for i in range(0, m, 256):
        for j in range(i, m, 256):
            if not np.array_equal(corr[i:i + 256, j:j + 256],
                                  corr[j:j + 256, i:i + 256].T):
                return False
    return True


def _lower_triangle_variance(corr, beta):
    """Use the solver's lower triangle with a bounded row workspace."""
    m = beta.shape[0]
    rb = np.empty(m, dtype=float)
    for start in range(0, m, 256):
        stop = min(start + 256, m)
        rows = np.array(corr[start:stop], dtype=float, copy=True)
        rows[:, stop:] = corr[stop:, start:stop].T
        for i in range(stop - start):
            rows[i, i + 1:stop - start] = corr[start + i + 1:stop, start + i]
        rb[start:stop] = rows @ beta
    return float(beta @ rb)


def _decode_lr8_workspace(corr, order):
    factor = np.empty(corr.U.shape, dtype=float, order=order)
    for start in range(0, corr.m, 256):
        stop = min(start + 256, corr.m)
        rows = np.ascontiguousarray(corr.U[start:stop], dtype=np.float32)
        rows *= np.float32(corr.scale)
        factor[start:stop] = rows
    return factor


def _solve_spd(A, b, model="ldpred3_inf", *, overwrite_a=False):
    """Solve ``A x = b`` through a positive-definite Cholesky factor.

    With SciPy, LAPACK factors a private Fortran-order precision workspace in
    place, through the GIL-free bindings of :mod:`ldpred3._lapack` when they
    load (blocked, so 1.8-4.1x faster than one ``dpotrf`` on Accelerate at
    n = 3,500-5,980, and pooled blocks do not serialise on the GIL), else
    through SciPy's own wrappers. Otherwise NumPy factors a copy and the
    substitutions below avoid a second O(m^3) generic solve. Caller-owned
    inputs are preserved by default; only the fit's private matrices opt into
    overwriting.
    """
    binding = _lapack.routines() if _HAVE_SCIPY else None
    if binding is not None:
        private = (overwrite_a and A.dtype == np.float64
                   and A.flags.f_contiguous)
        work = A if private else np.array(A, dtype=np.float64, order="F")
        info = binding.potrf_lower(work)
        if info < 0:
            raise ValueError(
                f"{model} Cholesky solver rejected argument {-info}")
        if info > 0:
            raise FloatingPointError(
                f"{model} posterior precision is not positive definite; "
                "LD is indefinite or the ridge is numerically insufficient")
        out = np.array(b, dtype=np.float64)
        info = binding.potrs_lower(work, out)
        if info:
            raise ValueError(f"{model} Cholesky solve rejected argument {-info}")
        return out
    if _HAVE_SCIPY:
        L, info = _dpotrf(A, lower=1, clean=0, overwrite_a=overwrite_a)
        if info > 0:
            raise FloatingPointError(
                f"{model} posterior precision is not positive definite; "
                "LD is indefinite or the ridge is numerically insufficient")
        if info < 0:
            raise ValueError(f"{model} Cholesky solver rejected argument {-info}")
        out, info = _dpotrs(L, b, lower=1, overwrite_b=False)
        if info:
            raise ValueError(f"{model} Cholesky solve rejected argument {-info}")
        return out
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        raise FloatingPointError(
            f"{model} posterior precision is not positive definite; "
            "LD is indefinite or the ridge is numerically insufficient") from None
    if HAVE_NUMBA:
        return _tri_substitute_jit(L, b)
    # Without Numba the compiled pass above would run as a Python double loop;
    # numpy row dots are faster there despite their per-call dispatch cost.
    m = b.shape[0]
    x = np.empty(m, dtype=float)
    for i in range(m):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
    for i in range(m - 1, -1, -1):
        x[i] = (x[i] - L[i + 1:, i] @ x[i + 1:]) / L[i, i]
    return x


def _inf_summary_support(blocks, beta_hat, n, fitted, h2, execution_log=None):
    """Check the Gaussian observation model and bound unresolved null components."""
    from ._likelihood import _check_summary_support
    from .diagnostics import _ld_psd_status
    unassessed = []
    minima = {}
    audit = _check_summary_support(blocks, beta_hat, n=n, model="ldpred3_inf",
                                   unassessed_blocks=unassessed,
                                   dense_minima=minima)
    # Project (R + ridge I) beta = beta_hat onto null(R), where R is the
    # matrix used by the solver after any float32 decoding. The observed
    # component there is bounded by ridge ||beta|| without another solve.
    bound = 0.0
    for block in unassessed:
        idx = blocks[block][1]
        rows = _block_indexer(idx)
        ridge = len(beta_hat) / (h2 * float(np.median(n[rows])))
        bound = np.hypot(bound, ridge * np.linalg.norm(fitted[rows]))
    audit["unassessed_constant_n_null_norm_upper_bound"] = float(bound)
    # Support in range(R) does not test positive-definiteness: D8 quantisation
    # can round a valid LD matrix indefinite while leaving the summaries
    # supported, and the ridge solve then stays finite. Report the detected
    # negative eigenvalues (reusing the support audit's minima) instead of
    # silently returning weights under an invalid Gaussian covariance.
    validity = _ld_psd_status(blocks, support_minima=minima,
                              max_new_dense_blocks=1, infinitesimal=True)
    if execution_log is not None:
        execution_log["summary_support"] = audit
        execution_log["ld_validity"] = validity
    elif unassessed:
        warnings.warn(
            f"ldpred3_inf: summary support was unassessed for {len(unassessed)} "
            f"constant-N LD blocks; their combined null-space summary norm is "
            f"at most {bound:.6g} under the ridge equation.",
            RuntimeWarning, stacklevel=3)
    if validity["status"] == "indefinite":
        # A block proved indefinite by its principal window has an upper bound
        # but no measured minimum, and ``validity["min_eigenvalue"]`` is the
        # smallest *measured* value: None, or positive, in that case.
        bad = validity["indefinite_blocks"]
        measured = [row["min_eigenvalue"] for row in bad
                    if row["min_eigenvalue"] is not None]
        detail = (f"minimum eigenvalue {min(measured):.6g}" if measured else
                  "minimum eigenvalue at most "
                  f"{bad[0]['min_eigenvalue_upper_bound']:.6g}, from a "
                  f"principal window of block {bad[0]['block']}")
        warnings.warn(
            f"ldpred3_inf: working LD is indefinite ({detail}); the ridge "
            "solution is finite "
            "but the Gaussian observation model is not a valid covariance. "
            "Rebuild or explicitly regularize the LD before interpreting the "
            "fit.", RuntimeWarning, stacklevel=3)


def ldpred3_inf(corr, beta_hat, n_eff, h2, *, _by_blocks=None, _warm_start=False):
    """LDpred3 infinitesimal model (closed form; Vilhjálmsson et al. 2015).

    Assumes every variant is causal with effects drawn from
    ``beta ~ N(0, h2 / m)``. Under the ``beta_hat = R beta + N(0, R/N)`` model
    this Gaussian prior is conjugate, so the posterior mean (the ridge/BLUP
    solution) has the closed form::

        beta_inf = (R + (m / (N * h2)) I)^{-1} beta_hat

    Parameters
    ----------
    corr : ndarray (m, m) or LowRankLD
        LD correlation matrix for the block. A dense matrix is solved directly;
        a :class:`LowRankLD` is solved via the Woodbury identity, avoiding the
        dense O(m^3) factorisation.
    beta_hat : array_like, shape (m,)
        Standardized marginal effects (see :func:`standardize_betas`).
    n_eff : array_like or float
        GWAS sample size. A scalar (or the median of a vector) is used for the
        ridge term.
    h2 : float
        SNP heritability attributed to this block's variants.

    At common N, summaries outside the column space of a singular LD matrix
    have zero likelihood. A bounded check rejects measured incompatibilities.
    Oversized or unresolved constant-N blocks report a bound on their
    unsupported summary norm. See docs/algorithm.md, equation (4).

    Returns
    -------
    ndarray, shape (m,)
        Adjusted (posterior-mean) standardized effects.
    """
    _check_h2_p(h2=h2)
    h2 = float(h2)
    beta_hat = _validate_beta_hat(beta_hat, unit_scale=True)
    m = beta_hat.shape[0]
    if m == 0:
        raise ValueError("beta_hat must contain at least one variant")
    # ``_by_blocks`` is ldpred3_by_blocks' private flag: it has validated this
    # block already and collects the accepted variance (see _by_blocks_sink).
    if _by_blocks is None:
        _validate_ld_shape(corr, m)
    n = _as_n_vector(n_eff, m)
    ridge = m / (h2 * float(np.median(n)))

    corr_in = corr

    def finish(out, working_ld, sink):
        if (isinstance(working_ld, np.ndarray)
                and np.asarray(corr_in).dtype != np.int8
                and not _dense_is_symmetric(working_ld)):
            # The block driver must reuse even a near-zero value: its original
            # matrix has a different upper triangle from the solved matrix.
            with np.errstate(over="ignore", invalid="ignore"):
                variance = _lower_triangle_variance(working_ld, out)
            out = validate_block_fitted_effects(
                [(working_ld, np.arange(m))], out, "ldpred3_inf",
                _block_variances=[variance], _variances_out=_by_blocks,
                _include_near_zero=True)
        else:
            out = _validate_fitted_effects(working_ld, out, "ldpred3_inf",
                                           _variances_out=sink)
        if _by_blocks is None and not _warm_start:
            _inf_summary_support([(working_ld, np.arange(m))], beta_hat, n, out, h2)
        return out

    # D8 and LR8 can be decoded into the solve workspace without retaining a
    # second full float32 copy. Their validation decode is still needed later.
    dense8 = not isinstance(corr, LowRankLD) and np.asarray(corr).dtype == np.int8
    lowrank8 = isinstance(corr, LowRankLD) and corr.is_int8
    if dense8:
        A = np.empty((m, m), dtype=float, order="F" if _HAVE_SCIPY else "C")
        codes = np.asarray(corr).T if _HAVE_SCIPY else np.asarray(corr)
        np.multiply(codes, np.float32(1.0 / 127),
                    dtype=np.float32, out=A)
        A.flat[::m + 1] += ridge
        out = _solve_spd(A, beta_hat, overwrite_a=True)
        del A
        return finish(out, dequantize_ld(corr), None)

    if not lowrank8:
        corr = dequantize_ld(corr)
    sink = _by_blocks if corr is corr_in else None
    if isinstance(corr, LowRankLD):
        # (U U^T + diag(D + ridge))^-1 b via Woodbury:
        # O(m r^2 + r^3) (the factor Gram dominates), no dense m x m.
        r = corr.U.shape[1]
        inv_diag = 1.0 / (ridge + np.asarray(corr.residual_diag, dtype=float))
        weighted_b = inv_diag * beta_hat
        if _HAVE_SCIPY:
            # Let W = sqrt(inv_diag) U. Then the inner precision is I + W.T W;
            # SYRK forms only its lower triangle. One widened factor workspace
            # replaces the former U and inv_diag*U copies, with the same model.
            sqrt_inv = np.sqrt(inv_diag)
            binding = _lapack.routines()
            if lowrank8:
                W = _decode_lr8_workspace(corr, "C" if binding is not None else "F")
            else:
                W = np.array(corr.U, dtype=float,
                             order="C" if binding is not None else "F", copy=True)
            W *= sqrt_inv[:, None]
            if binding is not None:
                # C-ordered W, so W.T is the Fortran operand of a GIL-free SYRK.
                inner = np.empty((r, r), order="F")
                binding.syrk_lower(W.T, inner, beta=0.0)
            else:
                inner = _dsyrk(1.0, W, trans=1, lower=1)
            inner.flat[::r + 1] += 1.0
            solved = _solve_spd(inner, W.T @ (sqrt_inv * beta_hat),
                                overwrite_a=True)
            out = weighted_b - sqrt_inv * (W @ solved)
            del W, inner, solved
        else:
            U = (_decode_lr8_workspace(corr, "C") if lowrank8
                 else np.asarray(corr.U, dtype=float))
            weighted_U = inv_diag[:, None] * U
            inner = U.T @ weighted_U
            inner.flat[::r + 1] += 1.0
            out = weighted_b - weighted_U @ _solve_spd(
                inner, U.T @ weighted_b)
            del U, weighted_U, inner
        if lowrank8:
            corr = dequantize_ld(corr)
            sink = None
        return finish(out, corr, sink)

    # ``A`` must not alias caller-owned LD. Adding the ridge directly to its
    # diagonal avoids separately allocating an identity and a second m x m sum.
    A = np.array(corr, dtype=float, order="F" if _HAVE_SCIPY else "K", copy=True)
    A.flat[::m + 1] += ridge
    out = _solve_spd(A, beta_hat, overwrite_a=True)
    del A  # output validation reads LD again; the precision workspace is done
    return finish(out, corr, sink)
