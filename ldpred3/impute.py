"""LD-based imputation of summary statistics missing from a GWAS.

A variant in the LD reference without a usable GWAS statistic has its
standardized marginal effect predicted from the typed variants of its block:

    beta_hat_u = R_ut (R_tt + ridge I)^-1 beta_hat_t
    imp_r2_u   = diag(R_ut (R_tt + ridge I)^-1 R_tu) / R_uu

Imputation adds candidates using predictions from the observed statistics.
At zero ridge, shared N and the same positive-definite LD in both steps,
the augmented likelihood equals the typed-data likelihood times
``exp(-N/2 beta_u' S beta_u)``, up to normalization, where
``S = R_uu - R_ut R_tt^-1 R_tu`` can couple untyped effects. With a positive
ridge the predicted statistics also change the linear term. The fit uses
these predictions as plug-in values and omits their imputation uncertainty.

``ridge`` is a nugget on the typed block: it stands for the disagreement
between reference LD and the LD of the GWAS sample, and it bounds the
amplification of a nearly collinear direction of ``R_tt``. A reference with
fewer individuals than a block has variants needs it: there ``ridge=0``
amplifies sampling noise and lost a third of a score's accuracy
(``benchmarks/impute_missing.py --sensitivity``), while 0.01 was at or near
the best value for every reference tried. With ``ridge=0``, valid LD and
compatible statistics, the solve gives the Gaussian conditional mean to
storage precision. A rank-deficient ``R_tt`` uses the pseudo-inverse.

Dense int8 (D8) blocks are refused because quantisation can make them
indefinite and invalidate the conditional variances. Float dense blocks and
low-rank blocks (LR32, LR8) are supported; a low-rank block with a positive
residual is solved in its rank through the Woodbury identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np

from . import _lapack
from ._common import (_as_n_vector, _block_indexer, _integer_at_least,
                      _validate_blocks)
from .ld_repr import LowRankLD

__all__ = ["ImputeResult", "impute_sumstats_blocks",
           "DEFAULT_MIN_IMP_R2", "DEFAULT_RIDGE"]

#: Untyped variants tagged below this quality are dropped, not imputed.
DEFAULT_MIN_IMP_R2 = 0.2
#: Nugget on each typed block.
DEFAULT_RIDGE = 0.01
#: Share of available memory the concurrent blocks may hold.
_MEMORY_FRACTION = 0.5
#: Typed factor rows widened to float64 at a time on the Woodbury route.
_WOODBURY_ROWS = 4096
#: Target 1 MiB per chunk of float64 cross-LD or factor rows, or one wider row.
_CHUNK_CELLS = 131072
#: A solve is redone by pseudo-inverse when its explained variance exceeds the
#: variant's own by more than this relative slack (the Schur complement of a
#: PSD matrix is non-negative).
_SCHUR_SLACK = 1e-6


@dataclass
class ImputeResult:
    """Summary statistics over the typed and untyped variants of the LD blocks.

    Arrays have the input length. ``keep`` marks what a fit should retain:
    every typed variant and every untyped variant imputed at or above
    ``min_imp_r2``. Rejected untyped variants hold ``beta_hat = 0`` and must
    be dropped together with their LD rows
    (``subset_ld_blocks(blocks, result.keep)``).
    """

    beta_hat: np.ndarray = field(repr=False)    # observed at typed, imputed elsewhere
    n_eff: np.ndarray = field(repr=False)       # typed N; block-median typed N if imputed
    imp_r2: np.ndarray = field(repr=False)      # 1 at typed, [0, 1] at untyped
    typed_mask: np.ndarray = field(repr=False)
    keep: np.ndarray = field(repr=False)
    log: dict = field(default_factory=dict, repr=False)

    @property
    def imputed(self):
        """Untyped variants a fit retains (``keep & ~typed_mask``)."""
        return self.keep & ~self.typed_mask

    def __repr__(self):
        log = self.log
        mean = log.get("imp_r2_mean")
        return (f"ImputeResult(n_typed={log.get('n_typed')}, "
                f"n_untyped={log.get('n_untyped')}, "
                f"n_imputed={log.get('n_imputed')}, "
                f"mean_imp_r2={'nan' if mean is None else format(mean, '.3f')})")


def _factor_rows(R, rows):
    """Float64 rows of a low-rank factor on the correlation scale."""
    if R.is_int8:
        # LR8's public dequantisation is a float32 product; promote afterwards.
        out = np.asarray(R.U[rows], dtype=np.float32)
        out *= np.float32(R.scale)
        return np.asarray(out, dtype=np.float64)
    out = np.asarray(R.U[rows], dtype=np.float64)
    if R.scale != 1.0:
        out = out * float(R.scale)
    return out


def _cholesky_whitener(A):
    """Factor private symmetric workspace A and return rows -> rows L^-T.

    The returned function may overwrite its float64 row workspace. Return None for
    a non-positive-definite matrix.
    """
    # The LAPACK path factors A.T in place, reading the upper triangle of
    # the C-ordered input. Use that triangle on both backends since storage
    # validation permits small differences between the two triangles.
    matrix = A.T
    binding = _lapack.routines()
    if binding is not None:
        factor = matrix
        info = binding.potrf_lower(factor)
        if info < 0:
            raise ValueError(f"Cholesky factorisation rejected argument {-info}")
        if info > 0:
            return None

        def whiten(rows):
            rows = np.ascontiguousarray(rows)
            binding.trsm_lower(factor, rows.T)
            return rows
    else:
        try:
            factor = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            return None

        def whiten(rows):
            # Block forward substitution keeps the NumPy-only path in BLAS.
            for first in range(0, factor.shape[0], 64):
                part = slice(first, first + 64)
                rhs = rows[:, part]
                if first:
                    rhs -= rows[:, :first] @ factor[part, :first].T
                rhs[:] = np.linalg.solve(factor[part, part], rhs.T).T
            return rows
    return whiten


def _pinv_whitener(Rtt, storage_eps):
    """Whiten in the eigenspace above the typed LD's storage noise floor."""
    values, vectors = np.linalg.eigh((Rtt + Rtt.T) * 0.5)
    k = Rtt.shape[0]
    top = max(1.0, float(np.max(np.abs(values))))
    tolerance = max(32.0 * np.finfo(np.float64).eps * k * top,
                    16.0 * storage_eps * np.sqrt(k))
    if values[0] < -tolerance:
        raise FloatingPointError("the typed LD block is indefinite at zero ridge")
    use = values > tolerance
    basis = vectors[:, use] / np.sqrt(values[use])
    return lambda rows: rows @ basis


def _valid_conditional(beta_u, explained, diag_u):
    """A conditional mean must be finite and explained variance bounded by R_uu."""
    return (np.all(np.isfinite(beta_u)) and np.all(np.isfinite(explained))
            and np.all(explained >= -_SCHUR_SLACK * diag_u)
            and np.all(explained <= (1.0 + _SCHUR_SLACK) * diag_u))


def _use_woodbury(R, typed, ridge):
    """Use the smaller rank-space system when its diagonal is invertible."""
    return (isinstance(R, LowRankLD) and typed.size > R.rank
            and (ridge > 0.0 or np.all(R.residual_diag[typed] > 0.0)))


def _impute_woodbury(R, typed, untyped, bt, ridge):
    """Conditional mean for ``R_tt = U_t U_t' + diag(d_t)`` in the factor's rank.

    With ``M = I + U_t' D^-1 U_t``: ``U_t' R_tt^-1 b = M^-1 U_t' D^-1 b`` and
    ``U_t' R_tt^-1 U_t = I - M^-1``. The typed factor rows are widened a
    chunk at a time. Return None if the rank-space solve cannot give a
    valid conditional.
    """
    rank = R.rank
    diagonal = R.residual_diag[typed].astype(np.float64) + ridge
    Uu = _factor_rows(R, untyped)
    inner = np.zeros((rank, rank))
    projected = np.zeros(rank)
    weights = 1.0 / diagonal
    for first in range(0, typed.size, _WOODBURY_ROWS):
        chunk = slice(first, first + _WOODBURY_ROWS)
        rows = _factor_rows(R, typed[chunk])
        weighted = rows * weights[chunk, None]           # D^-1 U_t
        inner += rows.T @ weighted
        projected += weighted.T @ bt[chunk]
        del rows, weighted
    inner.flat[::rank + 1] += 1.0
    whiten = _cholesky_whitener(inner)
    if whiten is None:
        return None
    norm2 = np.einsum("ij,ij->i", Uu, Uu)
    white_u = whiten(Uu)
    beta_u = white_u @ whiten(projected[None, :])[0]
    explained = norm2 - np.einsum("ij,ij->i", white_u, white_u)
    diag_u = norm2 + R.residual_diag[untyped]
    if _valid_conditional(beta_u, explained, diag_u):
        return beta_u, _quality(explained, diag_u), "woodbury"
    return None


def _impute_dense_block(R, typed, untyped, bt, ridge):
    """Solve in the typed dimension, forming only the LD submatrices used."""
    if isinstance(R, LowRankLD):
        storage_eps = float(np.finfo(np.float32).eps)
        Ut = _factor_rows(R, typed)
        Rtt = Ut @ Ut.T
        Rtt.flat[::typed.size + 1] += R.residual_diag[typed]
        width = max(typed.size, R.rank)

        def cross_ld(rows):
            Uu = _factor_rows(R, rows)
            return Uu @ Ut.T, np.einsum("ij,ij->i", Uu, Uu) + R.residual_diag[rows]
    else:
        raw = np.asarray(R)
        if raw.dtype == np.int8:
            raise ValueError(
                "summary-statistic imputation does not support dense int8 "
                "(D8) LD: its quantisation leaves blocks indefinite. Use a "
                "float32 dense or low-rank (LR8) LD reference")
        storage_eps = float(np.finfo(
            raw.dtype if raw.dtype.kind == "f" else np.float64).eps)
        width = typed.size
        chunk = max(1, _CHUNK_CELLS // width)
        Rtt = np.empty((width, width))
        # Casting an indexed D32 square at once would keep a second typed
        # matrix alive during promotion. Gather directly into the workspace.
        for first in range(0, width, chunk):
            part = slice(first, first + chunk)
            Rtt[part] = raw[np.ix_(typed[part], typed)]

        def cross_ld(rows):
            return (np.asarray(raw[np.ix_(rows, typed)], dtype=np.float64, order="C"),
                    raw[rows, rows].astype(np.float64))

    def predict(whiten):
        # If A = L L', the mean is (R_ut L^-T)(L^-1 b_t) and the explained
        # variance is the squared row norm of R_ut L^-T. Each chunk needs
        # just one triangular solve and may overwrite its cross-LD rows.
        z = whiten(bt[None, :].copy())[0]
        chunk = max(1, _CHUNK_CELLS // width)
        beta_u, quality = np.empty(untyped.size), np.empty(untyped.size)
        for first in range(0, untyped.size, chunk):
            part = slice(first, first + chunk)
            Rut, diag = cross_ld(untyped[part])
            white = whiten(Rut)
            del Rut
            beta_u[part] = white @ z
            explained = np.einsum("ij,ij->i", white, white)
            if not _valid_conditional(beta_u[part], explained, diag):
                return None
            quality[part] = _quality(explained, diag)
            del white
        return beta_u, quality

    if ridge:
        Rtt.flat[::typed.size + 1] += ridge
    # At zero ridge the spectral retry needs the undamaged typed matrix.
    whiten = _cholesky_whitener(Rtt if ridge else Rtt.copy())
    if whiten is not None:
        result = predict(whiten)
        if result is not None:
            return *result, "cholesky"
    elif ridge:
        raise FloatingPointError(
            "the typed LD block is not positive definite after the ridge; "
            "the LD reference is indefinite. Rebuild or regularise it "
            "(ld_shrink / ld_ridge), or raise the imputation ridge")
    if not ridge:
        del whiten
        result = predict(_pinv_whitener(Rtt, storage_eps))
        if result is not None:
            return *result, "pseudoinverse"
    raise FloatingPointError(
        "invalid LD imputation: nonfinite conditional mean or explained variance "
        "outside [0, R_uu]. Check the reference LD or explicitly regularise it")


def _impute_block(R, typed, untyped, bt, ridge, *, defer_dense=False):
    """A pooled rank-space job may defer a larger dense retry until the pool exits."""
    if _use_woodbury(R, typed, ridge):
        result = _impute_woodbury(R, typed, untyped, bt, ridge)
        if result is not None or defer_dense:
            return result
    return _impute_dense_block(R, typed, untyped, bt, ridge)


def _quality(explained, diag_u):
    """``imp_r2``: explained variance over the variant's own, in ``[0, 1]``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        quality = np.where(diag_u > 0.0, explained / diag_u, 0.0)
    return np.clip(quality, 0.0, 1.0)


def _block_peak_bytes(R, typed, n_untyped, ridge):
    """Per-worker array workspace, including factor conversion and solver copies."""
    t, u = typed.size, n_untyped
    if _use_woodbury(R, typed, ridge):
        rank = R.rank
        # Dense retries of these jobs run after all parallel workers exit.
        cells = (3 * min(t, _WOODBURY_ROWS) * rank + 4 * u * rank
                 + 4 * rank * rank)
    else:
        # At zero ridge retain the original R_tt and allow for eigh scratch.
        width = max(t, R.rank) if isinstance(R, LowRankLD) else t
        chunk = min(u, max(1, _CHUNK_CELLS // width))
        cells = (8 if ridge == 0.0 else 3) * t * t + 3 * chunk * t
        if isinstance(R, LowRankLD):
            # The typed factor remains live while untyped chunks are widened.
            conversion = 1 + (R.U.itemsize + 7) // 8
            cells += conversion * (t + chunk) * R.rank
    return 8 * (cells + 8 * (t + u))


def _pool_width(ncores, jobs, ridge):
    """Workers for the blocks in ``jobs``: one unless a pool is safe and fits."""
    if ncores < 2 or len(jobs) < 2:
        return 1
    from .ld import _blas_pool_safe
    if not _blas_pool_safe(True):
        return 1
    from ._memory_guard import capped_workers
    peak = max(_block_peak_bytes(R, typed, untyped.size, ridge)
               for R, _rows_t, _rows_u, typed, untyped in jobs)
    try:
        return capped_workers(
            peak, min(ncores, len(jobs)), fraction=_MEMORY_FRACTION,
            label="summary-statistic imputation", too_large=str)[0]
    except MemoryError:
        return 1                        # one block at a time is the floor


def _imputation_diagnostics(n_ref, retained_blocks):
    """Summarise (typed count, minimum/maximum typed N) for blocks contributing predictions."""
    max_typed = max((width for width, _ in retained_blocks), default=0)
    small_ref = (None if n_ref is None else
                 sum(width >= n_ref for width, _ in retained_blocks))
    heterogeneous = sum(ratio <= 0.5 for _, ratio in retained_blocks)
    if small_ref:
        warnings.warn(
            f"Of {len(retained_blocks)} LD blocks contributing imputations, "
            f"{small_ref} had at least as many typed predictors as reference "
            f"individuals (largest typed count {max_typed}, reference N {n_ref}). "
            "Reference-based imp_r2 can be optimistic. Check recovery on "
            "masked observed variants.",
            UserWarning, stacklevel=3)
    if heterogeneous:
        warnings.warn(
            f"Of {len(retained_blocks)} LD blocks contributing imputations, "
            f"{heterogeneous} had at least a twofold spread in typed sample sizes. "
            "This block-level check includes typed variants with zero weight "
            "in a prediction. Each imputed variant uses its block's median typed N.",
            UserWarning, stacklevel=3)
    return {
        "n_ref": n_ref, "n_blocks_retained": len(retained_blocks),
        "max_typed_in_retained_block": max_typed,
        "n_blocks_typed_ge_n_ref": small_ref,
        "min_typed_n_ratio": min((ratio for _, ratio in retained_blocks), default=None),
        "n_blocks_heterogeneous_typed_n": heterogeneous,
    }


def impute_sumstats_blocks(beta_hat, blocks, typed_mask, n_eff, *,
                           min_imp_r2=DEFAULT_MIN_IMP_R2,
                           ridge=DEFAULT_RIDGE, impute_mask=None,
                           ncores=1, n_ref=None) -> ImputeResult:
    """Impute untyped standardized marginal effects from typed ones, per block.

    Parameters
    ----------
    beta_hat : array_like (m,)
        Standardized marginal effects. Entries where ``typed_mask`` is False
        are ignored.
    blocks : list of (R, idx)
        LD blocks covering all ``m`` variants, typed and untyped: float dense
        arrays or :class:`LowRankLD`. Dense int8 blocks are refused.
    typed_mask : array_like of bool (m,)
        True where ``beta_hat`` is observed.
    n_eff : float or array_like (m,)
        Sample size of the typed variants; untyped entries are ignored.
    min_imp_r2 : float in [0, 1]
        Untyped variants below this tagging quality are not retained
        (``keep`` is False). A variant in a block without typed variants is
        never retained.
    ridge : float >= 0
        Nugget added to the diagonal of each typed block before the solve.
    impute_mask : array_like of bool (m,), optional
        The untyped variants to impute; by default all of them. A variant in
        neither mask is left out: it is not imputed and ``keep`` is False.
        This lets the blocks of a whole reference be used as they are.
    ncores : int
        Blocks imputed concurrently, where the loaded BLAS is single-threaded
        and reentrant and memory allows. Results do not depend on it.
    n_ref : int, optional
        Reference individuals. When known, warn if a block contributing
        imputations has at least this many typed variants. Used for reporting.

    Returns
    -------
    ImputeResult
        Imputed variants receive the ridge prediction, the block median of
        the typed sample size, and the reference tagging score ``imp_r2``.
        A positive ridge changes the relation between that score and the
        prediction's null variance. Apply ``keep`` to the
        arrays and to the LD (``subset_ld_blocks``) before fitting.
    """
    try:
        ridge = float(ridge)
        min_imp_r2 = float(min_imp_r2)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("ridge and min_imp_r2 must be finite numbers") from None
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and >= 0")
    if not np.isfinite(min_imp_r2) or not 0 <= min_imp_r2 <= 1:
        raise ValueError("min_imp_r2 must be in [0, 1]")
    ncores = _integer_at_least("ncores", ncores, 1)
    if n_ref is not None:
        n_ref = _integer_at_least("n_ref", n_ref, 1)

    beta_hat = np.asarray(beta_hat, dtype=np.float64)
    if beta_hat.ndim != 1 or beta_hat.size == 0:
        raise ValueError("beta_hat must be a non-empty one-dimensional vector")
    beta_hat = beta_hat.copy()
    typed_mask = np.asarray(typed_mask)
    if typed_mask.dtype != np.bool_ or typed_mask.shape != beta_hat.shape:
        raise ValueError(
            "typed_mask must be a boolean vector with the length of beta_hat")
    if not typed_mask.any():
        raise ValueError("typed_mask marks no typed variant to impute from")
    if not np.all(np.isfinite(beta_hat[typed_mask])):
        raise ValueError("typed beta_hat values must be finite")
    if impute_mask is None:
        impute_mask = ~typed_mask
    else:
        impute_mask = np.asarray(impute_mask)
        if (impute_mask.dtype != np.bool_
                or impute_mask.shape != beta_hat.shape):
            raise ValueError("impute_mask must be a boolean vector with the "
                             "length of beta_hat")
        if np.any(impute_mask & typed_mask):
            raise ValueError("impute_mask marks typed variants")
    m = beta_hat.shape[0]
    beta_hat[~typed_mask] = 0.0

    n_raw = np.asarray(n_eff, dtype=np.float64)
    if n_raw.ndim:
        if n_raw.shape != (m,):
            raise ValueError(f"n_eff must be a scalar or length-{m} vector")
        # Untyped entries are placeholders; only typed values are validated.
        n_raw = np.where(typed_mask, n_raw, n_raw[typed_mask][0])
    out_n = _as_n_vector(n_raw, m).copy()
    blocks = _validate_blocks(blocks, m)

    imp_r2 = np.where(typed_mask, 1.0, 0.0)
    keep = typed_mask.copy()
    solvers = {"woodbury": 0, "cholesky": 0, "pseudoinverse": 0}
    n_isolated = 0
    jobs = []
    for R, idx in blocks:
        selector = _block_indexer(idx)
        local_typed = typed_mask[selector]
        untyped = np.flatnonzero(impute_mask[selector])
        if not untyped.size:
            continue
        if not local_typed.any():
            n_isolated += untyped.size
            continue
        typed = np.flatnonzero(local_typed)
        jobs.append((R, np.asarray(idx)[typed], np.asarray(idx)[untyped],
                     typed, untyped))

    def solve(job):
        R, rows_t, _rows_u, typed, untyped = job
        return _impute_block(R, typed, untyped, beta_hat[rows_t], ridge,
                             defer_dense=workers > 1)

    workers = _pool_width(ncores, jobs, ridge)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        # ``map`` yields in block order, so the result is that of the loop.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            solved = list(executor.map(solve, jobs))
    else:
        solved = map(solve, jobs)
    retained_blocks = []
    for (R, rows_t, rows_u, typed, untyped), result in zip(jobs, solved):
        if result is None:
            result = _impute_dense_block(R, typed, untyped, beta_hat[rows_t], ridge)
        beta_u, quality, solver = result
        solvers[solver] += 1
        accept = quality >= min_imp_r2
        # A variant no typed variant tags is never an imputation.
        accept &= quality > 0.0
        beta_hat[rows_u] = np.where(accept, beta_u, 0.0)
        imp_r2[rows_u] = quality
        keep[rows_u] = accept
        typed_n = out_n[rows_t]
        out_n[rows_u] = float(np.median(typed_n))
        if accept.any():
            retained_blocks.append((typed.size, float(typed_n.min() / typed_n.max())))

    untyped_all = impute_mask
    imputed = keep & untyped_all
    candidate_r2 = imp_r2[untyped_all]
    kept_r2 = imp_r2[imputed]

    def _stats(values, prefix):
        if not values.size:
            return {f"{prefix}_mean": None, f"{prefix}_median": None,
                    f"{prefix}_min": None}
        return {f"{prefix}_mean": float(values.mean()),
                f"{prefix}_median": float(np.median(values)),
                f"{prefix}_min": float(values.min())}

    log = {
        "n_typed": int(typed_mask.sum()),
        "n_untyped": int(untyped_all.sum()),
        "n_imputed": int(imputed.sum()),
        "n_below_min_imp_r2": int((untyped_all & ~keep).sum()) - n_isolated,
        "n_without_typed_block": int(n_isolated),
        "min_imp_r2": min_imp_r2,
        "ridge": ridge,
        "n_eff_policy": "block median of typed N",
        "n_blocks": len(blocks),
        "n_blocks_imputed": int(sum(solvers.values())),
        "solvers": solvers,
        "ncores_used": int(workers),
        **_imputation_diagnostics(n_ref, retained_blocks),
        **_stats(kept_r2, "imp_r2"),
        **_stats(candidate_r2, "candidate_imp_r2"),
    }
    return ImputeResult(beta_hat=beta_hat, n_eff=out_n, imp_r2=imp_r2,
                        typed_mask=typed_mask, keep=keep, log=log)
