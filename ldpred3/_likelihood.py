"""Bounded checks of summary-statistic support in Gaussian LD likelihoods.

For constant N and singular R, the Gaussian summary model requires beta_hat in range(R).
Otherwise its usual quadratic likelihood grows exponentially along a null
direction; an inverse-gamma mixture prior has only polynomial tails and
cannot make the posterior proper. PSD alone does not check this condition.
"""

import hashlib
import math
import os
from pathlib import Path

import numpy as np

from ._common import _block_indexer
from .ld_repr import LowRankLD, _Q8, _dequantize_int8_f32, dequantize_ld


def _dense_audit_matrix(ld, *, infinitesimal):
    """Prepare a bounded dense block or principal submatrix for eigh/eigvalsh."""
    if infinitesimal:
        # Both eigensolvers read the lower triangle, as does the ridge solve.
        return np.asarray(dequantize_ld(ld), dtype=float)
    raw = np.asarray(ld)
    matrix = np.asarray(raw, dtype=float)
    if raw.dtype == np.int8:
        matrix /= _Q8
    return (matrix + matrix.T) * 0.5


def _cached_gibbs_minimum(directory, ld):
    """Minimum of this exact dense working block, with atomic cross-fit reuse."""
    # Not allelign._common.atomic_output: it first shipped in allelign 0.3.2,
    # below ldpred3's supported allelign floor.
    from .genotype_io import _atomic_path
    from .posterior import _hash_array
    # A writable alias must not change the matrix between hashing and solving.
    raw = np.array(ld, order="C", copy=True)
    if not np.array_equal(raw, raw.T) or not np.all(np.diag(raw) == (
            127 if raw.dtype == np.int8 else 1)):
        return None, False  # storage validation can tolerate slight asymmetry
    key = _hash_array(raw)
    path = directory / key
    # A fixed-length text record binds the binary64 minimum to the matrix key.
    # A truncated entry or a record copied from a different key is recomputed.
    def record(value):
        encoded = value.hex()
        checksum = hashlib.sha256((key + encoded).encode("ascii")).hexdigest()
        return f"{encoded} {checksum}\n"
    try:
        with path.open("rb") as stream:
            data = stream.read(128)
        value = float.fromhex(data.split(b" ", 1)[0].decode("ascii"))
        if math.isfinite(value) and data == record(value).encode("ascii"):
            return value, True
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, ValueError, OverflowError):
        pass  # PermissionError: on Windows, a record another fit is replacing
    matrix = _dense_audit_matrix(raw, infinitesimal=False)
    try:
        value = float(np.linalg.eigvalsh(matrix)[0])
    except np.linalg.LinAlgError:
        return None, False
    if not math.isfinite(value):
        return None, False
    # Bytes, not text mode: Windows would store "\r\n" and the byte comparison
    # above would then never match, recomputing every block on every fit.
    staged = False
    try:
        with _atomic_path(path) as temporary:
            temporary.write_bytes(record(value).encode("ascii"))
            staged = True
    except PermissionError:
        # Windows refuses to replace a record another fit holds open or is
        # replacing. Records are content-addressed, so that fit publishes
        # this same value. A record that could not be staged still raises.
        if not staged:
            raise
    return value, False


def _check_summary_support(blocks, beta_hat, *, n=None, max_dense_size=128,
                           max_dense_blocks=32, max_factor_elements=1_048_576,
                           max_factor_dimension=128, dense_minima=None,
                           model="independent-gibbs", unassessed_blocks=None,
                           first_block=0):
    """Reject resolved support violations; record every unassessed block.

    Inputs are already validated and describe the *working*, possibly shrunk
    LD. Small dense blocks use an eigendecomposition with a float64 backward
    error tolerance, not a statistical eigenvalue floor. A small positive
    eigenvalue is not grounds to remove its direction. If supplied, fill
    dense_minima with the measured minima for the separate PSD diagnostic.

    For R = F F.T + diag(d), null vectors are supported on rows with d=0
    and orthogonal to F on those rows. Thus only those factor rows need a
    least-squares projection; no dense LD matrix is formed. Strictly positive
    d certifies full support immediately. SVD workspace and dimensions are
    bounded; unresolved cases stay unverified, never silently repaired.
    With unequal N inside a block the coordinate approximation has no stated
    joint likelihood; its support cannot be inferred from range(R). Skip
    those support checks explicitly. Grid still checks whether assessed
    dense blocks represent a covariance, regardless of sample size.
    ``first_block`` numbers the blocks in messages, ``dense_minima`` and
    ``unassessed_blocks`` when a per-block caller passes one block at a time.
    """
    from ._sample_size import _constant_n
    checked = skipped = dense_checked = 0
    varying_n = 0
    max_residual = 0.0
    eps = np.finfo(np.float64).eps
    infinitesimal = model == "ldpred3_inf"

    cache = None
    cache_width = cache_hits = cache_measured = 0
    cache_dir = os.environ.get("LDPRED3_LD_AUDIT_CACHE")
    if model == "independent-gibbs" and cache_dir:
        from ._memory_guard import available_memory_bytes
        cache = Path(cache_dir) / "gibbs-dense-v1"
        cache.mkdir(parents=True, exist_ok=True)
        budget = available_memory_bytes()
        # At most 512 rows, one block at a time. Reserve 64 bytes per entry
        # for the snapshot, float64 matrix and LAPACK workspace, within 1/8 RAM.
        cache_width = min(512, math.isqrt(budget // (8 * 64))) if budget else 512

    def unassessed(block):
        nonlocal skipped
        skipped += 1
        if unassessed_blocks is not None:
            unassessed_blocks.append(block)

    for bi, (ld, idx) in enumerate(blocks, start=first_block):
        selector = _block_indexer(idx)
        heterogeneous = n is not None and not _constant_n(n[selector])
        if cache is not None and not isinstance(ld, LowRankLD) and len(idx) <= cache_width:
            minimum, reused = _cached_gibbs_minimum(cache, ld)
            if minimum is not None:
                cache_hits += int(reused)
                cache_measured += int(not reused)
                if dense_minima is not None:
                    dense_minima[bi] = minimum
                # A correlation matrix has spectral norm at most k. This bound
                # needs only the cached minimum and implies full support for any
                # trait sharing the block's constant-N Gaussian likelihood.
                if not heterogeneous and minimum > 32 * eps * len(idx) ** 2:
                    checked += 1
                    continue
        if heterogeneous:
            varying_n += 1
            if model != "ldpred3_grid" or isinstance(ld, LowRankLD):
                skipped += 1
                continue
        local = np.asarray(beta_hat[selector], dtype=float)
        if isinstance(ld, LowRankLD):
            zero = np.flatnonzero(ld.residual_diag == 0.0)
            if not zero.size:
                checked += 1
                continue
            rank = ld.U.shape[1]
            if (zero.size * rank > max_factor_elements
                    or min(zero.size, rank) > max_factor_dimension):
                unassessed(bi)
                continue
            factor = ld.U[zero]
            # An exact global scale preserves the column space. Rounding
            # each entry in the infinitesimal solve's float32 decode can
            # change it, so apply that decode to the audited rows too.
            if infinitesimal and ld.is_int8:
                factor = _dequantize_int8_f32(factor, ld.scale)
            factor = np.asarray(factor, dtype=float)
            target = local[zero]
            scale = float(np.linalg.norm(target))
            try:
                coef, _, fitted_rank, _ = np.linalg.lstsq(
                    factor, target, rcond=32 * eps * max(factor.shape))
            except np.linalg.LinAlgError:
                unassessed(bi)
                continue
            residual = float(np.linalg.norm(target - factor @ coef))
        else:
            k = local.size
            if k > max_dense_size or dense_checked >= max_dense_blocks:
                unassessed(bi)
                continue
            dense_checked += 1
            matrix = _dense_audit_matrix(ld, infinitesimal=infinitesimal)
            try:
                values, vectors = np.linalg.eigh(matrix)
            except np.linalg.LinAlgError:
                unassessed(bi)
                continue
            if dense_minima is not None:
                dense_minima[bi] = float(values[0])
            tolerance = 32 * eps * k * max(1.0, float(np.max(np.abs(values))))
            if model == "ldpred3_grid" and values[0] < -tolerance:
                raise ValueError(
                    f"ldpred3_grid: working LD block {bi} is indefinite "
                    f"(minimum eigenvalue {values[0]:.6g}). The Gaussian "
                    "summary model requires positive semidefinite LD. "
                    "Rebuild or explicitly regularize the LD before fitting.")
            if heterogeneous:
                skipped += 1
                continue
            null = np.abs(values) <= tolerance
            residual = float(np.linalg.norm(vectors[:, null].T @ local))
            scale = float(np.linalg.norm(local))
        if residual > 1e-12 + 1e-8 * scale:
            # A numerically null direction may still have positive variance.
            if isinstance(ld, LowRankLD) and not infinitesimal:
                # A tiny singular value can also be roundoff on dependent
                # columns. Do not clear the sampler by restoring that column.
                if fitted_rank < min(factor.shape) or fitted_rank == zero.size:
                    raise ValueError(
                        f"{model}: summary support for LD block {bi} is unresolved "
                        "at numerical precision. Check the factor rank or explicitly "
                        "regularize the LD before fitting.")
            else:
                try:
                    if isinstance(ld, LowRankLD):
                        basis, singular, _ = np.linalg.svd(factor, full_matrices=False)
                        basis = basis[:, singular > 0]
                        unresolved = (np.linalg.norm(target - basis @ (basis.T @ target))
                                      <= 1e-12 + 1e-8 * scale)
                    else:
                        np.linalg.cholesky(matrix)
                        unresolved = True
                except np.linalg.LinAlgError:
                    unresolved = isinstance(ld, LowRankLD)
                if unresolved:
                    unassessed(bi)
                    continue
            # A fixed-variance slab (inf, grid) keeps the working posterior
            # proper, driven by the prior along the null direction; the
            # summary model itself gives these summaries zero likelihood.
            # Independent Gibbs samples the slab variance and has no proper
            # posterior at all.
            if infinitesimal:
                reason = ("the infinitesimal Gaussian observation model assigns "
                          "zero likelihood to these summaries")
            elif model == "ldpred3_grid":
                reason = ("the Gaussian summary-statistic model assigns zero "
                          "likelihood to these summaries, so ldpred3_grid would "
                          "fit that null direction from its prior alone")
            else:
                reason = f"{model} has no proper posterior for these inputs"
            raise ValueError(
                f"summary statistics are outside the supported subspace of "
                f"singular LD block {bi} (null-space residual {residual:.6g}); "
                f"{reason}. "
                "Use compatible summary statistics/LD or explicitly regularize "
                "the LD before fitting. No repair was applied.")
        checked += 1
        max_residual = max(max_residual, residual)
    audit = {
        "status": "unverified" if skipped else "compatible",
        "n_blocks_checked": checked, "n_blocks_unassessed": skipped,
        "n_blocks_heterogeneous_n": varying_n,
        "max_null_residual": max_residual,
        "max_dense_size": max_dense_size, "max_dense_blocks": max_dense_blocks,
        "max_factor_elements": max_factor_elements,
        "max_factor_dimension": max_factor_dimension,
    }
    if cache is not None:
        audit["dense_spectral_cache"] = {
            "max_block_size": cache_width, "blocks_measured": cache_measured,
            "blocks_reused": cache_hits}
    return audit
