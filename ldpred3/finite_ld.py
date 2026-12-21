"""Finite-reference LD regularisation and working-likelihood adjustment.

This is an experimental sensitivity analysis for summary-statistic fits that
use an external reference panel. It is not a posterior for LD itself.
:meth:`FiniteLD.adjust_univariate` returns reduced fitting precisions for
LDpred3 and GWFM; :meth:`FiniteLD.adjust_bivariate` additionally returns the
induced cross-trait sampling correlation for joint bipred fits. The original
GWAS sample sizes are never changed: keep original N, reference size and
fitted parameters in any report.

Model. With population LD ``R``, fitted LD ``L`` and independent effects of
per-variant second moment ``A``, the residual at the true effects has
covariance ``E R + A (R - L)(R - L)'``. The adjustment matches the mean
marginal variance per variant in each block ``b``:

    E*_b = E + q_b A_b.

``q_b`` is the per-variant squared LD error of the block ("risk") and
``A_b`` its effect second moment ("signal"). Three risk rules:

``"block"``   the block's own estimate of ``||R_b - L_b||_F^2 / k_b`` from
              the pair moments, at the pooled shrinkage;
``"width"``   ``(k_b - 1) / (n_ref - 1)``, the unshrunk first-order bound,
              which uses no pair moments;
``"pooled"``  one genome-wide mean of the block estimates.

The signal is ``(1 - w) A + w A_b``: ``A`` is pooled over all blocks (or
supplied), ``A_b`` comes from the block's own summaries, and ``w`` is
``local_signal``. In one simulated design (128 reference individuals,
blocks of 24 to 384 variants, homogeneous effects) ``"block"`` with
``w = 0.5`` kept heritability closest to the truth, and ``"width"`` with
``w = 1`` predicted best and made fewest false fine-mapping calls but
underestimated heritability and lost true calls; ``"pooled"`` with
``w = 0`` was worst on prediction and false calls. With 503 individuals and
blocks of 400 to 1,200 variants the three differed little, and with 2,000
not at all. See docs/inference.md.

Assumptions: an independent reference panel from the same population as the
GWAS (no shared individuals), complete unrelated reference samples or raw
unshrunk full-precision Pearson correlations, standardised marginal effects,
common N within a fitted LD block, and independent effects. A scalar per
block cannot match the error in every direction of the block, and nothing
here establishes calibrated intervals, causal fractions or inclusion
probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from types import MappingProxyType
import warnings

import numpy as np

__all__ = [
    "FiniteLD",
    "correlation_moments",
    "gaussian_moments",
    "regularize",
    "fit_noise",
    "pilot_moment",
    "cache_storage",
    "require_raw_cache",
]

_RISK_MODES = ("block", "width", "pooled")
_MIN_CARRIERS = 10


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and numeric")
    return array


def _real_scalar(value, name):
    array = _real_array(value, name)
    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(array)


def _n_ref_value(n_ref):
    value = _real_scalar(n_ref, "n_ref")
    if value != math.floor(value) or value < 4:
        raise ValueError("need n_ref>3 unrelated reference individuals")
    return int(value)


def _ndim(value):
    try:
        return np.asarray(value).ndim
    except ValueError:                       # ragged: a sequence of blocks
        return -1


def _moment_block(block):
    try:
        s, variance, bias = block
    except (TypeError, ValueError):
        raise ValueError(
            "each moment block must be a (correlation, variance, bias) tuple"
        ) from None
    arrays = []
    for name, value in (("correlation", s), ("variance", variance), ("bias", bias)):
        array = _real_array(value, name)
        if (array.ndim != 2 or array.shape[0] != array.shape[1]
                or array.shape[0] == 0):
            raise ValueError(f"{name} moments must be a non-empty square matrix")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} moments must be finite")
        arrays.append(np.asarray(array, dtype=float))
    s, variance, bias = arrays
    k = s.shape[0]
    if variance.shape != (k, k) or bias.shape != (k, k):
        raise ValueError("moment matrices in one block must have the same shape")
    if not np.allclose(s, s.T, rtol=0.0, atol=1e-12):
        raise ValueError("sample correlation moments must be symmetric")
    if not np.allclose(np.diag(s), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("sample correlation moments must have unit diagonal")
    # Preserve the genotype path's Gram products at perfect LD, including
    # roundoff at either endpoint, when callers supply their moments back.
    if max(-s.min(), s.max()) > 1.0 + 1e-10:
        raise ValueError("sample correlations must lie in [-1, 1]")
    if not np.allclose(variance, variance.T, rtol=0.0, atol=1e-12):
        raise ValueError("variance moments must be symmetric")
    if not np.allclose(bias, bias.T, rtol=0.0, atol=1e-12):
        raise ValueError("bias moments must be symmetric")
    if np.any(variance < -1e-12):
        raise ValueError("variance moments must be non-negative")
    diag = np.diag_indices(k)
    if not (np.allclose(variance[diag], 0.0, rtol=0.0, atol=1e-12)
            and np.allclose(bias[diag], 0.0, rtol=0.0, atol=1e-12)):
        raise ValueError("variance and bias moments must have zero diagonal")
    return s, variance, bias


def _moment_blocks(blocks):
    # Validate and reduce each triple before the producer can refill it.
    try:
        return map(_moment_block, blocks)
    except TypeError:
        raise ValueError("need an iterable of moment blocks") from None


def _normalize_indices(indices, sizes):
    m = sum(sizes)
    if indices is None:
        out = []
        start = 0
        for k in sizes:
            out.append(np.arange(start, start + k, dtype=np.int64))
            start += k
        return out
    try:
        values = iter(indices)
    except TypeError:
        raise ValueError("indices must be a sequence matching the LD blocks") from None
    out = []
    seen = np.zeros(m, dtype=bool)
    for i, index in enumerate(values):
        if i >= len(sizes):
            raise ValueError("indices must match the LD blocks")
        k = sizes[i]
        array = np.asarray(index)
        if (array.ndim != 1 or array.shape[0] != k
                or np.issubdtype(array.dtype, np.bool_)
                or not np.issubdtype(array.dtype, np.integer)):
            raise ValueError("each index vector must be a one-dimensional integer "
                             "vector matching its LD block")
        array = np.array(array, dtype=np.int64)     # owned: callers reuse buffers
        if np.any(array < 0) or np.any(array >= m):
            raise ValueError("index vectors must lie in 0..m-1")
        if np.any(seen[array]):
            raise ValueError("index vectors must be disjoint")
        seen[array] = True
        out.append(array)
    if len(out) != len(sizes):
        raise ValueError("indices must match the LD blocks")
    if not np.all(seen):
        raise ValueError("index vectors must cover 0..m-1 exactly once")
    return out


def _position_blocks(positions, n_blocks=None):
    if positions is None:
        return None
    if (isinstance(positions, np.ndarray) and positions.ndim == 1
            and positions.dtype.kind in "iuf"):
        positions = [positions]              # one block's coordinate vector
    try:
        values = [np.array(position, copy=True) for position in positions]
    except TypeError:
        raise ValueError("positions must be a sequence matching the LD blocks") from None
    if n_blocks is not None and len(values) != n_blocks:
        raise ValueError("positions must match the LD blocks")
    return values


def _position_vector(position, k):
    array = _real_array(position, "positions")
    if array.shape != (k,) or not np.isfinite(array).all():
        raise ValueError("invalid positions")
    return np.asarray(array, dtype=float)


def _candidate_lengths(lengths):
    if isinstance(lengths, (str, bytes)):
        raise ValueError("lengths must be an iterable of positive candidate lengths")
    try:
        values = list(lengths)
    except TypeError:
        raise ValueError("lengths must be an iterable of positive candidate lengths") from None
    out = []
    for value in values:
        length = _real_scalar(value, "length")
        if not length > 0:
            raise ValueError("length must be positive")
        if not math.isinf(length) and length not in out:
            out.append(length)
    out.append(math.inf)
    return out


def correlation_moments(genotypes):
    """Raw sample correlation and first-order moments for one genotype block.

    ``genotypes`` has rows as reference individuals and columns as variants.
    Integer hard calls must be 0, 1 or 2. Floating-point inputs are
    continuous, so remove or impute missing codes before casting to float.
    Supply complete, finite, non-monomorphic calls before any shrinkage,
    truncation, quantisation or imputation compression. The returned
    ``(s, v, bias)`` arrays are symmetric; diagonal ``v`` and ``bias`` are zero
    because the sample correlation diagonal is fixed at one. Peak memory is
    about seven ``k x k`` float64 arrays.

    The variance is a first-order expansion. It is too small for variants
    carried by few reference individuals (about half the true variance at
    five minor alleles, within 10% from about twenty), which makes the risk
    and the reduction in fitting N too small. A warning is raised when a
    variant has fewer than ten effective minor-allele carriers.
    """
    s, variance, bias, low = _correlation_moments(genotypes)
    _warn_low_carriers(low, s.shape[0], stacklevel=3)
    return s, variance, bias


def _warn_low_carriers(low, k, blocks=None, stacklevel=2):
    if low:
        where = "" if blocks is None else f" in {blocks} LD blocks"
        warnings.warn(
            f"finite_ld: {low} of {k} variants{where} have fewer than "
            f"{_MIN_CARRIERS} effective minor-allele carriers in the reference; "
            "the first-order LD variance is too small for them, so the "
            "estimated risk is optimistic. Drop them from the moment "
            "calculation or read the adjusted N as an upper bound.",
            RuntimeWarning, stacklevel=stacklevel)


def _correlation_moments(genotypes):
    """Moments and the number of variants with few effective carriers."""
    g = _real_array(genotypes, "genotypes")
    if (g.ndim != 2 or g.shape[0] < 4 or g.shape[1] < 1
            or (g.dtype.kind == "f" and not np.isfinite(g).all())):
        raise ValueError("need a complete genotype matrix with at least four rows")
    if g.dtype.kind in "iu" and (g.min() < 0 or g.max() > 2):
        bad = np.count_nonzero(g < 0) + np.count_nonzero(g > 2)
        raise ValueError(
            f"found {bad} hard call(s) outside {{0, 1, 2}} (PLINK uses -1 for "
            "missing calls). Remove or impute missing calls before fitting.")
    g = np.asarray(g, dtype=float)
    if np.any(np.ptp(g, axis=0) == 0):
        raise ValueError("remove monomorphic columns")
    n, k = g.shape
    z = g - g.mean(axis=0, keepdims=True)
    z /= np.linalg.norm(z, axis=0, keepdims=True)
    s = z.T @ z
    s = 0.5 * (s + s.T)
    np.fill_diagonal(s, 1.0)
    z2 = z * z
    h = z2.T @ z2
    h = 0.5 * (h + h.T)
    cross = (z2 * z).T @ z
    t = cross + cross.T
    f = np.diag(h)
    # 1 / sum(z^4) is close to the minor-allele count of a rare variant.
    low = int(np.sum(f > 1.0 / _MIN_CARRIERS))
    f_pair = f[:, None] + f[None, :]
    scale = n / (n - 1.0)
    variance = np.maximum(
        0.0, (h - s * t + s * s * (f_pair + 2.0 * h) / 4.0) * scale)
    bias = (s * (3.0 * f_pair + 2.0 * h) / 8.0 - 0.5 * t) * scale
    diag = np.diag_indices(k)
    variance[diag] = 0.0
    bias[diag] = 0.0
    return s, variance, bias, low


def gaussian_moments(corr, n_ref, *, check_psd=False):
    """Approximate raw-correlation moments from a full-precision matrix.

    ``corr`` must be a raw symmetric correlation matrix before ridge
    shrinkage, truncation or quantisation. ``n_ref`` is the number of
    unrelated reference individuals. The approximation is
    ``v=(1-s^2)^2/(n_ref-1)`` and ``bias=-s(1-s^2)/(2(n_ref-1))``. For
    low-frequency variants (MAF 1-5%) the risk it gives is off in either
    direction (about 15% too small with 64 individuals, 30-40% too large
    from 500 up), a pair in perfect sample LD gets zero variance
    whatever its true correlation, and it needs checking for related
    individuals and dosages. Prefer genotype moments. ``check_psd=True``
    adds an eigendecomposition (cubic in the block width) and rejects a
    matrix that is not positive semidefinite.
    """
    n_ref = _n_ref_value(n_ref)
    s = _real_array(corr, "corr")
    if s.dtype == np.int8:
        raise ValueError("need raw unquantised correlations; int8 values are not unit-scale correlations")
    if (s.ndim != 2 or s.shape[0] != s.shape[1] or not s.size
            or not np.isfinite(s).all()
            or not np.allclose(s, s.T, rtol=0.0, atol=1e-6)
            or not np.allclose(np.diag(s), 1.0, rtol=0.0, atol=1e-6)
            or np.max(np.abs(s)) > 1.0 + 1e-6):
        raise ValueError("need a symmetric correlation matrix with unit diagonal")
    s = np.asarray(s, dtype=float)
    s = np.clip(0.5 * (s + s.T), -1.0, 1.0)
    np.fill_diagonal(s, 1.0)
    if check_psd and np.linalg.eigvalsh(s)[0] < -1e-9:
        raise ValueError("need a symmetric positive semidefinite correlation matrix")
    variance = (1.0 - s * s) ** 2 / (n_ref - 1.0)
    bias = -s * (1.0 - s * s) / (2.0 * (n_ref - 1.0))
    diag = np.diag_indices(s.shape[0])
    variance[diag] = 0.0
    bias[diag] = 0.0
    return s, variance, bias


def _kernel(position, length):
    if math.isinf(length):
        return None
    return np.exp(-0.5 * ((position[:, None] - position[None, :]) / length) ** 2)


def _block_sums(s, variance, bias, position, candidates):
    """Off-diagonal sums one block contributes to the pooled quadratic.

    Returns ``base`` and, per candidate length, ``numerator`` and
    ``denominator``. The estimated squared error of the block at multiplier
    ``t`` is ``base - 2 t numerator + t^2 denominator`` (the note's
    Equation (4) summed over ordered pairs).
    """
    k = len(s)
    sb = s * bias
    signal = s * s - variance - sb           # estimates r^2 + r b
    s2 = s * s
    base = float(np.sum(signal - sb)) - k
    numerator = np.empty(len(candidates))
    denominator = np.empty(len(candidates))
    for c, length in enumerate(candidates):
        weight = _kernel(position, length)
        if weight is None:
            numerator[c] = float(np.sum(signal)) - k
            denominator[c] = float(np.sum(s2)) - k
        else:
            numerator[c] = float(np.sum(weight * signal)) - k
            denominator[c] = float(np.sum(weight * weight * s2)) - k
    return base, numerator, denominator


def _choose(base, numerator, denominator, candidates, m):
    """Pooled multiplier and length with least estimated squared error."""
    best = (math.inf, 0.0, math.inf, 0)
    total = float(np.sum(base))
    for c, length in enumerate(candidates):
        num = float(np.sum(numerator[:, c]))
        den = float(np.sum(denominator[:, c]))
        t = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 0.0
        loss = (total - 2.0 * t * num + t * t * den) / m
        if loss < best[0]:
            best = (loss, t, length, c)
    return best


def _fit_blocks(moment_blocks, positions, lengths, owned=False):
    """One pass over moment blocks: sums, pooled choice, fitted LD.

    ``moment_blocks`` is an iterable of validated ``(s, v, bias)`` tuples and
    may be a generator; only the sample correlations are kept. With
    ``owned`` they are scaled in place into the fitted LD.
    """
    candidates = _candidate_lengths(lengths)
    tapered = len(candidates) > 1
    correlations, kept_positions = [], []
    base, numerator, denominator = [], [], []
    for i, (s, variance, bias) in enumerate(moment_blocks):
        if positions is not None and i >= len(positions):
            raise ValueError("positions must match the LD blocks")
        position = None
        if tapered:
            if positions is None:
                raise ValueError("distance shrinkage needs positions")
            position = _position_vector(positions[i], len(s))
        b, num, den = _block_sums(s, variance, bias, position, candidates)
        base.append(b)
        numerator.append(num)
        denominator.append(den)
        correlations.append(s if owned else s.copy())
        kept_positions.append(position)
    if not correlations:
        raise ValueError("need at least one LD block")
    if positions is not None and len(positions) != len(correlations):
        raise ValueError("positions must match the LD blocks")
    sizes = np.array([len(s) for s in correlations], dtype=np.int64)
    base = np.array(base)
    numerator = np.array(numerator)
    denominator = np.array(denominator)
    loss, t, length, c = _choose(base, numerator, denominator, candidates,
                                 int(sizes.sum()))
    for fit, position in zip(correlations, kept_positions):
        if position is not None and not math.isinf(length):
            fit *= t * _kernel(position, length)
        else:
            fit *= t
        np.fill_diagonal(fit, 1.0)
    error = base - 2.0 * t * numerator[:, c] + t * t * denominator[:, c]
    stats = {
        "sizes": sizes,
        "error": error,                 # estimated ||R_b - L_b||_F^2, unclipped
        "r2": base + sizes,             # estimated tr(R_b^2)
    }
    settings = dict(multiplier=float(t), length=float(length),
                    unclipped_loss=float(loss))
    return correlations, max(float(loss), 0.0), settings, stats


def regularize(blocks, positions=None, lengths=()):
    """Pool raw moment blocks, choose shrinkage and estimate residual risk.

    ``blocks`` is an iterable of ``(s, v, bias)`` moment tuples. With
    ``positions`` (one coordinate vector per block in the same length units as
    ``lengths``), candidates use ``w=t*exp(-(x_i-x_j)^2/(2*length^2))``;
    the identity ridge (infinite length) is always included. Pooled sums are
    formed before clipping ``t`` to ``[0, 1]``. Returns dense fitted
    correlation matrices, the pooled ``risk`` ``q = sum d_hat / m`` clipped at
    zero, and a settings dictionary.
    """
    fits, risk, settings, _ = _fit_blocks(
        _moment_blocks(blocks), _position_blocks(positions), lengths)
    return fits, risk, settings


def _check_gwas_noise(e, *, fitting):
    if (not e.size or not np.isfinite(e).all()
            or not np.allclose(e, e.T, rtol=0.0, atol=1e-14)):
        raise ValueError("gwas_noise must be a symmetric finite covariance")
    smallest = np.linalg.eigvalsh(e)[0]
    if fitting and smallest <= 0.0:
        raise ValueError("gwas_noise must be positive definite")
    if smallest < 0.0:
        raise ValueError("gwas_noise must be positive semidefinite")


def fit_noise(gwas_noise, effect_moment, risk):
    """Adjust one- or two-trait GWAS noise for residual LD risk.

    ``gwas_noise`` must be positive definite, excluding zero noise.
    Returns fitting sample sizes ``n`` (shape ``(1,)`` or ``(2,)``) and, for
    two traits, the fitting sampling-error correlation. Original GWAS N and
    sampling-error correlation are not modified in place.
    """
    e = np.atleast_2d(_real_array(gwas_noise, "gwas_noise").astype(float))
    a = np.atleast_2d(_real_array(effect_moment, "effect_moment").astype(float))
    r = _real_scalar(risk, "risk")
    if e.shape not in ((1, 1), (2, 2)) or a.shape != e.shape or r < 0.0:
        raise ValueError("need conformable one- or two-trait moments and nonnegative risk")
    _check_gwas_noise(e, fitting=True)
    if not np.isfinite(a).all() or not np.allclose(a, a.T, rtol=0.0, atol=1e-14):
        raise ValueError("invalid covariance")
    if np.linalg.eigvalsh(a)[0] < -1e-15:
        raise ValueError("effect_moment must be positive semidefinite")
    cov = e + r * a
    if not np.isfinite(cov).all() or np.any(np.diag(cov) <= 0.0):
        raise ValueError("invalid adjusted covariance")
    n = 1.0 / np.diag(cov)
    if len(n) == 2:
        c = float(cov[0, 1] * np.sqrt(n[0] * n[1]))
    else:
        c = None
    return n, c


def pilot_moment(blocks, marginal, gwas_noise):
    """Pooled per-variant effect second moment for one or more traits.

    ``marginal`` has one row per variant and one column per trait.
    ``gwas_noise`` is the matching symmetric positive semidefinite
    covariance, or a nonnegative scalar for one trait. Zero noise is
    allowed here because the pilot only subtracts the covariance.
    The estimate uses the supplied GWAS summaries and is exploratory: prefer
    an external or held-out estimate when one is available. An estimate that
    is not positive semidefinite raises rather than being floored.
    """
    m = 0
    denominator = 0.0
    for s, variance, bias in _moment_blocks(blocks):
        m += len(s)
        denominator += np.sum(s * s - variance - 2.0 * s * bias)
    if not m:
        raise ValueError("need at least one LD block")
    y = _real_array(marginal, "marginal").astype(float)
    if y.ndim == 1:
        y = y[:, None]
    e = np.atleast_2d(_real_array(gwas_noise, "gwas_noise").astype(float))
    if y.ndim != 2 or len(y) != m or e.shape != (y.shape[1],) * 2:
        raise ValueError("check dimensions")
    if not np.isfinite(y).all():
        raise ValueError("marginal effects must be finite")
    _check_gwas_noise(e, fitting=False)
    if denominator <= 0.0:
        raise ValueError("unresolved LD second moment")
    a = (y.T @ y - m * e) / denominator
    a = 0.5 * (a + a.T)
    if not np.isfinite(a).all():
        raise ValueError("non-finite pilot effect moment")
    if np.linalg.eigvalsh(a)[0] < -1e-15:
        raise ValueError(
            "the pilot effect moment is not positive semidefinite (weak or "
            "null signal); supply an external effect moment")
    return a


@dataclass(frozen=True)
class FiniteLD:
    """Fitted finite-reference LD blocks and their estimated residual risk.

    Build with :meth:`from_genotypes`, :meth:`from_correlation`,
    :meth:`from_moments` or :meth:`from_cache`.
    Only the fitted blocks and three numbers per block are kept.

    Fields:

    - ``blocks``: tuple of ``(correlation, index)`` pairs, a dense regularised
      correlation matrix and its variants' original index vector.
    - ``risk``: pooled per-variant squared LD error, clipped at zero;
      :attr:`block_risk` resolves it by block.
    - ``settings``: read-only mapping (``MappingProxyType``) of the fitted
      regularisation: ``multiplier``, taper ``length`` and ``unclipped_loss``.
    - ``block_sizes``: variants per block (read-only array).
    - ``block_error``: per-block estimate of ``||R_b - L_b||_F^2``, unclipped
      (read-only array).
    - ``block_r2``: per-block estimate of ``tr(R_b^2)`` (read-only array).
    - ``n_ref``: reference sample size, or ``None`` when not supplied.
    - ``low_carrier``: ``(variants, blocks)`` counts flagged for too few
      minor-allele carriers; set by :meth:`from_genotypes`, else ``None``.
    """

    blocks: tuple = field(repr=False)
    risk: float
    settings: MappingProxyType
    block_sizes: np.ndarray = field(repr=False)
    block_error: np.ndarray = field(repr=False)   # est. ||R_b - L_b||_F^2
    block_r2: np.ndarray = field(repr=False)      # est. tr(R_b^2)
    n_ref: int | None = None
    low_carrier: tuple | None = None    # (variants, blocks) flagged; genotype builds

    @property
    def m(self):
        """Total number of variants across all blocks."""
        return int(self.block_sizes.sum())

    @property
    def block_risk(self):
        """Each block's own estimated squared LD error per variant.

        Clipped at zero; a singleton has none. Without clipping the
        variant-weighted mean is the pooled ``risk``.
        """
        return np.maximum(self.block_error, 0.0) / self.block_sizes

    @classmethod
    def _build(cls, moment_blocks, n_blocks, indices, positions, lengths, n_ref,
               owned=False):
        fits, risk, settings, stats = _fit_blocks(
            moment_blocks, _position_blocks(positions, n_blocks), lengths, owned)
        if callable(n_ref):                  # known once the blocks are read
            n_ref = n_ref()
        index_vectors = _normalize_indices(indices, [len(f) for f in fits])
        fitted = tuple((fit, index) for fit, index in zip(fits, index_vectors))
        for name in ("sizes", "error", "r2"):
            stats[name].setflags(write=False)
        return cls(fitted, float(risk), MappingProxyType(dict(settings)),
                   stats["sizes"], stats["error"], stats["r2"],
                   None if n_ref is None else _n_ref_value(n_ref))

    @classmethod
    def from_moments(cls, blocks, *, indices=None, positions=None, lengths=(),
                     n_ref=None):
        """Fit from an iterable of (correlation, variance, bias) triples.

        Each triple has the form returned by :func:`correlation_moments`.
        The producer can reuse its arrays after each yield. By default
        variants follow block order. Supply ``indices`` to map blocks to
        summary rows, ``positions`` and ``lengths`` for a distance taper
        (see :func:`regularize`), and ``n_ref`` for the width risk rule
        and reference-size diagnostics.
        """
        return cls._build(_moment_blocks(blocks), None, indices, positions, lengths, n_ref)

    @classmethod
    def from_genotypes(cls, genotype_blocks, *, indices=None, positions=None,
                       lengths=()):
        """Estimate moments from aligned complete reference genotype blocks.

        Supply integer hard calls (0, 1 or 2) or continuous floating-point
        values without missing codes. ``genotype_blocks`` may be a generator.
        Each block is reduced to its correlation before the next is read.
        Peak memory is the fitted blocks plus the temporaries of the widest
        block (about seven ``k x k`` arrays and three genotype-sized ones).
        """
        if isinstance(genotype_blocks, np.ndarray):
            if genotype_blocks.ndim != 2:
                raise ValueError("need complete two-dimensional genotype blocks")
            genotype_blocks = [genotype_blocks]
        try:
            iterator = iter(genotype_blocks)
        except TypeError:
            raise ValueError("need complete two-dimensional genotype blocks") from None
        rows = []

        def moments():
            # Each block is reduced before the next is requested, so a
            # producer may reuse one genotype buffer.
            for genotypes in iterator:
                g = _real_array(genotypes, "genotypes")
                if g.ndim != 2:
                    raise ValueError("need complete two-dimensional genotype blocks")
                if rows and g.shape[0] != rows[0]:
                    raise ValueError("genotype blocks need the same reference individuals")
                rows[:] = [g.shape[0]]
                *block, n_low = _correlation_moments(g)
                low[0] += n_low
                low[1] += bool(n_low)
                yield block

        low = [0, 0]
        model = cls._build(moments(), None, indices, positions, lengths,
                           lambda: rows[0], owned=True)
        _warn_low_carriers(low[0], model.m, blocks=low[1], stacklevel=3)
        return replace(model, low_carrier=tuple(low))

    @classmethod
    def from_cache(cls, blocks, storage, **kwargs):
        """Model from rows of an LD cache: ``from_correlation`` after a check.

        ``blocks`` are the cache's blocks, or principal subsets of them for
        the variants a GWAS matches, and ``storage`` is :func:`cache_storage`
        of the cache's own blocks and metadata. If the cache contains
        monomorphic variants, pass the subset selection to ``cache_storage``
        to check only the rows being fitted. See :func:`require_raw_cache`.
        """
        require_raw_cache(storage)
        blocks = list(blocks)
        if "n_selected" in storage and sum(len(idx) for _, idx in blocks) != storage["n_selected"]:
            raise ValueError("the LD blocks do not match the cache selection size")
        return cls.from_correlation(blocks, storage["n_ref"], **kwargs)

    @classmethod
    def from_correlation(cls, blocks, n_ref, *, positions=None, lengths=(),
                         check_psd=False):
        """Estimate Gaussian moments from raw unshrunk correlation blocks.

        ``blocks`` is one dense symmetric correlation matrix or a sequence of
        ``(corr, indices)`` pairs (or bare matrices with contiguous default
        indices), each its own array. Stored quantised, truncated or already shrunk matrices are
        not raw inputs for this Gaussian approximation.
        """
        n_ref = _n_ref_value(n_ref)
        raw_blocks = []
        default_start = 0
        if isinstance(blocks, np.ndarray) or hasattr(blocks, "shape"):
            array = _real_array(blocks, "corr")
            if array.ndim != 2:
                raise ValueError("need a square raw correlation matrix")
            raw_blocks.append((blocks, np.arange(array.shape[0], dtype=np.int64)))
        elif (isinstance(blocks, tuple) and len(blocks) == 2
              and _ndim(blocks[0]) == 2 and _ndim(blocks[1]) == 1):
            raw_blocks.append((blocks[0], np.asarray(blocks[1])))
        else:
            try:
                items = list(blocks)
            except TypeError:
                raise ValueError("need a correlation matrix or a sequence of blocks") from None
            if not items:
                raise ValueError("need at least one LD block")
            for item in items:
                if (isinstance(item, tuple) and len(item) == 2
                        and _ndim(item[0]) == 2):
                    corr, index = item
                else:
                    corr, index = item, None
                if index is None:
                    array = _real_array(corr, "corr")
                    if array.ndim != 2:
                        raise ValueError("need a square raw correlation matrix")
                    index = np.arange(default_start, default_start + array.shape[0],
                                      dtype=np.int64)
                    default_start += array.shape[0]
                raw_blocks.append((corr, index))
        indices = [np.asarray(index) for _, index in raw_blocks]
        return cls._build(
            (gaussian_moments(corr, n_ref, check_psd=check_psd)
             for corr, _ in raw_blocks),
            len(raw_blocks), indices, positions, lengths, n_ref, owned=True)

    def with_n_ref(self, n_ref):
        """This model with a reference size supplied at fit time.

        ``None`` returns the model unchanged; a count that differs from the
        stored one raises.
        """
        if n_ref is None:
            return self
        if self.n_ref is None:
            return replace(self, n_ref=_n_ref_value(n_ref))
        if n_ref != self.n_ref:
            raise ValueError(
                f"n_ref={n_ref} conflicts with finite_ld.n_ref={self.n_ref}")
        return self

    def _risks(self, risk):
        if risk not in _RISK_MODES:
            raise ValueError("risk must be 'block', 'width' or 'pooled'")
        if risk == "pooled":
            return np.full(len(self.blocks), _risk_value(self.risk))
        if risk == "width":
            if self.n_ref is None:
                raise ValueError("risk='width' needs the reference size n_ref")
            return (self.block_sizes - 1.0) / (self.n_ref - 1.0)
        return self.block_risk

    def _base_record(self, risk, risks, local_signal):
        record = {
            "status": "working_likelihood_adjustment",
            "risk": _risk_value(self.risk),
            "risk_mode": risk,
            "block_risk": _vector_summary(risks),
            "local_signal": local_signal,
            "settings": _settings_record(self.settings),
            "n_ref": self.n_ref,
            "m": self.m,
            "n_blocks": len(self.blocks),
            "risk_estimate_negative_by_block": (self.block_error < 0.0).tolist(),
        }
        if float(np.sum(self.block_error)) < 0.0:
            record["risk_estimate_negative"] = True
        if self.low_carrier is not None:
            record["low_carrier_variants"], record["low_carrier_blocks"] = self.low_carrier
        return record

    def _stress(self, added):
        """Largest relative variance added by LD error, and the regime flag.

        The first-order pair expansion and the scalar match are intended for
        ``k_b / n_ref << 1`` and added variance well below the GWAS variance.
        The ratio is per trait: with two traits a contrast between them can
        be stressed while both marginal ratios are small.
        """
        width = (float(self.block_sizes.max()) / (self.n_ref - 1.0)
                 if self.n_ref else None)
        return {
            "max_added_variance_ratio": float(added),
            "max_width_over_n_ref": width,
            "stress": bool(added >= 1.0 or (width is not None and width >= 1.0)),
        }

    def _block_r2(self):
        """Estimated ``tr(R_b^2)``, which is at least the block width."""
        return np.maximum(self.block_r2, self.block_sizes)

    def adjust_univariate(self, beta_hat, n_eff, *, effect_moment=None,
                          risk="block", local_signal=0.5):
        """Return fitted LD blocks, adjusted fitting N and a record.

        The returned vector has one fitting N per variant. It is constant
        within a block when the input N is constant there.
        ``local_signal`` in ``[0, 1]`` is the weight on the block's own
        effect second moment; the rest goes to the pooled moment, which is
        ``effect_moment`` when supplied (for example ``h2/m`` from an
        external source) and otherwise the pilot from all summaries. Both
        estimates use the summaries being fitted and are floored at zero;
        they need ``n_eff`` constant inside each LD block. The record
        summarises original and fitting N over variants and the applied
        risk and signal over blocks (minimum, median and maximum).
        A zero pooled LD multiplier for multi-variant blocks or a negative
        unclipped block risk raises a warning.
        """
        beta = _real_array(beta_hat, "beta_hat").astype(float)
        if beta.ndim != 1 or not np.isfinite(beta).all():
            raise ValueError("beta_hat must be a finite one-dimensional vector")
        if beta.shape[0] != self.m:
            raise ValueError("beta_hat length must match the fitted LD blocks")
        n = _n_vector(n_eff, self.m)
        w = _weight(local_signal)
        risks = self._risks(risk)
        record = self._base_record(risk, risks, w)
        if effect_moment is None or w > 0.0:
            excess = np.empty(len(self.blocks))
            for b, (_, index) in enumerate(self.blocks):
                n_block = n[index]
                if np.any(n_block != n_block[0]):
                    raise ValueError(
                        "the effect moment from the summaries requires n_eff "
                        "constant within each LD block; supply effect_moment "
                        "and local_signal=0")
                y = beta[index]
                excess[b] = float(y @ y) - len(index) / float(n_block[0])
        if effect_moment is None:
            denominator = self._pilot_denominator()
            a = float(np.sum(excess)) / denominator
            if not np.isfinite(a):
                raise ValueError("non-finite pilot effect moment; supply effect_moment")
            record.update(pilot_numerator=float(np.sum(excess)),
                          pilot_denominator=denominator)
            source = "pilot"
            if a < 0.0:
                if w < 1.0:
                    warnings.warn(
                        "finite_ld: the pilot effect moment is negative (no "
                        "detectable signal) and is set to zero. Supply "
                        "effect_moment to override.", RuntimeWarning, stacklevel=2)
                record["pilot_floored"] = True
                a = 0.0
        else:
            a = _univariate_moment(effect_moment)
            source = "supplied"
        moments = np.full(len(self.blocks), a)
        if w > 0.0:
            local = np.maximum(excess, 0.0) / self._block_r2()
            moments = (1.0 - w) * moments + w * local
        n_fit = n.copy()
        added = 0.0
        for (_, index), q, a_block in zip(self.blocks, risks, moments):
            extra = float(q) * float(a_block)
            if extra > 0.0:
                added = max(added, float(np.max(n[index])) * extra)
                n_fit[index] = 1.0 / (1.0 / n[index] + extra)
        if not np.isfinite(n_fit).all() or np.any(n_fit <= 0.0):
            raise ValueError("adjusted fitting sample sizes must be positive and finite")
        record.update({
            "effect_moment": float(a),
            "effect_moment_source": source,
            "effect_moment_block": _vector_summary(moments),
            "n_eff_input": _vector_summary(n),
            "n_eff_fit": _vector_summary(n_fit),
            **self._stress(added),
        })
        if any(record["risk_estimate_negative_by_block"]):
            block = int(np.argmin(self.block_error))
            warnings.warn(self._unresolved_moment_message(block) +
                          "; negative squared LD error estimate clipped to zero",
                          RuntimeWarning, stacklevel=2)
        elif self.settings["multiplier"] == 0.0 and self.block_sizes.max() > 1:
            block = int(np.argmax(self.block_sizes))
            warnings.warn(self._unresolved_moment_message(block) +
                          "; fitted LD reduced to the identity",
                          RuntimeWarning, stacklevel=2)
        return list(self.blocks), n_fit, record

    def adjust_bivariate(self, beta_hat1, beta_hat2, n_eff1, n_eff2, *,
                         cross_corr=0.0, effect_moment=None, risk="block",
                         local_signal=0.5):
        """Return fitted blocks, adjusted N1/N2, fitted cross-correlation and a record.

        ``cross_corr`` is the original GWAS sampling-error correlation. The
        returned cross-correlation includes shared-LD uncertainty even when
        ``cross_corr`` is zero; do not read it as biological overlap. bipred
        accepts one cross-correlation. With ``risk="pooled"``,
        ``local_signal=0`` and the same N1 and N2 in every block the
        adjusted value is common to all blocks. Otherwise each block has
        its own, and the variant-weighted mean is returned: the closest
        single value in Kullback-Leibler divergence. The record gives the
        range it replaces and the root-mean-square deviation
        (``cross_corr_rms``); a warning is raised above 0.1. With effects
        concentrated in a few blocks and genetic and sampling correlations
        of opposite sign, the mean overstated the size of the genetic
        correlation in simulation. ``effect_moment`` is a ``2x2`` matrix.
        """
        beta1 = _real_array(beta_hat1, "beta_hat1").astype(float)
        beta2 = _real_array(beta_hat2, "beta_hat2").astype(float)
        for name, beta in (("beta_hat1", beta1), ("beta_hat2", beta2)):
            if beta.ndim != 1 or not np.isfinite(beta).all():
                raise ValueError(f"{name} must be a finite one-dimensional vector")
            if beta.shape[0] != self.m:
                raise ValueError(f"{name} length must match the fitted LD blocks")
        n1 = _n_vector(n_eff1, self.m)
        n2 = _n_vector(n_eff2, self.m)
        c_input = _cross_corr_value(cross_corr)
        w = _weight(local_signal)
        risks = self._risks(risk)
        record = self._base_record(risk, risks, w)
        noises = []
        excess = []
        for _, index in self.blocks:
            n1_block = n1[index]
            n2_block = n2[index]
            if (np.any(n1_block != n1_block[0])
                    or np.any(n2_block != n2_block[0])):
                raise ValueError(
                    "bivariate adjustment requires n_eff1 and n_eff2 constant "
                    "within each LD block")
            N1 = float(n1_block[0])
            N2 = float(n2_block[0])
            off = c_input / math.sqrt(N1 * N2)
            noise = np.array([[1.0 / N1, off], [off, 1.0 / N2]])
            noises.append(noise)
            y = np.column_stack((beta1[index], beta2[index]))
            excess.append(y.T @ y - len(index) * noise)
        if effect_moment is None:
            denominator = self._pilot_denominator()
            numerator = np.sum(excess, axis=0)
            a = 0.5 * (numerator + numerator.T) / denominator
            if not np.isfinite(a).all():
                raise ValueError("non-finite pilot effect moment; supply effect_moment")
            record.update(
                pilot_numerator=[[float(x) for x in row] for row in numerator],
                pilot_denominator=denominator)
            source = "pilot"
            a, floored = _psd_part(a)
            if floored:
                # A trait without detectable signal keeps next to no
                # variance, and with it next to no covariance; the
                # projection can leave a small positive variance where the
                # raw estimate had none.
                if w < 1.0:
                    warnings.warn(
                        "finite_ld: the pilot effect moment was not positive "
                        "semidefinite (weak signal in at least one trait) and "
                        "was projected. Supply effect_moment to override.",
                        RuntimeWarning, stacklevel=2)
                record["pilot_floored"] = True
        else:
            a = _bivariate_moment(effect_moment)
            source = "supplied"
        n1_fit = np.empty(self.m, dtype=float)
        n2_fit = np.empty(self.m, dtype=float)
        fitted_c = np.empty(len(self.blocks))
        trace = np.empty((len(self.blocks), 2))
        added = 0.0
        r2 = self._block_r2()
        for b, ((_, index), noise, q) in enumerate(zip(self.blocks, noises, risks)):
            a_block = a
            if w > 0.0:
                local, _ = _psd_part(excess[b] / r2[b])
                a_block = (1.0 - w) * a + w * local
            fitted_n, fitted_c[b] = fit_noise(noise, a_block, float(q))
            n1_fit[index] = float(fitted_n[0])
            n2_fit[index] = float(fitted_n[1])
            trace[b] = np.diag(a_block)
            added = max(added, float(q) * float(np.max(np.diag(a_block) / np.diag(noise))))
        c_fit = float(np.sum(self.block_sizes * fitted_c) / self.m)
        if not (-1.0 < c_fit < 1.0):
            raise ValueError("adjusted cross-correlation must lie in (-1, 1)")
        spread = float(np.sqrt(np.sum(self.block_sizes * (fitted_c - c_fit) ** 2)
                               / self.m))
        if spread > 0.1:
            warnings.warn(
                "finite_ld: the adjusted cross-trait sampling correlation "
                f"ranges from {fitted_c.min():.3f} to {fitted_c.max():.3f} "
                f"across LD blocks; bipred uses their weighted mean {c_fit:.3f}.",
                RuntimeWarning, stacklevel=2)
        record.update({
            "effect_moment": [[float(x) for x in row] for row in a],
            "effect_moment_source": source,
            "effect_moment_block": {"trait1": _vector_summary(trace[:, 0]),
                                    "trait2": _vector_summary(trace[:, 1])},
            "cross_corr_input": c_input,
            "cross_corr_fit": c_fit,
            "cross_corr_block": _vector_summary(fitted_c),
            "cross_corr_rms": spread,
            "n_eff_input": _vector_summary(n1),
            "n_eff_fit": _vector_summary(n1_fit),
            "n_eff2_input": _vector_summary(n2),
            "n_eff2_fit": _vector_summary(n2_fit),
            **self._stress(added),
        })
        return list(self.blocks), n1_fit, n2_fit, c_fit, record

    def _unresolved_moment_message(self, block):
        return (f"finite_ld: unresolved LD second moment for block {block + 1} "
                f"(n_ref={self.n_ref}, block width={self.block_sizes[block]}, "
                f"multiplier={self.settings['multiplier']:.6g})")

    def _pilot_denominator(self):
        denominator = float(np.sum(self.block_r2))
        if denominator <= 0.0 or not np.isfinite(denominator):
            block = int(np.argmin(self.block_r2 / self.block_sizes))
            raise ValueError(self._unresolved_moment_message(block))
        return denominator


def _viprs_payload(filename):
    """A VIPRS D32 cache still has the precision of its int8 source."""
    from .reference_identity import read_reference_record, reference_record_path

    # The loader exposes the generation-specific <cache>.dat.* mapping,
    # not the header path. A stale report names a different generation.
    path, sep, _ = str(filename).rpartition(".dat.")
    if not sep:
        return False
    payload = Path(filename).name
    report = Path(path + ".viprs.json")
    identity = Path(reference_record_path(path))
    try:
        if report.is_file():
            with report.open(encoding="utf-8") as handle:
                files = json.load(handle)["files"]
            if any(f["path"] == payload for f in files):
                return True
        # Binding an identity can hash the whole panel. Only check candidate
        # imports, since bipred records storage even for unadjusted fits.
        if not identity.is_file() or b"viprs" not in identity.read_bytes().lower():
            return False
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot verify LD source for {path!r}") from exc
    record = read_reference_record(path)
    return bool(record and record["status"] == "bound"
                and (record.get("labelled_by") == "ld-import-viprs"
                     or str(record.get("source")).partition(" ")[0] == "VIPRS")
                and any(entry.startswith(payload + "\0") for entry in record["payload_binding"]))


def cache_storage(blocks, metadata, *, selection=None):
    """How an LD cache stores its LD, as far as a finite-reference model cares.

    ``blocks`` are the cache's own blocks and ``metadata`` its metadata
    mapping. Read them before subsetting or copying. A principal subset
    of a low-rank block can be dense, and a copied VIPRS matrix loses
    its link to the import report and reference identity. Pass the same
    ``selection`` as to :func:`ldpred3.subset_ld_blocks` to check reference
    frequencies on those rows alone. Returns a JSON-ready dict for
    :func:`require_raw_cache` and :meth:`FiniteLD.from_cache`.
    """
    ridge = metadata.get("ridge") if metadata.get("ridge_recorded", True) else None
    shrunk = metadata.get("shrinkage") is not None
    n_ref = metadata.get("n_ref")
    payloads = set()
    total = 0
    for corr, index in blocks:
        if not isinstance(corr, np.ndarray) or corr.dtype.kind != "f":
            full_precision = False
            break
        total += len(index)
        if isinstance(corr, np.memmap) and corr.filename:
            payloads.add(corr.filename)
    else:
        full_precision = True
    decoded = full_precision and any(_viprs_payload(path) for path in payloads)
    storage = {
        "full_precision": full_precision and not decoded,
        "ridge": None if ridge is None else float(ridge),
        "shrunk": shrunk if metadata.get("shrinkage_recorded", True) else None,
        "n_ref": np.asarray(n_ref).tolist(),   # preserve invalid fractions until preflight
    }
    if decoded:
        storage["quantised_source"] = "VIPRS"
    if storage["full_precision"]:
        keep = None
        if selection is not None:
            from .ld import _normalise_ld_selection
            keep = _normalise_ld_selection(selection, total)
            storage["n_selected"] = len(keep)
        if metadata.get("reference_af") is not None:
            af = np.asarray(metadata["reference_af"])
            if af.shape != (total,):
                raise ValueError("reference_af must match the source cache")
            if keep is not None:
                af = af[keep]
            # A unit diagonal and zero off-diagonals also describe a genuine
            # independent SNP. Only the reference frequencies distinguish it.
            fixed = np.count_nonzero(af == 0) + np.count_nonzero(af == 1)
            if fixed:
                storage["monomorphic"] = int(fixed)
    return storage


def require_raw_cache(storage):
    """Refuse a cache whose LD cannot give a finite-reference model.

    The model estimates the sampling error of the reference from its
    correlations and its size, so the cache must hold full-precision LD
    with a recorded zero ridge and no shrinkage, at least four individuals
    and no known monomorphic variants. ``storage`` is the :func:`cache_storage`
    record. A missing transformation record requires rebuilding the cache.
    """
    problems = []
    if storage["n_ref"] is None:
        problems.append("records no reference size (n_ref)")
    else:
        _n_ref_value(storage["n_ref"])
    if storage.get("monomorphic"):
        problems.append(f"contains {storage['monomorphic']} monomorphic reference "
                        "variant(s). Exclude them from the LD and summaries and "
                        "pass the same selection to cache_storage")
    if storage["shrunk"] is None:
        problems.append("does not record shrinkage (rebuild the cache)")
    elif storage["shrunk"]:
        problems.append("holds shrunk LD")
    if storage["ridge"] is None:
        problems.append("does not record the ridge (rebuild the cache)")
    elif storage["ridge"]:
        problems.append(f"holds LD with a ridge of {storage['ridge']:g}")
    if storage.get("quantised_source"):
        problems.append(f"stores LD decoded from quantised {storage['quantised_source']} int8 values")
    elif not storage["full_precision"]:
        problems.append("stores quantised (D8) or low-rank (LR8) blocks")
    if problems:
        raise ValueError(
            "finite_ld needs a full-precision LD cache without ridge or "
            "shrinkage that records its reference size, for example from "
            "'ldpred3 ld-build --ld-float32'; this cache "
            + " and ".join(problems))


def _psd_part(matrix):
    """Nearest positive semidefinite symmetric matrix, and whether it moved."""
    matrix = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(matrix)
    if values[0] >= -1e-15:
        return matrix, False
    out = (vectors * np.maximum(values, 0.0)) @ vectors.T
    return 0.5 * (out + out.T), True


def _weight(local_signal):
    value = _real_scalar(local_signal, "local_signal")
    if not 0.0 <= value <= 1.0:
        raise ValueError("local_signal must lie in [0, 1]")
    return value


def _n_vector(n_eff, m):
    array = _real_array(n_eff, "n_eff").astype(float)
    if array.ndim == 0:
        value = float(array)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("n_eff must contain only finite positive values")
        return np.full(m, value, dtype=float)
    if array.shape != (m,):
        raise ValueError(f"n_eff must be a scalar or length-{m} vector")
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise ValueError("n_eff must contain only finite positive values")
    return array


def _risk_value(risk):
    value = _real_scalar(risk, "risk")
    if value < 0.0:
        raise ValueError("risk must be non-negative")
    return value


def _cross_corr_value(cross_corr):
    value = _real_scalar(cross_corr, "cross_corr")
    if not -1.0 < value < 1.0:
        raise ValueError("cross_corr must lie in (-1, 1)")
    return value


def _univariate_moment(effect_moment):
    a = _real_array(effect_moment, "effect_moment").astype(float)
    if a.ndim == 0:
        value = float(a)
    elif a.size == 1 and a.shape in ((1,), (1, 1)):
        value = float(a.reshape(-1)[0])
    else:
        raise ValueError("effect_moment must be a scalar for one trait")
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("effect_moment must be finite and non-negative")
    return value


def _bivariate_moment(effect_moment):
    a = _real_array(effect_moment, "effect_moment").astype(float)
    if (a.shape != (2, 2) or not np.isfinite(a).all()
            or not np.allclose(a, a.T, rtol=0.0, atol=1e-12)):
        raise ValueError("effect_moment must be a symmetric finite 2x2 matrix")
    if np.linalg.eigvalsh(a)[0] < -1e-15:
        raise ValueError("effect_moment must be positive semidefinite")
    return a


def _vector_summary(values):
    values = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
    }


def _settings_record(settings):
    out = {}
    for key, value in dict(settings).items():
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float) and math.isinf(value):
            value = None                  # identity ridge: no distance taper
        out[key] = value
    return out
