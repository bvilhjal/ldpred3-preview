"""Effect scales, the grid posterior and dense solves for each LD format."""

import numpy as np
import pytest

import ldpred3._inf as inf
from ldpred3 import LowRankLD, ldpred3_grid, standardize_betas


def test_standardize_roundtrip():
    beta = np.array([0.1, -0.2, 0.05])
    se = np.array([0.02, 0.03, 0.01])
    n = 10000
    beta_std, scale = standardize_betas(beta, se, n)
    assert np.allclose(beta_std * scale, beta)
    # Standardized effect should be close to z / sqrt(n).
    z = beta / se
    assert np.allclose(beta_std, z / np.sqrt(n), rtol=0.05)


def test_standardize_betas_validation_and_zero_guard():
    # n_eff must be positive; beta_se non-negative
    with pytest.raises(ValueError):
        standardize_betas(np.array([0.1]), np.array([0.01]), np.array([0.0]))
    with pytest.raises(ValueError):
        standardize_betas(np.array([0.1]), np.array([-0.01]), np.array([1000.0]))
    with pytest.raises(ValueError, match="beta.*finite"):
        standardize_betas(np.array([np.nan]), np.array([0.01]), 1000.0)
    with pytest.raises(ValueError, match="beta_se.*finite"):
        standardize_betas(np.array([0.1]), np.array([np.inf]), 1000.0)
    with pytest.raises(ValueError, match="n_eff.*finite"):
        standardize_betas(np.array([0.1]), np.array([0.01]), np.nan)
    # beta == 0 and beta_se == 0 -> 0, not NaN
    bstd, scale = standardize_betas(np.array([0.0, 0.1]),
                                    np.array([0.0, 0.02]),
                                    np.array([1000.0, 1000.0]))
    assert np.all(np.isfinite(bstd)) and bstd[0] == 0.0


@pytest.mark.parametrize("factor", [1e-180, 1e180])
def test_standardize_betas_is_invariant_to_representable_trait_units(factor):
    effects, scales = standardize_betas([.2 * factor], [.1 * factor], 100)
    np.testing.assert_allclose(effects, [.2 / np.sqrt(1.04)], atol=0, rtol=1e-14)
    np.testing.assert_allclose(scales / factor, [np.sqrt(1.04)], atol=0, rtol=1e-14)


def test_grid_identity_matches_closed_form():
    """With R = I the residual is beta_hat, so the Rao-Blackwell mean is analytic."""
    m = 8
    R = np.eye(m)
    rng = np.random.default_rng(1)
    beta_hat = rng.standard_normal(m) * 0.05
    n, h2, p = 10000.0, 0.3, 0.1
    got = ldpred3_grid(R, beta_hat, n, h2=h2, p=p,
                       burn_in=0, num_iter=1, seed=0)
    c = h2 / (m * p)
    v = c / (n * c + 1.0)
    mu = n * v * beta_hat
    lpo = np.log1p(-p) - np.log(p)
    half = 0.5 * np.log1p(n * c)
    want = mu * np.exp(-np.logaddexp(0., lpo + half - 0.5 * mu**2 / v))
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10)


def _case(kind, m=37):
    rng = np.random.default_rng(201)
    if kind.startswith("lr"):
        U = rng.normal(size=(m, min(11, m))) * (.7 / np.sqrt(min(11, m)))
        U /= np.maximum(1.0, np.linalg.norm(U, axis=1))[:, None]
        if kind == "lr8":
            scale = np.abs(U).max() / 127
            U = np.rint(U / scale).astype(np.int8)
            corr = LowRankLD(U, m, scale=scale)
        else:
            corr = LowRankLD(U.astype(np.float32), m)
        corr.U.flags.writeable = False
        corr.residual_diag.flags.writeable = False
    else:
        corr = .7 ** np.abs(np.arange(m)[:, None] - np.arange(m))
        corr = (np.rint(127 * corr).astype(np.int8) if kind == "d8"
                else corr.astype(np.float32 if kind == "d32" else np.float64))
        corr.flags.writeable = False
    beta = rng.normal(size=m) * .01
    beta.flags.writeable = False
    n = np.linspace(50_000, 100_000, m)
    n.flags.writeable = False
    return corr, beta, n


def _represented(corr):
    # Match the established float32 dequantisation contract explicitly, then
    # solve a materialised system with NumPy's independent general LU solver.
    if isinstance(corr, LowRankLD):
        U = np.array(corr.U, dtype=np.float32)
        U *= np.float32(corr.scale)
        U = U.astype(np.float64)
        return U @ U.T + np.diag(corr.residual_diag.astype(np.float64))
    if corr.dtype == np.int8:
        return (corr.astype(np.float32) * np.float32(1.0 / 127)).astype(np.float64)
    return corr.astype(np.float64)


@pytest.mark.parametrize("kind", ["d64", "d32", "d8", "lr32", "lr8"])
@pytest.mark.parametrize("scipy", [True, False])
def test_inf_matches_independent_dense_solve_and_preserves_readonly_inputs(kind, scipy, monkeypatch):
    if scipy and not inf._HAVE_SCIPY:
        pytest.skip("SciPy unavailable")
    monkeypatch.setattr(inf, "_HAVE_SCIPY", scipy)
    corr, beta, n = _case(kind)
    originals = ((corr.U.copy(), corr.residual_diag.copy())
                 if isinstance(corr, LowRankLD) else corr.copy())
    beta_before, n_before = beta.copy(), n.copy()
    R = _represented(corr)
    ridge = len(beta) / (.3 * np.median(n))
    expected = np.linalg.solve(R + ridge * np.eye(len(beta)), beta)
    actual = inf.ldpred3_inf(corr, beta, n, .3)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-13)
    np.testing.assert_allclose((R + ridge * np.eye(len(beta))) @ actual,
                               beta, rtol=2e-12, atol=1e-13)
    np.testing.assert_array_equal(beta, beta_before)
    np.testing.assert_array_equal(n, n_before)
    if isinstance(corr, LowRankLD):
        np.testing.assert_array_equal(corr.U, originals[0])
        np.testing.assert_array_equal(corr.residual_diag, originals[1])
    else:
        np.testing.assert_array_equal(corr, originals)


@pytest.mark.parametrize("scipy", [True, False])
def test_indefinite_precision_fails_closed_in_each_solver(scipy, monkeypatch):
    if scipy and not inf._HAVE_SCIPY:
        pytest.skip("SciPy unavailable")
    monkeypatch.setattr(inf, "_HAVE_SCIPY", scipy)
    corr = np.array([[1., .9, .9], [.9, 1., -.9], [.9, -.9, 1.]])
    before = corr.copy()
    with pytest.raises(FloatingPointError, match="not positive definite"):
        inf.ldpred3_inf(corr, np.array([.01, .02, -.01]), 1_000_000, .5)
    np.testing.assert_array_equal(corr, before)
