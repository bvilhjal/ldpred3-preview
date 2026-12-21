"""Compare Gibbs updates with scalar conditionals using the same random draws."""

import numpy as np
import pytest

from ldpred3 import _kernels, ldpred3_auto, ldpred3_auto_infer, ldpred3_by_blocks
from ldpred3._auto_updates import _rao_blackwell_p_interval
from ldpred3.infer import _chain_rhat
from _helpers import counter_draws


def _example():
    block = (0.3 ** np.abs(np.arange(4)[:, None] - np.arange(4))).astype(
        np.float32)
    blocks = [(block.copy(), np.arange(4)), (block.copy(), np.arange(4, 8))]
    truth = np.array([0.16, 0., -0.11, 0., 0., 0.13, 0., -0.08])
    marginal = np.concatenate([r @ truth[idx] for r, idx in blocks])
    marginal += np.array([.01, -.015, .005, -.004, .006, -.003, .008, -.002])
    return blocks, marginal


def _full_matrix(blocks):
    m = sum(len(idx) for _, idx in blocks)
    full = np.zeros((m, m))
    for block, idx in blocks:
        full[np.ix_(idx, idx)] = block
    return full


def _independent_oracle(blocks, beta_hat, n, *, seed, p_init=.4,
                        h2_init=.1, burn=4, draws=12, weights=None,
                        variance_prior=None, p_prior=(1., 1.), scale_move=None):
    """Ordinary point-normal conditionals followed by independent Beta/IG.

    With one shared N (the default) each sweep ends with the joint scale
    move, whose acceptance ratio is evaluated here by brute force from the
    joint density rather than from the sampler's closed form.
    """
    m = len(beta_hat)
    corr = _full_matrix(blocks)
    weights = np.ones(m) if weights is None else np.asarray(weights)
    n = np.broadcast_to(np.asarray(n, dtype=float), (m,))
    shape, rate = (2., .01 / m) if variance_prior is None else variance_prior
    rng = np.random.default_rng(seed)
    # Per-variant draws come from the in-kernel counter stream keyed by the
    # Generator's first 64-bit draw; the Beta/IG updates stay on ``rng``.
    stream_key = _kernels._new_stream_key(rng)
    beta = np.zeros(m)
    avg = np.zeros(m)
    p = p_init
    variance = h2_init / (m * p)
    paths = np.empty((5, burn + draws))
    for sweep in range(burn + draws):
        uniform, normal = counter_draws(stream_key, sweep, m)
        for j in range(m):
            residual = beta_hat[j] - corr[j] @ beta + beta[j]
            slab = variance * weights[j]
            post_var = slab / (n[j] * slab + 1.)
            post_mean = n[j] * post_var * residual
            log_odds = (np.log1p(-p) - np.log(p)
                        + .5 * np.log1p(n[j] * slab)
                        - .5 * post_mean**2 / post_var)
            # Write the logistic in a form valid for either sign without
            # clipping a probability or its subsequent causal count.
            odds = np.exp(-abs(log_odds))
            post_p = odds / (1. + odds) if log_odds >= 0 else 1. / (1. + odds)
            beta[j] = (post_mean + np.sqrt(post_var) * normal[j]
                       if uniform[j] < post_p else 0.)
            if sweep >= burn:
                avg[j] += post_p * post_mean
        causal = np.count_nonzero(beta)
        p = rng.beta(p_prior[0] + causal, p_prior[1] + m - causal)
        h2 = float(beta @ corr @ beta)
        variance = (rate + .5 * np.sum(beta**2 / weights)) / rng.gamma(
            shape + .5 * causal)
        move = (np.all(n == n[0]) if scale_move is None else scale_move)
        if move and causal:
            def log_joint(b, v):
                on = b != 0
                return (n[0] * (beta_hat @ b - .5 * b @ corr @ b)
                        - .5 * np.sum(np.log(2 * np.pi * v * weights[on])
                                      + b[on]**2 / (v * weights[on]))
                        - (shape + 1) * np.log(v) - rate / v)
            sd = 2.4 / np.sqrt(max(n[0] * h2, 1.))
            log_g = rng.normal(0., sd)
            u = rng.random()
            g = np.exp(log_g)
            sd_rev = 2.4 / np.sqrt(max(n[0] * g * g * h2, 1.))
            log_ratio = (log_joint(g * beta, g * g * variance)
                         - log_joint(beta, variance)
                         + (causal + 2) * log_g          # Jacobian of the map
                         + np.log(sd / sd_rev)           # Hastings: SD depends on h2
                         - .5 * log_g**2 / sd_rev**2 + .5 * log_g**2 / sd**2)
            if u < np.exp(min(log_ratio, 0.)):
                beta = g * beta
                variance = g * g * variance
                h2 = float(beta @ corr @ beta)
        paths[:, sweep] = p, h2, variance, p * weights.sum() * variance, causal
    return avg / draws, paths


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("per_variant_n", [False, True])
def test_independent_global_auto_agrees_with_scalar_conditional_oracle(
        weighted, per_variant_n):
    blocks, bhat = _example()
    af = np.linspace(.08, .47, len(bhat))
    weights = (2 * af * (1 - af)) ** .6
    weights /= weights.mean()
    n = np.linspace(1600, 2300, len(bhat)) if per_variant_n else 2000.
    prior = (2.5, .001)
    expected, paths = _independent_oracle(
        blocks, bhat, n, seed=121, variance_prior=prior,
        weights=weights if weighted else None)
    result = ldpred3_by_blocks(
        blocks, bhat, n, auto_update="independent-gibbs",
        variance_prior=prior, return_result=True, seed=121,
        burn_in=4, num_iter=12, h2_init=.1, p_init=.4,
        **(dict(af=af, alpha=-.4) if weighted else {}))
    np.testing.assert_allclose(result.beta_est, expected, rtol=2e-11, atol=1e-13)
    np.testing.assert_allclose(result.p_path, paths[0, 4:], rtol=2e-11, atol=1e-13)
    np.testing.assert_allclose(result.h2_path, paths[1, 4:], rtol=2e-11, atol=1e-13)
    metadata = result.auto_update
    np.testing.assert_allclose(metadata["variance_path"], paths[2, 4:], rtol=2e-11)
    np.testing.assert_allclose(metadata["expected_h2_path"], paths[3, 4:], rtol=2e-11)
    np.testing.assert_array_equal(metadata["causal_count_path"], paths[4, 4:])
    expected_rb = (1. + paths[4, 4:]) / (len(bhat) + 2.)
    np.testing.assert_array_equal(result.p_rao_blackwell_path, expected_rb)
    np.testing.assert_array_equal(metadata["p_rao_blackwell_path"], expected_rb)
    assert result.p_est == pytest.approx(np.mean(expected_rb))
    assert result.h2_est == pytest.approx(np.mean(paths[1, 4:]))


def test_independent_default_variance_prior_matches_declared_model():
    blocks, bhat = _example()
    expected, paths = _independent_oracle(blocks, bhat, 2000., seed=121)
    result = ldpred3_auto(
        _full_matrix(blocks), bhat, 2000., auto_update="independent-gibbs",
        burn_in=4, num_iter=12, seed=121, h2_init=.1, p_init=.4)
    np.testing.assert_allclose(result.beta_est, expected, rtol=2e-11, atol=1e-13)
    np.testing.assert_allclose(result.p_path, paths[0, 4:], rtol=2e-11)
    np.testing.assert_allclose(result.auto_update["variance_path"],
                               paths[2, 4:], rtol=2e-11)
    assert result.auto_update["p_point_summary"] == (
        "rao_blackwellized_post_burn_in_mean")
    # The single chain reports how many effective draws its estimates average.
    from ldpred3.diagnostics import _single_chain_mixing
    assert result.auto_update["single_chain_mixing"] == _single_chain_mixing(
        {"h2": result.h2_path, "p": result.p_rao_blackwell_path})
    assert result.auto_update["single_chain_mixing"]["p"]["n_draws"] == 12


def test_independent_multichain_matches_spawned_scalar_oracles():
    blocks, bhat = _example()
    seed = 53
    starts = np.geomspace(.2, .8, 3)
    seeds = [int(s.generate_state(1)[0])
             for s in np.random.SeedSequence(seed).spawn(3)]
    oracle = [_independent_oracle(
        blocks, bhat, 2000., seed=s, p_init=p, p_prior=(.7, 1.3))
        for p, s in zip(starts, seeds)]
    result = ldpred3_auto_infer(
        blocks, bhat, 2000., auto_update="independent-gibbs",
        n_chains=3, p_init_range=(.2, .8), h2_init=.1, p_prior=(.7, 1.3),
        burn_in=4, num_iter=12, seed=seed, qc=False, _estimate_r2=False)
    assert result.kept == [True, True, True]
    np.testing.assert_allclose(result.beta_est,
                               np.mean([x[0] for x in oracle], axis=0),
                               rtol=2e-11, atol=1e-13)
    for chain, (_, paths) in enumerate(oracle):
        np.testing.assert_allclose(result.p_paths[chain], paths[0], rtol=2e-11)
        np.testing.assert_allclose(result.h2_paths[chain], paths[1], rtol=2e-11)
        metadata = result.auto_update["chains"][chain]
        np.testing.assert_allclose(metadata["variance_path"], paths[2], rtol=2e-11)
        np.testing.assert_array_equal(metadata["causal_count_path"], paths[4])
        expected_rb = (.7 + paths[4]) / (len(bhat) + .7 + 1.3)
        np.testing.assert_array_equal(result.p_rao_blackwell_paths[chain], expected_rb)
        np.testing.assert_array_equal(metadata["p_rao_blackwell_path"], expected_rb)
    expected_rb_pool = np.concatenate([
        (.7 + paths[4, 4:]) / (len(bhat) + .7 + 1.3)
        for _, paths in oracle])
    assert result.p_est == pytest.approx(np.mean(expected_rb_pool))
    count_pool = np.concatenate([paths[4, 4:].astype(np.int64) for _, paths in oracle])
    np.testing.assert_allclose(
        result.p_ci,
        _rao_blackwell_p_interval(count_pool, len(bhat), .7, 1.3))
    expected_rhat = _chain_rhat(
        [paths[1] for _, paths in oracle], result.p_rao_blackwell_paths,
        range(3), burn_in=4)
    assert result.rhat["p"] == expected_rhat["p"]
    assert result.auto_update["p_rhat_path"] == "conditional_mean_given_causal_count"


def test_rank_deficient_d8_ld_rejects_with_an_actionable_message():
    """Rounding a singular LD matrix to int8 can give a negative eigenvalue."""
    rng = np.random.default_rng(0)
    n_ref, k = 60, 80
    z = rng.standard_normal((n_ref, k))
    z = (z - z.mean(0)) / z.std(0)
    r8 = np.clip(np.round((z.T @ z) / n_ref * 127), -127, 127).astype(np.int8)
    np.fill_diagonal(r8, 127)
    assert np.linalg.eigvalsh(r8.astype(np.float64) / 127.0).min() < 0.0
    bhat = rng.normal(0.0, 0.02, k)
    options = dict(p_init=1.0, h2_init=0.1, burn_in=0, num_iter=120, seed=1)
    with (pytest.warns(RuntimeWarning, match="working LD is indefinite"),
          pytest.raises(FloatingPointError, match="indefinite")):
        ldpred3_auto(r8, bhat, 250_000.0, auto_update="independent-gibbs",
                     **options)
    tolerated = ldpred3_auto(r8, bhat, 250_000.0, auto_update="legacy",
                             **options)
    assert np.isfinite(tolerated.beta_est).all()
