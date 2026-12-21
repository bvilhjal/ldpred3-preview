"""Compare one native low-rank sweep with an explicit integer calculation."""

import numpy as np
import pytest

from ldpred3._kernels import _sweep_rng_key
from _helpers import counter_draws


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("jump,p,vary", [(True, 0.6, True), (False, 1., False)])
def test_rust_transition_matches_integer_reference(bits, jump, p, vary):
    native = pytest.importorskip("ldpred3_rust")
    rng = np.random.default_rng(861)
    k, rank, start = 39, 17, 3
    codes = rng.integers(-48, 49, (k, rank), dtype=np.int8)
    scale = 0.002
    diag = (1. - (codes.astype(float) ** 2).sum(axis=1) * scale**2).astype("f4")
    state = np.zeros(rank)
    beta = rng.normal(0., 0.025, start + k)
    initial = beta.copy()
    means = np.ones_like(beta)
    bh = rng.normal(0., 0.041, beta.size)
    n = np.linspace(880., 3700., beta.size) if vary else np.array([1800.])
    slab = np.linspace(.41, 1.7, beta.size) if vary else np.array([1.])
    c1, lpo = 0.014, np.log((1.-p) / p) if p < 1. else -np.inf
    seed, it = 42, 7
    u, z = counter_draws(seed, it, k, start=start)
    expected = initial[start:].copy()
    expected_means = np.ones(k)
    score = np.zeros(rank)
    for row, b in zip(codes.astype(float), expected):
        score += row * (scale * b)
    limit = {8: 127, 16: 32639}[bits]
    included = 0
    for i, row in enumerate(codes.astype(np.int64)):
        old = expected[i]
        peak = np.max(np.abs(score))
        q = np.rint(score * (limit / peak)).astype(np.int64) if peak else np.zeros(rank, dtype=np.int64)
        projected = float(row @ q) * (peak / limit) * scale + float(diag[i]) * old
        nj = n[start+i] if vary else n[0]
        cj = c1 * (slab[start+i] if vary else slab[0])
        pv = cj / (nj * cj + 1.)
        mu = nj * pv * (bh[start+i] - projected + old)
        log_odds = lpo + .5 * np.log1p(nj * cj) - .5 * mu**2 / pv
        prob = np.exp(-np.logaddexp(0., log_odds))
        expected_means[i] += mu * prob
        draw = mu + np.sqrt(pv) * z[i] if u[i] < prob else 0.
        if not jump and old * draw < 0.:
            draw = 0.
        included += int(draw != 0.)
        expected[i] = draw
        score += row.astype(float) * (scale * (draw - old))

    counts, gv = np.zeros((1, 1), dtype=np.int64), np.zeros((1, 1))
    plan = native.BlockPlan(1, bits, True, [0], [(start, (codes, scale, diag, [state]))])
    plan.sweep([0], n, slab, bh,
               [(beta, np.empty(0), means)], [(c1, lpo, int(_sweep_rng_key(seed, it)))],
               jump, True, True, counts, gv)
    np.testing.assert_array_equal(beta[:start], initial[:start])
    np.testing.assert_allclose(beta[start:], expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(means[start:], expected_means, rtol=1e-14)
    np.testing.assert_allclose(state, score, rtol=1e-12, atol=1e-16)
    assert counts[0, 0] == included
    assert gv[0, 0] == pytest.approx(score @ score + diag @ expected**2, rel=1e-13)
