"""Fixed functional priors agree with an independently integrated posterior."""

import itertools

import numpy as np

from ldpred3 import ldpred3_auto_funct


def test_fixed_functional_prior_matches_exact_correlated_posterior():
    m, n, p, slab = 4, 20000., .1, .001
    corr = (.6 ** np.abs(np.subtract.outer(np.arange(m), np.arange(m)))).astype(np.float32)
    bhat = np.array([.0015, .023, .011, .003])
    logs, labels, means, seconds = [], [], [], []
    for bits in itertools.product((0, 1), repeat=m):
        selected = np.flatnonzero(bits)
        mean, second = np.zeros(m), np.zeros(m)
        log_weight = sum(np.log(p if bit else 1-p) for bit in bits)
        if selected.size:
            R = corr[np.ix_(selected, selected)].astype(float)
            precision = n*R + np.eye(selected.size)/slab
            mu = np.linalg.solve(precision, n*bhat[selected])
            covariance = np.linalg.solve(precision, np.eye(selected.size))
            mean[selected] = mu
            second[selected] = mu*mu + np.diag(covariance)
            log_weight += -.5*np.linalg.slogdet(np.eye(selected.size)+n*slab*R)[1]
            log_weight += .5*n*bhat[selected]@mu
        logs.append(log_weight); labels.append(bits)
        means.append(mean); seconds.append(second)
    weight = np.exp(np.array(logs)-max(logs)); weight /= weight.sum()
    exact_pip = weight @ np.asarray(labels)
    exact_mean = weight @ np.asarray(means)
    exact_sd = np.sqrt(weight @ np.asarray(seconds)-exact_mean**2)
    h2 = m*p*slab
    result = ldpred3_auto_funct(
        corr, bhat, n, np.ones((m, 1)), learn_theta=False,
        h2_init=h2, h2_bounds=(h2, h2), p_init=p,
        burn_in=2000, num_iter=80000, theta_every=100, seed=11)
    np.testing.assert_allclose(result.pip, exact_pip, atol=.005, rtol=0)
    np.testing.assert_allclose(result.beta_est, exact_mean, atol=5e-5, rtol=0)
    np.testing.assert_allclose(result.posterior_sd, exact_sd, atol=5e-5, rtol=0)
