"""Reversing independent blocks must preserve every draw and diagnostic."""

import numpy as np
import pytest

from ldpred3 import _kernels, ldpred3_auto_infer, lowrank_ld


@pytest.mark.parametrize("cores,update", [(1, "legacy"), (2, "independent-gibbs")])
def test_alternating_blocks_match_forward_draws(monkeypatch, cores, update):
    rng = np.random.default_rng(11)
    blocks, start = [], 0
    for i, k in enumerate((37, 29, 42, 52, 33, 24, 48)):
        x = rng.standard_normal((500, k))
        x[:, 1:] += 0.6 * x[:, :-1]
        R = np.corrcoef(x, rowvar=False)
        if i == 1:
            rep = np.rint(R * 127).astype(np.int8)
        elif i == 3:
            rep = R.astype(np.float32)
        else:
            rep = lowrank_ld(R, max_rank=k // 2, quantize=True, random_state=0)
        blocks.append((rep, np.arange(start, start + k)))
        start += k
    if not _kernels._lockstep_eligible(blocks):
        pytest.skip("lockstep needs the compiled float32 LR8 projection")

    beta = rng.normal(0, 0.02, start)
    n = np.linspace(18_000., 30_000., beta.size)
    options = dict(n_chains=4, ncores=cores, auto_update=update, seed=13,
                   burn_in=23, num_iter=85, sample_every=3, keep_draws=24)
    sweep = _kernels._LockstepBlockSweep.sweep
    orders = []

    def observe(plan, *args):
        orders.append([plan.order[a:b].copy()
                       for a, b in zip(plan.bounds[:-1], plan.bounds[1:])])
        return sweep(plan, *args)

    monkeypatch.setattr(_kernels._LockstepBlockSweep, "sweep", observe)
    actual = ldpred3_auto_infer(blocks, beta, n, **options)
    assert len(orders) == options["burn_in"] + options["num_iter"]
    assert any(len(group) > 1 for group in orders[0])
    for i, groups in enumerate(orders):
        np.testing.assert_equal(groups, [g[::-1] if i % 2 else g for g in orders[0]])

    def forward(plan, *args):
        plan.order = np.concatenate(orders[0])
        return sweep(plan, *args)

    monkeypatch.setattr(_kernels._LockstepBlockSweep, "sweep", forward)
    reference = ldpred3_auto_infer(blocks, beta, n, **options)
    np.testing.assert_equal(vars(actual), vars(reference))
