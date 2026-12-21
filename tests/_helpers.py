import numpy as np


def counter_draws(stream_key, sweep, m, start=0):
    """Replay the streaming kernels' draws for a scalar reference sweep."""
    from ldpred3._common import _sweep_rng_key, _ctr_uniform, _ctr_normal
    key = _sweep_rng_key(stream_key, sweep)
    u, g = np.empty(m), np.empty(m)
    for i in range(m):
        u[i] = _ctr_uniform(key, start + i)
        g[i] = _ctr_normal(key, start + i)
    return u, g
