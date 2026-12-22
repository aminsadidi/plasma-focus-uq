"""The MCMC moves must reproduce a distribution whose width is known exactly."""
import emcee
import numpy as np
import pytest
from pfuq.inference import burn_in, moves, stuck


@pytest.mark.parametrize("dim", [7, 14])
def test_moves_keep_the_width_of_a_gaussian(dim):
    np.random.seed(3)
    s = emcee.EnsembleSampler(44, dim, lambda x: -0.5 * (x * x).sum(axis=1), moves=moves(), vectorize=True)
    s.run_mcmc(np.random.randn(44, dim), 15000)
    x = s.get_chain(discard=1000)
    assert abs(x.std() - 1) < 0.01
    assert abs((np.abs(x) < 1.6449).mean() - 0.90) < 0.005


def test_burn_in_frees_trapped_walkers():
    """One walker starts in a deep, narrow and hopeless local maximum, 60 units below the main one."""
    dim, far = 14, 40.0

    def lnp(x):
        main = -0.5 * (x * x).sum(axis=1)
        trap = -60 - 0.5 * ((x - far) ** 2).sum(axis=1) / 0.01
        return np.logaddexp(np.maximum(main, -1e4), trap)

    np.random.seed(5)
    p = np.random.randn(44, dim)
    p[7] = far
    s = emcee.EnsembleSampler(44, dim, lnp, moves=moves(), vectorize=True)
    s.run_mcmc(p, 2000)
    assert stuck(s.get_log_prob()).sum() == 1                  # without the treatment it never gets out
    s.reset()
    s.run_mcmc(burn_in(s, p, 2000, np.random.default_rng(0)), 8000)
    assert not stuck(s.get_log_prob()).any()
    assert abs(s.get_chain().std() - 1) < 0.015
