"""The MCMC moves must reproduce a distribution whose width is known exactly."""
import emcee
import numpy as np
import pytest
from pfuq.inference import moves


@pytest.mark.parametrize("dim", [7, 14])
def test_moves_keep_the_width_of_a_gaussian(dim):
    np.random.seed(3)
    s = emcee.EnsembleSampler(44, dim, lambda x: -0.5 * (x * x).sum(axis=1), moves=moves(), vectorize=True)
    s.run_mcmc(np.random.randn(44, dim), 15000)
    x = s.get_chain(discard=1000)
    assert abs(x.std() - 1) < 0.01
    assert abs((np.abs(x) < 1.6449).mean() - 0.90) < 0.005
