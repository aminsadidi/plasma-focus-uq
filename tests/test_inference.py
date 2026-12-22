import numpy as np
from scipy.stats import multivariate_normal

from pfuq.inference import Problem, load_data, ou_loglike


def test_ou_likelihood_matches_dense_gaussian():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 5, 40))
    r = rng.normal(size=40)
    K = 0.8**2 * np.exp(-np.abs(t[:, None] - t) / 0.4) + 0.3**2 * np.eye(40)
    assert np.isclose(ou_loglike(t, r, 0.8, 0.4, 0.3), multivariate_normal(np.zeros(40), K).logpdf(r))


def test_data_and_posterior_are_finite():
    t, I = load_data()
    assert len(t) == 90 and 1.8 < I.max() < 1.9
    P = Problem(t, I)
    good = [.14, .7, .35, .7, 33, 6.15, 0, 1, np.log(.03), np.log(.3), np.log(.01)]
    assert np.isfinite(P(good)[0])
    assert P([1.2] + good[1:])[0] == -np.inf


def test_digitisations_agree():
    a = np.genfromtxt("data/pf1000_27kV_3p5Torr.csv", delimiter=",", comments="#", skip_header=5)
    assert np.sqrt(np.mean((a[:, 1] - a[:, 2]) ** 2)) < 0.02


def test_no_artificial_cutoff_at_high_pressure():
    """A late pinch must be found: the time limit may not decide the pressure optimum."""
    from pfuq import PF1000, TORR
    from pfuq.inference import trace
    lee, one = (0.14, 0.7, 0.35, 0.7), np.zeros(1)
    y = [trace(PF1000.but(P0=p * TORR), lee, one, t_stop=40e-6)[1][1] for p in (8, 10, 12, 14)]
    assert all(a > b > 0.2 * a for a, b in zip(y, y[1:]))
