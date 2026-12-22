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
    for shot, peak in (("pf1000", 1.846), ("poseidon", 3.19), ("dpf78", 0.870)):
        for window in ("short", "long"):
            t, I = load_data(shot, window)
            assert np.all(np.diff(t) > 0) and abs(I.max() - peak) < 0.01
            for variant in ("paper", "code"):
                P = Problem(t, I, shot, variant=variant)
                p = P.start(1, np.random.default_rng(0))[0]
                assert np.isfinite(P(p)[0])
                p[0] = 1.2
                assert P(p)[0] == -np.inf


def test_own_digitisation_agrees_with_archive():
    """The trace read from two published figures matches the archived digital values."""
    a = np.genfromtxt("data/pf1000_27kV_3p5Torr.csv", delimiter=",", comments="#", skip_header=5)
    t, I = load_data("pf1000", 10.1)
    assert np.sqrt(np.mean((np.interp(a[:, 0], t, I) - a[:, 1:].mean(axis=1)) ** 2)) < 0.01


def test_no_artificial_cutoff_at_high_pressure():
    """A late pinch must be found: the time limit may not decide the pressure optimum."""
    from pfuq import PF1000, TORR
    from pfuq.inference import trace
    lee, one = (0.14, 0.7, 0.35, 0.7), np.zeros(1)
    y = [trace(PF1000.but(P0=p * TORR), lee, one, t_stop=40e-6)[1][1] for p in (8, 10, 12, 14)]
    assert all(a > b > 0.2 * a for a, b in zip(y, y[1:]))


def test_draw_without_implosion_is_rejected():
    """Late radial phase: the piston flies past the cathode. This used to raise a division by zero."""
    P = Problem(*load_data("dpf78", "long"), "dpf78")
    p = [.14000778, .80990698, .38727697, .30448278, 51.23335873, 2.41174327, 12.27746435, 14.94693185,
         .12088025, 1.00807325, -3.2340666, -.47470755, -7.71151605]
    assert P(p)[0] == -np.inf


def test_random_draws_never_raise():
    rng = np.random.default_rng(1)
    for shot in ("pf1000", "poseidon", "dpf78"):
        for variant in ("paper", "code"):
            P = Problem(*load_data(shot, "long"), shot, variant=variant)
            for _ in range(1500):
                p = [rng.uniform(*P.box[k]) for k in P.box] + [rng.normal(m, 1.5 * s) for m, s in P.gauss.values()]
                v = P(p)
                assert v[0] == -np.inf or np.all(np.isfinite(v))
