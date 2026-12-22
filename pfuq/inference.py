"""Likelihood, priors and MCMC for the Lee-model factors.

I_obs(t_k) = gain * I_model(t_k - t_off; theta) + d(t_k) + e_k
d : Ornstein-Uhlenbeck process (sd s_d, correlation time tau), the systematic
    misfit of the model; e : independent reading noise (sd s_e).
"""
import math

import emcee
import numpy as np
from numba import njit

from .devices import SHOTS
from .model import CN, _core

FACTORS = ["fm", "fc", "fmr", "fcr"]
NOISE = ["ln_sd", "ln_tau", "ln_se"]
FACTOR_BOX = {"fm": (0.01, 1.0), "fc": (0.3, 1.0), "fmr": (0.01, 1.0), "fcr": (0.3, 1.0)}
# Optional informative prior: mean of nine published manual fits of OTHER devices
# (data/published_factors.csv, used = 1). Widths are the sample scatter, enlarged for fc, fmr
# and fcr because most authors keep fc near 0.7 by habit and large machines may differ.
LIT_PRIOR = {"fm": (0.085, 0.045), "fc": (0.70, 0.07), "fmr": (0.165, 0.07), "fcr": (0.715, 0.08)}
SI = {"L0": 1e-9, "r0": 1e-3, "C0": 1e-6, "z0": 1e-2}


def noise_prior(I_peak, t_dip):
    """Misfit about 1.6 % of the peak, correlated over about 3 % of the pulse; reading error 0.5 %."""
    return {"ln_sd": (math.log(0.0163 * I_peak), 0.8), "ln_tau": (math.log(0.0333 * t_dip), 0.7),
            "ln_se": (math.log(0.0054 * I_peak), 0.7)}      # MA, us, MA


def load_data(name="pf1000", window="short"):
    """Time [us] and total current [MA] up to the end of a named window, or up to a time in us."""
    t_max = SHOTS[name].window.get(window, window)
    t, I = np.loadtxt(SHOTS[name].data, delimiter=",", comments="#", skiprows=4, unpack=True)
    k = t <= t_max
    return t[k], I[k] / 1000


@njit(cache=True)
def ou_loglike(t, r, sd, tau, se):
    """log N(r | 0, OU(sd, tau) + se^2 I), exact in O(n) by Kalman filtering."""
    m, P, ll = 0.0, sd * sd, 0.0
    for k in range(t.size):
        if k:
            f = math.exp(-(t[k] - t[k - 1]) / tau)
            m *= f
            P = f * f * P + sd * sd * (1 - f * f)
        S = P + se * se
        e = r[k] - m
        ll -= 0.5 * (e * e / S + math.log(2 * math.pi * S))
        K = P / S
        m += K * e
        P *= 1 - K
    return ll


def trace(dev, f, t_us, n_ax=300, n_rad=400, t_stop=None, variant="paper"):
    """Total current [MA] at t_us, and (sheath current at pinch start [A], Y/Cn, t_end [s]).

    None if there is no pinch before t_stop.
    """
    tt = np.empty(60 * n_rad + 40 * n_ax)
    II = np.empty_like(tt)
    t_stop = t_stop or 1.7 * math.sqrt(dev.L0 * dev.C0)
    t_stop = max(t_stop, 1.05e-6 * float(np.max(t_us)))
    o = _core(dev.L0, dev.C0, dev.r0, dev.b, dev.a, dev.z0, dev.V0, dev.P0,
              *f, t_stop, n_ax, n_rad, tt, II, variant == "code")
    if o[0] != 0:
        return None
    n = int(o[1])
    sheath = o[6] * (f[1] / f[3] if variant == "code" else 1.0)
    return np.interp(t_us * 1e-6, tt[:n], II[:n]) * 1e-6, (sheath, o[12], o[4])


class Problem:
    """mode: 'iid'     factors only, independent errors (the naive choice)
             'disc'    factors only, correlated model discrepancy
             'full'    factors + circuit nuisances, correlated discrepancy"""

    def __init__(self, t, I, shot="pf1000", mode="full", box=None, lit=False, variant="paper"):
        self.t, self.I, self.mode, self.variant = t, I, mode, variant
        self.shot = SHOTS[shot]
        self.box = box or FACTOR_BOX
        circuit = {**self.shot.prior, "gain": (1.0, 0.03)} if mode == "full" else {}
        noise = noise_prior(I.max(), self.shot.window["short"])
        if mode == "iid":
            noise = {"ln_se": noise["ln_se"]}
        self.gauss = {**circuit, **noise}
        self.names = FACTORS + list(self.gauss)
        self.lit = LIT_PRIOR if lit else {}

    def device(self, d):
        return self.shot.dev.but(**{k: d[k] * u for k, u in SI.items() if k in d})

    def log_prior(self, d):
        lp = 0.0
        for k in FACTORS:
            lo, hi = self.box[k]
            if not lo < d[k] < hi:
                return -np.inf
        for pri in (self.gauss, self.lit):
            for k, (m, s) in pri.items():
                lp -= 0.5 * ((d[k] - m) / s) ** 2
        if any(d.get(k, 1) <= 0 for k in SI):
            return -np.inf
        return lp

    def __call__(self, p):
        """log posterior and blobs (sheath current at pinch start [MA], yield, end of pinch [us])."""
        bad = (-np.inf, np.nan, np.nan, np.nan)
        d = dict(zip(self.names, p))
        lp = self.log_prior(d)
        if not np.isfinite(lp):
            return bad
        out = trace(self.device(d), p[:4], self.t - d.get("t_off", 0.0), variant=self.variant)
        if out is None:
            return bad
        r = self.I - d.get("gain", 1.0) * out[0]
        sd = math.exp(d["ln_sd"]) if "ln_sd" in d else 0.0
        tau = math.exp(d["ln_tau"]) if "ln_tau" in d else 1.0
        ll = ou_loglike(self.t, r, sd, tau, math.exp(d["ln_se"]))
        if not np.isfinite(ll):
            return bad
        return lp + ll, out[1][0] / 1e6, CN[self.variant] * out[1][1], out[1][2] * 1e6

    def start(self, n, rng, centre=None):
        c = dict(zip(FACTORS, centre or self.shot.lee))
        s = dict.fromkeys(FACTORS, 0.0)
        s.update({k: 0.1 * c[k] for k in FACTORS})
        for k, (m, sd) in self.gauss.items():
            c[k], s[k] = m, 0.3 * sd
        out = []
        while len(out) < n:
            p = np.array([rng.normal(c[k], s[k]) for k in self.names])
            if np.isfinite(self(p)[0]):
                out.append(p)
        return np.array(out)


def to_walk(p):
    """Sampling coordinates: ln(fc^2/fm), ln fc, ln fmr, ln(fcr^2/fmr), rest unchanged.

    The data constrain the two ratios, so the posterior is much less curved here and the
    autocorrelation time is two to three times shorter than in the factors themselves.
    """
    q = np.array(p, dtype=float)
    fm, fc, fmr, fcr = np.moveaxis(q[..., :4].copy(), -1, 0)
    q[..., 0], q[..., 1], q[..., 2], q[..., 3] = np.log(fc**2 / fm), np.log(fc), np.log(fmr), np.log(fcr**2 / fmr)
    return q


def from_walk(q):
    p = np.array(q, dtype=float)
    A, lfc, lfmr, B = np.moveaxis(p[..., :4].copy(), -1, 0)
    p[..., 0], p[..., 1], p[..., 2], p[..., 3] = np.exp(2 * lfc - A), np.exp(lfc), np.exp(lfmr), np.exp((B + lfmr) / 2)
    return p


def log_prob_walk(q, prob):
    """Posterior density in the sampling coordinates (|dp/dq| is proportional to fm fc fmr fcr)."""
    p = from_walk(q)
    r = prob(p)
    return (r[0] + float(np.log(p[:4]).sum()),) + tuple(r[1:])


def moves():
    """Differential evolution; the gamma = 1 part lets walkers jump between separate solutions.

    emcee's DESnookerMove is NOT used: in version 3.1.6 it does not leave the target distribution
    unchanged. Alone it returns a standard deviation of 0.81 for a unit Gaussian in 7 dimensions,
    and a 10 % share narrows a 14-dimensional Gaussian by 5 % (see tests/test_sampler.py).
    """
    return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DEMove(gamma0=1.0), 0.2)]


OUTLIER = 20.0          # log-density units below the ensemble median


def stuck(lnp):
    """Walkers whose median log-density (steps, walkers) is hopelessly below that of the ensemble.

    A 14-dimensional posterior spreads by about 3 units, so a region 20 units lower holds a negligible part
    of the probability. A walker there is trapped, and would falsely count as 1/44 of the posterior.
    """
    m = np.median(lnp, axis=0)
    return m < np.median(lnp) - OUTLIER


def burn_in(s, p, steps, rng, blocks=10):
    """Burn-in with outlier removal: trapped walkers restart from a healthy one.

    This breaks detailed balance, so it is only done in the first 80 % of the burn-in, which is thrown away.
    """
    n = steps // blocks
    for i in range(blocks):
        p = s.run_mcmc(p, n).coords
        bad = stuck(s.get_log_prob()[n // 2:])
        s.reset()
        if i < 0.8 * blocks and bad.any():
            p = p.copy()
            p[bad] = p[rng.choice(np.flatnonzero(~bad), bad.sum())]
    return p


def sample(prob, n_steps, burn, thin=10, walkers=44, seed=0, pool=None):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    p0 = to_walk(prob.start(walkers, rng))
    s = emcee.EnsembleSampler(walkers, len(prob.names), log_prob_walk, args=(prob,), moves=moves(), pool=pool,
                              blobs_dtype=[("Ip", float), ("Y", float), ("te", float)])
    s.run_mcmc(burn_in(s, p0, burn, rng), n_steps - burn)
    tau = s.get_autocorr_time(tol=0)
    x = from_walk(s.get_chain(thin=thin))           # (steps, walkers, dim)
    b = s.get_blobs(thin=thin)
    lnp = s.get_log_prob(thin=thin) - np.log(x[..., :4]).sum(axis=-1)
    return dict(names=np.array(prob.names), chain=x, Ip=b["Ip"], Y=b["Y"], te=b["te"],
                lnp=lnp, tau=tau, acc=s.acceptance_fraction.mean(), kept=n_steps - burn,
                n_stuck=int(stuck(s.get_log_prob()).sum()))


def split_rhat(x):
    """Split R-hat over two half-ensembles x two half-chains; x is (steps, walkers)."""
    n, w = x.shape
    g = [x[: n // 2, : w // 2], x[: n // 2, w // 2:], x[n // 2:, : w // 2], x[n // 2:, w // 2:]]
    m = min(v.size for v in g)
    g = np.array([v.ravel()[:m] for v in g])
    W = g.var(axis=1, ddof=1).mean()
    return float(np.sqrt(1 + g.mean(axis=1).var(ddof=1) / W))
