"""Likelihood, priors and MCMC for the Lee-model factors.

I_obs(t_k) = gain * I_model(t_k - t_off; theta) + d(t_k) + e_k
d : Ornstein-Uhlenbeck process (sd s_d, correlation time tau), the systematic
    misfit of the model; e : independent reading noise (sd s_e).
"""
import math

import emcee
import numpy as np
from numba import njit

from .model import PF1000, _core

FACTORS = ["fm", "fc", "fmr", "fcr"]
CIRCUIT = ["L0", "r0", "t_off", "gain"]
NOISE = ["ln_sd", "ln_tau", "ln_se"]
LABELS = {"L0": "L0 [nH]", "r0": "r0 [mohm]", "t_off": "t_off [us]"}

# mean, sd of the Gaussian priors on the nuisance circuit parameters
CIRCUIT_PRIOR = {"L0": (33.0, 3.0), "r0": (6.15, 0.6), "t_off": (0.0, 0.05), "gain": (1.0, 0.03)}
FACTOR_BOX = {"fm": (0.01, 1.0), "fc": (0.3, 1.0), "fmr": (0.01, 1.0), "fcr": (0.3, 1.0)}
# Optional informative prior: mean and spread of published Lee-model fits
# (see data/published_factors.csv)
LIT_PRIOR = {"fm": (0.12, 0.05), "fc": (0.68, 0.07), "fmr": (0.22, 0.13), "fcr": (0.66, 0.08)}
NOISE_PRIOR = {"ln_sd": (math.log(0.03), 0.8), "ln_tau": (math.log(0.3), 0.7),
               "ln_se": (math.log(0.01), 0.7)}      # MA, us, MA


def load_data(path="data/pf1000_27kV_3p5Torr.csv", t_max=9.0):
    t, a, b = np.genfromtxt(path, delimiter=",", comments="#", skip_header=5, unpack=True)
    k = t <= t_max + 1e-9
    return t[k], 0.5 * (a + b)[k]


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


def trace(dev, f, t_us, n_ax=300, n_rad=400, t_stop=11e-6):
    """Total current [MA] at t_us, and (I_pinch, Y/Cn, t_end); None if no pinch."""
    tt = np.empty(60 * n_rad + 40 * n_ax)
    II = np.empty_like(tt)
    o = _core(dev.L0, dev.C0, dev.r0, dev.b, dev.a, dev.z0, dev.V0, dev.P0,
              *f, t_stop, n_ax, n_rad, tt, II)
    if o[0] != 0:
        return None
    n = int(o[1])
    return np.interp(t_us * 1e-6, tt[:n], II[:n]) * 1e-6, (o[6], o[12], o[4])


class Problem:
    """mode: 'iid'     factors only, independent errors (the naive choice)
             'disc'    factors only, correlated model discrepancy
             'full'    factors + circuit nuisances, correlated discrepancy"""

    def __init__(self, t, I, mode="full", dev=PF1000, box=None, lit=False):
        self.t, self.I, self.mode, self.dev = t, I, mode, dev
        self.box = box or FACTOR_BOX
        self.lit = lit
        self.names = FACTORS + (CIRCUIT if mode == "full" else []) + (
            ["ln_se"] if mode == "iid" else NOISE)

    def split(self, p):
        d = dict(zip(self.names, p))
        dev = self.dev
        if self.mode == "full":
            dev = dev.but(L0=d["L0"] * 1e-9, r0=d["r0"] * 1e-3)
        return d, dev

    def log_prior(self, d):
        lp = 0.0
        for k in FACTORS:
            lo, hi = self.box[k]
            if not lo < d[k] < hi:
                return -np.inf
        for pri in (CIRCUIT_PRIOR, NOISE_PRIOR) + ((LIT_PRIOR,) if self.lit else ()):
            for k, (m, s) in pri.items():
                if k in d:
                    lp -= 0.5 * ((d[k] - m) / s) ** 2
        if d.get("L0", 1) <= 0 or d.get("r0", 1) <= 0:
            return -np.inf
        return lp

    def __call__(self, p):
        """log posterior and blobs (I_pinch [MA], beam-target yield / Cn, t_end [us])."""
        bad = (-np.inf, np.nan, np.nan, np.nan)
        d, dev = self.split(p)
        lp = self.log_prior(d)
        if not np.isfinite(lp):
            return bad
        out = trace(dev, p[:4], self.t - d.get("t_off", 0.0))
        if out is None:
            return bad
        r = self.I - d.get("gain", 1.0) * out[0]
        sd = math.exp(d["ln_sd"]) if "ln_sd" in d else 0.0
        tau = math.exp(d["ln_tau"]) if "ln_tau" in d else 1.0
        ll = ou_loglike(self.t, r, sd, tau, math.exp(d["ln_se"]))
        if not np.isfinite(ll):
            return bad
        return lp + ll, out[1][0] / 1e6, out[1][1], out[1][2] * 1e6

    def start(self, n, rng, centre=(0.14, 0.7, 0.35, 0.7)):
        c = dict(zip(FACTORS, centre))
        s = dict.fromkeys(FACTORS, 0.0)
        s.update(fm=0.02, fc=0.03, fmr=0.05, fcr=0.03)
        for pri in (CIRCUIT_PRIOR, NOISE_PRIOR):
            for k, (m, sd) in pri.items():
                c[k], s[k] = m, 0.3 * sd
        out = []
        while len(out) < n:
            p = np.array([rng.normal(c[k], s[k]) for k in self.names])
            if np.isfinite(self(p)[0]):
                out.append(p)
        return np.array(out)


def sample(prob, n_steps, burn, thin=10, walkers=44, seed=0, pool=None):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    p0 = prob.start(walkers, rng)
    mv = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    s = emcee.EnsembleSampler(walkers, len(prob.names), prob, moves=mv, pool=pool,
                              blobs_dtype=[("Ip", float), ("Y", float), ("te", float)])
    s.run_mcmc(p0, n_steps)
    tau = s.get_autocorr_time(tol=0, discard=burn)
    x = s.get_chain(discard=burn, thin=thin)           # (steps, walkers, dim)
    b = s.get_blobs(discard=burn, thin=thin)
    return dict(names=np.array(prob.names), chain=x, Ip=b["Ip"], Y=b["Y"], te=b["te"],
                lnp=s.get_log_prob(discard=burn, thin=thin), tau=tau,
                acc=s.acceptance_fraction.mean(), kept=n_steps - burn)


def split_rhat(x):
    """Split R-hat over two half-ensembles x two half-chains; x is (steps, walkers)."""
    n, w = x.shape
    g = [x[: n // 2, : w // 2], x[: n // 2, w // 2:], x[n // 2:, : w // 2], x[n // 2:, w // 2:]]
    m = min(v.size for v in g)
    g = np.array([v.ravel()[:m] for v in g])
    W = g.var(axis=1, ddof=1).mean()
    return float(np.sqrt(1 + g.mean(axis=1).var(ddof=1) / W))
