"""Synthetic-data test: do 90% credible intervals contain the truth 90% of the time?

Truths are drawn from the same prior that is used for the inference, so exact
calibration is expected. The truth box of each device spans both of its solutions; circuit
values are held fixed. Usage: coverage.py SHOT SHARD N_REPLICATES
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.devices import SHOTS
from pfuq.inference import Problem, load_data, noise_prior, sample, trace
from pfuq.model import CN

BOXES = {"pf1000": {"fm": (0.06, 0.25), "fc": (0.55, 0.9), "fmr": (0.1, 0.8), "fcr": (0.55, 0.95)},
         "poseidon": {"fm": (0.15, 0.6), "fc": (0.5, 0.8), "fmr": (0.15, 0.8), "fcr": (0.33, 0.7)},
         "dpf78": {"fm": (0.02, 0.1), "fc": (0.35, 0.7), "fmr": (0.07, 0.8), "fcr": (0.45, 0.95)}}
shot, shard, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BOX, DEV = BOXES[shot], SHOTS[shot].dev
rng = np.random.default_rng(1000 + shard)
t, I0 = load_data(shot)
NOISE_PRIOR = noise_prior(I0.max(), SHOTS[shot].window["short"])
rows = []
while len(rows) < n:
    f = [rng.uniform(*BOX[k]) for k in BOX]
    q = [rng.normal(m, s) for m, s in NOISE_PRIOR.values()]
    o = trace(DEV, f, t)
    if o is None:
        continue
    sd, tau, se = np.exp(q)
    K = sd**2 * np.exp(-np.abs(t[:, None] - t) / tau) + se**2 * np.eye(t.size)
    I = o[0] + np.linalg.cholesky(K) @ rng.normal(size=t.size)
    P = Problem(t, I, shot, mode="disc", box=BOX)
    P.gauss = NOISE_PRIOR                       # the prior the noise was drawn from
    r = sample(P, 4000, 1000, seed=shard * 1000 + len(rows))
    if r["n_stuck"]:
        print("trapped walkers in data set", len(rows), ":", r["n_stuck"], flush=True)
    x = np.column_stack([r["chain"].reshape(-1, 7)[:, :4], r["Y"].ravel(), r["Ip"].ravel()])
    truth = np.array(f + [CN["paper"] * o[1][1], o[1][0] / 1e6])
    rows.append(np.r_[truth, (x < truth).mean(axis=0)])
os.makedirs("results/coverage", exist_ok=True)
np.savetxt(f"results/coverage/{shot}_{shard}.csv", rows, delimiter=",", fmt="%.6g",
           header="fm,fc,fmr,fcr,Y,Ip,rank_fm,rank_fc,rank_fmr,rank_fcr,rank_Y,rank_Ip")
