"""Can one yield constant Cn make the low-current PF1000 solution agree with measured yields?

Poseidon has a measured pinch current AND a measured yield for the fitted shot, so it gives an
estimate of the factor k by which Cn would have to be multiplied. The same factor is then derived
from four PF1000 shots for the high-current ("short") and low-current ("long") solutions.
If Cn is universal, the values of k must agree. No PF1000 yield enters the Poseidon estimate.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.devices import SHOTS
from pfuq.inference import trace
from pfuq.model import CN, PF1000

SCATTER = np.log(1.5)          # assumed shot-to-shot and calibration scatter of a measured yield (our judgement)
PF = [(8584, 27, 2.4, 4.2e11), (8479, 23, 2.66, 1.0e11), (8406, 24, 2.4, 9.0e10), (8466, 24, 2.66, 1.5e8)]
N = 4000
rng = np.random.default_rng(2)
q = lambda x: [float("%.3g" % v) for v in np.exp(np.percentile(x, [5, 50, 95]))]
out = {"scatter_factor": 1.5}
lo, hi = SHOTS["poseidon"].measured["Ip_MA"]
for var in ("paper", "code"):
    k = {}
    for w in ("short", "long"):
        c = np.load(f"results/chain_poseidon_{w}_{var}_flat.npz")
        ip, y = c["Ip"].ravel(), c["Y"].ravel()
        W = np.exp(-0.5 * ((ip - (lo + hi) / 2) / ((hi - lo) / 2)) ** 2)
        s = rng.choice(len(y), N, p=W / W.sum())
        k[w] = np.log(SHOTS["poseidon"].measured["Yn"] / y[s]) + rng.normal(0, SCATTER, N)
        out[f"poseidon_{w}_{var}"] = q(k[w])
    for w in ("short", "long"):
        c = np.load(f"results/chain_pf1000_{w}_{var}_flat.npz")
        x = c["chain"].reshape(-1, len(c["names"]))
        x = x[rng.choice(len(x), N)]
        i = {n: j for j, n in enumerate(c["names"])}
        Y = np.full((N, len(PF)), np.nan)
        for a, p in enumerate(x):
            for b, (_, V, P, _) in enumerate(PF):
                o = trace(PF1000.but(L0=p[i["L0"]] * 1e-9, r0=p[i["r0"]] * 1e-3, V0=V * 1e3, P0=P * 100, b=0.20, z0=0.46),
                          p[:4], np.zeros(1), variant=var)
                if o and o[1][1] > 0:
                    Y[a, b] = CN[var] * o[1][1]
        need = np.log([s[3] for s in PF]) - np.log(Y) + rng.normal(0, SCATTER, Y.shape)
        for b, s in enumerate(PF):
            z = need[:, b][np.isfinite(need[:, b])]
            r = z - rng.permutation(np.r_[k["short"], k["long"]])[:len(z)]     # both Poseidon windows, equal weight
            out[f"pf1000_{w}_{var}_{s[0]}"] = dict(k=q(z), ratio_to_poseidon=q(r), P_ratio_below_1=float(np.mean(r < 0)))
json.dump(out, open("results/yield_constant.json", "w"), indent=1)
for n, v in out.items():
    print(n, v)
