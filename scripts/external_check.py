"""Predict four PF-1000 shots that were NOT used in the calibration.

Scholz et al., Nukleonika 57, 183 (2012): b = 20 cm, a = 11.55 cm, z0 = 46 cm (other
electrodes than in the calibration shot), C0 = 1332 uF. The Lee factors are carried
over unchanged, which is itself an assumption.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.inference import trace
from pfuq.model import CN, PF1000

SHOTS = [(8584, 27, 2.4, 4.2e11), (8479, 23, 2.66, 1.0e11), (8406, 24, 2.4, 9.0e10), (8466, 24, 2.66, 1.5e8)]
out = {}
for tag in ["short_paper", "short_code", "long_paper", "long_code"]:
    var = tag.split("_")[1]
    c = np.load(f"results/chain_pf1000_{tag}_flat.npz")
    x = c["chain"].reshape(-1, len(c["names"]))
    x = x[np.random.default_rng(1).choice(len(x), 1000, replace=False)]
    i = {k: n for n, k in enumerate(c["names"])}
    for shot, V, P, meas in SHOTS:
        y = []
        for p in x:
            d = PF1000.but(L0=p[i["L0"]] * 1e-9, r0=p[i["r0"]] * 1e-3, V0=V * 1e3, P0=P * 100, b=0.20, z0=0.46)
            o = trace(d, p[:4], np.zeros(1), variant=var)
            y.append(CN[var] * o[1][1] if o else np.nan)
        q = np.nanpercentile(y, [5, 50, 95])
        out[f"{tag}/{shot}"] = dict(q=q.tolist(), measured=meas, V0_kV=V, P0_hPa=P)
        print("%-13s shot %d  measured %.1e  model %.1e [%.1e, %.1e]" % (tag, shot, meas, q[1], q[0], q[2]))
json.dump(out, open("results/external_check.json", "w"), indent=1)
