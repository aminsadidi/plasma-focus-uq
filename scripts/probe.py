"""Test the fits against pinch currents and yields that were measured independently.

None of these measurements is used in the fits. The posterior is then re-weighted with the measured
pinch current to see what that single extra number does to the predicted yield.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.devices import SHOTS
from pfuq.inference import load_data


def wq(x, w):
    j = np.argsort(x)
    return [float(v) for v in np.interp([.05, .5, .95], np.cumsum(w[j]) / w.sum(), x[j])]


tp, Ip = np.loadtxt("data/dpf78_plasma_current.csv", delimiter=",", comments="#", skiprows=3, unpack=True)
t, I = load_data("dpf78", 5.0)
ratio = Ip / 1000 / np.interp(tp, t, I)
k = (tp > 1.0) & (tp < 1.82)
rmax = float(ratio[k].max())
out = {"dpf78_probe_ratio": {"max_after_1us": rmax, "at": {str(x): float(np.interp(x, tp, ratio)) for x in (1.2, 1.4, 1.5, 1.55, 1.6, 1.65, 1.7)}}}
print(out)
for shot in ("dpf78", "poseidon"):
    lo, hi = SHOTS[shot].measured["Ip_MA"]
    m, s = (lo + hi) / 2, (hi - lo) / 2
    for w in ("short", "long"):
        for var in ("paper", "code"):
            c = np.load(f"results/chain_{shot}_{w}_{var}_flat.npz")
            i, y, f = c["Ip"].ravel(), c["Y"].ravel(), c["chain"][..., 3].ravel()
            W = np.exp(-0.5 * ((i - m) / s) ** 2)
            o = dict(measured_MA=[m, s], Ip=wq(i, np.ones_like(i)), Y=wq(y, np.ones_like(y)), Ip_reweighted=wq(i, W), Y_reweighted=wq(y, W),
                     kept_fraction=float(W.sum() ** 2 / (W ** 2).sum() / len(W)), P_within_2s=float(np.mean(abs(i - m) < 2 * s)))
            if shot == "dpf78":
                o["P_fcr_above_probe_max"] = float(np.mean(f > rmax))
            out[f"{shot}_{w}_{var}"] = o
            print(shot, w, var, {a: np.array(b).round(3).tolist() if a.startswith("Ip") else (["%.2e" % v for v in b] if a[0] == "Y" else b) for a, b in o.items()})
json.dump(out, open("results/probe.json", "w"), indent=1)
