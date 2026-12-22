"""How much do our own choices matter? One choice is changed at a time.

Usage: sensitivity.py SHOT WINDOW CASE [steps]
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.inference import FACTOR_BOX, Problem, load_data, sample, split_rhat

CASES = ["baseline", "other_seed", "wide_box", "circuit_x2", "circuit_half", "circuit_known", "misfit_x3", "misfit_third", "tau_x3", "tau_third"]


def scale_width(P, f):
    for k in ("L0", "r0", "C0", "z0", "t_off", "gain"):
        if k in P.gauss:
            m, s = P.gauss[k]
            P.gauss[k] = (m, f * s)


def shift(P, k, f):
    m, s = P.gauss[k]
    P.gauss[k] = (m + math.log(f), s)


if __name__ == "__main__":
    shot, w, case = sys.argv[1:4]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
    box = dict(FACTOR_BOX, fc=(0.1, 1.0), fcr=(0.1, 1.0), fm=(0.002, 1.0), fmr=(0.002, 1.0)) if case == "wide_box" else None
    P = Problem(*load_data(shot, w), shot, box=box)
    {"circuit_x2": lambda: scale_width(P, 2), "circuit_half": lambda: scale_width(P, 0.5),
     "circuit_known": lambda: scale_width(P, 1e-3),
     "misfit_x3": lambda: shift(P, "ln_sd", 3), "misfit_third": lambda: shift(P, "ln_sd", 1 / 3),
     "tau_x3": lambda: shift(P, "ln_tau", 3), "tau_third": lambda: shift(P, "ln_tau", 1 / 3)}.get(case, lambda: None)()
    start, (fm, fc) = P.start, P.shot.lee[:2]
    P.start = lambda n, rng: np.vstack([start(n // 2, rng, centre=(fm, fc, 0.70, 0.88)), start(n - n // 2, rng, centre=(fm, fc, 0.15, 0.50))])
    r = sample(P, steps, steps // 4, seed=1 if case == "other_seed" else 0)
    q = lambda x: [float("%.4g" % v) for v in np.percentile(x, [5, 50, 95])]
    x = r["chain"]
    o = dict(shot=shot, window=w, case=case, Y=q(r["Y"]), Ip=q(r["Ip"]), fc=q(x[..., 1]), fc_sd=float(x[..., 1].std()), fcr=q(x[..., 3]),
             A=q(x[..., 1] ** 2 / x[..., 0]), rhat=max(split_rhat(x[..., i]) for i in range(x.shape[-1])), n_stuck=r["n_stuck"])
    os.makedirs("results/sensitivity", exist_ok=True)
    json.dump(o, open(f"results/sensitivity/{shot}_{w}_{case}.json", "w"), indent=1)
    print("%-9s %-6s %-13s Y %.2e [%.1e, %.1e]  Ip %.3f  fc %.2f  rhat %.3f" % (shot, w, case, o["Y"][1], o["Y"][0], o["Y"][2], o["Ip"][1], o["fc"][1], o["rhat"]), flush=True)
