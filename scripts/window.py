"""Effect of the fitting window, from two different starting points (tests for multimodality).

Usage: window.py T_MAX [steps]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.inference import Problem, load_data, sample
from pfuq.model import CN

STARTS = {"high-fmr": (0.17, 0.73, 0.70, 0.90), "low-fmr": (0.20, 0.76, 0.12, 0.58)}
tmax = float(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
out = []
for name, c in STARTS.items():
    P = Problem(*load_data(t_max=tmax), mode="full")
    start = P.start
    P.start = lambda n, rng: start(n, rng, centre=c)
    r = sample(P, steps, steps // 3)
    q = lambda v: [float(x) for x in np.percentile(v, [5, 50, 95])]
    out.append(dict(t_max=tmax, start=name, lnp_max=float(r["lnp"].max()), Y=q(CN * r["Y"]), Ip=q(r["Ip"]),
                    te=q(r["te"]), fmr=q(r["chain"][..., 2]), fcr=q(r["chain"][..., 3]),
                    kept_over_tau=float(r["kept"] / r["tau"].max())))
    print("%.1f %-8s lnp %.1f  Y %.1e [%.1e, %.1e]  fmr %.2f fcr %.2f te %.2f [%.2f %.2f] n/tau %.0f" % (
        tmax, name, out[-1]["lnp_max"], *np.array(out[-1]["Y"])[[1, 0, 2]], out[-1]["fmr"][1], out[-1]["fcr"][1],
        *np.array(out[-1]["te"])[[1, 0, 2]], out[-1]["kept_over_tau"]))
os.makedirs("results/window", exist_ok=True)
json.dump(out, open(f"results/window/t{tmax:g}.json", "w"), indent=1)
