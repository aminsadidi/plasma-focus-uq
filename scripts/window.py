"""Two chains from two different starting points (test for multimodality).

Usage: window.py SHOT END [steps] [variant]     END is short, long, or a time in us
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.devices import SHOTS
from pfuq.inference import Problem, load_data, sample

shot = sys.argv[1]
end = sys.argv[2] if sys.argv[2] in ("short", "long") else float(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
variant = sys.argv[4] if len(sys.argv) > 4 else "paper"
fm, fc = SHOTS[shot].lee[:2]
STARTS = {"high-current": (fm, fc, 0.70, 0.88), "low-current": (fm, fc, 0.15, 0.50)}
out = []
q = lambda v: [float(x) for x in np.percentile(v, [5, 50, 95])]
for name, c in STARTS.items():
    P = Problem(*load_data(shot, end), shot, variant=variant)
    start = P.start
    P.start = lambda n, rng: start(n, rng, centre=c)
    r = sample(P, steps, steps // 3)
    o = dict(shot=shot, variant=variant, end=SHOTS[shot].window.get(end, end), start=name, lnp_max=float(r["lnp"].max()), Y=q(r["Y"]),
             Ip=q(r["Ip"]), te=q(r["te"]), fmr=q(r["chain"][..., 2]), fcr=q(r["chain"][..., 3]),
             kept_over_tau=float(r["kept"] / r["tau"].max()), n_stuck=r["n_stuck"])
    out.append(o)
    print(shot, variant, o["end"], name, "lnp %.1f Ip %.3f Y %.2e [%.1e, %.1e] n/tau %.0f" % (o["lnp_max"], o["Ip"][1], o["Y"][1], o["Y"][0], o["Y"][2], o["kept_over_tau"]))
os.makedirs("results/window", exist_ok=True)
json.dump(out, open(f"results/window/{shot}_{sys.argv[2]}_{variant}.json", "w"), indent=1)
