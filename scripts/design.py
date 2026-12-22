"""Do the optimum pressure and electrode radii survive the parameter uncertainty?

Every posterior draw defines one possible machine; its yield is scanned with the factors held
fixed, as is usual in Lee-model numerical experiments. For each scan the script also asks how much
yield is lost if the design chosen in one scenario is used while another scenario is true.
Usage: design.py SHOT [n_draws]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.devices import SHOTS
from pfuq.inference import Problem, load_data, trace
from pfuq.model import CN, TORR

shot = sys.argv[1]
nd = int(sys.argv[2]) if len(sys.argv) > 2 else 200
S = SHOTS[shot]
p0, b0, a0 = S.dev.P0 / TORR, 100 * S.dev.b, 100 * S.dev.a
SCANS = {"P0": (p0 * np.geomspace(0.15, 6, 41), lambda d, v: d.but(P0=v * TORR)),        # Torr
         "a": (b0 * np.linspace(0.25, 0.94, 36), lambda d, v: d.but(a=v / 100)),          # cm
         "b": (a0 * np.linspace(1.08, 3.0, 36), lambda d, v: d.but(b=v / 100))}           # cm
one, out, med = np.zeros(1), {}, {}
for w in ("short", "long"):
    for var in ("paper", "code"):
        c = np.load(f"results/chain_{shot}_{w}_{var}_flat.npz")
        P = Problem(*load_data(shot, w), shot, variant=var)
        x = c["chain"].reshape(-1, len(c["names"]))
        x = x[np.random.default_rng(0).choice(len(x), nd, replace=False)]

        def Y(dev, f):
            o = trace(dev, f, one, t_stop=6 * (dev.L0 * dev.C0) ** 0.5, variant=var)
            return CN[var] * o[1][1] if o else 0.0

        for k, (grid, mod) in SCANS.items():
            y = np.array([[Y(mod(P.device(dict(zip(P.names, p))), v), p[:4]) for v in grid] for p in x])
            best, q = grid[y.argmax(axis=1)], np.percentile(y, [5, 50, 95], axis=0)
            out[f"{w}_{var}_{k}"] = dict(grid=grid.tolist(), q=q.tolist(), opt=np.percentile(best, [5, 50, 95]).tolist(),
                                         at_edge=float(np.mean((best == grid[0]) | (best == grid[-1]))))
            med[k, w, var] = q[1]
for k, (grid, _) in SCANS.items():
    m = np.array([v / v.max() for (kk, _, _), v in med.items() if kk == k])
    j = int(m.min(axis=0).argmax())                    # best worst case over the four scenarios
    out[f"minimax_{k}"] = dict(value=float(grid[j]), worst_fraction=float(m[:, j].min()),
                               at_present=float(min(np.interp({"P0": p0, "a": a0, "b": b0}[k], grid, r) for r in m)))
    print(shot, k, {n: [round(v, 2) for v in o["opt"]] for n, o in out.items() if n.endswith("_" + k) and "opt" in o}, out[f"minimax_{k}"])
os.makedirs("results/design", exist_ok=True)
json.dump(out, open(f"results/design/{shot}.json", "w"))
