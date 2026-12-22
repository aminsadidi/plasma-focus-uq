"""Does the optimum pressure / anode radius / cathode radius survive the parameter uncertainty?

Each posterior draw defines one possible PF1000. For every draw the yield is scanned
and its optimum recorded. The factors are held fixed during the scan, as is usual in
Lee-model numerical experiments. Usage: design.py CHAIN_TAG [n_draws]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.inference import trace
from pfuq.model import CN, PF1000, TORR

tag = sys.argv[1]
nd = int(sys.argv[2]) if len(sys.argv) > 2 else 300
c = np.load(f"results/chain_{tag}.npz")
x = c["chain"].reshape(-1, len(c["names"]))
x = x[np.random.default_rng(0).choice(len(x), nd, replace=False)]
SCANS = {
    "P0": (np.geomspace(0.5, 20, 41), lambda d, v: d.but(P0=v * TORR)),            # Torr
    "a": (np.linspace(4, 15, 45), lambda d, v: d.but(a=v / 100)),                  # cm, b = 16 cm
    "b": (np.linspace(12.5, 30, 36), lambda d, v: d.but(b=v / 100)),               # cm, a = 11.55 cm
}
one = np.zeros(1)


def Y(dev, f):
    o = trace(dev, f, one, t_stop=40e-6)      # long enough for a late pinch
    return CN * o[1][1] if o else 0.0


out = {}
for k, (grid, mod) in SCANS.items():
    y = np.array([[Y(mod(PF1000.but(L0=p[4] * 1e-9, r0=p[5] * 1e-3), v), p[:4]) for v in grid] for p in x])
    best = grid[y.argmax(axis=1)]
    ym = np.exp(np.mean(np.log(np.maximum(y, 1.0)), axis=0))
    pick = int(ym.argmax())                          # design with the best mean log-yield
    loss = 1 - y[:, pick] / y.max(axis=1)
    out[k] = dict(grid=grid.tolist(), q=np.percentile(y, [5, 50, 95], axis=0).tolist(),
                  opt=np.percentile(best, [5, 50, 95]).tolist(), robust=float(grid[pick]),
                  loss=np.percentile(loss, [50, 95]).tolist(),
                  at_edge=float(np.mean((best == grid[0]) | (best == grid[-1]))),
                  gain=np.percentile(y[:, pick] / np.array([Y(PF1000.but(L0=p[4]*1e-9, r0=p[5]*1e-3), p[:4]) for p in x]), [5, 50, 95]).tolist())
    o = out[k]
    print("%-8s %-2s opt %.2f [%.2f, %.2f]  robust %.2f  loss med %.0f%% p95 %.0f%%  gain x%.2f [%.2f, %.2f] edge %.0f%%" % (
        tag, k, *np.array(o["opt"])[[1, 0, 2]], o["robust"], *(100 * np.array(o["loss"])),
        *np.array(o["gain"])[[1, 0, 2]], 100 * o["at_edge"]))
os.makedirs("results/design", exist_ok=True)
json.dump(out, open(f"results/design/{tag}.json", "w"))
