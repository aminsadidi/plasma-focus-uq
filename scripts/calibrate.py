"""Posterior of the Lee-model factors given one measured trace.

Usage: calibrate.py SHOT WINDOW VARIANT PRIOR [steps]
  SHOT pf1000|poseidon|dpf78   WINDOW short|long   VARIANT paper|code   PRIOR flat|lit
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.inference import Problem, load_data, sample

shot, window, variant, prior = sys.argv[1:5]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 8000
t0 = time.time()
P = Problem(*load_data(shot, window), shot, variant=variant, lit=prior == "lit")
# half of the walkers start at a high-current solution and half at a low-current one
start, (fm, fc) = P.start, P.shot.lee[:2]
P.start = lambda n, rng: np.vstack([start(n // 2, rng, centre=(fm, fc, 0.70, 0.88)), start(n - n // 2, rng, centre=(fm, fc, 0.15, 0.50))])
r = sample(P, steps, steps // 4)
tag = "_".join(sys.argv[1:5])
os.makedirs("results", exist_ok=True)
np.savez_compressed(f"results/chain_{tag}.npz", **r)
q = lambda x: "%.3g [%.3g, %.3g]" % tuple(np.percentile(x, [50, 5, 95]))
c = dict(zip(r["names"], np.moveaxis(r["chain"], -1, 0)))
print(f"{tag}: kept/tau {r['kept']/r['tau'].max():.0f} {time.time()-t0:.0f}s lnp_max {r['lnp'].max():.1f}\n   " + "  ".join(
    f"{k} {q(c[k])}" for k in ("fm", "fc", "fmr", "fcr")) + f"  P(fcr>0.75) {np.mean(c['fcr'] > .75):.3f}  fc2/fm {q(c['fc']**2/c['fm'])}  corr {np.corrcoef(c['fm'].ravel(), c['fc'].ravel())[0, 1]:.2f}"
    f"\n   I_sheath {q(r['Ip'])} MA  Yn {q(r['Y'])}  t_end {q(r['te'])} us  "
    + "  ".join(f"{k} {q(v)}" for k, v in c.items() if k in ("L0", "r0", "C0", "z0", "t_off", "gain")), flush=True)
