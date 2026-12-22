"""Posterior of the Lee-model factors given the PF1000 trace. Usage: calibrate.py MODE[-lit] [steps] [t_max]

MODE is iid, disc or full (see pfuq.inference.Problem); -lit adds the informative prior."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pfuq.inference import Problem, load_data, sample, split_rhat

mode = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 9.0
t0 = time.time()
r = sample(Problem(*load_data(t_max=tmax), mode=mode.split("-")[0], lit=mode.endswith("-lit")), steps, steps // 4)
tag = mode.replace("-", "_") + ("" if tmax == 9.0 else "_t%g" % tmax)
os.makedirs("results", exist_ok=True)
np.savez_compressed(f"results/chain_{tag}.npz", **r)
print(f"{tag}: acc {r['acc']:.2f}  tau_max {r['tau'].max():.0f}  kept/tau {r['kept']/r['tau'].max():.0f}  {time.time()-t0:.0f}s")
for i, k in enumerate(r["names"]):
    x = r["chain"][..., i]
    print("  %-7s %8.3f [%8.3f, %8.3f]  rhat %.3f" % (k, *np.percentile(x, [50, 5, 95]), split_rhat(x)))
print("  corr(fm,fc) %.2f corr(fmr,fcr) %.2f" % tuple(np.corrcoef(r["chain"].reshape(-1, len(r["names"])).T)[[0, 2], [1, 3]]))
A = r["chain"][..., 1] ** 2 / r["chain"][..., 0]
print("  fc^2/fm %.2f [%.2f, %.2f]" % tuple(np.percentile(A, [50, 5, 95])))
print("  I_pinch %.3f [%.3f, %.3f] MA" % tuple(np.percentile(r["Ip"], [50, 5, 95])))
print("  Y %.2e [%.2e, %.2e]" % tuple(9.978e7 * np.percentile(r["Y"], [50, 5, 95])))
