"""Draw all figures from results/ into figures/."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pfuq import PF1000, run
from pfuq.inference import load_data
from pfuq.model import CN

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2})
CASES = [("full", "To 9 µs, flat prior"), ("full_lit", "To 9 µs, literature prior"),
         ("full_t10", "To 10 µs, flat prior"), ("full_lit_t10", "To 10 µs, literature prior")]
col = lambda tag: ORANGE if tag.endswith("t10") else BLUE
C = {t: np.load(f"results/chain_{t}.npz") for t, _ in CASES}
flat = {t: c["chain"].reshape(-1, len(c["names"])) for t, c in C.items()}
rng = np.random.default_rng(0)


def save(f, name):
    f.tight_layout()
    f.savefig(f"figures/{name}.png", dpi=200)
    plt.close(f)


# 1 -- the two families of solutions reproduce the same trace
f, ax = plt.subplots(1, 2, figsize=(10, 4.2))
t, I = load_data(t_max=10)
tg = np.linspace(0.05, 10, 400)
for tag, lab in [("full", "Fitted to 9 µs"), ("full_t10", "Fitted to 10 µs")]:
    ys = []
    for p in flat[tag][rng.choice(len(flat[tag]), 200)]:
        r = run(PF1000.but(L0=p[4] * 1e-9, r0=p[5] * 1e-3), *p[:4])
        ys.append(p[7] * np.interp(tg - p[6], r.t * 1e6, r.I / 1e6))
    lo, md, hi = np.percentile(ys, [5, 50, 95], axis=0)
    for a in ax:
        a.fill_between(tg, lo, hi, color=col(tag), alpha=.18, lw=0)
        a.plot(tg, md, color=col(tag), label=lab)
for a in ax:
    a.plot(t, I, "o", ms=3.2, color=INK, label="Measured (digitised)")
    a.set_xlabel("Time (µs)"); a.set_ylabel("Total current (MA)")
ax[0].set_title("PF1000, 27 kV, 3.5 Torr D₂"); ax[0].legend(loc="lower center"); ax[0].set_ylim(0, 2)
ax[1].set_xlim(7.4, 10); ax[1].set_ylim(.8, 1.95); ax[1].axvline(9, color=INK2, lw=1, ls=":")
ax[1].text(9.03, 1.88, "end of the 9 µs window", color=INK2, fontsize=8.5); ax[1].set_title("Current dip")
save(f, "fig1_trace")

# 2 -- degeneracy
f, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for tag, lab in [("full", "Fitted to 9 µs"), ("full_t10", "Fitted to 10 µs")]:
    s = flat[tag][rng.choice(len(flat[tag]), 1500)]
    ax[0].plot(s[:, 0], s[:, 1], "o", ms=2.6, alpha=.35, mew=0, color=col(tag), label=lab)
    ax[1].plot(s[:, 2], s[:, 3], "o", ms=2.6, alpha=.35, mew=0, color=col(tag), label=lab)
x = np.linspace(.06, .36, 100)
A = np.median(flat["full"][:, 1] ** 2 / flat["full"][:, 0])
ax[0].plot(x, np.sqrt(A * x), color=INK, lw=1.2); ax[0].text(.24, .62, "fc²/fm = %.1f" % A, fontsize=9)
for a, q in ((ax[0], (.14, .7)), (ax[1], (.35, .7))):
    a.plot(*q, "D", ms=8, color=INK, mec="white", mew=1.5, label="Published manual fit")
ax[0].set(xlabel="Axial mass factor fm", ylabel="Axial current factor fc", ylim=(.45, 1.0), title="Axial phase: only fc²/fm is determined")
ax[1].set(xlabel="Radial mass factor fmr", ylabel="Radial current factor fcr", ylim=(.4, 1.02), title="Radial phase: two separate solutions")
g = ax[1].legend(loc="lower right")
for h in g.legend_handles: h.set_alpha(1); h.set_markersize(6)
save(f, "fig2_degeneracy")

# 3 -- neutron yield
f, ax = plt.subplots(figsize=(8.5, 3.6))
for i, (tag, lab) in enumerate(CASES):
    q = CN * np.percentile(C[tag]["Y"], [5, 25, 50, 75, 95])
    ax.plot(q[[0, 4]], [i, i], color=col(tag), lw=2); ax.plot(q[[1, 3]], [i, i], color=col(tag), lw=7, solid_capstyle="round")
    ax.plot(q[2], i, "o", ms=9, color="white", mec=col(tag), mew=2)
    ax.text(q[4] * 1.12, i, "%.1f×10%s" % ((q[2] / 1e11, "¹¹") if q[2] >= 1e11 else (q[2] / 1e10, "¹⁰")), va="center", fontsize=9)
ax.axvline(1.2e11, color=INK, lw=1.2, ls="--"); ax.text(1.15e11, -.75, "published model value 1.2×10¹¹", fontsize=8.5, ha="right")
ax.set_yticks(range(4), [l for _, l in CASES]); ax.set_xscale("log"); ax.set_xlim(7e9, 1.2e12); ax.set_ylim(3.6, -1.1)
ax.set_xlabel("Computed neutron yield per shot (median, 50% and 90% intervals)"); ax.grid(axis="y", visible=False)
ax.set_title("Same measured trace, yields that differ by more than ten times")
save(f, "fig3_yield")

# 4 -- design
f, ax = plt.subplots(1, 2, figsize=(10, 4.2))
D = {t: json.load(open(f"results/design/{t}.json")) for t, _ in CASES}
for tag, lab in [("full", "Fitted to 9 µs"), ("full_t10", "Fitted to 10 µs")]:
    for a, k in zip(ax, ("P0", "a")):
        d = D[tag][k]; q = np.maximum(np.array(d["q"]), 1)
        a.fill_between(d["grid"], q[0], q[2], color=col(tag), alpha=.18, lw=0); a.plot(d["grid"], q[1], color=col(tag), label=lab)  # median
        j = int(np.argmax(q[1])); a.plot(d["grid"][j], q[1][j], "o", ms=9, color=col(tag), mec="white", mew=2)
for a in ax: a.set_yscale("log"); a.set_ylim(1e8, 2e12); a.set_ylabel("Computed neutron yield per shot")
ax[0].axvline(3.5, color=INK2, lw=1, ls=":"); ax[1].axvline(11.55, color=INK2, lw=1, ls=":")
ax[0].text(3.4, 1.3e8, "calibration\nshot", fontsize=8.5, color=INK2, ha="right"); ax[1].text(11.4, 1.3e8, "calibration\nshot", fontsize=8.5, color=INK2, ha="right")
ax[0].set_xscale("log"); ax[0].set_xticks([.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]); ax[0].minorticks_off()
ax[0].set(xlabel="D₂ pressure (Torr)", title="Pressure scan (dot: best point)"); ax[1].set(xlabel="Anode radius (cm), cathode fixed at 16 cm", title="Anode-radius scan"); ax[0].legend(loc="upper left")
save(f, "fig4_design")

# 5 -- coverage of the synthetic test
R = np.vstack([np.loadtxt(p, delimiter=",", ndmin=2) for p in glob.glob("results/coverage/*.csv")])[:, 6:]
nom = np.linspace(.05, .95, 19)
f, ax = plt.subplots(figsize=(5, 4.4))
se = np.sqrt(nom * (1 - nom) / len(R)); ax.fill_between(nom, nom - 2 * se, nom + 2 * se, color=GRID, lw=0, label="±2 s.e. for %d data sets" % len(R))
ax.plot([0, 1], [0, 1], color=INK2, lw=1)
cov = lambda r: [np.mean(np.abs(r - .5) < n / 2) for n in nom]
ax.plot(nom, cov(R[:, 4]), color=BLUE, label="Neutron yield")
ax.plot(nom, np.mean([cov(R[:, i]) for i in range(4)], axis=0), color=ORANGE, label="Four factors (mean)")
ax.set(xlabel="Nominal credible level", ylabel="Fraction containing the truth", title="Synthetic-data check", xlim=(0, 1), ylim=(0, 1)); ax.legend(loc="upper left")
save(f, "fig5_coverage")

summ = {}
for tag, _ in CASES:
    c = C[tag]
    summ[tag] = {k: np.percentile(c["chain"][..., i], [5, 50, 95]).round(4).tolist() for i, k in enumerate(c["names"])}
    summ[tag].update(fc2_over_fm=np.percentile(flat[tag][:, 1] ** 2 / flat[tag][:, 0], [5, 50, 95]).round(3).tolist(),
                     corr_fm_fc=round(float(np.corrcoef(flat[tag][:, 0], flat[tag][:, 1])[0, 1]), 3),
                     I_pinch_MA=np.percentile(c["Ip"], [5, 50, 95]).round(3).tolist(), t_end_us=np.percentile(c["te"], [5, 50, 95]).round(2).tolist(),
                     Yn=(CN * np.percentile(c["Y"], [5, 50, 95])).tolist(), kept_over_tau=float(c["kept"] / c["tau"].max()))
summ["coverage"] = dict(n=len(R), cov90=dict(zip(["fm", "fc", "fmr", "fcr", "Y", "Ip"], ((R > .05) & (R < .95)).mean(0).round(3).tolist())),
                        cov50=dict(zip(["fm", "fc", "fmr", "fcr", "Y", "Ip"], ((R > .25) & (R < .75)).mean(0).round(3).tolist())))
json.dump(summ, open("results/summary.json", "w"), indent=1)
print(json.dumps(summ["coverage"]))
