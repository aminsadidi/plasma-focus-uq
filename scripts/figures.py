"""Draw all figures from results/ into figures/ (English) or report/figures/ (Persian).

Usage: figures.py [fa]      The Persian set needs the Vazirmatn fonts in report/fonts/.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pfuq import TORR, run
from pfuq.devices import SHOTS
from pfuq.inference import Problem, load_data, split_rhat

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2})
NAME = {"pf1000": "PF1000", "poseidon": "Poseidon", "dpf78": "DPF78"}
COND = {"pf1000": "27 kV, 3.5 Torr", "poseidon": "60 kV, 3.8 Torr", "dpf78": "60 kV, 7.6 Torr"}
COL = {"short": BLUE, "long": ORANGE}
C = {os.path.basename(p)[6:-4]: np.load(p) for p in glob.glob("results/chain_*.npz")}
flat = {t: c["chain"].reshape(-1, len(c["names"])) for t, c in C.items()}
FA = "fa" in sys.argv[1:]
LAB = lambda s, w: f"{w} window" if FA else "Fitted to %.3g µs" % SHOTS[s].window[w]
rng = np.random.default_rng(0)


if FA:
    import figures_fa
    figures_fa.setup(plt)


def save(f, name):
    if FA:
        figures_fa.save(f, name)
        return
    f.tight_layout()
    f.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(f)


# 0 -- the phases of the model, PF1000 with the published manual factors
r = run(SHOTS["pf1000"].dev, *SHOTS["pf1000"].lee, t_stop=11.2e-6)
f, a = plt.subplots(figsize=(11, 3.9))
e = [0, r.t_radial * 1e6, r.t_pinch * 1e6, r.t_end * 1e6, 11.2]
for x0, x1, c_, n in zip(e, e[1:], ("#e8eef6", "#d3e2f6", "#fbd9c8", "#eeeeee"), ("Axial", "Radial", "Pinch", "Expanded column")):
    a.axvspan(x0, x1, color=c_, lw=0); a.text((x0 + x1) / 2, 2.02, n, ha="center", fontsize=8.5)
a.plot(r.t * 1e6, r.I / 1e6, color=BLUE, label="Lee model"); a.plot(*load_data("pf1000", 11.2), "o", ms=3, color=INK, label="Measured")
a.set(xlabel="Time (µs)", ylabel="Total current (MA)", xlim=(0, 11.2), ylim=(0, 2.2)); a.legend(loc="lower center")
save(f, "fig0_phases")

# 1 -- the two families of solutions and the measured traces
f, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, s in zip(ax, SHOTS):
    te = SHOTS[s].window["long"]
    t, I = load_data(s, 1.12 * te)
    tg = np.linspace(0.005 * te, 1.12 * te, 500)
    for w in ("short", "long"):
        P, ys = Problem(*load_data(s, w), s), []
        x = flat[f"{s}_{w}_paper_flat"]
        for p in x[rng.choice(len(x), 150)]:
            d = dict(zip(P.names, p))
            r = run(P.device(d), *p[:4], t_stop=1.3e-6 * te)
            ys.append(d["gain"] * np.interp(tg - d["t_off"], r.t * 1e6, r.I / 1e6))
        lo, md, hi = np.percentile(ys, [5, 50, 95], axis=0)
        a.fill_between(tg, lo, hi, color=COL[w], alpha=.18, lw=0)
        a.plot(tg, md, color=COL[w], label=LAB(s, w))
        a.axvline(SHOTS[s].window[w], color=COL[w], lw=1, ls=":")
    a.plot(t, I, "o", ms=2.8, color=INK, label="Measured")
    pk = I.max()
    a.set(xlabel="Time (µs)", ylabel="Total current (MA)", title=f"{NAME[s]}, {COND[s]} D₂", xlim=(.62 * te, 1.12 * te), ylim=(.35 * pk, 1.1 * pk))
    a.legend(loc="lower left")
save(f, "fig1_trace")

# 2 -- degeneracy
f, ax = plt.subplots(2, 3, figsize=(13, 8))
for (a, b_), s in zip(ax.T, SHOTS):
    for w in ("short", "long"):
        x = flat[f"{s}_{w}_paper_flat"]
        x = x[rng.choice(len(x), 1500)]
        a.plot(x[:, 0], x[:, 1], "o", ms=2.6, alpha=.35, mew=0, color=COL[w], label=LAB(s, w))
        b_.plot(x[:, 2], x[:, 3], "o", ms=2.6, alpha=.35, mew=0, color=COL[w], label=LAB(s, w))
    q = SHOTS[s].lee
    for p, z in ((a, q[:2]), (b_, q[2:])):
        p.plot(*z, "D", ms=8, color=INK, mec="white", mew=1.5, label="Published manual fit")
    a.set(xlabel="Axial mass factor fm", ylabel="Axial current factor fc", ylim=(.28, 1.02), xlim=(0, None), title=NAME[s] + ": axial phase")
    b_.set(xlabel="Radial mass factor fmr", ylabel="Radial current factor fcr", ylim=(.28, 1.02), xlim=(0, 1.02), title=NAME[s] + ": radial phase")
    g = a.legend(loc="lower right" if s != "dpf78" else "upper left", fontsize=8.5)
    for h in g.legend_handles: h.set_alpha(1); h.set_markersize(6)
save(f, "fig2_degeneracy")

# 3 -- neutron yield
sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
num = lambda v: "%.1f×10%s" % (v / 10 ** int(np.log10(v)), str(int(np.log10(v))).translate(sup))
ROWS = [("paper_flat", "published equations"), ("code_flat", "original-code conventions"), ("paper_lit", "literature prior")]
f, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for a, s in zip(ax, SHOTS):
    n = 0
    for w in ("short", "long"):
        for tag, _ in ROWS:
            q = np.percentile(C[f"{s}_{w}_{tag}"]["Y"], [5, 25, 50, 75, 95])
            a.plot(q[[0, 4]], [n, n], color=COL[w], lw=2); a.plot(q[[1, 3]], [n, n], color=COL[w], lw=6, solid_capstyle="round")
            a.plot(q[2], n, "o", ms=8, color="white", mec=COL[w], mew=2)
            a.text(q[2], n - .28, num(q[2]), ha="center", fontsize=8.5)
            n += 1
    a.set_xscale("log"); a.set_xlim(*{"pf1000": (5e9, 2e12), "poseidon": (9e9, 1.1e12), "dpf78": (5e8, 1.1e12)}[s]); a.set_title(NAME[s]); a.set_xlabel("Computed neutron yield per shot"); a.grid(axis="y", visible=False)
    if "Yn" in SHOTS[s].measured:
        a.axvline(SHOTS[s].measured["Yn"], color=INK, lw=1.2, ls="--"); a.text(SHOTS[s].measured["Yn"] * 1.05, 5.5, "measured", fontsize=8.5)
ax[0].set_yticks(range(6), [("Before the plateau: " if w == "short" else "With the plateau: ") + l for w in ("short", "long") for _, l in ROWS]); ax[0].set_ylim(5.7, -.7)
save(f, "fig3_yield")

# 4 -- design: relative yield, so that the position of the optimum can be compared
f, ax = plt.subplots(2, 3, figsize=(13, 7.6))
for col, s in zip(ax.T, SHOTS):
    D = json.load(open(f"results/design/{s}.json"))
    for w in ("short", "long"):
        for a, k in zip(col, ("P0", "a")):
            d = D[f"{w}_paper_{k}"]; m = np.array(d["q"][1]); m = m / m.max()
            a.plot(d["grid"], m, color=COL[w], label=LAB(s, w)); j = int(m.argmax()); a.plot(d["grid"][j], m[j], "o", ms=8, color=COL[w], mec="white", mew=2, clip_on=False)
    dv = SHOTS[s].dev
    for a, v in zip(col, (dv.P0 / TORR, 100 * dv.a)):
        a.axvline(v, color=INK2, lw=1, ls=":"); a.text(v, .03, " this shot", fontsize=8.5, color=INK2); a.set_ylim(0, 1.05); a.set_ylabel("Median yield / its maximum")
    col[0].set_xscale("log"); col[0].set(xlabel="D₂ pressure (Torr)", title=NAME[s] + ": pressure"); col[0].legend(loc="upper left", fontsize=8.5)
    tk = [v for v in (1, 2, 5, 10, 20, 40) if col[0].get_xlim()[0] < v < col[0].get_xlim()[1]]; col[0].set_xticks(tk, [str(v) for v in tk]); col[0].minorticks_off()
    col[1].set(xlabel="Anode radius (cm), cathode fixed at %.3g cm" % (100 * dv.b), title=NAME[s] + ": anode radius")
save(f, "fig4_design")

# 6 -- DPF78: the plasma current was measured separately
tp, Ip = np.loadtxt("data/dpf78_plasma_current.csv", delimiter=",", comments="#", skiprows=3, unpack=True)
t, I = load_data("dpf78", 5.0)
f, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax[0].plot(t, I * 1e3, color=INK2, label="Total current"); ax[0].plot(tp, Ip, color=INK, label="Plasma current (magnetic probe)")
ax[0].set(xlabel="Time (µs)", ylabel="Current (kA)", title="DPF78 measurements", ylim=(0, 1050)); ax[0].legend(loc="upper left")
for w in ("short", "long"):
    ax[1].hist(C[f"dpf78_{w}_paper_flat"]["Ip"].ravel() * 1e3, bins=np.linspace(300, 850, 56), density=True, color=COL[w], alpha=.75, label=LAB("dpf78", w))
lo, hi = [1e3 * v for v in SHOTS["dpf78"].measured["Ip_MA"]]
ax[1].axvspan(lo, hi, color=INK, alpha=.10, lw=0); ax[1].axvline((lo + hi) / 2, color=INK, lw=1.4, ls="--", label="Measured pinch current ±20%")
ax[1].set(xlabel="Pinch current (kA)", title="Predicted from the total current alone", yticks=[]); ax[1].grid(axis="y", visible=False); ax[1].legend(loc="upper right"); ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.35)
save(f, "fig6_dpf78_probe")

# 5 -- coverage of the synthetic test
R = {s: np.vstack([np.loadtxt(p, delimiter=",", ndmin=2) for p in glob.glob(f"results/coverage/{s}_*.csv")])[:, 6:] for s in SHOTS}
nom = np.linspace(.05, .95, 19)
cov = lambda r: [np.mean(np.abs(r - .5) < n / 2) for n in nom]
f, ax = plt.subplots(1, 3, figsize=(13, 4.4))
for a, (s, r) in zip(ax, R.items()):
    se = np.sqrt(nom * (1 - nom) / len(r)); a.fill_between(nom, nom - 2 * se, nom + 2 * se, color=GRID, lw=0, label="±2 s.e. for %d data sets" % len(r))
    a.plot([0, 1], [0, 1], color=INK2, lw=1)
    a.plot(nom, cov(r[:, 4]), color=BLUE, label="Neutron yield")
    a.plot(nom, np.mean([cov(r[:, i]) for i in range(4)], axis=0), color=ORANGE, label="Four factors (mean)")
    a.set(xlabel="Nominal credible level", ylabel="Fraction containing the truth", title=NAME[s] + ": synthetic-data check", xlim=(0, 1), ylim=(0, 1)); a.legend(loc="upper left")
save(f, "fig5_coverage")

# 7 -- one yield constant for all machines?
K = json.load(open("results/yield_constant.json"))
f, ax = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
for a, var, ti in zip(ax, ("paper", "code"), ("Published equations", "Original-code conventions")):
    rows = [(K[f"poseidon_{w}_{var}"], INK, f"Poseidon, {l}") for w, l in (("short", "short fit"), ("long", "long fit"))]
    for w, l in (("short", "short fit"), ("long", "long fit")):
        rows += [(K[f"pf1000_{w}_{var}_{n}"]["k"], COL[w], f"PF1000 shot {n}, {l}") for n in (8584, 8479, 8406)]
    lo, hi = min(r[0][0] for r in rows[:2]), max(r[0][2] for r in rows[:2])
    a.axvspan(lo, hi, color=INK, alpha=.08, lw=0)
    for n, (q, c_, _) in enumerate(rows):
        a.plot([q[0], q[2]], [n, n], color=c_, lw=2.5); a.plot(q[1], n, "o", ms=8, color="white", mec=c_, mew=2)
    a.set_xscale("log"); a.set_yticks(range(len(rows)), [r[2] for r in rows]); a.set_ylim(len(rows) - .4, -.6); a.grid(axis="y", visible=False)
    a.set(title=ti, xlabel="Factor by which Cn must be multiplied\nto match the measured yield")
save(f, "fig7_cn")

# 8 -- where the fit ends decides which solution is found
f, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, s in zip(ax, SHOTS):
    W = [o for p in glob.glob(f"results/window/{s}_*_paper.json") for o in json.load(open(p))]
    W = list({(len(load_data(s, o["end"])[0]), o["start"]): o for o in sorted(W, key=lambda o: -o["end"])}.values())   # one per data set
    t, I = load_data(s, 1.02 * SHOTS[s].window["long"])
    b = a.twinx(); b.plot(t, I, color=INK2, lw=1.2, alpha=.6); b.set_ylim(0, 1.05 * I.max()); b.axis("off")
    dx = 0.004 * SHOTS[s].window["long"]
    for name, c_, m, d_ in (("high-current", BLUE, "o", -dx), ("low-current", ORANGE, "s", dx)):
        P_ = sorted([o for o in W if o["start"] == name], key=lambda o: o["end"])
        x = np.array([o["end"] for o in P_]) + d_; y = np.array([o["Y"] for o in P_])
        a.vlines(x, y[:, 0], y[:, 2], color=c_, lw=2); a.plot(x, y[:, 1], m, ms=5.5, color="white", mec=c_, mew=2, label=f"Started at the {name} solution")
    a.set_yscale("log"); e = [o["end"] for o in W]; a.set_xlim(min(e) - .25 * (max(e) - min(e)), max(e) + .1 * (max(e) - min(e)))
    a.set(xlabel="End of the fitted interval (µs)", ylabel="Computed neutron yield", title=NAME[s])
h, l = ax[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=INK2, lw=1.2, alpha=.6)); l.append("Measured current (own scale)")
f.legend(h, l, loc="upper center", ncols=3, bbox_to_anchor=(.5, 1.07))
save(f, "fig8_window")

# 9 -- sensitivity to our own choices
LABS = {"baseline": "Baseline", "other_seed": "Other random seed", "wide_box": "Factor limits widened", "circuit_x2": "Circuit priors twice as wide",
        "circuit_half": "Circuit priors half as wide", "circuit_known": "Circuit exactly known", "misfit_x3": "Expected misfit ×3", "misfit_third": "Expected misfit ÷3",
        "tau_x3": "Correlation time ×3", "tau_third": "Correlation time ÷3"}
f, ax = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
sens = {}
for a, s in zip(ax, SHOTS):
    for w in ("short", "long"):
        for n, k in enumerate(LABS):
            o = json.load(open(f"results/sensitivity/{s}_{w}_{k}.json")); sens[f"{s}_{w}_{k}"] = o
            y, m = o["Y"], n + (-.14 if w == "short" else .14)
            a.plot([y[0], y[2]], [m, m], color=COL[w], lw=2, label=LAB(s, w) if n == 0 else None); a.plot(y[1], m, "o", ms=6, color="white", mec=COL[w], mew=1.8)
    a.set_xscale("log"); a.grid(axis="y", visible=False); a.set(title=NAME[s], xlabel="Computed neutron yield per shot")
    a.set_ylim(len(LABS) - .4, -1.6); a.legend(loc="upper left", fontsize=8.5, ncols=2)
    if s == "poseidon": a.set_xlim(8e9, 1.1e12)
ax[0].set_yticks(range(len(LABS)), LABS.values())
save(f, "fig9_sensitivity")

if FA:
    sys.exit()
summ = {}
pc = lambda x: [float("%.4g" % v) for v in np.percentile(x, [5, 50, 95])]
for tag in sorted(C):
    c, x = C[tag], flat[tag]
    summ[tag] = {k: pc(x[:, i]) for i, k in enumerate(c["names"])}
    summ[tag].update(fc2_over_fm=pc(x[:, 1] ** 2 / x[:, 0]), corr_fm_fc=round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3), P_fcr_above_075=float(np.mean(x[:, 3] > .75)),
                     I_sheath_MA=pc(c["Ip"]), t_end_us=pc(c["te"]), Yn=pc(c["Y"]), kept_over_tau=float(c["kept"] / c["tau"].max()),
                     rhat_max=max(split_rhat(c["chain"][..., i]) for i in range(x.shape[1])), n_stuck=int(c["n_stuck"]))
lab = ["fm", "fc", "fmr", "fcr", "Y", "Ip"]
summ["coverage"] = {s: dict(n=len(r), cov90=dict(zip(lab, ((r > .05) & (r < .95)).mean(0).round(3).tolist())),
                            cov50=dict(zip(lab, ((r > .25) & (r < .75)).mean(0).round(3).tolist()))) for s, r in R.items()}
summ["sensitivity"] = {k: dict(Yn=v["Y"], I_sheath_MA=v["Ip"], fc=v["fc"], fc_sd=round(v["fc_sd"], 4), rhat=round(v["rhat"], 4), n_stuck=v["n_stuck"]) for k, v in sens.items()}
json.dump(summ, open("results/summary.json", "w"), indent=1)
print(json.dumps(summ["coverage"]))
bad = {k: round(v["rhat_max"], 3) for k, v in summ.items() if v.get("rhat_max", 1) > 1.05}
print("largest R-hat of the main chains: %.3f" % max(v["rhat_max"] for v in summ.values() if "rhat_max" in v))
trapped = {k: v["n_stuck"] for k, v in {**summ, **summ["sensitivity"]}.items() if v.get("n_stuck")}
trapped.update({f: o["n_stuck"] for f in glob.glob("results/window/*.json") for o in json.load(open(f)) if o["n_stuck"]})
if bad or trapped:
    sys.exit(f"not converged: R-hat {bad}, trapped walkers {trapped}")
