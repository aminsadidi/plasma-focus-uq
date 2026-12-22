import numpy as np
import pytest

from pfuq import PF1000, TORR, Device, run
from pfuq.model import sigma_ddn, sigmav_ddn

LEE = (0.14, 0.7, 0.35, 0.7)
# Lee & Saw 2008, Table 1: V0 [kV], b, a [cm], Ipeak, Ipinch [MA], Yn, kmin
TABLE = [(13.5, 8.00, 5.78, 0.924, 0.507, 9.6e9, 0.17), (18, 10.67, 7.70, 1.231, 0.636, 2.9e10, 0.18),
         (23, 13.63, 9.84, 1.574, 0.766, 6.8e10, 0.19), (27, 16.0, 11.6, 1.847, 0.862, 1.2e11, 0.19),
         (30, 17.77, 12.8, 2.049, 0.929, 1.6e11, 0.20), (35, 20.74, 15.0, 2.399, 1.037, 2.7e11, 0.20),
         (40, 23.70, 17.1, 2.736, 1.137, 4.1e11, 0.21)]


# Output cells of the original RADPF spreadsheets (www.plasmafocus.net/IPFS/machines):
# L0 nH, C0 uF, r0 mohm, b, a, z0 cm, V0 kV, P0 Torr | fm fc fmr fcr |
# Ipeak, Ipinch kA, Vmax kV, Yn, t_radial, t_end us, r_min, z_max cm, I at t_end kA
CODE = {
    "PF1000": ((33.5, 1332, 6.1, 16, 11.55, 60, 27, 3.5), (.13, .7, .35, .65),
               (1844.7, 772.47, 40.13, 9.296e10, 7.4148, 9.0688, 2.168, 18.44, 1191.6)),
    "PF400": ((40, .95, 10, 1.55, .6, 1.7, 28, 6.6), (.08, .7, .11, .7),
              (125.88, 81.478, 16.77, 1.053e6, .30839, .34842, .08599, .846, 114.13)),
    "DPF78": ((55, 17.2, 3.5, 5, 2.5, 13.7, 60, 7.5), (.06, .57, .08, .53),
              (868.97, 389.51, 99.56, 1.186e9, 1.4278, 1.5495, .3645, 3.387, 771.48)),
    "Poseidon": ((17.7, 156, 1.7, 9.5, 6.55, 30, 60, 3.8), (.275, .595, .45, .44),
                 (3205.4, 757.62, 97.37, 6.162e10, 2.3397, 2.8624, 1.171, 10.20, 2184.8)),
    # Blind check: this sheet was opened only after the "code" conventions had been fixed.
    "UNU": ((110, 30, 12, 3.2, .95, 15.5, 13.5, 3), (.09, .7, .14, .7),
            (164.306, 110.812, 23.819, 6.3457e6, 2.7213, 2.7787, .1304, 1.3753, 157.08)),
}


@pytest.mark.parametrize("name", CODE)
def test_reproduces_original_code(name):
    v, f, ref = CODE[name]
    d = Device(v[0] * 1e-9, v[1] * 1e-6, v[2] * 1e-3, v[3] / 100, v[4] / 100, v[5] / 100, v[6] * 1e3, v[7] * TORR)
    r = run(d, *f, t_stop=3 * (d.L0 * d.C0) ** 0.5, variant="code")
    assert r.ok
    got = (r.I_peak / 1e3, r.I_pinch / 1e3, r.V_max / 1e3, r.Y_bt, r.t_radial * 1e6, r.t_end * 1e6,
           r.r_min * 100, r.z_max * 100, np.interp(r.t_end, r.t, r.I) / 1e3)
    tol = (0.005, 0.01, 0.06, 0.20, 0.005, 0.025, 0.17, 0.05, 0.03)
    for g, x, e in zip(got, ref, tol):
        assert g == pytest.approx(x, rel=e)


@pytest.mark.parametrize("V,b,a,ipk,ipi,yn,kmin", TABLE)
def test_published_table(V, b, a, ipk, ipi, yn, kmin):
    for variant in ("paper", "code"):
        r = run(PF1000.but(V0=V * 1e3, b=b / 100, a=a / 100), *LEE, variant=variant)
        assert r.I_peak / 1e6 == pytest.approx(ipk, rel=0.015)
        assert r.I_pinch / 1e6 == pytest.approx(ipi, rel=0.015)
        assert r.Y_bt == pytest.approx(yn, rel=0.35)


def test_bosch_hale():
    # Bosch & Hale 1992, Table VIII, D(d,n)3He
    assert sigmav_ddn(10.0) == pytest.approx(6.023e-25, rel=2e-3)
    assert sigmav_ddn(1.0) == pytest.approx(9.933e-29, rel=2e-3)
    assert sigma_ddn(100.0) == pytest.approx(1.65e-30, rel=0.02)


def test_step_convergence():
    c, f = run(PF1000, *LEE, n_ax=300, n_rad=400), run(PF1000, *LEE, n_ax=4000, n_rad=6000)
    assert c.I_pinch == pytest.approx(f.I_pinch, rel=0.005)
    assert c.Y_bt == pytest.approx(f.Y_bt, rel=0.03)


def test_circuit_limit():
    """With an immobile sheath the axial phase is a plain RLC discharge."""
    r = run(PF1000.but(P0=1e9), *LEE, t_stop=8e-6)
    assert not r.ok
    L, C, R, V = 33e-9, 1332e-6, 6.3e-3, 27e3
    g, w = R / (2 * L), np.sqrt(1 / (L * C) - (R / (2 * L)) ** 2)
    exact = V / (w * L) * np.exp(-g * r.t) * np.sin(w * r.t)
    assert np.max(np.abs(r.I - exact)) < 2e-3 * exact.max()


def test_axial_degeneracy():
    """fm and fc enter the sheath motion only through fc^2/fm."""
    a = run(PF1000, 0.14, 0.70, 0.35, 0.7)
    b = run(PF1000, 0.14 * (0.75 / 0.70) ** 2, 0.75, 0.35, 0.7)     # same fc^2/fm
    c = run(PF1000, 0.14, 0.75, 0.35, 0.7)                          # different
    assert abs(b.t_radial - a.t_radial) < 0.25 * abs(c.t_radial - a.t_radial)


def test_literature_prior_matches_table():
    import csv
    from pfuq.inference import LIT_PRIOR
    rows = [r for r in csv.DictReader(x for x in open("data/published_factors.csv") if x[0] != "#") if r["used"] == "1"]
    for k, (mean, sd) in LIT_PRIOR.items():
        v = np.array([float(r[k]) for r in rows])
        assert abs(v.mean() - mean) < 0.01 and sd > 0.9 * v.std(ddof=1)
