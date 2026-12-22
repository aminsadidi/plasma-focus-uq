import numpy as np
import pytest

from pfuq import PF1000, run
from pfuq.model import sigma_ddn, sigmav_ddn

LEE = (0.14, 0.7, 0.35, 0.7)
# Lee & Saw 2008, Table 1: V0 [kV], b, a [cm], Ipeak, Ipinch [MA], Yn, kmin
TABLE = [(13.5, 8.00, 5.78, 0.924, 0.507, 9.6e9, 0.17), (18, 10.67, 7.70, 1.231, 0.636, 2.9e10, 0.18),
         (23, 13.63, 9.84, 1.574, 0.766, 6.8e10, 0.19), (27, 16.0, 11.6, 1.847, 0.862, 1.2e11, 0.19),
         (30, 17.77, 12.8, 2.049, 0.929, 1.6e11, 0.20), (35, 20.74, 15.0, 2.399, 1.037, 2.7e11, 0.20),
         (40, 23.70, 17.1, 2.736, 1.137, 4.1e11, 0.21)]


@pytest.mark.parametrize("V,b,a,ipk,ipi,yn,kmin", TABLE)
def test_published_table(V, b, a, ipk, ipi, yn, kmin):
    r = run(PF1000.but(V0=V * 1e3, b=b / 100, a=a / 100), *LEE)
    assert r.ok
    assert r.I_peak / 1e6 == pytest.approx(ipk, rel=0.015)
    assert r.I_pinch / 1e6 == pytest.approx(ipi, rel=0.015)
    assert r.Y_bt == pytest.approx(yn, rel=0.12)
    assert r.r_min / (a / 100) == pytest.approx(kmin, abs=0.012)


def test_published_radial_phase_times():
    # Lee 2014, Fig. 6: radial phase 7.42-9.07 us
    r = run(PF1000.but(r0=6e-3), *LEE)
    assert r.t_radial * 1e6 == pytest.approx(7.42, abs=0.05)
    assert r.t_end * 1e6 == pytest.approx(9.07, abs=0.05)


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
