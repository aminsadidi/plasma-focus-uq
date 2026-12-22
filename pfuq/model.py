"""Five-phase Lee model of a Mather plasma focus in deuterium (SI units).

Equation numbers refer to S. Lee, J. Fusion Energy 33, 319 (2014),
doi:10.1007/s10894-014-9683-8.  variant="paper" follows the published
equations; variant="code" also applies three undocumented conventions found by comparing
with the output of the original RADPF spreadsheets (docs/model.md).
"""
from dataclasses import dataclass, replace
import math

import numpy as np
from numba import njit

MU0 = 4e-7 * math.pi
KB = 1.380649e-23
TORR = 133.322
M_D = 3.3436e-27          # deuteron mass [kg]
RHO_TORR = 2.33e-4        # D2 fill density used by the RADPF code [kg/m^3/Torr]
KAPPA_CODE = 0.338        # pinch line-density factor found in RADPF output, see docs/model.md
GAMMA = 5.0 / 3.0         # fully ionised deuterium
OK, NO_PINCH = 0, 1


@dataclass(frozen=True)
class Device:
    L0: float   # static inductance [H]
    C0: float   # capacitance [F]
    r0: float   # stray resistance [ohm]
    b: float    # cathode radius [m]
    a: float    # anode radius [m]
    z0: float   # anode length [m]
    V0: float   # charging voltage [V]
    P0: float   # D2 fill pressure [Pa]

    def but(self, **kw):
        return replace(self, **kw)


# Lee et al., Plasma Phys. Control. Fusion 50, 065012 (2008), 27 kV shot
PF1000 = Device(L0=33e-9, C0=1332e-6, r0=6.3e-3, b=0.16, a=0.1155, z0=0.60,
                V0=27e3, P0=3.5 * TORR)


@dataclass
class Result:
    ok: bool
    t: np.ndarray          # [s]
    I: np.ndarray          # total current [A]
    t_radial: float        # end of the axial phase [s]
    t_pinch: float         # start of the slow compression [s]
    t_end: float           # end of the pinch [s]
    I_peak: float
    I_pinch: float         # pinch current used for the yield at t_pinch [A]
    r_min: float
    z_max: float
    n_i: float             # mean ion density at the end of the pinch [m^-3]
    T_pinch: float         # Bennett temperature at t_pinch [K]
    V_max: float
    Y_bt: float            # beam-target yield, needs Cn
    Y_th: float            # thermonuclear yield


@njit(cache=True)
def sigma_ddn(E_keV):
    """D(d,n)3He cross-section [m^2]; E_keV is the LAB energy of the beam.

    Bosch & Hale, Nucl. Fusion 32, 611 (1992), valid 0.5-4900 keV (CM).
    """
    E = 0.5 * E_keV
    if E < 0.5:
        return 0.0
    S = 5.3701e4 + E * (3.3027e2 + E * (-1.2706e-1 + E * (2.9327e-5 - E * 2.5151e-9)))
    return S / (E * math.exp(31.3970 / math.sqrt(E))) * 1e-31


@njit(cache=True)
def sigmav_ddn(T_keV):
    """Maxwellian D(d,n)3He reactivity [m^3/s], Bosch & Hale (1992)."""
    if T_keV < 0.05:
        return 0.0
    T = T_keV
    th = T / (1.0 - (T * 5.85778e-3) / (1.0 + T * (7.68222e-3 + T * (-2.96400e-6))))
    xi = (31.3970 ** 2 / (4.0 * th)) ** (1.0 / 3.0)
    return 5.43360e-12 * th * math.sqrt(xi / (937814.0 * T ** 3)) * math.exp(-3.0 * xi) * 1e-6


@njit(cache=True)
def _core(L0, C0, r0, b, a, z0, V0, P0, fm, fc, fmr, fcr, t_stop, n_ax, n_rad, tt, II,
          code):
    g = GAMMA
    k = MU0 / (2 * math.pi)
    rho = RHO_TORR * P0 / TORR
    N0 = rho / (2 * M_D)              # D2 molecules / m^3
    lnc = math.log(b / a)
    kappa = KAPPA_CODE if code else 1.0
    c = b / a
    out = np.zeros(14)
    nmax = tt.size
    n = 0

    # ---- 1. axial phase (eqs 1-2), integrated in y = z^2/2 so that y'' = A I^2
    A = fc * fc / fm * MU0 * lnc / (4 * math.pi ** 2 * rho * (c * c - 1) * a * a)
    t0 = math.sqrt(L0 * C0)
    dt = t0 / n_ax
    t = dt
    I = V0 / L0 * t
    y = A * (V0 / L0) ** 2 * t ** 4 / 12
    w = A * (V0 / L0) ** 2 * t ** 3 / 3
    Q = 0.5 * I * t
    tt[0] = 0.0; II[0] = 0.0; n = 1
    Ipk = 0.0
    z = math.sqrt(2 * y)
    done = False
    while t < t_stop and n < nmax:
        tt[n] = t; II[n] = I; n += 1
        # RK4
        s0, s1, s2, s3 = y, w, I, Q
        d0 = d1 = d2 = d3 = 0.0
        k0 = k1 = k2 = k3 = 0.0
        yo, zo_, Io, Qo, to = y, z, I, Q, t
        for j in range(4):
            h = 0.0 if j == 0 else (0.5 * dt if j < 3 else dt)
            yy = s0 + h * k0; ww = s1 + h * k1; ii = s2 + h * k2; qq = s3 + h * k3
            zz = math.sqrt(2 * yy)
            k0 = ww
            k1 = A * ii * ii
            k2 = (V0 - qq / C0 - r0 * ii - ii * fc * k * lnc * ww / zz) / (L0 + fc * k * lnc * zz)
            k3 = ii
            q = 1.0 if (j == 0 or j == 3) else 2.0
            d0 += q * k0; d1 += q * k1; d2 += q * k2; d3 += q * k3
        y += dt / 6 * d0; w += dt / 6 * d1; I += dt / 6 * d2; Q += dt / 6 * d3
        t += dt
        z = math.sqrt(2 * y)
        if I > Ipk:
            Ipk = I
        if I <= 0:
            break
        if z >= z0:
            f = (z0 - zo_) / (z - zo_)
            t = to + f * dt; I = Io + f * (I - Io); Q = Qo + f * (Q - Qo)
            z = z0; done = True
            break
    if not done:
        out[0] = NO_PINCH; out[1] = n; out[5] = Ipk
        return out
    vz_end = w / z0
    t_rad = t

    # ---- 2. radial inward shock (eqs 14,15,17,19) with the finite
    #         small-disturbance-speed delay (eqs 31-33)
    La = fc * k * lnc * z0
    vc = math.sqrt(MU0 * (g + 1) / rho) * fcr / math.sqrt(fmr) / (4 * math.pi)
    dt = a / (vc * I / a) / n_rad
    rs = a; rp = a; zf = 1e-5 * a
    hI = np.empty(20 * n_rad); hr = np.empty(20 * n_rad); hv = np.empty(20 * n_rad)
    m = 0
    csf = math.sqrt(2 * g * (g - 1)) / (g + 1)     # SDS / |v_s| from eqs 31-32
    Vmax = 0.0
    vs = vc * I / a
    dIdt = 0.0
    while rs > 0:
        if m >= hI.size or n >= nmax:
            out[0] = NO_PINCH; out[1] = n; out[5] = Ipk
            return out
        hI[m] = I; hr[m] = rp
        j = m - int((rp - rs) / (csf * vs) / dt)
        if j < 0:
            j = 0
        vs = vc * hI[j] / hr[j]
        hv[m] = vs
        vsd = hv[j]
        m += 1
        dzf = 2 / (g + 1) * vs
        x = (rs / rp) ** 2
        lp = math.log(b / rp)
        den = (g - 1) / g + x / g
        Lt = L0 + La + fcr * k * lp * zf
        # eqs 17 and 19 are linear in (dI/dt, drp/dt): solve them together
        p0 = (-2 / (g + 1) * rs / rp * vsd - rp / ((g + 1) * zf) * (1 - x) * dzf) / den
        p1 = -rp / (g * I) * (1 - x) / den
        e0 = V0 - Q / C0 - r0 * I - fcr * k * lp * I * dzf
        e1 = fcr * k * zf / rp * I
        dIdt = (e0 + e1 * p0) / (Lt - e1 * p1)
        drp = p0 + p1 * dIdt
        V = (La + fcr * k * lp * zf) * dIdt + fcr * k * I * (lp * dzf - zf / rp * drp)
        if V > Vmax:
            Vmax = V
        rs -= vs * dt; rp += drp * dt; zf += dzf * dt
        Q += I * dt; I += dIdt * dt; t += dt
        if I > Ipk:
            Ipk = I
        if rp <= 0 or rp >= b or I <= 0:             # no implosion
            out[0] = NO_PINCH; out[1] = n; out[5] = Ipk
            return out
        tt[n] = t; II[n] = I; n += 1

    # ---- 3. reflected shock (eqs 34-37)
    vax = vs
    rr = 0.0
    dzf = 2 / (g + 1) * vax
    while rr < rp:
        if n >= nmax:
            out[0] = NO_PINCH; out[1] = n; out[5] = Ipk
            return out
        x = (rr / rp) ** 2
        lp = math.log(b / rp)
        den = (g - 1) / g + x / g
        Lt = L0 + La + fcr * k * lp * zf
        p0 = -rp / ((g + 1) * zf) * (1 - x) * dzf / den
        p1 = -rp / (g * I) * (1 - x) / den
        e0 = V0 - Q / C0 - r0 * I - fcr * k * lp * I * dzf
        e1 = fcr * k * zf / rp * I
        dIdt = (e0 + e1 * p0) / (Lt - e1 * p1)
        drp = p0 + p1 * dIdt
        V = (La + fcr * k * lp * zf) * dIdt + fcr * k * I * (lp * dzf - zf / rp * drp)
        if V > Vmax:
            Vmax = V
        rr += 0.3 * vax * dt; rp += drp * dt; zf += dzf * dt
        Q += I * dt; I += dIdt * dt; t += dt
        if rp <= 0 or rp >= b or I <= 0:             # no implosion
            out[0] = NO_PINCH; out[1] = n; out[5] = Ipk
            return out
        tt[n] = t; II[n] = I; n += 1
    if Vmax <= 0:
        out[0] = NO_PINCH; out[1] = n; out[5] = Ipk
        return out
    t_pin = t
    fp = fcr * fcr / fc if code else fcr
    Ip = fp * I

    # ---- 4. slow compression (eqs 38-43, 51, 52); D: Z = 1, line term nil
    line = 4 * kappa * N0 * fmr * a * a                    # 2 (atoms) x 2 (ions+electrons)
    TB = MU0 * Ip * Ip / (8 * math.pi ** 2 * KB * line)
    sds = math.sqrt((1.0 if code else g) * 2 * KB * TB / M_D)
    tp = rp / sds
    Yth = 0.0
    tpe = 0.0
    dtp = min(dt, tp / 200)
    while tpe < tp:
        if n >= nmax:
            break
        If = fp * I
        T = MU0 * If * If / (8 * math.pi ** 2 * KB * line)
        ni = 2 * kappa * N0 * fmr * (a / rp) ** 2
        vol = math.pi * rp * rp * zf
        R = 1290 * zf / (math.pi * rp * rp * T ** 1.5)
        dQ = R * If * If - 1.6e-40 * ni * ni * vol * math.sqrt(T)
        dzf = math.sqrt(MU0 / (4 * math.pi ** 2 * (g + 1) * rho)) * If / rp   # NOTE no fmr
        lp = math.log(b / rp)
        den = (g - 1) / g
        Lt = L0 + La + fcr * k * lp * zf
        p0 = (-rp / ((g + 1) * zf) * dzf
              + 4 * math.pi * (g - 1) / (MU0 * g * zf) * rp / (If * If) * dQ) / den
        p1 = -rp / (g * I) / den
        e0 = V0 - Q / C0 - I * (R * fcr + r0) - fcr * k * lp * I * dzf
        e1 = fcr * k * zf / rp * I
        dIdt = (e0 + e1 * p0) / (Lt - e1 * p1)
        drp = p0 + p1 * dIdt
        V = (La + fcr * k * lp * zf) * dIdt + fcr * k * I * (lp * dzf - zf / rp * drp) + R * If
        if V > Vmax:
            Vmax = V
        Yth += 0.5 * ni * ni * vol * sigmav_ddn(KB * T / 1.602177e-16) * dtp
        rp += drp * dtp; zf += dzf * dtp
        Q += I * dtp; I += dIdt * dtp; t += dtp; tpe += dtp
        if rp >= b:                                 # column flies apart
            rp = 0.999 * b
            break
        if rp <= 0.01 * a:                          # radiative-collapse cut-off
            rp = 0.01 * a
            break
        if I <= 0:
            break
        tt[n] = t; II[n] = I; n += 1
    ni = 2 * kappa * N0 * fmr * (a / rp) ** 2
    # eq 50 without Cn
    Ybt = ni * Ip * Ip * zf * zf * math.log(b / rp) * sigma_ddn(3e-3 * Vmax) / math.sqrt(Vmax)
    out[0] = OK
    out[2] = t_rad; out[3] = t_pin; out[4] = t; out[5] = Ipk; out[6] = Ip
    out[7] = rp; out[8] = zf; out[9] = ni; out[10] = TB; out[11] = Vmax
    out[12] = Ybt; out[13] = Yth

    # ---- 5. expanded column (eqs 54-55), only to continue the trace
    lb = k * fc * z0
    ze = 1 + zf / z0; ve = vz_end / z0
    h2 = c * c / (c * c - 1)
    e1_ = (lnc + 0.25) / lnc
    dt5 = t0 / n_ax
    al2 = A / (z0 * z0)
    while t < t_stop and n < nmax:
        ee = (lnc + 0.5) / lnc                      # NOTE see docs/model.md
        dI = (V0 - Q / C0 - r0 * I - lb * lnc * ee * I * ve) / (L0 + lb * lnc * (1 + (ze - 1) * ee))
        acc = (al2 * I * I * e1_ - h2 * ve * ve) / (1 + h2 * (ze - 1))
        ve += acc * dt5; ze += ve * dt5
        Q += I * dt5; I += dI * dt5; t += dt5
        tt[n] = t; II[n] = I; n += 1
    out[1] = n
    return out


# Calibration constant of eq 50 for each variant ("paper", "code"), fixed by ONE
# output of the original code: PF1000 at 27 kV, Yn = 9.296e10 (tests/test_model.py).
CN = {"paper": 7.94e7, "code": 3.144e8}


def run(dev, fm, fc, fmr, fcr, t_stop=12e-6, n_ax=1000, n_rad=1500, variant="paper"):
    size = int(2 * t_stop / math.sqrt(dev.L0 * dev.C0) * n_ax) + 60 * n_rad
    tt = np.empty(size); II = np.empty(size)
    o = _core(dev.L0, dev.C0, dev.r0, dev.b, dev.a, dev.z0, dev.V0, dev.P0,
              fm, fc, fmr, fcr, t_stop, n_ax, n_rad, tt, II, variant == "code")
    n = int(o[1])
    return Result(o[0] == OK, tt[:n].copy(), II[:n].copy(), *o[2:12],
                  Y_bt=CN[variant] * o[12], Y_th=o[13])
