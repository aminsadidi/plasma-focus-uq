"""Shots analysed: bank, tube, priors, fitting windows and independent measurements.

prior: (mean, sd) of the circuit nuisances, L0 [nH], r0 [mohm], C0 [uF], z0 [cm], t_off [us].
Where the nominal value and the one adopted in published Lee-model fits differ, the prior covers
both or is centred on the published fit. window: (end of the dip, about 11 % later) [us].
"""
from dataclasses import dataclass, field

from .model import PF1000, TORR, Device


@dataclass(frozen=True)
class Shot:
    dev: Device
    data: str
    window: dict
    prior: dict
    lee: tuple                 # published manual fit (fm, fc, fmr, fcr)
    measured: dict = field(default_factory=dict)


SHOTS = {
    "pf1000": Shot(PF1000, "data/pf1000.csv", {"short": 9.0, "long": 10.0},
                   {"L0": (33.0, 3.0), "r0": (6.15, 0.6), "t_off": (0.0, 0.05)}, (0.13, 0.7, 0.35, 0.65)),
    # nominal L0 7 nH, z0 41 cm; published fit 17.7 nH, 30 cm
    "poseidon": Shot(Device(17.7e-9, 156e-6, 1.7e-3, 0.095, 0.0655, 0.30, 60e3, 3.8 * TORR), "data/poseidon.csv",
                     {"short": 2.89, "long": 3.21},
                     {"L0": (17.7, 2.0), "r0": (1.7, 0.6), "C0": (156.0, 5.0), "z0": (30.0, 3.0), "t_off": (0.0, 0.03)},
                     (0.275, 0.595, 0.45, 0.44), {"Yn": 8e10, "Ip_MA": (0.8, 1.0)}),
    # nominal L0 44.5 nH, C0 15.6 uF, z0 15 cm; published fit 55 nH, 17.2 uF, 13.7 cm, trace shifted by 0.07 us
    "dpf78": Shot(Device(50e-9, 16.4e-6, 3.5e-3, 0.05, 0.025, 0.143, 60e3, 7.6 * TORR), "data/dpf78.csv",
                  {"short": 1.64, "long": 1.82},
                  {"L0": (50.0, 6.0), "r0": (3.5, 1.5), "C0": (16.4, 1.0), "z0": (14.3, 0.8), "t_off": (0.05, 0.04)},
                  (0.06, 0.57, 0.08, 0.51), {"Ip_MA": (0.381 * 0.8, 0.381 * 1.2)}),
}
