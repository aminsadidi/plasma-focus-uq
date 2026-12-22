# Model notes

`pfuq/model.py` is an independent implementation of the five-phase Lee model for deuterium, written from the
equations in S. Lee, *J. Fusion Energy* **33**, 319 (2014), [doi:10.1007/s10894-014-9683-8](https://doi.org/10.1007/s10894-014-9683-8).

| Phase | Equations | Unknowns |
|---|---|---|
| Axial (snow-plough) | 1, 2 | z, I, Q |
| Radial inward shock (slug), with finite signal speed | 14, 15, 17, 19, 31–33 | r_s, r_p, z_f, I |
| Reflected shock | 34–37 | r_r, r_p, z_f, I |
| Slow compression (pinch), Joule heating and bremsstrahlung | 38–43, 51, 52 | r_p, z_f, I |
| Expanded column | 54, 55 | z, I |

Neutron yield: beam-target from eq. 50, beam energy 3·V_max; thermonuclear from eq. 49. D(d,n)³He data are from
Bosch & Hale, *Nucl. Fusion* **32**, 611 (1992).

## Choices that differ from, or are not fixed by, the paper

1. The axial phase is integrated in y = z²/2, which removes the singularity at z = 0.
2. Eqs. 17 and 19 (and their later counterparts) are linear in dI/dt and dr_p/dt and are solved together at each step.
3. f_c is used for the axial inductance and f_cr for everything in the radial phases. The paper writes f_c in both.
4. Eq. 43 is given for an atomic gas. For D₂ the ion density is twice N₀ f_mr (a/r_p)².
5. Eq. 51 has no f_mr, although deriving it from eqs. 14 and 15 would give one. The published form is kept, because with
   f_mr included the current at the end of the pinch is 1.02 MA, against about 1.15 MA in the published curve.
6. The 1/z in the definition of e after eq. 54 is taken as 1/2. It affects only the trace after the pinch.
   The 10 µs fits use that part of the trace. Replacing
   1/2 by 0 or 1 moves their median yield between 1.6 and 2.7×10¹⁰, so the conclusion does not depend on it.
7. Line radiation, impurities and self-absorption are not included. Electrode material therefore plays no role here.
8. C_n is fixed by one published *computed* point (13.5 kV, 9.6×10⁹). The other six points of that table are tests.

## Statistical model

I_obs(t) = gain · I_model(t − t_off) + d(t) + e, where d is an Ornstein–Uhlenbeck process (systematic misfit) and e is
independent reading error. Its likelihood is evaluated exactly with a Kalman filter. Sampling: `emcee`, differential-evolution moves.

| Parameter | Prior |
|---|---|
| f_m, f_mr | uniform 0.01–1 |
| f_c, f_cr | uniform 0.3–1 |
| L₀ | 33 ± 3 nH |
| r₀ | 6.15 ± 0.6 mΩ |
| time offset | 0 ± 0.05 µs |
| current gain | 1 ± 0.03 |

The widths of the circuit priors are our judgement, not published uncertainties. The "literature" prior adds
f_m 0.12 ± 0.05, f_c 0.68 ± 0.07, f_mr 0.22 ± 0.13, f_cr 0.66 ± 0.08 (see `data/published_factors.csv`; some rows
there still have to be checked against the full papers).
