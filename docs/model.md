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
5. Eq. 51 has no f_mr, although deriving it from eqs. 14 and 15 would give one. The published form is kept, because
   it reproduces the pinch length and the current at the end of the pinch given by the original code.
6. The 1/z in the definition of e after eq. 54 is taken as 1/2. It affects only the trace after the pinch.
   The fits to the longer window use that part of the trace. Replacing
   1/2 by 0 or 1 keeps the median yields of those fits within 1.7–3.2×10¹⁰ (PF1000), 3.8–6.1×10¹⁰ (Poseidon) and
   1.5–1.8×10⁹ (DPF78), so the conclusions do not depend on it.
7. Line radiation, impurities and self-absorption are not included. Electrode material therefore plays no role here.
8. C_n is fixed by one *computed* output of the original code (PF1000, 27 kV, 9.296×10¹⁰). Everything else is a test.
9. The D₂ fill density is 2.33×10⁻⁴ kg/m³ per Torr, the value that reproduces the timing of the original code.

## Two variants

The original RADPF spreadsheets are public (https://www.plasmafocus.net/IPFS/machines/machines.htm). Comparing with their
output for PF1000, PF400, DPF78 and Poseidon showed that the published equations alone give a different pinch current
(+7 % for PF1000 and DPF78, +35 % for Poseidon). Three conventions remove most of the difference. They were **inferred from
the numbers**, not read from the program's source:

- the current in the pinch is f_cr²/f_c · I instead of f_cr · I;
- the line density in the pinch is multiplied by 0.338;
- the small-disturbance speed that sets the pinch duration has no factor γ.

`variant="paper"` uses the published equations, `variant="code"` adds the three conventions. With "code", the largest
differences from the spreadsheets are: peak current 0.5 %, pinch current 1 %, timing 2.5 %, voltage 6 %, pinch radius
17 %, yield 20 % (limits enforced in `tests/test_model.py`). All fits are done with both variants.
A fifth spreadsheet (UNU/ICTP PFF, 13.5 kV, 3 Torr D₂) was opened only after the conventions and C_n had been fixed. It is a
blind check: peak and pinch current agree within 0.2 %, timing within 0.1 %, voltage within 1.5 %, yield within 16 %.
In the results "I_sheath" is always f_cr · I at the start of the pinch, the quantity a magnetic probe would measure.

## Statistical model

I_obs(t) = gain · I_model(t − t_off) + d(t) + e, where d is an Ornstein–Uhlenbeck process (systematic misfit) and e is
independent reading error. Its likelihood is evaluated exactly with a Kalman filter. Sampling: `emcee`, differential-evolution moves (not the snooker move, which in
emcee 3.1.6 does not preserve the target distribution; see `tests/test_sampler.py`), in the
coordinates ln(f_c²/f_m), ln f_c, ln f_mr, ln(f_cr²/f_mr) with the Jacobian included. During the first 80 % of the burn-in a walker whose
median log-density is more than 20 below that of the ensemble is restarted from a healthy one; the run fails if any such
walker remains in the kept part. Tests cover this, the moves, the Jacobian against finite differences, and recovery of the prior when the likelihood is flat.

| Parameter | Prior |
|---|---|
| f_m, f_mr | uniform 0.01–1 |
| f_c, f_cr | uniform 0.3–1 |
| current gain | 1 ± 0.03 |

| Circuit prior | PF1000 | Poseidon | DPF78 |
|---|---|---|---|
| L₀ (nH) | 33 ± 3 | 17.7 ± 2 | 50 ± 6 |
| r₀ (mΩ) | 6.15 ± 0.6 | 1.7 ± 0.6 | 3.5 ± 1.5 |
| C₀ (µF) | fixed, 1332 | 156 ± 5 | 16.4 ± 1 |
| z₀ (cm) | fixed, 60 | 30 ± 3 | 14.3 ± 0.8 |
| time offset (µs) | 0 ± 0.05 | 0 ± 0.03 | 0.05 ± 0.04 |

For Poseidon the nominal values (7 nH, 41 cm) are far from the published fit; the prior is centred on the fit, so it is
not independent of earlier work on the same trace. For DPF78 the prior covers both the nominal and the fitted values.
Half of the walkers start at a high-current solution and half at a low-current one, and one move type lets them jump between
the two. `scripts/window.py` repeats the fit from each start separately.

The widths of the circuit priors are our judgement, not published uncertainties; `scripts/sensitivity.py` doubles and halves
them. The "literature" prior adds f_m 0.085 ± 0.045, f_c 0.70 ± 0.07, f_mr 0.165 ± 0.07, f_cr 0.715 ± 0.08. It comes from
nine published manual fits of other devices (`data/published_factors.csv`); the three devices analysed here are excluded.
Most of these fits keep f_c at 0.7 by habit, so the prior describes common practice, not nine independent measurements.

## Numerical accuracy

The fits use 300 axial and 400 radial steps per characteristic time. Against a grid ten times finer, for 720 posterior draws
over all devices, windows and variants, the trace differs by less than 0.1 % of the peak current, the sheath current by about 0.1 %, and the
yield by 2 % (3 % at most). This is far below the statistical intervals.
