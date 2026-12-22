# Data sources

| File | Content | Source | Used for |
|---|---|---|---|
| `pf1000.csv` | total current, 27 kV, 3.5 Torr D₂ | Gribkov et al., *J. Phys. D* **40**, 3592 (2007), values from the archive | fit |
| `poseidon.csv` | total current, 60 kV, 3.8 Torr D₂ | Herold, in *Laser and Plasma Technology* (1990), values from the archive | fit |
| `dpf78.csv` | total current, 60 kV, 7.6 Torr D₂ | H. Schmidt, private communication to S. Lee; Lee et al., *APL* **92**, 111501 (2008), values from the archive | fit |
| `dpf78_plasma_current.csv` | sheath current from magnetic probes, same shot | as above | independent test only |
| `pf1000_27kV_3p5Torr.csv` | our own digitisation of two published figures of the PF1000 trace | see header | check of the archive values |
| `published_factors.csv` | published manual fits, each read in the cited source | see column `source` | literature prior (rows with `used` = 1) |

"Archive": spreadsheets of the Institute for Plasma Focus Studies,
<https://www.plasmafocus.net/IPFS/machines/machines.htm>, accessed December 2026. The spreadsheets themselves are not
redistributed here. Rows before the start of the current (t < 4 ns) or with a repeated time were dropped; nothing was smoothed.

Measured values quoted from the same archive: Poseidon yield 8×10¹⁰ and pinch current 0.8–1 MA (Herold 1990, not checked
in the original book); DPF78 pinch current 381 kA (APL 92, 111501, full text). PF1000 yields: Scholz et al., *Nukleonika*
**57**, 183 (2012), full text.
