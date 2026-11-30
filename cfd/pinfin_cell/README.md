# 2D CFD check of the pin-fin heat transfer correlation

`run_case.py` builds and runs an OpenFOAM case (gmsh mesh, `simpleFoam` laminar flow, then `scalarTransportFoam`
for temperature on the frozen flow) of a 2D slice through the model's pin-fin cold plate: 16 staggered rows of
0.605 mm pins at a pitch of 2D, water at 25 °C (Pr 6.13), pins held at a fixed temperature. The heat transfer
coefficient comes from the bulk temperature rise over the bank and the log-mean temperature difference. It is
compared with the Zukauskas tube-bank correlation that `PinFinColdPlate` uses.

![Nu vs Re](../../results/cfd_pinfin_nusselt.png)

| Re (D, max velocity) | Wall cell | Cells | Nu CFD | Nu Zukauskas | CFD / correlation | dp per row |
|---|---|---|---|---|---|---|
| 300 | D/45 | 34 k | 16.8 | 19.6 | 0.86 | 49 Pa |
| 300 | D/90 | 84 k | 16.0 | 19.6 | 0.82 | 49 Pa |
| 300 | D/180 | 210 k | 15.5 | 19.6 | 0.79 | 49 Pa |
| 100 | D/180 | 210 k | 10.6 | 12.6 | 0.84 | 8 Pa |

What it shows:

1. **The correlation is about 20 % higher than the 2D CFD at the lab test point** (Re 301, water at 3 L/min; the loop
   itself runs the plates at Re ≈ 84 in PG25), and the gap does not close
   with mesh refinement (Nu falls about 4 % per halving of the wall cell, so the converged 2D value is likely a
   little below 15.5). Part of the gap is expected: Zukauskas is fitted to real, 3D, partly unsteady tube banks
   whose wakes mix more than a steady 2D slice allows.
2. **The flow dependence is close.** Between Re 100 and 300 the CFD gives Nu ~ Re^0.34, the correlation Re^0.40. The
   model's plate is calibrated to the published plate resistance, so the absolute level is set by that measurement;
   what the correlation carries is how the resistance changes with flow, and that is within about 15 % in exponent.
3. **Pressure drop, an independent check.** The pin diameter was fitted to the thermal data only. The CFD gives
   49 Pa per row at the design flow, mesh-independent; a 75 mm plate has about 62 rows at this pitch, so about
   3.0 kPa against the published 4.15 kPa. A 2D slice leaves out friction on the plate's base and lid, so it should
   come out lower; the order of magnitude supports the fitted geometry.

Limits: 2D (no pin-height, end-wall or fin-efficiency effects), constant properties, steady flow between symmetry
planes. At Re 600 the steady solve does not converge on the fine mesh (the pin wakes shed vortices), so that point
is not reported; it would need a transient (`pimpleFoam`) run, and a 3D conjugate case would be the next step.

Run: `python cfd/pinfin_cell/run_case.py` (OpenFOAM v1912 or newer and `pip install gmsh`; about 40 minutes on two
cores; finished cases are reused, `--rerun` starts again). Case directories are not committed.
