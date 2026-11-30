# coldplate-loop

Steady-state model of a direct-to-chip (cold-plate) liquid-cooling loop for an AI data-centre hall:
N GPU racks → manifolds → CDU (pump + liquid-to-liquid heat exchanger) → facility water.

**Status:** Steps 2 (hydraulics), 3 (steady thermal), 4 (comparison with published CDU and rack data), 5 (studies), 6a (transients, with optional GPU throttling) and 6b (bilinear and neural-ODE reduced-order models) done, plus a correlation-based cold-plate model. The scope of the brief is complete. Open gaps are listed under *Validation against published data*.
**Report:** [docs/report.pdf](docs/report.pdf) is an eight-page summary of methods, calibration, results and limits (LaTeX source alongside).

**Two configurations.** The default `LoopConfig` / `ThermalConfig` use ASSUMED generic component data (results below, first sections).
`datasheet_configs()` replaces the CDU, the rack and the cold-plate resistance with published data where it exists (see *Validation against published data*);
everything else stays assumed and is labelled. Nothing here is a claim about a specific product beyond the cited numbers.

## What it does now

- Pipe losses: Darcy-Weisbach with Colebrook-White friction factor (laminar 64/Re below Re 2300, linear blend to turbulent at 4000 so dp(Q) stays continuous).
- Fittings: dp = K·ρV|V|/2.
- Cold plates, quick disconnects, CDU heat exchanger: power-law dp-flow curves, dp = a·|Q|ⁿ, fitted from published points or built from one rated point plus an exponent.
- Balancing valves from Kv.
- Centrifugal pump: quadratic curve with affinity-law speed scaling.
- Network solver: nodal pressures + edge flows, solved simultaneously (mass balance at nodes, dp-flow relation on edges), with closed-branch support.
- Loop builder: direct-return or reverse-return headers, per-rack branches, blocked-branch case.
- Pump-curve ∩ system-curve operating point and rack flow split.
- Reduced-order model (`rom.py`): bilinear time-delay model identified from simulated data, validated on held-out cases; see *Reduced-order model*.
- Transient (`transient.py`): lumped-capacitance ODE model on the same topology, quasi-steady hydraulics, three pump controllers; see *Transients*.
- Thermal (`thermal.py`): rack coolant ΔT = P/(ṁ·cp); adiabatic mixing at the return header; CDU heat exchanger by effectiveness-NTU (counterflow) with pump shaft heat added to the fluid; cold-plate resistance R = R_cond + R_conv,ref·(q/q_ref)^-0.8; chip temperature per rack; fluid properties re-evaluated at the mean loop temperature (hydraulics ⇄ thermal fixed-point iteration, converges in 2–3 passes).

## Run

```bash
pip install -e ".[dev]"            # model, tests and lint; add ",neural" (".[dev,neural]") for the neural-ODE ROM (PyTorch)
pytest                             # 77 fast tests: hand-calc, energy balances, published-data checks, cold plates, transients, input checks (~20 s)
pytest -m slow                     # 27 slow tests: studies, Monte Carlo, ROMs, estimator, MPC (~3 min)
pytest -m ""                       # all 104 tests (GitHub Actions runs the fast ones on every push, all of them weekly)
ruff check .                       # lint (rules in pyproject.toml); `pre-commit install` runs it on every commit
make results                       # rerun every script below except run_rom_neural (long); results/PROVENANCE.txt records the commit behind each one
python scripts/run_hydraulics.py   # operating points, writes results/*.png
python scripts/run_pump_speeds.py  # calibrated pump at several speeds vs system curve
python scripts/run_flow_temperature.py  # control fixed point: Lenovo flow demand vs loop response
python scripts/run_operating_map.py      # load x facility temperature map of limits (~4 min)
python scripts/run_facility_flow.py      # allowed facility temperature vs facility flow (~2 min)
python scripts/run_climate_energy.py     # Hrazdan: dry-cooler hours, plant electricity and water
python scripts/run_climate_flow.py       # Hrazdan: yearly electricity vs facility water flow (~3 min)
python cfd/pinfin_cell/run_case.py       # OpenFOAM 2D check of the pin-fin correlation (needs OpenFOAM + gmsh)
python scripts/run_thermal.py      # temperatures and CDU duty (assumed-data case)
python scripts/run_validation.py   # datasheet-calibrated case, prints the comparison
python scripts/run_studies.py      # load, facility water temperature, pump and branch failure studies
python scripts/run_transient.py    # load step, blocked rack, pump trip, facility-water step (time domain)
python scripts/run_rom.py          # identify and validate the bilinear reduced-order model
python scripts/run_rom_neural.py   # train the neural-ODE ROM and compare (needs the neural extra, ~2 min)
python scripts/run_estimator.py    # Kalman filter on the bilinear ROM
python scripts/run_mpc.py          # MPC on the ROM with the filter as observer, full model as plant
python scripts/run_uncertainty.py  # Monte Carlo over assumed parameters (~12 min)
```

## Baseline results (10 racks, PG25 at 35 °C, ASSUMED data)

| Case | Total flow [L/min] | Pump rise [kPa] | Rack flow min–max [L/min] |
|---|---|---|---|
| Direct return | 1787 | 197 | 177.3 – 181.9 |
| Reverse return | 1788 | 197 | 178.2 – 179.8 |
| Direct, rack 4 blocked | 1729 | 208 | 190.9 – 195.0 (other racks) |

![pump and system curve](results/pump_system_curve.png)
![rack flow split](results/rack_flow_split.png)

The figures above use the first, ASSUMED pump curve at full speed. With the published-data configuration
(XDU1350 curve through its two rating points, Lenovo rack curve, PG25 at 41 C), the controller runs the pump
at 41 % to deliver the 819 L/min Lenovo asks for at the 33.0 C baseline supply; by the affinity laws that is
about 0.41³ ≈ 7 % of full-speed hydraulic power:

| Pump speed | Total flow [L/min] | Pump rise [kPa] | Per rack [L/min] |
|---|---|---|---|
| 41 % (controlled baseline) | 816 | 30 | 81.6 |
| 60 % | 1210 | 64 | 121.0 |
| 80 % | 1629 | 112 | 162.9 |
| 100 % | 2051 | 173 | 205.1 |

![pump speeds vs system curve](results/pump_speeds_vs_system_curve.png)

The pump controller's fixed point drawn the same way: the flow Lenovo asks for at each supply temperature
(demand) against the supply the loop produces when that flow is pumped (response). The crossing is the
operating point. At 278.955 kW/rack the curves cross three times (36.2, 41.0 and 46.2 C); the solver returns
the lowest (issue #25).

![flow vs supply temperature](results/flow_vs_supply_temperature.png)

Reading: with the rack branch (~77 kPa at 150 L/min) dominating the pressure budget, the header only adds a few
kPa of imbalance, so direct return spreads flow by ~2.5 % and reverse return by ~0.9 %. Blocking one rack drops the total flow
(pump moves up its curve) while the surviving racks each gain 7.2–7.6 %.
This ordering is the model's output under these assumptions; the magnitudes depend on the assumed header diameter and rack-branch resistance.

## Thermal results (100 kW per rack, facility water 30 °C at 1800 L/min, ASSUMED CDU UA = 170 kW/K)

| Case | TCS supply [°C] | TCS return [°C] | Facility out [°C] | HX ε | CDU duty [kW] | Max chip [°C] |
|---|---|---|---|---|---|---|
| Direct return | 35.8 | 44.1 | 38.1 | 0.595 | 1010 (incl. 9.8 pump) | 79.7 |
| Reverse return | 35.8 | 44.1 | 38.1 | 0.595 | 1010 | 79.6 |
| Direct, rack 4 blocked | 35.1 | 42.9 | 37.3 | 0.609 | 910 | 77.3 (rack 4: **no flow, unprotected**) |

Rack ΔT is 8.2–8.4 K. The blocked-rack row looks better only because the blocked rack's 100 kW is no longer in the loop; that rack is
flagged as having no cooling, and the model makes no claim about how fast it overheats (that needs the transient step).

![chip temperatures](results/rack_temperatures.png)

## Validation

**Hand calculation, one rack branch at 150 L/min** (`tests/test_hydraulics.py`, independent arithmetic using Swamee-Jain instead of Colebrook):

| Element | dp [Pa] |
|---|---|
| Hoses, 3 m × 38.1 mm, f = 0.0205, V = 2.19 m/s, Re = 54 900 | 3 930 |
| Hose fittings, K = 4 | 9 737 |
| Rack manifold, K = 2 | 4 868 |
| Quick-disconnect pair (20 kPa at 150 L/min, n = 2) | 20 000 |
| 36 cold plates in parallel, 4.17 L/min each (35 kPa at 4 L/min, n = 1.8) | 37 669 |
| Balancing valve, Kv = 120 | 570 |
| **Total** | **76 773** |

Package result agrees to within 0.2 %. The remaining difference is Swamee-Jain vs Colebrook in the hose friction term (~0.5 % of that term).

Thermal checks: rack ΔT against P/(ρQ·cp); loop energy balance closes (CDU duty = IT load + pump heat, same on TCS side, ε-NTU side and facility side);
ε-NTU limits (Cr→0, Cr=1, NTU→∞) and ε-NTU duty = UA·LMTD; chip temperature against hand formula; blocked-rack handling.

Other tests: Hagen-Poiseuille laminar limit, Moody smooth-pipe check, Colebrook vs Haaland, mass conservation, pump curve satisfied at operating point,
affinity laws, reverse-return symmetry, direct-return flow ordering, blocked-branch redistribution, system curve passing through the operating point.

## Validation against published data

Sources and quoted numbers are in `src/coldplate_loop/published.py`. "Calibrated" means the model was fitted to that number, so agreement proves nothing;
"check" means the model was compared with a number it was not fitted to. The calibrated configuration is `datasheet_configs()`; the pump speed is set by `control.py`.

| Item | Published | Model | Status |
|---|---|---|---|
| Vertiv XDU1350 external dp, nominal | 244 kPa at 1200 L/min (2 pumps) | 244 kPa | calibrated |
| Vertiv XDU1350 external dp, maximum | 198 kPa at 1800 L/min (3 pumps) | 198 kPa | calibrated |
| XDU1350 heat exchanger, nominal | 1368 kW at 4 K approach, 32 °C facility water | UA = 342 kW/K (balanced counterflow: approach = Q/UA) | calibrated |
| XDU1350 heat exchanger, maximum | 2912 kW at 8 K approach | implies UA = 364 kW/K, 6 % above nominal | check (assumes primary flow ≈ secondary flow, unpublished) |
| Rack dp vs flow, Lenovo GB300 NVL72 Table 27 | 5 points: 59 L/min at 2.3 psi up to 177 L/min at 18.4 psi | power law, exponent 1.90, every point within 1.4 % | calibrated |
| Lenovo table, internal consistency | required flow at 25, 30, 35, 40, 45 °C supply | all five rows imply the same return temperature, 54.6–55.0 °C, for 121.5 kW (90 % of 135 kW) in water | check: supports the approximate 90 % liquid fraction |
| XDU1350 against the Lenovo requirement | CDU data and rack data come from different documents | 10 racks need 30 % pump speed at 25 °C supply up to 87 % at 45 °C; never above 100 % | check |
| Controlled baseline, return temperature | none for GB300 | 55.2 °C | consistent with the table-implied ~55 °C |
| CDU duty vs rated point | 1368 kW at 4 K approach (a selection point, not a limit) | 1216 kW (10 racks plus 1.0 kW pump heat) | check: below rated point |
| Pump heat | max 13.7 kW electrical (2 pumps, max flow) | 1.0 kW at 41 % speed (all electrical input assumed to reach the coolant) | upper bound |
| Cold-plate chip-to-coolant R | 7.6 (Cu) to 10.4 (CuW) K/kW, 1 kW chip, ~3 L/min, TIM included (lab plates) | used as bounds | input, not a check |

Controlled baseline (10 racks, 121.5 kW liquid each, 32 °C facility water): the pump runs at 41 % speed, 819 L/min total (81.9 per rack), rack dp 29.5 kPa, TCS supply 33.0 °C, return 55.2 °C, rack ΔT 22 K, CDU duty 1216 kW.

![CDU curve](results/cdu_curve_vs_datasheet.png)
![rack curve](results/rack_curve_vs_lenovo.png)

Each rack is treated as one lumped hydraulic element, Δp = a·Q^1.90, fitted to Lenovo's rack-level data: nothing
inside the rack (trays, manifolds, cold plates) is resolved. This is the liquid-side counterpart of the rack-level
black box model (RBBM) used in air-side data-centre CFD, which Gong et al. compare with server-level black box
(SBBM) and server-level porous-medium (SPMM) rack models against measurements (*Energy and Buildings* 359,
117302, 2026, doi:10.1016/j.enbuild.2026.117302). A server-level (tray-level) model would need tray dp-flow
curves, which Lenovo does not publish.

### Open gaps (what this does NOT validate)

1. **Rack figures come from one document, for the GB300.** The coolant behind Lenovo's table is not stated (water recommended, PG25 allowed); the model uses PG25 properties but applies the curve without viscosity correction.
   The "90 % to liquid" fraction is approximate. Hoses and quick disconnects between the header and the rack are not modelled, and the table does not say where its pressure drop is measured.
2. **Primary (facility) flow of the XDU1350 is not published.** 1200 L/min is assumed. It matters: the facility-temperature result moves by about 3 K with it (see Studies).
3. **Heat-exchanger UA is held constant with flow**, but the flow now ranges from about half to 1.5 times nominal. A sensitivity (UA ∝ flow^0.4) is in the Studies; the exponent is assumed.
4. **Cold plates.** R is published only near 3 L/min for one 1 kW chip class on lab plates. The model flows are 0.8 to 2.5 L/min per plate (below the 1.7–3.8 L/min tested range), the flow exponent (−0.8) and the 72 equal plates per rack are my assumptions,
   so the chip temperatures (80.8 °C with Cu, 91.1 °C with CuW at baseline) are extrapolated estimates. No chip limit is applied anywhere. The published cold-plate dp is not used (the whole-rack curve replaces it).
5. **Pump speed control.** The XDU1350 curve is one quadratic through two points at different pump counts, scaled by the affinity laws to part speed; the datasheet has no part-speed data. The control law itself (flow follows Lenovo's requirement at the current supply temperature) is my assumption of how a CDU is operated.
6. **Quick disconnects.** CPC UQD04 lists Cv ≈ 1.32 but is a small coupling with no readable dp curve and no stated fluid; not used.
7. **History.** An earlier revision of this repo had no published rack dp and, to hold 120 L/min per rack on the XDU1350 curve, carried about 216 kPa of unsourced rack resistance. The Lenovo table (about 59 kPa at 119 L/min) shows that was an artefact; it was removed.

## Cold-plate model (correlation-based, not CFD)

`coldplate.py` is a parallel-microchannel copper plate built from textbook laminar-duct correlations: Shah–London friction factor and Nusselt number for a rectangular duct (uniform-flux boundary condition), channel-wall fin efficiency, base conduction, the published TIM resistance, and assumed inlet/outlet losses (K = 1.5). The two geometric unknowns (channel width = fin thickness, channel height) are calibrated so that in water at the article's 3 L/min the plate reproduces the published 7.6 K/kW and 4.15 kPa exactly (result: 122 channels of 0.31 × 3.04 mm, Re = 275). Only that point is data; the flow dependence is what the correlations say. Entrance effects are neglected (conservative for heat transfer, optimistic for dp). This is **not CFD**: it cannot see maldistribution, pin-fin wakes or hot spots, and a conjugate-heat-transfer CFD of one channel is the right next step.

What it changed in the loop model (`datasheet_configs(plate_source="channel")`):

1. **Laminar flow means the plate-to-outlet resistance does not fall with flow.** Nu is constant in fully developed laminar flow, so h and R_conv are flow-independent (fitted exponent 0.00 over 0.5–3 L/min). My earlier R ∝ q^−0.8 was a turbulent-pipe (Dittus–Boelter) scaling and does not apply at Re ≈ 70–275. The flow dependence of chip temperature comes only through the coolant temperature rise, which the loop model already carries.
2. **The published R is inlet-referenced.** The 7.6 K/kW includes the caloric term 1/(2ṁcp) = 2.4 K/kW at 3 L/min; the loop model references chips to the rack *outlet*, so the right value there is 5.2 K/kW. The earlier configuration double-counted this.
3. **PG25 instead of water** raises R_out by 11 % (lower conductivity) and dp by 33 % (higher viscosity) at the same flow. Plate dp scales ∝ q (laminar), not q^1.8.

Effect on the baseline (10 racks, 121.5 kW, 32 °C facility water; loop temperatures unchanged, rack outlet 55.3 °C):

| Plate description | Hottest chip estimate |
|---|---|
| Published R used as outlet-referenced with q^−0.8 scaling (`plate_source="literature"`, pessimistic) | 80.8 °C (Cu) to 91.1 °C (CuW) |
| Pin-fin plate, Žukauskas crossflow correlation, calibrated to the same point, in PG25 (`plate_source="pinfin"`; h ∝ Re^0.4, resistance exponent ≈ −0.3; CuW fitted as a conductivity of 139 W/m·K) | 66.8 °C (Cu) to 72.1 °C (CuW) |
| Laminar microchannel plate calibrated to the same point, in PG25 (`plate_source="channel"`) | 65.0 °C (Cu) to 70.9 °C (CuW) |

The pin-fin description is the closest to the actual plates and lands between the other two; all three are kept and labelled.

## Studies (step 5)

Published-data loop: 10 racks, XDU1350 pump curve, Lenovo GB300 NVL72 rack curve, 121.5 kW liquid per rack, reverse return, 32 °C facility water unless varied. The pump speed holds the rack flow Lenovo requires at the current TCS supply temperature.
Limits are the sourced ones only: TCS supply ≤ 45 °C (Lenovo), pump speed ≤ 100 %, CDU duty ≤ 2912 kW (XDU1350 published maximum). The 1368 kW figure is the rated point at a 4 K approach, not a limit: in the UA model the capacity at a given approach does not depend on the temperature level, so what limits capacity at warm facility water is the 45 °C supply limit. Chip temperatures are reported as extrapolated estimates (Cu to CuW lab-plate bounds); no chip limit is applied.
Raw data in `results/study_*.csv`; `python scripts/run_studies.py` regenerates everything (a few minutes).

### 1. Liquid load sweep

| Liquid load per rack [kW] | Rack ΔT [K] | TCS return [°C] | Chip estimate, Cu to CuW plate [°C] | CDU duty [kW] | Pump speed |
|---|---|---|---|---|---|
| 40 | 7.6 | 39.8 | 48.5 to 52.0 | 401 | 40 % |
| 80 | 14.9 | 47.5 | 64.6 to 71.5 | 801 | 40 % |
| 120 | 22.0 | 55.0 | 80.3 to 90.4 | 1201 | 41 % |
| 140 | 25.4 | 58.6 | 87.9 to 99.7 | 1401 | 41 % |

The requirement is defined at full load, so at part load the flow is more than needed and the return temperature simply scales with load. Duty passes the 1368 kW rated point at about 136.7 kW per rack; that is a reference, not a limit.

CDU capacity derived from the model (`studies.cdu_capacity_kW`: rack power raised until the 45 °C supply limit or the 2912 kW maximum binds):

| Facility water [°C] | 30 | 32 | 34 | 36 | 38 | 40 |
|---|---|---|---|---|---|---|
| Capacity [kW] | 2911 | 2909 | 2252 | 1763 | 1367 | 972 |

Up to 32 °C the published maximum binds; above it the supply limit does. At 38.8 °C the capacity equals the 1216 kW design load, which is the facility-water limit below.

![load sweep](results/study_load.png)

### 2. How warm can the facility water run

| Facility water [°C] | TCS supply [°C] | TCS return [°C] | Approach [K] | Pump speed | CDU duty [kW] |
|---|---|---|---|---|---|
| 20 | 20.2 | 51.0 | 0.2 | 30 % | 1215 |
| 24 | 24.2 | 55.0 | 0.2 | 30 % | 1215 |
| 28 | 28.4 | 55.5 | 0.4 | 34 % | 1216 |
| 32 | 33.0 | 55.2 | 1.0 | 41 % | 1216 |
| 36 | 38.8 | 55.1 | 2.8 | 56 % | 1218 |
| 40 | 46.2 | 56.5 | 6.2 | 87 % | 1226 |
| 44 | 50.2 | 60.5 | 6.2 | 87 % | 1226 |

With the primary flow assumed at 1200 L/min and a constant UA, the highest facility water temperature that keeps the TCS supply at or below 45 °C is **38.8 °C**; the supply limit binds in every variant and the pump never runs out of capacity below it (87 % speed at a 45 °C supply). The unpublished facility flow and the HX flow-dependence move the answer:

| Variant | Highest facility water temperature |
|---|---|
| Primary 1200 L/min, UA constant (base) | 38.8 °C |
| UA ∝ flow^0.4 (assumed exponent) | 39.2 °C |
| Primary 1800 L/min | 41.7 °C |
| Primary 1800 L/min and UA ∝ flow^0.4 | 42.2 °C |

Read it as roughly 39–42 °C, not as one number. The XDU1350 is rated at 32 °C facility water and its capacity at warmer water is not published.

![facility sweep](results/study_facility.png)

### 3. Pump limits and a blocked branch

Pump speed needed to meet the requirement, 10 racks:

| TCS supply temperature [°C] | Required rack flow [L/min] | Pump speed needed |
|---|---|---|
| 25 | 59 | 30 % |
| 30 | 71 | 36 % |
| 35 | 89 | 45 % |
| 40 | 119 | 59 % |
| 45 | 177 | 87 % |

The XDU1350 can meet Lenovo's requirement at every supply temperature in the table, with 13 % of speed in hand at 45 °C. Capping the pump (a stand-in for a degraded pump, or a failed pump in a multi-pump CDU; the datasheet gives no part-speed data) at a 36 °C facility temperature, where about 56 % speed is required:

| Pump speed cap | Total flow [L/min] | Flow shortfall vs requirement | TCS return [°C] | Rack ΔT [K] |
|---|---|---|---|---|
| 100 % | 1119 | 0.0 % | 55.1 | 16.3 |
| 60 % | 1119 | 0.0 % | 55.1 | 16.3 |
| 50 % | 1002 | 6.8 % | 56.2 | 18.2 |
| 40 % | 796 | 20.7 % | 59.7 | 22.9 |

Caps above the required speed change nothing; below it, flow falls short and the return temperature rises. The 65 °C return figure published for GB200 trays (QCT) is not reached in this range, but it is a different generation and is not used as a limit.

Rack 4 blocked with the pump speed held at 41 % (no re-control): total flow falls from 819 to 766 L/min, the nine surviving racks rise from 81.9 to 84.9–85.5 L/min (about +4 %), return 54.0 °C.
**Rack 4 itself has no flow with 121.5 kW unremoved; the model makes no claim about how fast it overheats** (that needs the transient step).

![failure cases](results/study_failure.png)

### 4. Operating map: load x facility water temperature

`scripts/run_operating_map.py` solves 675 cases (40-300 kW per rack, 18-42 °C facility water) with the controller and
colours each by the worst limit it reaches: GPU throttling (chip at or above an ASSUMED 90 °C), pump at 100 %,
supply above 45 °C, CDU above its 2912 kW maximum.

![operating map](results/operating_map.png)

Reading: at the 121.5 kW design load the loop is within limits from 18 °C up to about 39 °C facility water. Load
headroom is set by the chips, not the CDU: throttling starts at about 125-150 kW per rack. Colder facility water does
not always help. Below about 28 °C the Lenovo table asks for less flow (59 L/min per rack at 25 °C against 89 at
35 °C), the cold plates lose performance with it, and the chips run hotter than at 30 °C. The table is built around
the return temperature, not the chip temperature.

### 5. Facility water flow (unpublished) against the allowed facility temperature

![facility flow](results/facility_flow_limit.png)

The XDU1350 datasheet does not give the primary flow; the baseline assumes 1200 L/min. The allowed facility water
temperature is 25.9 °C at 600 L/min, 38.8 °C at 1200, 41.7 °C at 1800 and 42.7 °C at 2400 (UA fixed); letting UA
grow with the TCS flow adds 0.1-0.6 K. Below about 1000 L/min every 100 L/min costs more than 1 K, which is why this
parameter dominates the Monte Carlo spread. The 45 °C supply limit binds everywhere.

### 6. The control fixed point and a tipping point

![flow vs supply temperature, many cases](results/flow_vs_supply_temperature_cases.png)

Each panel draws the Lenovo flow demand against the supply temperature the loop produces at each flow. Where
they cross is the operating point. As load rises (left) the crossing slides up the demand curve until, at
**300.6 kW per rack** (32 °C facility water), the low crossing disappears and the operating point jumps from 40.0
to 47.3 °C: past the 40 °C row of the Lenovo table the demand rises faster than the loop's response. Between about
270 and 300 kW per rack there are three crossings (issue #25); the solver returns the lowest. This is 2.5 times the
design load and beyond the CDU maximum, so it matters for robustness of the solver, not for the design.

### Caveats on the studies

1. Flow follows a control law I assumed (Lenovo's requirement at the current supply temperature). A real CDU may control on pressure or return temperature instead.
2. Lenovo's requirement is for full load, so the load sweep is conservative on flow at part load.
3. Facility flow and UA flow-dependence are unpublished or assumed (table above).
4. Chip temperatures use lab-plate resistance bounds extrapolated below the tested flow range, an assumed flow exponent and 72 equal plates per rack. They are estimates, not GB300 predictions, and are not used as limits.
5. The blocked-branch case holds pump speed; a controller would speed up and raise the survivors' flow further.

### 7. CFD check of the pin-fin correlation (OpenFOAM, 2D)

![pin-fin CFD](results/cfd_pinfin_nusselt.png)

A 2D OpenFOAM slice through 16 rows of the calibrated pin bank (details and limits in
[cfd/pinfin_cell/README.md](cfd/pinfin_cell/README.md)). At the design point (Re 301) the Zukauskas correlation used
by the model is about 20 % above the 2D CFD (Nu 19.6 against 15.5 on the finest of three meshes), and the gap does
not close with refinement. The flow dependence is close (Nu ~ Re^0.34 in the CFD, Re^0.40 in the correlation). Since
the plate is calibrated to the published resistance, the correlation sets how resistance changes with flow, not its
level. The CFD pressure drop (49 Pa per row, about 3.0 kPa for a 75 mm plate) is the right size against the
published 4.15 kPa, an independent check on the fitted pin diameter. At Re 600 the pin wakes shed and the steady 2D
model no longer applies.

### 8. Site study: Hrazdan, Armenia (cooling plant electricity and water)

![Hrazdan](results/climate_energy_hrazdan.png)

`scripts/run_climate_energy.py` with `src/coldplate_loop/climate.py`. The outdoor year is **synthesised** from
monthly average highs and lows (weatherapi.com, since 2009; 20 random years), not measured; its annual mean (5.5 °C)
and hottest hour (28-30 °C) sit below the station records of 35 °C (2018) and 37.8 °C (1976). Plant figures are
ASSUMED (`climate.Plant`): dry-cooler approach 6 K, chiller COP 5, fan power 2 % (dry) and 0.8 % (tower) of the
heat at full speed, raised for the thinner air at about 1750 m, tower cycles of concentration 4.

| Facility water | CDU pump | Dry cooler alone suffices | Chiller | Cooling tower | Dry cooler + trim | Tower water |
|---|---|---|---|---|---|---|
| 32 °C (baseline) | 1.2 kW, 41 % | 99.6 % of hours (32 h trim, 105 h worst year) | 2178 MWh/yr | 48 MWh/yr | 62 MWh/yr | 17,900 m3/yr |
| 38 °C | 7.8 kW, 78 % | 100 % | 2248 MWh/yr | 106 MWh/yr | 110 MWh/yr | 18,000 m3/yr |

Reading: in Hrazdan's climate a dry cooler covers essentially the whole year, so a chiller would spend about
2.1 GWh a year for nothing, and an evaporative tower saves almost no electricity over the dry cooler while
evaporating about 18,000 m3 of water (1.7 L per kWh of heat) and needing freeze protection in winter. Running the
facility water warmer does not pay here: the outdoor air is already cold enough, and warmer water makes the
Lenovo control ask for more flow, so the CDU pump draws about 7 times more (affinity law, power ~ speed^3).

**What the unpublished facility flow costs** (`scripts/run_climate_flow.py`):

![facility flow energy](results/climate_flow_hrazdan.png)

For each facility flow the facility water temperature is found that holds the rack supply at 33 °C (baseline) or
45 °C (limit), and the Hrazdan year is run for the dry cooler with trim chiller. Less flow needs colder water
(780 trim-chiller hours at 600 L/min against 32 at 1200); more flow costs primary pumping, ASSUMED to scale with
flow cubed from 4.3 kW at 1200 L/min. The minimum is about **50 MWh/yr at 1000 L/min** for a 33 °C supply, against
62 MWh/yr at the assumed 1200 L/min and 323 MWh/yr at 2400. Holding the supply at the 45 °C limit costs more every
time (117-400 MWh/yr), because the CDU pump runs at 87 %. The dry-cooler model sets its approach on the supply only,
so it does not credit the hotter return water at low flow; the low-flow side is therefore pessimistic.

## Transients (step 6a)

`transient.py` is a lumped-capacitance, time-domain version of the same loop; `scenarios.py` and `scripts/run_transient.py` run four cases. Hydraulics are quasi-steady (flows follow pump speed through a table of steady network solutions), since hydraulic time constants are seconds and thermal ones are tens of seconds to minutes.

States and equations (C = ρ·cp·V for a fluid volume):

| State | Balance |
|---|---|
| header pipe cell e (one well-mixed cell per pipe edge, 38 L each) | C_e dT_e/dt = ṁ_e cp (T_node,in − T_e) |
| coolant inside rack i (well mixed, 25 L **assumed**) | C_r dT_ro/dt = ṁ_i cp (T_in − T_ro) + (T_plate − T_ro)/R_i |
| plate + chip mass of rack i (72 × 300 J/K **assumed**) | C_p dT_plate/dt = P_i(t) − (T_plate − T_ro)/R_i |
| CDU secondary volume (200 L **assumed**, HX metal lumped in) | C_c dT_cdu/dt = ṁ cp (T_hx,out − T_cdu), T_hx,out from ε-NTU on the instantaneous inlets |
| pump speed | ds/dt = (s_target − s)/τ, τ = 10 s **assumed** |

R_i = R_cp(q_plate)/n_plates is the steady model's plate-to-coolant resistance, so the transient model has the steady model as its fixed point: started from the steady solution it drifts less than 0.02 K in 900 s (tested for all three controllers), and the ends of every scenario agree with the steady model solved at the new conditions (tested: load plateaus within 0.3 K, facility step within 0.3 K). Energy is conserved through a load step to better than 1 % of the IT energy (tested). Fluid properties are frozen at the steady mean loop temperature.

Controllers: `fixed` (speed held), `lenovo` (speed tracks the Lenovo flow requirement at the current supply temperature; the default), `return_pi` (PI on return temperature, gains **assumed and untuned**, with an optional floor at the Lenovo requirement).

| Scenario | Result (Cu plate, 10 racks, 121.5 kW each, 32 °C facility water) |
|---|---|
| **Load step 30 → 100 → 30 %**, `lenovo` control | Return rises 39.2 → 55.2 °C, 95 % settled 132 s after the step; flow barely changes (the requirement depends on supply temperature, which moves 0.7 K); hottest plate 80.9 °C, no overshoot. |
| Same, `return_pi` **without** a flow floor | At 30 % load the PI slows the pump to 23 % to hold the return setpoint; the step up then peaks the plate at 107 °C before flow catches up, and at part load the loop limit-cycles with a ~250 s period (loop transport time ≈ 90 s). With the Lenovo floor the response is identical to `lenovo`. Conclusion: return-temperature control needs a flow floor; the gains themselves are not tuned. |
| **Rack 4 blocked** at t = 60 s, pump held | Rack 4 plate heats at 4.9 K/s initially (P/C_plate would be 5.6 K/s; the rest goes into the stuck coolant): +20 K in 4.5 s, +40 K in 9 s. With a heavier plate assembly (1000 J/K) 1.5 K/s, +20 K in 14 s. Surviving racks 81.9 → 85.5 L/min. **No GPU throttling or shutdown is modelled**, so values beyond a few tens of kelvin are not physical; the result is the time scale, which is seconds, not minutes. |
| **Pump trip** at t = 60 s, 5 s coast-down | Flow below 10 % in 11.5 s; hottest plate +20 K at 9.5 s; rack coolant 85 °C after 60 s. Same caveat on throttling. The stored coolant in the headers (766 L) does not help the plates once flow stops. |
| **With GPU throttling** (`TransientConfig(throttle=True)`: power ramps to 10 % between 90 and 100 °C plate, **assumed** band, no vendor curve published) | Blocked rack: plate held at 99 °C after 30 s, 114 °C after 5 min, with the stuck coolant at 94 °C (near boiling) and 12 kW still going nowhere. Pump trip: plates 108 °C and rack coolant 87 °C after 4 min at 10 % power. Throttling buys minutes instead of seconds; it does not make a no-flow condition stable. |
| **Facility water 32 → 38 °C** step, `lenovo` control | Supply 33.0 → 43.4 °C (more than 6 K because the controller raises flow 819 → 1579 L/min to meet the requirement at the warmer supply, and the approach grows with flow at constant UA), 95 % settled in 165 s; pump 41 → 78 %; return almost unchanged (55.2 → 54.9 °C). End state matches the steady facility sweep. |

![load step](results/transient_load_step.png)
![blocked rack](results/transient_blocked_rack.png)
![pump trip](results/transient_pump_trip.png)
![facility step](results/transient_facility_step.png)

### Caveats on the transients

1. Every thermal mass is assumed (plate 300 J/K per GPU, 25 L per rack, 200 L CDU). The blocked-rack and pump-trip time scales are set by the plate mass; the 300 and 1000 J/K cases bracket what a plate assembly plausibly weighs, but nothing here is measured.
2. Plug flow in the headers is approximated by one mixed cell per pipe edge (10 per header), which smears a temperature front over a few cells (numerical dispersion). The CDU-to-last-rack transport time is about 28 s at 819 L/min.
3. GPU throttling is optional and assumed (linear power cut between 90 and 100 °C plate); without it the model heats the plates indefinitely after a blockage or trip. No boiling of stagnant coolant, no pressure effects.
4. The heat exchanger is quasi-steady with constant UA; its metal mass is lumped into the CDU volume.
5. Fluid properties are frozen at the initial mean loop temperature (the steady model re-evaluates them, hence the 0.3 K tolerances in the cross-checks).

## Reduced-order model (step 6b)

`rom.py` identifies a compact model of the loop from the transient simulator's data without using its equations (a non-intrusive ROM, the approach used for thermal digital twins and control). `scripts/run_rom.py` trains and validates it.

- **Data.** 12 open-loop runs of 40 min with random piecewise-constant inputs (load fraction 0.3–1.0, facility water 28–38 °C, commanded pump speed 30–90 %, holds 30–300 s), sampled every second: 28 905 samples. Outputs: TCS supply, TCS return, hottest plate.
- **Model.** z[k+1] = A z[k] + B u[k] + N·(s·y[k], P/s) + c, with z the last d = 5 output vectors (time-delay embedding, order 15 against 43 states in the full model), fitted by ridge least squares. The bilinear terms follow the physics: every balance contains flow × temperature, and the rack ΔT scales with P/flow. Without them (a purely linear DMD-with-control / ARX model) the return-temperature error is three times larger, whatever the order (see `results/rom_order.png`).
- **Stability.** Effective spectral radius 0.967–0.986 across the speed range (stable); the linear block alone is not the dynamics and should not be judged on its own.

| Held-out case | RMSE supply / return / hottest plate [K] | Max error [K] |
|---|---|---|
| Random inputs, new seed | 0.19 / 0.19 / 0.84 | 1.0 / 1.0 / 4.0 |
| Load step 30 → 100 → 30 % at fixed speed | 0.26 / 0.40 / 1.43 | 0.6 / 1.1 / 7.2 (at the step instant) |
| Facility 32 → 38 °C with speed 41 → 78 % | 0.34 / 0.42 / 0.80 | 0.5 / 0.6 / 1.6 |
| **Out of range:** pump commanded to 5 % | 23 / 57 / 197 | diverges |

![ROM validation](results/rom_validation.png)

### Neural-ODE comparison

`rom_neural.py` trains a neural ODE (latent dimension 8, 4 333 parameters, tanh MLP vector field integrated at the 1 s step, encoder from the last 5 outputs; PyTorch, 80 s on CPU) on the same 12 runs; `scripts/run_rom_neural.py` compares the two on the same held-out cases.

| Held-out case | Bilinear ROM RMSE [K] | Neural ODE RMSE [K] |
|---|---|---|
| Random inputs, new seed | 0.19 / 0.19 / 0.84 | 0.10 / 0.16 / 0.47 |
| Load step at fixed speed | 0.26 / 0.40 / 1.43 | 0.13 / 0.43 / 1.36 |
| Facility step with speed change | 0.34 / 0.42 / 0.80 | 0.48 / 0.82 / 0.99 |
| Out of range: pump to 5 % | 23 / 57 / 197 | 1.2 / 9.0 / 86 |

![ROM comparison](results/rom_comparison.png)

Reading: the neural ODE is more accurate on the random case and on the plate output, slightly worse on the structured facility step, and degrades more gracefully outside the training range (it still fails on the plate). The bilinear model has 69 coefficients, a known state-space form and provable stability in range; the neural one has none of that. For a control or estimation task the bilinear model is the one to start from; the neural ODE is the better pure predictor. Both inherit every assumption of the full model.

Limits, stated plainly: the ROMs are valid inside the training envelope only (the pump run-down case shows the failure and is why it is in the table); it carries a steady-state bias of about 0.3 K on supply and return and up to 1.8 K on the hottest plate at full load; the plate output, with a 5 s time constant sampled at 1 s, is the least accurate; and it inherits every assumption of the full model it was trained on. The full model is itself small (0.1 s per 10 min of simulation), so the gain is not speed but a linear state-space form that an estimator or model-predictive controller can use directly. 

### State estimation (Kalman filter on the bilinear ROM)

`estimator.py` runs a Kalman filter on the bilinear model (linear time-varying for a known pump speed) with only the supply and return temperatures measured (0.3 K noise); the hottest plate is inferred. On the plant the model was trained on it matches the open-loop model. On a mismatched plant (UA ∝ flow^0.4, 1800 L/min facility flow) the open-loop model is biased by 1.2–1.4 K; the filter brings the supply and return bias to 0.16 and 0.05 K and reduces the unmeasured plate's RMSE from 1.75 to 1.29 K. `scripts/run_estimator.py`, figure `results/estimator.png`. Noise covariances are tuning choices.

### Model-predictive control (twin in the loop)

`mpc.py` closes the loop: the full nonlinear model is the plant, the Kalman filter on the bilinear ROM is the observer (supply and return sensors, 0.3 K noise), and an MPC chooses the pump speed every second over a 60 s horizon to hold the return at 55 °C, penalise speed changes, and keep the supply under 45 °C and the estimated plate under 85 °C (soft). The speed is bounded to the ROM's training range (30–90 %) and floored at the vendor's flow requirement. `scripts/run_mpc.py`, figure `results/mpc.png`.

Two findings, both more useful than the controller itself:

1. **The first version, without the validity bound and the floor, failed the same way the return-PI did:** at half load it drove the pump to 5 % to hold the return setpoint, where the ROM had never been trained, trusted the ROM's predictions there, and let the plates run away. An optimiser exploits its model exactly where the model is wrong; the ROM's validity range must be a hard constraint.
2. **With the floor active, pump speed has no freedom left.** On a load step and on a 32 → 38 °C facility step the MPC does what the requirement-tracking rule does (supply held at 43.4 °C, return back to 54.8 °C, estimate RMSE 0.16 K). At 41 °C facility water both end at a 47 °C supply: no pump speed can meet the 45 °C limit, because more flow raises the approach while less flow violates the floor. Keeping the limit needs a second actuator on the facility side (water temperature or flow), which is a design conclusion the steady studies could not have stated.

![MPC](results/mpc.png)

### Uncertainty of the assumed parameters

`uncertainty.py` draws the assumed parameters (facility flow 1000–1800 L/min, UA exponent 0–0.5, UA ±10 %, liquid fraction 0.85–0.95, plate exponent −0.8 to 0, plate R over the Cu–CuW bounds; uniform, ranges are judgements) and re-solves the steady model: 80 samples in `scripts/run_uncertainty.py` (~12 min). A sample whose solve fails is recorded as failed with its reason and the run continues; samples where the loop cannot meet the limits at any facility temperature are counted as infeasible rather than stopping the run.

| Output | 5 % | median | 95 % |
|---|---|---|---|
| Max facility water temperature [°C] | 37.9 | 40.8 | 42.0 |
| Hottest chip at 32 °C facility water [°C] | 66.4 | 70.8 | 80.2 |
| TCS return [°C] | 54.2 | 55.3 | 56.3 |

The facility-water limit is driven almost entirely by the unpublished facility-side flow (rank correlation 0.96); the chip estimate by the plate flow exponent (−0.80). One measurement of the CDU's facility flow would collapse the main uncertainty. In every sample the 45 °C supply limit is the one that binds: none reaches the 2912 kW CDU maximum or runs the pump out of capacity, and none fails or is infeasible.

![uncertainty](results/uncertainty.png)

## Model inputs: boundary conditions, equipment properties and limits

Every number the model uses is one of three kinds:

- **Boundary condition**: imposed from outside the system (weather, building, IT load, operator). The model *starts
  from* it.
- **Equipment property**: how a piece of hardware behaves. The model *calculates with* it.
- **Limit**: the most a piece of equipment can do or tolerate. The model *compares its answer with* it.

The same number can change role with the question: in the facility-limit search the 45 °C supply limit is imposed
and the facility temperature becomes the answer; in the pump-ceiling study the speed cap is imposed. Values below
are for the datasheet-calibrated baseline.

### Boundary conditions

| Model | Boundary condition | Value | Source |
|---|---|---|---|
| Hydraulics | Pressure reference (expansion vessel at pump suction) | 2 bar abs; sets the level only, flows depend on differences | ASSUMED |
| Hydraulics | Closed loop: mass balance at every node, no make-up or leakage | - | model |
| Hydraulics | Pipework level | no static head | ASSUMED |
| Hydraulics | Blocked rack branch (scenario) | flow = 0 | scenario |
| Thermal | IT heat into the coolant, per rack | 121.5 kW, 10 racks (swept 40-400 kW) | Lenovo: about 90 % of 135 kW to liquid |
| Thermal | Facility (primary) water supply temperature | 32 °C (swept 10-45 °C) | Vertiv XDU1350 rating condition |
| Thermal | Facility water flow | 1200 L/min (swept 600-2400 L/min) | ASSUMED: unpublished, set equal to the secondary flow |
| Thermal | Heat exchange with the room | none: headers, hoses and CDU adiabatic | ASSUMED |
| Control | Flow each rack needs at the supply temperature | 59 L/min at 25 °C ... 177 L/min at 45 °C | Lenovo LP2357 Table 27 |
| Transients | Initial state | steady controlled solution | model |
| Transients | Inputs in time: rack load, facility temperature, pump trip, blockage | step, ramp or schedule per scenario | scenario |
| CFD (pin bank) | Inlet / outlet | uniform velocity from Re, temperature 0 / pressure 0, zero temperature gradient | model |
| CFD (pin bank) | Pins / top and bottom / front and back | no slip, temperature 1 / symmetry planes / 2D | model |
| Site study | Outdoor dry bulb, hourly | synthesised from Hrazdan monthly averages | weatherapi.com |
| Site study | Outdoor relative humidity | 55 % (cooling-tower wet bulb) | ASSUMED |

### Equipment properties

| Equipment | Property | Value | Source |
|---|---|---|---|
| Coolant | PG25 properties | CoolProp `INCOMP::MPG[0.25]`, at the loop mean temperature | CoolProp |
| CDU pump | Net external dp curve, quadratic | through 244 kPa at 1200 L/min and 198 kPa at 1800 L/min | Vertiv XDU1350 |
| CDU pump | Speed scaling | affinity laws: Q ~ s, dp ~ s², power ~ s³ | textbook |
| CDU pump | Share of electrical power that heats the coolant | hydraulic power / 0.36 | Vertiv (hydraulic / max electrical), upper bound |
| CDU heat exchanger | UA, counterflow | 342 kW/K, constant with flow (UA ~ flow^0.5 in a sensitivity) | Vertiv: 1368 kW at 4 K approach |
| Rack | dp vs flow, whole rack as one element (RBBM analogue) | dp = a Q^1.90, within 1.4 % of five points | Lenovo LP2357 Table 27 |
| Rack | Balancing valve | Kv 120, fully open | ASSUMED |
| Headers | Pipe | DN150 sch10 (156.1 mm ID), 2 m between racks, roughness 0.045 mm, tee K 0.5 | ASSUMED |
| Pipes | Friction | Darcy-Weisbach; laminar 64/Re below Re 2300, Colebrook above 4000, blend between | textbook |
| Cold plate | Thermal resistance | 7.6 K/kW (Cu) or 10.4 K/kW (CuW) at 3 L/min, incl. TIM 1.2 K/kW | electronics-cooling.com, 2026 |
| Cold plate | Flow dependence | R_conv ~ flow^-0.8 | ASSUMED (2D CFD: Re^-0.34 for Nu) |
| Cold plate | Plates per rack | 72, one per GPU, equal flow and load | ASSUMED |
| Transients | Plate heat capacity, rack and CDU coolant volumes, pump lag | 300 J/K per plate, 25 L, 200 L, 10 s | ASSUMED |
| Site plant | Dry-cooler approach, chiller COP, fan power, tower cycles | 6 K, 5, 2 % / 0.8 % of heat, 4 | ASSUMED |

### Limits

| Limit | Value | Source | Used as |
|---|---|---|---|
| Rack supply temperature | ≤ 45 °C (end of Lenovo's table) | Lenovo | binding limit for the facility-temperature result |
| CDU duty | ≤ 2912 kW (1368 kW is a rated point, not a limit) | Vertiv XDU1350 | capacity check |
| Pump speed | ≤ 100 % | model | flags `pump_limited` |
| GPU throttling | chip/plate ≥ 90 °C | ASSUMED (vendor limits unpublished) | operating map, transients |
| Fluid properties | PG25 data end at 100 °C | CoolProp | solver range (supply search capped at 90 °C) |

The biggest open input is a boundary condition, the facility water flow: unpublished, and it drives most of the
spread in the facility-temperature limit (study 5 and the Monte Carlo).

## Assumptions (hydraulic step)

1. Incompressible, steady, single-phase flow. Isothermal at one temperature (35 °C); fluid properties from CoolProp, PG25 = `INCOMP::MPG[0.25]` at 2 bar abs. Real supply/return legs differ by ~10 K, which changes viscosity by ~10 %. That difference is not modelled anywhere: the thermal and controlled solves re-evaluate the properties at one loop temperature (the mean, or supply + 8 °C in the pump-speed search) instead of per leg.
2. Header ID 156.1 mm (DN150 sch10), 2 m between rack take-offs, one K = 0.5 tee loss per segment (assumed). No elevation changes.
3. Rack branch: 3 m hose ID 38.1 mm, K = 4 for fittings, K = 2 for rack manifold, QD pair 20 kPa at 150 L/min.
4. Cold plate: 35 kPa at 4 L/min per plate, exponent 1.8, 36 plates per rack in parallel with identical flow split. Dp-flow curves are used as given with no viscosity correction.
5. CDU primary-side HX 60 kPa at 1500 L/min (n = 1.85), strainer included.
6. Pump curve through (0, 380), (750, 335), (1500, 250), (2250, 100) L/min–kPa, quadratic fit. Not from a vendor.
7. Pressurisation point (expansion vessel) at pump suction, 2 bar abs.
8. Blocked branch modelled as zero flow; a stopped pump is a quadratic resistance (no check valve).
9. Thermal, **illustrative default case** (`ThermalConfig()` / `LoopConfig()` defaults, used by `run_thermal.py` and the *Thermal results* section; the studies and everything after them use the datasheet-calibrated case instead, see below): CDU plate HX is counterflow with UA = 170 kW/K (assumed); facility water 30 °C, 1800 L/min; pump shaft power (hydraulic power / 0.60) heats the fluid upstream of the HX; headers and hoses are adiabatic; the 36 plates in a rack share flow and load equally; chip temperature uses the plate-outlet coolant temperature (conservative); R_cond = 0.006 K/W, R_conv,ref = 0.008 K/W at 4 L/min per plate; case limit 85 °C is a placeholder. The coolant is liquid single-phase PG25 throughout.
10. Thermal, **datasheet-calibrated case** (`datasheet_configs()`, used by the studies, transients, ROMs, estimator, MPC and Monte Carlo): UA = 342 kW/K from the XDU1350 rating (4 K approach at 1368 kW); facility water 32 °C at 1200 L/min (primary flow unpublished, Cr ≈ 1 assumed); 72 plates per rack (one per GPU, ASSUMED); pump heat = hydraulic power / 0.36 (hydraulic over maximum electrical power at the nominal point, an upper bound); plate resistance from the Cu/CuW literature bounds with flow exponent −0.8 (ASSUMED); 121.5 kW liquid per rack. No chip limit is applied; chip temperatures are reported as estimates. Sources and the calibration checks are under *Validation against published data*.

## Layout

```
src/coldplate_loop/   fluids.py  components.py  network.py  loop.py  thermal.py  published.py  calibration.py  control.py  studies.py  transient.py  scenarios.py  rom.py  rom_neural.py  coldplate.py  estimator.py  uncertainty.py  mpc.py
docs/                 report.tex -> report.pdf (technical report, LaTeX; `make` in docs/)
tests/                test_hydraulics.py  test_thermal.py  test_validation.py  test_studies.py  test_transient.py  test_rom.py  test_rom_neural.py  test_coldplate.py  test_estimator.py  test_uncertainty.py  test_mpc.py
scripts/              run_hydraulics.py  run_pump_speeds.py  run_flow_temperature.py  run_thermal.py  run_validation.py  run_studies.py  run_transient.py  run_rom.py  run_rom_neural.py  run_estimator.py  run_uncertainty.py  run_mpc.py
results/              figures
```

## Roadmap

4. Close the remaining gaps: cold-plate R and dp over the real operating flow range, rack connection hardware, XDU1350 primary flow, part-speed pump data.
6. Transients, throttling, bilinear and neural-ODE ROMs, Kalman filter, Monte Carlo, pin-fin plate: done. MPC with the filter as observer: done. Operating map, facility-flow study, input checks and CI: done. Next: measured loop data.
7. CFD: 2D pin-fin bank check done (cfd/pinfin_cell). Next: transient and 3D conjugate pin-fin cell, and a rack manifold for flow distribution across plates.
8. Site study done for Hrazdan with a synthesised year; next: a measured hourly weather file (EPW) and measured plant data.
