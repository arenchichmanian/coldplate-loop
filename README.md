# coldplate-loop

A Python model of a direct-to-chip (cold-plate) liquid-cooling loop for an AI data-centre hall:
10 GPU racks → headers → CDU (pump + liquid-to-liquid heat exchanger) → facility water. It covers hydraulics,
steady heat transfer, pump control, calibration against published Vertiv and Lenovo data, parametric studies,
transients, reduced-order models with state estimation and model-predictive control, a 2D CFD check of the cold
plate, and a site energy/water study. Everything is labelled as published, calibrated, or ASSUMED.

**Author:** Aren Chichmanian · **Licence:** Apache 2.0 · **Report:** [docs/report.pdf](docs/report.pdf) (ten pages, LaTeX source alongside)
· **Tests:** 104, run on GitHub Actions · **Open issues:** [GitHub issues](https://github.com/arenchichmanian/coldplate-loop/issues)

## Key results

Published-data loop: 10 Lenovo GB300 NVL72 racks at 121.5 kW to liquid, one Vertiv XDU1350 CDU, PG25 coolant.

| Question | Answer | Main caveat |
|---|---|---|
| Baseline operating point (32 °C facility water) | pump 43 %, 864 L/min, supply 34.2 °C, return 55.3 °C, CDU duty 1216 kW, hottest chip 61-71 °C | control law (the worst rack gets Lenovo's flow) is assumed |
| How warm can the facility water be before the 45 °C rack supply limit? | **37.7 °C** with all three CDU pumps (about 37-41 °C over the unpublished parameters); **35.6 °C** keeping one pump as a spare | heat exchanger calibrated to one Vertiv worked example; the two-pump curve is unpublished |
| What sets it? | the unpublished facility flow (strongest correlation in the Monte Carlo) | facility flow and the heat-exchanger film exponent are assumptions |
| How fast does a blocked rack overheat? | plates +20 K in about 6 s; with throttling the trapped coolant still reaches about 116 °C in 5 min | plate thermal mass and no-flow coupling assumed |
| Reduced-order model | bilinear, order 15: 0.15-0.66 K RMSE on supply and return | valid only inside its training range; the Kalman filter removes the bias on all three outputs without adding noise to the unmeasured plate |
| Can pump speed alone hold 45 °C at warm facility water? | no: a facility-side actuator is needed (MPC study) | |
| Hrazdan, Armenia: cooling plant (hypothetical) | in the measured typical year dry coolers alone cover 98.1 % of hours (99.6 % in synthesised years; 96.5-99.9 % over the plant assumptions); about 20 MWh a year below a chiller plant with economiser; a cooling tower saves about 35 MWh a year (41 %) but uses about 12,800 m³ of water; lowest electricity near 1000 L/min facility flow | measured typical year for the Hrazdan station (TMYx), assumed plant; 1,675 m, above Lenovo's 1,524 m support limit |
| Cold-plate correlation vs 2D CFD | correlation about 20 % above the CFD; flow dependence close | 2D, lab condition, mesh not fully converged (#35) |
| Load headroom (operating map) | no chip throttling up to 200 kW per rack with either plate model; the limits are the 45 °C supply and, above about 36 °C facility water at design load, the spare pump | throttling point (90 °C) assumed |
| Control tipping point | above about 215 kW per rack the controlled loop has several operating points; at 220.6 kW the supply jumps from 40.0 to 45.2 °C | above Lenovo's peak rack power, within the CDU maximum |

## Contents

1. [Quick start](#quick-start)
2. [Repository guide: what each file does](#repository-guide-what-each-file-does)
3. [How the model fits together](#how-the-model-fits-together)
4. [Model inputs: boundary conditions, equipment properties and limits](#model-inputs-boundary-conditions-equipment-properties-and-limits)
5. [Hydraulics](#hydraulics)
6. [Thermal](#thermal)
7. [Calibration and validation against published data](#calibration-and-validation-against-published-data)
8. [Pump control](#pump-control)
9. [Cold plates and CFD](#cold-plates-and-cfd)
10. [Steady studies](#steady-studies)
11. [Transients](#transients)
12. [Reduced-order models, estimation and MPC](#reduced-order-models-estimation-and-mpc)
13. [Uncertainty (Monte Carlo)](#uncertainty-monte-carlo)
14. [Site study: energy and water (Hrazdan)](#site-study-energy-and-water-hrazdan)
15. [Known issues and roadmap](#known-issues-and-roadmap)

## Quick start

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
python scripts/run_climate_sensitivity.py  # Hrazdan: one-factor sweep of approach, weather sigma, RH
python cfd/pinfin_cell/run_case.py       # OpenFOAM 2D check of the pin-fin correlation (needs OpenFOAM + gmsh, ~40 min)
python scripts/run_thermal.py      # temperatures and CDU duty (assumed-data case)
python scripts/run_validation.py   # datasheet-calibrated case, prints the comparison
python scripts/run_studies.py      # load, facility water temperature, pump and branch failure studies
python scripts/run_transient.py    # load step, blocked rack, pump trip, facility-water step (time domain)
python scripts/run_rom.py          # identify and validate the bilinear reduced-order model
python scripts/run_rom_neural.py   # train the neural-ODE ROM and compare (needs the neural extra, ~2 min)
python scripts/run_estimator.py    # Kalman filter on the bilinear ROM
python scripts/run_mpc.py          # MPC on the ROM with the filter as observer, full model as plant
python scripts/run_uncertainty.py  # Monte Carlo over assumed parameters (~3 min on 8 cores, runs samples in parallel)
```

## Repository guide: what each file does

### Model (`src/coldplate_loop/`)

| File | Category | What it does |
|---|---|---|
| `fluids.py` | properties | PG25 and water properties from CoolProp at a given temperature and pressure |
| `components.py` | hydraulics | pressure drop of each element: pipe (Darcy-Weisbach, laminar/Colebrook), fitting (K), dp-flow curve, balancing valve (Kv), pump (quadratic curve, affinity laws) |
| `network.py` | hydraulics | general pipe-network solver: nodal pressures and edge flows solved together (Powell hybrid method) |
| `loop.py` | hydraulics | builds the cooling loop (CDU, headers, rack branches; direct or reverse return; blocked racks); system curve |
| `thermal.py` | thermal | steady heat balance: rack ΔT, CDU heat exchanger (ε-NTU), pump heat, chip temperatures; hydraulics ⇄ properties iteration |
| `published.py` | data | every published number used, with its source (Vertiv XDU1350, Lenovo GB300 NVL72, cold plates, Hrazdan climate) |
| `calibration.py` | calibration | datasheet configuration: XDU1350 pump curve and UA, Lenovo rack curve, required rack flow table |
| `control.py` | control | pump speed that delivers Lenovo's required flow; finds the self-consistent supply temperature (lowest fixed point) |
| `studies.py` | studies | load sweep, facility temperature sweep and limit, CDU capacity, pump ceiling, blocked branch, operating map |
| `coldplate.py` | cold plate | correlation-based plates: laminar microchannel and staggered pin-fin (Žukauskas), calibrated to the published plate |
| `transient.py` | transients | time-domain model: lumped thermal masses, quasi-steady hydraulics, three pump controllers, optional throttling |
| `scenarios.py` | transients | the transient cases: load step, blocked rack, pump trip, facility-water step |
| `rom.py` | ROM | bilinear time-delay reduced-order model identified from simulated data |
| `rom_neural.py` | ROM | neural-ODE reduced-order model for comparison (needs PyTorch) |
| `estimator.py` | estimation | Kalman filter on the bilinear ROM (estimates the unmeasured hottest plate) |
| `mpc.py` | control | model-predictive control of the pump speed on the ROM, Kalman filter as observer |
| `uncertainty.py` | uncertainty | Monte Carlo over the assumed parameters |
| `climate.py` | site study | synthetic hourly weather year and yearly electricity/water of chiller, cooling-tower and dry-cooler plants |

### Scripts (`scripts/`): each writes figures and tables to `results/`

| Script | Category | Produces |
|---|---|---|
| `run_hydraulics.py` | hydraulics | assumed-data operating points, rack flow split (`pump_system_curve.png`, `rack_flow_split.png`) |
| `run_pump_speeds.py` | hydraulics | calibrated pump at 41/60/80/100 % against the system curve |
| `run_thermal.py` | thermal | assumed-data temperatures and CDU duty (`rack_temperatures.png`) |
| `run_validation.py` | calibration | comparison with published data (`cdu_curve_vs_datasheet.png`, `rack_curve_vs_lenovo.png`) |
| `run_flow_temperature.py` | control | flow vs supply temperature: the control fixed point, single and many cases |
| `run_studies.py` | studies | load sweep, facility sweep, CDU capacity, pump limits, blocked branch (`study_*.png/csv`) |
| `run_operating_map.py` | studies | load × facility temperature map of limits |
| `run_facility_flow.py` | studies | allowed facility temperature vs facility flow |
| `run_transient.py` | transients | the four transient scenarios (`transient_*.png`) |
| `run_rom.py` | ROM | identifies and validates the bilinear ROM |
| `run_rom_neural.py` | ROM | trains the neural ODE and compares (needs the `neural` extra) |
| `run_estimator.py` | estimation | Kalman filter demonstration |
| `run_mpc.py` | control | MPC with the full model as plant |
| `run_uncertainty.py` | uncertainty | Monte Carlo (~3 min on 8 cores) |
| `run_climate_energy.py` | site study | Hrazdan plant electricity and water |
| `run_climate_flow.py` | site study | Hrazdan yearly electricity vs facility flow |
| `run_climate_sensitivity.py` | site study | Hrazdan one-factor sweep of approach, weather sigma and humidity |
| `write_provenance.py` | tooling | records the commit and library versions behind each result in `results/PROVENANCE.txt` |

### Tests (`tests/`)

| File | Checks |
|---|---|
| `test_hydraulics.py` | hand calculation of one rack branch, mass conservation, laminar and Moody limits, pump and affinity laws |
| `test_network.py` | warm and cold network starts agree; the warm-start cache can be cleared, disabled and is bounded |
| `test_thermal.py` | energy balance closure, ε-NTU limits and LMTD cross-check, rack ΔT, chip temperature |
| `test_validation.py` | agreement with the published data points |
| `test_control.py` | convergence is reported; the lowest fixed point is returned; warm starts agree with cold starts |
| `test_studies.py` | study trends, limits, capacity curve, infeasible cases reported instead of crashing |
| `test_coldplate.py` | correlation limits, plate calibration, flow-dependence finding |
| `test_transient.py` | steady state is a fixed point, energy conservation, scenario sanity |
| `test_rom.py`, `test_rom_neural.py` | ROM fit on held-out data, stability, one-step consistency |
| `test_estimator.py`, `test_mpc.py` | filter removes bias on a mismatched plant; MPC respects its validity range and the flow floor |
| `test_uncertainty.py` | samples in range; failed samples recorded and the run continues |
| `test_inputs.py` | impossible inputs rejected with a clear message |
| `test_climate.py` | synthetic year matches the monthly averages; energy/water bookkeeping |

### Other folders

| Path | What it is |
|---|---|
| `cfd/pinfin_cell/` | OpenFOAM 2D pin-fin case (`run_case.py`), its results and README |
| `docs/` | technical report (`report.tex` → `report.pdf`) |
| `results/` | every figure and CSV the scripts produce, plus `PROVENANCE.txt` |
| `.github/workflows/tests.yml` | CI: lint and fast tests on every push, all tests weekly |
| `Makefile` | `make results`, `make test`, `make test-all`, `make lint`, `make report`, `make cfd` |

## How the model fits together

```
fluids → components → network → loop ──────────────► hydraulics: flows and pressures
                                   └→ thermal ───────► temperatures and CDU duty at a given pump speed
published → calibration ──────────────┘   │
                                          └→ control ─► pump speed and supply temperature consistent with Lenovo's table
                                                │
                    studies, uncertainty, climate ◄┘   (steady questions)
                    transient → scenarios           (time domain)
                    transient data → rom → estimator → mpc   (reduced-order twin)
coldplate (+ cfd/) ── alternative cold-plate descriptions for thermal
```

Three nested solves answer most questions: `network.solve` (pressures and flows, Powell's method) sits inside
`control.solve_controlled` (supply temperature, a climb to the first sign change then Brent's method), which sits
inside the study searches (e.g. the facility-temperature limit, Brent's method).

**Two configurations.** The default `LoopConfig` / `ThermalConfig` use ASSUMED generic component data (the
*Hydraulics* and *Thermal* results). `datasheet_configs()` replaces the CDU, the rack and the cold-plate resistance
with published data where it exists; everything from *Calibration* onwards uses it. Nothing here is a claim about
a specific product beyond the cited numbers.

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
| Thermal | IT heat into the coolant, per rack | 121.5 kW, 10 racks (swept 40-300 kW; capacity search to 400 kW) | Lenovo: about 90 % of 135 kW to liquid |
| Thermal | Facility (primary) water supply temperature | 32 °C (swept 18-44 °C) | Vertiv XDU1350 rating condition |
| Thermal | Facility water flow | 1200 L/min (swept 600-2400 L/min) | ASSUMED: unpublished, set equal to the secondary flow; modelled as water (Vertiv: 20 % glycol, issue #40) |
| Thermal | Heat exchange with the room | none: headers, hoses and CDU adiabatic | ASSUMED |
| Control | Flow each rack needs at the supply temperature | 59 L/min at 25 °C ... 177 L/min at 45 °C | Lenovo LP2357 Table 27 |
| Transients | Initial state | steady controlled solution | model |
| Transients | Inputs in time: rack load, facility temperature, pump trip, blockage | step, ramp or schedule per scenario | scenario |
| CFD (pin bank) | Inlet / outlet | uniform velocity from Re, temperature 0 / pressure 0, zero temperature gradient | model |
| CFD (pin bank) | Pins / top and bottom / front and back | no slip, temperature 1 / symmetry planes / 2D | model |
| Site study | Outdoor dry bulb and relative humidity, hourly | measured typical year, Hrazdan station (WMO 377920), TMYx 2011-2025 | [Climate.OneBuilding.Org](https://climate.onebuilding.org/WMO_Region_2_Asia/ARM_Armenia/KT_Kotayk/ARM_KT_Hrazdan.377920_TMYx.2011-2025.zip) (NCEI ISD / ERA5) |
| Site study | Outdoor dry bulb, hourly (comparison, sensitivity, flow sweep) | synthesised from Hrazdan monthly averages | weatherapi.com |
| Site study | Outdoor relative humidity (synthesised years) | 55 % (cooling-tower wet bulb) | ASSUMED |

### Equipment properties

| Equipment | Property | Value | Source |
|---|---|---|---|
| Coolant | PG25 properties | CoolProp `INCOMP::MPG[0.25]`, at the loop mean temperature | CoolProp |
| CDU pump | Net external dp curve, quadratic | through 244 kPa at 1200 L/min (2 pumps + spare) and 198 kPa at 1800 L/min (3 pumps) | Vertiv XDU1350 |
| CDU pump | Speed scaling | affinity laws: Q ~ s, dp ~ s², power ~ s³ | textbook |
| CDU pump | Share of electrical power that heats the coolant | hydraulic power / 0.36 | Vertiv (hydraulic / max electrical), upper bound |
| CDU heat exchanger | UA, counterflow, two-film | 258 kW/K; constant by default, each side's film ~ its own flow^0.4-0.5 in sensitivities (`thermal.hx_UA_W_per_K`) | Vertiv planning guide SL-70618 worked example (1000 kW at 5 K, 1021/1200 L/min); film split 50/50 ASSUMED |
| Rack | dp vs flow, whole rack as one element (RBBM analogue) | dp = a Q^1.90, within 1.4 % of five points | Lenovo LP2357 Table 27 |
| Rack | Balancing valve | Kv 120, fully open | ASSUMED |
| Headers | Pipe | DN150 sch10 (156.1 mm ID), 2 m between racks, roughness 0.045 mm, tee K 0.5 | ASSUMED |
| Pipes | Friction | Darcy-Weisbach; laminar 64/Re below Re 2300, Colebrook above 4000, blend between | textbook |
| Cold plate | Thermal resistance | 7.6 K/kW (Cu) or 10.4 K/kW (CuW) at 3 L/min, incl. TIM 1.2 K/kW | electronics-cooling.com, 2026 |
| Cold plate | Flow dependence | R_conv ~ flow^-0.8 (default `literature`); about -0.3 (`pinfin`) or 0 (`channel`) | ASSUMED; 2D CFD gives Nu ~ Re^0.34 |
| Cold plate | Plates per rack | 72, one per GPU, equal flow and load | ASSUMED |
| Transients | Plate heat capacity, rack and CDU coolant volumes, pump lag | 300 J/K per plate, 25 L, 200 L, 10 s | ASSUMED |
| Site plant | Dry-cooler approach, chiller COP, fan power, tower cycles | 6 K, 5, 2 % / 0.8 % of heat, 4 | ASSUMED |

### Limits

| Limit | Value | Source | Used as |
|---|---|---|---|
| Rack supply temperature | ≤ 45 °C (end of Lenovo's table) | Lenovo | binding limit for the facility-temperature result |
| CDU duty | ≤ 2912 kW (1368 kW is a rated point, not a limit) | Vertiv XDU1350 | capacity check |
| Pump speed | ≤ 100 % | model | flags `pump_limited` |
| CDU flow with a spare pump | 1200 L/min (2 of 3 pumps, N+1; the two-pump curve is unpublished) | Vertiv XDU1350 run modes | optional limit `keep_spare=True`; operating-map state 'OK, no spare pump' |
| GPU throttling | chip/plate ≥ 90 °C | ASSUMED (vendor limits unpublished) | operating map; optional in transients |
| Coolant freezing | facility water above 0 °C; PG25 above about -9.8 °C | CoolProp | input check |
| Fluid properties | PG25 data end at 100 °C | CoolProp | solver range (supply search capped at 90 °C) |

The biggest open input is a boundary condition, the facility water flow: unpublished, and it drives most of the
spread in the facility-temperature limit (study 5 and the Monte Carlo).

## Hydraulics

- Pipe losses: Darcy-Weisbach with Colebrook-White friction factor (laminar 64/Re below Re 2300, linear blend to turbulent at 4000 so dp(Q) stays continuous).
- Fittings: dp = K·ρV|V|/2.
- Cold plates, quick disconnects, CDU heat exchanger: power-law dp-flow curves, dp = a·|Q|ⁿ, fitted from published points or built from one rated point plus an exponent.
- Balancing valves from Kv.
- Centrifugal pump: quadratic curve with affinity-law speed scaling.
- Network solver: nodal pressures + edge flows, solved simultaneously (mass balance at nodes, dp-flow relation on edges), with closed-branch support.
- Loop builder: direct-return or reverse-return headers, per-rack branches, blocked-branch case.
- Pump-curve ∩ system-curve operating point and rack flow split.

### Results with ASSUMED component data (10 racks, PG25 at 35 °C)

| Case | Total flow [L/min] | Pump rise [kPa] | Rack flow min–max [L/min] |
|---|---|---|---|
| Direct return | 1787 | 197 | 177.3 – 181.9 |
| Reverse return | 1788 | 197 | 178.2 – 179.8 |
| Direct, rack 4 blocked | 1729 | 208 | 190.9 – 195.0 (other racks) |

![pump and system curve](results/pump_system_curve.png)
![rack flow split](results/rack_flow_split.png)

Reading: with the rack branch (~77 kPa at 150 L/min) dominating the pressure budget, the header only adds a few
kPa of imbalance, so direct return spreads flow by ~2.5 % and reverse return by ~0.9 %. Blocking one rack drops the total flow
(pump moves up its curve) while the surviving racks each gain 7.2–7.6 %.
This ordering is the model's output under these assumptions; the magnitudes depend on the assumed header diameter and rack-branch resistance.

### Hand calculation and tests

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

Other tests: Hagen-Poiseuille laminar limit, Moody smooth-pipe check, Colebrook vs Haaland, mass conservation, pump curve satisfied at operating point,
affinity laws, reverse-return symmetry, direct-return flow ordering, blocked-branch redistribution, system curve passing through the operating point.

### Hydraulic assumptions

1. Incompressible, steady, single-phase flow. Isothermal at one temperature (35 °C); fluid properties from CoolProp, PG25 = `INCOMP::MPG[0.25]` at 2 bar abs. Real supply/return legs differ by ~10 K, which changes viscosity by ~10 %. That difference is not modelled anywhere: the thermal and controlled solves re-evaluate the properties at one loop temperature (the mean, or supply + 8 °C in the pump-speed search) instead of per leg.
2. Header ID 156.1 mm (DN150 sch10), 2 m between rack take-offs, one K = 0.5 tee loss per segment (assumed). No elevation changes.
3. Rack branch: 3 m hose ID 38.1 mm, K = 4 for fittings, K = 2 for rack manifold, QD pair 20 kPa at 150 L/min.
4. Cold plate: 35 kPa at 4 L/min per plate, exponent 1.8, 36 plates per rack in parallel with identical flow split. Dp-flow curves are used as given with no viscosity correction.
5. CDU primary-side HX 60 kPa at 1500 L/min (n = 1.85), strainer included.
6. Pump curve through (0, 380), (750, 335), (1500, 250), (2250, 100) L/min–kPa, quadratic fit. Not from a vendor.
7. Pressurisation point (expansion vessel) at pump suction, 2 bar abs.
8. Blocked branch modelled as zero flow; a stopped pump is a quadratic resistance (no check valve).

## Thermal

- Thermal (`thermal.py`): rack coolant ΔT = P/(ṁ·cp); adiabatic mixing at the return header; CDU heat exchanger by effectiveness-NTU (counterflow) with pump shaft heat added to the fluid; cold-plate resistance R = R_cond + R_conv,ref·(q/q_ref)^n referenced to the plate coolant *outlet* temperature; chip temperature per rack; fluid properties re-evaluated at the mean loop temperature (hydraulics ⇄ thermal fixed-point iteration, converges in 2–3 passes).

### Results with ASSUMED component data (100 kW per rack, facility water 30 °C at 1800 L/min, CDU UA = 170 kW/K)

| Case | TCS supply [°C] | TCS return [°C] | Facility out [°C] | HX ε | CDU duty [kW] | Max chip [°C] |
|---|---|---|---|---|---|---|
| Direct return | 35.8 | 44.1 | 38.1 | 0.595 | 1010 (incl. 9.8 pump) | 79.7 |
| Reverse return | 35.8 | 44.1 | 38.1 | 0.595 | 1010 | 79.6 |
| Direct, rack 4 blocked | 35.1 | 42.9 | 37.3 | 0.609 | 910 | 77.3 (rack 4: **no flow, unprotected**) |

Rack ΔT is 8.2–8.4 K. The blocked-rack row looks better only because the blocked rack's 100 kW is no longer in the loop; that rack is
flagged as having no cooling, and the model makes no claim about how fast it overheats (that needs the transient step).

![chip temperatures](results/rack_temperatures.png)

Thermal checks: rack ΔT against P/(ρQ·cp); loop energy balance closes (CDU duty = IT load + pump heat, same on TCS side, ε-NTU side and facility side);
ε-NTU limits (Cr→0, Cr=1, NTU→∞) and ε-NTU duty = UA·LMTD; chip temperature against hand formula; blocked-rack handling.

### Thermal assumptions

1. **Illustrative default case** (`ThermalConfig()` / `LoopConfig()` defaults, used by `run_thermal.py` and the results above; the studies and everything after them use the datasheet-calibrated case instead, see below): CDU plate HX is counterflow with UA = 170 kW/K (assumed); facility water 30 °C, 1800 L/min; pump shaft power (hydraulic power / 0.60) heats the fluid upstream of the HX; headers and hoses are adiabatic; the 36 plates in a rack share flow and load equally; chip temperature uses the plate-outlet coolant temperature (conservative); R_cond = 0.006 K/W, R_conv,ref = 0.008 K/W at 4 L/min per plate; case limit 85 °C is a placeholder. The coolant is liquid single-phase PG25 throughout.
2. **Datasheet-calibrated case** (`datasheet_configs()`, used by the studies, transients, ROMs, estimator, MPC and Monte Carlo): UA = 258 kW/K fitted to Vertiv's planning-guide example (5 K approach at 1000 kW with 1021 L/min primary and 1200 L/min secondary water); facility water 32 °C at 1200 L/min (primary flow unpublished, Cr ≈ 1 assumed); 72 plates per rack (one per GPU, ASSUMED); pump heat = hydraulic power / 0.36 (hydraulic over maximum electrical power at the nominal point, an upper bound); plate resistance from the Cu/CuW literature bounds with flow exponent −0.8 (ASSUMED); 121.5 kW liquid per rack. Chip temperatures are reported as estimates; a chip limit (ASSUMED 90 °C throttling) is applied only in the operating map. Sources and the calibration checks are under *Calibration and validation against published data*.

## Calibration and validation against published data

Sources and quoted numbers are in `src/coldplate_loop/published.py`. "Calibrated" means the model was fitted to that number, so agreement proves nothing;
"check" means the model was compared with a number it was not fitted to. The calibrated configuration is `datasheet_configs()`; the pump speed is set by `control.py`.

| Item | Published | Model | Status |
|---|---|---|---|
| Vertiv XDU1350 external dp, nominal | 244 kPa at 1200 L/min (2 pumps running, third as spare: N+1) | 244 kPa | calibrated |
| Vertiv XDU1350 external dp, maximum | 198 kPa at 1800 L/min (all 3 pumps running, no spare: N) | 198 kPa | calibrated |
| XDU1350 heat exchanger, planning-guide example (SL-70618) | 1000 kW, 17 °C primary water at 1021 L/min, 1200 L/min secondary, 22 °C secondary supply (5 K approach) | UA = 258 kW/K reproduces 5.00 K | calibrated |
| XDU1350 heat exchanger, nominal rating | 1368 kW at 4 K approach, 32 °C facility water, primary flow not stated | reached with about 1450 L/min primary flow (the earlier Cr = 1 reading gave UA = 342 kW/K and 4.08 K on the guide's example) | check: consistent with a higher rating flow |
| XDU1350 heat exchanger, maximum | 2912 kW at 8 K approach, 1800 L/min secondary | reached with about 2600 L/min primary flow | check (primary flow unpublished) |
| Rack dp vs flow, Lenovo GB300 NVL72 Table 27 | 5 points: 59 L/min at 2.3 psi up to 177 L/min at 18.4 psi | power law, exponent 1.90, every point within 1.4 % | calibrated |
| Lenovo table, internal consistency | required flow at 25, 30, 35, 40, 45 °C supply | all five rows imply the same return temperature, 54.6–55.0 °C, for 121.5 kW (90 % of 135 kW) in water | check: supports the approximate 90 % liquid fraction |
| XDU1350 against the Lenovo requirement | CDU data and rack data come from different documents | 10 racks need 30 % pump speed at 25 °C supply up to 87 % at 45 °C; never above 100 % | check |
| Controlled baseline, return temperature | none for GB300 | 55.3 °C | consistent with the table-implied ~55 °C |
| CDU duty vs rated point | 1368 kW at 4 K approach (a selection point, not a limit) | 1216 kW (10 racks plus 1.3 kW pump heat) | check: below rated point |
| Pump heat | max 13.7 kW electrical (2 pumps, max flow) | 1.3 kW at 43 % speed (all electrical input assumed to reach the coolant) | upper bound |
| Cold-plate chip-to-coolant R | 7.6 (Cu) to 10.4 (CuW) K/kW, 1 kW chip, ~3 L/min, TIM included (lab plates) | used as bounds | input, not a check |

Controlled baseline (10 racks, 121.5 kW liquid each, 32 °C facility water): the pump runs at 43 % speed so that the worst rack gets Lenovo's flow, 864 L/min total (86.4 per rack on average), rack dp 32.6 kPa, TCS supply 34.2 °C, return 55.3 °C, rack ΔT 21 K, CDU duty 1216 kW.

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
2. **Primary (facility) flow of the XDU1350 is not published.** 1200 L/min is assumed. It matters: the facility-temperature limit moves by about 3 K between 1200 and 1800 L/min, and by much more below 1000 L/min (*Steady studies*, study 5).
3. **Heat-exchanger UA is held constant with flow**, but the flow ranges from about half to 1.5 times nominal. Sensitivities use a two-film model, each side's film coefficient ∝ its own flow^0.4-0.5, pinned to the rating at 1200 L/min on both sides; the exponent and the 50/50 film split are assumed.
4. **Cold plates.** R is published only near 3 L/min for one 1 kW chip class on lab plates. The model flows are 0.8 to 2.5 L/min per plate (below the 1.7–3.8 L/min tested range), the flow exponent (−0.8) and the 72 equal plates per rack are my assumptions,
   so the chip temperatures (60.9 °C with Cu, 70.7 °C with CuW at baseline) are extrapolated estimates. A chip limit is applied only in the operating map (an ASSUMED 90 °C throttling point). The published cold-plate dp is not used (the whole-rack curve replaces it).
5. **Pump speed control.** The XDU1350 curve is one quadratic through two points at different pump counts (2 running with a spare, and all 3 running), scaled by the affinity laws to part speed; the datasheet has no part-speed data. Any result above 1200 L/min therefore assumes all three pumps are running, with no spare; `keep_spare=True` applies the 1200 L/min cap (35.6 °C facility limit). The control law itself (flow follows Lenovo's requirement at the current supply temperature) is my assumption of how a CDU is operated.
6. **Quick disconnects.** CPC UQD04 lists Cv ≈ 1.32 but is a small coupling with no readable dp curve and no stated fluid; not used.
7. **History.** An earlier revision of this repo had no published rack dp and, to hold 120 L/min per rack on the XDU1350 curve, carried about 216 kPa of unsourced rack resistance. The Lenovo table (about 59 kPa at 119 L/min) shows that was an artefact; it was removed.
8. **Facility fluid.** The facility side is modelled as water; Vertiv rates it with 20 % glycol, which carries about 3 % less heat per litre (issue #40).

## Pump control

The pump speed is set so the total flow equals 10 × the flow Lenovo requires at the current supply temperature
(`control.py`). Supply temperature depends on flow and flow on supply temperature, so the controlled state is a fixed
point; `solve_controlled` climbs from the facility temperature to the first sign change and returns the lowest
solution (issues #12, #25). The pump speed for a target flow comes from one network solve at that flow and the pump
curve's quadratic (issue #22).

The *Hydraulics* figures use the first, ASSUMED pump curve at full speed. With the published-data configuration
(XDU1350 curve through its two rating points, Lenovo rack curve, PG25 at 41 °C), the controller runs the pump
at 43 % to deliver the 864 L/min that gives the worst rack Lenovo's flow at the 34.2 °C baseline supply; by the affinity
laws that is about 0.43³ ≈ 8 % of full-speed hydraulic power:

| Pump speed | Total flow [L/min] | Pump rise [kPa] | Per rack [L/min] |
|---|---|---|---|
| 43 % (controlled baseline; the exact 43.3 % gives 864 L/min) | 858 | 33 | 85.8 |
| 60 % | 1210 | 64 | 121.0 |
| 80 % | 1629 | 112 | 162.9 |
| 100 % | 2051 | 173 | 205.1 |

![pump speeds vs system curve](results/pump_speeds_vs_system_curve.png)

The pump controller's fixed point drawn the same way: the flow Lenovo asks for at each supply temperature
(demand) against the supply the loop produces when that flow is pumped (response). The crossing is the
operating point. At about 215 kW/rack the curves cross three times (near 39.4, 41 and 44 °C); the solver returns the lowest (issue
#25). The right-hand panel of the figure is drawn at 278.955 kW/rack, the load of issue #25, which with the
calibrated heat exchanger is already past the tipping point.

![flow vs supply temperature](results/flow_vs_supply_temperature.png)

![flow vs supply temperature, many cases](results/flow_vs_supply_temperature_cases.png)

Each panel draws the Lenovo flow demand against the supply temperature the loop produces at each flow. Where
they cross is the operating point. As load rises (left) the crossing slides up the demand curve until, at about
**220.6 kW per rack** (32 °C facility water), the low crossing disappears and the operating point jumps from 40.0 to
45.2 °C: past the 40 °C row of the Lenovo table the demand rises faster than the loop's response. From about 215 kW
per rack up to the jump there is more than one crossing; the solver returns the lowest. This is 1.8 times the design
load and above Lenovo's peak rack power, but inside the CDU's 2912 kW maximum: the heat-exchanger calibration (#44)
moved it down from about 300 kW.

## Cold plates and CFD

### Correlation-based cold plates

`coldplate.py` is a parallel-microchannel copper plate built from textbook laminar-duct correlations: Shah–London friction factor and Nusselt number for a rectangular duct (uniform-flux boundary condition), channel-wall fin efficiency, base conduction, the published TIM resistance, and assumed inlet/outlet losses (K = 1.5). The two geometric unknowns (channel width = fin thickness, channel height) are calibrated so that in water at the article's 3 L/min the plate reproduces the published dp of 4.15 kPa and comes as close as the geometry allows on R_in (issue #58: with the full 1/(ṁcp) caloric term removed, the implied outlet-referenced 2.8 K/kW sits at the TIM + base floor, so the Cu fit stops at ≈ 8.3 vs 7.6 K/kW — conservative — while CuW still matches both values exactly). Only that point is data; the flow dependence is what the correlations say. Entrance effects are neglected (conservative for heat transfer, optimistic for dp). This is **not CFD**: it cannot see maldistribution, pin-fin wakes or hot spots. A 2D CFD check of the pin-fin variant follows below.

What it changed in the loop model (`datasheet_configs(plate_source="channel")`):

1. **Laminar flow means the plate-to-outlet resistance does not fall with flow.** Nu is constant in fully developed laminar flow, so h and R_conv are flow-independent (fitted exponent 0.00 over 0.5–3 L/min). My earlier R ∝ q^−0.8 was a turbulent-pipe (Dittus–Boelter) scaling and does not apply at Re ≈ 70–275. The flow dependence of chip temperature comes only through the coolant temperature rise, which the loop model already carries.
2. **The published R is inlet-referenced.** The 7.6 K/kW includes the full caloric term 1/(ṁcp) = 4.8 K/kW at 3 L/min; the loop model references chips to the rack *outlet*, so the outlet-referenced value is 2.8 K/kW (issue #58 — an earlier version removed only half the caloric term and referenced chips to the mean coolant temperature, which let the correlation plates predict a chip *below* the coolant outlet and kept the transient model from having the steady state as a fixed point).
3. **PG25 instead of water** raises R_out by 11 % (lower conductivity) and dp by 33 % (higher viscosity) at the same flow. Plate dp scales ∝ q (laminar), not q^1.8.

Effect on the baseline (10 racks, 121.5 kW, 32 °C facility water; loop temperatures unchanged, rack outlet 55.3 °C):

| Plate description | Hottest chip estimate |
|---|---|
| Published R, caloric term separated, film part scaled with q^−0.8 (`plate_source="literature"`, pessimistic) | 63.0 °C (Cu) to 72.8 °C (CuW) |
| Laminar microchannel plate calibrated to the same point, in PG25 (`plate_source="channel"`; Cu fit ≈ 9 % conservative on R_in, see above) | 61.6 °C (Cu) to 65.9 °C (CuW) |
| Pin-fin plate, Žukauskas crossflow correlation, calibrated to the same point, in PG25 (`plate_source="pinfin"`; h ∝ Re^0.4, resistance exponent ≈ −0.25; CuW fitted as a conductivity of 108 W/m·K) | 60.5 °C (Cu) to 65.5 °C (CuW) |

The literature bound remains the most conservative of the three; all three are kept and labelled, and all put the hottest chip above the rack outlet (issue #58).

### 2D CFD check of the pin-fin correlation (OpenFOAM)

![pin-fin CFD](results/cfd_pinfin_nusselt.png)

A 2D OpenFOAM slice through 16 rows of the calibrated pin bank (details and limits in
[cfd/pinfin_cell/README.md](cfd/pinfin_cell/README.md)). At the lab test point (Re 301: water, 3 L/min per plate; the loop itself runs at Re ≈ 84 in PG25) the Zukauskas correlation used
by the model is about 20 % above the 2D CFD (Nu 19.6 against 15.5 on the finest of three meshes), and the gap does
not close with refinement (the mesh study is not fully converged: Nu still falls about 4 % per halving of the wall cell). The flow dependence is close (Nu ~ Re^0.34 in the CFD, Re^0.40 in the correlation). Since
the plate is calibrated to the published resistance, the correlation sets how resistance changes with flow, not its
level. The CFD pressure drop (49 Pa per row, about 3.0 kPa for a 75 mm plate) is the right size against the
published 4.15 kPa, an independent check on the fitted pin diameter. At Re 600 the pin wakes shed and the steady 2D
model no longer applies. Open points are in issue #35.

## Steady studies

Published-data loop: 10 racks, XDU1350 pump curve, Lenovo GB300 NVL72 rack curve, 121.5 kW liquid per rack, reverse return, 32 °C facility water unless varied. The pump speed holds the rack flow Lenovo requires at the current TCS supply temperature.
Limits are the sourced ones only: TCS supply ≤ 45 °C (Lenovo), pump speed ≤ 100 %, CDU duty ≤ 2912 kW (XDU1350 published maximum). The 1368 kW figure is the rated point at a 4 K approach, not a limit: in the UA model the capacity at a given approach does not depend on the temperature level, so what limits capacity at warm facility water is the 45 °C supply limit. Chip temperatures are reported as extrapolated estimates (Cu to CuW lab-plate bounds); no chip limit is applied, except the ASSUMED 90 °C throttling point in the operating map (study 4).
Raw data in `results/*.csv`. `scripts/run_studies.py` regenerates studies 1-3 (a few minutes); studies 4 and 5 have their own scripts (`run_operating_map.py`, `run_facility_flow.py`).

### 1. Liquid load sweep

| Liquid load per rack [kW] | Rack ΔT [K] | TCS return [°C] | Chip estimate, Cu to CuW plate [°C] | CDU duty [kW] | Pump speed |
|---|---|---|---|---|---|
| 40 | 7.5 | 40.0 | 41.9 to 45.3 | 401 | 40 % |
| 80 | 14.5 | 47.7 | 51.4 to 58.1 | 801 | 42 % |
| 120 | 20.9 | 55.0 | 60.5 to 70.3 | 1201 | 43 % |
| 140 | 23.9 | 58.5 | 64.9 to 76.1 | 1401 | 44 % |

The requirement is defined at full load, so at part load the flow is more than needed and the return temperature simply scales with load. Duty passes the 1368 kW rated point at about 136.7 kW per rack; that is a reference, not a limit.

CDU capacity derived from the model (`studies.cdu_capacity_kW`: rack power raised until the 45 °C supply limit or the 2912 kW maximum binds):

| Facility water [°C] | 28 | 30 | 32 | 34 | 36 | 38 | 40 |
|---|---|---|---|---|---|---|---|
| Capacity [kW] | 2911 | 2761 | 2207 | 1838 | 1502 | 1164 | 828 |

Up to about 29 °C the published maximum binds; above it the supply limit does. At 37.7 °C the capacity equals the 1216 kW design load, which is the facility-water limit below.

![load sweep](results/study_load.png)

### 2. How warm can the facility water run

| Facility water [°C] | TCS supply [°C] | TCS return [°C] | Approach [K] | Pump speed | CDU duty [kW] |
|---|---|---|---|---|---|
| 20 | 20.5 | 51.3 | 0.5 | 30 % | 1215 |
| 24 | 24.5 | 55.3 | 0.5 | 30 % | 1215 |
| 28 | 29.0 | 55.4 | 1.0 | 35 % | 1216 |
| 32 | 34.2 | 55.3 | 2.2 | 43 % | 1216 |
| 36 | 41.3 | 54.8 | 5.3 | 66 % | 1220 |
| 40 | 47.3 | 57.6 | 7.3 | 87 % | 1226 |
| 44 | 51.3 | 61.6 | 7.3 | 87 % | 1226 |

With the primary flow assumed at 1200 L/min and a constant UA, the highest facility water temperature that keeps the TCS supply at or below 45 °C is **37.7 °C**; the supply limit binds in every variant and the pump never runs out of capacity below it (87 % speed at a 45 °C supply). That point needs 1770 L/min, which is above the 1200 L/min the CDU delivers with a spare pump: it assumes all three pumps are running. Keeping a spare (flow at most 1200 L/min, the highest two-pump rating; the two-pump curve itself is unpublished) caps the facility water at **35.6 °C**, with the spare-pump flow binding. The unpublished facility flow and the HX flow-dependence move the answer:

| Variant | Highest facility water temperature |
|---|---|
| Primary 1200 L/min, UA constant (base) | 37.7 °C |
| Film coefficients ∝ flow^0.4 on both sides (assumed exponent) | 38.0 °C |
| Primary 1800 L/min | 40.5 °C |
| Primary 1800 L/min and film coefficients ∝ flow^0.4 | 41.2 °C |
| Base, keeping a spare pump (flow ≤ 1200 L/min) | 35.6 °C (spare pump binds) |

Read it as roughly 37–41 °C with all three pumps, or about 35.5 °C keeping a spare, not as one number. The heat
exchanger is calibrated to one fully specified example in Vertiv's planning guide; the earlier reading of the 1368 kW /
4 K rating (UA = 342 kW/K) gave about 1 K more on every line. The XDU1350 is rated at 32 °C facility water and its capacity at warmer water is not published.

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

The XDU1350 can meet Lenovo's requirement at every supply temperature in the table, with 13 % of speed in hand at 45 °C, but above about 40 °C supply (more than 1200 L/min) only with all three pumps running. Capping the pump (a stand-in for a degraded pump, or a failed pump in a multi-pump CDU; the datasheet gives no part-speed data) at a 36 °C facility temperature, where about 66 % speed is required (shortfall is for the worst rack):

| Pump speed cap | Total flow [L/min] | Flow shortfall vs requirement | TCS return [°C] | Rack ΔT [K] |
|---|---|---|---|---|
| 100 % | 1345 | 0.0 % | 54.8 | 13.6 |
| 70 % | 1345 | 0.0 % | 54.8 | 13.6 |
| 60 % | 1210 | 3.5 % | 55.5 | 15.1 |
| 50 % | 1002 | 12.3 % | 57.3 | 18.2 |
| 40 % | 796 | 24.7 % | 60.6 | 22.9 |

Caps above the required speed change nothing; below it, flow falls short and the return temperature rises. The 65 °C return figure published for GB200 trays (QCT) is not reached in this range, but it is a different generation and is not used as a limit.

Rack 4 blocked with the pump speed held at 43 % (no re-control): total flow falls from 864 to 809 L/min, the nine surviving racks rise from 86.4 to 89.6–90.2 L/min (about +4 %), return 53.9 °C.
**Rack 4 itself has no flow with 121.5 kW unremoved; the model makes no claim about how fast it overheats** (that needs the transient step).

![failure cases](results/study_failure.png)

### 4. Operating map: load x facility water temperature

`scripts/run_operating_map.py` solves 425 cases per cold-plate description (40-200 kW per rack, 18-42 °C facility
water) with the controller and colours each by the worst limit it reaches: GPU throttling (chip at or above an
ASSUMED 90 °C), pump at 100 %, supply above 45 °C, CDU above its 2912 kW maximum, or within every limit but with no
spare CDU pump (flow above 1200 L/min). It is drawn for two plates: the pin-fin plate (resistance ∝ flow^-0.3, close
to the flow dependence the 2D CFD gives) and the pessimistic literature plate (published R with an assumed
flow^-0.8). Lenovo's rack power is 135 kW (155 kW peak), 121.5 and 139.5 kW to liquid; beyond that the map is
hypothetical and drawn faded.

![operating map](results/operating_map.png)

Reading:

- At about the 121.5 kW design load the loop is within every limit from 18 to 35 °C facility water with a spare pump,
  and up to about 37 °C using all three pumps; above that the 45 °C supply limit is exceeded. This holds for both
  plates, because the limits that bind are on the loop, not the chips.
- **No chip throttling anywhere on the map.** The hottest chip on the whole 40-200 kW grid is 79 °C with the pin-fin
  plate and 85 °C with the pessimistic literature plate, both below the assumed 90 °C throttling point; at the design
  point it is 56 °C (pin-fin) or 61 °C (literature). Load headroom is set by the 45 °C supply limit: at 32 °C facility
  water the supply passes 45 °C between 200 and 220 kW per rack (the tipping point, *Pump control*).
- **Colder facility water barely changes the chips.** Below about 28 °C the Lenovo table asks for less flow (59 L/min
  per rack at 25 °C against 89 at 35 °C) and the plates lose a little performance, but the colder coolant more than
  makes up for it: at 120 kW the hottest chip is 52.5 °C at 25 °C facility water against 54.7 °C at 30 °C (pin-fin),
  and within 0.3 K for the literature plate. An earlier version reported chips up to 5 K hotter at cold water; that
  came from referencing the plate resistance to the outlet instead of the mean coolant temperature (issue #43).

### 5. Facility water flow (unpublished) against the allowed facility temperature

![facility flow](results/facility_flow_limit.png)

The XDU1350 datasheet does not give the primary flow; the baseline assumes 1200 L/min. The allowed facility water
temperature is 25.6 °C at 600 L/min, 37.7 °C at 1200, 40.5 °C at 1800 and 41.6 °C at 2400 with a constant UA. With
the two-film exchanger (each side's film coefficient ∝ its own flow^0.5) it is 25.4, 38.1 and 42.6 °C at 600, 1200
and 2400 L/min: less facility flow now also lowers UA, which takes a little off the low-flow end. Below about
1000 L/min every 100 L/min costs more than 1 K, which is why this parameter dominates the Monte Carlo spread. The
45 °C supply limit binds everywhere (with all three pumps).

### Caveats on the studies

1. Flow follows a control law I assumed (Lenovo's requirement at the current supply temperature). A real CDU may control on pressure or return temperature instead.
2. Lenovo's requirement is for full load, so the load sweep is conservative on flow at part load.
3. Facility flow and UA flow-dependence are unpublished or assumed (table above).
4. Chip temperatures use lab-plate resistance bounds extrapolated below the tested flow range, an assumed flow exponent and 72 equal plates per rack. They are estimates, not GB300 predictions, and are used as a limit only in the operating map (assumed 90 °C).
5. The blocked-branch case holds pump speed; a controller would speed up and raise the survivors' flow further.
6. Results above 1200 L/min of TCS flow assume all three CDU pumps are running (no spare); the operating map marks them and `keep_spare=True` enforces the cap.

## Transients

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
| **Load step 30 → 100 → 30 %**, `lenovo` control | Return rises 39.3 → 55.3 °C, 95 % settled 133 s after the step; flow changes only with the supply temperature (about 1.5 K); hottest plate 60.9 °C, no overshoot. |
| Same, `return_pi` **without** a flow floor | At 30 % load the PI slows the pump to about 10 % to hold the return setpoint; the step up then peaks the plate at 82 °C (against 61 °C with the floor) before flow catches up, and at part load the loop limit-cycles with a period of about 240 s. With the Lenovo floor the response is identical to `lenovo`. Conclusion: return-temperature control needs a flow floor; the gains themselves are not tuned. |
| **Rack 4 blocked** at t = 60 s, pump held | Rack 4 plate heats at 4.0 K/s initially (P/C_plate would be 5.6 K/s; the rest goes into the stuck coolant): +20 K in 6 s, +40 K in 19 s. With a heavier plate assembly (1000 J/K) 1.4 K/s, +20 K in 18 s. Surviving racks 86.4 → 90.2 L/min. **No GPU throttling or shutdown is modelled** in this row, so values beyond a few tens of kelvin are not physical; the result is the time scale, which is seconds, not minutes. The plate-to-stagnant-coolant coupling at no flow is an assumed placeholder (#43). |
| **Pump trip** at t = 60 s, 5 s coast-down | Flow below 10 % in 11.5 s; hottest plate +20 K at 14 s; rack coolant 105 °C after 60 s. Same caveat on throttling. The stored coolant in the headers (766 L) does not help the plates once flow stops. |
| **With GPU throttling** (`TransientConfig(throttle=True)`: power ramps to 10 % between 90 and 100 °C plate, **assumed** band, no vendor curve published) | Blocked rack: plate at 120 °C after 5 min, with the stuck coolant at 116 °C (near the boiling point of PG25 at 2 bar) and 12 kW still going nowhere. Pump trip: plates 113 °C and rack coolant 110 °C after 4 min at 10 % power. Throttling buys minutes instead of seconds; it does not make a no-flow condition stable. |
| **Facility water 32 → 38 °C** step, `lenovo` control | Supply 34.2 → 45.3 °C: 38 °C is above the 37.7 °C limit, and the controller raises the pump from 43 % to its 87 % ceiling (1770 L/min, all three CDU pumps) chasing the requirement at the warmer supply, which widens the approach at constant UA. 95 % settled in 152 s; return almost unchanged (55.3 → 55.5 °C). End state matches the steady facility sweep. |

![load step](results/transient_load_step.png)
![blocked rack](results/transient_blocked_rack.png)
![pump trip](results/transient_pump_trip.png)
![facility step](results/transient_facility_step.png)

### Caveats on the transients

1. Every thermal mass is assumed (plate 300 J/K per GPU, 25 L per rack, 200 L CDU). The blocked-rack and pump-trip time scales are set by the plate mass; the 300 and 1000 J/K cases bracket what a plate assembly plausibly weighs, but nothing here is measured.
2. Plug flow in the headers is approximated by one mixed cell per pipe edge (10 per header), which smears a temperature front over a few cells (numerical dispersion). The CDU-to-last-rack transport time is about 27 s at 864 L/min.
3. GPU throttling is optional and assumed (linear power cut between 90 and 100 °C plate); without it the model heats the plates indefinitely after a blockage or trip. No boiling of stagnant coolant, no pressure effects.
4. The heat exchanger is quasi-steady with constant UA; its metal mass is lumped into the CDU volume.
5. Fluid properties are frozen at the initial mean loop temperature (the steady model re-evaluates them, hence the 0.3 K tolerances in the cross-checks).

## Reduced-order models, estimation and MPC

### Bilinear reduced-order model

`rom.py` identifies a compact model of the loop from the transient simulator's data without using its equations (a non-intrusive ROM, the approach used for thermal digital twins and control). `scripts/run_rom.py` trains and validates it.

- **Data.** 12 open-loop runs of 40 min with random piecewise-constant inputs (load fraction 0.3–1.0, facility water 28–38 °C, commanded pump speed 30–90 %, holds 60–300 s on whole seconds), sampled every second: 28 812 samples. Outputs: TCS supply, TCS return, hottest plate.
- **Model.** z[k+1] = A z[k] + B u[k] + N·(s·y[k], P/s) + c, with z the last d = 5 output vectors (time-delay embedding, order 15 against 43 states in the full model), fitted by ridge least squares. The bilinear terms follow the physics: every balance contains flow × temperature, and the rack ΔT scales with P/flow. Without them (a purely linear DMD-with-control / ARX model) the return-temperature error is three times larger, whatever the order (see `results/rom_order.png`).
- **Stability.** Effective spectral radius 0.976–0.984 across the speed range (stable); the linear block alone is not the dynamics and should not be judged on its own.

| Held-out case | RMSE supply / return / hottest plate [K] | Max error [K] |
|---|---|---|
| Random inputs, new seed | 0.15 / 0.20 / 0.79 | 0.9 / 0.8 / 3.0 |
| Load step 30 → 100 → 30 % at fixed speed | 0.20 / 0.66 / 1.30 | 0.6 / 1.2 / 4.9 (at the step instant) |
| Facility 32 → 38 °C with speed 41 → 78 % | 0.30 / 0.41 / 0.75 | 0.6 / 0.8 / 1.6 |
| **Out of range:** pump commanded to 5 % | 23 / 74 / 42 | diverges |

![ROM validation](results/rom_validation.png)

### Neural-ODE comparison

`rom_neural.py` trains a neural ODE (latent dimension 8, 4 333 parameters, tanh MLP vector field integrated at the 1 s step, encoder from the last 5 outputs; PyTorch, about 2 min on CPU) on the same 12 runs; `scripts/run_rom_neural.py` compares the two on the same held-out cases.

| Held-out case | Bilinear ROM RMSE [K] | Neural ODE RMSE [K] |
|---|---|---|
| Random inputs, new seed | 0.15 / 0.20 / 0.79 | 0.11 / 0.23 / 0.29 |
| Load step at fixed speed | 0.20 / 0.66 / 1.30 | 0.14 / 0.52 / 1.06 |
| Facility step with speed change | 0.30 / 0.41 / 0.75 | 0.29 / 0.81 / 0.42 |
| Out of range: pump to 5 % | 23 / 74 / 42 | 1.5 / 15 / 56 |

![ROM comparison](results/rom_comparison.png)

Reading: the neural ODE is more accurate on the random case and on the plate output, worse on the return temperature in the structured facility step, and degrades more gracefully outside the training range (it still fails on the plate). The bilinear model has 69 coefficients, a known state-space form and provable stability in range; the neural one has none of that. For a control or estimation task the bilinear model is the one to start from; the neural ODE is the better pure predictor. Both inherit every assumption of the full model.

Limits, stated plainly: the ROMs are valid inside the training envelope only (the pump run-down case shows the failure and is why it is in the table); it carries a steady-state bias of up to about 1 K on supply and return and 2 K on the hottest plate at full load (measured on the smaller 6-run test model); the plate output, with a 5 s time constant sampled at 1 s, is the least accurate; and it inherits every assumption of the full model it was trained on. The full model is itself small (0.1 s per 10 min of simulation), so the gain is not speed but a linear state-space form that an estimator or model-predictive controller can use directly.

### State estimation (Kalman filter on the bilinear ROM)

`estimator.py` runs a Kalman filter on the bilinear model (linear time-varying for a known pump speed) with only the supply and return temperatures measured (0.3 K noise); the hottest plate is inferred. On a mismatched plant (two-film UA with film coefficients ∝ flow^0.4, 1800 L/min facility flow) the open-loop model is biased by 1.4–1.6 K; the filter removes the supply and return bias (below 0.02 K) and brings the plate bias from 1.64 to 0.18 K.

The filter carries the model mismatch as a slowly drifting offset on the facility water temperature (a random walk, 0.02 K per step), and the ROM's delay state gets no process noise of its own. The two sensors identify the offset, and the plate follows the model's own dynamics. An earlier version put process noise on the delay state instead. Every measurement update then moved the lagged supply and return values, and the plate row, which combines them with large coefficients of both signs, amplified the 0.3 K sensor noise (issue #46). The offset also absorbs the ROM's own fit error, so its value is a correction, not a diagnosis of the plant. The unmeasured plate gets a small process noise of its own (0.1 K per step): with none, the filter would claim a plate uncertainty of 0.03 K against an actual error of 0.75 K; with it, the filter's own 2σ band holds 93–96 % of the actual plate errors. Because the plate is not measured, this noise does not bring sensor noise back in. Noise levels are tuning choices (ASSUMED).

| Hottest plate, RMSE / bias [K] | Open-loop ROM | Filter, facility offset | Earlier filter, state noise |
|---|---|---|---|
| Matched plant | 0.79 / +0.13 | 0.71 / +0.12 | 2.61 / +0.10 |
| Mismatched plant | 1.88 / +1.64 | 0.87 / +0.18 | 2.68 / +0.66 |

Supply and return RMSE with the filter: 0.09–0.17 K (sensor noise 0.3 K). The plate figures hold across noise seeds (mean over 8 seeds: 0.68 K matched, 0.84 K mismatched). `scripts/run_estimator.py`, figure `results/estimator.png`.

### Model-predictive control (twin in the loop)

`mpc.py` closes the loop: the full nonlinear model is the plant, the Kalman filter on the bilinear ROM is the observer (supply and return sensors, 0.3 K noise; its facility-temperature offset is added to the known facility temperature in the MPC's predictions, so the controller plans with the corrected model), and an MPC chooses the pump speed every second over a 60 s horizon to hold the return at 55 °C, penalise speed changes, and keep the supply under 45 °C and the estimated plate under 85 °C (soft). The speed is bounded to the ROM's training range (30–90 %) and floored at the vendor's flow requirement. `scripts/run_mpc.py`, figure `results/mpc.png`.

Two findings, both more useful than the controller itself:

1. **The first version, without the validity bound and the floor, failed the same way the return-PI did:** at half load it drove the pump to 5 % to hold the return setpoint, where the ROM had never been trained, trusted the ROM's predictions there, and let the plates run away. An optimiser exploits its model exactly where the model is wrong; the ROM's validity range must be a hard constraint.
2. **With the floor active, pump speed has no freedom left.** On a load step the MPC does what the requirement-tracking rule does (return back to 55.5 °C, return-estimate RMSE 0.20 K, hottest plate 61 °C). On a 32 → 38 °C facility step the supply ends at 45.3 °C with the pump at its 87 % ceiling: 38 °C is above the 37.7 °C limit, and no pump speed can meet 45 °C there, because more flow widens the approach while less flow violates the floor. Keeping the limit needs a second actuator on the facility side (water temperature or flow), which is a design conclusion the steady studies could not have stated. The plant keeps its 10 s pump lag, as in training.

![MPC](results/mpc.png)

## Uncertainty (Monte Carlo)

`uncertainty.py` draws the assumed parameters (facility flow 1000–1800 L/min, UA exponent 0–0.5, UA ±10 %, liquid fraction 0.85–0.95, plate exponent −0.8 to 0, plate R over the Cu–CuW bounds; uniform, ranges are judgements) and re-solves the steady model: 80 samples in `scripts/run_uncertainty.py`, evaluated in parallel processes (~3 min on 8 cores, ~12 min serial with `run(n_jobs=1)`); each sample starts from a cleared network warm start, so the results do not depend on the number of processes. A sample whose solve fails is recorded as failed with its reason and the run continues; samples where the loop cannot meet the limits at any facility temperature are counted as infeasible rather than stopping the run.

| Output | 5 % | median | 95 % |
|---|---|---|---|
| Max facility water temperature [°C] | 36.8 | 39.7 | 40.9 |
| Hottest chip at 32 °C facility water [°C] | 55.3 | 60.0 | 68.6 |
| TCS return [°C] | 54.2 | 55.3 | 56.2 |

The facility-water limit is driven almost entirely by the unpublished facility-side flow (rank correlation 0.94); the chip estimate by the plate flow exponent (−0.80), then the plate resistance (0.50) and the liquid fraction (0.37). All three pumps are assumed available in the Monte Carlo. One measurement of the CDU's facility flow would collapse the main uncertainty. In every sample the 45 °C supply limit is the one that binds: none reaches the 2912 kW CDU maximum or runs the pump out of capacity, and none fails or is infeasible.

![uncertainty](results/uncertainty.png)

## Site study: energy and water (Hrazdan)

![Hrazdan](results/climate_energy_hrazdan.png)

`scripts/run_climate_energy.py` with `src/coldplate_loop/climate.py`. Each case runs on two outdoor years. The
**measured** one is the typical meteorological year for the Hrazdan station itself (WMO 377920, 1,761 m, about 90 m
above the town): TMYx 2011-2025 from [Climate.OneBuilding.Org](https://climate.onebuilding.org/WMO_Region_2_Asia/ARM_Armenia/KT_Kotayk/ARM_KT_Hrazdan.377920_TMYx.2011-2025.zip),
typical months picked from NCEI ISD hourly observations with ERA5 gap-filling (2015-2024), hourly dry bulb and
relative humidity in `data/hrazdan_tmyx_2011-2025.csv`. Its hottest hour is 32.5 °C and its mean humidity 71 %.
The **synthesised** years (20 random years from weatherapi.com monthly average highs and lows) are kept for
comparison and drive the sensitivity and flow sweeps; their hottest hour (28-30 °C) is a few kelvin cooler, and
summer and autumn highs come out below the measured ones. Both stay below the station records of 35 °C (2018) and
37.8 °C (1976): a typical year has typical months, not extreme ones. Plant figures are
ASSUMED (`climate.Plant`): dry-cooler approach 6 K, chiller COP 5, fan power 2 % (dry) and 0.8 % (tower) of the
heat at full speed, raised for the thinner air at 1,675 m ([Wikipedia](https://en.wikipedia.org/wiki/Hrazdan); 0.98 kg/m³
at ~22 °C, so fan power x1.5), tower cycles of concentration 4. Below 0 °C outdoors the tower is ASSUMED to run dry
(no evaporation or blowdown); basin heating is not modelled.
The chiller-only option runs mechanical cooling all year: it is an upper bound that no plant in this climate would
use. The fair baseline is a chiller with a waterside economiser: the same dry coil carries the whole load whenever it
can, and the chiller carries all of it otherwise (non-integrated). The dry cooler with trim is the integrated version,
where the coil keeps its share while the chiller trims.

| Facility water | CDU pump | Dry cooler alone suffices | Chiller only | Chiller + economiser | Cooling tower | Dry cooler + trim | Tower water | Tower dry (< 0 °C) / short of target |
|---|---|---|---|---|---|---|---|---|
| **32 °C (baseline), measured year** | 1.4 kW, 44 % | **98.1 % of hours (167 h trim)** | 2180 MWh/yr | **104 MWh/yr** | **50 MWh/yr** | **85 MWh/yr** | **12,820 m3/yr** | 2,480 h / 0 h |
| 32 °C, synthesised years (median of 20) | 1.4 kW, 44 % | 99.6 % of hours (32 h trim, 105 h worst year) | 2180 MWh/yr | 69 MWh/yr | 50 MWh/yr | 64 MWh/yr | 12,040 m3/yr | 2,870 h / 0 h |
| 38 °C, measured year | 10.8 kW, 87 % | 99.95 % (4 h trim) | 2280 MWh/yr | 139 MWh/yr | 133 MWh/yr | 139 MWh/yr | 12,920 m3/yr | 2,480 h / 0 h |
| 38 °C, synthesised years | 10.8 kW, 87 % | 100 % | 2280 MWh/yr | 137 MWh/yr | 133 MWh/yr | 137 MWh/yr | 12,130 m3/yr | 2,870 h / 0 h |

The 38 °C rows are above the 37.7 °C facility limit (supply 45.3 °C); it is kept to show the trend.

Reading (measured year): in Hrazdan's climate a dry cooler covers almost the whole year, 98.1 % of hours; the trim
chiller is needed for 167 warm hours, five times the synthesised-year median, because the measured summer and
autumn are warmer than the monthly averages suggested. Against a chiller plant with an economiser, running the coil
alongside the chiller (dry cooler + trim) saves about 20 MWh a year (19 %); the chiller-only figure is not a saving
any real plant would see. An evaporative tower saves about 35 MWh a year (41 %) over the dry cooler, at the cost of
evaporating about 12,800 m3 of water (1.2 L per kWh of heat, with the tower dry in the ~2,480 sub-zero hours) and
needing freeze protection in winter. The tower reaches its target water temperature in every hour (0 h short), even
with the measured humidity. The synthesised years understate the warm hours: the measured year sits near the
8 K-approach or 4 K-sigma end of the sensitivity table below. Running the
facility water warmer does not pay here: the outdoor air is already cold enough, and warmer water makes the Lenovo
control ask for more flow, so the CDU pump draws about 8 times more (affinity law, power ~ speed^3).
Hrazdan sits at 1,675 m, above the 0-1,524 m altitude range Lenovo states for the rack; the site is a
case study of the plant, not a qualified install location.

**How much the result depends on the assumptions** (`scripts/run_climate_sensitivity.py`, one factor at a time,
32 °C facility water, median of 20 synthetic years):

| Assumption | Value | Dry cooler alone suffices | Trim hours (median / worst year) | Dry cooler + trim | Chiller + economiser |
|---|---|---|---|---|---|
| Dry-cooler approach | 4 K | 99.9 % | 7 h / 29 h | 54 MWh/yr | 56 MWh/yr |
| | **6 K** (baseline) | 99.6 % | 32 h / 105 h | 64 MWh/yr | 69 MWh/yr |
| | 8 K | 98.7 % | 116 h / 233 h | 82 MWh/yr | 101 MWh/yr |
| | 10 K | 96.5 % | 310 h / 433 h | 111 MWh/yr | 163 MWh/yr |
| Day-to-day sigma | 2 K | 99.9 % | 6 h / 26 h | 61 MWh/yr | 62 MWh/yr |
| | **3 K** (baseline) | 99.6 % | 32 h / 105 h | 64 MWh/yr | 69 MWh/yr |
| | 4 K | 99.0 % | 84 h / 203 h | 70 MWh/yr | 82 MWh/yr |

The headline holds: the dry cooler alone covers at least 96.5 % of the year across these ranges. What moves is the
trim chiller, and with it the gap to the economiser plant (2 MWh/yr at a 4 K approach, 52 MWh/yr at 10 K). Relative
humidity (40-70 %) only sets the tower's wet bulb; its fans already run slowly, so tower electricity (50 MWh/yr) and
water do not change at the reported precision, and the tower is never short of its target. The measured typical year
(167 trim hours) falls inside this range, near the 8 K-approach and 4 K-sigma rows; neither it nor the synthetic
years reach the station records (35 °C in 2018, 37.8 °C in 1976), so a hot year would need more trim than shown.

**What the unpublished facility flow costs** (`scripts/run_climate_flow.py`):

![facility flow energy](results/climate_flow_hrazdan.png)

For each facility flow the facility water temperature is found that holds the rack supply at 33 °C (baseline) or
45 °C (limit), and the Hrazdan year is run for the dry cooler with trim chiller. The heat exchanger is the two-film
model (film coefficients ∝ flow^0.5); a constant-UA case is shown for comparison. Less flow needs colder water
(1380 trim-chiller hours at 600 L/min against 84 at 1200); more flow costs primary pumping, ASSUMED to scale with flow
cubed from 4.3 kW at 1200 L/min. The minimum is about **66 MWh/yr at 1000 L/min** for a 33 °C supply (59 MWh/yr with a
constant UA), against 70 MWh/yr at the assumed 1200 L/min, 275 MWh/yr at 600 and 324 MWh/yr at 2400. Holding the
supply at the 45 °C limit costs more every time (123-398 MWh/yr), because the CDU pump runs at its 87 % ceiling. In hours when the outdoor air is at or above the facility water,
the dry-cooler fans are off and the trim chiller carries the whole load. The dry-cooler model sets its
approach on the supply only, so it does not credit the hotter return water at low flow; the low-flow side is
therefore pessimistic.

## Known issues and roadmap

Open issues are tracked on [GitHub](https://github.com/arenchichmanian/coldplate-loop/issues). The ones that bear on
results in this README:

- Hrazdan study: the sensitivity and facility-flow sweeps still run on synthesised years; the main results use one measured typical year, which leaves out hot years (35 °C in 2018).
- **#35** CFD at the lab condition, not the loop condition; mesh not fully converged.
- **#40** facility side modelled as water; Vertiv rates it with 20 % glycol (about 3 % less heat per litre).

Smaller one: #34 (tipping-point precision, a few numbers).

Fixed after an external audit (all results regenerated): #41 the pump now gives the *worst* rack Lenovo's flow, not
the average (+5 % flow); #42 transient segments ended past their end time and were sampled off-grid; #43 the chip
estimate referenced the plate resistance to the outlet temperature, which counted the coolant's temperature rise
twice (chips about 20 K lower now); #44 the heat exchanger UA was read from the rating as if both flows were equal,
and is now fitted to Vertiv's fully specified example (342 → 258 kW/K, facility limit about 1 K lower); #45 docs
and tests updated. Earlier: #39 (spare-pump limit), #30 (operating map plate model), #31 (two-film UA), #33
(freezing check), #36 (results regenerated from a clean commit).

Next steps: measured loop data (facility flow, UA vs flow, plate mass) to replace the main assumptions; the
two-pump CDU curve; a transient 3D conjugate pin-fin cell and a rack-manifold CFD; a measured hourly weather file
for the site study.
