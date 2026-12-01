"""Hrazdan: how robust the plant results are to the three plant/climate assumptions never measured.

One factor at a time around the baseline (dry-cooler approach 6 K, day-to-day sigma 3 K, RH 55 %), 20 synthetic
years each, facility water at 32 C. Usage:  python scripts/run_climate_sensitivity.py
"""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from coldplate_loop.calibration import datasheet_configs
from coldplate_loop.climate import Plant, annual, synthetic_year
from coldplate_loop.control import solve_controlled

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
T_FWS = 32.0
SEEDS = range(20)
SWEEPS = {"approach_K": (4.0, 6.0, 8.0, 10.0), "sigma_K": (2.0, 3.0, 4.0), "rh": (0.40, 0.55, 0.70)}

cfg, th = datasheet_configs("Cu_diamond_pin")
c = solve_controlled(cfg, replace(th, T_fws_in=T_FWS))
Q_kW, pump_kW = c.thermal.Q_hx_W / 1e3, c.thermal.Q_pump_W / 1e3

rows = []
for factor, values in SWEEPS.items():
    for v in values:
        plant = replace(Plant(), **{factor: v}) if factor != "sigma_K" else Plant()
        sigma = v if factor == "sigma_K" else 3.0
        res = [annual(synthetic_year(sigma_K=sigma, seed=s), Q_kW, T_FWS, pump_kW, plant) for s in SEEDS]
        med = {k: float(np.median([r[k] for r in res])) for k in ("dry_trim_h", "dry_MWh", "econ_MWh", "tower_MWh",
                                                                 "tower_water_m3", "tower_short_h")}
        row = dict(factor=factor, value=v, dry_free_h_frac=1 - med["dry_trim_h"] / 8760,
                   dry_trim_h_max=float(max(r["dry_trim_h"] for r in res)), **med)
        rows.append(row)
        print(f"{factor:>10} = {v:<5g}: dry cooler alone {row['dry_free_h_frac']:.2%} of hours "
              f"(trim {med['dry_trim_h']:.0f} h median, {row['dry_trim_h_max']:.0f} h worst), MWh/yr dry {med['dry_MWh']:.0f}, "
              f"economiser {med['econ_MWh']:.0f}, tower {med['tower_MWh']:.0f}; tower water {med['tower_water_m3']:.0f} m3, "
              f"short {med['tower_short_h']:.0f} h")

with open(OUT / "climate_sensitivity_hrazdan.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote results/climate_sensitivity_hrazdan.csv")
