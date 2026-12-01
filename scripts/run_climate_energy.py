"""Hrazdan, Armenia: how many hours dry coolers alone can supply the facility water, and the yearly
electricity and water of four plant options (chiller only / chiller with waterside economiser / open cooling
tower / dry cooler with trim).

All plant figures are ASSUMED (climate.Plant); the outdoor year is synthesised from monthly averages
(20 random years). Usage:  python scripts/run_climate_energy.py
"""

import csv
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coldplate_loop import published as pub
from coldplate_loop.calibration import datasheet_configs
from coldplate_loop.climate import Plant, annual, synthetic_year
from coldplate_loop.control import solve_controlled

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
plant = Plant()
cfg, th = datasheet_configs("Cu_diamond_pin")
years = [synthetic_year(seed=s) for s in range(20)]

rows = []
for T_fws in (32.0, 38.0):                     # baseline design, and close to the 38.8 C limit
    c = solve_controlled(cfg, replace(th, T_fws_in=T_fws))
    Q_kW, pump_kW = c.thermal.Q_hx_W / 1e3, c.thermal.Q_pump_W / 1e3
    res = [annual(T, Q_kW, T_fws, pump_kW, plant) for T in years]
    med = {k: float(np.median([r[k] for r in res])) for k in res[0]}
    rng = {k: (float(np.min([r[k] for r in res])), float(np.max([r[k] for r in res]))) for k in ("dry_trim_h",)}
    med["dry_trim_h_max"] = rng["dry_trim_h"][1]
    med["cdu_pump_kW"] = pump_kW
    med["dry_free_h_frac"] = 1 - med["dry_trim_h"] / 8760
    rows.append(med)
    print(f"facility water {T_fws:.0f} C: duty {Q_kW:.0f} kW, CDU pump {pump_kW:.2f} kW "
          f"(speed {c.speed:.0%}), dry-cooler-only hours {med['dry_free_h_frac']:.2%} "
          f"(trim needed {med['dry_trim_h']:.0f} h median, {med['dry_trim_h_max']:.0f} h worst of 20 years)")
    print(f"   electricity MWh/yr: chiller {med['chiller_MWh']:.0f}, economiser {med['econ_MWh']:.0f}, tower {med['tower_MWh']:.0f}, "
          f"dry cooler {med['dry_MWh']:.0f};  tower water {med['tower_water_m3']:.0f} m3/yr "
          f"(WUE {med['WUE_tower_L_per_kWh']:.2f} L/kWh)")

with open(OUT / "climate_energy_hrazdan.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1.2, 1.2]))
T = np.sort(np.concatenate(years))[::-1]
hours = np.arange(1, len(T) + 1) / len(years)
a1.plot(hours, T, color="C0")
for T_fws, col in ((32.0, "C1"), (38.0, "C3")):
    lim = T_fws - plant.approach_K
    a1.axhline(lim, color=col, ls="--", lw=1)
    a1.text(9000, lim + 0.4, f"dry cooler alone OK below {lim:.0f} C (water {T_fws:.0f} C)", fontsize=7.5,
            color=col, ha="right")
a1.axhline(pub.HRAZDAN["recent_record_high_C"], color="0.5", ls=":", lw=1)
a1.text(9000, pub.HRAZDAN["recent_record_high_C"] + 0.4, "station record 35 C (2018)", fontsize=7.5, color="0.4", ha="right")
a1.set(xlabel="Hours per year at or above", ylabel="Outdoor dry bulb [C]", xlim=(0, 8760), ylim=(-20, 40),
       title="Hrazdan: synthesised outdoor temperature")
a1.grid(alpha=0.3)

labels = ["chiller\nonly", "chiller +\neconomiser", "cooling\ntower", "dry cooler\n(+ trim)"]
x = np.arange(4)
for k, (r, col) in enumerate(zip(rows, ("C1", "C3"))):
    a2.bar(x + (k - 0.5) * 0.38, [r["chiller_MWh"], r["econ_MWh"], r["tower_MWh"], r["dry_MWh"]], 0.38, color=col,
           label=f"facility water {r['T_fws_C']:.0f} C")
a2.set_xticks(x, labels)
a2.set(ylabel="Electricity [MWh/yr], log scale", title="Cooling-plant electricity (ASSUMED plant)", yscale="log")
a2.legend(fontsize=8)
a2.grid(alpha=0.3, axis="y")

a3.bar(x, [0.0, 0.0, rows[0]["tower_water_m3"] / 1e3, 0.0], color=["0.6", "0.6", "C0", "0.6"])
a3.set_xticks(x, labels)
a3.set(ylabel="Water [thousand m3/yr]", title="Water evaporated + blown down")
for i, v in enumerate([0.0, 0.0, rows[0]["tower_water_m3"], 0.0]):
    a3.text(i, v / 1e3 + 0.3, f"{v:,.0f} m3", ha="center", fontsize=8)
a3.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(OUT / "climate_energy_hrazdan.png", dpi=150)
print("wrote results/climate_energy_hrazdan.png and .csv")
