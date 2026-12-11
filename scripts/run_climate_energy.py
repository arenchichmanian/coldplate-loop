"""Hrazdan, Armenia: how many hours dry coolers alone can supply the facility water, and the yearly
electricity and water of four plant options (chiller only / chiller with waterside economiser / open cooling
tower / dry cooler with trim).

All plant figures are ASSUMED (climate.Plant). Each case is run on outdoor years synthesised from monthly averages
(20 random years) and on the measured typical year for the Hrazdan station (TMYx 2011-2025, hourly humidity).
Usage:  python scripts/run_climate_energy.py
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from results_io import save_fig, write_csv_dicts

from coldplate_loop import published as pub
from coldplate_loop.calibration import datasheet_configs
from coldplate_loop.climate import Plant, annual, measured_year, synthetic_year
from coldplate_loop.control import solve_controlled
from coldplate_loop.studies import max_facility_temperature

plant = Plant()
cfg, th = datasheet_configs("Cu_diamond_pin")
years = [synthetic_year(seed=s) for s in range(20)]
T_meas, RH_meas = measured_year()

# Facility-water limit with the calibrated model (PG20 facility side)
T_limit, _ = max_facility_temperature()
print(f"Calibrated facility-water limit: {T_limit:.2f} C (PG20 facility side)")

rows = []
for T_fws in (32.0, T_limit):               # baseline design, and at the calibrated limit
    c = solve_controlled(cfg, replace(th, T_fws_in=T_fws))
    if c.out_of_spec_supply:
        print(f"WARNING: T_fws = {T_fws:.1f} C is out of spec (T_sup = {c.thermal.T_sup:.2f} C > 45 C)")
    Q_kW, pump_kW = c.thermal.Q_hx_W / 1e3, c.thermal.Q_pump_W / 1e3
    res = [annual(T, Q_kW, T_fws, pump_kW, plant) for T in years]
    med = {"year": "synthetic (median of 20)", **{k: float(np.median([r[k] for r in res])) for k in res[0]}}
    med["dry_trim_h_max"] = float(np.max([r["dry_trim_h"] for r in res]))
    meas = {"year": "measured (TMYx 2011-2025)", **annual(T_meas, Q_kW, T_fws, pump_kW, plant, rh_pct=RH_meas)}
    meas["dry_trim_h_max"] = meas["dry_trim_h"]
    print(f"facility water {T_fws:.0f} C: duty {Q_kW:.0f} kW, CDU pump {pump_kW:.2f} kW (speed {c.speed:.0%})")
    for r in (med, meas):
        r["cdu_pump_kW"] = pump_kW
        r["dry_free_h_frac"] = 1 - r["dry_trim_h"] / 8760
        rows.append(r)
        print(f"  {r['year']}: dry-cooler-only hours {r['dry_free_h_frac']:.2%} (trim {r['dry_trim_h']:.0f} h, "
              f"worst {r['dry_trim_h_max']:.0f} h); MWh/yr chiller {r['chiller_MWh']:.0f}, economiser "
              f"{r['econ_MWh']:.0f}, tower {r['tower_MWh']:.0f}, dry cooler {r['dry_MWh']:.0f}; tower water "
              f"{r['tower_water_m3']:.0f} m3/yr (WUE {r['WUE_tower_L_per_kWh']:.2f} L/kWh)")

write_csv_dicts("climate_energy_hrazdan.csv", rows)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1.2, 1.2]))
T = np.sort(np.concatenate(years))[::-1]
a1.plot(np.arange(1, len(T) + 1) / len(years), T, color="C0", label="synthesised (20 years pooled)")
a1.plot(np.arange(1, 8761), np.sort(T_meas)[::-1], color="k", lw=1.2, label="measured typical year (TMYx)")
for T_fws, col in ((32.0, "C1"), (T_limit, "C3")):
    lim = T_fws - plant.approach_K
    a1.axhline(lim, color=col, ls="--", lw=1)
    a1.text(9000, lim + 0.4, f"dry cooler alone OK below {lim:.0f} C (water {T_fws:.0f} C)", fontsize=7.5,
            color=col, ha="right")
a1.axhline(pub.HRAZDAN["recent_record_high_C"], color="0.5", ls=":", lw=1)
a1.text(9000, pub.HRAZDAN["recent_record_high_C"] + 0.4, "station record 35 C (2018)", fontsize=7.5, color="0.4", ha="right")
a1.set(xlabel="Hours per year at or above", ylabel="Outdoor dry bulb [C]", xlim=(0, 8760), ylim=(-20, 40),
       title="Hrazdan: outdoor temperature")
a1.legend(fontsize=8, loc="lower left")
a1.grid(alpha=0.3)

labels = ["chiller\nonly", "chiller +\neconomiser", "cooling\ntower", "dry cooler\n(+ trim)"]
x = np.arange(4)
styles = [("C1", None), ("C1", "//"), ("C3", None), ("C3", "//")]
for k, (r, (col, hatch)) in enumerate(zip(rows, styles)):
    a2.bar(x + (k - 1.5) * 0.2, [r["chiller_MWh"], r["econ_MWh"], r["tower_MWh"], r["dry_MWh"]], 0.2, color=col,
           hatch=hatch, edgecolor="white" if hatch else None,
           label=f"{r['T_fws_C']:.0f} C, {'measured' if hatch else 'synthetic'}")
a2.set_xticks(x, labels)
a2.set(ylabel="Electricity [MWh/yr], log scale", title="Cooling-plant electricity (ASSUMED plant)", yscale="log")
a2.legend(fontsize=7.5, title="facility water, year", title_fontsize=7.5)
a2.grid(alpha=0.3, axis="y")

water = [rows[0]["tower_water_m3"], rows[1]["tower_water_m3"]]
a3.bar([0, 1], [v / 1e3 for v in water], color=["C0", "0.2"], width=0.5)
a3.set_xticks([0, 1], ["synthetic\n(median)", "measured\n(TMYx)"])
a3.set(ylabel="Water [thousand m3/yr]", title="Cooling-tower water (32 C facility water)")
for i, v in enumerate(water):
    a3.text(i, v / 1e3 + 0.3, f"{v:,.0f} m3", ha="center", fontsize=8)
a3.grid(alpha=0.3, axis="y")
fig.tight_layout()
save_fig(fig, "climate_energy_hrazdan.png", dpi=150)
print("wrote results/climate_energy_hrazdan.png and .csv")
