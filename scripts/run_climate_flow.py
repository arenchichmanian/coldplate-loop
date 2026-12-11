"""Hrazdan: what the unpublished facility water flow costs in plant electricity over a year.

For each facility (primary) flow, finds the facility water temperature that holds the rack supply at a
target, then runs the Hrazdan year (climate.annual) for a dry cooler with trim chiller. Less flow means
colder facility water for the same rack supply (fewer free-cooling hours, harder-working fans); more flow
means more primary pumping (affinity law: power ~ flow^3 against the same piping, ASSUMED 4.3 kW at
1200 L/min). Two targets: the calibrated baseline supply (~34.4 C with PG20), and the 45 C limit.
The CDU exchanger is the two-film model with h ~ flow^0.5 on each side (issue #31), so less facility flow also
lowers UA; the constant-UA case is shown for the baseline target for comparison.

Usage:  python scripts/run_climate_flow.py   (about 3 minutes)
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from results_io import save_fig, write_csv_dicts

from coldplate_loop.calibration import datasheet_configs
from coldplate_loop.climate import Plant, annual, synthetic_year
from coldplate_loop.control import solve_controlled
from coldplate_loop.studies import bracketed_root

cfg, th0 = datasheet_configs("Cu_diamond_pin")
years = [synthetic_year(seed=s) for s in range(20)]
base = Plant()
flows = np.arange(600.0, 2401.0, 200.0)

# Get the calibrated baseline supply (facility water at 32 C)
c_base = solve_controlled(cfg, th0)
T_base = c_base.thermal.T_sup
print(f"Calibrated baseline supply at 32 C facility water: {T_base:.2f} C")

rows = []
for target, n_ua in ((T_base, 0.5), (45.0, 0.5), (T_base, 0.0)):
    for F in flows:
        th = replace(th0, fws_flow_Lpm=float(F), UA_flow_exponent=n_ua)
        T_fws, status = bracketed_root(
            lambda T: target - solve_controlled(cfg, replace(th, T_fws_in=T), warn=False).thermal.T_sup,
            10.0, target, xtol=0.01)
        if status != "ok":
            continue
        c = solve_controlled(cfg, replace(th, T_fws_in=T_fws))
        if not c.converged:                                         # do not report a non-converged point (#45)
            print(f"supply {target:.0f} C, flow {F:5.0f} L/min: not converged, skipped")
            continue
        plant = replace(base, primary_pump_kW=base.primary_pump_kW * (F / 1200.0) ** 3)
        res = [annual(T, c.thermal.Q_hx_W / 1e3, T_fws, c.thermal.Q_pump_W / 1e3, plant) for T in years]
        med = {k: float(np.median([r[k] for r in res])) for k in ("dry_MWh", "dry_trim_h", "dry_trim_MWh")}
        fan = med["dry_MWh"] - med["dry_trim_MWh"] - (plant.primary_pump_kW + c.thermal.Q_pump_W / 1e3) * 8.76
        row = dict(target_supply_C=target, UA_exponent=n_ua, fws_flow_Lpm=F, T_fws_C=T_fws, cdu_pump_kW=c.thermal.Q_pump_W / 1e3,
                   primary_pump_kW=plant.primary_pump_kW, total_MWh=med["dry_MWh"], trim_h=med["dry_trim_h"],
                   trim_MWh=med["dry_trim_MWh"], fans_MWh=fan,
                   pumps_MWh=(plant.primary_pump_kW + c.thermal.Q_pump_W / 1e3) * 8.76)
        rows.append(row)
        print(f"supply {target:.0f} C, UA exp {n_ua:g}, flow {F:5.0f} L/min: facility water {T_fws:5.2f} C, "
              f"trim {row['trim_h']:4.0f} h, total {row['total_MWh']:6.1f} MWh/yr "
              f"(fans {fan:5.1f}, pumps {row['pumps_MWh']:5.1f}, trim {row['trim_MWh']:5.1f})", flush=True)

write_csv_dicts("climate_flow_hrazdan.csv", rows)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
for target, n_ua, col in ((T_base, 0.5, "C0"), (45.0, 0.5, "C3"), (T_base, 0.0, "0.55")):
    r = [x for x in rows if x["target_supply_C"] == target and x["UA_exponent"] == n_ua]
    if n_ua == 0.0:                                             # reference: constant UA
        F = [x["fws_flow_Lpm"] for x in r]
        a1.plot(F, [x["T_fws_C"] for x in r], "--", color=col, lw=1, label=f"supply {T_base:.0f} C, constant UA")
        a2.plot(F, [x["total_MWh"] for x in r], "--", color=col, lw=1, label=f"total, {T_base:.0f} C, constant UA")
        continue
    F = [x["fws_flow_Lpm"] for x in r]
    a1.plot(F, [x["T_fws_C"] for x in r], "o-", color=col, ms=4, label=f"rack supply held at {target:.0f} C")
    a2.plot(F, [x["total_MWh"] for x in r], "o-", color=col, ms=4, lw=2, label=f"total, supply {target:.0f} C")
    a2.plot(F, [x["pumps_MWh"] for x in r], ":", color=col, lw=1.2, label="  pumps (CDU + primary)")
    a2.plot(F, [x["fans_MWh"] + x["trim_MWh"] for x in r], "--", color=col, lw=1.2, label="  fans + trim chiller")
    k = int(np.argmin([x["total_MWh"] for x in r]))
    a2.plot(F[k], r[k]["total_MWh"], "*", color="k", ms=12, zorder=5)
for a in (a1, a2):
    a.axvline(1200, color="0.5", ls=":", lw=1)
    a.grid(alpha=0.3)
a1.set(xlabel="Facility water flow [L/min]", ylabel="Facility water supply needed [C]",
       title="Facility water the CDU needs, by facility flow")
a1.legend(fontsize=8)
a2.set(xlabel="Facility water flow [L/min]", ylabel="Electricity [MWh/yr]", ylim=(0, None),
       title="Hrazdan, dry cooler + trim: yearly electricity (star = minimum)")
a2.legend(fontsize=7, ncol=2)
fig.tight_layout()
save_fig(fig, "climate_flow_hrazdan.png", dpi=150)
print("wrote results/climate_flow_hrazdan.png and .csv")
