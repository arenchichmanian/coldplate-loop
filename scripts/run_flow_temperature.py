"""Flow vs supply temperature: the controlled loop's fixed point drawn like a pump/system-curve crossing.

Two curves (right axis: the pump speed that delivers each flow):
  demand   - total flow Lenovo asks for at each supply temperature (10 x the GB300 table)
  response - supply temperature the loop actually produces when that total flow is pumped
Where they cross, the flow asked for gives back the supply it was asked at: the operating point
that solve_controlled finds. At high load the curves cross more than once (issue #25).

Usage:  python scripts/run_flow_temperature.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coldplate_loop.calibration import datasheet_configs, required_rack_flow_Lpm
from coldplate_loop.control import solve_controlled, solve_thermal, speed_for_total_flow
from coldplate_loop.fluids import coolant

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

cfg0, th0 = datasheet_configs("Cu_diamond_pin")
T_FWS = 32.0
cases = [(121.5, "121.5 kW/rack (baseline)"), (278.955, "278.955 kW/rack (issue #25)")]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (P, title) in zip(axes, cases):
    th = replace(th0, T_fws_in=T_FWS, rack_power_kW=P)

    # demand curve: Lenovo flow requirement vs supply temperature
    T = np.linspace(T_FWS, 50.0, 200)
    demand = [cfg0.n_racks * required_rack_flow_Lpm(t) for t in T]
    ax.plot(T, demand, color="C4", lw=2, label="demand: Lenovo flow at that supply")

    # response curve: pump a given total flow, read the supply temperature the loop settles at
    Qs = np.linspace(450.0, 2040.0, 48)
    T_resp, speeds, T_guess = [], [], T_FWS + 4.0
    for Q in Qs:
        for _ in range(2):                                          # fluid properties follow the supply
            c = replace(cfg0, fluid=coolant(cfg0.fluid.name, T_guess + 8.0))
            speed, ok = speed_for_total_flow(c, Q)
            T_guess = solve_thermal(replace(c, pump=replace(c.pump, speed=speed)), th).T_sup
        T_resp.append(T_guess if ok else np.nan)
        speeds.append(speed)
    ax.plot(T_resp, Qs, color="C0", lw=2, label="response: supply the loop gives at that flow")

    # the operating point solve_controlled returns (lowest crossing)
    r = solve_controlled(cfg0, th)
    q_op = cfg0.n_racks * required_rack_flow_Lpm(r.thermal.T_sup)
    ax.plot(r.thermal.T_sup, q_op, "o", color="C3", ms=8, zorder=5,
            label=f"operating point {r.thermal.T_sup:.1f} C, {q_op:.0f} L/min, pump {r.speed:.0%}")

    ax.axvline(45.0, color="0.4", ls=":", lw=1)
    ax.text(45.2, 650, "end of Lenovo table (45 C)", rotation=90, fontsize=8, color="0.4", va="bottom")
    ax.set(title=f"{title}, {T_FWS:.0f} C facility water", xlabel="TCS supply temperature [C]",
           xlim=(T_FWS, 50.0), ylim=(500, 2000))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    # right-hand axis: pump speed that delivers each total flow (affinity laws on the XDU1350 curve)
    sp = np.array(speeds) * 100.0
    sec = ax.secondary_yaxis("right", functions=(lambda q: np.interp(q, Qs, sp),
                                                 lambda v: np.interp(v, sp, Qs)))
    sec.set_ylabel("Pump speed [%]")
    print(f"{title}: operating point {r.thermal.T_sup:.2f} C, {q_op:.0f} L/min, pump {r.speed:.0%}")
axes[0].set_ylabel("Total TCS flow [L/min]")
fig.tight_layout()
fig.savefig(OUT / "flow_vs_supply_temperature.png", dpi=150)
print("wrote results/flow_vs_supply_temperature.png")
