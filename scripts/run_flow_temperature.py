"""Flow vs supply temperature: the controlled loop's fixed point drawn like a pump/system-curve crossing.

Two curves (right axis: the pump speed that delivers each flow):
  demand   - total flow Lenovo asks for at each supply temperature (10 x the GB300 table)
  response - supply temperature the loop actually produces when that total flow is pumped
Where they cross, the flow asked for gives back the supply it was asked at: the operating point
that solve_controlled finds. At high load the curves cross more than once (issue #25).

Usage:  python scripts/run_flow_temperature.py
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from results_io import save_fig

from coldplate_loop.calibration import datasheet_configs, required_rack_flow_Lpm
from coldplate_loop.control import solve_controlled, solve_thermal, speed_for_total_flow
from coldplate_loop.fluids import coolant

cfg0, th0 = datasheet_configs("Cu_diamond_pin")
T_FWS = 32.0
# Get the calibrated baseline supply (facility water at 32 C)
c_base = solve_controlled(cfg0, th0)
T_base = c_base.thermal.T_sup
print(f"Calibrated baseline supply at 32 C facility water: {T_base:.2f} C")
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
save_fig(fig, "flow_vs_supply_temperature.png", dpi=150)
print("wrote results/flow_vs_supply_temperature.png")


# --- many cases: a family of response curves for several loads and several facility temperatures ---
def response(th, Qs):
    """Supply temperature the loop settles at for each pumped total flow (nan where the pump cannot)."""
    out, T_guess = [], th.T_fws_in + 4.0
    for Q in Qs:
        for _ in range(2):
            c = replace(cfg0, fluid=coolant(cfg0.fluid.name, T_guess + 8.0))
            speed, ok = speed_for_total_flow(c, Q)
            T_guess = solve_thermal(replace(c, pump=replace(c.pump, speed=speed)), th).T_sup
        out.append(T_guess if ok else np.nan)
    return np.array(out)


families = [
    ("load per rack, 32 C facility water", "kW/rack",
     [replace(th0, T_fws_in=32.0, rack_power_kW=P) for P in (60.0, 121.5, 180.0, 240.0, 278.955, 320.0)],
     lambda t: t.rack_power_kW),
    ("facility water temperature, 121.5 kW/rack", "C facility",
     [replace(th0, T_fws_in=T, rack_power_kW=121.5) for T in (24.0, 28.0, 32.0, 35.0, 37.0, 38.77)],
     lambda t: t.T_fws_in),
]
Qs = np.linspace(450.0, 2040.0, 40)
T = np.linspace(20.0, 50.0, 300)
demand = [cfg0.n_racks * required_rack_flow_Lpm(t) for t in T]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
for ax, (title, unit, ths, val) in zip(axes, families):
    ax.plot(T, demand, color="k", lw=2.5, label="demand (Lenovo flow)")
    cmap = plt.get_cmap("viridis")
    print(title)
    for i, th in enumerate(ths):
        col = cmap(i / (len(ths) - 1))
        ax.plot(response(th, Qs), Qs, color=col, lw=1.5, label=f"{val(th):g} {unit}")
        r = solve_controlled(cfg0, th)
        q_op = cfg0.n_racks * required_rack_flow_Lpm(r.thermal.T_sup)
        ax.plot(r.thermal.T_sup, q_op, "o", color=col, mec="k", ms=7, zorder=5)
        print(f"  {val(th):8g} {unit}: {r.thermal.T_sup:6.2f} C, {q_op:5.0f} L/min, pump {r.speed:4.0%}")
    ax.axvline(45.0, color="C3", ls=":", lw=1)
    ax.text(45.2, 520, "45 C limit", rotation=90, fontsize=8, color="C3", va="bottom")
    ax.set(title=f"Varying {title}", xlabel="TCS supply temperature [C]", xlim=(20.0, 50.0), ylim=(500, 2000))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left", title="response at", title_fontsize=8)
    sp = np.array([speed_for_total_flow(replace(cfg0, fluid=coolant(cfg0.fluid.name, T_base + 8.0)), q)[0] for q in Qs]) * 100
    sec = ax.secondary_yaxis("right", functions=(lambda q, sp=sp: np.interp(q, Qs, sp),
                                                 lambda v, sp=sp: np.interp(v, sp, Qs)))
    sec.set_ylabel("Pump speed [%] (at calibrated baseline supply)")
axes[0].set_ylabel("Total TCS flow [L/min]")
fig.suptitle("Control fixed point: dots = operating points the solver returns", fontsize=10)
fig.tight_layout()
save_fig(fig, "flow_vs_supply_temperature_cases.png", dpi=150)
print("wrote results/flow_vs_supply_temperature_cases.png")
