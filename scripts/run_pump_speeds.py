"""Calibrated XDU1350 pump curve at several speeds against the datasheet-configuration system curve.

Shows how the affinity laws move the operating point, and where the controlled baseline runs
(32 C facility water, 121.5 kW/rack). Usage:  python scripts/run_pump_speeds.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coldplate_loop import build_tcs_loop, system_curve
from coldplate_loop.calibration import datasheet_configs, required_rack_flow_Lpm
from coldplate_loop.control import solve_controlled
from coldplate_loop.fluids import coolant
from coldplate_loop.loop import LPM

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

cfg, th = datasheet_configs("Cu_diamond_pin")
base = solve_controlled(cfg, th)                                   # controlled baseline
T_sup = base.thermal.T_sup
cfg = replace(cfg, fluid=coolant(cfg.fluid.name, T_sup + 8.0))     # same fluid properties as the controller uses

Q = np.linspace(100.0, 2400.0, 47)                                 # total flow [L/min]
sys_kPa = system_curve(build_tcs_loop(cfg), Q) / 1e3               # loop pressure drop at each flow

speeds = [round(base.speed, 2), 0.6, 0.8, 1.0]
fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.plot(Q, sys_kPa, "k-", lw=2, label="system curve (10 racks open)")
print(f"{'speed':>6s} {'flow L/min':>11s} {'dp kPa':>7s} {'per rack':>9s}")
for s in speeds:
    pump = replace(cfg.pump, speed=s)
    rise = np.array([pump.dp_rise(q * LPM) for q in Q]) / 1e3      # pump curve at speed s (affinity laws)
    ok = rise > 0
    ax.plot(Q[ok], rise[ok], "--" if s != speeds[0] else "-", label=f"pump {s:.0%}")
    sol = build_tcs_loop(replace(cfg, pump=pump)).solve()          # operating point = crossing
    q_op, dp_op = sol.flow_Lpm("pump"), sol.edge_dp("pump") / -1e3
    ax.plot(q_op, dp_op, "o", color="C4" if s == speeds[0] else "0.3", zorder=5)
    print(f"{s:6.0%} {q_op:11.0f} {dp_op:7.0f} {q_op / cfg.n_racks:9.1f}")

need = cfg.n_racks * required_rack_flow_Lpm(T_sup)
ax.axvline(need, color="C4", lw=0.8, ls=":")
ax.annotate(f"Lenovo requirement at {T_sup:.1f} C supply\n= {need:.0f} L/min -> {base.speed:.0%} speed",
            (need, 205), xytext=(8, 0), textcoords="offset points", fontsize=8, color="C4")
ax.set(xlabel="Total flow [L/min]", ylabel="Pressure [kPa]", ylim=(0, None),
       title="XDU1350 pump at several speeds vs loop system curve (PG25)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout()
fig.savefig(OUT / "pump_speeds_vs_system_curve.png", dpi=150)
print("wrote results/pump_speeds_vs_system_curve.png")
