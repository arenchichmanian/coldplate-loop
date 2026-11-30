"""Allowed facility water temperature versus facility water flow (the CDU primary flow is not published).

For each primary flow, raises the facility water temperature until the first limit binds (supply 45 C,
CDU maximum, or pump capacity). Two assumptions for the CDU heat exchanger UA: fixed (as in the
baseline) and UA ~ (TCS flow)^0.5, i.e. the secondary-side film coefficient improving with the
higher TCS flow the controller pumps at warm water (the model's UA_flow_exponent; it does not
scale UA with the facility flow itself, so the benefit of more facility flow shown here comes
only from its larger heat capacity rate). Usage:  python scripts/run_facility_flow.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coldplate_loop.studies import max_facility_temperature

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

flows = np.arange(600.0, 2401.0, 150.0)        # L/min; baseline assumption 1200
rows = []
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for n, style in ((0.0, "-"), (0.5, "--")):
    Ts, binds = [], []
    for q in flows:
        T, b = max_facility_temperature(fws_flow_Lpm=float(q), UA_exponent=n)
        Ts.append(T)
        binds.append(b)
        rows.append(dict(fws_flow_Lpm=q, UA_exponent=n, T_fws_max=T, binding=b))
        print(f"UA exp {n}: {q:6.0f} L/min -> {T:6.2f} C ({b})")
    ax.plot(flows, Ts, style, marker="o", ms=4, label="UA fixed" if n == 0 else f"UA ~ (TCS flow)^{n:g}")
ax.axvline(1200.0, color="0.4", ls=":", lw=1)
ax.text(1215, ax.get_ylim()[0] + 0.3, "baseline assumption\n1200 L/min", fontsize=8, color="0.3")
ax.set(xlabel="Facility (primary) water flow [L/min]", ylabel="Highest allowed facility water supply [C]",
       title="Allowed facility water temperature vs facility flow (121.5 kW/rack, 10 racks)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "facility_flow_limit.png", dpi=150)
with open(OUT / "facility_flow_limit.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote results/facility_flow_limit.png and .csv")
