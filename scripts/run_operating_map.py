"""Operating map: load per rack x facility water temperature, coloured by the worst limit reached.

Usage:  python scripts/run_operating_map.py   (about 6 minutes; writes results/operating_map.png/.csv)
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from coldplate_loop.studies import THROTTLE_C, operating_map

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

P = np.arange(40.0, 301.0, 10.0)          # kW per rack (nominal 121.5)
T = np.arange(18.0, 42.1, 1.0)            # facility water supply [C]
rows = operating_map(P, T)

with open(OUT / "operating_map.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

states = ["OK", "CDU > maximum", "supply > 45 C", "pump at 100 %", "GPU throttling", "not converged"]
colours = ["#4caf50", "#b39ddb", "#ffb74d", "#ef6c00", "#c62828", "#9e9e9e"]
grid = np.full((len(T), len(P)), np.nan)
T_sup = np.full_like(grid, np.nan)
chip = np.full_like(grid, np.nan)
for r in rows:
    i, j = list(T).index(r["T_fws"]), list(P).index(r["P_rack_kW"])
    grid[i, j] = states.index(r["state"])
    T_sup[i, j], chip[i, j] = r["T_sup"], r["chip_max"]

fig, ax = plt.subplots(figsize=(8.5, 5.2))
dP, dT = P[1] - P[0], T[1] - T[0]
ax.imshow(grid, origin="lower", aspect="auto", cmap=ListedColormap(colours), vmin=-0.5, vmax=len(states) - 0.5,
          extent=(P[0] - dP / 2, P[-1] + dP / 2, T[0] - dT / 2, T[-1] + dT / 2), interpolation="nearest")
cs = ax.contour(P, T, chip, levels=[60, 70, 80, 90], colors="k", linewidths=0.7, linestyles="--")
ax.clabel(cs, fmt="chip %g C", fontsize=7)
ax.axvline(121.5, color="k", lw=1)
ax.text(123, T[0], "nominal 121.5 kW", fontsize=8, va="bottom")
ax.plot(121.5, 32.0, "k*", ms=12)
used = sorted({int(g) for g in grid[~np.isnan(grid)].ravel()})
handles = [plt.Rectangle((0, 0), 1, 1, color=colours[k]) for k in used]
ax.legend(handles, [states[k] for k in used], fontsize=8, loc="upper right", title="worst limit reached")
ax.set(xlabel="Load per rack [kW]", ylabel="Facility water supply [C]",
       title=f"Operating map, 10 racks (star = baseline; throttling at chip >= {THROTTLE_C:g} C, assumed)")
fig.tight_layout()
fig.savefig(OUT / "operating_map.png", dpi=150)
for s in states:
    print(f"{s:15s} {sum(r['state'] == s for r in rows):4d} cases")
print("wrote results/operating_map.png and .csv")
