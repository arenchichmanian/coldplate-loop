"""Operating map: load per rack x facility water temperature, coloured by the worst limit reached.

Two cold-plate descriptions (issue #30): the pin-fin plate (Zukauskas, resistance ~ flow^-0.3, close to the
2D CFD's flow dependence) and the pessimistic literature plate (published R with an assumed flow^-0.8).
Lenovo's rack TDP (135 kW, 155 kW peak) is marked; loads beyond it are hypothetical.

Usage:  python scripts/run_operating_map.py               (about 5 minutes; writes results/operating_map.png/.csv)
        python scripts/run_operating_map.py --plot-only   (redraw from the CSV)
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from coldplate_loop import published as pub
from coldplate_loop.studies import THROTTLE_C, operating_map

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

P = np.arange(40.0, 201.0, 10.0)          # kW per rack (nominal 121.5; TDP 135, peak 155)
T = np.arange(18.0, 42.1, 1.0)            # facility water supply [C]
PLATES = (("pinfin", "pin-fin plate (R ~ flow^-0.3, CFD-consistent)"),
          ("literature", "literature plate (R ~ flow^-0.8, pessimistic)"))
states = ["OK", "OK, no spare pump", "CDU > maximum", "supply > 45 C", "pump at 100 %", "GPU throttling", "not converged"]
colours = ["#4caf50", "#a5d6a7", "#b39ddb", "#ffb74d", "#ef6c00", "#c62828", "#9e9e9e"]
TDP, PEAK = pub.LENOVO_GB300["tdp_kW"] * pub.LENOVO_GB300["liquid_fraction"], 155.0 * pub.LENOVO_GB300["liquid_fraction"]

if "--plot-only" in sys.argv:
    with open(OUT / "operating_map.csv") as fh:
        saved = [{k: (v if k in ("state", "plate_source") else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]
all_rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
for ax, (src, label) in zip(axes, PLATES):
    if "--plot-only" in sys.argv:
        rows = [r for r in saved if r["plate_source"] == src]
    else:
        rows = operating_map(P, T, plate_source=src)
        for r in rows:
            r["plate_source"] = src
    all_rows += rows
    grid = np.full((len(T), len(P)), np.nan)
    chip = np.full_like(grid, np.nan)
    for r in rows:
        i, j = list(T).index(r["T_fws"]), list(P).index(r["P_rack_kW"])
        grid[i, j] = states.index(r["state"])
        chip[i, j] = r["chip_max"]
    dP, dT = P[1] - P[0], T[1] - T[0]
    ax.imshow(grid, origin="lower", aspect="auto", cmap=ListedColormap(colours), vmin=-0.5, vmax=len(states) - 0.5,
              extent=(P[0] - dP / 2, P[-1] + dP / 2, T[0] - dT / 2, T[-1] + dT / 2), interpolation="nearest")
    cs = ax.contour(P, T, chip, levels=[60, 70, 80, 90], colors="k", linewidths=0.7, linestyles="--")
    ax.clabel(cs, fmt="chip %g C", fontsize=7)
    for x, txt, ls in ((TDP, "design = TDP 135 kW x 0.9 liquid", "-"), (PEAK, "peak 155 kW x 0.9", ":")):
        ax.axvline(x, color="k", lw=0.9, ls=ls)
        ax.text(x + 1, T[0] + 0.3, txt, fontsize=7, rotation=90, va="bottom")
    ax.axvspan(PEAK, P[-1] + dP / 2, color="white", alpha=0.35, lw=0)
    ax.plot(121.5, 32.0, "k*", ms=12)
    ax.set(xlabel="Liquid load per rack [kW]", title=label)
    print(label)
    for s in states:
        n = sum(r["state"] == s for r in rows)
        if n:
            print(f"   {s:18s} {n:4d} cases")
axes[0].set_ylabel("Facility water supply [C]")
used = sorted({states.index(r["state"]) for r in all_rows})
handles = [plt.Rectangle((0, 0), 1, 1, color=colours[k]) for k in used]
axes[1].legend(handles, [states[k] for k in used], fontsize=8, loc="lower left", title="worst limit reached")
fig.suptitle(f"Operating map, 10 racks (star = baseline; throttling at chip >= {THROTTLE_C:g} C, assumed; "
             "faded = beyond Lenovo's peak rack power)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "operating_map.png", dpi=150)
with open(OUT / "operating_map.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
    w.writeheader()
    w.writerows(all_rows)
print("wrote results/operating_map.png and .csv")
