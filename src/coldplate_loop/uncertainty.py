"""Monte Carlo over the ASSUMED parameters of the steady model.

Distributions (uniform unless noted; all ranges are my judgement, stated in the README):
  * facility-side flow of the XDU1350: 1000-1800 L/min (unpublished)
  * heat-exchanger UA flow exponent: 0-0.5 (constant UA to a strong flow dependence)
  * CDU UA at the rating point: published value x (0.9-1.1), for the rating's own tolerance
  * liquid fraction of the rack TDP: 0.85-0.95 (Lenovo says "roughly 90 %")
  * cold-plate flow exponent: -0.8 to 0 (turbulent scaling to laminar channel), with R at 3 L/min
    from the Cu to CuW published bounds (7.6-10.4 K/kW, inlet-referenced, caloric term removed)
Outputs per sample: maximum facility water temperature (studies.facility_limit, the same function as
the headline study: supply <= 45 C, CDU duty <= the 2912 kW published maximum and pump speed <= 100 %,
whichever binds first; with flags for a CDU bind, a pump bind, an infeasible sample and for the pump
running out of capacity at that temperature), then baseline supply, return, pump speed, CDU duty and hottest chip at 32 C
facility water. A sample whose solve fails is recorded as failed (NaN outputs, reason kept) and the
run continues (issue #7). Samples are independent and run in parallel processes (issue #21); each one
starts from a cleared network warm start, so the results do not depend on n_jobs or on sample order.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from . import network
from . import published as pub
from .calibration import datasheet_configs
from .control import solve_controlled
from .fluids import WATER, coolant
from .loop import LPM
from .studies import facility_limit

R_TIM = pub.COLD_PLATE["TIM_K_per_kW"] * 1e-3    # K/W, the published TIM share of the plate resistance


def sample_parameters(n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        R_in = rng.uniform(7.6, 10.4) * 1e-3
        fl = coolant(WATER, 25.0)
        R_cal = 1.0 / (2 * fl.rho * 3.0 * LPM * fl.cp)
        out.append(dict(
            fws_flow_Lpm=float(rng.uniform(1000.0, 1800.0)),
            UA_flow_exponent=float(rng.uniform(0.0, 0.5)),
            UA_factor=float(rng.uniform(0.9, 1.1)),
            liquid_fraction=float(rng.uniform(0.85, 0.95)),
            R_flow_exponent=float(rng.uniform(-0.8, 0.0)),
            R_out_ref=R_in - R_cal,
        ))
    return out


def evaluate(p: dict) -> dict:
    cfg, th = datasheet_configs("Cu_diamond_pin")
    th = replace(th, fws_flow_Lpm=p["fws_flow_Lpm"], UA_flow_exponent=p["UA_flow_exponent"],
                 UA_kW_per_K=th.UA_kW_per_K * p["UA_factor"],
                 rack_power_kW=pub.LENOVO_GB300["tdp_kW"] * p["liquid_fraction"],
                 R_cond=R_TIM, R_conv_ref=p["R_out_ref"] - R_TIM, R_flow_exponent=p["R_flow_exponent"])
    c = solve_controlled(cfg, th)
    r = c.thermal
    # max facility temperature with these parameters: same limits and binding logic as the headline study
    T_max, binding, pump_limited_at_max = facility_limit(cfg, th, xtol=0.05)
    return dict(T_fws_max=T_max, cdu_binding=float(binding == "CDU maximum"),
                pump_binding=float(binding == "pump capacity"),
                infeasible=float(binding == "infeasible"),
                pump_limited_at_max=float(pump_limited_at_max),
                T_sup=r.T_sup, T_ret=r.T_ret, speed=c.speed, duty_kW=r.Q_hx_W / 1e3,
                chip_max=r.T_chip_max, pump_limited=float(c.pump_limited),
                converged=float(c.converged), failed=0.0)


RESULT_KEYS = ("T_fws_max", "cdu_binding", "pump_binding", "infeasible", "pump_limited_at_max", "T_sup", "T_ret", "speed",
               "duty_kW", "chip_max", "pump_limited", "converged", "failed")


def _evaluate_safe(p: dict) -> tuple[dict, str | None]:
    """One sample, in a worker process or in the serial loop. Returns (result row, failure reason or None).

    The network warm start (network._LAST_X) is cleared first so every sample starts from the same
    state: without this, a sample's solver path (and its last digits) would depend on which samples
    ran before it in the same process, and serial and parallel runs would differ.
    """
    network._LAST_X.clear()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)      # a non-converged solve counts as failed
            return evaluate(p), None
    except (ValueError, RuntimeError, ArithmeticError, RuntimeWarning) as e:   # RuntimeWarning: raised above
        return {k: (1.0 if k == "failed" else float("nan")) for k in RESULT_KEYS}, f"{type(e).__name__}: {e}"[:200]


def run(n: int = 200, seed: int = 0, n_jobs: int | None = None):
    """Evaluate n samples. A sample that raises (fluid-property range, failed network solve) is kept
    as a failed row with NaN outputs, so one bad sample cannot abort a long run.
    n_jobs: worker processes (None = all cores, 1 = serial in this process). Results are in sample
    order and identical for any n_jobs. With n_jobs > 1 a calling script must put its top-level code
    under `if __name__ == "__main__":`, because spawned workers re-import it (the macOS default).
    Returns (params, results, failures) with failures = [(index, reason), ...]."""
    params = sample_parameters(n, seed)
    n_jobs = min(n_jobs or os.cpu_count() or 1, max(n, 1))
    if n_jobs == 1:
        rows = [_evaluate_safe(p) for p in params]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            rows = list(pool.map(_evaluate_safe, params))      # map keeps sample order
    results = [r for r, _ in rows]
    failures = [(i, why) for i, (_, why) in enumerate(rows) if why is not None]
    return params, results, failures
