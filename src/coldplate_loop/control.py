"""CDU pump-speed control: hold the rack flow Lenovo requires at the current supply temperature.

Control law (assumed, but built on published data): required rack flow is the
Lenovo GB300 NVL72 requirement at the TCS supply temperature. The pump speed
(affinity laws on the XDU1350 curve) is set so the WORST live rack receives that
requirement (issue #41); header imbalance is made up by a slightly higher total. Supply temperature depends on flow through the CDU
heat exchanger, so the two are iterated to a fixed point.

If the pump cannot deliver the requirement even at full speed, it runs at full
speed and the result is flagged ``pump_limited`` with the flow shortfall.

Which fixed point (issue #25): T_sup = g(T_sup) can have more than one solution.
g rises with T, because warmer supply -> Lenovo asks for more flow -> the CDU
approach widens, and where the Lenovo table is steep (40-45 C) g rises faster
than T. At ~280 kW/rack with 32 C facility water there are three: 36.2 C
(stable), 41.0 C (unstable: any disturbance runs away from it) and 46.2 C
(beyond the end of the Lenovo table, where the flow is clamped; out of spec).
``solve_controlled`` always returns the LOWEST one, the state a loop reaches
when its load ramps up from cold. It marches up from the facility temperature,
where g(T) - T > 0 always (the supply is warmer than the facility water), and
takes the first sign change. Each step goes at most to g(L) (a plain
fixed-point step, which cannot pass the lowest root because g is increasing)
or a secant estimate, capped at MAX_STEP_K = 1 K, then brentq inside the
bracket. Two solutions closer together than 1 K could still be missed.

Convergence: the result carries ``converged``; if the iteration
does not converge, or a hydraulic solve fails, the caller is told (a
ConvergenceWarning, or a RuntimeError for a failed network solve) instead of
receiving a result that only looks valid.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq

from . import published as pub
from .calibration import required_rack_flow_Lpm
from .fluids import coolant
from .loop import LPM, LoopConfig, build_tcs_loop
from .thermal import ThermalConfig, ThermalResult, solve_thermal

MIN_STEP_K = 0.05   # smallest march step
MAX_STEP_K = 1.0    # largest march step: fixed points closer than this could be missed


class ConvergenceWarning(RuntimeWarning):
    """The controlled solve stopped at max_iter without meeting its tolerance."""


def total_flow_Lpm(cfg: LoopConfig, speed: float) -> float:
    c = replace(cfg, pump=replace(cfg.pump, speed=float(speed)))
    sol = build_tcs_loop(c).solve()
    if not sol.converged:
        raise RuntimeError(f"hydraulic network solve did not converge at pump speed {speed:.3f} "
                           f"(residual {sol.residual_norm:.2e})")
    return sol.flow_Lpm("pump")


def speed_for_total_flow(cfg: LoopConfig, target_Lpm: float, speed_max: float = 1.0) -> tuple[float, bool]:
    """Pump speed that gives target total flow. Returns (speed, feasible); infeasible -> (speed_max, False).

    One hydraulic solve (issue #22): the pump edge is held at the target flow, which gives the pressure
    rise the loop needs at that flow (a point on the system curve). The pump curve
    c0 s^2 + c1 s Q + c2 Q|Q| = dp_needed is then a quadratic in s, solved directly. This replaces a
    bracketed search on speed that needed about 11 network solves.
    """
    if target_Lpm <= 0.0:
        return 0.05, True
    Q = target_Lpm * LPM
    sol = build_tcs_loop(cfg).solve(fixed_flow={"pump": Q}, Q_guess=Q / cfg.n_racks)
    if not sol.converged:
        raise RuntimeError(f"hydraulic network solve did not converge at {target_Lpm:.0f} L/min "
                           f"(residual {sol.residual_norm:.2e})")
    dp_needed = -sol.edge_dp("pump")                  # pressure rise the pump must supply at Q
    p = cfg.pump
    a, b, c = p.c0, p.c1 * Q, p.c2 * Q * abs(Q) - dp_needed
    s = (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
    if s > speed_max:
        return speed_max, False
    return max(float(s), 0.05), True


def speed_for_rack_flow(cfg: LoopConfig, q_rack_Lpm: float, speed_max: float = 1.0,
                        tol: float = 1e-4, max_iter: int = 20) -> tuple[float, bool]:
    """Pump speed at which the WORST live rack receives q_rack_Lpm (issue #41).

    Lenovo's requirement is per rack, so header imbalance or a throttled balancing valve must be made up by
    raising the total flow, not averaged away. Starts from n_live x q and scales the total by
    q / (lowest live rack flow) until the lowest rack is within tol (rack flows are close to proportional to
    the total, so this takes two or three network solves; max_iter is only a safety cap, and hitting it
    without meeting tol raises a ConvergenceWarning). Returns (speed, feasible).
    """
    live = [i for i in range(1, cfg.n_racks + 1) if i not in set(cfg.blocked_racks)]
    if not live or q_rack_Lpm <= 0.0:
        return speed_for_total_flow(cfg, 0.0, speed_max)
    target = len(live) * q_rack_Lpm
    converged = False
    worst = float("nan")
    for _ in range(max_iter):
        Q = target * LPM
        sol = build_tcs_loop(cfg).solve(fixed_flow={"pump": Q}, Q_guess=Q / cfg.n_racks)
        if not sol.converged:
            raise RuntimeError(f"hydraulic network solve did not converge at {target:.0f} L/min")
        worst = min(sol.flow_Lpm(f"rack{i}") for i in live)
        if worst >= q_rack_Lpm * (1.0 - tol):
            converged = True
            break
        if worst <= 0.0:
            break                                     # a live rack gets no flow at any total: cannot converge
        target *= q_rack_Lpm / worst
    if not converged:
        warnings.warn(f"speed_for_rack_flow did not converge in {max_iter} iterations "
                      f"(worst rack {worst:.3f} L/min vs required {q_rack_Lpm:.3f}); speed may fall short",
                      ConvergenceWarning, stacklevel=2)
    return speed_for_total_flow(cfg, target, speed_max)


def required_speed_for_supply(cfg: LoopConfig, T_supply_C: float) -> tuple[float, bool]:
    """Pump speed needed to meet the Lenovo flow requirement at a given TCS supply temperature (hydraulic only)."""
    c = replace(cfg, fluid=coolant(cfg.fluid.name, T_supply_C + 8.0))
    return speed_for_rack_flow(c, required_rack_flow_Lpm(T_supply_C))


@dataclass
class ControlledResult:
    thermal: ThermalResult
    speed: float
    pump_limited: bool
    Q_required_rack_Lpm: float
    out_of_spec_supply: bool     # supply above the 45 C top of the Lenovo table
    iterations: int
    converged: bool = True       # fixed point met to tol within max_iter (and the thermal solve converged)

    @property
    def flow_shortfall_pct(self) -> float:
        """Shortfall of the WORST live rack against the per-rack requirement, in % (issue #41)."""
        live = ~self.thermal.no_flow
        if self.Q_required_rack_Lpm <= 0.0 or not live.any():
            return 0.0
        worst = float(np.min(self.thermal.flows_Lpm[live]))
        return max(0.0, 100.0 * (self.Q_required_rack_Lpm - worst) / self.Q_required_rack_Lpm)


def solve_controlled(cfg: LoopConfig, th: ThermalConfig, speed_max: float = 1.0,
                     tol: float = 1e-3, max_iter: int = 40, warn: bool = True,
                     T_floor: float | None = None) -> ControlledResult:
    """Pump speed and loop state at the fixed point T_sup = g(T_sup) (see module docstring).

    g(T): required flow at supply T -> pump speed -> thermal solve -> new supply temperature.
    Returns the LOWEST fixed point (see module docstring): march up from T_fws_in to the first sign
    change of f(T) = g(T) - T, then brentq inside that bracket.
    """
    # supply is above the facility water; properties are evaluated at T + 8 C, and CoolProp's PG25 range ends at 100 C
    T_lo, T_hi = th.T_fws_in, min(th.T_fws_in + 60.0, 90.0)

    def g(T):
        c = replace(cfg, fluid=coolant(cfg.fluid.name, T + 8.0))
        speed, ok = speed_for_rack_flow(c, required_rack_flow_Lpm(T), speed_max)
        res = solve_thermal(replace(c, pump=replace(c.pump, speed=speed)), th)
        return res, speed, ok

    cache = {}
    it = 0

    def f(T):
        nonlocal it
        if T not in cache:                             # brentq re-evaluates the bracket ends: reuse them
            it += 1
            cache[T] = g(T)
        return cache[T][0].T_sup - T

    # March up from the facility temperature to the FIRST sign change of f (lowest fixed point, issue #25).
    L, fL = T_lo, None
    if T_floor is not None and T_lo < T_floor < T_hi:
        # Warm start (issue #22). Valid only if T_floor is the lowest fixed point of a case with no more
        # load and no warmer facility water: g(T) only rises with load and facility temperature, so f is
        # then positive everywhere below T_floor and the climb can start there. If f(T_floor) <= 0 the
        # premise was broken and the climb starts from the facility temperature as usual.
        f_floor = f(T_floor)
        if f_floor > 0.0:
            L, fL = T_floor, f_floor
    if fL is None:
        fL = f(T_lo)                                   # f(T_lo) > 0: the supply is warmer than the facility water
    Lp = fp = None
    T_root = None
    while it < max_iter:
        if abs(fL) < tol:
            T_root = L
            break
        U = L + fL                                     # plain step g(L): cannot pass the lowest root
        if Lp is not None and fL < fp:                 # secant estimate through the last two points (both below it)
            U = max(U, L - fL * (L - Lp) / (fL - fp))
        U = min(max(U, L + MIN_STEP_K), L + MAX_STEP_K, T_hi)
        fU = f(U)
        if abs(fU) < tol:
            T_root = U
            break
        if fU < 0.0:                                   # first sign change: the lowest root is in [L, U]
            try:
                T_root = brentq(f, L, U, xtol=tol / 10, maxiter=max(1, max_iter - it))
            except RuntimeError:
                T_root = U
            break
        if U >= T_hi:
            break
        Lp, fp, L, fL = L, fL, U, fU

    T1 = T_root if T_root is not None else L
    res, speed, ok = cache.get(T1) or g(T1)
    converged = T_root is not None and abs(res.T_sup - T1) < tol
    converged = converged and res.converged
    if not converged and warn:
        warnings.warn(f"solve_controlled did not converge in {it} iterations "
                      f"(supply residual {abs(res.T_sup - T1):.2e} K, tol {tol:.0e}); result is approximate",
                      ConvergenceWarning, stacklevel=2)
    T_sup = res.T_sup
    return ControlledResult(res, speed, not ok, required_rack_flow_Lpm(T_sup),
                            T_sup > max(pub.LENOVO_GB300["supply_C"]) + 1e-9, it, converged)
