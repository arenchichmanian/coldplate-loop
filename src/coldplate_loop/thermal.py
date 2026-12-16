"""Steady thermal model coupled to the hydraulic solution.

Chain
  1. Hydraulics give the flow Q_i through each rack (network solve).
  2. Rack i coolant temperature rise:  dT_i = P_i / (m_i cp),  m_i = rho Q_i.
  3. Return header mixes the racks adiabatically (flow-weighted energy balance).
  4. CDU heat exchanger, effectiveness-NTU, counterflow:
        Q_hx = eps Cmin (T_hx_in - T_fws_in),   Q_hx = P_IT + pump heat
     (pump shaft power heats the fluid between the return header and the HX inlet)
     Both are linear in the unknown TCS supply temperature, so it has a closed form:
        T_sup = T_fws_in + Q_hx/(eps Cmin) - Q_hx/C_tcs
  5. Chip temperature:  T_chip = T_cool,out + P_plate R_cp(q) = T_sup + dT_i + P_plate R_cp(q),
        R_cp(q) = R_cond + R_conv_ref (q/q_ref)^n, referenced to the coolant OUTLET temperature in the plate
        (the peak wall temperature sits at the channel outlet for uniform-flux plates; issue #58).
        A published inlet-referenced R includes the full caloric term 1/(m cp); calibration.py removes it,
        and the coolant rise itself is already carried by dT_i.
  6. Because rho and mu depend on temperature, hydraulics are re-solved at the mean
     TCS temperature until it stops changing (a few fixed-point iterations).

Blocked racks carry no flow: their heat is NOT removed (the rack is flagged as
overheating; its power is excluded from the CDU duty).
All thermal parameters below are ASSUMED generic values, not vendor data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .fluids import PG20, coolant, freezing_point_C
from .loop import LPM, LoopConfig, build_tcs_loop


def eps_counterflow(NTU: float, Cr: float) -> float:
    """Counterflow heat-exchanger effectiveness."""
    if NTU <= 0.0:
        return 0.0
    if abs(1.0 - Cr) < 1e-9:
        return NTU / (1.0 + NTU)
    e = math.exp(-NTU * (1.0 - Cr))
    return (1.0 - e) / (1.0 - Cr * e)


@dataclass
class ThermalConfig:
    rack_power_kW: list[float] | float = 100.0   # per rack or uniform
    T_fws_in: float = 30.0                       # C, facility water supply to the CDU
    fws_flow_Lpm: float = 1800.0                 # facility water flow
    fws_fluid: str = PG20                        # facility-side fluid: 20 % propylene glycol, as the XDU1350 rates its
                                                 # primary side (issue #40); "Water" for plain water
    UA_kW_per_K: float = 170.0                   # ASSUMED CDU plate-HX conductance (at UA_ref_flow_Lpm)
    UA_flow_exponent: float = 0.0                # film coefficient on each side ~ flow^exponent; 0 = constant UA (default)
    UA_ref_flow_Lpm: float = 1200.0              # flow on both sides at which UA = UA_kW_per_K (rating point)
    UA_tcs_share: float = 0.5                    # ASSUMED share of the HX thermal resistance on the TCS side at the rating point
    pump_efficiency: float = 0.60                # ASSUMED wire-to-fluid shaft efficiency; shaft power heats the fluid
    # cold plate (ASSUMED)
    R_cond: float = 0.0060                       # K/W junction-to-plate-surface (die, TIM, lid) + base conduction
    R_conv_ref: float = 0.0080                   # K/W convective resistance at q_ref
    q_ref_Lpm: float = 4.0                       # per-plate flow at which R_conv_ref applies
    R_flow_exponent: float = -0.8                # R_conv ~ (q/q_ref)^exponent: -0.8 turbulent-pipe scaling (assumed), 0 laminar channels
                                                 # R_cond and R_conv_ref are referenced to the plate coolant OUTLET (#58)
    T_chip_limit: float = 85.0                   # C, ASSUMED case-temperature limit

    def __post_init__(self) -> None:
        """Reject inputs with no physical meaning before they reach a solver (they would otherwise
        surface as a CoolProp range error or a non-converged root-find far from the cause)."""
        p = np.atleast_1d(np.asarray(self.rack_power_kW, dtype=float))
        problems = []
        if not np.all(np.isfinite(p)) or np.any(p < 0.0):
            problems.append(f"rack_power_kW must be finite and >= 0 (got {self.rack_power_kW})")
        T_freeze = freezing_point_C(self.fws_fluid)
        if not T_freeze < self.T_fws_in <= 90.0:
            problems.append(f"T_fws_in = {self.T_fws_in} C is outside {T_freeze:.1f}..90 C: the facility fluid "
                            f"{self.fws_fluid} freezes at {T_freeze:.1f} C (issue #33), and PG25 property data end at 100 C")
        for name in ("fws_flow_Lpm", "UA_kW_per_K", "UA_ref_flow_Lpm", "q_ref_Lpm"):
            if not getattr(self, name) > 0.0:
                problems.append(f"{name} must be > 0 (got {getattr(self, name)})")
        if not 0.0 < self.pump_efficiency <= 1.0:
            problems.append(f"pump_efficiency must be in (0, 1] (got {self.pump_efficiency})")
        if self.R_cond < 0.0 or self.R_conv_ref < 0.0:
            problems.append("cold-plate resistances R_cond and R_conv_ref must be >= 0")
        if not 0.0 <= self.UA_tcs_share <= 1.0:
            problems.append(f"UA_tcs_share must be in [0, 1] (got {self.UA_tcs_share})")
        if problems:
            raise ValueError("invalid ThermalConfig: " + "; ".join(problems))

    def powers_W(self, n: int) -> np.ndarray:
        if isinstance(self.rack_power_kW, (int, float)):
            return np.full(n, float(self.rack_power_kW) * 1e3)
        p = np.asarray(self.rack_power_kW, dtype=float) * 1e3
        if len(p) != n:
            raise ValueError(f"rack_power_kW has {len(p)} entries, expected one per rack ({n})")
        return p


@dataclass
class ThermalResult:
    hyd: object                    # hydraulic Solution
    flows_Lpm: np.ndarray
    T_sup: float
    T_ret: float                   # rack return (mixed), before pump heat
    T_hx_in: float                 # CDU HX hot-side inlet = T_ret + pump heat / C_tcs
    T_rack_out: np.ndarray
    dT_rack: np.ndarray
    T_chip: np.ndarray             # NaN where there is no flow
    no_flow: np.ndarray            # bool, rack has no coolant flow
    Q_it_W: float                  # IT heat actually carried by the loop
    Q_pump_W: float
    Q_hx_W: float
    eps: float
    NTU: float
    T_fws_out: float
    T_mean: float
    iterations: int
    converged: bool

    @property
    def T_chip_max(self) -> float:
        return float(np.nanmax(self.T_chip))


def hx_UA_W_per_K(th: ThermalConfig, Q_tcs_m3s: float) -> float:
    """CDU heat-exchanger UA from a two-film model (issue #31).

    1/UA = (1/UA_ref) [ s (Q_ref/Q_tcs)^n + (1 - s) (Q_ref/Q_fws)^n ]: each side's film resistance scales with
    its own flow to the power -n (n = UA_flow_exponent), s is the TCS side's share of the resistance at the
    rating point, and UA = UA_ref when both flows equal Q_ref. n = 0 gives a constant UA (the baseline).
    """
    if Q_tcs_m3s <= 0.0:
        return 0.0
    n = th.UA_flow_exponent
    q_ref = th.UA_ref_flow_Lpm * LPM
    r = th.UA_tcs_share * (q_ref / Q_tcs_m3s) ** n + (1.0 - th.UA_tcs_share) * (th.UA_ref_flow_Lpm / th.fws_flow_Lpm) ** n
    return th.UA_kW_per_K * 1e3 / r


def hx_effectiveness(C_hot: float, C_cold: float, UA_W: float,
                     c_min_floor: float = 1e-6) -> tuple[float, float, float, float]:
    """Effectiveness-NTU for a counterflow exchanger.

    Returns (eps, Cmin, Cmax, NTU). Cmin/Cmax are the smaller/larger capacitance
    rates [W/K]; NTU = UA/Cmin. Below c_min_floor the exchanger is singular
    (no flow), so eps and NTU are returned as 0 -- this preserves the transient
    model's no-flow guard, where a tiny Cmin would otherwise give eps ~ 1 and a
    finite Q_hx that swings T_hx_out by hundreds of kelvin.
    """
    Cmin, Cmax = min(C_hot, C_cold), max(C_hot, C_cold)
    if Cmin <= c_min_floor or Cmax <= 0.0:
        return 0.0, Cmin, Cmax, 0.0
    NTU = UA_W / Cmin
    return eps_counterflow(NTU, Cmin / Cmax), Cmin, Cmax, NTU


def solve_thermal(cfg: LoopConfig, th: ThermalConfig, T_guess: float = 40.0,
                  tol: float = 1e-6, max_iter: int = 50) -> ThermalResult:
    N = cfg.n_racks
    P = th.powers_W(N)
    fws = coolant(th.fws_fluid, th.T_fws_in)
    C_f = fws.rho * th.fws_flow_Lpm * LPM * fws.cp
    T_mean = T_guess
    converged = False

    for it in range(1, max_iter + 1):
        try:
            fl = coolant(cfg.fluid.name, T_mean)
        except ValueError as e:
            raise ValueError(f"CoolProp failed at T_mean = {T_mean:.1f} C (fluid {cfg.fluid.name}); "
                            f"the fixed-point iteration wandered outside the valid temperature range") from e
        sol = build_tcs_loop(replace(cfg, fluid=fl)).solve()
        if not sol.converged:
            raise RuntimeError("hydraulic solve did not converge")
        Q = np.array([sol.flows[f"rack{i}"] for i in range(1, N + 1)])
        no_flow = np.abs(Q) < 1e-9
        m = fl.rho * np.where(no_flow, np.nan, Q)

        Q_tot = sol.flows["pump"]
        m_tot = fl.rho * Q_tot
        C_tcs = m_tot * fl.cp
        P_live = np.where(no_flow, 0.0, P)
        Q_it = float(P_live.sum())
        Q_pump = -sol.edge_dp("pump") * Q_tot / th.pump_efficiency   # shaft power ends up in the fluid
        Q_hx = Q_it + Q_pump

        UA = hx_UA_W_per_K(th, Q_tot)
        eps, Cmin, _, NTU = hx_effectiveness(C_tcs, C_f, UA)
        # No flow: the heat exchanger can't transfer heat, so the loop is stuck at the facility water temperature.
        # eps and Cmin are already zero from hx_effectiveness; guard against the divisions below.
        if C_tcs <= 1e-6 or eps * Cmin <= 1e-12:
            T_sup = th.T_fws_in
            Q_hx = 0.0
        else:
            T_sup = th.T_fws_in + Q_hx / (eps * Cmin) - Q_hx / C_tcs

        dT = np.where(no_flow, np.nan, P_live / (m * fl.cp))
        T_out = T_sup + dT
        # mixing: sum(m_i T_out_i) / sum(m_i) over live racks (equals T_sup + Q_it/C_tcs)
        T_ret = T_sup + Q_it / C_tcs
        T_new = 0.5 * (T_sup + T_ret)
        if abs(T_new - T_mean) < tol:
            T_mean = T_new
            converged = True
            break
        T_mean = T_new

    # chip temperature (per plate, uniform split within a rack)
    q_plate = np.where(no_flow, np.nan, np.abs(Q) / cfg.plates_per_rack / LPM)
    R_cp = th.R_cond + th.R_conv_ref * (q_plate / th.q_ref_Lpm) ** th.R_flow_exponent
    P_plate = P / cfg.plates_per_rack
    T_chip = T_out + P_plate * R_cp                     # plate coolant outlet + outlet-referenced plate resistance (#58)
    T_chip = np.where(no_flow, np.nan, T_chip)
    T_ret = float(T_sup + Q_it / C_tcs)
    T_hx_in = float(T_sup + Q_hx / C_tcs)

    return ThermalResult(
        hyd=sol, flows_Lpm=Q / LPM, T_sup=float(T_sup), T_ret=T_ret, T_hx_in=T_hx_in,
        T_rack_out=T_out, dT_rack=dT, T_chip=T_chip, no_flow=no_flow,
        Q_it_W=Q_it, Q_pump_W=float(Q_pump), Q_hx_W=float(Q_hx), eps=eps, NTU=NTU,
        T_fws_out=float(th.T_fws_in + Q_hx / C_f), T_mean=float(T_mean),
        iterations=it, converged=converged,
    )
