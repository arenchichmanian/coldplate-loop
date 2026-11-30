"""Datasheet-calibrated configuration (XDU1350 CDU + GB300 NVL72-class racks).

What is taken from published data, and how:
  * CDU pump: net external-pressure curve through the two published
    (flow, external dp) points, dp_rise(Q) = c0 + c2 Q^2 at full speed, affinity
    laws below. It replaces the assumed pump AND the assumed HX/CDU-pipe losses,
    because the published dp is already net of the CDU's internal losses.
  * CDU heat exchanger: UA from the nominal rating, ATD = 4 K at 1368 kW. For a
    balanced counterflow exchanger ATD = Q/UA, so UA = 342 kW/K whatever the
    (unpublished) primary flow. The maximum rating implies 364 kW/K: the check.
  * Rack: whole-rack dp-flow curve fitted to Lenovo's GB300 NVL72 table (5 points,
    power law, exponent ~1.9). The itemised hose/QD/manifold/plate hardware of the
    assumed-data model is not used; connection hardware outside the rack is not modelled.
  * Rack flow: set by the CDU pump speed (variable speed, see control.py), not by valves.
  * Cold plate R: literature bounds (Cu / CuW diamond-pin), TIM from the article;
    the flow exponent (-0.8) and 72 equal plates per rack are NOT from a source.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from . import published as pub
from .components import CurveResistance, Pump
from .fluids import WATER, coolant
from .loop import LPM, LoopConfig
from .thermal import ThermalConfig, eps_counterflow


def xdu1350_pump() -> Pump:
    """Quadratic net-external-dp curve through the nominal and maximum rating points."""
    n, m = pub.XDU1350["nominal"], pub.XDU1350["maximum"]
    Q1, p1 = n["secondary_flow_Lpm"] * LPM, n["external_dp_kPa"] * 1e3
    Q2, p2 = m["secondary_flow_Lpm"] * LPM, m["external_dp_kPa"] * 1e3
    c2 = (p2 - p1) / (Q2**2 - Q1**2)
    c0 = p1 - c2 * Q1**2
    return Pump("XDU1350 (net external dp)", c0, 0.0, c2)


def _approach_K(UA_W_K: float, Q_W: float, T_p_in: float, primary_Lpm: float, secondary_Lpm: float,
                secondary_fluid: str = WATER) -> float:
    """Secondary supply minus primary inlet for a counterflow exchanger (same closed form as thermal.py)."""
    p, s = coolant(WATER, T_p_in + 2.0), coolant(secondary_fluid, T_p_in + 8.0)
    Cp, Cs = p.rho * primary_Lpm * LPM * p.cp, s.rho * secondary_Lpm * LPM * s.cp
    Cmin, Cmax = min(Cp, Cs), max(Cp, Cs)
    eps = eps_counterflow(UA_W_K / Cmin, Cmin / Cmax)
    return Q_W / (eps * Cmin) - Q_W / Cs


def xdu1350_UA_kW_per_K() -> float:
    """UA fitted to Vertiv's planning-guide example (issue #44): 1000 kW with 17 C primary water at 1021 L/min
    and 1200 L/min secondary gives a 22 C secondary supply, i.e. a 5 K approach. Water on both sides."""
    e = pub.XDU1350["guide_example"]
    f = lambda UA: _approach_K(UA * 1e3, e["duty_kW"] * 1e3, e["T_primary_in_C"], e["primary_flow_Lpm"],
                               e["secondary_flow_Lpm"]) - (e["T_secondary_supply_C"] - e["T_primary_in_C"])
    return float(brentq(f, 100.0, 1000.0, xtol=1e-6))


def xdu1350_UA_rating_Cr1_kW_per_K() -> float:
    """The previous calibration: 1368 kW / 4 K assuming balanced flows (Cr = 1, ATD = Q/UA). Kept as a
    comparison; it implies a primary flow equal to the secondary one, which the datasheet does not state."""
    n = pub.XDU1350["nominal"]
    return n["capacity_kW"] / n["ATD_K"]


def xdu1350_UA_implied_by_maximum() -> float:
    m = pub.XDU1350["maximum"]
    return m["capacity_kW"] / m["ATD_K"]


def rating_primary_flow_Lpm(point: str = "nominal", UA_kW_per_K: float | None = None) -> float:
    """Primary (facility) flow at which the fitted UA delivers a published rating (water, 32 C facility):
    the flow the rating implies but does not state. nan if no flow reaches it."""
    r = pub.XDU1350[point]
    UA = (UA_kW_per_K or xdu1350_UA_kW_per_K()) * 1e3
    f = lambda F: _approach_K(UA, r["capacity_kW"] * 1e3, pub.XDU1350["facility_water_C"], F,
                              r["secondary_flow_Lpm"]) - r["ATD_K"]
    lo, hi = 200.0, 20000.0
    if f(lo) * f(hi) > 0:
        return float("nan")
    return float(brentq(f, lo, hi, xtol=0.1))


def gb300_rack_curve() -> CurveResistance:
    """Power-law fit dp = a Q^n through Lenovo's five (flow, rack dp) points."""
    Q = np.array(pub.LENOVO_GB300["flow_Lpm"]) * LPM
    dp = np.array(pub.LENOVO_GB300["rack_dp_psi"]) * pub.PSI_TO_PA
    return CurveResistance.from_points("rack (Lenovo GB300 NVL72 fit)", Q, dp)


def required_rack_flow_Lpm(T_supply_C: float) -> float:
    """Lenovo required rack flow at a fluid supply temperature (linear interpolation, clamped at the ends).

    Above 45 C the table stops: callers must treat that as out of specification.
    """
    return float(np.interp(T_supply_C, pub.LENOVO_GB300["supply_C"], pub.LENOVO_GB300["flow_Lpm"]))


def datasheet_configs(plate: str = "Cu_diamond_pin", n_racks: int = 10, return_type: str = "reverse",
                      T_fluid_C: float = 45.0, blocked_racks: tuple[int, ...] = (),
                      plate_source: str = "literature") -> tuple[LoopConfig, ThermalConfig]:
    """Loop + thermal configuration built on the published data.

    plate: "Cu_diamond_pin" (lower resistance bound) or "CuW_diamond_pin" (upper bound).
    plate_source: "literature" = published R used as an outlet-referenced value with the assumed q^-0.8 scaling
                  (pessimistic on both counts); "channel" = correlation-based microchannel plate calibrated to the
                  same published point, evaluated in PG25 (coldplate.py; laminar, so R is flow-independent);
                  "pinfin" = staggered pin-fin plate (Zukauskas crossflow), calibrated the same way; h rises with flow.
    The pump speed is set separately (control.py); T_fluid_C only sets the properties used for the first hydraulic solve.
    """
    cp = pub.COLD_PLATE
    cfg = LoopConfig(
        n_racks=n_racks, return_type=return_type, fluid=coolant(T_C=T_fluid_C),
        cdu_pipe_length=0.0, hx_rated_dp_kPa=0.0, pump=xdu1350_pump(),
        plates_per_rack=72,                              # one per GPU (NVL72); CPU/other load lumped in
        plate_rated_flow_Lpm=cp["design_flow_Lpm"], plate_rated_dp_kPa=cp["dp_kPa"][plate],
        rack_curve=gb300_rack_curve(), valve_Kv=120.0,   # valves fully open: flow set by pump speed
        blocked_racks=blocked_racks,
    )
    if plate_source == "channel":
        from .coldplate import calibrate_to_literature
        model, _ = calibrate_to_literature(plate)
        terms = model.resistances(cp["design_flow_Lpm"], coolant(T_C=T_fluid_C))
        R_cond, R_conv, exponent = terms["R_tim"] + terms["R_base"], terms["R_conv"], 0.0
    elif plate_source == "pinfin":
        from .coldplate import calibrate_pinfin_to_literature, plate_power_law
        model, _ = calibrate_pinfin_to_literature(plate)
        R_cond, R_conv, exponent = plate_power_law(model, coolant(T_C=T_fluid_C))
    elif plate_source == "literature":
        # Published R is surface-to-INLET at 3 L/min of water; remove its caloric part 1/(2 m cp) to get the
        # mean-referenced resistance thermal.py uses (issue #43). That part then scales with 1/q, the film with q^-0.8.
        w = coolant(WATER, 25.0)
        R_cal_ref = 1.0 / (2.0 * w.rho * cp["design_flow_Lpm"] * LPM * w.cp)
        R_cond = cp["TIM_K_per_kW"] * 1e-3
        R_conv, exponent = cp["R_total_K_per_kW"][plate] * 1e-3 - R_cond - R_cal_ref, -0.8
    else:
        raise ValueError(plate_source)
    th = ThermalConfig(
        rack_power_kW=pub.LENOVO_GB300["tdp_kW"] * pub.LENOVO_GB300["liquid_fraction"],
        T_fws_in=pub.XDU1350["facility_water_C"],
        fws_flow_Lpm=pub.XDU1350["nominal"]["secondary_flow_Lpm"],   # primary flow unpublished: Cr ~ 1 assumed
        UA_kW_per_K=xdu1350_UA_kW_per_K(),
        pump_efficiency=0.36,       # = hydraulic / max electrical at nominal; upper bound on heat to fluid
        R_cond=R_cond, R_conv_ref=R_conv, q_ref_Lpm=cp["design_flow_Lpm"], R_flow_exponent=exponent,
    )
    return cfg, th
