"""Study-level sanity tests: trends, limits and energy balance (not validation against external data)."""

import numpy as np
import pytest

from coldplate_loop import published as pub
from coldplate_loop.studies import (
    SUPPLY_LIMIT_C,
    CDU_MAX_kW,
    CDU_RATED_POINT_kW,
    blocked_branch,
    bracketed_root,
    cdu_capacity_kW,
    facility_sweep,
    load_sweep,
    max_facility_temperature,
    pump_ceiling_sweep,
    required_speed_curve,
)

col = lambda rows, k: np.array([r[k] for r in rows])


@pytest.mark.slow
def test_load_sweep_trends_and_energy_balance():
    P = [40.0, 80.0, 120.0]
    rows = load_sweep(P)
    for k in ("dT", "T_ret", "chip_max", "duty_kW"):
        assert np.all(np.diff(col(rows, k)) > 0)
    pump_heat = col(rows, "duty_kW") - 10 * np.array(P)
    assert np.all((0 < pump_heat) & (pump_heat < 3.0))
    # flow follows the (full-load) requirement, so it hardly moves with load
    assert np.ptp(col(rows, "total_Lpm")) / col(rows, "total_Lpm")[0] < 0.10   # flow follows supply temperature only
    assert np.all(col(rows, "pump_limited") == 0)


def test_load_sweep_passes_the_cdu_rated_point_between_130_and_140kW():
    """1368 kW is the duty at a 4 K approach (a reference point, not a limit, issue #13)."""
    below = load_sweep([130.0])[0]["duty_kW"]
    above = load_sweep([140.0])[0]["duty_kW"]
    assert below < CDU_RATED_POINT_kW < above


@pytest.mark.slow
def test_facility_sweep_supply_and_speed_rise_with_facility_temperature():
    rows = facility_sweep([30.0, 36.0, 40.0])
    assert np.all(np.diff(col(rows, "T_sup")) > 0)
    assert np.all(np.diff(col(rows, "speed")) > 0)
    assert np.all(col(rows, "T_sup") > col(rows, "T_fws"))     # approach positive
    assert np.all(col(rows, "shortfall_pct") < 0.5)


@pytest.mark.slow
def test_max_facility_temperature_and_sensitivities():
    base, binding = max_facility_temperature("Cu_diamond_pin")
    assert binding == "supply 45 C"
    r = facility_sweep([base])[0]
    assert r["T_sup"] == pytest.approx(SUPPLY_LIMIT_C, abs=0.05) and r["pump_limited"] == 0.0
    assert 37.0 < base < 41.0
    more_flow, _ = max_facility_temperature("Cu_diamond_pin", fws_flow_Lpm=1800.0)
    both, _ = max_facility_temperature("Cu_diamond_pin", fws_flow_Lpm=1800.0, UA_exponent=0.4)
    assert more_flow > base + 1.0          # unpublished primary flow matters
    assert both > more_flow                # UA rising with flow only helps at the hot (high-flow) end


def test_required_pump_speed_curve():
    rows = required_speed_curve([25.0, 35.0, 45.0])
    s = col(rows, "speed")
    assert np.all(np.diff(s) > 0) and s[-1] < 1.0 and np.all(col(rows, "feasible") == 1)


@pytest.mark.slow
def test_pump_ceiling_sweep_flow_shortfall_and_temperature():
    rows = pump_ceiling_sweep([1.0, 0.7, 0.5, 0.4])
    short = col(rows, "shortfall_pct")
    assert short[0] < 0.5 and short[1] < 0.5          # required ~0.57: caps above that change nothing
    assert short[2] > 5.0 and short[3] > short[2]
    assert np.all(np.diff(col(rows, "T_ret")) >= -1e-6)
    assert col(rows, "pump_limited")[2] == 1.0


def test_blocked_branch_results():
    base, blk, i, speed = blocked_branch(4)
    assert blk.no_flow[i] and blk.no_flow.sum() == 1
    survivors = np.delete(blk.flows_Lpm, i)
    assert np.all(survivors > np.delete(base.flows_Lpm, i))
    assert 1.02 < survivors.mean() / base.flows_Lpm.mean() < 1.15
    assert blk.hyd.flow_Lpm("pump") < base.hyd.flow_Lpm("pump")
    assert blk.Q_it_W == pytest.approx(9 * 121.5e3)
    assert np.isnan(blk.T_chip[i])               # no result claimed for the unprotected rack


def test_bracketed_root_reports_instead_of_raising():
    """Issue #7: no opaque brentq ValueError when the margin does not change sign."""
    assert bracketed_root(lambda x: 1.0 - x, 0.0, 2.0)[1] == "ok"
    x, status = bracketed_root(lambda x: -1.0 - x, 0.0, 2.0)
    assert status == "infeasible" and np.isnan(x)
    assert bracketed_root(lambda x: 5.0 - x, 0.0, 2.0) == (2.0, "never binds")


@pytest.mark.slow
def test_overloaded_loop_reports_infeasible_instead_of_crashing():
    T, binding = max_facility_temperature("Cu_diamond_pin", n_racks=30)
    assert binding == "infeasible" and np.isnan(T)
    # 14 racks: the pump reaches 100 % speed before the supply reaches 45 C, so pump capacity binds
    T14, binding14 = max_facility_temperature("Cu_diamond_pin", n_racks=14)
    assert binding14 == "pump capacity" and 30.0 < T14 < 36.0


@pytest.mark.slow
def test_cdu_capacity_falls_with_facility_temperature_and_respects_published_maximum():
    """Issue #13: the capacity is derived per facility temperature, not a flat 1368 kW."""
    T_max, _ = max_facility_temperature("Cu_diamond_pin")       # ~37.7 C with the #44 UA
    assert 37.0 < T_max < 38.5
    cap = {T: cdu_capacity_kW(T) for T in (28.0, 32.0, 36.0, T_max)}
    assert cap[28.0][1] == "CDU maximum" and cap[28.0][0] == pytest.approx(CDU_MAX_kW, rel=0.01)
    assert cap[32.0][1] == cap[36.0][1] == cap[T_max][1] == "supply 45 C"
    assert cap[28.0][0] > cap[32.0][0] > cap[36.0][0] > cap[T_max][0]
    # consistency with the facility-temperature study: at its limit the capacity equals the actual load
    assert cap[T_max][0] == pytest.approx(10 * pub.LENOVO_GB300["tdp_kW"] * pub.LENOVO_GB300["liquid_fraction"], rel=0.01)


def test_pump_margin_is_continuous_at_saturation():
    """1 - speed below 100 %, -shortfall once saturated; both pieces are zero at the saturation point."""
    from types import SimpleNamespace

    from coldplate_loop.studies import LIMITS, binding_limit, limit_margins

    th = SimpleNamespace(T_sup=40.0, Q_hx_W=1.0e6)       # far from the supply and CDU limits
    res = lambda speed, limited, shortfall: SimpleNamespace(
        thermal=th, speed=speed, pump_limited=limited, flow_shortfall_pct=shortfall)
    assert limit_margins(res(0.80, False, 0.0))[2] == pytest.approx(0.20)
    assert limit_margins(res(1.00, False, 0.0))[2] == pytest.approx(0.0)
    assert limit_margins(res(1.00, True, 0.0))[2] == pytest.approx(0.0)
    assert limit_margins(res(1.00, True, 2.5))[2] == pytest.approx(-0.025)
    assert binding_limit(res(1.00, True, 2.5)) == LIMITS[2] == "pump capacity"
    # margins are compared as fractions of their limits: a CDU 1 kW below its 2912 kW maximum binds,
    # not a pump with 47 % headroom (in raw units 1 kW > 0.47, which picked the pump)
    at_cdu = SimpleNamespace(thermal=SimpleNamespace(T_sup=37.8, Q_hx_W=(CDU_MAX_kW - 1.0) * 1e3),
                             speed=0.53, pump_limited=False, flow_shortfall_pct=0.0)
    assert binding_limit(at_cdu) == "CDU maximum"


@pytest.mark.slow
def test_keeping_a_spare_pump_caps_the_facility_temperature():
    """Issue #39: with the TCS flow held at the 1200 L/min two-pump rating, the limit is the spare pump."""
    from coldplate_loop.studies import max_facility_temperature
    T3, b3 = max_facility_temperature()
    T2, b2 = max_facility_temperature(keep_spare=True)
    assert b3 == "supply 45 C" and T3 == pytest.approx(37.44, abs=0.05)     # PG20 facility side (#40); water: 37.70
    assert b2 == "spare pump" and T2 == pytest.approx(35.40, abs=0.05)      # water: 35.60
