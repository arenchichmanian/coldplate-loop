"""Checks against published data (see src/coldplate_loop/published.py for sources).

Each test says whether it checks the model against data it was NOT fitted to
("check") or only confirms a calibration was applied correctly ("calibration").
"""

import numpy as np
import pytest
from CoolProp.CoolProp import PropsSI

from coldplate_loop import published as pub
from coldplate_loop.calibration import (
    datasheet_configs,
    gb300_rack_curve,
    required_rack_flow_Lpm,
    xdu1350_pump,
    xdu1350_UA_implied_by_maximum,
    xdu1350_UA_kW_per_K,
)
from coldplate_loop.control import required_speed_for_supply, solve_controlled
from coldplate_loop.loop import LPM, rack_flows_Lpm


@pytest.fixture(scope="module")
def cu():
    cfg, th = datasheet_configs("Cu_diamond_pin")
    return cfg, th, solve_controlled(cfg, th)


@pytest.fixture(scope="module")
def cuw():
    cfg, th = datasheet_configs("CuW_diamond_pin")
    return cfg, th, solve_controlled(cfg, th)


def test_calibration_cdu_curve_hits_both_published_points():
    p = xdu1350_pump()
    for pt in (pub.XDU1350["nominal"], pub.XDU1350["maximum"]):
        assert p.dp_rise(pt["secondary_flow_Lpm"] * LPM) == pytest.approx(pt["external_dp_kPa"] * 1e3, rel=1e-12)
    assert p.dp_rise(0.0) > p.dp_rise(1200 * LPM)


def test_calibration_hx_reproduces_the_planning_guide_example():
    """Issue #44: the fitted UA gives the guide's 5 K approach at 1000 kW (1021 / 1200 L/min water)."""
    from coldplate_loop.calibration import _approach_K
    e = pub.XDU1350["guide_example"]
    UA = xdu1350_UA_kW_per_K()
    assert 240.0 < UA < 280.0                                    # well below the 342 kW/K of the Cr = 1 reading
    a = _approach_K(UA * 1e3, e["duty_kW"] * 1e3, e["T_primary_in_C"], e["primary_flow_Lpm"], e["secondary_flow_Lpm"])
    assert a == pytest.approx(e["T_secondary_supply_C"] - e["T_primary_in_C"], abs=1e-6)


def test_check_ratings_are_reachable_with_more_primary_flow():
    """The 1368 kW / 4 K and 2912 kW / 8 K ratings do not state the primary flow; with the fitted UA they need
    more primary flow than secondary (about 1450 and 2600 L/min), which is plausible for a rating point."""
    from coldplate_loop.calibration import rating_primary_flow_Lpm
    f_nom, f_max = rating_primary_flow_Lpm("nominal"), rating_primary_flow_Lpm("maximum")
    assert 1200.0 < f_nom < 2000.0 and 1800.0 < f_max < 3500.0
    assert xdu1350_UA_implied_by_maximum() > 300.0              # the old Cr = 1 reading, kept for comparison


def test_calibration_rack_curve_fits_lenovo_table():
    c = gb300_rack_curve()
    for Q, dp in zip(pub.LENOVO_GB300["flow_Lpm"], pub.LENOVO_GB300["rack_dp_psi"]):
        assert c.dp(Q * LPM) == pytest.approx(dp * pub.PSI_TO_PA, rel=0.02)
    assert 1.8 < c.n < 2.0     # turbulent-flow range


def test_check_lenovo_table_implies_constant_return_temperature():
    """Independent of the fit: at ~90 % of 135 kW, every row of the table gives the same return temperature (~55 C, water)."""
    P = pub.LENOVO_GB300["tdp_kW"] * pub.LENOVO_GB300["liquid_fraction"] * 1e3
    ret = []
    for T, Q in zip(pub.LENOVO_GB300["supply_C"], pub.LENOVO_GB300["flow_Lpm"]):
        rho = PropsSI("D", "T", T + 273.15, "P", 2e5, "Water")
        cp = PropsSI("C", "T", T + 273.15, "P", 2e5, "Water")
        ret.append(T + P / (rho * Q * LPM * cp))
    assert np.ptp(ret) < 1.0
    assert 54.0 < np.mean(ret) < 56.0


def test_check_xdu1350_can_meet_every_lenovo_requirement():
    """The CDU curve was fitted to the XDU1350 datasheet only; the Lenovo requirement is independent data."""
    cfg, _ = datasheet_configs("Cu_diamond_pin")
    speeds = []
    for T in pub.LENOVO_GB300["supply_C"]:
        s, ok = required_speed_for_supply(cfg, T)
        assert ok
        speeds.append(s)
    assert np.all(np.diff(speeds) > 0)
    assert speeds[-1] < 1.0          # 10 racks at 45 C supply: 1770 L/min, inside the XDU1350 maximum


def test_controlled_baseline_meets_requirement_and_balances(cu, cuw):
    for cfg, th, c in (cu, cuw):
        r = c.thermal
        assert not c.pump_limited and c.flow_shortfall_pct < 0.5
        assert np.allclose(rack_flows_Lpm(r.hyd, cfg.n_racks), required_rack_flow_Lpm(r.T_sup), rtol=0.01)
        assert r.Q_it_W == pytest.approx(10 * 121.5e3)
        assert r.Q_hx_W == pytest.approx(r.Q_it_W + r.Q_pump_W)
        assert r.Q_hx_W / 1e3 < pub.XDU1350["nominal"]["capacity_kW"]
        assert r.T_sup < pub.LENOVO_GB300["max_inlet_C"]
        assert 54.0 < r.T_ret < 57.0            # the Lenovo table's implied return temperature


def test_plate_bounds_ordering_matches_literature(cu, cuw):
    cfg, th, c_cu = cu
    _, th2, c_cuw = cuw
    r_cu, r_cuw = c_cu.thermal, c_cuw.thermal
    q = r_cu.flows_Lpm[0] / cfg.plates_per_rack
    scale = (q / th.q_ref_Lpm) ** -0.8
    P_plate = 121.5e3 / cfg.plates_per_rack
    expected = P_plate * (th2.R_conv_ref - th.R_conv_ref) * scale
    assert r_cuw.T_chip[0] - r_cu.T_chip[0] == pytest.approx(expected, rel=2e-3)
    assert r_cuw.T_chip_max > r_cu.T_chip_max


def test_blocked_rack_with_datasheet_data():
    from coldplate_loop.studies import blocked_branch
    base, blk, i, _ = blocked_branch(4)
    assert blk.converged and blk.no_flow[i]
    assert blk.hyd.flow_Lpm("pump") < base.hyd.flow_Lpm("pump")
    assert np.delete(blk.flows_Lpm, i).min() > base.flows_Lpm.max()
