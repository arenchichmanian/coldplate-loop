"""Controlled solve: convergence is reported, not assumed (issue #12); the lowest fixed point is returned (issue #25)."""

import warnings
from dataclasses import replace

import pytest

from coldplate_loop.calibration import datasheet_configs, required_rack_flow_Lpm
from coldplate_loop.control import (
    ConvergenceWarning,
    solve_controlled,
    solve_thermal,
    speed_for_rack_flow,
    speed_for_total_flow,
)
from coldplate_loop.fluids import coolant


@pytest.fixture(scope="module")
def configs():
    return datasheet_configs("Cu_diamond_pin")


def test_baseline_converges_and_reports_it(configs):
    cfg, th = configs
    c = solve_controlled(cfg, th)
    assert c.converged and c.iterations <= 6
    assert c.thermal.T_sup == pytest.approx(34.364, abs=0.01)          # per-rack flow (#41), UA from the Vertiv guide (#44), PG20 facility side (#40)


@pytest.mark.slow
def test_high_load_converges_quickly(configs):
    """High load (205 kW/rack, just below the tipping point, which is 210-212 kW with the PG20 facility side
    of #40) converges in about a dozen evaluations."""
    cfg, th = configs
    c = solve_controlled(cfg, replace(th, rack_power_kW=205.0), tol=1e-6)
    assert c.converged and c.iterations < 15
    assert c.thermal.T_sup == pytest.approx(39.37, abs=0.03)


@pytest.mark.slow
def test_past_the_end_of_the_lenovo_table_converges(configs):
    """At 400 kW/rack the fixed point (56.7 C) lies beyond the 45 C kink of the flow table."""
    cfg, th = configs
    c = solve_controlled(cfg, replace(th, rack_power_kW=400.0))
    assert c.converged and c.out_of_spec_supply
    assert c.thermal.T_sup == pytest.approx(56.72, abs=0.05)


def test_non_convergence_is_flagged_and_warned(configs):
    cfg, th = configs
    with pytest.warns(ConvergenceWarning):
        c = solve_controlled(cfg, replace(th, rack_power_kW=300.0), max_iter=2)
    assert not c.converged
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = solve_controlled(cfg, replace(th, rack_power_kW=300.0), max_iter=2, warn=False)
    assert not c.converged


def _residual(cfg, th, T):
    """g(T) - T, built the same way solve_controlled builds it."""
    c = replace(cfg, fluid=coolant(cfg.fluid.name, T + 8.0))
    speed, _ = speed_for_rack_flow(c, required_rack_flow_Lpm(T))
    return solve_thermal(replace(c, pump=replace(c.pump, speed=speed)), th).T_sup - T


@pytest.mark.slow
def test_lowest_of_several_fixed_points_is_returned(configs):
    """Issue #25: at 207 kW/rack and 32 C facility water (with the #44 UA and the #40 PG20 facility side),
    g(T) - T changes sign three times (about 39.6, 40.6 and 44.1 C). The solver must return the lowest,
    whatever the iteration would otherwise drift to."""
    cfg, th = configs
    th = replace(th, T_fws_in=32.0, rack_power_kW=207.0)
    signs = [_residual(cfg, th, T) > 0 for T in (38.5, 40.1, 42.0, 45.5)]
    assert signs == [True, False, True, False]                         # three crossings really exist
    c = solve_controlled(cfg, th)
    assert c.converged and not c.out_of_spec_supply
    assert c.thermal.T_sup == pytest.approx(39.58, abs=0.02)


def test_direct_pump_speed_delivers_the_target_flow(configs):
    """Issue #22: the speed from the pump-curve quadratic, run back through the network, gives the target."""
    from coldplate_loop.control import total_flow_Lpm
    cfg, _ = configs
    for target in (600.0, 819.0, 1500.0):
        s, ok = speed_for_total_flow(cfg, target)
        assert ok and total_flow_Lpm(cfg, s) == pytest.approx(target, rel=1e-6)
    s, ok = speed_for_total_flow(cfg, 5000.0)                       # beyond the pump: flagged, capped
    assert not ok and s == 1.0


@pytest.mark.slow
def test_warm_start_from_a_lower_case_gives_the_same_answer(configs):
    """Issue #22: starting the climb at the answer of a lower-load case changes nothing (issue #25 case)."""
    cfg, th = configs
    lower = solve_controlled(cfg, replace(th, T_fws_in=32.0, rack_power_kW=190.0))
    th_hi = replace(th, T_fws_in=32.0, rack_power_kW=207.0)
    cold = solve_controlled(cfg, th_hi)
    warm = solve_controlled(cfg, th_hi, T_floor=lower.thermal.T_sup)
    assert warm.thermal.T_sup == pytest.approx(cold.thermal.T_sup, abs=0.01)    # solver tolerance: |f| < 1e-3 K, slope ~0.15
    assert warm.thermal.T_sup == pytest.approx(39.58, abs=0.02)
    bad = solve_controlled(cfg, th_hi, T_floor=46.0)                # floor above the answer: detected, ignored
    assert bad.thermal.T_sup == pytest.approx(39.58, abs=0.02)


def test_worst_rack_gets_the_required_flow_even_with_a_throttled_valve(configs):
    """Issue #41: the requirement is per rack; a throttled branch is made up by more total flow."""
    cfg, th = configs
    c = solve_controlled(cfg, th)
    assert c.thermal.flows_Lpm.min() >= c.Q_required_rack_Lpm * 0.999 and c.flow_shortfall_pct < 0.1
    kv = [120.0] * cfg.n_racks
    kv[3] = 8.0
    c2 = solve_controlled(replace(cfg, valve_Kv=kv), th)
    assert c2.thermal.flows_Lpm[3] == pytest.approx(c2.thermal.flows_Lpm.min())
    assert c2.thermal.flows_Lpm.min() >= c2.Q_required_rack_Lpm * 0.999 and c2.flow_shortfall_pct < 0.1
