"""Controlled solve: convergence is reported, not assumed (issue #12); the lowest fixed point is returned (issue #25)."""

import warnings
from dataclasses import replace

import pytest

from coldplate_loop.calibration import datasheet_configs
from coldplate_loop.control import ConvergenceWarning, solve_controlled, speed_for_total_flow, solve_thermal
from coldplate_loop.calibration import required_rack_flow_Lpm
from coldplate_loop.fluids import coolant


@pytest.fixture(scope="module")
def configs():
    return datasheet_configs("Cu_diamond_pin")


def test_baseline_converges_and_reports_it(configs):
    cfg, th = configs
    c = solve_controlled(cfg, th)
    assert c.converged and c.iterations <= 6
    assert c.thermal.T_sup == pytest.approx(33.014, abs=0.01)          # unchanged by the new iteration scheme


@pytest.mark.slow
def test_high_load_converges_quickly(configs):
    """300 kW/rack used to stop at max_iter (40) unconverged; the march with secant steps needs about a dozen."""
    cfg, th = configs
    c = solve_controlled(cfg, replace(th, rack_power_kW=300.0), tol=1e-6)
    assert c.converged and c.iterations < 15
    assert c.thermal.T_sup == pytest.approx(39.83, abs=0.02)


@pytest.mark.slow
def test_past_the_end_of_the_lenovo_table_converges(configs):
    """At 400 kW/rack the fixed point (52.3 C) lies beyond the 45 C kink of the flow table."""
    cfg, th = configs
    c = solve_controlled(cfg, replace(th, rack_power_kW=400.0))
    assert c.converged and c.out_of_spec_supply
    assert c.thermal.T_sup == pytest.approx(52.29, abs=0.05)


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
    speed, _ = speed_for_total_flow(c, c.n_racks * required_rack_flow_Lpm(T))
    return solve_thermal(replace(c, pump=replace(c.pump, speed=speed)), th).T_sup - T


@pytest.mark.slow
def test_lowest_of_several_fixed_points_is_returned(configs):
    """Issue #25: at 278.955 kW/rack and 32 C facility water, g(T) - T changes sign three times
    (about 36.2, 41.0 and 46.2 C). The solver must return the lowest, whatever the iteration would
    otherwise drift to."""
    cfg, th = configs
    th = replace(th, T_fws_in=32.0, rack_power_kW=278.955)
    signs = [_residual(cfg, th, T) > 0 for T in (35.0, 37.0, 42.0, 47.0)]
    assert signs == [True, False, True, False]                         # three crossings really exist
    c = solve_controlled(cfg, th)
    assert c.converged and not c.out_of_spec_supply
    assert c.thermal.T_sup == pytest.approx(36.23, abs=0.02)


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
    lower = solve_controlled(cfg, replace(th, T_fws_in=32.0, rack_power_kW=250.0))
    th_hi = replace(th, T_fws_in=32.0, rack_power_kW=278.955)
    cold = solve_controlled(cfg, th_hi)
    warm = solve_controlled(cfg, th_hi, T_floor=lower.thermal.T_sup)
    assert warm.thermal.T_sup == pytest.approx(cold.thermal.T_sup, abs=0.01)    # solver tolerance: |f| < 1e-3 K, slope ~0.15
    assert warm.thermal.T_sup == pytest.approx(36.23, abs=0.02)
    bad = solve_controlled(cfg, th_hi, T_floor=47.0)                # floor above the answer: detected, ignored
    assert bad.thermal.T_sup == pytest.approx(36.23, abs=0.02)
