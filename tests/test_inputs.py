"""Impossible inputs are rejected with a clear message instead of failing deep inside a solver."""

import pytest

from coldplate_loop.loop import LoopConfig
from coldplate_loop.thermal import ThermalConfig


@pytest.mark.parametrize("kw", [
    dict(rack_power_kW=-5.0), dict(rack_power_kW=[100.0, float("nan")]), dict(T_fws_in=150.0), dict(T_fws_in=-15.0),
    dict(fws_flow_Lpm=0.0), dict(UA_kW_per_K=-1.0), dict(pump_efficiency=1.5), dict(R_cond=-0.01),
])
def test_thermal_config_rejects_impossible_inputs(kw):
    with pytest.raises(ValueError, match="invalid ThermalConfig|outside"):
        ThermalConfig(**kw)


@pytest.mark.parametrize("kw", [
    dict(n_racks=0), dict(n_racks=2.5), dict(return_type="sideways"), dict(main_diameter=0.0),
    dict(hose_length=-1.0), dict(plates_per_rack=0),
    dict(valve_Kv=[10.0] * 9), dict(valve_Kv=[10.0] * 11), dict(valve_Kv=[10.0, -5.0] + [10.0] * 8),
    dict(valve_Kv=0.0), dict(valve_Kv=[10.0, "x"] + [10.0] * 8),
])
def test_loop_config_rejects_impossible_inputs(kw):
    with pytest.raises(ValueError):
        LoopConfig(**kw)


def test_defaults_and_zero_load_are_accepted():
    ThermalConfig()
    ThermalConfig(rack_power_kW=0.0)
    LoopConfig()
    LoopConfig(valve_Kv=5.0)
    LoopConfig(valve_Kv=[5.0] * 10)


def test_coolant_below_its_freezing_point_is_rejected_clearly():
    """Issue #33: PG25 freezes at about -9.8 C; asking for its properties below that names the cause."""
    from coldplate_loop.fluids import PG25, coolant, freezing_point_C
    assert freezing_point_C(PG25) == pytest.approx(-9.8, abs=0.2)
    with pytest.raises(ValueError, match="freezing point"):
        coolant(PG25, -15.0)
    coolant(PG25, -5.0)                                   # above its freezing point: fine
