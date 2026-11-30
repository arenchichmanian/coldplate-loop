"""Impossible inputs are rejected with a clear message instead of failing deep inside a solver."""

import pytest

from coldplate_loop.loop import LoopConfig
from coldplate_loop.thermal import ThermalConfig


@pytest.mark.parametrize("kw", [
    dict(rack_power_kW=-5.0), dict(rack_power_kW=[100.0, float("nan")]), dict(T_fws_in=150.0),
    dict(fws_flow_Lpm=0.0), dict(UA_kW_per_K=-1.0), dict(pump_efficiency=1.5), dict(R_cond=-0.01),
])
def test_thermal_config_rejects_impossible_inputs(kw):
    with pytest.raises(ValueError, match="invalid ThermalConfig|outside"):
        ThermalConfig(**kw)


@pytest.mark.parametrize("kw", [
    dict(n_racks=0), dict(n_racks=2.5), dict(return_type="sideways"), dict(main_diameter=0.0),
    dict(hose_length=-1.0), dict(plates_per_rack=0),
])
def test_loop_config_rejects_impossible_inputs(kw):
    with pytest.raises(ValueError):
        LoopConfig(**kw)


def test_defaults_and_zero_load_are_accepted():
    ThermalConfig()
    ThermalConfig(rack_power_kW=0.0)
    LoopConfig()
