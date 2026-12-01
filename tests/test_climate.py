"""Climate and plant-energy module: synthetic year and annual energy/water bookkeeping."""

import numpy as np
import pytest

from coldplate_loop.climate import Plant, annual, synthetic_year


def test_synthetic_hrazdan_year_matches_the_monthly_averages():
    T = synthetic_year(seed=0)
    assert T.shape == (8760,)
    assert 4.0 < T.mean() < 7.0                          # published annual mean about 5 C
    july = T[181 * 24:212 * 24].reshape(-1, 24)
    assert july.max(axis=1).mean() == pytest.approx(22.0, abs=2.5)   # July average high 22 C
    assert T.max() < 37.8                                # below the 1976 station record


def test_annual_bookkeeping():
    T = np.full(8760, 10.0)                              # mild constant year
    r = annual(T, Q_kW=1000.0, T_fws_C=32.0, cdu_pump_kW=1.0, plant=Plant())
    assert r["dry_trim_h"] == 0 and r["dry_trim_MWh"] == 0.0
    assert r["chiller_MWh"] == pytest.approx((1000 / 5 + 1 + 4.3) * 8.76)
    # evaporation: 1000 kW x 0.85 / 2430 kJ/kg, plus blowdown 1/3 of it at 4 cycles
    assert r["tower_water_m3"] == pytest.approx(1000 * 0.85 / 2430 * 3600 * 8760 / 1000 * 4 / 3)
    hot = annual(np.full(8760, 30.0), 1000.0, 32.0, 1.0, Plant())     # 30 + 6 K approach > 32: trim all year
    assert hot["dry_trim_h"] == 8760 and hot["dry_MWh"] > r["dry_MWh"]


def test_dry_cooler_fans_off_when_air_is_above_the_water():
    # 40 C air, 32 C water: the coil rejects nothing, so only the trim chiller and pumps draw power
    r = annual(np.full(8760, 40.0), Q_kW=1000.0, T_fws_C=32.0, cdu_pump_kW=1.0, plant=Plant())
    assert r["dry_trim_h"] == 8760
    assert r["dry_MWh"] == pytest.approx((1000 / 5 + 1 + 4.3) * 8.76)


def test_tower_uses_no_water_below_freezing():
    T = np.concatenate([np.full(4380, -5.0), np.full(4380, 10.0)])
    r = annual(T, Q_kW=1000.0, T_fws_C=32.0, cdu_pump_kW=1.0, plant=Plant())
    full = annual(np.full(8760, 10.0), 1000.0, 32.0, 1.0, Plant())
    assert r["tower_dry_h"] == 4380
    assert r["tower_water_m3"] == pytest.approx(full["tower_water_m3"] / 2)


def test_air_density_matches_the_site_elevation():
    from coldplate_loop import published as pub
    p_Pa = 101325 * (1 - 2.25577e-5 * pub.HRAZDAN_ELEVATION_m) ** 5.25588    # standard atmosphere
    rho_22C = p_Pa / (287.05 * 295.15)
    assert Plant().air_density == pytest.approx(rho_22C, rel=0.01)


def test_economiser_sits_between_dry_cooler_and_chiller():
    mild = annual(np.full(8760, 10.0), 1000.0, 32.0, 1.0, Plant())        # coil carries everything
    assert mild["econ_MWh"] == pytest.approx(mild["dry_MWh"])
    warm = annual(np.full(8760, 30.0), 1000.0, 32.0, 1.0, Plant())        # coil only part: chiller takes it all
    assert warm["econ_MWh"] == pytest.approx(warm["chiller_MWh"])
    assert warm["dry_MWh"] < warm["econ_MWh"]
    year = annual(synthetic_year(seed=0), 1000.0, 32.0, 1.0, Plant())
    assert year["dry_MWh"] <= year["econ_MWh"] < year["chiller_MWh"]


def test_wider_approach_needs_more_trim_hours():
    T = synthetic_year(seed=0)
    trims = [annual(T, 1000.0, 32.0, 1.0, Plant(approach_K=a))["dry_trim_h"] for a in (4.0, 6.0, 8.0, 10.0)]
    assert trims == sorted(trims) and trims[-1] > trims[0]


def test_measured_hrazdan_year_loads():
    from coldplate_loop.climate import measured_year
    T, RH = measured_year()
    assert T.shape == RH.shape == (8760,)
    assert -25.0 < T.min() and T.max() < 37.8                 # inside the station records
    assert 4.0 < T.mean() < 9.0 and 0.0 < RH.min() and RH.max() <= 100.0
    r = annual(T, 1000.0, 32.0, 1.0, Plant(), rh_pct=RH)
    assert r["dry_trim_h"] > 0 and r["dry_MWh"] <= r["econ_MWh"] < r["chiller_MWh"]
