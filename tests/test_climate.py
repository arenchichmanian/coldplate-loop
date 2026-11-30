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
