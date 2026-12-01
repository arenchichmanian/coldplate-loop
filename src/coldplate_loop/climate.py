"""Site climate and the facility-side cooling plant: hours, electricity and water over a year.

The loop model ends at the CDU's facility (primary) water. This module adds what makes that water:
four ASSUMED plant options rejecting the CDU duty to outdoor air,

  chiller        mechanical cooling all year (COP_CHILLER), condenser heat to a dry cooler: an upper
                 bound, no real plant in a cold climate runs this way
  economiser     chiller plus a waterside economiser coil that takes the whole load when the air is cold
                 enough; otherwise the chiller takes all of it (non-integrated, the fair baseline)
  cooling tower  open evaporative tower: little fan power, but water evaporates (and is bled off);
                 below 0 C outdoors it is assumed to run dry (no evaporation); basin heating not modelled
  dry cooler     air-cooled coil and fans only, no water; a trim chiller covers any hours where
                 outdoor air + approach is above the facility water the loop needs (an integrated
                 economiser: the coil keeps carrying its share while the chiller trims)

Outdoor weather comes from either of two sources. measured_year() loads the measured typical year for
the Hrazdan station (TMYx 2011-2025, published.HRAZDAN_TMYX): hourly dry bulb and relative humidity.
synthetic_year() SYNTHESISES hourly temperature from monthly average highs and lows (published.HRAZDAN):
a daily mean and swing interpolated between mid-month values, a sinusoidal day (peak 15:00) and a
random day-to-day anomaly (AR(1), sigma ASSUMED 3 K); it is kept for comparison and for sweeps.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import published as pub

H_FG_kJ_kg = 2430.0        # latent heat of water near 30 C


@dataclass
class Plant:
    """Facility-side plant assumptions (all ASSUMED unless noted)."""
    approach_K: float = 6.0            # dry cooler: facility water supply minus outdoor dry bulb at full fans
    fan_frac_dry: float = 0.020        # dry-cooler fan power at full speed, per kW of heat rejected
    fan_frac_tower: float = 0.008      # cooling-tower fan power per kW rejected
    tower_approach_K: float = 4.0      # tower: water out minus outdoor wet bulb
    latent_frac: float = 0.85          # share of tower heat leaving as evaporation
    cycles: float = 4.0                # cycles of concentration: blowdown = evaporation / (cycles - 1)
    COP_chiller: float = 5.0           # chiller electricity per kW of cooling (incl. its condenser fans)
    primary_pump_kW: float = 4.3       # facility pump: 150 kPa at 1200 L/min, 70 % wire-to-water
    rh: float = 0.55                   # outdoor relative humidity, all year (sets the tower's wet bulb)
    air_density: float = 0.98          # kg/m3 at 1675 m (pub.HRAZDAN_ELEVATION_m): ~82.8 kPa standard pressure
                                       # with ~22 C air; fan power ~ 1/density^2 for the same air mass

    @property
    def altitude_factor(self) -> float:
        return (1.20 / self.air_density) ** 2


def synthetic_year(site: dict = pub.HRAZDAN, sigma_K: float = 3.0, seed: int = 0) -> np.ndarray:
    """8760 hourly outdoor dry-bulb temperatures [C] from monthly average highs and lows."""
    hi, lo = np.asarray(site["high_C"], float), np.asarray(site["low_C"], float)
    mid = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) - np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) / 2
    day = np.arange(365) + 0.5
    xp = np.concatenate([mid - 365, mid, mid + 365])
    mean = np.interp(day, xp, np.tile((hi + lo) / 2, 3))
    swing = np.interp(day, xp, np.tile((hi - lo) / 2, 3))
    rng = np.random.default_rng(seed)
    phi = 0.7                                                   # day-to-day persistence (ASSUMED)
    a = np.zeros(365)
    for d in range(1, 365):
        a[d] = phi * a[d - 1] + rng.normal(0.0, sigma_K * np.sqrt(1 - phi**2))
    h = np.arange(24)
    T = (mean + a)[:, None] + swing[:, None] * np.cos(2 * np.pi * (h - 15) / 24)[None, :]
    return T.ravel()


def measured_year(path: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hourly outdoor dry bulb [C] and relative humidity [%] of the measured Hrazdan typical year (TMYx)."""
    path = Path(path) if path else Path(__file__).resolve().parents[2] / pub.HRAZDAN_TMYX["file"]
    with open(path) as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    return (np.array([float(r["T_dry_C"]) for r in rows]), np.array([float(r["RH_pct"]) for r in rows]))


def wet_bulb_C(T_dry: np.ndarray, rh: float | np.ndarray = 0.55) -> np.ndarray:
    """Stull (2011) wet-bulb approximation; rh as a fraction, fixed (ASSUMED 55 %) or hourly."""
    RH = rh * 100.0
    return (T_dry * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(T_dry + RH)
            - np.arctan(RH - 1.676331) + 0.00391838 * RH**1.5 * np.arctan(0.023101 * RH) - 4.686035)


def annual(T_out: np.ndarray, Q_kW: float, T_fws_C: float, cdu_pump_kW: float, plant: Plant = Plant(),
           rh_pct: np.ndarray | None = None) -> dict:
    """Electricity [MWh/yr] and water [m3/yr] for each plant option, holding facility water at T_fws_C.

    Dry cooler: fans slow down when the air is colder than needed. Required air flow ~ 1 / (T_fws - T_out)
    against the design approach, fan power ~ air flow^3 (affinity laws), capped at full speed. In hours
    where T_out + approach > T_fws, the coil at full fans covers the share (T_fws - T_out) / approach of
    the heat and a trim chiller the rest. rh_pct gives hourly relative humidity [%] (a measured year);
    without it the fixed plant.rh is used.
    """
    n = len(T_out)
    base_kW = cdu_pump_kW + plant.primary_pump_kW
    # chiller only
    chiller_kWh = (Q_kW / plant.COP_chiller + base_kW) * n
    # cooling tower (assumed always able to reach T_fws: checked against wet bulb below)
    # tower fans slow down the same way as the dry cooler's, on the wet-bulb margin
    T_wb = wet_bulb_C(T_out, plant.rh if rh_pct is None else np.asarray(rh_pct) / 100.0)
    wb_margin = T_fws_C - T_wb
    tower_speed = np.where(wb_margin > plant.tower_approach_K, plant.tower_approach_K / np.maximum(wb_margin, 1e-9), 1.0)
    tower_kWh = float(np.sum(Q_kW * plant.fan_frac_tower * plant.altitude_factor * tower_speed**3 + base_kW))
    # below 0 C outdoors the tower is assumed to run dry (or be bypassed to a dry coil): no evaporation or blowdown
    latent = np.where(T_out < 0.0, 0.0, plant.latent_frac)
    evap_kg = float(np.sum(Q_kW * latent / H_FG_kJ_kg)) * 3600
    water_m3 = evap_kg / 1000 * (1 + 1 / (plant.cycles - 1))
    tower_dry_h = int(np.sum(T_out < 0.0))
    tower_short_h = int(np.sum(T_wb + plant.tower_approach_K > T_fws_C))
    # dry cooler with trim chiller
    margin = T_fws_C - T_out
    frac_air = np.clip(margin / plant.approach_K, 0.0, 1.0)          # share the coil can reject at full fans
    fan_speed = np.where(margin > plant.approach_K, plant.approach_K / np.maximum(margin, 1e-9), 1.0)
    fan_speed = np.where(margin <= 0.0, 0.0, fan_speed)              # air at or above the water: coil rejects nothing, fans off
    fan_kW = Q_kW * plant.fan_frac_dry * plant.altitude_factor * fan_speed**3
    trim_kW = Q_kW * (1 - frac_air) / plant.COP_chiller
    dry_kWh = float(np.sum(fan_kW + trim_kW + base_kW))
    trim_h = int(np.sum(frac_air < 1.0))
    # chiller with a (non-integrated) waterside economiser: the same coil carries the load alone when it can;
    # in any other hour the chiller carries all of it and the coil is bypassed
    free = frac_air >= 1.0
    econ_kWh = float(np.sum(np.where(free, fan_kW, Q_kW / plant.COP_chiller) + base_kW))
    return dict(
        T_fws_C=T_fws_C, Q_kW=Q_kW,
        chiller_MWh=chiller_kWh / 1e3, econ_MWh=econ_kWh / 1e3, tower_MWh=tower_kWh / 1e3, dry_MWh=dry_kWh / 1e3,
        tower_water_m3=water_m3, tower_short_h=tower_short_h, tower_dry_h=tower_dry_h, dry_trim_h=trim_h,
        dry_trim_MWh=float(np.sum(trim_kW)) / 1e3,
        WUE_tower_L_per_kWh=water_m3 * 1000 / (Q_kW * n),
    )
