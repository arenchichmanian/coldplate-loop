"""Coolant properties from CoolProp.

The whole loop uses one set of properties, evaluated at one temperature:
the mean loop temperature, updated as the steady thermal solve iterates
(thermal.solve_thermal); supply + 8 C in the controlled pump-speed search
(control.py); and the steady mean, held fixed, in the transient model.
The supply and return legs differ by the coolant temperature rise (~10 K),
which changes viscosity by ~10 %; that difference is not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass

from CoolProp.CoolProp import PropsSI

PG25 = "INCOMP::MPG[0.25]"  # propylene glycol / water, 25 % by mass (common TCS coolant)
PG20 = "INCOMP::MPG[0.2]"   # 20 % propylene glycol: the XDU1350 primary-side rating fluid (issue #40)
WATER = "Water"

P_SYSTEM_ABS_Pa = 2.0e5   # loop pressurisation, absolute (~2 bar abs)
P_ATM_Pa = 1.013e5        # atmospheric pressure


@dataclass(frozen=True)
class Fluid:
    name: str
    T: float    # K
    rho: float  # kg/m3
    mu: float   # Pa.s (dynamic viscosity)
    cp: float   # J/(kg.K)
    k: float    # W/(m.K)

    @property
    def nu(self) -> float:
        """Kinematic viscosity, m2/s."""
        return self.mu / self.rho


def freezing_point_C(fluid: str) -> float:
    """Freezing point [C]: CoolProp's T_freeze for incompressible mixtures, 0 C for pure water."""
    if fluid.startswith("INCOMP::"):
        return float(PropsSI("T_freeze", "T", 300.0, "P", P_SYSTEM_ABS_Pa, fluid)) - 273.15
    return 0.0


def coolant(fluid: str = PG25, T_C: float = 35.0, p_Pa: float = P_SYSTEM_ABS_Pa) -> Fluid:
    """Return coolant properties at temperature T_C (deg C) and absolute pressure p_Pa."""
    T = T_C + 273.15
    T_freeze = freezing_point_C(fluid)
    if T_C <= T_freeze:
        raise ValueError(f"{fluid} at {T_C:.1f} C is at or below its freezing point ({T_freeze:.1f} C)")

    def get(key: str) -> float:
        return float(PropsSI(key, "T", T, "P", p_Pa, fluid))

    return Fluid(fluid, T, get("D"), get("V"), get("C"), get("L"))
