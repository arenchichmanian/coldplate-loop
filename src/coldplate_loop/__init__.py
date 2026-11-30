"""Hydraulic and thermal model of a data-centre direct-to-chip (cold-plate) liquid-cooling loop.

Layers, each built on the one before:
  * hydraulics: TCS loop network (CDU pump and heat exchanger, mains, manifolds, rack branches);
  * steady thermal (thermal.py) and pump-speed control to the vendor flow requirement (control.py);
  * datasheet-calibrated configuration (calibration.py) and the parametric studies (studies.py);
  * transients (transient.py, scenarios.py), reduced-order models (rom.py), Kalman filter
    (estimator.py), model-predictive control (mpc.py) and the Monte Carlo (uncertainty.py).

The main entry point of each layer is re-exported here. The neural-ODE ROM (rom_neural.py) is not,
because it needs PyTorch (the `neural` extra); import it directly. Modules not listed here
(e.g. `coldplate_loop.uncertainty`, `coldplate_loop.published`) are imported by name.
"""

from .calibration import datasheet_configs
from .components import (
    BalancingValve,
    CurveResistance,
    MinorLoss,
    Pipe,
    Pump,
    Series,
    friction_factor,
    reynolds,
)
from .control import ControlledResult, ConvergenceWarning, solve_controlled
from .estimator import KalmanFilter, kalman_filter
from .fluids import PG20, PG25, WATER, Fluid, coolant
from .loop import LoopConfig, build_tcs_loop, system_curve
from .mpc import MPC, MPCConfig, closed_loop
from .network import Network, Solution
from .rom import LinearROM, fit_rom, generate_training_data
from .studies import (
    blocked_branch,
    cdu_capacity_kW,
    facility_limit,
    facility_sweep,
    load_sweep,
    max_facility_temperature,
    pump_ceiling_sweep,
)
from .thermal import ThermalConfig, ThermalResult, solve_thermal
from .transient import Inputs, LoopTransient, TransientConfig

__all__ = [
    # hydraulics
    "Fluid", "coolant", "PG20", "PG25", "WATER",
    "Pipe", "MinorLoss", "CurveResistance", "BalancingValve", "Series", "Pump",
    "friction_factor", "reynolds",
    "Network", "Solution",
    "LoopConfig", "build_tcs_loop", "system_curve",
    # steady thermal and control
    "ThermalConfig", "ThermalResult", "solve_thermal",
    "ControlledResult", "ConvergenceWarning", "solve_controlled",
    # calibrated configuration and studies
    "datasheet_configs",
    "load_sweep", "facility_sweep", "pump_ceiling_sweep", "blocked_branch",
    "max_facility_temperature", "facility_limit", "cdu_capacity_kW",
    # transients, ROM, estimation, control
    "TransientConfig", "LoopTransient", "Inputs",
    "LinearROM", "fit_rom", "generate_training_data",
    "KalmanFilter", "kalman_filter",
    "MPCConfig", "MPC", "closed_loop",
]
