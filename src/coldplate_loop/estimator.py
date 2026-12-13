"""Kalman filter on the bilinear ROM: estimate the loop state (and the unmeasured hottest-plate
temperature) from noisy supply and return sensors only.

The ROM is z[k+1] = A_eff(s_k) z[k] + B u[k] + N_P (P/s) + c, with
A_eff(s) = A + [[Nb_s * s, 0], [0, 0]] (the bilinear term is linear in z for a known pump speed, so
the model is linear time-varying and the ordinary Kalman filter applies exactly). Measurements:
y = H z + v, H selecting supply and return (the first two outputs); the plate temperature is the
third state and is NOT measured, so its estimate is the filter's inference.

Process-noise structure (issue #46). The state z is a time-delay vector of past outputs, and the
plate row of A combines lagged supply and return values with large coefficients of both signs.
Putting process noise on z lets every measurement update move those lagged values, and the plate row
amplifies the 0.3 K sensor noise (plate RMSE 2.6 K against 0.8 K open loop). Instead, by default
the model mismatch is carried by a slowly drifting disturbance on an input, here an offset on the
facility water temperature (a random walk, q_dist per step), and z has no process noise of its own:
  z[k+1] = step(z[k], u[k] + E b[k]),   b[k+1] = b[k] + w,   w ~ N(0, q_dist^2)
The two sensors identify the offset; the plate then follows the ROM's own dynamics, so it stays as
smooth as the open-loop model while inheriting the correction. The unmeasured outputs (the plate) get
a small process noise of their own, q_unmeasured, on the newest delay block: with none, the filter
would report a plate uncertainty of about 0.03 K against an actual error of about 0.75 K. With
0.1 K per step its own 2-sigma band holds about 95 % of the actual plate errors, and because the plate
is not measured, this noise does not bring sensor noise back into the estimate. Physically, an effective facility
temperature offset is what a heat exchanger performing differently from the model looks like; it
also absorbs the ROM's own fit error, so its value is a correction, not a diagnosis of the plant.
disturbance_inputs=(), q_unmeasured=0 and q_process > 0 give the previous (state-noise) filter, for comparison.

All noise levels are tuning knobs (ASSUMED); the filter is checked against the full nonlinear model,
from which the measurements are generated with added noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rom import SPEED_GUARD, LinearROM

FACILITY_TEMP_INPUT = 1          # index of T_fws in the ROM inputs (P_frac, T_fws, s_cmd)


@dataclass
class KalmanResult:
    t: np.ndarray
    z_hat: np.ndarray       # (nt, order)
    y_hat: np.ndarray       # (nt, ny) estimated outputs (incl. unmeasured plate)
    y_meas: np.ndarray      # (nt, ny) noisy measurements (NaN for unmeasured)
    P_diag: np.ndarray      # (nt, ny) estimate variance of the outputs
    offset: np.ndarray      # (nt, nu) estimated input offsets (zeros for inputs without a disturbance)


class KalmanFilter:
    """Kalman filter on a LinearROM (bilinear or linear), optionally augmented with input-disturbance
    states. One implementation, used by kalman_filter below and by mpc.closed_loop (issue #14).

    predict(u): z <- rom.step(z, u + offset), b <- b;  P <- F P F^T + Q  (F exact for a known pump speed)
    update(y):  standard measurement update on the measured outputs.
    q_process: noise on the newest delay block of z, all outputs (0 by default, see the module docstring).
    q_unmeasured: extra noise on the newest-block entries of the outputs that are not measured (the plate).
    disturbance_inputs / q_dist / P0_dist: which inputs carry a random-walk offset, its step noise and
    initial variance.
    """

    def __init__(self, rom: LinearROM, z0: np.ndarray, P0: float = 25.0, q_process: float = 0.0,
                 sigma_meas: float = 0.3, measured=(0, 1), disturbance_inputs=(FACILITY_TEMP_INPUT,),
                 q_dist: float = 0.02, P0_dist: float = 1.0, q_unmeasured: float = 0.1):
        self.rom = rom
        nz, ny = rom.order, rom.ny
        self.nz = nz
        self.dist = list(disturbance_inputs)
        nb = len(self.dist)
        n = nz + nb
        self.meas = list(measured)
        self.H = np.zeros((len(self.meas), n))
        self.H[np.arange(len(self.meas)), self.meas] = 1.0
        self.R = sigma_meas**2 * np.eye(len(self.meas))
        self.Q = np.zeros((n, n))
        self.Q[:ny, :ny] = q_process**2 * np.eye(ny)
        for j in set(range(ny)) - set(self.meas):
            self.Q[j, j] += q_unmeasured**2
        self.Q[nz:, nz:] = q_dist**2 * np.eye(nb)
        self.x = np.concatenate([np.asarray(z0, float), np.zeros(nb)])
        self.P = np.diag([P0] * nz + [P0_dist] * nb)

    @property
    def z(self) -> np.ndarray:
        """ROM state estimate (delay vector of supply, return, plate)."""
        return self.x[: self.nz]

    @property
    def input_offset(self) -> np.ndarray:
        """Estimated offset on each ROM input (zero where no disturbance is modelled). Add it to the
        known inputs when predicting with the ROM, e.g. in the MPC."""
        off = np.zeros(self.rom.B.shape[1])
        off[self.dist] = self.x[self.nz:]
        return off

    def _input_jacobian(self, u: np.ndarray) -> np.ndarray:
        """d z[k+1] / d u_j for the disturbed inputs (nz x nb): B column, plus the bilinear P/s term for the load."""
        cols = []
        for j in self.dist:
            g = self.rom.B[:, j].copy()
            if j == 0 and self.rom.Nb is not None:
                g[: self.rom.ny] += self.rom.Nb[:, self.rom.ny] / max(u[2], SPEED_GUARD)
            cols.append(g)
        return np.column_stack(cols) if cols else np.zeros((self.nz, 0))

    def predict(self, u: np.ndarray) -> None:
        u_eff = np.asarray(u, float) + self.input_offset
        n = len(self.x)
        F = np.eye(n)
        F[: self.nz, : self.nz] = self.rom.A_eff(u_eff[2])
        F[: self.nz, self.nz:] = self._input_jacobian(u_eff)
        self.x = np.concatenate([self.rom.step(self.z, u_eff), self.x[self.nz:]])
        self.P = F @ self.P @ F.T + self.Q

    def update(self, y_meas: np.ndarray) -> None:
        """y_meas: values of the measured outputs only, in the order given by `measured`."""
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y_meas_pred = y_meas - self.H @ self.x
        self.x = self.x + K @ y_meas_pred
        I_KH = np.eye(len(self.x)) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    @property
    def y_hat(self) -> np.ndarray:
        return self.z[: self.rom.ny]


def kalman_filter(rom: LinearROM, U: np.ndarray, Y_true: np.ndarray, measured=(0, 1), sigma_meas: float = 0.3,
                  q_process: float = 0.0, seed: int = 0, z0: np.ndarray | None = None, P0: float = 25.0,
                  disturbance_inputs=(FACILITY_TEMP_INPUT,), q_dist: float = 0.02,
                  q_unmeasured: float = 0.1) -> KalmanResult:
    """Run the filter over inputs U with measurements drawn from Y_true + N(0, sigma_meas^2) on `measured` outputs."""
    rng = np.random.default_rng(seed)
    nt, ny, nz = U.shape[0], rom.ny, rom.order
    meas = list(measured)
    y_meas = np.full((nt, ny), np.nan)
    y_meas[:, meas] = Y_true[:, meas] + rng.normal(0.0, sigma_meas, (nt, len(meas)))
    # initial state: the delay vector from the first d measurements; unmeasured outputs start at the
    # measured return temperature, or at the first measured output when the return is not measured
    if z0 is None:
        y0 = y_meas[rom.d - 1::-1].copy()
        ref = 1 if 1 in meas else (meas[0] if meas else 0)
        for j in range(ny):
            if j not in meas:
                y0[:, j] = y0[:, ref]
        z0 = y0[: rom.d].reshape(-1)
    kf = KalmanFilter(rom, z0, P0=P0, q_process=q_process, sigma_meas=sigma_meas, measured=meas,
                      disturbance_inputs=disturbance_inputs, q_dist=q_dist, q_unmeasured=q_unmeasured)
    z_hat = np.zeros((nt, nz))
    P_diag = np.zeros((nt, ny))
    offset = np.zeros((nt, U.shape[1]))
    for k in range(nt):
        if k >= rom.d:
            kf.predict(U[k - 1])                      # time-varying A at the previous step's commanded speed
            kf.update(y_meas[k, meas])
        z_hat[k] = kf.z
        P_diag[k] = np.diag(kf.P)[:ny]
        offset[k] = kf.input_offset
    return KalmanResult(np.arange(nt) * rom.dt, z_hat, z_hat[:, :ny], y_meas, P_diag, offset)
