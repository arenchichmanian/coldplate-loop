"""Steady incompressible pipe-network solver (nodal formulation).

Unknowns: gauge pressure p at every node except a reference node, and the
volumetric flow Q in every edge.

Equations
  * mass balance at each non-reference node:  sum(Q_in) - sum(Q_out) = 0
  * one equation per edge:
        normal edge   p_from - p_to - dp_e(Q_e) = 0
        closed edge   Q_e = 0                          (blocked branch / shut valve)
        fixed flow    Q_e - Q_set = 0                  (used to trace a system curve)

For a closed loop the reference node is the pressurisation point (expansion
vessel at pump suction); its pressure is fixed, which removes the redundant
mass balance. The square system is solved with scipy.optimize.root
(MINPACK hybrid Powell), with pressures scaled to kPa and flows to L/s.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root

from .fluids import Fluid

# Solver units: the unknown vector x holds pressures in kPa and flows in L/s, and each residual
# component comes out in the matching unit (kPa for edge laws, L/s for mass balances), so MINPACK
# sees O(1) numbers. SI values are recovered with these factors.
PA_PER_KPA = 1e3       # Pa per kPa of solver pressure
M3S_PER_LS = 1e-3      # m3/s per L/s of solver flow


class _WarmStartCache:
    """Last converged solution of each network layout (same nodes, edges, closed edges, fixed-flow edges).

    Warm start (issue #22): the network has one solution, so starting from a nearby one changes only how
    fast Powell gets there, not where; a failed warm start falls back to a cold start. It is process-local
    state, so a solve's starting point depends on what this process solved before (issue #37). To check a
    result without it, or to make runs independent of order:
      * clear_warm_start()                  forget every stored solution
      * with cold_start(): ...              no warm start (and nothing stored) inside the block
      * set_warm_start(False)               off for the rest of the process
      * COLDPLATE_WARM_START=0              off from the start (environment variable)
      * Network.solve(warm=False)           one cold solve
    Bounded to MAX_LAYOUTS (least recently used dropped) and guarded by a lock, so threads can share it.
    """

    MAX_LAYOUTS = 64

    def __init__(self) -> None:
        self._x: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.enabled = os.environ.get("COLDPLATE_WARM_START", "1").strip().lower() not in ("0", "false", "no", "off")

    def get(self, layout: tuple) -> np.ndarray | None:
        with self._lock:
            x = self._x.get(layout)
            if x is not None:
                self._x.move_to_end(layout)
                x = x.copy()
            return x

    def put(self, layout: tuple, x: np.ndarray) -> None:
        with self._lock:
            self._x[layout] = x.copy()
            self._x.move_to_end(layout)
            while len(self._x) > self.MAX_LAYOUTS:
                self._x.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._x.clear()

    def __len__(self) -> int:
        return len(self._x)


_LAST_X = _WarmStartCache()


def clear_warm_start() -> None:
    """Forget every stored network solution: the next solve of each layout starts cold."""
    _LAST_X.clear()


def set_warm_start(enabled: bool) -> bool:
    """Turn the network warm start on or off for this process. Returns the previous setting."""
    previous, _LAST_X.enabled = _LAST_X.enabled, bool(enabled)
    return previous


@contextmanager
def cold_start() -> Iterator[None]:
    """Solve without the warm start inside the block (nothing is read or stored), e.g. to check a result.
    Not for use while other threads are solving: the switch is process-wide."""
    previous = set_warm_start(False)
    try:
        yield
    finally:
        set_warm_start(previous)


@dataclass
class Edge:
    name: str
    n_from: str
    n_to: str
    element: object
    closed: bool = False


@dataclass
class Solution:
    flows: dict[str, float]      # m3/s, per edge
    pressures: dict[str, float]  # Pa gauge, per node
    edges: dict[str, Edge]
    fluid: Fluid
    converged: bool
    residual_norm: float
    message: str = ""

    def flow_Lpm(self, edge: str) -> float:
        return self.flows[edge] * 60_000.0

    def edge_dp(self, edge: str) -> float:
        """p_from - p_to across an edge, Pa."""
        e = self.edges[edge]
        return self.pressures[e.n_from] - self.pressures[e.n_to]


@dataclass
class Network:
    fluid: Fluid
    ref_node: str
    ref_pressure: float = 0.0  # Pa gauge
    edges: dict[str, Edge] = field(default_factory=dict)

    def add(self, name: str, n_from: str, n_to: str, element, closed: bool = False) -> Edge:
        if name in self.edges:
            raise ValueError(f"duplicate edge {name!r}")
        e = Edge(name, n_from, n_to, element, closed)
        self.edges[name] = e
        return e

    @property
    def nodes(self) -> list[str]:
        seen: dict[str, None] = {}
        for e in self.edges.values():
            seen.setdefault(e.n_from)
            seen.setdefault(e.n_to)
        return list(seen)

    @staticmethod
    def _mass_balance(edges: list[Edge], node_idx: dict[str, int], Q: np.ndarray) -> np.ndarray:
        """Nodal flow residuals in L/s: sum(Q_in) - sum(Q_out) at each non-reference node."""
        r = np.zeros(len(node_idx))
        for k, e in enumerate(edges):
            if e.n_from in node_idx:
                r[node_idx[e.n_from]] -= Q[k] / M3S_PER_LS
            if e.n_to in node_idx:
                r[node_idx[e.n_to]] += Q[k] / M3S_PER_LS
        return r

    def _edge_law(self, e: Edge, p: dict[str, float], Qk: float, fixed_flow: dict[str, float]) -> float:
        """One edge equation in kPa (L/s for the algebraic constraints):
        closed edge Q = 0; fixed-flow edge Q = Q_set; otherwise p_from - p_to - dp_e(Q) = 0."""
        if e.closed:
            return Qk / M3S_PER_LS
        if e.name in fixed_flow:
            return (Qk - fixed_flow[e.name]) / M3S_PER_LS
        return (p[e.n_from] - p[e.n_to] - e.element.dp(Qk, self.fluid)) / PA_PER_KPA

    def solve(self, fixed_flow: dict[str, float] | None = None,
              Q_guess: dict[str, float] | float = 1e-3, warm: bool = True) -> Solution:
        fixed_flow = fixed_flow or {}
        nodes = self.nodes
        if self.ref_node not in nodes:
            raise ValueError("reference node is not in the network")
        free_nodes = [n for n in nodes if n != self.ref_node]
        node_idx = {n: i for i, n in enumerate(free_nodes)}
        edges = list(self.edges.values())
        n_p, n_q = len(free_nodes), len(edges)

        def unpack(x):
            p = {self.ref_node: self.ref_pressure}
            for n, i in node_idx.items():
                p[n] = x[i] * PA_PER_KPA          # kPa -> Pa
            Q = x[n_p:] * M3S_PER_LS               # L/s -> m3/s
            return p, Q

        def residual(x):
            p, Q = unpack(x)
            r = np.empty(n_p + n_q)
            r[:n_p] = self._mass_balance(edges, node_idx, Q)
            r[n_p:] = [self._edge_law(e, p, Q[k], fixed_flow) for k, e in enumerate(edges)]
            return r

        x_cold = np.zeros(n_p + n_q)
        for k, e in enumerate(edges):
            g = Q_guess.get(e.name, 1e-3) if isinstance(Q_guess, dict) else Q_guess
            x_cold[n_p + k] = 0.0 if e.closed else g / M3S_PER_LS
        layout = (tuple(free_nodes), tuple((e.name, e.n_from, e.n_to, e.closed) for e in edges),
                  tuple(sorted(fixed_flow)))
        use_warm = warm and _LAST_X.enabled
        x_warm = _LAST_X.get(layout) if use_warm else None
        x0 = x_cold if x_warm is None else x_warm

        sol = root(residual, x0, method="hybr", options={"xtol": 1e-12})
        if x0 is not x_cold and np.linalg.norm(residual(sol.x)) > 1e-6:
            sol = root(residual, x_cold, method="hybr", options={"xtol": 1e-12})   # warm start failed: cold start
        if np.linalg.norm(residual(sol.x)) > 1e-6:
            alt = root(residual, sol.x, method="lm", options={"xtol": 1e-14, "ftol": 1e-14})
            if np.linalg.norm(residual(alt.x)) < np.linalg.norm(residual(sol.x)):
                sol = alt
        res_norm = float(np.linalg.norm(residual(sol.x)))
        if res_norm < 1e-6 and _LAST_X.enabled:
            _LAST_X.put(layout, sol.x)
        p, Q = unpack(sol.x)
        return Solution(
            flows={e.name: float(Q[k]) for k, e in enumerate(edges)},
            pressures={n: float(v) for n, v in p.items()},
            edges=dict(self.edges),
            fluid=self.fluid,
            converged=res_norm < 1e-6,
            residual_norm=res_norm,
            message=str(sol.message),
        )
