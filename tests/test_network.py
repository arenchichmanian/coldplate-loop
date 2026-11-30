"""Network warm start (issue #37): cold and warm starts agree, and the cache can be cleared, disabled and is bounded."""

from dataclasses import replace

import numpy as np
import pytest

from coldplate_loop import network
from coldplate_loop.loop import LoopConfig, build_tcs_loop


@pytest.fixture(autouse=True)
def fresh_cache():
    network.clear_warm_start()
    previous = network.set_warm_start(True)
    yield
    network.set_warm_start(previous)
    network.clear_warm_start()


def _solve(cfg, **kw):
    return build_tcs_loop(cfg).solve(**kw)


def _same(a, b, rtol=1e-9):
    for k in a.flows:
        assert a.flows[k] == pytest.approx(b.flows[k], rel=rtol, abs=1e-12)
    for k in a.pressures:
        assert a.pressures[k] == pytest.approx(b.pressures[k], rel=rtol, abs=1e-6)


@pytest.mark.parametrize("blocked", [(), (4,)])
def test_warm_start_from_a_different_case_matches_a_cold_start(blocked):
    """Seed the cache with a very different operating point, then solve the base case warm and cold."""
    base = LoopConfig(blocked_racks=blocked)
    other = replace(base, pump=replace(base.pump, speed=0.4))
    _solve(other)                                     # leaves a far-away solution for this layout
    assert len(network._LAST_X) == 1
    warm = _solve(base)
    cold = _solve(base, warm=False)
    assert warm.converged and cold.converged
    _same(warm, cold)


def test_clear_and_disable():
    cfg = LoopConfig()
    _solve(cfg)
    assert len(network._LAST_X) == 1
    network.clear_warm_start()
    assert len(network._LAST_X) == 0
    with network.cold_start():
        ref = _solve(cfg)
        assert len(network._LAST_X) == 0              # nothing read or stored while disabled
    assert network._LAST_X.enabled                    # restored after the block
    previous = network.set_warm_start(False)
    assert previous is True
    _solve(LoopConfig(blocked_racks=(2,)))
    assert len(network._LAST_X) == 0
    network.set_warm_start(True)
    _same(_solve(cfg), ref)


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(network._WarmStartCache, "MAX_LAYOUTS", 3)
    for i in range(10):
        network._LAST_X.put(("layout", i), np.zeros(2))
    assert len(network._LAST_X) == 3
    assert network._LAST_X.get(("layout", 0)) is None and network._LAST_X.get(("layout", 9)) is not None


@pytest.mark.parametrize("value, enabled", [("0", False), ("off", False), ("1", True), ("", True)])
def test_environment_switch(monkeypatch, value, enabled):
    monkeypatch.setenv("COLDPLATE_WARM_START", value)
    assert network._WarmStartCache().enabled is enabled
