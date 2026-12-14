import numpy as np
import pytest

from vcon.memory import PyMemoryIndex


def test_sketch_drift_and_ranking():
    m = PyMemoryIndex(2)
    m.observe("a", 1.0, 0, np.array([1.0, 0.0]))
    m.observe("b", 1.0, 0, np.array([0.0, 1.0]))
    m.observe("c", 0.5, 0)
    m.apply_update(np.array([-2.0, 0.5]))
    assert m.predicted("a", 1, 0.0) == pytest.approx(-1.0)
    assert m.predicted("b", 1, 0.0) == pytest.approx(1.5)
    assert m.predicted("c", 3, 0.1) == pytest.approx(0.2)
    assert m.predicted("zzz", 3, 0.1) == 0.0
    # a (m̂=-1) is riskiest; d (never measured, m̂=0) beats c (0.2) and b (1.5)
    assert m.top_risk(["a", "b", "c", "d"], 2, 3, 0.1, 1.0) == ["a", "d"]


def test_observe_resets_accumulator_and_grows():
    m = PyMemoryIndex(3)
    for i in range(100):
        m.observe(f"k{i}", float(i), i, np.ones(3))
    m.apply_update(np.full(3, -1.0))
    assert m.predicted("k5", 200, 0.0) == pytest.approx(2.0)
    m.observe("k5", 7.0, 201, np.ones(3))
    assert m.predicted("k5", 201, 0.0) == pytest.approx(7.0)
    assert len(m) == 100


def test_dim_zero_rejects_sketch():
    m = PyMemoryIndex(0)
    with pytest.raises(ValueError):
        m.observe("a", 0.0, 0, np.ones(2))
