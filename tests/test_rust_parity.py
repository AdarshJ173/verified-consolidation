"""The Rust core must agree with the Python reference: hashes byte-for-byte,
lookups exactly, memory predictions to float tolerance."""

import random

import numpy as np
import pytest

vcon_core = pytest.importorskip("vcon_core")

from vcon.ledger import Event, PyLedger, RustLedger, normalize  # noqa: E402
from vcon.memory import PyMemoryIndex, RustMemoryIndex  # noqa: E402
from vcon.world import StreamConfig, WorldConfig, make_stream, make_world  # noqa: E402

ALPHABET = list("abcAB .,!?;:é漢\"\\\n\t\x01\x1c") + [" ", "  "]


def rand_text(rng, n):
    return "".join(rng.choice(ALPHABET) for _ in range(n))


def test_normalize_parity_fuzz():
    rng = random.Random(0)
    for _ in range(3000):
        s = rand_text(rng, rng.randint(0, 12))
        assert vcon_core.normalize(s) == normalize(s), repr(s)


def test_hash_chain_parity_fuzz():
    rng = random.Random(1)
    py, rs = PyLedger(), RustLedger()
    for t in range(500):
        e = Event(t // 3, rand_text(rng, 4), rng.choice(["r1", "r2"]), rand_text(rng, 5) + "v",
                  rand_text(rng, 3))
        assert py.append(e) == rs.append(e)
    assert py.head == rs.head and rs.verify_chain()


def test_world_stream_parity(tmp_path):
    w = make_world(WorldConfig(seed=2, n_base=40, n_reserve=300))
    s = make_stream(w, StreamConfig(n_events=300, seed=4))
    py, rs = w.base_ledger(), RustLedger()
    for e in w.base_ledger():
        rs.append(e)
    for e in s:
        py.append(e)
        rs.append(e)
    assert py.head == rs.head
    assert py.keys() == rs.keys() and py.keys(t=100) == rs.keys(t=100)
    rng = random.Random(3)
    for k in rng.sample(py.keys(), 150):
        for t in (None, 0, 50, 150):
            assert py.truth(k, t) == rs.truth(k, t)
            assert py.stale(k, t) == rs.stale(k, t)
        for ans in [py.truth(k), "nonsense"] + py.stale(k):
            assert py.check(k, ans) == rs.check(k, ans)
    p = tmp_path / "l.jsonl"
    rs.to_jsonl(str(p))
    assert PyLedger.from_jsonl(str(p)).head == py.head
    py.to_jsonl(str(p))
    assert RustLedger.from_jsonl(str(p)).head == py.head


def test_memory_index_parity():
    rng = np.random.default_rng(0)
    d = 32
    py, rs = PyMemoryIndex(d), RustMemoryIndex(d)
    keys = [("s%d" % i, "r") for i in range(400)]
    for t in range(60):
        for k in [keys[j] for j in rng.choice(len(keys), 20, replace=False)]:
            m = float(rng.normal())
            z = rng.normal(size=d).astype(np.float32) if rng.random() < 0.7 else None
            py.observe(k, m, t, z)
            rs.observe(k, m, t, z)
        u = (0.1 * rng.normal(size=d)).astype(np.float32)
        py.apply_update(u)
        rs.apply_update(u)
    for k in keys:
        assert py.predicted(k, 60, 0.05) == pytest.approx(rs.predicted(k, 60, 0.05), abs=1e-4)
        assert py.last_measured(k) == rs.last_measured(k)
    top_py = py.top_risk(keys, 50, 60, 0.05, 1.0)
    top_rs = rs.top_risk(keys, 50, 60, 0.05, 1.0)
    # identical up to near-ties caused by float summation order
    assert len(set(top_py) & set(top_rs)) >= 48
