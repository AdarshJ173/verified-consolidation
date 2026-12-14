"""Micro-benchmark: Python reference vs Rust core at ledger scale.

    python benchmarks/core_speed.py --keys 1000000 --dim 64
"""
import argparse
import time

import numpy as np

from vcon.ledger import Event, PyLedger, RustLedger
from vcon.memory import PyMemoryIndex, RustMemoryIndex


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=int, default=1_000_000)
    ap.add_argument("--dim", type=int, default=64)
    a = ap.parse_args()
    n, d = a.keys, a.dim
    events = [Event(i, f"entity-{i % (n // 2)}", "rel", f"value-{i}") for i in range(n)]
    print(f"{n:,} events, {n//2:,} keys; memory index {n:,} keys x {d} dims\n")
    rows = []
    for name, cls in (("python", PyLedger), ("rust", RustLedger)):
        led = cls()
        _, ta = timed(lambda: [led.append(e) for e in events])
        keys = [(f"entity-{i}", "rel") for i in range(0, n // 2, 7)]
        _, tq = timed(lambda: [(led.truth(k), led.stale(k)) for k in keys])
        _, tv = timed(led.verify_chain)
        rows.append((name, ta, tq / len(keys) * 1e6, tv))
    print("ledger      append(all)   truth+stale/key   verify_chain")
    for name, ta, tq, tv in rows:
        print(f"{name:10s}  {ta:9.2f}s   {tq:10.2f}µs   {tv:9.2f}s")
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(n, d)).astype(np.float32)
    u = rng.normal(size=d).astype(np.float32)
    keys = [f"k{i}" for i in range(n)]
    print("\nmemory      observe(all)  apply_update   top_risk(1000 of all)")
    for name, cls in (("python", PyMemoryIndex), ("rust", RustMemoryIndex)):
        m = cls(d)
        _, to = timed(lambda: [m.observe(k, 1.0, 0, Z[i]) for i, k in enumerate(keys)])
        _, tu = timed(lambda: m.apply_update(u))
        _, tr = timed(lambda: m.top_risk(keys, 1000, 1, 0.0, 1.0))
        print(f"{name:10s}  {to:9.2f}s   {tu*1e3:9.1f}ms   {tr:9.2f}s")


if __name__ == "__main__":
    main()
