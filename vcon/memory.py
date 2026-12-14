"""Memory index: per-key margin state, interference sketches and risk ranking.

Reference implementation (NumPy). ``vcon_core.MemoryIndex`` (Rust) implements
the same semantics for large ledgers; parity is tested in tests/test_rust_parity.py.

For each key k the index keeps
  m_k      last measured margin
  t_k      when it was measured
  z_k      sketch of the margin gradient at measurement time (optional)
  a_k      accumulated predicted margin change since measurement:
           a_k += <z_k, u_t> for every update sketch u_t = S(Δθ_t)
and predicts  m̂_k = m_k + a_k            if k has a sketch
              m̂_k = m_k − ρ · (t − t_k)  otherwise (ρ = global drift rate)
"""

from __future__ import annotations

import math
from typing import Dict, Hashable, List, Optional, Sequence

import numpy as np


class PyMemoryIndex:
    def __init__(self, dim: int = 0):
        self.dim = dim
        self.ids: Dict[Hashable, int] = {}
        self.keys: List[Hashable] = []
        self.margin = np.zeros(0, dtype=np.float32)
        self.t = np.zeros(0, dtype=np.int64)
        self.measured = np.zeros(0, dtype=bool)
        self.has_sketch = np.zeros(0, dtype=bool)
        self.acc = np.zeros(0, dtype=np.float32)
        self.Z = np.zeros((0, max(dim, 1)), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.keys)

    def _grow(self) -> None:
        n = len(self.keys)
        if n <= len(self.margin):
            return
        cap = max(16, 2 * len(self.margin))
        def g(a, fill=0):
            b = np.full((cap,) + a.shape[1:], fill, dtype=a.dtype)
            b[: len(a)] = a
            return b
        self.margin, self.t, self.measured = g(self.margin), g(self.t), g(self.measured)
        self.has_sketch, self.acc, self.Z = g(self.has_sketch), g(self.acc), g(self.Z)

    def add(self, key: Hashable) -> int:
        i = self.ids.get(key)
        if i is None:
            i = len(self.keys)
            self.ids[key] = i
            self.keys.append(key)
            self._grow()
        return i

    def observe(self, key: Hashable, margin: float, t: int,
                sketch: Optional[np.ndarray] = None) -> None:
        i = self.add(key)
        self.margin[i] = margin
        self.t[i] = t
        self.measured[i] = True
        self.acc[i] = 0.0
        if sketch is not None:
            if self.dim == 0:
                raise ValueError("index created with dim=0 cannot store sketches")
            self.Z[i] = np.asarray(sketch, dtype=np.float32)
            self.has_sketch[i] = True

    def apply_update(self, u: np.ndarray) -> None:
        """Accumulate <z_k, u> for every sketched key. The hot loop: O(N·d)."""
        n = len(self.keys)
        if n == 0 or self.dim == 0:
            return
        u = np.asarray(u, dtype=np.float32)
        d = self.Z[:n] @ u
        self.acc[:n] += np.where(self.has_sketch[:n], d, 0.0).astype(np.float32)

    def predicted(self, key: Hashable, now: int, drift: float) -> float:
        i = self.ids.get(key)
        if i is None or not self.measured[i]:
            return 0.0
        if self.has_sketch[i]:
            return float(self.margin[i] + self.acc[i])
        return float(self.margin[i] - drift * (now - self.t[i]))

    def risk(self, key: Hashable, now: int, drift: float, temperature: float) -> float:
        z = -self.predicted(key, now, drift) / temperature
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def top_risk(self, keys: Sequence[Hashable], k: int, now: int, drift: float,
                 temperature: float) -> List[Hashable]:
        """The ``k`` riskiest keys; ties broken by older measurement, then insertion order."""
        def sort_key(key):
            i = self.ids.get(key, -1)
            last = int(self.t[i]) if i >= 0 and self.measured[i] else -1
            return (-round(self.risk(key, now, drift, temperature), 9), last, i)
        return sorted(keys, key=sort_key)[:k]

    def last_measured(self, key: Hashable) -> int:
        i = self.ids.get(key)
        return int(self.t[i]) if i is not None and self.measured[i] else -1


def _skey(key: Hashable) -> str:
    return "\x1f".join(key) if isinstance(key, tuple) else str(key)


class RustMemoryIndex:
    """Same API as :class:`PyMemoryIndex`, backed by ``vcon_core.MemoryIndex``.

    Keys may be tuples; they are joined with U+001F for the Rust side.
    """

    def __init__(self, dim: int = 0):
        import vcon_core
        self._m = vcon_core.MemoryIndex(dim)
        self._back: Dict[str, Hashable] = {}
        self.dim = dim

    def __len__(self) -> int:
        return len(self._m)

    def add(self, key: Hashable) -> int:
        s = _skey(key)
        self._back[s] = key
        return self._m.add(s)

    def observe(self, key, margin, t, sketch=None):
        s = _skey(key)
        self._back[s] = key
        self._m.observe(s, float(margin), int(t),
                        None if sketch is None else np.ascontiguousarray(sketch, dtype=np.float32))

    def apply_update(self, u):
        self._m.apply_update(np.ascontiguousarray(u, dtype=np.float32))

    def predicted(self, key, now, drift):
        return self._m.predicted(_skey(key), int(now), float(drift))

    def risk(self, key, now, drift, temperature):
        return self._m.risk(_skey(key), int(now), float(drift), float(temperature))

    def top_risk(self, keys, k, now, drift, temperature):
        ss = [_skey(x) for x in keys]
        back = dict(zip(ss, keys))
        return [back[s] for s in self._m.top_risk(ss, int(k), int(now), float(drift), float(temperature))]

    def last_measured(self, key):
        return self._m.last_measured(_skey(key))


def make_index(dim: int = 0, prefer_rust: bool = True):
    """Rust index if ``vcon_core`` is installed, else the NumPy reference."""
    if prefer_rust:
        try:
            return RustMemoryIndex(dim)
        except ImportError:
            pass
    return PyMemoryIndex(dim)
