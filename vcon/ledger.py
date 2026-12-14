"""The ledger: an append-only, hash-chained, time-indexed record of what is true.

This is the pure-Python reference implementation. ``vcon_core`` (Rust) provides
an identical API; ``vcon.ledger.Ledger`` uses it automatically when installed.
Semantics are defined here and checked against the Rust version by parity tests.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

Key = Tuple[str, str]  # (subject, relation)

GENESIS = "0" * 64


def normalize(value: str) -> str:
    """Canonical form used for every exact-match comparison in the system.

    Lowercase, collapse internal whitespace, strip surrounding whitespace and
    trailing sentence punctuation. Deliberately simple: anything cleverer is a
    judge, and judges can be gamed.
    """
    v = " ".join(value.lower().split())
    while v and v[-1] in ".!?,;:":
        v = v[:-1].rstrip()
    return v


@dataclass(frozen=True)
class Event:
    t: int
    subject: str
    relation: str
    value: str
    source: str = ""

    @property
    def key(self) -> Key:
        return (self.subject, self.relation)

    def canonical(self) -> str:
        return json.dumps(
            {"t": self.t, "subject": self.subject, "relation": self.relation,
             "value": self.value, "source": self.source},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )


def chain_hash(prev: str, event: Event) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("ascii"))
    h.update(b"\n")
    h.update(event.canonical().encode("utf-8"))
    return h.hexdigest()


class PyLedger:
    """Reference ledger. O(1) append, O(log h) point-in-time lookup per key."""

    def __init__(self) -> None:
        self._events: List[Event] = []
        self._hashes: List[str] = []
        self._by_key: Dict[Key, List[int]] = {}

    # -- writing ---------------------------------------------------------------
    def append(self, event: Event) -> str:
        if self._events and event.t < self._events[-1].t:
            raise ValueError(
                f"timestamps must be non-decreasing: {event.t} < {self._events[-1].t}")
        if not event.value.strip():
            raise ValueError("empty value")
        prev = self._hashes[-1] if self._hashes else GENESIS
        h = chain_hash(prev, event)
        self._by_key.setdefault(event.key, []).append(len(self._events))
        self._events.append(event)
        self._hashes.append(h)
        return h

    def extend(self, events: Iterable[Event]) -> None:
        for e in events:
            self.append(e)

    # -- reading ---------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)

    @property
    def head(self) -> str:
        return self._hashes[-1] if self._hashes else GENESIS

    def _visible(self, key: Key, t: Optional[int]) -> List[int]:
        idxs = self._by_key.get(key, [])
        if t is None:
            return idxs
        # idxs are in time order; binary search for last index with event.t <= t
        lo, hi = 0, len(idxs)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._events[idxs[mid]].t <= t:
                lo = mid + 1
            else:
                hi = mid
        return idxs[:lo]

    def truth(self, key: Key, t: Optional[int] = None) -> Optional[str]:
        """T_t(k): the latest value for ``key`` at time ``t`` (default: now)."""
        vis = self._visible(key, t)
        return self._events[vis[-1]].value if vis else None

    def stale(self, key: Key, t: Optional[int] = None) -> List[str]:
        """S_t(k): values once true for ``key`` that differ from T_t(k), oldest first, unique."""
        vis = self._visible(key, t)
        if not vis:
            return []
        current = normalize(self._events[vis[-1]].value)
        out: List[str] = []
        seen = {current}
        for i in vis[:-1]:
            v = self._events[i].value
            n = normalize(v)
            if n not in seen:
                seen.add(n)
                out.append(v)
        return out

    def history(self, key: Key) -> List[Event]:
        return [self._events[i] for i in self._by_key.get(key, [])]

    def keys(self, t: Optional[int] = None) -> List[Key]:
        """Keys with at least one event at or before ``t``, in first-seen order."""
        if t is None:
            return list(self._by_key.keys())
        return [k for k, idxs in self._by_key.items() if self._events[idxs[0]].t <= t]

    def check(self, key: Key, answer: str, t: Optional[int] = None) -> str:
        """Verify an answer against the ledger. Returns 'correct', 'stale', 'wrong' or 'unknown'."""
        truth = self.truth(key, t)
        if truth is None:
            return "unknown"
        a = normalize(answer)
        if a == normalize(truth):
            return "correct"
        if a in {normalize(s) for s in self.stale(key, t)}:
            return "stale"
        return "wrong"

    # -- integrity ------------------------------------------------------------
    def verify_chain(self) -> bool:
        prev = GENESIS
        for e, h in zip(self._events, self._hashes):
            if chain_hash(prev, e) != h:
                return False
            prev = h
        return True

    # -- io -------------------------------------------------------------------
    def to_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for e in self._events:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")

    @classmethod
    def from_jsonl(cls, path: str) -> "PyLedger":
        led = cls()
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    led.append(Event(int(d["t"]), d["subject"], d["relation"],
                                     str(d["value"]), d.get("source", "")))
        return led


class RustLedger:
    """Same API as :class:`PyLedger`, backed by ``vcon_core.Ledger`` (Rust)."""

    def __init__(self, _inner=None) -> None:
        import vcon_core  # noqa: F401
        self._l = _inner if _inner is not None else vcon_core.Ledger()

    def append(self, event: Event) -> str:
        return self._l.append(event.t, event.subject, event.relation, event.value, event.source)

    def extend(self, events: Iterable[Event]) -> None:
        for e in events:
            self.append(e)

    def __len__(self) -> int:
        return len(self._l)

    def __iter__(self) -> Iterator[Event]:
        return (Event(*x) for x in self._l.events())

    @property
    def head(self) -> str:
        return self._l.head

    def truth(self, key: Key, t: Optional[int] = None) -> Optional[str]:
        return self._l.truth(key[0], key[1], t)

    def stale(self, key: Key, t: Optional[int] = None) -> List[str]:
        return self._l.stale(key[0], key[1], t)

    def history(self, key: Key) -> List[Event]:
        return [Event(*x) for x in self._l.history(key[0], key[1])]

    def keys(self, t: Optional[int] = None) -> List[Key]:
        return [tuple(k) for k in self._l.keys(t)]

    def check(self, key: Key, answer: str, t: Optional[int] = None) -> str:
        return self._l.check(key[0], key[1], answer, t)

    def verify_chain(self) -> bool:
        return self._l.verify_chain()

    def to_jsonl(self, path: str) -> None:
        self._l.to_jsonl(path)

    @classmethod
    def from_jsonl(cls, path: str) -> "RustLedger":
        import vcon_core
        return cls(vcon_core.Ledger.from_jsonl(path))


def rust_available() -> bool:
    try:
        import vcon_core  # noqa: F401
        return True
    except ImportError:
        return False


# The default is the reference implementation: identical results everywhere,
# no build step. Use RustLedger (or make_ledger(prefer_rust=True)) at scale.
Ledger = PyLedger


def make_ledger(prefer_rust: bool = False):
    return RustLedger() if prefer_rust and rust_available() else PyLedger()
