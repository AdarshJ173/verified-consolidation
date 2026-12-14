"""A seeded, contamination-proof world of invented facts, and streams of changes to it.

Every name in the world is generated from syllables by a seeded RNG, so no
pretrained model can have seen these facts, and every machine generates the
same world byte-for-byte from the same seed.

The world has a *base* (facts the model is pretrained on, used for the locality
guardrail) and a *stream* of timestamped events: facts about new entities, new
facts about known entities, and overwrites of facts that were true before.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .ledger import Event, Key, Ledger

# ----------------------------------------------------------------------------
# Relations and templates
# ----------------------------------------------------------------------------
# Each relation: value type, training statements, training questions, eval
# questions. Training and eval question templates are disjoint (invariant 3).


@dataclass(frozen=True)
class Relation:
    name: str
    vtype: str
    statements: Tuple[str, ...]
    train_q: Tuple[str, ...]
    eval_q: Tuple[str, ...]


RELATIONS: Tuple[Relation, ...] = (
    Relation(
        "lives_in", "city",
        ("{s} lives in {v} .", "the home of {s} is in {v} .", "{s} has a house in {v} ."),
        ("where does {s} live ?", "in which city does {s} live ?"),
        ("what city is home to {s} ?", "where is {s} based ?"),
    ),
    Relation(
        "works_as", "job",
        ("{s} works as a {v} .", "the job of {s} is {v} .", "{s} earns a living as a {v} ."),
        ("what does {s} do for work ?", "what is the job of {s} ?"),
        ("what is the profession of {s} ?", "how does {s} earn money ?"),
    ),
    Relation(
        "owns", "pet",
        ("{s} owns a {v} .", "the pet of {s} is a {v} .", "{s} keeps a {v} at home ."),
        ("what pet does {s} own ?", "which animal does {s} keep ?"),
        ("what animal lives with {s} ?", "what is the pet of {s} ?"),
    ),
    Relation(
        "friend_of", "person",
        ("{s} is a friend of {v} .", "the best friend of {s} is {v} .", "{s} spends weekends with {v} ."),
        ("who is the friend of {s} ?", "who does {s} spend weekends with ?"),
        ("who is {s} close to ?", "name the best friend of {s} ."),
    ),
)
REL: Dict[str, Relation] = {r.name: r for r in RELATIONS}

# 2-hop: where does the friend of X live?
TWO_HOP_TRAIN_Q = ("where does the friend of {s} live ?",)
TWO_HOP_EVAL_Q = ("in what city does the friend of {s} live ?",)

JOBS = ("baker", "pilot", "nurse", "farmer", "judge", "potter", "sailor", "miner",
        "tailor", "weaver", "doctor", "singer", "painter", "builder", "chemist",
        "lawyer", "dancer", "teacher", "fisher", "glazier", "smith", "brewer",
        "cooper", "mason")
PETS = ("cat", "dog", "owl", "hare", "goat", "parrot", "turtle", "ferret", "lizard",
        "pony", "duck", "crow", "frog", "snake", "hamster", "rabbit", "goose",
        "beetle")

ONSETS = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
          "br", "dr", "kr", "st", "tr", "sh", "th")
NUCLEI = ("a", "e", "i", "o", "u", "ai", "ou", "ei")


def _word(rng: random.Random, syllables: int) -> str:
    return "".join(rng.choice(ONSETS) + rng.choice(NUCLEI) for _ in range(syllables))


def _unique_words(rng: random.Random, n: int, syllables: int, taken: set) -> List[str]:
    out: List[str] = []
    while len(out) < n:
        w = _word(rng, syllables)
        if w not in taken:
            taken.add(w)
            out.append(w)
    return out


def stable_rng(*parts: object) -> random.Random:
    """An RNG seeded by a stable hash of ``parts`` (Python's hash() is salted)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


# ----------------------------------------------------------------------------
# World
# ----------------------------------------------------------------------------


@dataclass
class WorldConfig:
    seed: int = 0
    n_first: int = 48
    n_last: int = 48
    n_cities: int = 40
    n_base: int = 300          # entities in the pretraining world
    n_reserve: int = 1500      # names reserved for entities introduced by streams


@dataclass
class World:
    config: WorldConfig
    values: Dict[str, List[str]]          # vtype -> inventory
    base_entities: List[str]
    reserve_entities: List[str]
    base_facts: Dict[Key, str] = field(default_factory=dict)

    # -- vocabulary -----------------------------------------------------------
    def words(self) -> List[str]:
        """Every whitespace token the world can ever produce."""
        toks = set()
        for inv in self.values.values():
            for v in inv:
                toks.update(v.split())
        for e in self.base_entities + self.reserve_entities:
            toks.update(e.split())
        for r in RELATIONS:
            for tpl in r.statements + r.train_q + r.eval_q:
                toks.update(tpl.replace("{s}", "").replace("{v}", "").split())
        for tpl in TWO_HOP_TRAIN_Q + TWO_HOP_EVAL_Q:
            toks.update(tpl.replace("{s}", "").split())
        toks.update(["Q:", "A:"])
        return sorted(toks)

    def base_ledger(self) -> Ledger:
        led = Ledger()
        for (s, r), v in self.base_facts.items():
            led.append(Event(0, s, r, v, source="base"))
        return led


def make_world(cfg: Optional[WorldConfig] = None) -> World:
    cfg = cfg or WorldConfig()
    rng = random.Random(f"world-{cfg.seed}")
    taken: set = set(JOBS) | set(PETS)
    firsts = [w.capitalize() for w in _unique_words(rng, cfg.n_first, 2, taken)]
    lasts = [w.capitalize() for w in _unique_words(rng, cfg.n_last, 3, taken)]
    cities = [w.capitalize() for w in _unique_words(rng, cfg.n_cities, 3, taken)]
    names = [f"{f} {l}" for f in firsts for l in lasts]
    rng.shuffle(names)
    need = cfg.n_base + cfg.n_reserve
    if need > len(names):
        raise ValueError(f"need {need} names, only {len(names)} available")
    base, reserve = names[: cfg.n_base], names[cfg.n_base: need]
    values = {"city": cities, "job": list(JOBS), "pet": list(PETS), "person": base}
    w = World(cfg, values, base, reserve)
    for s in base:
        for r in RELATIONS:
            pool = [p for p in base if p != s] if r.vtype == "person" else values[r.vtype]
            w.base_facts[(s, r.name)] = rng.choice(pool)
    return w


# ----------------------------------------------------------------------------
# Streams
# ----------------------------------------------------------------------------


@dataclass
class StreamConfig:
    n_events: int = 1000
    p_new_entity: float = 0.45     # introduce a brand-new entity
    p_overwrite: float = 0.25      # change a value that is currently true
    p_overwrite_base: float = 0.3  # ...of which this share targets pretrained facts
    seed: int = 0


def make_stream(world: World, cfg: Optional[StreamConfig] = None) -> List[Event]:
    """A deterministic stream of events with timestamps 1..n_events."""
    cfg = cfg or StreamConfig()
    rng = random.Random(f"stream-{world.config.seed}-{cfg.seed}")
    led = world.base_ledger()
    reserve = list(world.reserve_entities)
    rng.shuffle(reserve)
    stream_entities: List[str] = []
    stream_keys: List[Key] = []
    stream_key_set: set = set()
    base_keys = list(world.base_facts.keys())
    events: List[Event] = []

    def value_for(rel: Relation, subject: str, avoid: Sequence[str] = ()) -> str:
        if rel.vtype == "person":
            pool = world.base_entities + stream_entities
        else:
            pool = world.values[rel.vtype]
        while True:
            v = rng.choice(pool)
            if v != subject and v not in avoid:
                return v

    for t in range(1, cfg.n_events + 1):
        x = rng.random()
        if x < cfg.p_overwrite and stream_keys:
            if rng.random() < cfg.p_overwrite_base:
                key = rng.choice(base_keys)
            else:
                key = rng.choice(stream_keys)
            rel = REL[key[1]]
            cur = led.truth(key)
            ev = Event(t, key[0], key[1], value_for(rel, key[0], avoid=[cur] + led.stale(key)),
                       source="overwrite")
        elif x < cfg.p_overwrite + cfg.p_new_entity or not stream_entities:
            if not reserve:
                raise ValueError("ran out of reserve entities; raise n_reserve")
            s = reserve.pop()
            stream_entities.append(s)
            rel = rng.choice(RELATIONS)
            ev = Event(t, s, rel.name, value_for(rel, s), source="new_entity")
        else:
            # a new relation for an existing stream entity, if any is missing
            s = rng.choice(stream_entities)
            missing = [r for r in RELATIONS if led.truth((s, r.name)) is None]
            if not missing:
                s = reserve.pop()
                stream_entities.append(s)
                missing = list(RELATIONS)
            rel = rng.choice(missing)
            ev = Event(t, s, rel.name, value_for(rel, s), source="new_fact")
        led.append(ev)
        if ev.key not in world.base_facts and ev.key not in stream_key_set:
            stream_key_set.add(ev.key)
            stream_keys.append(ev.key)
        events.append(ev)
    return events


# ----------------------------------------------------------------------------
# Text rendering
# ----------------------------------------------------------------------------


def statement(key: Key, value: str, i: int) -> str:
    r = REL[key[1]]
    return r.statements[i % len(r.statements)].format(s=key[0], v=value)


def question(key: Key, i: int, split: str = "eval") -> str:
    r = REL[key[1]]
    qs = r.eval_q if split == "eval" else r.train_q
    return "Q: " + qs[i % len(qs)].format(s=key[0]) + " A:"


def two_hop_question(subject: str, i: int = 0, split: str = "eval") -> str:
    qs = TWO_HOP_EVAL_Q if split == "eval" else TWO_HOP_TRAIN_Q
    return "Q: " + qs[i % len(qs)].format(s=subject) + " A:"


def restatements(key: Key, value: str, n: int) -> List[Tuple[str, str]]:
    """``n`` varied (prompt, completion) training examples for one fact.

    Mixes declarative statements (empty prompt, whole sentence is the target)
    and training-split questions. Never uses eval templates.
    """
    r = REL[key[1]]
    forms: List[Tuple[str, str]] = []
    for st in r.statements:
        forms.append(("", st.format(s=key[0], v=value)))
    for i in range(len(r.train_q)):
        forms.append((question(key, i, "train"), value))
    return [forms[i % len(forms)] for i in range(n)]


def _half(key: Key) -> int:
    return stable_rng("pool", key[0], key[1]).random() < 0.5


def anchor_pool(world: World) -> List[Key]:
    """Base facts that methods MAY replay to protect pretrained knowledge."""
    return [k for k in world.base_facts if _half(k)]


def locality_pool(world: World) -> List[Key]:
    """Base facts NEVER replayed by any method: the held-out locality guardrail."""
    return [k for k in world.base_facts if not _half(k)]


def distractors(world: World, key: Key, truth: str, k: int, salt: int = 0) -> List[str]:
    """``k`` deterministic same-type distractor values for ``key``."""
    rel = REL[key[1]]
    pool = world.values[rel.vtype]
    rng = stable_rng("distractor", key[0], key[1], salt)
    out: List[str] = []
    tries = 0
    while len(out) < k and tries < 10 * k + 50:
        v = rng.choice(pool)
        tries += 1
        if v != truth and v != key[0] and v not in out:
            out.append(v)
    return out
