"""How facts become text: questions to probe with, forms to train on, competitors.

The probe engine and consolidators only need four things per fact key
``(subject, relation)``; a *schema* supplies them:

    question(key, i, split)      -> prompt ending where the answer starts
    n_questions(key, split)      -> how many distinct templates exist
    train_forms(key, value, n)   -> n (prompt, completion) training examples
    distractors(key, truth, k)   -> k plausible wrong values of the same type

``WorldSchema`` serves the synthetic benchmark world. ``TemplateSchema`` serves
any real ledger from a small JSON file, one entry per relation:

    {
      "headquartered_in": {
        "eval":       ["Where is {s} headquartered?", "{s}'s head office is in which city?"],
        "train":      ["In which city is {s} based?"],
        "statements": ["{s} is headquartered in {v}."],
        "values":     ["Berlin", "Lagos", "Osaka"]          # optional extra distractors
      }
    }

Eval and train templates must be disjoint: a fact counts as known only if it
is recalled under wording the model was never trained on.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .ledger import Key, normalize

QA_FORMAT = "Q: {q} A:"


def _rng(*parts: object) -> random.Random:
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


class Schema:
    def question(self, key: Key, i: int, split: str = "eval") -> str:
        raise NotImplementedError

    def n_questions(self, key: Key, split: str = "eval") -> int:
        raise NotImplementedError

    def train_forms(self, key: Key, value: str, n: int) -> List[Tuple[str, str]]:
        raise NotImplementedError

    def distractors(self, key: Key, truth: str, k: int, salt: int = 0) -> List[str]:
        raise NotImplementedError


class WorldSchema(Schema):
    """The synthetic world's templates and value pools."""

    def __init__(self, world) -> None:
        self.world = world

    def question(self, key: Key, i: int, split: str = "eval") -> str:
        from .world import question
        return question(key, i, split)

    def n_questions(self, key: Key, split: str = "eval") -> int:
        from .world import REL
        r = REL[key[1]]
        return len(r.eval_q if split == "eval" else r.train_q)

    def train_forms(self, key: Key, value: str, n: int) -> List[Tuple[str, str]]:
        from .world import restatements
        return restatements(key, value, n)

    def distractors(self, key: Key, truth: str, k: int, salt: int = 0) -> List[str]:
        from .world import distractors
        return distractors(self.world, key, truth, k, salt)


@dataclass
class RelationTemplates:
    eval: List[str]
    train: List[str] = field(default_factory=list)
    statements: List[str] = field(default_factory=list)
    values: List[str] = field(default_factory=list)


class TemplateSchema(Schema):
    """Templates from a JSON file; distractors from the ledger's own values.

    A distractor for ``(s, r)`` is a value some *other* subject has (or had)
    for relation ``r``, plus any ``values`` listed in the template file. That
    keeps competitors type-correct without hand-labelling.
    """

    def __init__(self, relations: Dict[str, RelationTemplates], ledger=None,
                 qa_format: str = QA_FORMAT) -> None:
        self.relations = relations
        self.qa_format = qa_format
        for name, r in relations.items():
            if not r.eval:
                raise ValueError(f"relation {name!r} needs at least one eval template")
            overlap = {normalize(x) for x in r.eval} & {normalize(x) for x in r.train}
            if overlap:
                raise ValueError(f"relation {name!r}: eval and train templates overlap: {overlap}")
        self._pool: Dict[str, List[str]] = {n: list(dict.fromkeys(r.values)) for n, r in relations.items()}
        if ledger is not None:
            self.observe(ledger)

    @classmethod
    def from_json(cls, path: str, ledger=None) -> "TemplateSchema":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        fmt = raw.pop("_qa_format", QA_FORMAT)
        rels = {k: RelationTemplates(**v) for k, v in raw.items()}
        return cls(rels, ledger, fmt)

    def observe(self, ledger) -> None:
        """Add every value seen in ``ledger`` to its relation's distractor pool."""
        for ev in ledger:
            pool = self._pool.setdefault(ev.relation, [])
            if ev.value not in pool:
                pool.append(ev.value)

    def _rel(self, key: Key) -> RelationTemplates:
        try:
            return self.relations[key[1]]
        except KeyError:
            raise KeyError(f"no templates for relation {key[1]!r}; add it to the template file") from None

    def question(self, key: Key, i: int, split: str = "eval") -> str:
        r = self._rel(key)
        qs = r.eval if split == "eval" else (r.train or r.eval if split == "any" else r.train)
        if not qs:
            raise ValueError(f"relation {key[1]!r} has no {split} templates")
        return self.qa_format.format(q=qs[i % len(qs)].format(s=key[0]))

    def n_questions(self, key: Key, split: str = "eval") -> int:
        r = self._rel(key)
        return len(r.eval if split == "eval" else r.train)

    def train_forms(self, key: Key, value: str, n: int) -> List[Tuple[str, str]]:
        r = self._rel(key)
        forms = [("", st.format(s=key[0], v=value)) for st in r.statements]
        forms += [(self.question(key, i, "train"), value) for i in range(len(r.train))]
        if not forms:
            raise ValueError(f"relation {key[1]!r} has no train templates or statements")
        return [forms[i % len(forms)] for i in range(n)]

    def distractors(self, key: Key, truth: str, k: int, salt: int = 0) -> List[str]:
        bad = {normalize(truth), normalize(key[0])}
        pool = [v for v in self._pool.get(key[1], []) if normalize(v) not in bad]
        pool = list(dict.fromkeys(pool))
        _rng("distractor", key[0], key[1], salt).shuffle(pool)
        return pool[:k]


def as_schema(obj) -> Schema:
    """Accept a Schema or a World (back-compat) and return a Schema."""
    if isinstance(obj, Schema):
        return obj
    from .world import World
    if isinstance(obj, World):
        return WorldSchema(obj)
    raise TypeError(f"expected a Schema or World, got {type(obj).__name__}")
