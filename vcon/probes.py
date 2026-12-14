"""Probe engine: what does the model know right now, checked against the ledger.

Two measurements per key (THEORY.md §2):
  * recall  — greedy answer on held-out eval templates, exact match vs ledger;
  * margin  — log p(truth) minus the best competitor among stale values and
              same-type distractors, minimised over eval templates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .backends.base import Backend
from .ledger import Key, Ledger, normalize
from .schema import Schema, as_schema

STATES = ("held", "fragile", "latent", "stale", "lost")


@dataclass
class KeyProbe:
    margin: float          # min over templates of s(truth) - max s(competitor)
    top_is_stale: bool     # best competitor (on the worst template) is a stale value
    recall: float          # fraction of eval templates answered exactly
    answers: Tuple[str, ...]
    verdicts: Tuple[str, ...]  # 'correct' | 'stale' | 'wrong' per template

    def state(self, tau: float = 1.0) -> str:
        if self.recall >= 1.0:
            return "held" if self.margin > tau else "fragile"
        if self.margin > 0:
            return "latent"
        if self.top_is_stale or "stale" in self.verdicts:
            return "stale"
        return "lost"


LETTERS = "ABCDEFGHIJ"


def mcq_prompt(question: str, options: Sequence[str]) -> str:
    lines = [question] + [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
    return "\n".join(lines) + "\nAnswer:"


class Prober:
    def __init__(self, schema, n_distractors: int = 4, n_templates: int = 2,
                 split: str = "eval", chunk: int = 1024, readout: str = "generate"):
        """``schema``: a :class:`~vcon.schema.Schema` (or a synthetic ``World``).

        ``readout``: ``"generate"`` (greedy answer, judged by ``schema.verdict``) or
        ``"mcq"`` (the truth, stale values and distractors as lettered options in a
        per-template shuffled order; the model's answer is its highest-scoring letter,
        and the margin is between letters). MCQ suits chat models that do not answer
        tersely and needs no generation, but it measures recognition among listed
        options, which is easier than recall: do not compare its numbers to the
        generate readout's.
        """
        if readout not in ("generate", "mcq"):
            raise ValueError("readout must be 'generate' or 'mcq'")
        self.schema: Schema = as_schema(schema)
        self.n_distractors = n_distractors
        self.n_templates = n_templates
        self.split = split
        self.chunk = chunk
        self.readout = readout
        self.forward_pairs = 0   # cost accounting
        self.generations = 0

    def _score(self, be: Backend, prompts: List[str], comps: List[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(prompts), self.chunk):
            out.append(be.seq_logprob(prompts[i:i + self.chunk], comps[i:i + self.chunk]))
        self.forward_pairs += len(prompts)
        return torch.cat(out) if out else torch.zeros(0)

    def candidates(self, ledger: Ledger, key: Key, t: Optional[int] = None) -> Tuple[str, List[str], int]:
        truth = ledger.truth(key, t)
        stale = ledger.stale(key, t)
        d = [x for x in self.schema.distractors(key, truth, self.n_distractors)
             if normalize(x) not in {normalize(s) for s in stale}]
        return truth, stale + d, len(stale)

    def margins(self, be: Backend, ledger: Ledger, keys: Sequence[Key],
                t: Optional[int] = None) -> Dict[Key, Tuple[float, bool]]:
        prompts: List[str] = []
        comps: List[str] = []
        layout: List[Tuple[Key, int, int]] = []  # key, n_candidates (incl truth), n_stale
        for k in keys:
            truth, comp, n_stale = self.candidates(ledger, k, t)
            cands = [truth] + comp
            for i in range(self.n_templates):
                q = self.schema.question(k, i, self.split)
                prompts.extend([q] * len(cands))
                comps.extend(cands)
            layout.append((k, len(cands), n_stale))
        scores = self._score(be, prompts, comps)
        out: Dict[Key, Tuple[float, bool]] = {}
        pos = 0
        for k, n, n_stale in layout:
            worst, worst_stale = float("inf"), False
            for _ in range(self.n_templates):
                s = scores[pos:pos + n]
                pos += n
                if n == 1:
                    m, top_stale = float(s[0]), False
                else:
                    j = int(torch.argmax(s[1:]))
                    m, top_stale = float(s[0] - s[1 + j]), j < n_stale
                if m < worst:
                    worst, worst_stale = m, top_stale
            out[k] = (worst, worst_stale)
        return out

    def recall(self, be: Backend, ledger: Ledger, keys: Sequence[Key],
               t: Optional[int] = None) -> Dict[Key, Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        prompts = [self.schema.question(k, i, self.split) for k in keys for i in range(self.n_templates)]
        answers = be.generate(prompts) if prompts else []
        self.generations += len(prompts)
        out = {}
        for j, k in enumerate(keys):
            a = tuple(answers[j * self.n_templates:(j + 1) * self.n_templates])
            truth, stale = ledger.truth(k, t), ledger.stale(k, t)
            out[k] = (a, tuple(self.schema.verdict(k, x, truth, stale) for x in a))
        return out

    def mcq(self, be: Backend, ledger: Ledger, keys: Sequence[Key],
            t: Optional[int] = None) -> Dict[Key, KeyProbe]:
        """Multiple-choice readout: one scored pair per option per template, no generation."""
        import random
        prompts: List[str] = []
        comps: List[str] = []
        layout = []  # key, options per template, letter index of truth, stale set
        for k in keys:
            truth, comp, n_stale = self.candidates(ledger, k, t)
            opts = ([truth] + comp)[: len(LETTERS)]
            stale = set(opts[1:1 + n_stale])
            per_t = []
            for i in range(self.n_templates):
                order = list(opts)
                random.Random(f"mcq|{k[0]}|{k[1]}|{i}").shuffle(order)
                p = mcq_prompt(self.schema.raw_question(k, i, self.split), order)
                prompts.extend([p] * len(order))
                comps.extend(LETTERS[j] for j in range(len(order)))
                per_t.append(order)
            layout.append((k, per_t, truth, stale))
        scores = self._score(be, prompts, comps)
        out: Dict[Key, KeyProbe] = {}
        pos = 0
        for k, per_t, truth, stale in layout:
            worst, worst_stale, answers, verdicts = float("inf"), False, [], []
            for order in per_t:
                s = scores[pos:pos + len(order)]
                pos += len(order)
                ti = order.index(truth)
                pick = order[int(torch.argmax(s))]
                others = [j for j in range(len(order)) if j != ti]
                if others:
                    j = max(others, key=lambda j: float(s[j]))
                    m, top_stale = float(s[ti] - s[j]), order[j] in stale
                else:
                    m, top_stale = float(s[ti]), False
                if m < worst:
                    worst, worst_stale = m, top_stale
                answers.append(pick)
                verdicts.append("correct" if pick == truth else "stale" if pick in stale else "wrong")
            out[k] = KeyProbe(worst, worst_stale, sum(v == "correct" for v in verdicts) / len(verdicts),
                              tuple(answers), tuple(verdicts))
        return out

    def probe(self, be: Backend, ledger: Ledger, keys: Sequence[Key],
              t: Optional[int] = None) -> Dict[Key, KeyProbe]:
        keys = list(keys)
        if self.readout == "mcq":
            return self.mcq(be, ledger, keys, t)
        m = self.margins(be, ledger, keys, t)
        r = self.recall(be, ledger, keys, t)
        out = {}
        for k in keys:
            a, v = r[k]
            out[k] = KeyProbe(m[k][0], m[k][1], sum(x == "correct" for x in v) / len(v), a, v)
        return out
