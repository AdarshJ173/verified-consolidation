"""Read the ledger instead of writing it into weights: the retrieval baseline.

The question this module exists to answer is the "ledger paradox": if a
curated ledger of current facts exists anyway, does consolidating it into the
weights ever beat simply looking facts up and putting them in the prompt?

Every retriever reads the *same* ledger the consolidators train from, as
natural-language statements of each key's current value (stale values never
appear: retrieval inherits the ledger's correctness for free).

    entity      facts about every entity named in the question (exact key lookup)
    iterative   entity lookup, then one more round over entities named in the
                retrieved values (deterministic 2-hop retrieval, an upper bound
                for an LLM that issues its own second query)
    bm25        top-k statements by BM25 over the question text
    full        every current statement, the whole ledger in context

Costs are reported per query: prompt tokens (the KV-cache footprint grows with
them) and wall-clock milliseconds of batched greedy generation.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .ledger import Key, Ledger, normalize


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class FactStore:
    """Current ledger facts as statements, indexed by entity and by words."""

    def __init__(self, ledger: Ledger, keys: Sequence[Key], statement: Callable[[Key, str], str]):
        self.items: List[Tuple[Key, str]] = []
        for k in keys:
            v = ledger.truth(k)
            if v is not None:
                self.items.append((k, statement(k, v)))
        self.by_subject: Dict[str, List[int]] = {}
        for i, (k, _) in enumerate(self.items):
            self.by_subject.setdefault(k[0], []).append(i)
        self.values = {i: ledger.truth(k) for i, (k, _) in enumerate(self.items)}
        # BM25 statistics
        self.docs = [_words(s) for _, s in self.items]
        self.df = Counter(w for d in self.docs for w in set(d))
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))

    def _named(self, text: str) -> List[str]:
        t = f" {normalize(text)} "
        return [s for s in self.by_subject if f" {normalize(s)} " in t or f" {normalize(s)}'" in t
                or f" {normalize(s)}?" in t]

    def entity(self, query: str) -> List[int]:
        return [i for s in self._named(query) for i in self.by_subject[s]]

    def iterative(self, query: str) -> List[int]:
        first = self.entity(query)
        seen = set(first)
        out = list(first)
        for i in first:
            for j in self.by_subject.get(self.values[i], []):
                if j not in seen:
                    seen.add(j)
                    out.append(j)
        return out

    def bm25(self, query: str, k: int = 8, k1: float = 1.2, b: float = 0.75) -> List[int]:
        q = _words(query)
        n = len(self.docs)
        scores = []
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            s = 0.0
            for w in q:
                if w in tf:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / self.avgdl))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for s, i in scores[:k] if s > 0]

    def full(self, query: str) -> List[int]:
        return list(range(len(self.items)))

    def retrieve(self, mode: str, query: str, k: int = 8) -> List[str]:
        idx = self.bm25(query, k) if mode == "bm25" else getattr(self, mode)(query)
        return [self.items[i][1] for i in idx]


@dataclass
class Query:
    prompt_q: str          # the bare question (no QA format)
    answer: str
    kind: str              # '1hop' | '2hop' | 'synth'
    keys: Tuple[Key, ...] = field(default_factory=tuple)  # ledger keys the answer depends on


def context_prompt(facts: Sequence[str], question: str, qa_format: str) -> str:
    if not facts:
        return qa_format.format(q=question)
    return "Facts:\n" + "\n".join(facts) + "\n\n" + qa_format.format(q=question)


def _batches(prompts: Sequence[str], max_batch: int, char_budget: int) -> List[List[int]]:
    """Index batches whose total prompt length stays under a budget (long contexts, small batches)."""
    out: List[List[int]] = []
    cur: List[int] = []
    for i in sorted(range(len(prompts)), key=lambda i: len(prompts[i])):
        longest = max([len(prompts[j]) for j in cur] + [len(prompts[i])])
        if cur and (len(cur) >= max_batch or longest * (len(cur) + 1) > char_budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def run_queries(be, queries: Sequence[Query], qa_format: str, store: Optional[FactStore] = None,
                mode: str = "none", k: int = 8, chunk: int = 16,
                char_budget: int = 24000) -> Dict[str, Dict[str, float]]:
    """Accuracy and cost per query kind for one reader (weights alone if ``mode='none'``)."""
    prompts = []
    for q in queries:
        facts = [] if mode == "none" or store is None else store.retrieve(mode, q.prompt_q, k)
        prompts.append(context_prompt(facts, q.prompt_q, qa_format))
    t0 = time.perf_counter()
    answers: List[str] = [""] * len(prompts)
    for idx in _batches(prompts, chunk, char_budget):  # padded batch = longest prompt x batch size
        for i, a in zip(idx, be.generate([prompts[i] for i in idx])):
            answers[i] = a
    ms = 1000 * (time.perf_counter() - t0) / max(1, len(prompts))
    ntok = [len(be.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts] \
        if hasattr(be, "tok") and callable(be.tok) else [len(p.split()) for p in prompts]
    out: Dict[str, Dict[str, float]] = {}
    for kind in sorted({q.kind for q in queries}):
        idx = [i for i, q in enumerate(queries) if q.kind == kind]
        acc = sum(normalize(answers[i]) == normalize(queries[i].answer) for i in idx) / len(idx)
        out[kind] = {"acc": acc, "n": len(idx), "prompt_tokens": sum(ntok[i] for i in idx) / len(idx),
                     "ms_per_query": ms,
                     "examples": [(queries[i].prompt_q, queries[i].answer, answers[i]) for i in idx[:2]]}
    return out
