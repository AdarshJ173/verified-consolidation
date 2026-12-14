"""Forgetting audit: what does this checkpoint know, measured against the ledger.

    from vcon.audit import audit, gate
    rep = audit(backend, ledger, schema)          # one forward/generate pass per fact
    rep.save("audit.json")
    ok, reasons = gate(rep, baseline=AuditReport.load("audit-prev.json"),
                       max_retention_drop=0.02, max_stale=0.01)

Every fact the ledger holds gets a state (THEORY.md §2):

    held     recalled under every held-out template, margin > tau
    fragile  recalled, but margin <= tau: the next update may flip it
    latent   not recalled, but truth still outscores every competitor
    stale    the model prefers a value the ledger has since overwritten
    lost     neither

The audit never trains and never trusts the model: ground truth is the ledger.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .backends.base import Backend
from .ledger import Key
from .probes import STATES, Prober


@dataclass
class FactAudit:
    subject: str
    relation: str
    truth: str
    stale_values: List[str]
    state: str
    margin: float
    recall: float
    answers: List[str]
    verdicts: List[str]


@dataclass
class AuditReport:
    ledger_head: str
    n_facts: int
    retention: float                 # mean exact-match recall over held-out templates
    stale_rate: float                # share of answers that are an overwritten value
    states: Dict[str, int]
    mean_margin: float
    tau: float
    facts: List[FactAudit] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)

    # ----------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "AuditReport":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        d["facts"] = [FactAudit(**x) for x in d.get("facts", [])]
        return cls(**d)

    def by_key(self) -> Dict[Key, FactAudit]:
        return {(f.subject, f.relation): f for f in self.facts}

    def summary(self) -> str:
        s = " ".join(f"{k}={self.states.get(k, 0)}" for k in STATES)
        return (f"facts={self.n_facts} retention={self.retention:.3f} stale_rate={self.stale_rate:.3f} "
                f"mean_margin={self.mean_margin:+.2f}  [{s}]")


def audit(backend: Backend, ledger, schema, keys: Optional[Iterable[Key]] = None,
          t: Optional[int] = None, tau: float = 1.0, n_templates: int = 2,
          n_distractors: int = 4, batch: int = 256, meta: Optional[dict] = None,
          readout: str = "generate") -> AuditReport:
    """Probe every fact in ``ledger`` (or ``keys``) on held-out templates.

    ``readout="mcq"`` scores lettered options instead of generating (see
    :class:`~vcon.probes.Prober`); a report records its readout, and ``diff``
    refuses to compare reports made with different readouts.
    """
    keys = list(keys) if keys is not None else ledger.keys(t)
    prober = Prober(schema, n_distractors=n_distractors, n_templates=n_templates, split="eval",
                    readout=readout)
    facts: List[FactAudit] = []
    for i in range(0, len(keys), batch):
        chunk = keys[i:i + batch]
        for k, p in prober.probe(backend, ledger, chunk, t).items():
            facts.append(FactAudit(k[0], k[1], ledger.truth(k, t), ledger.stale(k, t), p.state(tau),
                                   round(p.margin, 4), p.recall, list(p.answers), list(p.verdicts)))
    n = len(facts)
    n_ans = sum(len(f.verdicts) for f in facts)
    return AuditReport(
        ledger_head=ledger.head,
        n_facts=n,
        retention=sum(f.recall for f in facts) / n if n else 0.0,
        stale_rate=sum(v == "stale" for f in facts for v in f.verdicts) / n_ans if n_ans else 0.0,
        states=dict(Counter(f.state for f in facts)),
        mean_margin=sum(f.margin for f in facts) / n if n else 0.0,
        tau=tau,
        facts=facts,
        meta=dict(meta or {}, readout=readout, forward_pairs=prober.forward_pairs,
                  generations=prober.generations),
    )


@dataclass
class Diff:
    regressed: List[Tuple[Key, str, str]]   # key, old state, new state (got worse)
    improved: List[Tuple[Key, str, str]]
    rewritten: List[Key]                    # truth changed between audits: not comparable
    retention_delta: float                  # over facts whose truth did not change
    stale_delta: float


_RANK = {"held": 0, "fragile": 1, "latent": 2, "stale": 3, "lost": 3}


def diff(baseline: AuditReport, current: AuditReport) -> Diff:
    """Per-fact state changes between two audits.

    Only facts present in both audits *with the same truth* are compared: a
    fact the ledger rewrote in between is a write, not a regression. The
    retention delta is over those same facts, so new facts cannot mask
    collateral forgetting of old ones.
    """
    ra, rb = baseline.meta.get("readout", "generate"), current.meta.get("readout", "generate")
    if ra != rb:
        raise ValueError(f"cannot diff a {ra!r} audit against a {rb!r} audit: different measurements")
    old, new = baseline.by_key(), current.by_key()
    reg, imp, rew = [], [], []
    same = []
    for k in sorted(old.keys() & new.keys()):
        if old[k].truth != new[k].truth:
            rew.append(k)
            continue
        same.append(k)
        a, b = old[k].state, new[k].state
        if _RANK[b] > _RANK[a] or (b == "stale" and a != "stale"):
            reg.append((k, a, b))
        elif _RANK[b] < _RANK[a]:
            imp.append((k, a, b))
    def rates(rep: Dict[Key, FactAudit]):
        if not same:
            return 0.0, 0.0
        n_ans = sum(len(rep[k].verdicts) for k in same) or 1
        return (sum(rep[k].recall for k in same) / len(same),
                sum(v == "stale" for k in same for v in rep[k].verdicts) / n_ans)
    (r0, s0), (r1, s1) = rates(old), rates(new)
    return Diff(reg, imp, rew, r1 - r0, s1 - s0)


def gate(current: AuditReport, baseline: Optional[AuditReport] = None,
         min_retention: Optional[float] = None, max_stale: Optional[float] = None,
         max_retention_drop: Optional[float] = None, max_regressed: Optional[int] = None
         ) -> Tuple[bool, List[str]]:
    """Release gate. Returns (passed, reasons it failed)."""
    why: List[str] = []
    if min_retention is not None and current.retention < min_retention:
        why.append(f"retention {current.retention:.3f} < {min_retention}")
    if max_stale is not None and current.stale_rate > max_stale:
        why.append(f"stale_rate {current.stale_rate:.3f} > {max_stale}")
    if baseline is not None:
        d = diff(baseline, current)
        if max_retention_drop is not None and -d.retention_delta > max_retention_drop:
            why.append(f"retention dropped {-d.retention_delta:.3f} > {max_retention_drop} vs baseline")
        if max_regressed is not None and len(d.regressed) > max_regressed:
            why.append(f"{len(d.regressed)} facts regressed > {max_regressed}")
    return (not why), why
