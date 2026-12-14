"""The Consolidation Speedrun harness: one stream, one budget, one scorecard."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch

from .backends.base import Backend
from .consolidate import METHODS, Budget, Consolidator, Verified, VerifiedConfig
from .ledger import Event, Key, Ledger
from .probes import Prober
from .world import World, locality_pool, two_hop_question


@dataclass
class EvalConfig:
    every: int = 100               # checkpoint interval (updates)
    locality_keys: int = 200       # untouched base keys for the guardrail
    two_hop: int = 100             # 2-hop questions per checkpoint
    seed: int = 0


def evaluate(be: Backend, world: World, ledger: Ledger, stream_keys: List[Key],
             overwritten: set, locality: List[Key], two_hop_subjects: List[str]) -> Dict[str, float]:
    pr = Prober(world, n_templates=2, split="eval")
    rec = pr.recall(be, ledger, stream_keys)
    n = sum(len(v) for _, v in rec.values())
    correct = sum(x == "correct" for _, v in rec.values() for x in v)
    stale = sum(x == "stale" for _, v in rec.values() for x in v)
    ow = [k for k in stream_keys if k in overwritten]
    ow_c = sum(x == "correct" for k in ow for x in rec[k][1])
    loc = pr.recall(be, ledger, locality)
    loc_c = sum(x == "correct" for _, v in loc.values() for x in v)
    # 2-hop over subjects whose friend and the friend's city are both known now
    th_prompts, th_gold = [], []
    for s in two_hop_subjects:
        f = ledger.truth((s, "friend_of"))
        c = ledger.truth((f, "lives_in")) if f else None
        if c:
            th_prompts.append(two_hop_question(s, 0, "eval"))
            th_gold.append(c)
    th = be.generate(th_prompts) if th_prompts else []
    # breakdown: by relation, by age (time since the key's last write), overwritten or not
    by: Dict[str, List[int]] = {}
    now = max((e.t for e in ledger), default=0)
    for k, (_, v) in rec.items():
        last = ledger.history(k)[-1].t
        age = now - last
        bucket = "age<50" if age < 50 else "age<200" if age < 200 else "age<500" if age < 500 else "age>=500"
        for tag in (f"rel:{k[1]}", bucket, "overwritten" if k in overwritten else "fresh"):
            c = by.setdefault(tag, [0, 0])
            c[0] += sum(x == "correct" for x in v)
            c[1] += len(v)
    breakdown = {t: round(c[0] / c[1], 4) for t, c in sorted(by.items()) if c[1]}
    return {
        "retention": correct / max(1, n),
        "stale_rate": stale / max(1, n),
        "overwrite_acc": ow_c / max(1, 2 * len(ow)),
        "locality": loc_c / max(1, 2 * len(locality)),
        "two_hop": sum(a == g for a, g in zip(th, th_gold)) / max(1, len(th_gold)),
        "n_keys": len(stream_keys),
        "breakdown": breakdown,
    }


def run(method: str, backend: Backend, world: World, stream: List[Event],
        budget: Optional[Budget] = None, eval_cfg: Optional[EvalConfig] = None,
        seed: int = 0, verified_cfg: Optional[VerifiedConfig] = None,
        verbose: bool = True) -> Dict:
    budget = budget or Budget()
    eval_cfg = eval_cfg or EvalConfig()
    torch.manual_seed(seed)
    ledger = world.base_ledger()
    cls = METHODS[method]
    con: Consolidator = (cls(backend, world, ledger, budget, seed=seed, config=verified_cfg)
                         if cls is Verified else cls(backend, world, ledger, budget, seed=seed))
    rng = random.Random(f"eval-{eval_cfg.seed}")
    touched = {e.key for e in stream}
    untouched = [k for k in locality_pool(world) if k not in touched]
    locality = rng.sample(untouched, min(eval_cfg.locality_keys, len(untouched)))
    overwritten = {e.key for e in stream if e.source == "overwrite"}
    acq_pr = Prober(world, n_templates=2, split="eval")
    acquired = 0
    curve: List[Dict] = []
    t0 = time.time()
    subjects: List[str] = []
    for i, ev in enumerate(stream, 1):
        con.update(ev)
        if ev.subject not in subjects and ev.subject not in world.base_facts:
            subjects.append(ev.subject)
        a, v = acq_pr.recall(backend, ledger, [ev.key])[ev.key]
        acquired += sum(x == "correct" for x in v) / len(v)
        if i % eval_cfg.every == 0 or i == len(stream):
            th_subj = [s for s in subjects if ledger.truth((s, "friend_of"))]
            th_subj = rng.sample(th_subj, min(eval_cfg.two_hop, len(th_subj)))
            m = evaluate(backend, world, ledger, con.stream_keys, overwritten & set(con.stream_keys),
                         locality, th_subj)
            m.update({"t": i, "acquisition": acquired / i, "seconds": time.time() - t0})
            curve.append(m)
            if verbose:
                print(f"[{method}] t={i:4d} ret={m['retention']:.3f} acq={m['acquisition']:.3f} "
                      f"stale={m['stale_rate']:.3f} ow={m['overwrite_acc']:.3f} "
                      f"loc={m['locality']:.3f} 2hop={m['two_hop']:.3f} {m['seconds']:.0f}s",
                      flush=True)
    final = dict(curve[-1])
    return {
        "method": method,
        "seed": seed,
        "budget": asdict(budget),
        "verified_config": asdict(verified_cfg) if verified_cfg else None,
        "n_events": len(stream),
        "final": final,
        "curve": curve,
        "cost": asdict(con.cost),
        "stats": getattr(con, "stats", {}),
        "ledger_head": ledger.head,
    }
