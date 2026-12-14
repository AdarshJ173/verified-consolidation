"""Pretrain TinyGPT on the base world.

The base model must already *use* facts flexibly — answer questions about a fact
in phrasings it never saw for that fact — or no consolidation method can be
measured on held-out phrasings. To test that, a share of base entities
("extraction holdout") is pretrained on statements and training-split questions
only; their eval-split accuracy measures knowledge extraction, the same property
the stream needs.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from .backends.tiny import TinyBackend, TinyConfig, WordTokenizer
from .ledger import Key
from .world import (RELATIONS, TWO_HOP_EVAL_Q, TWO_HOP_TRAIN_Q, World, question,
                    two_hop_question)


@dataclass
class PretrainConfig:
    steps: int = 6000
    batch_size: int = 128
    lr: float = 2e-3
    warmup: int = 200
    weight_decay: float = 0.05
    holdout_frac: float = 0.2
    seed: int = 0
    log_every: int = 500


def base_corpus(world: World, holdout: set) -> List[Tuple[str, str]]:
    ex: List[Tuple[str, str]] = []
    for (s, r), v in world.base_facts.items():
        rel = next(x for x in RELATIONS if x.name == r)
        for st in rel.statements:
            ex.append(("", st.format(s=s, v=v)))
        for q in rel.train_q:
            ex.append(("Q: " + q.format(s=s) + " A:", v))
        if s not in holdout:
            for q in rel.eval_q:
                ex.append(("Q: " + q.format(s=s) + " A:", v))
    for s in world.base_entities:
        f = world.base_facts[(s, "friend_of")]
        city = world.base_facts[(f, "lives_in")]
        for i in range(len(TWO_HOP_TRAIN_Q)):
            ex.append((two_hop_question(s, i, "train"), city))
        if s not in holdout:
            for i in range(len(TWO_HOP_EVAL_Q)):
                ex.append((two_hop_question(s, i, "eval"), city))
    return ex


def eval_recall(be: TinyBackend, world: World, entities: List[str], split: str = "eval") -> float:
    prompts, gold = [], []
    for s in entities:
        for r in RELATIONS:
            for i in range(2):
                prompts.append(question((s, r.name), i, split))
                gold.append(world.base_facts[(s, r.name)])
    out = be.generate(prompts)
    return sum(o == g for o, g in zip(out, gold)) / max(1, len(gold))


def eval_two_hop(be: TinyBackend, world: World, entities: List[str]) -> float:
    prompts = [two_hop_question(s, 0, "eval") for s in entities]
    gold = [world.base_facts[(world.base_facts[(s, "friend_of")], "lives_in")] for s in entities]
    out = be.generate(prompts)
    return sum(o == g for o, g in zip(out, gold)) / max(1, len(gold))


def pretrain(world: World, model_cfg: TinyConfig = None, cfg: PretrainConfig = None,
             verbose: bool = True) -> Tuple[TinyBackend, Dict[str, float]]:
    cfg = cfg or PretrainConfig()
    rng = random.Random(f"pretrain-{cfg.seed}")
    ents = list(world.base_entities)
    rng.shuffle(ents)
    holdout = set(ents[: int(cfg.holdout_frac * len(ents))])
    corpus = base_corpus(world, holdout)
    tok = WordTokenizer(world.words())
    be = TinyBackend(tok, model_cfg or TinyConfig(), seed=cfg.seed)
    opt = torch.optim.AdamW(be.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.98))
    t0 = time.time()
    for step in range(cfg.steps):
        lr = cfg.lr * min(1.0, (step + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * step / cfg.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        batch = rng.sample(corpus, cfg.batch_size)
        opt.zero_grad(set_to_none=True)
        loss = be.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(be.parameters(), 1.0)
        opt.step()
        if verbose and (step + 1) % cfg.log_every == 0:
            print(f"step {step+1:5d}  loss {loss.item():.4f}  lr {lr:.2e}  {time.time()-t0:.0f}s", flush=True)
    seen = [e for e in world.base_entities if e not in holdout]
    report = {
        "params": be.n_params(),
        "corpus_examples": len(corpus),
        "recall_seen_eval": eval_recall(be, world, seen[:100]),
        "recall_holdout_train_split": eval_recall(be, world, sorted(holdout)[:100], "train"),
        "recall_holdout_eval_split": eval_recall(be, world, sorted(holdout)[:100], "eval"),
        "two_hop_seen": eval_two_hop(be, world, seen[:100]),
        "two_hop_holdout": eval_two_hop(be, world, sorted(holdout)[:100]),
        "seconds": time.time() - t0,
    }
    return be, report
