"""Consolidators: how each method turns one new fact into weight updates.

Every method gets the same budget per update (``Budget``): the same number of
gradient steps, each on a batch of the same number of training examples. Methods
differ only in *what* fills the rehearsal slots of the batch, and in whether the
targets are checked against the ledger.

Methods
-------
naive            all slots are restatements of the new fact (no rehearsal)
replay           classic experience replay: uniform over a buffer of past examples
sm2              spaced-repetition replay over buffered examples (SuperMemo-2, as in SRT)
surprise         replay of the highest-loss buffered examples (as in SuRe)
self             self-rehearsal: the model answers questions about old keys and
                 is trained on its own answers, unchecked
ledger           uniform rehearsal of current ledger truth (truth-maintained replay)
verified         ours: margin-risk scheduling + ledger verification + stale contrast
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .backends.base import Backend, Example
from .ledger import Event, Key, Ledger, normalize
from .probes import Prober
from .world import REL, World, question, restatements


@dataclass
class Budget:
    steps: int = 4                 # gradient steps per update
    batch: int = 16                # training examples per step
    rehearsal: int = 8             # of which rehearsal slots (methods with rehearsal)
    lr: float = 0.1
    optimizer: str = "sgd"         # 'sgd' | 'adam'
    momentum: float = 0.0
    reset_each_update: bool = True # each update is its own small fine-tuning job
    weight_decay: float = 0.0


@dataclass
class Cost:
    train_examples: int = 0
    train_steps: int = 0
    probe_pairs: int = 0
    generations: int = 0
    contrast_pairs: int = 0


class Consolidator:
    name = "base"
    uses_rehearsal = True

    def __init__(self, backend: Backend, world: World, ledger: Ledger, budget: Budget,
                 seed: int = 0):
        self.be = backend
        self.world = world
        self.ledger = ledger
        self.budget = budget
        self.rng = random.Random(f"{self.name}-{seed}")
        self.opt = self._make_opt()
        self.cost = Cost()
        self.t = 0
        self.stream_keys: List[Key] = []
        self._stream_set: set = set()

    def _make_opt(self) -> torch.optim.Optimizer:
        b = self.budget
        if b.optimizer == "adam":
            return torch.optim.AdamW(self.be.parameters(), lr=b.lr, weight_decay=b.weight_decay,
                                     betas=(0.9, 0.98))
        return torch.optim.SGD(self.be.parameters(), lr=b.lr, momentum=b.momentum,
                               weight_decay=b.weight_decay)

    # ------------------------------------------------------------------ hooks
    def select(self, event: Event) -> List[List[Example]]:
        """Rehearsal examples for each of the ``steps`` gradient steps."""
        return [[] for _ in range(self.budget.steps)]

    def extra_loss(self, event: Event, step: int) -> Optional[torch.Tensor]:
        return None

    def after_update(self, event: Event) -> None:
        pass

    # --------------------------------------------------------------- the loop
    def write_examples(self, event: Event, n: int, offset: int) -> List[Example]:
        forms = restatements(event.key, event.value, 5)
        return [forms[(offset + i) % len(forms)] for i in range(n)]

    def update(self, event: Event) -> None:
        self.ledger.append(event)
        self.t = event.t
        if event.key not in self._stream_set:
            self._stream_set.add(event.key)
            self.stream_keys.append(event.key)
        if self.budget.reset_each_update:
            self.opt = self._make_opt()
        rehearsal = self.select(event) if self.uses_rehearsal else [[] for _ in range(self.budget.steps)]
        for s in range(self.budget.steps):
            reh = rehearsal[s][: self.budget.rehearsal]
            n_new = self.budget.batch - len(reh)
            batch = self.write_examples(event, n_new, offset=s * n_new) + reh
            self.opt.zero_grad(set_to_none=True)
            loss = self.be.loss(batch)
            extra = self.extra_loss(event, s)
            if extra is not None:
                loss = loss + extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.be.parameters()), 1.0)
            self.opt.step()
            self.cost.train_examples += len(batch)
            self.cost.train_steps += 1
        self.after_update(event)

    # ---------------------------------------------------------------- helpers
    def train_form(self, key: Key, value: str, i: int) -> Example:
        forms = restatements(key, value, 5)
        return forms[i % len(forms)]

    def past_keys(self, exclude: Key) -> List[Key]:
        return [k for k in self.stream_keys if k != exclude]


class Naive(Consolidator):
    name = "naive"
    uses_rehearsal = False


# ---------------------------------------------------------------------------
# Buffer-based replay (stores examples as written; no notion of supersession)
# ---------------------------------------------------------------------------


class _Buffered(Consolidator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.buffer: List[Example] = []

    def after_update(self, event: Event) -> None:
        self.buffer.extend(restatements(event.key, event.value, 5))


class Replay(_Buffered):
    name = "replay"

    def select(self, event):
        if not self.buffer:
            return [[] for _ in range(self.budget.steps)]
        return [[self.rng.choice(self.buffer) for _ in range(self.budget.rehearsal)]
                for _ in range(self.budget.steps)]


class SM2(_Buffered):
    """SuperMemo-2 over buffered examples, recall quality from per-example loss (SRT-style)."""
    name = "sm2"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.state: Dict[int, Tuple[float, int, float, int]] = {}  # idx -> (EF, reps, interval, due)

    @staticmethod
    def quality(loss: float) -> int:
        for q, thr in ((5, 0.05), (4, 0.2), (3, 0.5), (2, 1.0), (1, 2.0)):
            if loss < thr:
                return q
        return 0

    def after_update(self, event):
        start = len(self.buffer)
        super().after_update(event)
        for i in range(start, len(self.buffer)):
            self.state[i] = (2.5, 0, 1.0, self.t + 1)

    def select(self, event):
        n = self.budget.rehearsal * self.budget.steps
        due = sorted((st[3], i) for i, st in self.state.items() if st[3] <= self.t)
        chosen = [i for _, i in due[:n]]
        if len(chosen) < n and self.buffer:
            rest = [i for i in range(len(self.buffer)) if i not in set(chosen)]
            chosen += self.rng.sample(rest, min(n - len(chosen), len(rest)))
        if not chosen:
            return [[] for _ in range(self.budget.steps)]
        exs = [self.buffer[i] for i in chosen]
        with torch.no_grad():
            losses = [-x for x in self.be.seq_logprob([p for p, _ in exs], [c for _, c in exs]).tolist()]
        self.cost.probe_pairs += len(exs)
        for i, ex, l in zip(chosen, exs, losses):
            ntok = max(1, len(ex[1].split()) + 1)
            q = self.quality(l / ntok)
            ef, reps, ivl, _ = self.state[i]
            if q < 3:
                reps, ivl = 0, 1.0
            else:
                reps += 1
                ivl = 1.0 if reps == 1 else 6.0 if reps == 2 else ivl * ef
            ef = max(1.3, ef + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
            self.state[i] = (ef, reps, ivl, self.t + max(1, int(round(ivl))))
        r = self.budget.rehearsal
        return [exs[s * r:(s + 1) * r] for s in range(self.budget.steps)]


class Surprise(_Buffered):
    """Prioritise buffered examples with the highest loss when last measured (SuRe-style)."""
    name = "surprise"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prio: List[float] = []

    def after_update(self, event):
        start = len(self.buffer)
        super().after_update(event)
        new = self.buffer[start:]
        with torch.no_grad():
            lp = self.be.seq_logprob([p for p, _ in new], [c for _, c in new]).tolist()
        self.cost.probe_pairs += len(new)
        self.prio.extend(-x for x in lp)

    def select(self, event):
        n = self.budget.rehearsal * self.budget.steps
        if not self.buffer:
            return [[] for _ in range(self.budget.steps)]
        order = sorted(range(len(self.buffer)), key=lambda i: -self.prio[i])[:n]
        exs = [self.buffer[i] for i in order]
        with torch.no_grad():
            lp = self.be.seq_logprob([p for p, _ in exs], [c for _, c in exs]).tolist()
        self.cost.probe_pairs += len(exs)
        for i, x in zip(order, lp):
            self.prio[i] = -x
        r = self.budget.rehearsal
        return [exs[s * r:(s + 1) * r] for s in range(self.budget.steps)]


# ---------------------------------------------------------------------------
# Key-based rehearsal
# ---------------------------------------------------------------------------


class LedgerReplay(Consolidator):
    """Uniform rehearsal of the *current* ledger truth for past keys."""
    name = "ledger"

    def select(self, event):
        keys = self.past_keys(event.key)
        out = []
        for s in range(self.budget.steps):
            ks = self.rng.sample(keys, min(self.budget.rehearsal, len(keys)))
            out.append([self.train_form(k, self.ledger.truth(k), self.rng.randrange(5)) for k in ks])
        return out


class SelfRehearsal(Consolidator):
    """The model answers questions about past keys and trains on its own answers, unchecked."""
    name = "self"

    def select(self, event):
        keys = self.past_keys(event.key)
        n = min(self.budget.rehearsal, len(keys))
        out = []
        for s in range(self.budget.steps):
            ks = self.rng.sample(keys, n)
            qs = [question(k, self.rng.randrange(2), "train") for k in ks]
            ans = self.be.generate(qs) if qs else []
            self.cost.generations += len(qs)
            out.append([(q, a if a.strip() else "<unk>") for q, a in zip(qs, ans)])
        return out


@dataclass
class VerifiedConfig:
    tau: float = 2.0               # margin regarded as safe
    temperature: float = 1.0       # risk = sigmoid(-(m_hat - 0) / temperature)
    probe_keys: int = 48           # keys whose margins are re-measured per update
    explore: float = 0.25          # share of probe budget spent on least-recently-probed keys
    contrast_weight: float = 0.5
    contrast_gamma: float = 2.0    # hinge target, nats
    verify: bool = True            # ablation: train on model answers without checking
    schedule: str = "risk"         # 'risk' | 'uniform' (ablation)
    contrast: bool = True          # ablation
    forms: str = "varied"          # 'varied': verified value rendered in a random training
                                   # form (statements + questions); 'qa': the asked question only


class Verified(Consolidator):
    """Margin-risk scheduling + ledger-verified self-rehearsal + stale contrast."""
    name = "verified"

    def __init__(self, backend, world, ledger, budget, seed=0, config: Optional[VerifiedConfig] = None):
        super().__init__(backend, world, ledger, budget, seed)
        self.cfg = config or VerifiedConfig()
        self.prober = Prober(world, n_templates=1, split="train")
        self.margin: Dict[Key, float] = {}
        self.last_probe: Dict[Key, int] = {}
        self.drift: float = 0.0            # online estimate of margin loss per update
        self._contrast: List[Tuple[str, str, str]] = []  # (prompt, truth, stale) for this update
        self.stats = {"verified_pass": 0, "verified_fail": 0, "stale_caught": 0}

    # risk ------------------------------------------------------------------
    def predicted_margin(self, k: Key) -> float:
        if k not in self.margin:
            return 0.0
        return self.margin[k] - self.drift * (self.t - self.last_probe[k])

    def risk(self, k: Key) -> float:
        z = -self.predicted_margin(k) / self.cfg.temperature
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def choose_keys(self, keys: List[Key], n: int) -> List[Key]:
        if self.cfg.schedule == "uniform":
            return self.rng.sample(keys, min(n, len(keys)))
        # Expected value of rehearsing k ~ P(k wrong after this update if skipped).
        # A key whose margin is far below zero is still worth it (repair), so risk
        # is not discounted for lost keys; ties broken randomly.
        scored = sorted(keys, key=lambda k: (-self.risk(k), self.rng.random()))
        return scored[:n]

    # selection ---------------------------------------------------------------
    def select(self, event):
        keys = self.past_keys(event.key)
        self._contrast = []
        # the incoming fact itself: if it overwrites, contrast its stale values
        for st in self.ledger.stale(event.key):
            for i in range(len(REL[event.key[1]].train_q)):
                self._contrast.append((question(event.key, i, "train"), event.value, st))
        if not keys:
            return [[] for _ in range(self.budget.steps)]
        # one distinct key per rehearsal slot across all steps: coverage r = B/N is
        # what the retention model (THEORY §5) says matters
        slots = self.budget.rehearsal * self.budget.steps
        chosen = self.choose_keys(keys, min(slots, len(keys)))
        # verify: ask the model, check against the ledger, never against the model
        qs = [question(k, self.rng.randrange(2), "train") for k in chosen]
        ans = self.be.generate(qs)
        self.cost.generations += len(qs)
        targets: List[Tuple[Key, str, str]] = []
        for k, q, a in zip(chosen, qs, ans):
            truth = self.ledger.truth(k)
            verdict = self.ledger.check(k, a)
            if not self.cfg.verify:
                targets.append((k, q, a if a.strip() else "<unk>"))
                continue
            if verdict == "correct":
                self.stats["verified_pass"] += 1
                targets.append((k, q, a))
            else:
                self.stats["verified_fail"] += 1
                targets.append((k, q, truth))
                if verdict == "stale":
                    self.stats["stale_caught"] += 1
            for st in self.ledger.stale(k):
                if self.margin.get(k, 0.0) < self.cfg.contrast_gamma or verdict == "stale":
                    self._contrast.append((q, truth, st))
        exs: List[Example] = []
        for j in range(slots):
            k, q, tgt = targets[j % len(targets)]
            if j < len(targets) and self.cfg.forms == "qa":
                exs.append((q, tgt))               # the verified question/answer pair
            elif j < len(targets):
                # verification decides WHAT value is rehearsed; variety decides HOW
                exs.append(self.train_form(k, tgt, self.rng.randrange(5)))
            else:                                  # few keys: add varied restatements
                exs.append(self.train_form(k, self.ledger.truth(k) if self.cfg.verify else tgt,
                                           self.rng.randrange(5)))
        r = self.budget.rehearsal
        self._chosen = chosen
        return [exs[s * r:(s + 1) * r] for s in range(self.budget.steps)]

    def extra_loss(self, event, step):
        if not self.cfg.contrast or not self._contrast:
            return None
        items = self._contrast[:16]
        p = [x[0] for x in items]
        s_true = self.be.seq_logprob(p, [x[1] for x in items], grad=True)
        s_old = self.be.seq_logprob(p, [x[2] for x in items], grad=True)
        self.cost.contrast_pairs += 2 * len(items)
        hinge = torch.relu(self.cfg.contrast_gamma - (s_true - s_old))
        return self.cfg.contrast_weight * hinge.mean()

    # measurement ----------------------------------------------------------------
    def after_update(self, event):
        keys = self.past_keys(None)
        if not keys:
            return
        budget = self.cfg.probe_keys
        probe = [event.key] + list(getattr(self, "_chosen", []))
        n_explore = int(self.cfg.explore * budget)
        rest = [k for k in keys if k not in set(probe)]
        stalest = sorted(rest, key=lambda k: (self.last_probe.get(k, -1), self.rng.random()))[:n_explore]
        probe += stalest
        rest = [k for k in rest if k not in set(stalest)]
        if self.cfg.schedule == "risk":
            probe += sorted(rest, key=lambda k: -self.risk(k))[: max(0, budget - len(probe))]
        probe = list(dict.fromkeys(probe))[:budget]
        before = {k: self.predicted_margin(k) for k in probe if k in self.margin}
        ages = {k: self.t - self.last_probe[k] for k in probe if k in self.last_probe}
        m = self.prober.margins(self.be, self.ledger, probe)
        self.cost.probe_pairs = self.prober.forward_pairs
        # online drift estimate from keys that were not rehearsed this update
        chosen = set(getattr(self, "_chosen", []))
        obs = [((self.margin[k] - m[k][0]) / ages[k]) for k in ages
               if k not in chosen and k != event.key and ages[k] > 0 and k in self.margin]
        if obs:
            est = sum(obs) / len(obs)
            self.drift = 0.9 * self.drift + 0.1 * max(0.0, est)
        for k in probe:
            self.margin[k] = m[k][0]
            self.last_probe[k] = self.t


METHODS = {c.name: c for c in (Naive, Replay, SM2, Surprise, LedgerReplay, SelfRehearsal, Verified)}
