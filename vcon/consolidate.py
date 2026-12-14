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
verified         ours: margin-risk scheduling + ledger verification (+ optional stale contrast)
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .backends.base import Backend, Example
from .ledger import Event, Key, Ledger, normalize
from .probes import Prober
from .schema import as_schema
from .world import World, anchor_pool


@dataclass
class Budget:
    steps: int = 4                 # gradient steps per update
    batch: int = 16                # training examples per step
    rehearsal: int = 8             # of which rehearsal slots (methods with rehearsal)
    anchor: int = 0                # of which slots replay pretrained knowledge (all methods)
    lr: float = 0.1
    optimizer: str = "sgd"         # 'sgd' | 'adam'
    momentum: float = 0.0
    reset_each_update: bool = True # each update is its own small fine-tuning job
    weight_decay: float = 0.0      # AdamW/SGD decay; on LoRA weights this is L2-to-base
    kl_weight: float = 0.0         # >0: + kl_weight * KL(base || current) on kl_samples anchor texts
    kl_samples: int = 8


# forward-pass equivalents: a training example is forward + backward (~3 forwards);
# a scored pair is one forward; a generation is one forward per new token (~4 here)
GEN_FWD = 4


@dataclass
class Cost:
    train_examples: int = 0
    train_steps: int = 0
    probe_pairs: int = 0
    generations: int = 0
    contrast_pairs: int = 0        # extra examples run with gradient (contrast, EWC, distill)
    kl_examples: int = 0           # examples in the KL-to-base term (1 base forward + fwd/bwd)
    wall_sec: float = 0.0

    @property
    def fwd_equiv(self) -> int:
        return (3 * self.train_examples + self.probe_pairs + GEN_FWD * self.generations
                + 3 * self.contrast_pairs + 4 * self.kl_examples)


class Consolidator:
    name = "base"
    uses_rehearsal = True

    def __init__(self, backend: Backend, world: World, ledger: Ledger, budget: Budget,
                 seed: int = 0, anchors: Optional[List[Key]] = None):
        """``world``: a synthetic World or any :class:`~vcon.schema.Schema`.
        ``anchors``: facts to replay in ``budget.anchor`` slots (default: the
        world's anchor pool)."""
        self.be = backend
        self.world = world
        self.schema = as_schema(world)
        self.ledger = ledger
        self.budget = budget
        self.rng = random.Random(f"{self.name}-{seed}")
        self.opt = self._make_opt()
        self.cost = Cost()
        self.t = 0
        self.stream_keys: List[Key] = []
        self._stream_set: set = set()
        if anchors is None and budget.anchor and isinstance(world, World):
            anchors = anchor_pool(world)
        self._anchor_pool: List[Key] = list(anchors or []) if budget.anchor else []
        self.anchor_examples: List[Example] = []  # alternative to key anchors: general text
        kl_keys = list(anchors) if anchors else (anchor_pool(world) if isinstance(world, World) else [])
        self._kl_keys: List[Key] = kl_keys if budget.kl_weight > 0 else []

    def preload(self, events: Iterable[Event]) -> None:
        """Register facts the model already holds: they enter the ledger and the
        rehearsal pool (so later updates protect them) without any training."""
        for ev in events:
            self.ledger.append(ev)
            self.t = max(self.t, ev.t)
            if ev.key not in self._stream_set:
                self._stream_set.add(ev.key)
                self.stream_keys.append(ev.key)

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
        forms = self.schema.train_forms(event.key, event.value, 5)
        return [forms[(offset + i) % len(forms)] for i in range(n)]

    def kl_batch(self) -> List[Example]:
        """Texts on which KL-to-base is measured: general anchors if given, else anchor facts."""
        n = self.budget.kl_samples
        if self.anchor_examples:
            return self.rng.sample(self.anchor_examples, min(n, len(self.anchor_examples)))
        if not self._kl_keys:
            raise ValueError("kl_weight > 0 needs anchor facts or anchor_examples to measure KL on")
        return [self.train_form(k, self.ledger.truth(k) or "", self.rng.randrange(5))
                for k in self.rng.sample(self._kl_keys, min(n, len(self._kl_keys)))]

    def update(self, event: Event) -> None:
        t0 = time.perf_counter()
        self._update(event)
        self.cost.wall_sec += time.perf_counter() - t0

    def _update(self, event: Event) -> None:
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
            if self.anchor_examples:  # raw (prompt, completion) text, e.g. base-model generations
                anc = self.rng.sample(self.anchor_examples, min(self.budget.anchor, len(self.anchor_examples)))
            elif self._anchor_pool:
                anc = [self.train_form(k, self.ledger.truth(k), self.rng.randrange(5))
                       for k in self.rng.sample(self._anchor_pool, self.budget.anchor)]
            else:
                anc = []
            n_new = self.budget.batch - len(reh) - len(anc)
            batch = self.write_examples(event, n_new, offset=s * n_new) + reh + anc
            self.opt.zero_grad(set_to_none=True)
            loss = self.be.loss(batch)
            extra = self.extra_loss(event, s)
            if extra is not None:
                loss = loss + extra
            if self.budget.kl_weight > 0:
                kb = self.kl_batch()
                loss = loss + self.budget.kl_weight * self.be.kl_to_base(kb)
                self.cost.kl_examples += len(kb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.be.parameters()), 1.0)
            self.opt.step()
            self.cost.train_examples += len(batch)
            self.cost.train_steps += 1
        self.after_update(event)

    # ---------------------------------------------------------------- helpers
    def train_form(self, key: Key, value: str, i: int) -> Example:
        forms = self.schema.train_forms(key, value, 5)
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
        self.buffer.extend(self.schema.train_forms(event.key, event.value, 5))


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


class LedgerLoss(Consolidator):
    """Loss-prioritised rehearsal of current ledger truth (the fair 'surprise' baseline).

    Each update scores -log p(truth) on a uniform pool of past keys and samples
    the rehearsal keys with weight proportional to that loss. No distractor
    passes, no margins: isolates whether margins beat plain NLL.
    """
    name = "ledger_loss"
    pool: int = 48

    def select(self, event):
        keys = self.past_keys(event.key)
        slots = self.budget.rehearsal * self.budget.steps
        if not keys:
            return [[] for _ in range(self.budget.steps)]
        pool = self.rng.sample(keys, min(self.pool, len(keys)))
        qs = [self.schema.question(k, 0, "train") for k in pool]
        with torch.no_grad():
            nll = (-self.be.seq_logprob(qs, [self.ledger.truth(k) for k in pool])).tolist()
        self.cost.probe_pairs += len(pool)
        scored = sorted(((self.rng.random() ** (1.0 / (max(l, 0.0) + 0.05)), k) for l, k in zip(nll, pool)),
                        reverse=True)
        chosen = [k for _, k in scored[:slots]]
        rest = [k for k in keys if k not in set(chosen)]
        chosen += self.rng.sample(rest, min(slots - len(chosen), len(rest)))
        exs = [self.train_form(k, self.ledger.truth(k), self.rng.randrange(5)) for k in chosen]
        r = self.budget.rehearsal
        return [exs[i * r:(i + 1) * r] for i in range(self.budget.steps)]


class LedgerSM2(Consolidator):
    """SuperMemo-2 spaced repetition over ledger keys with current truth (the fair 'sm2' baseline)."""
    name = "ledger_sm2"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.state: Dict[Key, Tuple[float, int, float, int]] = {}

    def after_update(self, event):
        self.state[event.key] = (2.5, 0, 1.0, self.t + 1)  # (re)written: due again soon

    def select(self, event):
        keys = self.past_keys(event.key)
        slots = self.budget.rehearsal * self.budget.steps
        if not keys:
            return [[] for _ in range(self.budget.steps)]
        due = sorted((self.state[k][3], self.rng.random(), k) for k in keys if k in self.state)
        chosen = [k for d, _, k in due if d <= self.t][:slots]
        if len(chosen) < slots:
            rest = [k for k in keys if k not in set(chosen)]
            chosen += self.rng.sample(rest, min(slots - len(chosen), len(rest)))
        exs = [self.train_form(k, self.ledger.truth(k), self.rng.randrange(5)) for k in chosen]
        with torch.no_grad():
            lp = self.be.seq_logprob([p for p, _ in exs], [c for _, c in exs]).tolist()
        self.cost.probe_pairs += len(exs)
        for k, ex, l in zip(chosen, exs, lp):
            q = SM2.quality(-l / max(1, len(ex[1].split()) + 1))
            ef, reps, ivl, _ = self.state.get(k, (2.5, 0, 1.0, self.t))
            if q < 3:
                reps, ivl = 0, 1.0
            else:
                reps += 1
                ivl = 1.0 if reps == 1 else 6.0 if reps == 2 else ivl * ef
            ef = max(1.3, ef + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
            self.state[k] = (ef, reps, ivl, self.t + max(1, int(round(ivl))))
        r = self.budget.rehearsal
        return [exs[i * r:(i + 1) * r] for i in range(self.budget.steps)]


class SelfRehearsal(Consolidator):
    """The model answers questions about past keys and trains on its own answers, unchecked."""
    name = "self"

    def select(self, event):
        keys = self.past_keys(event.key)
        n = min(self.budget.rehearsal, len(keys))
        out = []
        for s in range(self.budget.steps):
            ks = self.rng.sample(keys, n)
            qs = [self.schema.question(k, self.rng.randrange(2), "train") for k in ks]
            ans = self.be.generate(qs) if qs else []
            self.cost.generations += len(qs)
            out.append([(q, a if a.strip() else "<unk>") for q, a in zip(qs, ans)])
        return out


@dataclass
class VerifiedConfig:
    temperature: float = 1.0       # risk = sigmoid(-m_hat / temperature)
    probe_keys: int = 48           # keys whose margins are re-measured per update
    explore: float = 0.25          # share of probe budget for least-recently-probed keys
    contrast_weight: float = 0.5
    contrast_gamma: float = 2.0    # hinge target, nats
    verify: bool = True            # ablation: train on model answers without checking
    schedule: str = "sampled"      # 'sampled' (risk-weighted) | 'gain' (r(1-r)-weighted) | 'greedy' | 'uniform'
    alpha: float = 1.0             # sampled: weight = risk**alpha + floor
    floor: float = 0.05            # sampled: minimum weight, keeps coverage of every key
    contrast: bool = False         # stale-contrast hinge; off by default: it lowered retention in every run
    forms: str = "varied"          # 'varied': verified value in a random training form; 'qa'
    sketch_dim: int = 0            # >0: interference sketches predict margin change
    sketch_refresh: int = 16       # keys whose margin-gradient sketch is refreshed per update
    probe_every: int = 1           # re-measure margins every n-th update (risk extrapolates between)


class Verified(Consolidator):
    """Risk-prioritised, ledger-verified rehearsal, optionally with a stale-contrast hinge.

    Risk of each key = P(margin <= 0 now), from the last measured margin plus
    either the interference sketch accumulator or a global drift estimate.
    """
    name = "verified"

    def __init__(self, backend, world, ledger, budget, seed=0, config: Optional[VerifiedConfig] = None,
                 anchors=None):
        super().__init__(backend, world, ledger, budget, seed, anchors)
        from .memory import make_index
        self.cfg = config or VerifiedConfig()
        self.prober = Prober(self.schema, n_templates=1, split="train")
        self.index = make_index(self.cfg.sketch_dim)
        self.sketch = None
        if self.cfg.sketch_dim:
            from .sketch import CountSketch
            self.sketch = CountSketch(list(backend.parameters()), self.cfg.sketch_dim, seed=seed)
        self.drift: float = 0.0
        self._contrast: List[Tuple[str, str, str]] = []
        self._chosen: List[Key] = []
        self._theta0 = None
        self.stats = {"verified_pass": 0, "verified_fail": 0, "stale_caught": 0, "sketch_grads": 0}

    # risk ------------------------------------------------------------------
    def risk(self, k: Key) -> float:
        return self.index.risk(k, self.t, self.drift, self.cfg.temperature)

    def choose_keys(self, keys: List[Key], n: int) -> List[Key]:
        n = min(n, len(keys))
        if self.cfg.schedule == "uniform":
            return self.rng.sample(keys, n)
        if self.cfg.schedule == "greedy":
            return self.index.top_risk(keys, n, self.t, self.drift, self.cfg.temperature)
        # risk-weighted sampling without replacement (Efraimidis-Spirakis):
        # prioritises fading keys while every key keeps a nonzero chance
        scored = []
        for k in keys:
            r = self.risk(k)
            if self.cfg.schedule == "gain":
                # expected retention gain of one rehearsal ~ d sigmoid = r(1-r):
                # peaks at margin 0, ignores both safe and hopeless keys
                w = (4.0 * r * (1.0 - r)) ** self.cfg.alpha + self.cfg.floor
            else:
                w = r ** self.cfg.alpha + self.cfg.floor
            scored.append((self.rng.random() ** (1.0 / w), k))
        scored.sort(reverse=True)
        return [k for _, k in scored[:n]]

    # selection ---------------------------------------------------------------
    def select(self, event):
        if self.sketch is not None:
            self._theta0 = self.sketch.flat_params()
        keys = self.past_keys(event.key)
        self._contrast = []
        for st in self.ledger.stale(event.key):
            for i in range(self.schema.n_questions(event.key, "train")):
                self._contrast.append((self.schema.question(event.key, i, "train"), event.value, st))
        if not keys:
            self._chosen = []
            return [[] for _ in range(self.budget.steps)]
        slots = self.budget.rehearsal * self.budget.steps
        chosen = self.choose_keys(keys, slots)
        qs = [self.schema.question(k, self.rng.randrange(2), "train") for k in chosen]
        if self.cfg.verify and not self.cfg.contrast:
            # with a ledger and no contrast term, the check cannot change any target
            # (THEORY 7.1): skip the generations instead of spending compute on them
            ans = [self.ledger.truth(k) for k in chosen]
        else:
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
                if verdict != "correct" or self.index.predicted(k, self.t, self.drift) < self.cfg.contrast_gamma:
                    self._contrast.append((q, truth, st))
        exs: List[Example] = []
        for j in range(slots):
            k, q, tgt = targets[j % len(targets)]
            if j < len(targets) and self.cfg.forms == "qa":
                exs.append((q, tgt))
            elif j < len(targets):
                exs.append(self.train_form(k, tgt, self.rng.randrange(5)))
            else:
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
    def _margin_grad_sketch(self, k: Key):
        truth, comp, _ = self.prober.candidates(self.ledger, k)
        q = self.schema.question(k, 0, "train")
        with torch.no_grad():
            s = self.be.seq_logprob([q] * (1 + len(comp)), [truth] + comp)
        j = int(torch.argmax(s[1:]))
        params = self.sketch.params
        for p in params:
            p.grad = None
        st = self.be.seq_logprob([q, q], [truth, comp[j]], grad=True)
        (st[0] - st[1]).backward()
        z = self.sketch(self.sketch.flat_grads())
        for p in params:
            p.grad = None
        self.stats["sketch_grads"] += 1
        return z.numpy()

    def after_update(self, event):
        if self.sketch is not None and self._theta0 is not None:
            u = self.sketch(self.sketch.flat_params() - self._theta0)
            self.index.apply_update(u.numpy())
        keys = self.past_keys(None)
        self._n_updates = getattr(self, "_n_updates", 0) + 1
        if not keys or (self._n_updates - 1) % self.cfg.probe_every:
            return
        budget = self.cfg.probe_keys
        probe = [event.key] + list(self._chosen)
        n_explore = int(self.cfg.explore * budget)
        taken = set(probe)
        rest = [k for k in keys if k not in taken]
        stalest = sorted(rest, key=lambda k: (self.index.last_measured(k), self.rng.random()))[:n_explore]
        probe += stalest
        taken |= set(stalest)
        rest = [k for k in rest if k not in taken]
        if self.cfg.schedule != "uniform":
            probe += self.index.top_risk(rest, max(0, budget - len(probe)), self.t, self.drift,
                                         self.cfg.temperature)
        probe = list(dict.fromkeys(probe))[:budget]
        prev = {k: (self.index.predicted(k, self.t, 0.0), self.t - self.index.last_measured(k))
                for k in probe if self.index.last_measured(k) >= 0}
        m = self.prober.margins(self.be, self.ledger, probe)
        self.cost.probe_pairs = self.prober.forward_pairs
        chosen = set(self._chosen)
        obs = [(prev[k][0] - m[k][0]) / prev[k][1] for k in prev
               if k not in chosen and k != event.key and prev[k][1] > 0]
        if obs:
            self.drift = 0.9 * self.drift + 0.1 * max(0.0, sum(obs) / len(obs))
        refresh = set(probe[: self.cfg.sketch_refresh]) if self.sketch is not None else set()
        for k in probe:
            z = self._margin_grad_sketch(k) if k in refresh else None
            self.index.observe(k, m[k][0], self.t, z)


# ---------------------------------------------------------------------------
# Regularisation baselines (no replay of stored examples)
# ---------------------------------------------------------------------------


class EWC(Consolidator):
    """Online elastic weight consolidation (Kirkpatrick et al. 2017; Schwarz et al. 2018).

    After each update: F <- gamma * F + g^2, with g the gradient of the update's
    own write loss at the new weights, and theta* <- theta. Every later step adds
    (lam / 2) * sum F (theta - theta*)^2. All slots go to the new fact.
    """
    name = "ewc"
    uses_rehearsal = False
    lam: float = 1e4
    gamma: float = 0.95

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._params = [p for p in self.be.parameters() if p.requires_grad]
        self._fisher = None
        self._star = None

    def extra_loss(self, event, step):
        if self._fisher is None:
            return None
        pen = sum((f * (p - s) ** 2).sum() for p, f, s in zip(self._params, self._fisher, self._star))
        return 0.5 * self.lam * pen

    def after_update(self, event):
        for p in self._params:
            p.grad = None
        self.be.loss(self.write_examples(event, self.budget.batch, 0)).backward()
        g2 = [(p.grad.detach() ** 2 if p.grad is not None else torch.zeros_like(p)) for p in self._params]
        for p in self._params:
            p.grad = None
        self._fisher = g2 if self._fisher is None else [self.gamma * f + g for f, g in zip(self._fisher, g2)]
        self._star = [p.detach().clone() for p in self._params]
        self.cost.contrast_pairs += self.budget.batch  # one extra backward pass per update


class Distill(Consolidator):
    """Learning-without-forgetting style distillation, restricted to answer candidates.

    Before the update, the model's own distribution over each past key's answer
    candidates (current value, stale values, distractors) is recorded; during the
    update, cross-entropy to that distribution is added for those keys. Old
    knowledge is anchored to what the model *believed*, not to the ledger: the
    natural no-ledger counterpart of ledger replay. All slots go to the new fact.
    """
    name = "distill"
    uses_rehearsal = False
    n_keys: int = 8
    weight: float = 1.0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prober = Prober(self.schema, n_templates=1, split="train")
        self._items = []

    def extra_loss(self, event, step):
        if step == 0:
            keys = self.past_keys(event.key)
            keys = self.rng.sample(keys, min(self.n_keys, len(keys)))
            self._items = []
            for k in keys:
                truth, comp, _ = self.prober.candidates(self.ledger, k)
                q = self.schema.question(k, self.rng.randrange(2), "train")
                cands = [truth] + comp
                with torch.no_grad():
                    teacher = torch.softmax(self.be.seq_logprob([q] * len(cands), cands), -1)
                self._items.append((q, cands, teacher))
                self.cost.contrast_pairs += len(cands)
        if not self._items:
            return None
        loss = 0.0
        for q, cands, teacher in self._items:
            lp = torch.log_softmax(self.be.seq_logprob([q] * len(cands), cands, grad=True), -1)
            loss = loss - (teacher * lp).sum()
            self.cost.contrast_pairs += len(cands)
        return self.weight * loss / len(self._items)


METHODS = {c.name: c for c in (Naive, Replay, SM2, Surprise, LedgerReplay, LedgerLoss, LedgerSM2,
                                  SelfRehearsal, Verified, EWC, Distill)}
