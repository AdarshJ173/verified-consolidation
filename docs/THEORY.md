# Theory: verified consolidation from first principles

This document derives the method from scratch. Every claim here is either a
definition, a short derivation, or an explicitly labelled **hypothesis** that the
benchmark in this repository is built to test.

---

## 0. The problem in one paragraph

A language model stores everything it knows in one shared set of weights θ.
Writing a new fact means changing θ. Because the same weights also hold every old
fact, the change can move old facts too. That is catastrophic forgetting. The
question is not *whether* writes interfere (they must — the weights are shared),
but whether we can **detect** the damage cheaply and **repair** it within a fixed
compute budget, *without* repairing things back to values that are no longer true.

---

## 1. Objects

**Keys and values.** A fact is a pair `(k, v)`, where the key `k = (subject, relation)`
and `v` is a value (a short string).

**Ledger.** An append-only sequence of events
`e_i = (t_i, k_i, v_i)` with non-decreasing timestamps. The ledger defines the
*truth function*

```
T_t(k) = v_j   where j = max{ i : k_i = k, t_i ≤ t }
```

and the *stale set* — values that were once true and no longer are:

```
S_t(k) = { v_i : k_i = k, t_i ≤ t } \ { T_t(k) }
```

The ledger is the only source of truth in the system. The model is never trusted
to say what is true; it is only ever *checked against* the ledger.

**Why a ledger and not a replay buffer.** A replay buffer stores *training
examples*. When a fact changes, every stored example about the old value becomes
a liability: replaying it re-teaches a falsehood. Existing replay schedulers for
LLMs (SM-2-style [SRT, 2608.17530], forgetting-curve [FOREVER, 2601.03938],
surprise-based [SuRe, 2511.22367]) all schedule over stored examples and have no
notion of supersession. A ledger schedules over **keys**, and always rehearses
`T_t(k)`, so overwrites are handled by construction.

**Probes.** For each key, a set of question templates `Q(k)`. Templates used for
*training* (`Q_train`) are disjoint from templates used for *evaluation*
(`Q_eval`), so evaluation measures use of the fact, not recitation of a string.

**Score.** For a model θ, question `q` and candidate value `v`,

```
s_θ(v | q) = log p_θ(v | q) = Σ_j log p_θ(v_j | q, v_<j)     (teacher-forced)
```

---

## 2. Two kinds of "knowing": recall and recognition

**Recall** (exact match): `E_θ(k, q) = 1[ decode_greedy(θ, q) = T(k) ]`.

**Recognition margin**: against a candidate set `C(k)` made of the stale values
`S(k)` plus `n` sampled same-type distractors,

```
m_θ(k, q) = s_θ(T(k) | q) − max_{v' ∈ C(k)} s_θ(v' | q)
m_θ(k)    = min_{q ∈ Q_probe(k)} m_θ(k, q)
```

`m > 0` means the model ranks the true value above every competitor, including
every value that used to be true.

Two facts make the margin the right state variable:

1. **It is continuous.** Recall is a step function; it tells you a memory is gone
   only after it is gone. The margin shrinks *before* recall fails, so it is an
   early-warning signal. This matches the empirical finding that log-probability
   traces of a fact persist after behavioural recall is lost [2607.11020] and that
   much measured forgetting is recoverable "spurious" forgetting [2501.13453].
2. **It catches the multi-verse failure.** After an update, models often accept
   *both* the old and new value as correct [2605.27564]. A margin computed against
   `S(k)` is negative in exactly that state, even when greedy decoding happens to
   produce the new value.

We get a natural taxonomy of every fact at every step:

| state | recall | margin | meaning |
|---|---|---|---|
| **held** | ✓ | > τ | safe |
| **fragile** | ✓ | (0, τ] | still correct, about to fail |
| **latent** | ✗ | > 0 | stored but not accessible ("access loss") |
| **stale** | ✗ | < 0, argmax ∈ S(k) | answers with a value that used to be true |
| **lost** | ✗ | < 0, argmax ∉ S(k) | gone |

Cost: one margin probe is `1 + |C(k)|` teacher-forced forward passes over a few
tokens, batched. No generation, no judge model.

---

## 3. Why writes damage old facts: the interference equation

Take one gradient step on the loss of a new update `u`:
`Δθ = −η g_u`, with `g_u = ∇_θ L_u`. To first order, the margin of an old fact `k`
changes by

```
Δm_k ≈ ⟨∇_θ m_k, Δθ⟩ = −η ⟨∇_θ m_k, g_u⟩                      (1)
```

So damage is governed by **gradient alignment**, not by time. A fact is hurt when
its margin gradient points against the update. Forgetting in a network is
interference-driven, which is why time-based schedules (SM-2, Ebbinghaus
intervals) are a mismatch for neural memory: an old fact that shares no
gradient direction with the next thousand updates needs no rehearsal at all,
while a fact that shares many needs rehearsal after every one.

**Making (1) cheap: interference sketches.** `∇_θ m_k` lives in `R^D` with `D`
the parameter count. Store instead a random projection `z_k = P ∇_θ m_k ∈ R^d`.
The code (`vcon/sketch.py`) uses a CountSketch: each coordinate `j` of the
parameter vector is hashed to one bucket `h(j) ∈ {1..d}` with a random sign
`s(j) = ±1`, so `P` has exactly one nonzero `±1` per column and applying it costs
`O(D)`, not `O(dD)`. For any vectors `a, b`,

```
E[⟨Pa, Pb⟩] = ⟨a, b⟩,   Var[⟨Pa, Pb⟩] ≤ 2 ‖a‖² ‖b‖² / d          (2)
```

(the same bound as a dense `±1/√d` Johnson–Lindenstrauss / Achlioptas
projection; Charikar et al. 2002, Weinberger et al. 2009). The idea of projecting
LLM gradients to estimate their inner products is not new: TRAK [Park et al.
2023] and LESS [Xia et al. 2024] do it for data attribution and selection. So the
predicted margin of *every* stored
fact after a candidate update costs one `d`-dimensional dot product per fact:

```
m̂_k = m_k − η ⟨z_k, P g_u⟩                                       (3)
```

Sketches go stale as θ moves; they are refreshed whenever a fact is probed. In
this repository `P` is applied to a restricted parameter subset (the output head
and final block, or the LoRA parameters) to keep `D` small. The idea of
selecting replay by predicted interference goes back to Maximally Interfered
Retrieval [Aljundi et al., 2019], which uses a virtual look-ahead step; the
sketch replaces the look-ahead with a precomputed, constant-cost index.

**What the sketch actually bought (measured, §7).** The sketched prediction
needed `d = 16,384` to reach a correlation of `r ≈ 0.86` with the measured margin
change, and at `d = 4,096` it improved retention AUC by 0.1 point over a single
scalar drift estimate (82.0 vs 81.9, tuning seed). Storage is `d` floats per key:
at a million keys and `d = 16,384` that is `10^6 × 16,384 × 4 B ≈ 65.5 GB`. The
sketch is therefore a negative scaling result in this repository: a correct
estimator, too expensive for the gain it delivers. It stays in the code as a
diagnostic, off by default.

---

## 4. The consolidation step

At update time `t`, with a new event `(k_t, v_t)` and a rehearsal budget of `B`
examples:

1. **Write.** Build `n_var` varied restatements of the new fact from `Q_train`.
   Varied restatements, not repetition, are what make a fact usable later
   (1% → 46% retention in [2607.11020]).
2. **Score risk.** For every key `k` in the ledger, estimate the probability that
   it will be wrong after this update if not rehearsed:
   `r_k = σ(−m̂_k / s)`, with `m̂_k` from (3) (or from the last measured margin if
   sketches are disabled) and `s` a temperature.
3. **Select.** Sample `B` keys without replacement with weight `w_k`:
   `r_k^α + floor` (`sampled`) or `4 r_k (1 − r_k) + floor` (`gain`, §7.2).
   The floor keeps every key reachable. `greedy` (top-`B` risk) and `uniform`
   are ablations.
4. **Verify.** For each selected key, let the model answer a training question;
   check the answer against `T_t(k)` **using the ledger, never the model**.
   - pass → train on the model's own answer (on-policy, minimal disruption);
   - fail → train on the ledger value (correction);
   - if the answer is in `S_t(k)` → optionally apply a stale-contrast loss (below;
     off by default, see §7.3).
5. **Train** one mixed batch: restatements + verified rehearsal (+ contrast).
6. **Probe** the keys that were rehearsed or predicted at risk; refresh their
   margins and sketches.

**Stale-contrast loss.** For overwritten keys, the cross-entropy on the new value
does not push the old value down — which is exactly how the multi-verse state
arises. We add a hinge on the margin itself:

```
L_contrast = Σ_{v' ∈ S(k)} max(0, γ − [ s_θ(T(k)|q) − s_θ(v'|q) ])          (4)
```

This term is zero once the new value beats the old one by `γ` nats, so it does
not keep pushing (and does not degrade unrelated behaviour) after it has done
its job.

---

## 5. A toy model of retention, and why verification is necessary

This section is an intuition pump, not a theorem about networks: a two-state
abstraction with made-up rates that makes the role of an external truth source
obvious. The same conclusion, in far more generality, is the model-collapse
literature: training on your own outputs without fresh outside data degrades
[Shumailov et al., Nature 2024], while keeping the real data in the mix avoids it
[Gerstgrasser et al. 2024].

Abstract each fact as a two-state Markov chain: **known** or **not-known**. Per
update, an un-rehearsed known fact is knocked out with probability `p` (from
interference). A rehearsed fact is protected with probability `a`; a rehearsed
not-known fact is repaired with probability `ρ`. With `N` facts and budget `B`
spread uniformly, each fact is rehearsed with rate `r = B / N` per update.

**Verified rehearsal** has a repair channel (`ρ > 0`). The stationary retention is

```
R* = r ρ / ( r ρ + p (1 − r a) )                                         (5)
```

**Unverified self-rehearsal** trains on whatever the model currently says. A
not-known fact gets its wrong answer reinforced, so `ρ = 0`, "not-known" is an
absorbing state, and

```
R_t → 0     whenever p (1 − r a) > 0                                    (6)
```

In the toy model, unverified self-rehearsal can only slow the decay, never reverse
it: a loop with no external information source cannot correct its own errors.
The ledger is the external information source. (Measured: self-rehearsal ends at
10% retention vs 8% for no rehearsal at all, RESULTS.md.)

**Prediction 1 (scaling with stream length).** For fixed `B`, `r = B/N` falls as
the ledger grows, and (5) gives

```
R*(N) ≈ 1 / (1 + N p / (B ρ))        for small r                       (7)
```

Retention under uniform rehearsal should decay hyperbolically in `N / B`.

**Prediction 2 (targeting).** Targeted rehearsal spends the budget where `p_k` is
large. If per-key knockout probabilities are heterogeneous, and the scheduler
ranks keys by `p_k`, the effective knockout rate falls below the mean `p̄`, and the
curve (7) shifts right. The size of the shift is an empirical question; the
benchmark measures it.

**Prediction 3 (recognition precedes recall).** Facts in the *latent* state are
repaired with higher `ρ` than facts in the *lost* state (savings: re-access is
cheaper than re-learning). If true, margin-first scheduling — which can see latent
facts — beats loss- or recall-based scheduling at equal budget.

All three predictions are falsifiable on the Consolidation Speedrun.

---

## 6. What is measured

On a stream of `N` timestamped events, after the final update:

| metric | definition |
|---|---|
| **Retention** | fraction of keys `k` (written before the final update) with exact-match recall of `T(k)` on held-out `Q_eval` |
| **Acquisition** | fraction of updates recalled immediately after their own write |
| **Overwrite accuracy** | retention restricted to keys that were overwritten |
| **Stale rate** | fraction of keys whose answer is a value in `S(k)` |
| **Composition** | 2-hop questions whose two parts are both in the ledger |
| **Locality** | exact match on knowledge the model had before the stream began |
| **Cost** | training tokens, training steps, probe forward passes |

All grading is exact match against the ledger. There is no LLM judge anywhere in
the loop, so the score cannot be gamed by fooling a judge.

The headline number is **Retention@N at a fixed training budget per update**, with
locality reported as a guardrail.

---

## 7. What the experiments changed

Three conclusions from running the benchmark (numbers in `RESULTS.md`)
changed the design. Each one is written down here with the reason behind it.

### 7.1 Given a ledger, verification does not change the training targets

Step 4 trains on the model's answer if it matches `T_t(k)`, and on `T_t(k)`
otherwise. Since a match means *equal after normalisation*, both branches train
on the ledger value. So **verified rehearsal targets equal ledger-replay
targets**. The ledger is the active ingredient, not the check.

Verification matters wherever the target would otherwise come from the
model: self-rehearsal, self-distillation, synthetic replay. There, (6)
predicts collapse, and the benchmark confirms it: unchecked self-rehearsal
ends barely above naive fine-tuning (10.1% vs 8.3% retention at 1,000 updates)
and far below ledger replay (77.7%). With a ledger available, measuring the model
is useful for three things only: **scheduling** (which keys to spend slots
on), **audit** (what is held, fragile, stale, lost) and **gating** (whether to
ship). That is how `vcon` is now organised.

### 7.2 Rehearse where the gain is, not where the risk is

Say one rehearsal raises a key's margin by `δ`, and the key fails when its
margin is below zero, with probability `σ(−m/s)`. The expected gain from
spending a slot on it is

```
G(m) = σ(−m/s) − σ(−(m+δ)/s)  ≈  (δ/s) · σ'(m/s)  =  (δ/s) · r(1 − r)          (8)
```

`G` peaks at `m = 0` and vanishes in *both* tails:

* safe keys (`r ≈ 0`) don't need the slot;
* hopeless keys (`r ≈ 1`, margin far below zero) can't be repaired by a single slot.

Greedy risk ranking spends the whole budget on the second group. That is the
`gain` schedule.

Equation (7) says when *any* scheduling can matter. With `B` slots per update
over `N` keys, each key gets rehearsed about every `N/B` updates. When `N/B` is
short compared with the time a fact takes to decay, uniform replay already
covers everything, and prioritisation has nothing to add. It can only help when
rehearsal is scarce. The `scarce` track (2 slots per step instead of 8) tests
exactly this.

### 7.3 Pushing down a stale value hurts other facts that share it

The hinge (4) lowers `s(v_old | q)`. But values are shared across subjects:
many people live in the same city. By (3), the gradient that lowers `p(Lisbon)`
for Halcyon also lowers it for every other key whose truth is Lisbon. The
contrast term is therefore a source of interference on exactly the facts
that share the stale value. In the benchmark it lowered both retention and
overwrite accuracy. Plain rehearsal of the new value was enough to stop stale
answers (stale rate ≤ 0.5%). The hinge is off by default.

---

## References

- 2607.11020 — O'Neill et al., *Can a Language Model Continually Learn Facts in its Weights?* (2026)
- 2605.27564 — Davidson, Surina, Gulcehre, *The Future of Facts: Tracing the Factual Generation-Verification Gap* (2026)
- 2501.13453 — *Spurious Forgetting in Continual Learning of Language Models* (2025)
- 2608.17530 — Atreya et al., *When to Review: Spaced Repetition for Continual Pre-Training* (2026)
- 2601.03938 — Feng et al., *FOREVER: Forgetting Curve-Inspired Memory Replay* (2026)
- 2511.22367 — Hazard et al., *SuRe: Surprise-Driven Prioritised Replay* (2025)
- 2510.16657 — *Escaping Model Collapse via Synthetic Data Verification* (2025)
- Aljundi et al., *Online Continual Learning with Maximally Interfered Retrieval*, NeurIPS 2019
- Achlioptas, *Database-friendly random projections*, PODS 2001
- Charikar, Chen, Farach-Colton, *Finding frequent items in data streams* (CountSketch), ICALP 2002
- Weinberger et al., *Feature hashing for large scale multitask learning*, ICML 2009
- Park et al., *TRAK: Attributing Model Behavior at Scale*, ICML 2023
- Xia et al., *LESS: Selecting Influential Data for Targeted Instruction Tuning*, ICML 2024
- Shumailov et al., *AI models collapse when trained on recursively generated data*, Nature 2024
- Gerstgrasser et al., *Is Model Collapse Inevitable?*, 2024

The 2025–2026 preprints above are cited for context only; no claim in this
repository rests on a number quoted from them. Every result we state is one we
reproduce (RESULTS.md).
