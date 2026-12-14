# Results

Every number here is reproducible: `experiments/final_grid.sh` (about 4 CPU-hours) followed by
`python experiments/make_tables.py`. Defaults were tuned on a separate stream (seed 100) and then
frozen before the test streams (seeds 0, 1, 2) were run.

All TinyGPT runs: 1.8M params, invented world, 1,000 sequential updates. Equal
training budget per update (4 SGD steps × 16 examples, 8 rehearsal slots per step,
optimizer reset per update). Exact match on held-out wordings. Mean ± sample std
over test stream seeds. "AUC" = mean retention over the 10 evaluation points.
"extra fwd / update" = probe + generation + contrast passes per update (training
examples are 64 per update for every method).

## 0. Kill test: at equal total compute, verified loses

**Spending the probe budget on more plain ledger-replay steps beats margin-scheduled
replay by about 9 AUC points on every test seed. Margin scheduling also does no
better than cheap loss- or SM-2-scheduled replay over the same ledger.**
Reproduce: `experiments/kill_grid.sh` with `kill_grid.jobs`, `kill_grid2.jobs`, `kill_grid3.jobs`.

Compute is counted in forward-pass equivalents per update (`Cost.fwd_equiv`):
3 per training example (forward + backward), 1 per scored pair, 4 per generation,
3 per extra gradient example, 4 per KL example. Verified's 246 probe pairs per
update make it about 438 (564 in the old runs, which also spent 31 dead
generations per update that never changed a target; see THEORY §7.1, now removed).

| method (test seeds 0, 1, 2) | fwd-equiv / update | Retention@1000 | Retention AUC | AUC − verified (paired) |
|---|---|---|---|---|
| **ledger, 9 steps** (compute-matched, slightly less than verified) | 432 | **94.3 ± 0.4** | **96.5 ± 0.3** | **+8.8 [+7.3, +10.0]** |
| ledger, 10 steps | 480 | 95.4 ± 0.3 | 97.2 ± 0.4 | +9.5 [+8.5, +10.8] |
| ledger_sm2 (SM-2 over ledger truth) | 223 | 82.9 ± 1.1 | 88.6 ± 1.2 | +1.0 [+0.8, +1.3] |
| ledger_loss (replay ∝ NLL of truth, 1 fwd/key) | 239 | 83.4 ± 0.9 | 87.9 ± 1.2 | +0.3 [−0.4, +0.9] |
| verified (48 probe keys) | ~438 | 81.1 ± 2.8 | 87.6 ± 1.5 | 0 |
| verified, 12 probe keys | 255 | 79.0 ± 1.9 | 86.2 ± 1.7 | −1.4 [−2.1, −0.3] |
| verified, probe every 4th update | 253 | 79.8 ± 0.9 | 86.0 ± 1.3 | — |
| verified, 8 probe keys | 234 | 78.1 ± 2.3 | 85.4 ± 1.4 | — |
| ledger, 4 steps (old equal *training* budget) | 192 | 77.7 ± 1.6 | 84.9 ± 1.2 | −2.7 [−3.3, −2.3] |
| EWC, online Fisher, λ = 100 (no replay) | 240 | 9.5 ± 1.3 | 16.4 ± 4.9 | — |
| distill to pre-update model, w = 0.3 (tuning seed only) | 823 | 7.8 | 16.5 | — |

What this means:

1. **The +2.7 AUC of `verified` over `ledger` in §1 was bought with compute.**
   Given the same compute as plain extra training steps, uniform ledger replay
   wins by a wide margin. Under this budget the binding constraint is simply how
   many gradient steps each update gets.
2. **Recognition margins are not a better scheduling signal than truth NLL.**
   `ledger_loss` (one forward per key) matches `verified` at about half the compute;
   `ledger_sm2` is slightly ahead of both. The earlier "SM-2 is bad" result in §1
   came from SM-2 replaying a stale buffer, not from SM-2 itself.
3. **Regularisation without replay does not work here.** EWC and distillation
   to the pre-update model end at naive fine-tuning's level (about 8–10%):
   a thousand overwrites of small facts cannot be held by a quadratic penalty.
4. **Margins keep their value as a measurement** (`vcon audit`), not as a
   training scheduler. `consolidate` is now the reference baseline suite, with
   ledger replay (more steps if you can afford them) as the recommended default.

KL-to-base on anchor facts (tuning seed 100, 1 run each):

| guardrail (ledger, 4 steps) | fwd-equiv / update | Retention@1000 | Locality | Stale |
|---|---|---|---|---|
| none | 192 | 75.1 | 11.0 | 0.7 |
| 2 of 16 slots replay anchor facts | 192 | 79.7 | 30.8 | 1.0 |
| KL-to-base, weight 0.1 | 320 | 75.4 | 26.0 | 0.8 |
| KL-to-base, weight 1 | 320 | 73.5 | **56.5** | 3.0 |

KL-to-base protects pretrained knowledge best, at a small cost in retention and
overwrites (stale answers rise from 0.7% to 3.0%): the base model's distribution
also pulls toward *old* values. Whether this holds on a real model is
Experiment 1.

## 0b. Real model, Experiment 1: what "forgetting" is on Qwen3-0.6B (single seed)

Qwen3-0.6B + LoRA r16, 100 sequential updates of invented-world facts (people,
cities, jobs, pets), 4 Adam steps × 16 examples per update, one stream seed:
**preliminary**. Locality is measured on facts the base model answered
correctly before training: 30 held-out capitals (the other 29 known ones are
the "capital anchor" pool), 27 chemical symbols and 22 antonyms. Every locality
fact is read three ways: greedy exact match in the one-shot QA format, rank of
the truth among real distractors in a **cloze** sentence ("The capital of Japan
is"), and two margins in the QA format: **within** = log p(truth) − max over
other real capitals, **shift** = log p(truth) − max over invented stream city
names. Before training: capitals 100% EM, cloze rank 100%, within +9.3,
shift +26.2; symbols 100%; antonyms 95%. (Zero-shot QA is 2% even before
training, because the base model does not answer a bare "Q: … A:" tersely, so
it is not used as a readout.) Reproduce: `experiments/gpu_queue.txt`, ids `e1*`.

| arm (lr 3e-4 unless noted) | fwd-eq / upd | stream retention | capitals QA EM | capitals cloze rank | within margin | shift margin | symbols QA EM | antonyms QA EM |
|---|---|---|---|---|---|---|---|---|
| naive, lr 1e-4 | 192 | 14.0 | 0 | 36.7 | −1.4 | −8.9 | 87.0 | 31.8 |
| naive | 192 | 17.3 | 0 | 50.0 | −2.8 | −8.2 | 46.3 | 63.6 |
| ledger, lr 3e-5 | 192 | 18.7 | 3.3 | 96.7 | +4.4 | −0.6 | 85.2 | 56.8 |
| ledger, lr 1e-4 | 192 | 84.7 | 5.0 | 83.3 | +3.5 | −2.9 | 81.5 | 90.9 |
| ledger | 192 | 95.3 | 0 | 80.0 | +1.6 | −5.6 | 25.9 | 61.4 |
| + **capital** anchors (2/16 slots) | 192 | 94.7 | **76.7** | **93.3** | **+7.4** | **+7.2** | **94.4** | 88.6 |
| + author anchors (never evaluated) | 192 | 90.7 | 0 | 80.0 | +2.1 | −4.1 | 79.6 | 88.6 |
| + general-text anchors | 192 | 96.7 | 0 | 90.0 | +2.1 | −4.8 | 27.8 | 54.5 |
| + KL-to-base 0.1 (general text) | 320 | 90.7 | 0 | 86.7 | +1.6 | −5.1 | 63.0 | 84.1 |
| + KL-to-base 0.5 | 320 | **97.3** | 0 | 93.3 | +1.8 | −4.3 | 85.2 | 77.3 |
| + KL-to-base 2 | 320 | 94.0 | 0 | 83.3 | +1.5 | −5.3 | 64.8 | 86.4 |
| + L2 to base (AdamW decay 1) | 192 | 90.7 | 3.3 | 76.7 | +1.9 | −5.9 | 50.0 | 90.9 |
| + L2 to base (decay 10) | 192 | 77.3 | 6.7 | 96.7 | +4.2 | −2.6 | 77.8 | 88.6 |
| persistent Adam (no reset) | 192 | 76.7 | 0 | 60.0 | +0.7 | −8.8 | 20.4 | 72.7 |

What it shows:

1. **The 100% → ~0% collapse of capitals is mostly not erasure.** With ledger
   replay the truth still wins the cloze sentence (80–97%) and still beats every
   other real capital in the QA format (within margin stays positive). What
   flips is the shift margin: in QA format the model now prefers *invented
   stream city names* ("Japan → Neizaka"). The stream taught "a question whose
   answer is a city → an invented name", and that output prior overrides real
   capitals. It happens even at lr 3e-5, where the stream itself is barely
   learned. In the audit's terms these facts went from *held* to *latent*:
   recognised, not recalled. Naive fine-tuning is different: there the within
   margin turns negative and cloze rank falls to 37–50%, so that is real damage.
2. **Only anchors of the same answer type undo it.** Replaying other known
   capitals restores held-out capitals to 77% and the shift margin to +7.2.
   Out-of-type guardrails (author anchors, KL on general text, L2) protect
   chemical symbols and antonyms but leave capitals at 0%. General-text anchors
   protect nothing measurable.
3. **KL-to-base at 0.5 gives the best stream retention (97%)** and keeps
   out-of-domain facts at 77–85%, for 1.7× the compute. It does not fix the
   same-type prior shift.
4. Persistent Adam moments across updates are worse on every axis than
   resetting per update.

Practical rule from this run: when writing facts of an answer type the model
already knows (places, people, dates), replay a small pool of *known* facts of
the same type; use KL-to-base for everything else.

## 0c. Real model, Experiment 2: the kill test on Qwen3-1.7B (single seed)

Same protocol as §0b on Qwen3-1.7B: 200 events with two-hop structure
(237 updates), lr 3e-4, one stream seed, so this is **preliminary**. "Wall s / upd" is
measured on one RTX 4090 with three jobs sharing it, so compare it within the table only.
Before training: capitals 1-shot 100%, cloze 100%, within +16.9, shift +46.3;
symbols 100%; antonyms 100%. Reproduce: `experiments/gpu_queue.txt`, ids `e2*`, `e1x*`, `e1y*`.

| arm | fwd-eq / upd | wall s / upd | retention AUC | final retention | stale % | capitals 1-shot | capitals cloze | within | shift | symbols | antonyms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| naive | 192 | 0.82 | 9.7 | 9 | 1 | 0 | 39 | −3.1 | −10.8 | 8 | 48 |
| replay (buffer) | 192 | 0.84 | 77.3 | 80 | **10** | 0 | 39 | −0.7 | −8.3 | 3 | 86 |
| ledger | 192 | 0.89 | 91.3 | 95 | 0 | 0 | 39 | −1.8 | −11.0 | 13 | 91 |
| ledger_loss | 234 | 1.27 | 93.5 | 93 | 0 | 0 | 39 | −2.9 | −11.0 | 8 | 88 |
| verified | 412 | 2.27 | 93.8 | 95 | 0 | 0 | 65 | +1.5 | −8.1 | 22 | 83 |
| **ledger, 9 steps** (compute-matched to verified) | 432 | 2.00 | **96.6** | 96 | 0 | 0 | 39 | −3.8 | −13.9 | **0** | **0** |
| ledger, lr 1e-4 | 192 | 0.83 | 83.6 | 89 | 0 | 52 | 87 | +7.2 | +2.1 | **93** | **91** |
| ledger + **capital anchors** | 192 | 0.80 | 89.1 | 92 | 0 | **92** | **97** | **+11.9** | **+10.5** | 68 | 91 |
| ledger + KL-to-base 0.5 (general text) | 320 | 1.59* | 90.9 | 90 | 0 | 0 | 81 | +2.8 | −5.0 | 63 | **97** |

\* ran alone on the GPU, so its wall time is not comparable with the others.
Every run's scalars: [`results/real/summary.csv`](results/real/summary.csv); every
locality column: [`results/real/locality.md`](results/real/locality.md).

What it shows:

1. **The kill rule fires on the real model too.** At equal compute, plain ledger
   replay with more steps beats verified on retention (96.6 vs 93.8 AUC), and
   ledger_loss matches verified (93.5) at 57% of its compute.
2. **But the extra steps are not free: they destroy locality.** The 9-step arm takes
   symbols and antonyms from 100% to 0%. Verified keeps more locality than any
   other lr-3e-4 arm without anchors (capitals cloze 65 vs 39, within margin positive).
   That is one seed and a small effect; it is the one claim in favour of margins
   that survives, and it needs replication before anyone relies on it.
3. **Learning rate and same-type anchors dominate everything else** (KL-to-base 0.5,
   the best 0.6B guardrail, repeats its 0.6B pattern on 1.7B: out-of-type facts
   kept at 63–97%, capitals still 0%). lr 1e-4 keeps
   symbols and antonyms at 91–93% and half the capitals, for 8 AUC points of retention.
   Capital anchors keep capitals at 92% with the same compute as plain ledger.
   Both effects are far larger than any difference between schedulers.
4. Buffer replay leaves 10% of answers **stale** (the old value of an overwritten
   fact). That is the failure a ledger exists to prevent, and every ledger arm has 0%.
5. Five quite different arms (naive included) land on exactly 39 for capitals cloze.
   That looks like a shared collapse state rather than five independent measurements.
   Per-fact cloze results are not saved yet, so this is not confirmed; treat 39 as a floor.

## 0d. Real model, Experiment 3: weights versus retrieval (single seed)

Same 1.7B runs (**single seed**). After training, the same facts are queried three ways:
**1-hop** (a fact that was written), **2-hop** ("In what city does the friend of X
live?", where "X's friend is Y" and "Y lives in C" were written as separate facts),
and **synthesis** (a question whose answer needs several facts combined, for
example counting). Readers: the trained weights alone, or the *base* model
with facts from the ledger in its prompt: `entity` (facts naming the subject),
`iterative` (entity lookup, then a second lookup on the answer), `bm25` (top 8
by BM25), or `full` (the whole ledger). Reproduce: `vcon/rag.py`, `--rag-eval`.

| reader (Qwen3-1.7B) | 1-hop | 2-hop | synthesis | prompt tokens | ms / query |
|---|---|---|---|---|---|
| base model, no context | 0 | 0 | 0 | 28 | 31 |
| weights: ledger | 95.0 | 9.7 | 0 | 28 | 27 |
| weights: ledger, 9 steps | 96.7 | 3.2 | 0 | 28 | — |
| weights: verified | 95.8 | 6.5 | 0 | 28 | — |
| weights: ledger_loss | 91.7 | 3.2 | 9.1 | 28 | — |
| base + entity retrieval | 95.8 | 0 | 0 | 53 | 32 |
| base + **iterative** retrieval | 95.8 | **96.8** | 0 | 58 | 32 |
| base + BM25 top-8 | 95.8 | 6.5 | **90.9** | 140 | 31 |
| base + whole ledger in context | 82.5 | 22.6 | 63.6 | 2,337 | 193 |
| **weights trained on the composed fact too** (`--derive-2hop`) | 92.5 | **80.6** | 0 | 28 | 23 |

(31 two-hop and 11 synthesis queries, so one query is 3.2 and 9.1 points respectively.)

What it shows:

1. **On 1-hop recall, weights and retrieval tie** (92–97% either way). The weights answer
   with half the prompt and no retrieval step.
2. **Weights do not compose.** A model that has learned both "X's friend is Y" and
   "Y lives in C" answers "where does X's friend live?" 3–10% of the time. One extra
   lookup in a retriever gets 97%. This matches the known "two-hop curse" of fine-tuned
   facts (see PRIOR_WORK).
3. **Writing the composed fact itself fixes 2-hop (81%)**, at a price: 37 more writes, and
   on this run the extra writes cost locality (antonyms 66% vs 91%, capitals cloze 29).
   So a ledger can *derive* new facts and write them, but every derived write
   is one more chance to damage the model.
4. **Synthesis needs retrieval.** No weight-trained arm does better than 1 in 11; BM25 retrieval
   gets 10 in 11.
5. **Stuffing the whole ledger into the prompt is the worst retrieval option.** It is 40× the
   tokens and 6× the latency of targeted retrieval, and less accurate on all three query kinds.

Practical reading: put a fact in the weights when it is asked about directly and
often; serve compositions and aggregates from the ledger at query time. The ledger
is the source of truth either way, which is the part of this project that
holds up best.

## 1. Final grid (test streams 0, 1, 2)

Tracks:
* **main**: default budget.
* **scarce**: rehearsal slots cut from 8 to 2 per step.
* **anchor**: 2 of 16 slots per step replay base facts from a pool disjoint
  from the locality set.


### anchor

| method | seeds | Retention@1000 | Retention AUC | Stale answers | Overwrite acc. | Locality | extra fwd / update |
|---|---|---|---|---|---|---|---|
| verified_a2 | 3 | 83.9 ± 2.1 | 89.6 ± 0.3 | 0.3 ± 0.1 | 87.3 ± 2.3 | 28.4 ± 4.2 | 278 |
| ledger_a2 | 3 | 83.2 ± 0.3 | 88.3 ± 0.5 | 0.7 ± 0.3 | 85.0 ± 1.6 | 29.2 ± 6.5 | 0 |

### main

| method | seeds | Retention@1000 | Retention AUC | Stale answers | Overwrite acc. | Locality | extra fwd / update |
|---|---|---|---|---|---|---|---|
| verified | 3 | 81.1 ± 2.8 | 87.6 ± 1.5 | 0.1 ± 0.1 | 85.1 ± 0.4 | 8.0 ± 2.1 | 278 |
| ledger | 3 | 77.7 ± 1.6 | 84.9 ± 1.2 | 0.7 ± 0.3 | 77.8 ± 3.0 | 8.2 ± 2.5 | 0 |
| replay | 3 | 66.0 ± 1.3 | 74.6 ± 2.7 | 8.2 ± 0.6 | 50.4 ± 2.9 | 10.8 ± 3.5 | 0 |
| sm2 | 3 | 53.9 ± 3.3 | 67.3 ± 2.6 | 7.1 ± 1.6 | 44.1 ± 4.8 | 7.2 ± 1.3 | 32 |
| surprise | 3 | 18.0 ± 2.0 | 30.9 ± 3.4 | 2.2 ± 0.3 | 16.9 ± 1.0 | 5.6 ± 1.7 | 37 |
| self | 3 | 10.1 ± 0.8 | 30.0 ± 1.0 | 1.6 ± 0.8 | 10.3 ± 1.1 | 4.2 ± 0.8 | 32 |
| naive | 3 | 8.3 ± 4.8 | 15.9 ± 4.3 | 1.5 ± 1.0 | 7.3 ± 3.7 | 5.5 ± 2.4 | 0 |

### scarce

| method | seeds | Retention@1000 | Retention AUC | Stale answers | Overwrite acc. | Locality | extra fwd / update |
|---|---|---|---|---|---|---|---|
| verified_gain_r2 | 3 | 25.6 ± 2.2 | 41.1 ± 2.4 | 1.5 ± 0.1 | 28.2 ± 1.8 | 7.6 ± 2.1 | 256 |
| verified_r2 | 3 | 24.1 ± 2.9 | 40.4 ± 1.9 | 1.5 ± 0.5 | 25.9 ± 3.2 | 6.8 ± 1.6 | 256 |
| ledger_r2 | 3 | 24.7 ± 2.3 | 38.2 ± 0.4 | 1.6 ± 0.3 | 24.2 ± 3.1 | 8.2 ± 3.3 | 0 |

* verified − ledger (AUC, paired over 3 seeds): +2.7 pts, range [+2.3, +3.3]
* ledger − replay (AUC, paired over 3 seeds): +10.2 pts, range [+8.5, +11.9]
* verified_r2 − ledger_r2 (AUC, paired over 3 seeds): +2.2 pts, range [+0.6, +3.7]
* verified_gain_r2 − ledger_r2 (AUC, paired over 3 seeds): +3.0 pts, range [+1.0, +5.5]
* ledger_a2 − ledger (AUC, paired over 3 seeds): +3.4 pts, range [+3.0, +4.2]
* verified_a2 − verified (AUC, paired over 3 seeds): +2.0 pts, range [+0.6, +3.2]

## 2. Tuning sweep (separate stream seed 100, single seed: used to pick defaults)

`_nc` means no stale-contrast loss and `_c` means with it. The schedules are
`sampled` (risk-weighted sampling), `greedy` (top-risk), `uniform`, and `sketch`
(count-sketch margin prediction, d=4096).

| method | N | seeds | retention | stale_rate | overwrite_acc | locality | two_hop | acquisition | retention AUC | extra fwd/update |
|---|---|---|---|---|---|---|---|---|---|---|
| v_sketch_nc | 1000 | 1 | 76.0 | 0.2 | 79.5 | 10.2 | 6.0 | 99.1 | 82.0 | 278 |
| ledger | 1000 | 1 | 75.1 | 0.7 | 77.4 | 11.0 | 4.8 | 98.6 | 79.9 | 0 |
| v_sampled_nc | 1000 | 1 | 74.9 | 0.3 | 82.6 | 9.8 | 8.4 | 99.1 | 81.9 | 278 |
| v_probe96_nc | 1000 | 1 | 74.7 | 0.5 | 78.3 | 10.0 | 7.2 | 98.4 | 81.1 | 512 |
| v_sampled_c | 1000 | 1 | 73.1 | 0.2 | 76.7 | 9.2 | 9.6 | 98.7 | 79.3 | 298 |
| v_alpha2_nc | 1000 | 1 | 72.6 | 0.5 | 75.7 | 12.0 | 6.0 | 98.9 | 81.0 | 278 |
| v_uniform_nc | 1000 | 1 | 71.7 | 1.2 | 73.1 | 12.8 | 6.0 | 98.5 | 80.8 | 263 |
| v_floor03_nc | 1000 | 1 | 71.7 | 0.4 | 73.1 | 10.2 | 3.6 | 98.4 | 81.1 | 278 |
| v_greedy_nc | 1000 | 1 | 70.6 | 0.1 | 78.3 | 11.2 | 7.2 | 98.9 | 75.3 | 280 |


## 3. First 1000-update runs (stream 0, single seed, older defaults)

Kept because they show the effect of the stale-contrast loss and the forms option.

| method | N | seeds | retention | stale_rate | overwrite_acc | locality | two_hop | acquisition | retention AUC | extra fwd/update |
|---|---|---|---|---|---|---|---|---|---|---|
| ledger | 1000 | 1 | 78.0 | 0.5 | 78.1 | 8.5 | 4.8 | 99.4 | 85.8 | 0 |
| verified_nocontrast | 1000 | 1 | 77.3 | 0.1 | 83.4 | 7.2 | 6.0 | 99.2 | 81.7 | 279 |
| verified_varied_uniform | 1000 | 1 | 74.6 | 0.1 | 77.4 | 8.5 | 3.6 | 98.6 | 83.1 | 273 |
| verified_varied | 1000 | 1 | 72.6 | 0.1 | 76.7 | 8.8 | 4.8 | 98.9 | 80.2 | 292 |
| verified | 1000 | 1 | 71.4 | 0.1 | 75.1 | 8.2 | 8.3 | 98.2 | 77.0 | 293 |
| replay | 1000 | 1 | 66.6 | 7.3 | 54.1 | 9.8 | 3.6 | 99.8 | 75.1 | 0 |
| naive | 1000 | 1 | 10.3 | 1.3 | 9.9 | 6.8 | 8.3 | 97.9 | 17.3 | 0 |
| self | 1000 | 1 | 7.0 | 1.0 | 7.8 | 4.5 | 6.0 | 93.5 | 27.7 | 32 |

## 4. Interference-sketch fidelity

Pearson correlation between predicted and actual margin change of 192 fact
panels after h updates. `exact` uses the exact first-order term ⟨∇m, Δθ⟩; dNNN
uses count sketches of dimension NNN.

| horizon | n | lost | exact | d=256 | d=1024 | d=4096 | d=16384 |
|---|---|---|---|---|---|---|---|
| h1 | 192 | 0 | 0.98 | 0.40 | 0.58 | 0.76 | 0.91 |
| h5 | 192 | 7 | 0.90 | 0.41 | 0.58 | 0.71 | 0.81 |
| h20 | 192 | 10 | 0.92 | 0.33 | 0.47 | 0.69 | 0.86 |

Lost-fact AUC: margin alone 0.64–0.68; margin + exact prediction 0.84–0.86. Only
7–10 facts were lost in the panel, so this needs a bigger panel.

## 5. Real model, first look (Qwen3-0.6B + LoRA r16, Adam lr 3e-4, CPU, 6 updates)

The base model answered 62/66 capitals correctly under a one-shot QA format. 31
are held out for locality and 31 can serve as anchors.

| run | new-fact retention | capitals kept (locality) |
|---|---|---|
| ledger replay, no anchors | 60% | **3%** |
| ledger replay, 2 anchor slots of 16 | 60% | **61%** |

Without anchors, after 6 updates the model answers "capital of China?" with
"Shanrou" and "capital of Nepal?" with "Kavai": invented-sounding names like the
ones it was trained on. With anchors it answers Beijing and Buenos Aires again.

Tiny sample. Superseded by the GPU runs in §0b–§0d (100–237 updates, 0.6B and 1.7B, single seed each).

## 6. Honest caveats

* TinyGPT rows: 3 seeds, paired differences with their range across seeds.
  Real-model rows (§0b–§0d): **one stream seed each**. Differences of a few points
  between real-model arms are within what a second seed could reverse.
* `verified` uses about 2× the total compute of `ledger` per update. At equal total
  compute it loses (§0, §0c); the §1 comparison is at equal *training* budget only.
* Every method damages pretrained knowledge. On TinyGPT at 1,000 updates locality is
  about 9% (26–32% with anchors). On Qwen3, same-type anchors or a lower learning
  rate are needed to keep known facts of the stream's answer type.
* The world is invented, the real models are small (0.6B, 1.7B), LoRA only, one
  learning-rate schedule. Two-hop and synthesis use 31 and 11 queries.
* Per-fact cloze results were not saved for the real-model runs (§0c item 5).
