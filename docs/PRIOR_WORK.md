# Prior work and what is different here

An honest map of what already exists, so nobody has to wonder whether this
repository is reinventing something.

## Replay scheduling for language models

| Work | What it schedules over | Signal | Handles facts that change? |
|---|---|---|---|
| SRT — *Spaced Repetition Training* (2608.17530) | stored training examples | per-example perplexity → SM-2 intervals | no |
| FOREVER (2601.03938) | stored examples | Ebbinghaus curve on "model time" (‖Δθ‖) | no |
| SuRe (2511.22367) | stored sequences | surprise (NLL) at storage time | no |
| MSSR (2603.09892), CAMR (2610.36734) | stored examples | memory-aware / compatibility scores | no |
| MIR (Aljundi 2019) | stored examples | look-ahead interference (virtual SGD step) | no |
| **this repo** | **ledger keys** | **recognition margin vs stale values + sketched interference** | **yes — rehearses only current truth, contrasts stale values** |

## Self-generated replay

| Work | Verified? |
|---|---|
| Self-Synthesized Rehearsal (2403.01244) | no — synthetic instances refined by the latest model |
| Self-generated replay (2605.26097) | no |
| On-policy replay (2605.29495) | no |
| SDFT (2601.19897) | no external check; teacher is the model with the demo in context |
| **this repo** | **yes — every self-generated target is checked against the ledger; failures become corrections** |

The theory (THEORY.md §5) shows why this matters: without an external check,
a wrong belief that is replayed is reinforced, so "not known" becomes an
absorbing state.

## Knowledge editing

Locate-then-edit (ROME, MEMIT, AlphaEdit 2410.02355), memory-based editors
(WISE 2405.14768, MEMOIR 2506.07899, UltraEdit 2505.14679) and many 2026
follow-ups write facts into specific weights. They are complementary: any editor
can be used as the "write" step of a consolidator, and the ledger, probes and
scorecard here evaluate them on the same stream. Most editing benchmarks apply
edits in bulk and score recall and paraphrase; this benchmark is strictly
sequential and scores overwrites, stale answers and composition.

## Continual-learning measurement

- *Can a Language Model Continually Learn Facts in its Weights?* (2607.11020):
  the sequential, one-fact-at-a-time protocol this benchmark extends from 20 to
  1,000 updates, adding overwrites and a stale-rate metric.
- *The Future of Facts* (2605.27564): verification is learned before generation,
  survives forgetting better, and edited models can verify both old and new
  values — the "multi-verse" state that the stale-contrast loss targets.
- *Spurious Forgetting* (2501.13453): much forgetting is recoverable, which is
  what the "latent" state in the margin taxonomy captures.

## What is new here

1. A **ledger** as the unit of continual learning, with supersession, so replay
   cannot re-teach stale facts.
2. The **recognition margin against stale values** as the per-fact state
   variable, which detects both fading memories and the multi-verse state.
3. **Interference sketches**: a constant-cost per-key prediction of which facts the
   next update will damage, by random projection of margin gradients.
4. A **stale-contrast hinge** that removes old values and then switches itself off.
5. A **closed-form retention model** (THEORY.md §5) with falsifiable predictions,
   and a benchmark built to test them.
6. Packaging as tools that work on any fine-tune: a judge-free forgetting audit
   and a training callback.
