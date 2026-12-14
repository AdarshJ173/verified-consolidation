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

## Work this repository overlaps with, and must be read against

An external review pointed out that the method, stripped of framing, is
**truth-maintained experience replay over a key-value store**, and that each
ingredient has close prior art. This section lists it plainly.

- **Continual knowledge learning with overwrites.** *Towards Continual Knowledge
  Learning of Language Models* (Jang et al., ICLR 2022) defines retaining,
  updating and acquiring knowledge as separate axes; *TemporalWiki* (Jang et al.,
  EMNLP 2022) builds a benchmark from Wikipedia diffs. Our benchmark measures the
  same three axes on an invented world, which removes contamination but also
  realism.
- **Sequential edits and multi-hop questions.** *MQuAKE* (Zhong et al., EMNLP
  2023) shows that edited facts rarely propagate to multi-hop questions and that
  a memory-based method (MeLLo) that reads edits from a store beats weight
  editors on them. This is the same question as our Experiment 3 (weights vs
  reading the ledger).
- **Facts learned separately do not compose.** *The Two-Hop Curse* (Balesni et
  al., 2024) finds that models fine-tuned on A→B and B→C separately answer A→C
  at chance without chain-of-thought, while doing it when both facts are in
  context; the *Reversal Curse* (Berglund et al., 2023) is the one-hop analogue.
  Our Experiment 3 reproduces the two-hop result on Qwen3-1.7B with LoRA (3–10%
  from weights vs 97% from two-step retrieval).
- **Edits kept outside the weights.** *SERAC* (Mitchell et al., ICML 2022)
  stores edits in an explicit memory with a scope classifier and a counterfactual
  model; *GRACE* (Hartvigsen et al., NeurIPS 2023) keeps a codebook of edited
  activations; *MELO* (Yu et al., AAAI 2024) routes to LoRA blocks per edit.
  These are the strongest arguments that a store, not the weights, should hold
  fast-changing facts.
- **Locate-then-edit and lifelong editors.** ROME, MEMIT (Meng et al. 2022,
  2023), AlphaEdit (Fang et al., ICLR 2025, null-space constrained edits) and
  WISE (Wang et al., NeurIPS 2024, side memory) are the reference points for
  sequential editing at scale; we do not compare against them yet.
- **Gradient projection for selection.** TRAK (Park et al., ICML 2023) and LESS
  (Xia et al., ICML 2024) project per-example gradients with random projections to
  estimate inner products for attribution and data selection, the same estimator
  as our interference sketch (THEORY §3).
- **Prioritising examples near the decision boundary.** Forgetting events
  (Toneva et al., ICLR 2019), Dataset Cartography (Swayamdipta et al., EMNLP 2020),
  ASER (Shim et al., AAAI 2021) and RHO-LOSS (Mindermann et al., ICML 2022) all
  select examples by how learnable-but-not-yet-learned they are; our `r(1 − r)`
  gain weighting (THEORY §7.2) is one more instance. `ledger_loss` in this repo
  is the RHO-LOSS-style baseline (replay sampled by current loss on ledger truth).
- **Anchoring to the old model.** Dark Experience Replay / DER++ (Buzzega et
  al., NeurIPS 2020) replays stored logits; KL-to-reference regularisation is the
  default guardrail in LLM post-training; Ibrahim et al. (2024) show that a small
  replay share of the original pretraining distribution plus learning-rate
  re-warming is enough to continue pretraining without forgetting. Our `distill`,
  `--kl-weight` and `--anchor` options are these baselines.
- **Model collapse.** Shumailov et al. (Nature 2024) and Gerstgrasser et al.
  (2024): recursive training on model outputs degrades unless real data is kept.
  Our self-rehearsal result is a small, controlled instance.

## What is (and is not) new here

Not new: replay, truth stores, gradient sketches, boundary prioritisation, KL
anchoring. Each is cited above. What this repository adds is narrower:

1. **A contamination-proof, judge-free benchmark** that scores overwrites, stale
   beliefs, locality and 2-hop composition at equal (and reported) compute, with
   all baselines including ledger-backed versions of SM-2 and loss scheduling.
2. **`vcon audit`**: the recognition margin against stale values and
   distractors, the held / fragile / latent / stale / lost taxonomy, and a CI gate
   whose diff excludes rewritten facts so new writes cannot hide collateral damage.
3. **Measured negative results** (THEORY §7, RESULTS.md): verification does not
   change targets once a ledger exists; contrast against stale values hurts;
   greedy highest-risk replay fails; sketches are not worth their memory; and at
   equal total compute, margin-scheduled replay loses to plain ledger replay
   with more steps (RESULTS §0, §0c).
4. **A diagnosis of real-model collateral forgetting** (RESULTS §0b): after a
   stream of invented facts, known facts of the same answer type mostly become
   *latent* (the truth still wins a cloze sentence and beats real alternatives)
   because the output prior shifted toward stream values, and replaying a few
   known facts of the same type undoes it where KL, L2 and general-text replay
   do not. Single seed so far.
