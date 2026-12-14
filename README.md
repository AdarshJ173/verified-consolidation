# verified-consolidation (`vcon`)

**Paper:** [*Auditing What a Language Model Knows Against a Ledger of Truth*](https://adarshj173.github.io/verified-consolidation/) · [PDF](paper/paper.pdf) · sources in [`paper/`](paper/)

**Check, fact by fact, what a language model still knows after you fine-tune it,
and fail the release when something it knew has quietly broken.**

## In plain words

You fine-tune a model to teach it new facts: a new CEO, a moved office, this
quarter's prices. Training on the new facts quietly damages old ones. The model
gives no warning. It keeps answering confidently, sometimes with a value that
*used to be* true. Loss curves and benchmark scores do not show it.

`vcon` keeps a **ledger**: an append-only, hash-chained record of what is true and
since when. It then **audits** a model against that ledger. Every fact is asked
in wordings the model was never trained on, and each fact gets one of five states:

| state | meaning |
|---|---|
| `held` | answered correctly, with a clear margin |
| `fragile` | answered correctly, but the next update may flip it |
| `latent` | not answered, but the model still ranks the truth above every alternative |
| `stale` | the model gives a value the ledger has since overwritten |
| `lost` | none of the above |

The audit writes a JSON report and can act as a CI gate. No LLM judge is involved:
the ledger is the only source of truth.

The repo also has a benchmark for *writing* facts into weights, and eleven
methods for doing it under one interface with honest compute accounting. Running
them taught us things we did not expect; see the findings below.

**Use it if** you fine-tune or continually update a model on facts that change
(products, policies, people, prices) and need to know what broke. Labs can use
it as a regression test for knowledge across checkpoints.

**Do not use it as** a replacement for retrieval. On our tests, retrieval beats
weights on anything that needs two facts combined (below). Use weights for facts
asked about directly and often, and keep the ledger as the source of truth either way.

## Findings

All numbers are from [`RESULTS.md`](RESULTS.md), including the ones that went
against our original idea. **TinyGPT results use 3 test seeds. Every Qwen3 (real-model)
result is a single seed: treat it as preliminary.**

**1. A simple method wins at equal compute.** We built `verified`, which spends
compute probing the model and rehearses the facts closest to flipping. Plain
uniform replay of current ledger truth wins once it gets the same compute as
extra training steps instead:

| retention AUC | TinyGPT, 1,000 updates, 3 seeds | Qwen3-1.7B + LoRA, 237 updates, 1 seed |
|---|---|---|
| ledger replay, compute-matched (more steps) | **96.5** | **96.6** |
| verified (margin-scheduled) | 87.6 | 93.8 |
| ledger_loss (replay ∝ loss, about half the compute) | 87.9 | 93.5 |
| ledger replay, base compute | 84.9 | 91.3 |
| naive fine-tuning | 15.9 | 9.7 |

Margins remain useful as a *measurement* (the audit), not as a training scheduler.
One caveat on the 1.7B model: the extra steps took chemical symbols and antonyms the
model knew from 100% to 0%, while `verified` kept more of them. That is the one
result in margins' favour, and it needs more seeds.

**2. On a real model, most "forgetting" of known facts is a shifted answer prior, not erasure** (Qwen3-0.6B and 1.7B, single seed each).
After 100 updates of invented facts with ledger replay, Qwen3-0.6B answers 0% of held-out
world capitals, yet still ranks the true capital first in a cloze sentence 80–97% of the
time. The stream taught it that "a city question gets an invented name". The audit calls
these facts `latent`. Replaying a few *known facts of the same answer type* restores them
(0% → 77% on 0.6B, 92% on 1.7B). KL-to-base, L2 to base and general-text replay do not.
A lower learning rate (1e-4) protects most known facts, at some cost in learning new ones.

**3. Weights and retrieval are good at different things.** Qwen3-1.7B, single seed, same facts:
the fine-tuned weights, or the base model reading facts retrieved from the ledger.

| reader | 1-hop | 2-hop | synthesis | prompt tokens |
|---|---|---|---|---|
| fine-tuned weights | 95.0 | 9.7 | 0 | 28 |
| base + entity lookup, then a second lookup | 95.8 | **96.8** | 0 | 58 |
| base + BM25 top-8 | 95.8 | 6.5 | **90.9** | 140 |
| base + whole ledger in the prompt | 82.5 | 22.6 | 63.6 | 2,337 |

Weights do not compose two facts they learned separately. Writing the composed fact
explicitly lifts 2-hop to 81%, but the extra writes damaged more known facts.

**4. Things that did not work:** EWC and distillation to the previous model (both end
near naive fine-tuning after 1,000 overwrites); training on the model's own unchecked
answers (10.1% retention vs 8.3% for naive); "most at risk first" rehearsal order;
pushing down stale values; buffer replay without a ledger (8–10% of answers stale,
against at most 1% with a ledger).

## Install

```bash
pip install -e ".[hf]"          # Python, PyTorch, transformers + peft
# optional Rust core (faster ledger and memory index; same results):
pip install maturin && (cd crates/vcon-py && maturin build --release -o dist && pip install dist/*.whl)
```

## Use it

### 1. Audit any model against facts you care about

You need a ledger (JSONL, one fact change per line) and a templates file with
separate wordings for testing and for training. See [`examples/company/`](examples/company/).

```bash
vcon audit --model hf:Qwen/Qwen3-0.6B \
  --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
  --out audit.json
# facts=… retention=… stale_rate=… mean_margin=…  [held=… fragile=… latent=… stale=… lost=…]
```

Answer matching is exact by default (case and punctuation ignored). The templates
file can add aliases (`"Porto": ["Oporto"]`) and a per-relation `match` of
`prefix`, `contains` or `regex`. For chat models add `--chat` (chat template,
thinking off), or `--readout mcq` to score lettered options without generating.

### 2. Gate a release

```bash
vcon audit --model hf:Qwen/Qwen3-0.6B --adapter runs/company/model \
  --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
  --baseline audit-before.json --max-drop 0.02 --max-stale 0
# exit code 1 if facts whose truth did not change got worse, or any stale answer appears
```

Only facts whose truth is unchanged between the two audits are compared, so new
writes cannot hide collateral damage. A ready-made GitHub Actions job is in
[`examples/ci/vcon-gate.yml`](examples/ci/vcon-gate.yml).

### 3. Watch forgetting during any fine-tune

```python
from vcon.integrations.hf_trainer import LedgerAuditCallback
cb = LedgerAuditCallback(ledger, schema, tokenizer, every_n_steps=200,
                         stop_if_retention_below=0.9)
Trainer(..., callbacks=[cb]).train()   # logs vcon/retention, vcon/stale_rate, vcon/held, ...
```

A complete runnable script is [`examples/trainer_audit.py`](examples/trainer_audit.py)
(`--tiny` runs offline in seconds).

### 4. Write new facts in

```bash
vcon consolidate --model hf:Qwen/Qwen3-0.6B --lora-r 16 --optimizer adam --lr 1e-4 \
  --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
  --since 1 --anchor 2 --out runs/company
```

Events with `t <= since` are treated as already known. The default method is
uniform ledger replay. `--anchor 2` spends 2 of 16 rehearsal slots on old facts,
which is what protected known facts of the same type in our runs. Add `--steps`
if you have compute to spare, or `--kl-weight 0.5` to protect unrelated knowledge.

### 5. Run the benchmark or add a method

```bash
vcon bench --method ledger --events 1000   # naive replay sm2 surprise self ledger ledger_loss
vcon report results/*.json                 # ledger_sm2 verified ewc distill
python experiments/real_model.py --help    # the Qwen3 experiments (GPU)
```

A new method subclasses `vcon.consolidate.Consolidator` and overrides `select`.
The harness handles the stream, the budget, the probes, the scorecard and compute
accounting in forward-pass equivalents, so methods compare at equal cost.

## How the audit measures a fact

* **Held-out wording.** Questions used for the audit never appear in training, so a
  fact counts as known only if the model recalls it when asked differently.
* **Margin.** `log p(truth) − max log p(competitor)`. The competitors are values that
  used to be true plus same-type distractors. A margin near zero means the fact is
  about to flip. A margin below zero with an old value on top means the model still
  believes the old value.
* **Time travel.** `--at t` audits truth as of ledger time `t`, so the "before" audit
  is fair to the old model.
* **Rust core.** The ledger and memory index are also implemented in Rust (`crates/`)
  with byte-identical hashes; over 1M facts, appends are 2.2× faster and lookups 4.5×
  faster. [Benchmarks](crates/README.md).

## Docs

* [`RESULTS.md`](RESULTS.md): every experiment, including the ones that failed
* [`docs/THEORY.md`](docs/THEORY.md): the margin model and what it does and does not predict
* [`docs/DESIGN.md`](docs/DESIGN.md): architecture and invariants
* [`docs/PRIOR_WORK.md`](docs/PRIOR_WORK.md): knowledge editing, replay, retrieval, and what here is and is not new
* [`CONTRIBUTING.md`](CONTRIBUTING.md): how to add a method or a result (equal-compute rule)
* [`CITATION.cff`](CITATION.cff): how to cite

## Status

* Tested on CPU and in CI (`pytest`, `cargo test`). Real-model results use Qwen3-0.6B and
  1.7B with LoRA on one RTX 4090, one seed each.
* Not done in v0.1.0: multi-seed confirmation of the real-model findings, models above 2B,
  and comparisons with knowledge editors (AlphaEdit, WISE).

License: Apache-2.0.
