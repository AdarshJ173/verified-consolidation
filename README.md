# verified-consolidation

**Write new facts into a language model's weights without wrecking the old ones,
and check exactly what it still knows.**

Models are frozen after training. Each new fact you fine-tune in damages
facts already there. The model gives no warning: it keeps answering
confidently, sometimes with a value that *used to be* true. In our own runs,
plain fine-tuning keeps 8% of 1,000 sequentially written facts, and 6 updates
to Qwen3-0.6B were enough to visibly disturb facts it already knew.

`vcon` has four parts:

| part | what it does |
|---|---|
| **Ledger** | An append-only, hash-chained, time-indexed record of what is true. It answers *what is true now*, *what used to be true* and *what was true at time t*. The model is never the source of truth. |
| **Audit** | A per-fact check of a model against the ledger, using question wordings the model was never trained on. Each fact gets a state: `held` / `fragile` / `latent` / `stale` / `lost`. The output is a JSON report and a CI gate that fails the release when facts regress. No LLM judge. |
| **Consolidator** | Writes new facts with a fixed training budget. It spends part of each update rehearsing old facts, using targets checked against the ledger. Seven methods share one interface, so comparisons are fair. |
| **Benchmark** | The *Consolidation Speedrun*: an invented world that no model has seen, plus a stream of 1,000 changes. It runs on a laptop CPU and gives one headline number (Retention@1000) at equal compute. |

## Headline: at equal total compute, plain ledger replay wins

> **Kill test ([RESULTS §0](RESULTS.md)).** Give uniform replay of current ledger
> truth the compute that margin-scheduled `verified` spends on probing (9 training
> steps instead of 4 per update, 432 vs ~438 forward-equivalents) and it reaches
> **96.5 retention AUC vs 87.6**, ahead on every test seed. Loss- and SM-2-scheduled
> ledger replay match `verified` at half its cost. The margin machinery is kept as a
> *measurement* (`vcon audit`), not as a training scheduler.

## Results at equal *training* budget (TinyGPT, 1.8M params, CPU, 1,000 sequential updates)

This was the original comparison. It holds training examples fixed but not total compute, so read it together with the kill test above.

Mean ± std over 3 test streams. AUC is mean retention across the run. Stale means answering a value the ledger has since overwritten.

| method | Retention@1000 | Retention AUC | stale answers | extra forward passes / update |
|---|---|---|---|---|
| verified (margin-scheduled) | 81.1 ± 2.8 | 87.6 ± 1.5 | 0.1% | 278 |
| ledger replay (current truth, uniform) | 77.7 ± 1.6 | 84.9 ± 1.2 | 0.7% | 0 |
| buffer replay | 66.0 ± 1.3 | 74.6 ± 2.7 | 8.2% | 0 |
| spaced repetition (SM-2) | 53.9 ± 3.3 | 67.3 ± 2.6 | 7.1% | 32 |
| surprise-prioritised replay | 18.0 ± 2.0 | 30.9 ± 3.4 | 2.2% | 37 |
| unchecked self-rehearsal | 10.1 ± 0.8 | 30.0 ± 1.0 | 1.6% | 32 |
| naive fine-tuning | 8.3 ± 4.8 | 15.9 ± 4.3 | 1.5% | 0 |

What the numbers say:

1. **The ledger is most of the win.** Replaying the *current* truth instead of a raw
   buffer adds about 10 AUC points (range across seeds: 8.5 to 11.9). Stale answers fall from 8% to under 1%.
2. **Margin-based scheduling adds +2.7 AUC over ledger replay at equal training
   budget, but not at equal total compute**: the same compute spent on extra
   training steps adds about +11 (kill test above).
3. **Training on your own unchecked answers barely beats no rehearsal at all**
   (10.1% vs 8.3% retention): with no outside truth, errors are rehearsed too
   ([THEORY §5](docs/THEORY.md)).
4. **Rehearse where the gain is, not where the risk is.** Greedy "most at risk
   first" is the worst schedule ([THEORY §7.2](docs/THEORY.md)).
5. **Pushing down stale values hurts**, because values are shared across facts. That loss is off by default.
6. **Every method erodes pretrained knowledge.** Replaying 2 of 16 slots of
   already-known facts (anchors) adds +3.4 AUC and lifts locality from 8% to 29%.
   On Qwen3-0.6B, 6 updates without anchors cut known capitals from 100% to 3%;
   with anchors, 61% were kept. That real-model check is preliminary.

Full tables, curves and ablations: [`RESULTS.md`](RESULTS.md). Theory: [`docs/THEORY.md`](docs/THEORY.md).

## Install

```bash
pip install -e ".[hf]"          # Python, PyTorch, transformers + peft
# optional Rust core (faster ledger and memory index; same results):
pip install maturin && (cd crates/vcon-py && maturin build --release -o dist && pip install dist/*.whl)
```

## Use it

### 1. Audit any model against facts you care about

You need a ledger (JSONL) and a templates file. The templates give the question
wordings used for testing and the separate wordings used for training. See
[`examples/company/`](examples/company/).

```bash
vcon audit --model hf:Qwen/Qwen3-0.6B \
  --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
  --out audit.json
# prints: facts=… retention=… stale_rate=… mean_margin=…  [held=… fragile=… latent=… stale=… lost=…]
```

### 2. Write new facts in, keep the old ones

```bash
vcon consolidate --model hf:Qwen/Qwen3-0.6B --lora-r 16 --optimizer adam --lr 1e-4 \
  --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
  --since 1 --method verified --out runs/company
```

Events with `t <= since` count as already known. They are protected by rehearsal.
Events after `since` are written in, one update at a time. The output folder
holds the adapter, the ledger, an audit and the cost.

### 3. Gate the release

```bash
vcon audit --model hf:Qwen/Qwen3-0.6B --adapter runs/company/model \
  --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
  --baseline audit-before.json --max-drop 0.02 --max-stale 0
# exit code 1 if facts whose truth did not change got worse, or any stale answer appears
```

### 4. Watch forgetting during any fine-tune

```python
from vcon.integrations.hf_trainer import LedgerAuditCallback
cb = LedgerAuditCallback(ledger, schema, tokenizer, every_n_steps=200,
                         stop_if_retention_below=0.9)
Trainer(..., callbacks=[cb]).train()   # logs vcon/retention, vcon/stale_rate, vcon/held, ...
```

### 5. Run the benchmark or add a method

```bash
vcon bench --method verified --events 1000      # also: naive replay sm2 surprise self ledger
vcon report results/*.json
```

A new method subclasses `vcon.consolidate.Consolidator` and overrides `select`.
`extra_loss` and `after_update` are optional. The harness handles the stream,
the equal budget, the probes, cost accounting and the scorecard.

## How it works

```
facts ─► LEDGER ──truth / stale──► PROBE ENGINE ──margins──► MEMORY INDEX ──risk──► SCHEDULER
           ▲                         (held-out wording)        (per-fact margin,        │
           │                                                    interference sketch)    ▼
       audit trail ◄──────────────── SCORECARD / AUDIT ◄──────── CONSOLIDATOR: new fact + verified rehearsal
```

* **Margin.** A fact's margin is `log p(truth) − max log p(competitor)`. The
  competitors are values that are no longer true plus same-type distractors.
  A margin near zero means the fact is about to flip. A margin below zero with
  a stale value on top means the model still believes the old value.
* **Verification.** Before an old fact is rehearsed, the model is asked about it
  and its answer is checked against the ledger. A wrong or stale answer is
  replaced by the ledger value. The model never trains on its own unchecked
  output: the theory ([THEORY.md §4](docs/THEORY.md)) predicts that doing so
  collapses, and it does (see `self` in the table).
* **Interference.** One update changes a fact's margin by about `⟨∇m_k, Δθ⟩`. A
  count sketch of each update predicts margin drift between probes, at a cost
  independent of model size (`--sketch-dim`).
* **Rust core.** The ledger and memory index are also implemented in Rust
  (`crates/`), with byte-identical hashes. Across 1M facts: ledger append is
  2.2× faster, the per-fact lookup is 4.5× faster and risk ranking is 3.2× faster.
  [Benchmarks](crates/README.md).

## Docs

* [`docs/THEORY.md`](docs/THEORY.md): the margin model, the interference equation and the retention Markov chain with its predictions
* [`docs/DESIGN.md`](docs/DESIGN.md): architecture, invariants and how labs, companies and individuals use it
* [`docs/PRIOR_WORK.md`](docs/PRIOR_WORK.md): where this sits relative to knowledge editing, replay and self-distillation
* [`RESULTS.md`](RESULTS.md): every experiment, including the ones that did not work

## Status

* Everything above runs on CPU, and all of it is tested (`pytest`, `cargo test`, GitHub Actions).
* Not yet done: runs on 0.5–8B models, which need a GPU, and the matched-cost retrieval track.

License: Apache-2.0.
