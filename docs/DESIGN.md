# System design

## 1. What the system does, in one sentence

Given a model and a stream of facts that change over time, keep the model's
weights in agreement with the latest truth, and produce an exact, auditable
report of what it knows, what it has forgotten, and what it still believes that
is no longer true.

## 2. Components

```
                ┌───────────────────────────────────────────────────────┐
  facts ──────► │ LEDGER  (append-only, hash-chained, time-indexed)      │
  (JSONL, API)  │   T_t(k): current truth    S_t(k): stale values        │
                └───────────────┬───────────────────────────────────────┘
                                │ keys, truth, stale sets
                ┌───────────────▼───────────────┐      ┌──────────────────┐
                │ MEMORY STATE                  │◄─────│ PROBE ENGINE     │
                │  per key: margin, recall,     │      │  margins (1 fwd) │
                │  state, sketch z_k, last probe│      │  exact match     │
                └───────────────┬───────────────┘      └────────▲─────────┘
                                │ risk scores                   │ model
                ┌───────────────▼───────────────┐      ┌────────┴─────────┐
                │ SCHEDULER                     │      │ BACKEND          │
                │  r_k = σ(−m̂_k / s) · ρ_state  │      │  TinyGPT (bench) │
                │  top-B selection              │      │  HF transformers │
                └───────────────┬───────────────┘      └────────▲─────────┘
                                │ rehearsal keys                │ train step
                ┌───────────────▼───────────────────────────────┴─────────┐
                │ CONSOLIDATOR                                             │
                │  write: varied restatements of the new fact              │
                │  verify: model answer vs ledger (never vs model)         │
                │  train: restatements + verified rehearsal + contrast     │
                └───────────────┬──────────────────────────────────────────┘
                                ▼
                         SCORECARD (JSON)  — retention, stale rate, locality, cost
```

| Component | Language | Why |
|---|---|---|
| Ledger | Rust core, Python reference | Must be exact, append-only, tamper-evident and fast at 10⁶–10⁸ keys. Hash chain gives an audit trail of every change of truth. |
| Memory state + scheduler | Rust core, Python reference | Per-key state updates and top-B selection over millions of keys every update; sketch dot products are a SIMD-friendly hot loop. |
| Probe engine | Python + PyTorch | Model forward passes; must sit next to the model. |
| Consolidator | Python + PyTorch | Training is GPU-bound and the ecosystem is Python. |
| Backends | Python | TinyGPT (zero-dependency benchmark model) and Hugging Face `transformers` (+ optional `peft`). |
| CLI | Python | `vcon` command for benchmark runs, audits and reports. |

**The Rust/Python split is a performance boundary, not a dependency.** Every Rust
component has a pure-Python reference implementation with identical semantics,
checked by parity tests. Installing without a Rust toolchain still works.

## 3. Data formats

**Fact event (JSONL, one per line):**

```json
{"t": 17, "subject": "Velmora Kint", "relation": "lives_in", "value": "Ostrava", "source": "hr-db#4411"}
```

**Scorecard (JSON):** written by `vcon bench` (`vcon/bench.py`); audit reports by `vcon audit` (`vcon/audit.py`). Every number in the scorecard is
an exact count over the ledger, so two scorecards from two labs are directly
comparable.

## 4. Invariants

1. **The model is never the source of truth.** Every training target that is not
   a restatement of the incoming event is either the ledger value or a model
   output that matched the ledger value exactly.
2. **No stale training.** No example teaching a value in `S_t(k)` is ever trained
   at time `t`.
3. **Disjoint templates.** Evaluation templates are never used for training.
4. **Fixed budget.** Each consolidation step consumes the same number of training
   examples regardless of method, so methods are compared at equal compute.
5. **Determinism.** Given a seed, the world, the stream and the probe sets are
   byte-identical across machines.

## 5. How people use it

### Labs and researchers — the benchmark
```
vcon bench --method verified --events 1000 --stream-seed 0
```
One command, one number (Retention@N at fixed budget), CPU-runnable in minutes.
New methods subclass `Consolidator` and get the whole harness: stream, probes,
budget accounting, scorecard, plots.

### Companies — keeping a deployed model current
A model serving a product catalog, an internal codebase, or a policy handbook
goes stale as facts change. The workflow is a **knowledge release**:

1. Changes land in the ledger from the system of record (database CDC, docs, tickets).
2. `vcon consolidate` writes them into an adapter with verified rehearsal.
3. `vcon audit` is the **regression gate**: the release ships only if retention,
   stale rate and locality pass thresholds — like unit tests, but for memory.
4. The ledger's hash chain records which facts each released adapter was
   verified against, for compliance and rollback.

### Anyone who fine-tunes — the forgetting audit
Every fine-tune (SFT, RLHF, DPO, domain adaptation) silently forgets things.
`vcon audit` measures exactly what, against a ledger of facts you care about,
before and after training. The Hugging Face `Trainer` callback
(`vcon.integrations.hf_trainer.LedgerAuditCallback`) runs the audit during
training, logs it through the trainer's logger and can stop training when
retention drops.

### Individuals — a local model that learns your facts
The same loop on a LoRA adapter over a small local model: your facts go into the
ledger, the adapter is consolidated overnight, and the audit tells you what
it actually learned.

## 6. Non-goals

- Replacing retrieval. Retrieval is the right tool for large, rarely-used
  corpora. Consolidation is for knowledge a model must use *fluently* —
  composing, applying and reasoning with it — which retrieval does poorly
  ([2611.05306], [2610.31710]). The benchmark includes a retrieval track at
  matched cost so the trade-off is measured, not argued.
- LLM-judged evaluation. Out of scope by design.
