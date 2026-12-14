# verified-consolidation

**Teach a language model new facts without making it forget old ones — and prove it.**

> Status: under active construction. See `docs/` for the theory and design.

Language models are frozen after training. Every attempt to write new knowledge
into the weights damages old knowledge, and the best published retention after
just 20 sequential fact updates is 46% ([arXiv:2607.11020](https://arxiv.org/abs/2607.11020)).

This repository provides:

1. **A ledger** — a time-aware, append-only record of what is currently true.
2. **A verifier** — exact, judge-free checks of what a model still knows against the ledger.
3. **A consolidator** — a training loop that measures which memories are fading and
   rehearses exactly those, verified against the ledger, before they are lost.
4. **A benchmark** — the *Consolidation Speedrun*: a fixed, contamination-proof stream
   of 1,000 updates with one number to beat.

License: Apache-2.0.
