# Contributing

Thanks for helping. This project values measured results over claims, so the
rules below are mostly about evidence.

## Set up

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or any torch >= 2.1
pip install -e ".[dev,hf]"
pytest -q                      # about 10 s on a laptop CPU
```

The Rust core is optional. To work on it: `cargo test -p vcon-core`, then
`pip install maturin && (cd crates/vcon-py && maturin build --release -o dist && pip install dist/*.whl)`
and `pytest -q tests/test_rust_parity.py`. Every Rust change must keep
byte-identical hashes and pass the parity tests.

## What makes a good change

* **Bug fixes and audit improvements** (answer matching, readouts, new backends,
  integrations) are the most useful. Add a test that fails without the fix.
* **A new consolidation method** subclasses `vcon.consolidate.Consolidator` and
  overrides `select` (and optionally `extra_loss`, `after_update`). Count every
  extra forward pass in `self.cost` so `Cost.fwd_equiv` stays honest.
* **A new result** must say how to reproduce it (command, seeds, commit), report
  compute in forward-pass equivalents, and compare against `ledger` replay
  **at equal total compute**. A method that wins only with extra compute has not won.

## Reporting results

* Tune on stream seed 100. Report test seeds 0, 1 and 2, with paired differences
  and their range. Say clearly when a result is a single seed.
* Report what did not work, with numbers. `RESULTS.md` keeps every negative result.
* No LLM judges: correctness is exact match (with aliases or a declared match mode)
  against the ledger.

## Pull requests

* Keep each PR to one change; run `pytest -q` (and `cargo test` if you touched `crates/`).
* CI runs on Python 3.10 and 3.12 plus the Rust parity job; it must be green.
* By contributing you agree your work is licensed under Apache-2.0.
