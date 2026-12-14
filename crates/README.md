# Rust core

| crate | what |
|---|---|
| `vcon-core` | Ledger (append-only, SHA-256 hash chain, point-in-time truth/stale/check, JSONL) and MemoryIndex (per-key margins, interference sketches, risk ranking). No Python dependency — embeddable in any Rust serving stack. |
| `vcon-py` | PyO3 bindings, imported as `vcon_core`. `vcon.ledger.RustLedger` and `vcon.memory.RustMemoryIndex` wrap it with the reference API. |

```bash
cargo test -p vcon-core
cd crates/vcon-py && maturin build --release && pip install ../../target/wheels/vcon_core-*.whl
pytest tests/test_rust_parity.py      # byte-identical hashes, identical lookups
python benchmarks/core_speed.py       # Python reference vs Rust at 1M keys
```

Parity contract: hashes are byte-identical to the Python reference (fuzzed with
unicode, control characters and JSON escapes); lookups are identical; memory
predictions agree to float tolerance (summation order differs).

Measured on 4 shared CPU cores, 1M events / 1M index keys, d=64:

| operation | Python reference | Rust |
|---|---|---|
| ledger append ×1M | 3.92 s | 1.75 s |
| truth + stale per key | 6.8 µs | 1.5 µs |
| verify hash chain | 2.59 s | 0.71 s |
| sketch update over 1M keys | 25 ms (NumPy BLAS) | 14 ms |
| top-1000 risk of 1M | 1.98 s | 0.62 s |
