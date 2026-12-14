//! vcon-core: the ledger and memory index of verified consolidation.
//!
//! Semantics are defined by the Python reference implementations
//! (`vcon/ledger.py`, `vcon/memory.py`); this crate reproduces them exactly
//! (hashes byte-for-byte, rankings up to float summation order) and is checked
//! by parity tests. It exists for ledgers with millions of keys, for embedding
//! in non-Python serving stacks, and for a tamper-evident audit trail.

pub mod ledger;
pub mod memory;

pub use ledger::{normalize, Event, Ledger, Verdict};
pub use memory::MemoryIndex;
