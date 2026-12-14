# Example: a company knowledge ledger

Invented companies, three relations, two rounds of changes. Facts with
`t <= 1` are what the model already knows; `t = 2, 3` are new writes
(Halcyon moved to Porto, Brightwell has a new CEO, Corvid is new).

```bash
# 1. what does the current model know? (baseline)
vcon audit --model hf:Qwen/Qwen3-0.6B --ledger examples/company/ledger.jsonl \
    --templates examples/company/templates.json --at 1 --out audit-before.json

# 2. write t > 1 into a LoRA adapter, rehearsing verified old facts
vcon consolidate --model hf:Qwen/Qwen3-0.6B --ledger examples/company/ledger.jsonl \
    --templates examples/company/templates.json --since 1 --lora-r 16 \
    --optimizer adam --lr 1e-4 --out runs/company

# 3. release gate: new facts learned, old ones kept, nothing stale
vcon audit --model hf:Qwen/Qwen3-0.6B --adapter runs/company/model \
    --ledger examples/company/ledger.jsonl --templates examples/company/templates.json \
    --baseline audit-before.json --max-drop 0.02 --max-stale 0.0
```

`--at 1` audits truth *as of* t = 1, so the baseline is fair to the old model.
The gate compares only facts whose truth did not change, so new writes
cannot hide collateral forgetting.
