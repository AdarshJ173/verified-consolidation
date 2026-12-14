# Example: a company knowledge ledger

Invented companies, three relations, two rounds of changes. Facts with
`t <= 1` are what the model already knows; `t = 2, 3` are new writes
(Halcyon moved to Porto, Brightwell has a new CEO, Corvid is new).

```bash
# 1. what does the current model know? (baseline)
vcon audit --model hf:Qwen/Qwen3-0.6B --ledger examples/company/ledger.jsonl \
    --templates examples/company/templates.json --at 1 --out audit-before.json

# 2. write t > 1 into a LoRA adapter, replaying old facts from the ledger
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

## Judging answers

`templates.json` can say what counts as a correct answer:

* `"_aliases"`: accepted surface forms of a value (`"Porto": ["Oporto"]`). An
  alias of the truth is never used as a distractor.
* `"match"` per relation: `exact` (default, after lowercasing and stripping
  punctuation), `prefix` ("Mei Lindqvist, since 2025" counts), `contains`
  (the value appears as a whole phrase anywhere in the answer), or `regex` with
  a `"pattern"` containing `{v}`. A stale value is detected with the same rule.
  `--match` on the command line overrides every relation.

Chat models that answer in full sentences: add `--chat` (questions go through
the tokenizer's chat template, thinking off) and usually `--match contains`.
Or use `--readout mcq`, which lists the truth, overwritten values and
distractors as lettered options and reads the model's highest-scoring letter.
MCQ needs no generation but measures recognition, which is easier than recall;
`vcon audit --baseline` refuses to compare an MCQ audit with a generate audit.

## Inside your own training run

`examples/trainer_audit.py` fine-tunes with a plain Hugging Face `Trainer` and
attaches `LedgerAuditCallback`, which audits every ledger fact on held-out
wording every N steps and can stop training when retention drops below a floor:

```bash
python examples/trainer_audit.py --model Qwen/Qwen3-0.6B --since 1 --floor 0.8 --out runs/trainer
python examples/trainer_audit.py --tiny --out /tmp/smoke      # offline, a few seconds
```

`examples/ci/vcon-gate.yml` is a GitHub Actions job that runs the release gate
on every pull request that touches the knowledge or training code.
