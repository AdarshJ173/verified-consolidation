"""Fine-tune with a plain Hugging Face ``Trainer`` and audit forgetting while it trains.

    python examples/trainer_audit.py --model Qwen/Qwen3-0.6B --since 1 --out runs/trainer
    python examples/trainer_audit.py --tiny --out /tmp/vcon-smoke     # offline, seconds

The training data is the ledger's new facts (``t > since``) rendered by the
templates file's *train* forms. The callback audits every fact in the ledger on
the *eval* templates (wording the model never trains on) every ``--audit-every``
steps, logs ``vcon/retention``, ``vcon/stale_rate`` and the state counts through
the Trainer's logger, and stops training if retention falls below ``--floor``.
Nothing here is specific to vcon's own consolidators: swap in your own dataset,
keep the callback.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vcon.backends.hf import HFBackend, with_lora  # noqa: E402
from vcon.integrations.hf_trainer import LedgerAuditCallback  # noqa: E402
from vcon.ledger import Ledger  # noqa: E402
from vcon.schema import TemplateSchema  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def tiny_model(ledger, schema):
    """A random 2-layer GPT-2 with a word-level tokenizer over the example's words (no downloads)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = set()
    for k in ledger.keys():
        for split in ("eval", "train"):
            for i in range(schema.n_questions(k, split)):
                words.update(schema.question(k, i, split).split())
        for e in ledger:
            for p, c in schema.train_forms(e.key, e.value, 8):
                words.update((p + " " + c).split())
            words.update(e.value.split())
    vocab = {w: i for i, w in enumerate(["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(words))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>", eos_token="<eos>",
                                  pad_token="<pad>", unk_token="<unk>")
    cfg = GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=64, n_layer=2, n_head=2,
                     bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return GPT2LMHeadModel(cfg), tok


class Examples(torch.utils.data.Dataset):
    """(prompt, completion) pairs; loss on completion tokens only."""

    def __init__(self, be: HFBackend, pairs):
        self.items = [be._encode_pair(p, c) for p, c in pairs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, start = self.items[i]
        labels = [-100] * start + ids[start:]
        return {"input_ids": ids, "labels": labels}


def collate(pad_id):
    def f(batch):
        T = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), pad_id)
        lab = torch.full((len(batch), T), -100)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for r, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[r, :n] = torch.tensor(b["input_ids"])
            lab[r, :n] = torch.tensor(b["labels"])
            att[r, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tiny", action="store_true", help="random tiny GPT-2, offline (smoke test)")
    ap.add_argument("--ledger", default=os.path.join(HERE, "company", "ledger.jsonl"))
    ap.add_argument("--templates", default=os.path.join(HERE, "company", "templates.json"))
    ap.add_argument("--since", type=int, default=1, help="train on events with t > since")
    ap.add_argument("--forms", type=int, default=8, help="training examples per new fact")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--audit-every", type=int, default=10)
    ap.add_argument("--floor", type=float, default=None, help="stop if retention drops below this")
    ap.add_argument("--chat", action="store_true", help="audit through the chat template")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    ledger = Ledger.from_jsonl(a.ledger)
    schema = TemplateSchema.from_json(a.templates, ledger)
    if a.tiny:
        torch.manual_seed(0)
        model, tok = tiny_model(ledger, schema)
        lr = 1e-2 if a.lr == 1e-4 else a.lr
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(
            a.model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        if a.lora_r:
            model = with_lora(model, a.lora_r)
        lr = a.lr
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    new = [e for e in ledger if e.t > a.since]
    be = HFBackend(model, tok, device="cpu")  # only used to tokenise the training pairs
    pairs = [pc for e in new for pc in schema.train_forms(e.key, e.value, a.forms)]
    data = Examples(be, pairs)

    cb = LedgerAuditCallback(ledger, schema, tok, every_n_steps=a.audit_every,
                             stop_if_retention_below=a.floor, chat=a.chat)
    args = TrainingArguments(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=lr,
                             per_device_train_batch_size=8, logging_steps=a.audit_every,
                             save_strategy="no", report_to=[], use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=data,
                      data_collator=collate(tok.pad_token_id), callbacks=[cb])
    trainer.train()

    os.makedirs(a.out, exist_ok=True)
    cb.last.save(os.path.join(a.out, "audit.json"))
    with open(os.path.join(a.out, "audit_history.json"), "w") as f:
        json.dump(cb.history, f, indent=1)
    print(cb.last.summary())
    for h in cb.history:
        print(f"step {h['step']:>4}  retention {h['vcon/retention']:.3f}  stale {h['vcon/stale_rate']:.3f}")
    return cb


if __name__ == "__main__":
    main()
