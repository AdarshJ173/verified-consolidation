"""Forgetting audit inside any Hugging Face ``Trainer`` run.

    from vcon.integrations.hf_trainer import LedgerAuditCallback
    cb = LedgerAuditCallback(ledger, schema, tokenizer, every_n_steps=200,
                             stop_if_retention_below=0.9)
    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[cb])

Every ``every_n_steps`` (and at the end) it probes the model on every ledger
fact with held-out templates and logs ``vcon/retention``, ``vcon/stale_rate``,
``vcon/mean_margin`` and the count per state (held/fragile/latent/stale/lost)
through the trainer's own logger (W&B, TensorBoard, ...). Optional early stop
when retention falls below a floor or the stale rate rises above a ceiling.

The callback never trains; the model is put back in train mode afterwards.
"""

from __future__ import annotations

from typing import List, Optional

try:
    from transformers import TrainerCallback
except ImportError as e:  # pragma: no cover
    raise ImportError("pip install 'vcon[hf]' to use the Trainer callback") from e

from ..audit import AuditReport, audit
from ..backends.hf import HFBackend


class LedgerAuditCallback(TrainerCallback):
    def __init__(self, ledger, schema, tokenizer, every_n_steps: int = 200,
                 keys: Optional[list] = None, tau: float = 1.0, max_facts: int = 0,
                 stop_if_retention_below: Optional[float] = None,
                 stop_if_stale_above: Optional[float] = None, max_len: int = 256,
                 readout: str = "generate", chat: bool = False):
        self.ledger = ledger
        self.schema = schema
        self.tok = tokenizer
        self.every = every_n_steps
        self.keys = list(keys) if keys is not None else ledger.keys()
        if max_facts:
            self.keys = self.keys[:max_facts]
        self.tau = tau
        self.min_ret = stop_if_retention_below
        self.max_stale = stop_if_stale_above
        self.max_len = max_len
        self.readout = readout   # "generate" or "mcq" (see vcon.probes.Prober)
        self.chat = chat         # wrap questions in the tokenizer's chat template
        self.history: List[dict] = []
        self.last: Optional[AuditReport] = None

    def _run(self, model, state):
        was_training = model.training
        model.eval()
        be = HFBackend(model, self.tok, device=next(model.parameters()).device, max_len=self.max_len,
                       chat=self.chat)
        rep = audit(be, self.ledger, self.schema, keys=self.keys, tau=self.tau, readout=self.readout,
                    meta={"step": state.global_step})
        if was_training:
            model.train()
        self.last = rep
        logs = {"vcon/retention": rep.retention, "vcon/stale_rate": rep.stale_rate,
                "vcon/mean_margin": rep.mean_margin}
        logs.update({f"vcon/{k}": v for k, v in rep.states.items()})
        self.history.append(dict(logs, step=state.global_step))
        return rep, logs

    def _maybe_stop(self, rep, control):
        if self.min_ret is not None and rep.retention < self.min_ret:
            control.should_training_stop = True
        if self.max_stale is not None and rep.stale_rate > self.max_stale:
            control.should_training_stop = True

    def on_step_end(self, args, state, control, model=None, **kw):
        if model is None or not self.every or state.global_step % self.every:
            return control
        rep, logs = self._run(model, state)
        control.should_log = True
        state.log_history.append(dict(logs, step=state.global_step))
        self._maybe_stop(rep, control)
        return control

    def on_train_end(self, args, state, control, model=None, **kw):
        if model is not None and (not self.history or self.history[-1]["step"] != state.global_step):
            self._run(model, state)
        return control
