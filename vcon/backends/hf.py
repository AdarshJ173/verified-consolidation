"""Hugging Face backend: any causal LM from ``transformers``, optionally with LoRA.

    from vcon.backends.hf import HFBackend
    be = HFBackend.from_pretrained("Qwen/Qwen3-0.6B", lora_r=16)

Training targets are completion tokens only. Prompt and completion are
tokenised separately and concatenated, so the completion boundary is exact
for every tokenizer.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import torch

from .base import Backend, Example


class HFBackend(Backend):
    def __init__(self, model, tokenizer, device: Optional[str] = None, max_len: int = 256,
                 stop: Sequence[str] = ("\n",), chunk: int = 32, chat: bool = False):
        self.chunk = chunk  # rows per forward pass when scoring/generating without grad
        # chat=True: wrap every non-empty prompt in the tokenizer's chat template as a
        # single user turn (thinking disabled where the template supports it, e.g. Qwen3);
        # the completion is then the assistant's reply, with no leading space.
        self.chat = chat
        self.model = model
        self.tok = tokenizer
        self.device = device or next(model.parameters()).device
        self.max_len = max_len
        self.stop = tuple(stop)
        self.append_eos = True  # score/train "answer<eos>"; switch off to score free-text continuations
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.to(self.device)

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(cls, name: str, lora_r: int = 0, lora_alpha: Optional[int] = None,
                        lora_targets: Optional[List[str]] = None, dtype: str = "auto",
                        device: Optional[str] = None, **kw) -> "HFBackend":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = {"auto": (torch.bfloat16 if device != "cpu" else torch.float32),
                       "bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype]
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype)
        if lora_r:
            model = with_lora(model, lora_r, lora_alpha, lora_targets)
        return cls(model, tok, device=device, **kw)

    # ---------------------------------------------------------------- helpers
    def _ids(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"] if text else []

    def wrap(self, prompt: str) -> str:
        """The prompt as the model sees it (chat template applied when ``chat``)."""
        if not (self.chat and prompt):
            return prompt
        msgs = [{"role": "user", "content": prompt}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _bos(self) -> List[int]:
        return [self.tok.bos_token_id] if self.tok.bos_token_id is not None and not self.chat else []

    def _encode_pair(self, prompt: str, completion: str):
        p = self._bos() + self._ids(self.wrap(prompt))
        eos = [self.tok.eos_token_id] if self.append_eos else []
        c = self._ids((" " if prompt and not self.chat else "") + completion) + eos
        ids = (p + c)[: self.max_len]
        return ids, len(p)

    def _batch(self, prompts: Sequence[str], completions: Sequence[str]):
        enc = [self._encode_pair(p, c) for p, c in zip(prompts, completions)]
        T = max(len(i) for i, _ in enc)
        pad = self.tok.pad_token_id
        ids = torch.full((len(enc), T), pad, dtype=torch.long)
        att = torch.zeros((len(enc), T), dtype=torch.long)
        mask = torch.zeros((len(enc), T - 1), dtype=torch.bool)
        for r, (i, start) in enumerate(enc):
            ids[r, : len(i)] = torch.tensor(i)
            att[r, : len(i)] = 1
            # target position j predicts token j+1; completion tokens are j+1 >= start
            if len(i) > start:
                mask[r, max(start - 1, 0): len(i) - 1] = True
        return ids.to(self.device), att.to(self.device), mask.to(self.device)

    def _token_logprobs(self, prompts, completions):
        ids, att, mask = self._batch(prompts, completions)
        logits = self.model(input_ids=ids, attention_mask=att).logits[:, :-1]
        # gather - logsumexp: avoids materialising a float copy of the full log-softmax
        tgt = logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).float()
        lp = tgt - torch.logsumexp(logits.float(), -1)
        return lp, mask

    # ---------------------------------------------------------------- Backend
    def seq_logprob(self, prompts, completions, grad: bool = False) -> torch.Tensor:
        prompts, completions = list(prompts), list(completions)
        if grad:
            lp, m = self._token_logprobs(prompts, completions)
            return (lp * m).sum(-1)
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(prompts), self.chunk):
                lp, m = self._token_logprobs(prompts[i:i + self.chunk], completions[i:i + self.chunk])
                out.append((lp * m).sum(-1))
        return torch.cat(out) if out else torch.zeros(0, device=self.device)

    def loss(self, examples: Sequence[Example]) -> torch.Tensor:
        self.model.train()
        lp, m = self._token_logprobs([p for p, _ in examples], [c for _, c in examples])
        return -(lp * m).sum() / m.sum().clamp(min=1)

    def kl_to_base(self, examples: Sequence[Example]) -> torch.Tensor:
        """With LoRA the base model is the same weights with the adapter off: no extra memory."""
        if not hasattr(self.model, "disable_adapter"):
            raise ValueError("kl_to_base needs a LoRA (PEFT) model: load with lora_r > 0")
        ids, att, _ = self._batch([p for p, _ in examples], [c for _, c in examples])
        valid = att[:, 1:].bool()
        self.model.train()
        lq = torch.log_softmax(self.model(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        with torch.no_grad(), self.model.disable_adapter():
            lp = torch.log_softmax(self.model(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        return (kl * valid).sum() / valid.sum().clamp(min=1)

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], max_new_tokens: int = 12) -> List[str]:
        prompts = list(prompts)
        if len(prompts) > 2 * self.chunk:
            out: List[str] = []
            for i in range(0, len(prompts), 2 * self.chunk):
                out.extend(self._generate(prompts[i:i + 2 * self.chunk], max_new_tokens))
            return out
        return self._generate(prompts, max_new_tokens)

    def _generate(self, prompts: List[str], max_new_tokens: int) -> List[str]:
        self.model.eval()
        side = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            bos = self.tok.bos_token if self._bos() else ""
            enc = self.tok([bos + self.wrap(p) for p in prompts], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id,
                                      eos_token_id=self.tok.eos_token_id)
        finally:
            self.tok.padding_side = side
        texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        res = []
        for t in texts:
            for s in self.stop:
                t = t.split(s)[0]
            res.append(t.strip())
        return res

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def state_dict(self) -> dict:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if any(k.endswith(n) for n, p in self.model.named_parameters() if p.requires_grad)}

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd, strict=False)


def with_lora(model, r: int = 16, alpha: Optional[int] = None, targets: Optional[List[str]] = None):
    from peft import LoraConfig, get_peft_model

    targets = targets or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    targets = [t for t in targets if t in present] or ["c_attn", "c_proj", "c_fc"]
    cfg = LoraConfig(r=r, lora_alpha=alpha or 2 * r, target_modules=targets, lora_dropout=0.0,
                     bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)
