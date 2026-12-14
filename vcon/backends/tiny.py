"""TinyGPT: a small decoder-only transformer with a word-level tokenizer.

Small enough to pretrain on a laptop CPU in minutes, large enough to show the
same forgetting dynamics as real models: shared weights, gradient interference,
and the gap between recognising a fact and recalling it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Backend, Example

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


class WordTokenizer:
    def __init__(self, words: Sequence[str]):
        self.itos: List[str] = [PAD, BOS, EOS, UNK] + [w for w in words if w not in (PAD, BOS, EOS, UNK)]
        self.stoi: Dict[str, int] = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = 0, 1, 2, 3

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> List[int]:
        return [self.stoi.get(w, self.unk) for w in text.split()]

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(self.itos[i] for i in ids if i > 3)


@dataclass
class TinyConfig:
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 192
    max_len: int = 40
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, c: TinyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = nn.MultiheadAttention(c.d_model, c.n_head, dropout=c.dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(),
                                 nn.Linear(4 * c.d_model, c.d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, key_padding_mask=pad, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, c: TinyConfig):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.max_len, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=idx.device), 1)
        if pad_mask is None:
            pad_mask = torch.zeros(b, t, dtype=torch.bool, device=idx.device)
        for blk in self.blocks:
            x = blk(x, causal, pad_mask)
        return self.head(self.ln_f(x))


class TinyBackend(Backend):
    """Backend over TinyGPT. Sequences are right-padded; prompts may be empty."""

    def __init__(self, tokenizer: WordTokenizer, config: Optional[TinyConfig] = None,
                 device: str = "cpu", seed: int = 0):
        torch.manual_seed(seed)
        self.tok = tokenizer
        self.config = config or TinyConfig()
        self.config.vocab_size = len(tokenizer)
        self.model = TinyGPT(self.config).to(device)
        self.device = device

    # -- batching ------------------------------------------------------------
    def _batch(self, prompts: Sequence[str], completions: Sequence[str]):
        seqs, starts = [], []
        for p, c in zip(prompts, completions):
            pi = [self.tok.bos] + self.tok.encode(p)
            ci = self.tok.encode(c) + [self.tok.eos]
            ids = (pi + ci)[: self.config.max_len]
            seqs.append(ids)
            starts.append(len(pi))
        T = max(len(s) for s in seqs)
        idx = torch.full((len(seqs), T), self.tok.pad, dtype=torch.long)
        for i, s in enumerate(seqs):
            idx[i, : len(s)] = torch.tensor(s)
        idx = idx.to(self.device)
        inp, tgt = idx[:, :-1], idx[:, 1:]
        # target position j predicts token j+1; completion tokens are positions >= start
        pos = torch.arange(T - 1, device=self.device).unsqueeze(0)
        start = torch.tensor(starts, device=self.device).unsqueeze(1)
        lengths = torch.tensor([len(s) for s in seqs], device=self.device).unsqueeze(1)
        m = (pos + 1 >= start) & (pos + 1 < lengths)
        return inp, tgt, m, inp == self.tok.pad

    def _token_logprobs(self, prompts, completions):
        inp, tgt, m, pad = self._batch(prompts, completions)
        logits = self.model(inp, pad)
        lp = torch.log_softmax(logits.float(), -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return lp, m

    # -- Backend API ---------------------------------------------------------
    def seq_logprob(self, prompts, completions, grad: bool = False) -> torch.Tensor:
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if not grad:
                self.model.eval()
            lp, m = self._token_logprobs(list(prompts), list(completions))
            return (lp * m).sum(-1)

    def loss(self, examples: Sequence[Example]) -> torch.Tensor:
        self.model.train()
        lp, m = self._token_logprobs([p for p, _ in examples], [c for _, c in examples])
        return -(lp * m).sum() / m.sum().clamp(min=1)

    def kl_to_base(self, examples: Sequence[Example]) -> torch.Tensor:
        import copy
        if getattr(self, "_base", None) is None:  # frozen copy, taken before the first update
            self._base = copy.deepcopy(self.model).eval()
            for q in self._base.parameters():
                q.requires_grad_(False)
        inp, _, _, pad = self._batch([p for p, _ in examples], [c for _, c in examples])
        valid = ~pad
        self.model.train()
        lq = torch.log_softmax(self.model(inp, pad).float(), -1)
        with torch.no_grad():
            lp = torch.log_softmax(self._base(inp, pad).float(), -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        return (kl * valid).sum() / valid.sum().clamp(min=1)

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], max_new_tokens: int = 6) -> List[str]:
        self.model.eval()
        outs: List[str] = []
        # group by prompt length so no left-padding is needed
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i].split()))
        res: Dict[int, str] = {}
        i = 0
        while i < len(order):
            L = len(prompts[order[i]].split())
            grp = [order[i]]
            j = i + 1
            while j < len(order) and len(prompts[order[j]].split()) == L:
                grp.append(order[j])
                j += 1
            ids = torch.tensor([[self.tok.bos] + self.tok.encode(prompts[g]) for g in grp],
                               device=self.device)
            done = torch.zeros(len(grp), dtype=torch.bool, device=self.device)
            gen: List[List[int]] = [[] for _ in grp]
            for _ in range(max_new_tokens):
                if ids.shape[1] >= self.config.max_len:
                    break
                nxt = self.model(ids)[:, -1].argmax(-1)
                for r in range(len(grp)):
                    if not done[r]:
                        if nxt[r].item() == self.tok.eos:
                            done[r] = True
                        else:
                            gen[r].append(nxt[r].item())
                if done.all():
                    break
                ids = torch.cat([ids, nxt.unsqueeze(1)], 1)
            for r, g in enumerate(grp):
                res[g] = self.tok.decode(gen[r])
            i = j
        return [res[k] for k in range(len(prompts))]

    def parameters(self):
        return self.model.parameters()

    def sketch_parameters(self) -> List[torch.nn.Parameter]:
        # final block + final norm: where fact-specific readout lives
        last = self.model.blocks[-1]
        return list(last.parameters()) + list(self.model.ln_f.parameters())

    def state_dict(self) -> dict:
        return {"model": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
                "config": asdict(self.config), "itos": self.tok.itos}

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd["model"])

    @classmethod
    def from_state(cls, sd: dict, device: str = "cpu") -> "TinyBackend":
        tok = WordTokenizer(sd["itos"][4:])
        be = cls(tok, TinyConfig(**sd["config"]), device=device)
        be.load_state_dict(sd)
        return be

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
