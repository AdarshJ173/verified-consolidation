"""Interference sketches (THEORY.md §3).

A count-sketch S: R^D -> R^d maps each parameter coordinate i to bucket h(i)
with random sign σ(i):  (S x)_b = Σ_{i: h(i)=b} σ(i) x_i.
For any a, b:  E[<Sa, Sb>] = <a, b>,  Var <= 2‖a‖²‖b‖²/d.

We sketch two things:
  z_k = S ∇_θ m_k      (how fact k's margin responds to parameter changes)
  u_t = S Δθ_t         (the parameter change one update actually made)
so  <z_k, u_t> ≈ Δm_k,  the first-order change in fact k's margin caused by
update t — for every stored fact at once, at O(d) per fact.
"""

from __future__ import annotations

from typing import List, Sequence

import torch


class CountSketch:
    def __init__(self, params: Sequence[torch.nn.Parameter], dim: int, seed: int = 0):
        self.params = [p for p in params if p.requires_grad]
        self.dim = dim
        total = sum(p.numel() for p in self.params)
        g = torch.Generator().manual_seed(seed)
        self.bucket = torch.randint(0, dim, (total,), generator=g)
        self.sign = (torch.randint(0, 2, (total,), generator=g) * 2 - 1).float()
        self.total = total

    def flat_params(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.params]).clone()

    def flat_grads(self) -> torch.Tensor:
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                          for p in self.params])

    def __call__(self, vec: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.dim, dtype=torch.float32)
        out.index_add_(0, self.bucket, (self.sign * vec.float()).cpu())
        return out


def pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sxx * syy) ** 0.5
