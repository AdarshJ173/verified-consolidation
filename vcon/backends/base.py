"""The backend interface: everything the consolidator needs from a model.

A backend wraps one trainable model and exposes four operations on plain
strings. The TinyGPT backend implements it for the benchmark; the Hugging Face
backend implements it for real models. A new architecture needs only these.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence, Tuple

import torch

Example = Tuple[str, str]  # (prompt, completion); empty prompt = train on whole text


class Backend(ABC):
    @abstractmethod
    def seq_logprob(self, prompts: Sequence[str], completions: Sequence[str],
                    grad: bool = False) -> torch.Tensor:
        """Sum of log p(completion + EOS | prompt) per pair. Shape [n]."""

    @abstractmethod
    def loss(self, examples: Sequence[Example]) -> torch.Tensor:
        """Mean token cross-entropy over completion tokens (with graph)."""

    @abstractmethod
    def generate(self, prompts: Sequence[str], max_new_tokens: int = 6) -> List[str]:
        """Greedy completions, stopping at EOS."""

    @abstractmethod
    def kl_to_base(self, examples: Sequence[Example]) -> torch.Tensor:
        """Mean per-token KL(base || current) over every token of ``examples``.

        The anchor of KL-regularised fine-tuning: keeps the next-token
        distribution on these texts close to the model before any update."""
        raise NotImplementedError

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        """Trainable parameters."""

    def sketch_parameters(self) -> List[torch.nn.Parameter]:
        """Parameter subset used for interference sketches (default: all trainable)."""
        return [p for p in self.parameters() if p.requires_grad]

    @abstractmethod
    def state_dict(self) -> dict: ...

    @abstractmethod
    def load_state_dict(self, sd: dict) -> None: ...
