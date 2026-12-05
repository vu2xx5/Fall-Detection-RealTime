"""
Modular model registry for Fall Detection v3 training & future Direction 01 extensions.

Any sequence architecture registered here must accept `(B, T, in_dim)` and implement:
  - `forward(x) -> logits (B,)`
  - `forward_with_attention(x) -> (logits (B,), attn_weights (B, T))`
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import torch
import torch.nn as nn

from model import ImprovedBiLSTM


class BaseFallSequenceModel(nn.Module, ABC):
    """Abstract contract for pluggable temporal fall classifiers (BiLSTM / ST-GCN / Transformer)."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw fall logits of shape `(B,)`."""

    @abstractmethod
    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits (B,), temporal_attention_weights (B, T))` where weights sum to 1."""


MODEL_REGISTRY: dict[str, Callable[..., nn.Module]] = {}


def register_model(name: str) -> Callable[[Callable[..., nn.Module]], Callable[..., nn.Module]]:
    """Decorator registering a model builder under a normalized lowercase name."""
    key = name.strip().lower()

    def _decorator(builder: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        MODEL_REGISTRY[key] = builder
        return builder

    return _decorator


def list_registered_models() -> list[str]:
    """Return sorted names of all registered temporal fall models."""
    return sorted(MODEL_REGISTRY.keys())


@register_model("improved_bilstm")
def _build_improved_bilstm(
    in_dim: int = 108,
    hidden: int = 96,
    dropout: float = 0.35,
    **_extra: Any,
) -> ImprovedBiLSTM:
    """Build exact ImprovedBiLSTM architecture compatible with model.py & fall_bilstm_v2.pt."""
    return ImprovedBiLSTM(in_dim=in_dim, hidden=hidden, dropout=dropout)


def build_model(
    model_name: str = "improved_bilstm",
    in_dim: int = 108,
    hidden: int = 96,
    dropout: float = 0.35,
    **kwargs: Any,
) -> nn.Module:
    """Instantiate a registered temporal sequence classifier by name."""
    key = (model_name or "improved_bilstm").strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_name={model_name!r}. Registered models: {list_registered_models()}"
        )
    return MODEL_REGISTRY[key](in_dim=in_dim, hidden=hidden, dropout=dropout, **kwargs)
