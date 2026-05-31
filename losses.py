"""
Loss function for GPT-style sequence modeling.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sequence_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    logits:  (B, T, V)
    targets: (B, T)

    F.cross_entropy expects (B, V, T), so logits are transposed.
    """
    return F.cross_entropy(logits.transpose(1, 2), targets)
