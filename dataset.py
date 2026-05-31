"""
GPT-style next-token dataset.

x = [t1, t2, ..., tT]
y = [t2, t3, ..., t(T+1)]
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class NextTokenDataset(Dataset):
    def __init__(self, data: torch.Tensor, block_size: int):
        if data.dim() != 1:
            raise ValueError("data must be a 1D tensor of token IDs")
        if len(data) <= block_size:
            raise ValueError("data length must be larger than block_size")

        self.data = data
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y
