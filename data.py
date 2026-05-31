"""
Data loading and character-level tokenization utilities.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Vocabulary:
    stoi: dict[str, int]
    itos: dict[int, str]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def download_if_missing(url: str, path: Path) -> None:
    if path.exists():
        return
    print(f"Downloading dataset to {path} ...")
    urllib.request.urlretrieve(url, path)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_vocab(text: str) -> Vocabulary:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return Vocabulary(stoi=stoi, itos=itos)


def train_val_split(
    data: torch.Tensor,
    train_ratio: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:]
