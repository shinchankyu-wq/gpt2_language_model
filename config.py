"""
Configuration for the GPT-2 style language model project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


@dataclass
class GPT2Config:
    data_url: str = TINY_SHAKESPEARE_URL
    data_path: Path = Path("input.txt")
    work_dir: Path = Path("out")

    block_size: int = 64
    batch_size: int = 64

    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1

    learning_rate: float = 3e-4
    epochs: int = 5
    max_steps: int = 200
    eval_steps: int = 50
    seed: int = 42

    start_text: str = "ROMEO:"
    max_new_tokens: int = 400
    temperature: float = 1.0
    top_k: int | None = None

    device: str = "auto"
