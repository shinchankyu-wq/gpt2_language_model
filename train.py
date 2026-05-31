"""
Training, evaluation, and checkpoint helpers.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from losses import sequence_cross_entropy


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    max_steps: int | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0

    for step, (xb, yb) in enumerate(loader):
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = sequence_cross_entropy(logits, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = xb.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

        if max_steps is not None and step + 1 >= max_steps:
            break

    return total_loss / max(1, total_count)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    max_steps: int | None = 50,
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0

    for step, (xb, yb) in enumerate(loader):
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = sequence_cross_entropy(logits, yb)

        batch_size = xb.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

        if max_steps is not None and step + 1 >= max_steps:
            break

    return total_loss / max(1, total_count)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    config: dict,
    stoi: dict[str, int],
    itos: dict[int, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "stoi": stoi,
            "itos": itos,
        },
        path,
    )
