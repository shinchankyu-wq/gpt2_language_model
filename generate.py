"""
Autoregressive text generation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    block_size: int,
    stoi: dict[str, int],
    itos: dict[int, str],
    device: str,
    start_text: str = "ROMEO:",
    max_new_tokens: int = 400,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> str:
    model.eval()

    context = torch.zeros((1, block_size), dtype=torch.long, device=device)

    for ch in start_text:
        if ch in stoi:
            ix = torch.tensor([[stoi[ch]]], dtype=torch.long, device=device)
            context = torch.cat([context[:, 1:], ix], dim=1)

    output = list(start_text)

    for _ in range(max_new_tokens):
        logits = model(context)
        logits = logits[:, -1, :] / max(temperature, 1e-8)

        if top_k is not None:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        ix = torch.multinomial(probs, num_samples=1)

        output.append(itos[int(ix.item())])
        context = torch.cat([context[:, 1:], ix], dim=1)

    return "".join(output)
