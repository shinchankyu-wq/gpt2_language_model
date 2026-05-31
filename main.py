"""
Entry point for the GPT-2 style language model project.

Examples:
    python main.py --mode train --epochs 1 --max-steps 20
    python main.py --mode generate --start-text "ROMEO:"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import GPT2Config
from data import build_vocab, download_if_missing, read_text, train_val_split
from dataset import NextTokenDataset
from generate import generate_text
from model import GPT2LanguageModel
from train import count_parameters, evaluate, save_checkpoint, train_one_epoch


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Small GPT-2 style character-level language model."
    )

    parser.add_argument("--mode", choices=["train", "generate"], default="train")
    parser.add_argument("--data-path", type=Path, default=GPT2Config.data_path)
    parser.add_argument("--work-dir", type=Path, default=GPT2Config.work_dir)

    parser.add_argument("--block-size", type=int, default=GPT2Config.block_size)
    parser.add_argument("--batch-size", type=int, default=GPT2Config.batch_size)
    parser.add_argument("--n-embd", type=int, default=GPT2Config.n_embd)
    parser.add_argument("--n-head", type=int, default=GPT2Config.n_head)
    parser.add_argument("--n-layer", type=int, default=GPT2Config.n_layer)
    parser.add_argument("--dropout", type=float, default=GPT2Config.dropout)

    parser.add_argument("--learning-rate", type=float, default=GPT2Config.learning_rate)
    parser.add_argument("--epochs", type=int, default=GPT2Config.epochs)
    parser.add_argument("--max-steps", type=int, default=GPT2Config.max_steps)
    parser.add_argument("--eval-steps", type=int, default=GPT2Config.eval_steps)
    parser.add_argument("--seed", type=int, default=GPT2Config.seed)
    parser.add_argument("--device", type=str, default=GPT2Config.device)

    parser.add_argument("--start-text", type=str, default=GPT2Config.start_text)
    parser.add_argument("--max-new-tokens", type=int, default=GPT2Config.max_new_tokens)
    parser.add_argument("--temperature", type=float, default=GPT2Config.temperature)
    parser.add_argument("--top-k", type=int, default=GPT2Config.top_k)

    return parser.parse_args()


def load_datasets(args: argparse.Namespace):
    download_if_missing(GPT2Config.data_url, args.data_path)

    text = read_text(args.data_path)
    vocab = build_vocab(text)
    encoded = vocab.encode(text)

    train_data, val_data = train_val_split(encoded, train_ratio=0.9)

    train_dataset = NextTokenDataset(train_data, args.block_size)
    val_dataset = NextTokenDataset(val_data, args.block_size)

    print(f"text length: {len(text):,}")
    print(f"vocab size: {vocab.vocab_size}")
    print(f"train tokens: {len(train_data):,}")
    print(f"validation tokens: {len(val_data):,}")

    return train_dataset, val_dataset, vocab.stoi, vocab.itos


def build_model(vocab_size: int, args: argparse.Namespace, device: str) -> GPT2LanguageModel:
    model = GPT2LanguageModel(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    return model.to(device)


def train_mode(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset, stoi, itos = load_datasets(args)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
    )

    model = build_model(len(stoi), args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"device: {device}")
    print(f"parameters: {count_parameters(model):,}")
    print("starting training...")

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            max_steps=args.max_steps,
        )
        val_loss = evaluate(
            model,
            val_loader,
            device,
            max_steps=args.eval_steps,
        )

        print(
            f"epoch {epoch:02d} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                args.work_dir / "gpt2_char_model.pt",
                model,
                config=vars(args),
                stoi=stoi,
                itos=itos,
            )
            print(f"saved checkpoint: {args.work_dir / 'gpt2_char_model.pt'}")

    print("\nGenerated sample:")
    print(
        generate_text(
            model,
            args.block_size,
            stoi,
            itos,
            device,
            start_text=args.start_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    )


def generate_mode(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    checkpoint_path = args.work_dir / "gpt2_char_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run training first."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_config = checkpoint["config"]

    for key in ["block_size", "n_embd", "n_head", "n_layer", "dropout"]:
        setattr(args, key, saved_config[key])

    stoi = checkpoint["stoi"]
    itos = {int(k): v for k, v in checkpoint["itos"].items()}

    model = build_model(len(stoi), args, device)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(
        generate_text(
            model,
            args.block_size,
            stoi,
            itos,
            device,
            start_text=args.start_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    )


def main() -> None:
    args = parse_args()

    if args.mode == "train":
        train_mode(args)
    elif args.mode == "generate":
        generate_mode(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
