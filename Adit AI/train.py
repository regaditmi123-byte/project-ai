"""Train a tiny character-level GPT on input.txt."""
import argparse
from pathlib import Path

import torch

from model import GPT
from tokenizer import CharTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.block_size <= 1:
        raise SystemExit("steps and batch-size must be positive; block-size must be at least 2")
    if args.learning_rate <= 0:
        raise SystemExit("learning-rate must be positive")

    root = Path(__file__).resolve().parent
    text = (root / "input.txt").read_text(encoding="utf-8")
    if len(text) <= args.block_size:
        raise SystemExit(
            f"input.txt needs more than {args.block_size} characters of training text"
        )

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    model = GPT(
        len(tokenizer.chars),
        block_size=args.block_size,
        dim=128,
        heads=4,
        layers=4,
        dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(
        f"Training on {device}: {len(text)} characters, "
        f"{len(tokenizer.chars)} unique characters"
    )
    model.train()
    for step in range(1, args.steps + 1):
        offsets = torch.randint(
            0,
            len(data) - args.block_size,
            (args.batch_size,),
        )
        inputs = torch.stack([data[offset:offset + args.block_size] for offset in offsets])
        targets = torch.stack(
            [data[offset + 1:offset + args.block_size + 1] for offset in offsets]
        )
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} loss {loss.item():.4f}")

    output = root / "tiny_gpt.pt"
    torch.save(
        {
            "chars": tokenizer.chars,
            "model": model.cpu().state_dict(),
            "block_size": args.block_size,
        },
        output,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
