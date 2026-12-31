"""Chat with the tiny GPT you trained."""
import argparse
from pathlib import Path

import torch

from model import GPT
from tokenizer import CharTokenizer


@torch.no_grad()
def generate(model, tokenizer, question, max_new_tokens=150, temperature=0.3):
    ids = tokenizer.encode(f"User: {question.lower().strip()}\nBot:")
    if not ids:
        return ""

    start = len(ids)
    for _ in range(max_new_tokens):
        logits, _ = model(torch.tensor([ids[-model.block_size:]], dtype=torch.long))
        probabilities = torch.softmax(logits[0, -1] / max(temperature, 1e-6), dim=-1)
        next_id = torch.multinomial(probabilities, 1).item()
        ids.append(next_id)
        answer = tokenizer.decode(ids[start:])
        if "\n" in answer:
            return answer.split("\n", 1)[0].strip()
    return tokenizer.decode(ids[start:]).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*", help="Optional one-shot question")
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    path = Path(__file__).resolve().parent / "tiny_gpt.pt"
    if not path.exists():
        raise SystemExit("tiny_gpt.pt not found. Run `python train.py` first.")

    saved = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = CharTokenizer(saved["chars"])
    model = GPT(len(tokenizer.chars), block_size=saved.get("block_size", 128))
    model.load_state_dict(saved["model"])
    model.eval()

    if args.question:
        print(generate(model, tokenizer, " ".join(args.question), temperature=args.temperature))
        return

    print("Type 'quit' to stop.")
    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            break
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            print("Bot:", generate(model, tokenizer, question, temperature=args.temperature))


if __name__ == "__main__":
    main()
