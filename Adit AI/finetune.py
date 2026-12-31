"""Fine-tune a Hugging Face causal chat model from JSONL examples."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChatDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": example["question"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full = self.tokenizer.apply_chat_template(
            [
                {"role": "user", "content": example["question"]},
                {"role": "assistant", "content": example["answer"]},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        input_ids = self.tokenizer(full, add_special_tokens=False)["input_ids"]
        input_ids = input_ids[:self.max_length]
        labels = input_ids.copy()
        prompt_length = min(len(prompt_ids), len(labels))
        for label_index in range(prompt_length):
            labels[label_index] = -100
        return {"input_ids": input_ids, "labels": labels}


def collate(batch, pad_id):
    max_length = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    labels = []
    attention_mask = []
    for item in batch:
        padding = max_length - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * padding)
        labels.append(item["labels"] + [-100] * padding)
        attention_mask.append([1] * len(item["input_ids"]) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def load_examples(path):
    examples = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            question = item.get("question")
            answer = item.get("answer")
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError(
                    f"{path}:{line_number}: question and answer must be strings"
                )
            if question.strip() and answer.strip():
                examples.append(
                    {"question": question.strip(), "answer": answer.strip()}
                )
    if not examples:
        raise ValueError(f"No valid examples found in {path}")
    return examples


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--data", default="data/my_data.jsonl")
    parser.add_argument("--output", default="my-model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("epochs and batch-size must be positive")
    if args.learning_rate <= 0 or args.max_length <= 1:
        raise SystemExit("learning-rate must be positive and max-length must be at least 2")

    root = Path(__file__).resolve().parent
    data_path = (root / args.data).resolve()
    examples = load_examples(data_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.train()

    dataset = ChatDataset(examples, tokenizer, args.max_length)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise SystemExit("The tokenizer has no pad token or eos token")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, pad_id),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    step = 0
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            total_loss += loss.item()
            if step == 1 or step % 10 == 0:
                print(f"epoch {epoch}/{args.epochs} step {step} loss {loss.item():.4f}")
        print(f"epoch {epoch}/{args.epochs} average loss {total_loss / len(loader):.4f}")

    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(f"Saved fine-tuned model to {output}")


if __name__ == "__main__":
    main()
