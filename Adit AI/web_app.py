"""Browser chat server for a Hugging Face causal language model."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


ARGS = parse_args()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAGE = (Path(__file__).resolve().parent / "index.html").read_bytes()
TOKENIZER = None
MODEL = None


def load_model():
    global TOKENIZER, MODEL
    print(f"Loading {ARGS.model} on {DEVICE}...")
    TOKENIZER = AutoTokenizer.from_pretrained(ARGS.model)
    MODEL = AutoModelForCausalLM.from_pretrained(
        ARGS.model,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    MODEL.eval()


@torch.no_grad()
def reply(messages):
    if TOKENIZER is None or MODEL is None:
        raise RuntimeError("Model has not been loaded")
    text = TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = TOKENIZER(text, return_tensors="pt").to(DEVICE)
    output = MODEL.generate(
        **inputs,
        max_new_tokens=400,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
    )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, body, status=200, content_type="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, body, status=200):
        self.send_bytes(
            json.dumps(body).encode("utf-8"),
            status=status,
            content_type="application/json",
        )

    def do_GET(self):
        if self.path in {"/", "/index.html"}:
            self.send_bytes(PAGE, content_type="text/html")
        elif self.path == "/health":
            self.send_json({"status": "ok", "model": ARGS.model})
        else:
            self.send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        if self.path != "/chat":
            self.send_json({"error": "Not found"}, status=404)
            return
        if "application/json" not in self.headers.get("Content-Type", ""):
            self.send_json({"error": "Content-Type must be application/json"}, status=415)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")

            cleaned = []
            for message in messages[-10:]:
                if not isinstance(message, dict):
                    raise ValueError("Each message must be an object")
                role = message.get("role")
                content = message.get("content")
                if role not in {"user", "assistant"} or not isinstance(content, str):
                    raise ValueError("Messages require role and string content")
                content = content.strip()
                if content:
                    cleaned.append({"role": role, "content": content[:4000]})
            if not cleaned:
                raise ValueError("messages cannot be empty")

            answer = reply(cleaned)
            self.send_json({"reply": answer})
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            self.send_json({"error": str(error)}, status=400)
        except Exception:
            traceback.print_exc()
            self.send_json({"error": "Model generation failed"}, status=500)

    def log_message(self, format, *args):
        print(f"{self.address_string()} - {format % args}")


if __name__ == "__main__":
    load_model()
    print(f"Open http://{ARGS.host}:{ARGS.port}")
    HTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
