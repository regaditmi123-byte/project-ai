# My ChatGPT starter

A small project with two ways to run a chatbot:

- **Path A:** train a tiny character-level GPT on local text.
- **Path B:** run an open Hugging Face chat model in a browser.

## Install

Use Python 3.10 or newer:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Path A: tiny GPT

```powershell
python train.py
python chat.py
```

Add training conversations to `input.txt` using `User:` and `Bot:` lines, then train again.
The tiny model is saved as `tiny_gpt.pt`.

## Path B: web chatbot

The first run downloads the selected model. Qwen3-0.6B requires internet and roughly 1.5 GB of disk space:

```powershell
python web_app.py
python web_app.py Qwen/Qwen3-0.6B
```

Open `http://127.0.0.1:8000`.

## Optional fine-tuning

Edit `data/my_data.jsonl`, where each line is `{"question":"...","answer":"..."}`:

```powershell
python finetune.py
python web_app.py my-model
```

## Files

| File | Purpose |
|---|---|
| `input.txt` | Training conversations |
| `tokenizer.py` | Character tokenizer |
| `model.py` | Tiny decoder-only Transformer |
| `train.py` | Train and save the tiny model |
| `chat.py` | Chat with the tiny model |
| `finetune.py` | Fine-tune an open chat model |
| `web_app.py` | Browser chat server |
| `index.html` | Browser interface |
