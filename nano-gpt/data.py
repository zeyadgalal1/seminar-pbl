"""Tiny Shakespeare: download, character vocabulary and random batches."""
import os
import urllib.request

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "input.txt")
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_data():
    if not os.path.exists(PATH):
        urllib.request.urlretrieve(URL, PATH)
    with open(PATH, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(ids))  # 90% training, 10% validation
    return ids[:split], ids[split:], stoi, itos


def get_batch(ids, block_size, batch_size, device):
    starts = torch.randint(len(ids) - block_size, (batch_size,))
    x = torch.stack([ids[s:s + block_size] for s in starts])
    y = torch.stack([ids[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)
