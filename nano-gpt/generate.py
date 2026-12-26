"""Load model.pth and write Shakespeare-style text."""
import os

import torch

from data import HERE
from model import GPT

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(os.path.join(HERE, "model.pth"), map_location=device)
stoi = ckpt["stoi"]
itos = {i: c for c, i in stoi.items()}
model = GPT(len(stoi), **ckpt["config"]).to(device).eval()
model.load_state_dict(ckpt["model"])

start = torch.zeros((1, 1), dtype=torch.long, device=device)  # index 0 is newline
text = "".join(itos[i] for i in model.generate(start, 1000)[0].tolist())
print(text)
with open(os.path.join(HERE, "sample.txt"), "w", encoding="utf-8") as f:
    f.write(text)
