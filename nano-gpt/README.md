# Week 2: Attention Is All You Need

A decoder-only GPT written in PyTorch (masked multi-head self-attention, no encoder),
trained character by character on Tiny Shakespeare. 6 layers, 6 heads,
embedding size 384, context 256, dropout 0.2, AdamW (lr 3e-4), 5,000 steps.

Paper: Vaswani et al. (2017), https://arxiv.org/abs/1706.03762
Design follows Karpathy, "Let's build GPT" (https://youtu.be/kCc8FmEb12E).

| File | Contents |
|---|---|
| `attention.py` | single-head and multi-head attention |
| `transformer.py` | feed-forward network and block |
| `model.py` | GPT model |
| `data.py` | dataset, vocabulary, batches |
| `train.py` | training loop, writes `train_log.csv` and `model.pth` |
| `generate.py` | text sampling, writes `sample.txt` |

## Run
```powershell
pip install -r requirements.txt
python train.py
python generate.py
```
A CUDA GPU is strongly recommended.
