# 01 · GPT-2 architecture

GPT-2 is a stack of identical transformer blocks between a token embedding and
a projection back to the vocabulary. Each block has two parts. In attention,
every position reads from earlier positions. In the MLP, every position is
transformed on its own. Both parts add their result to a running "residual
stream". XL has 48 such blocks, each 1,600 wide, for 1,557,611,200 parameters.
95% of them sit in four matrices per block. This note goes through the pieces
in the order data flows, with the shapes and parameter counts for XL. We use
the same module names as OpenAI and Hugging Face, so the published weights map
onto our model one to one.

## The four sizes

| model | params | layers | width C | heads | head dim |
|---|---|---|---|---|---|
| gpt2 (small) | 124M | 12 | 768 | 12 | 64 |
| gpt2-medium | 355M | 24 | 1024 | 16 | 64 |
| gpt2-large | 774M | 36 | 1280 | 20 | 64 |
| gpt2-xl | 1,558M | 48 | 1600 | 25 | 64 |

All four share a context of 1,024 tokens, a vocabulary of 50,257 BPE tokens,
and a head dimension of 64. Only the depth, width and head count change.

## Data flow

```
idx [B, T]                      token ids
x = wte[idx] + wpe[0..T-1]      [B, T, C]   token + position embeddings
for block in h:                 48 times
    x = x + attn(ln_1(x))       read from earlier positions
    x = x + mlp(ln_2(x))        per-position transformation
x = ln_f(x)
logits = x @ wte.T              [B, T, 50257]
```

**Embeddings.** `wte` is a lookup table with one 1,600-number row per token.
`wpe` is another table, with one row per position (0 to 1023). They are learned
rather than computed from sines and cosines. That is why GPT-2 cannot see more
than 1,024 tokens: no row exists for position 1,024.

**Pre-LayerNorm.** Each sub-layer normalises its *input* (`ln_1`, `ln_2`) and
adds its output to an un-normalised residual. The original 2017 transformer
normalised *after* the addition. Normalising first keeps a clean identity path
from the input to the output, which makes deep stacks easier to train. Because
the residual itself never gets normalised, GPT-2 adds a final `ln_f` before
the output projection.

## Attention

`attn.c_attn` is a single `Linear(1600, 4800)` that computes queries, keys and
values in one matmul. The output is split into three 1,600-wide pieces, and
each piece is reshaped into 25 heads of 64:

```python
q, k, v = self.c_attn(x).split(C, dim=2)          # each [B, T, 1600]
q = q.view(B, T, 25, 64).transpose(1, 2)          # [B, 25, T, 64]
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
y = y.transpose(1, 2).reshape(B, T, C)
y = self.c_proj(y)                                # Linear(1600, 1600)
```

Each head computes `softmax(q kᵀ / √64) v`. The causal mask stops position t
from looking at positions after t. Without it, the model could cheat by reading
the token it is supposed to predict. OpenAI's checkpoint stores this mask as a
buffer (`attn.bias`). We don't need it, because `scaled_dot_product_attention`
applies the mask itself when `is_causal=True`.

Why many small heads instead of one big one? Each head has its own softmax, so
it can attend to a different place: one head might track the previous token
while another tracks the subject of the sentence. The total cost is the same as
one 1,600-wide head.

## MLP

```python
self.gelu = nn.GELU(approximate="tanh")
...
return self.c_proj(self.gelu(self.c_fc(x)))   # 1600 -> 6400 -> 1600
```

The hidden layer is 4× wider than the model. GELU is a smooth version of ReLU.
GPT-2 was trained with the tanh approximation
`0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, so we use the same one. The
exact erf version gives slightly different numbers and would no longer match
the published weights bit for bit.

## Tied embeddings

The output projection `lm_head` reuses `wte`: logit for token v = dot product
of the final hidden vector with row v of `wte`. This works because "which
vector means this token" is the same question on both ends. It saves
50,257 × 1,600 = 80.4M parameters (5.2% of XL), and OpenAI's file has no
`lm_head` tensor at all. In PyTorch, tying means the two modules hold the
*same* `Parameter` object:

```python
self.lm_head.weight = self.transformer.wte.weight
```

Anything that rebuilds parameters (`to_empty`, loading, `.to()`) can quietly
create two separate tensors, which breaks the tie. That is why `tie_weights()`
gets called again after building the model (see note 02).

## Parameter count for XL, by component

One block (C = 1,600):

| tensor | shape | params |
|---|---|---|
| ln_1 weight + bias | 1600 + 1600 | 3,200 |
| attn.c_attn weight + bias | 4800×1600 + 4800 | 7,684,800 |
| attn.c_proj weight + bias | 1600×1600 + 1600 | 2,561,600 |
| ln_2 weight + bias | 1600 + 1600 | 3,200 |
| mlp.c_fc weight + bias | 6400×1600 + 6400 | 10,246,400 |
| mlp.c_proj weight + bias | 1600×6400 + 1600 | 10,241,600 |
| **one block** | | **30,740,800** |

Whole model:

| part | params | share |
|---|---|---|
| wte (also lm_head) | 50,257 × 1,600 = 80,411,200 | 5.2% |
| wpe | 1,024 × 1,600 = 1,638,400 | 0.1% |
| 48 blocks | 48 × 30,740,800 = 1,475,558,400 | 94.7% |
| ln_f | 3,200 | ~0% |
| **total** | **1,557,611,200** | |

A rule of thumb: each block has about 12·C² weights (3C² + C² in attention,
4C² + 4C² in the MLP). For XL that is 12 × 1600² = 30.72M, very close to the
exact figure. Two-thirds of a block is MLP.

The size of the model drives everything else in this project. At 2 bytes per
parameter (float16), XL takes 3.12 GB. At 4 bytes (float32), it takes 6.23 GB,
which an 8 GB Mac cannot train. Note 04 covers that budget.

## Compute per token

A forward pass costs about 2 FLOPs per parameter per token: one multiply and
one add for each weight. That is ≈ 3.1 GFLOP per token for XL. Attention adds
a term that grows with context length, but at 512 tokens it is small next to
the weight matmuls. Note 04 uses this number for the training-speed estimate.

## Initialisation (only for random-weight runs)

`init_weights()` follows GPT-2: every Linear and Embedding is drawn from
N(0, 0.02). The two projections that write into the residual stream
(`attn.c_proj`, `mlp.c_proj`) are scaled down by 1/√(2·n_layer), and biases
start at zero. Each block adds two contributions to the residual, so without
the scaling the residual's variance would grow with depth. For pretrained runs
this init gets overwritten by the loaded weights, and only `configs/xl-bench.toml`
and the tests depend on it.

## Where this lives in the code

- `src/gpt2lora/config.py`: `GPTConfig`, `MODEL_PRESETS` (the four sizes plus
  `tiny` for tests).
- `src/gpt2lora/model.py`: `CausalSelfAttention` (`c_attn`, `c_proj`), `MLP`
  (`c_fc`, `c_proj`), `Block` (`ln_1`, `attn`, `ln_2`, `mlp`), `GPT`
  (`transformer.wte/wpe/drop/h/ln_f`, `lm_head`), `GPT.init_weights`,
  `GPT.tie_weights`, `GPT.num_params`, `create_model`.
- Reference: Karpathy's build-nanogpt `train_gpt2.py`, which this model follows
  closely.
