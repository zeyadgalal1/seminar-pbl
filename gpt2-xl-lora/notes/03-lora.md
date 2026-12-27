# 03 · LoRA

Full fine-tuning of GPT-2 XL updates all 1.56B weights. In float32 that means
weights, gradients and two AdamW buffers: about 25 GB, three times this
machine's memory. LoRA (Low-Rank Adaptation, Hu et al. 2021) freezes the
pretrained weights and learns a small correction for a few chosen matrices.
For each matrix W it learns two thin matrices B and A with ΔW = B·A. With rank
8 on the attention projections, that is 3,686,400 trainable numbers, 0.24% of
XL. Their optimizer state fits in 59 MB, and the trained result is a 15 MB
file that sits on top of the unchanged 3.1 GB base model.

## The math

A linear layer computes `y = W x + b`, with W of shape `[d_out, d_in]`. LoRA
adds a second path:

```
y = W x + b + (alpha / r) · B (A x)
A: [r, d_in]      B: [d_out, r]      r much smaller than d_in, d_out
```

The product B·A has the same shape as W, but its rank is at most r. In
effect we fine-tune W to `W + (alpha/r)·B·A` while only storing and training
`r·(d_in + d_out)` numbers.

Worked example for XL's `attn.c_attn` (d_in = 1,600, d_out = 4,800):

- full W: 4,800 × 1,600 = 7,680,000 weights
- LoRA, r = 8: A = 8 × 1,600 = 12,800 and B = 4,800 × 8 = 38,400, so 51,200 in
  total (0.67% of W)

Why should a low-rank update be enough? The LoRA paper's hypothesis is that
the *change* fine-tuning needs has low "intrinsic rank", even though W itself
is full rank. Adapting a model to a new format or style moves it along a few
directions, not all 7.68 million. They found very small ranks worked on their
tasks. Treat that as a finding about those tasks, not a guarantee.

## Computing it cheaply

Never form B·A in the forward pass. Multiply through the narrow middle:

```python
lora = (dropout(x).float() @ A.T) @ B.T * scaling     # [T, 1600] -> [T, 8] -> [T, 4800]
y = base(x) + lora.to(base_dtype)
```

For T = 512 tokens through `c_attn`, the base matmul costs 512 × 1,600 ×
4,800 = 3.9G multiply-adds. The LoRA path costs 512 × 1,600 × 8 + 512 × 8 ×
4,800 = 26M, under 1% extra.

## Initialisation: A random, B zero

`lora_A` uses `kaiming_uniform_(a=√5)`, the same default `nn.Linear` uses, and
`lora_B` starts at zero. So at step 0, B·A = 0 and the adapted model computes
*exactly* the pretrained model. Training starts from GPT-2's real behaviour,
not from a randomly perturbed version of it.

Why not set both to zero? The gradient for B is proportional to `A x`, and
the gradient for A is proportional to `Bᵀ` times the incoming gradient. If
both were zero, both gradients would be zero and nothing would ever move. With
A random, B gets a gradient on the first step. Once B is non-zero, A starts
learning too.

## The alpha / r scale

The LoRA output is multiplied by `scaling = alpha / r`. With the defaults
(alpha = 16, r = 8), that is 2.

The point is that you can change r without retuning the learning rate. Adam
moves each parameter by roughly the learning rate per step, whatever the
gradient's size. A larger r means more such parameters summed into each
output, so the same learning rate would give a bigger effective update.
Dividing by r roughly cancels that. The paper sets alpha once and leaves it
alone. The common habit is alpha = 2r, so if you try `lora.r=16`, set
`lora.alpha=32` as well.

## Dtypes: fp16 base, fp32 adapter

The frozen base layer stays in float16. A and B are float32, and the LoRA path
runs in float32 before its result is cast to the base dtype and added. The
reason is precision. An AdamW step moves each parameter by about the learning
rate, and that is 2e-5 by the end of the cosine schedule. Entries of A start
out as large as 1/√1600 = 0.025, and near 0.025 consecutive float16 numbers
are about 1.5e-5 apart. So in float16, each late-training update would be
rounded to 0, 1 or 2 steps, which is mostly noise. In float32 the spacing
there is about 2e-9. Keeping the 3.7M trainable numbers in float32 costs
3,686,400 × 16 bytes ≈ 59 MB for weights, gradients and both AdamW states.
That is cheap, so there is no need for fp16 "master weight" tricks.

## Which layers

Defaults: `targets = ["attn.c_attn", "attn.c_proj"]`. `c_attn` computes
queries, keys and values in one matrix, so adapting it adapts all three. The
paper adapted only the query and value projections in its GPT-3 experiments.
The MLP is two-thirds of each block's weights, and adapting it too gives more
capacity, which tends to matter more when the new data is far from what GPT-2
saw.

| targets | per layer | XL total (×48) | share of XL |
|---|---|---|---|
| attn.c_attn (8·(1600+4800)) | 51,200 | 2,457,600 | 0.16% |
| + attn.c_proj (8·(1600+1600)) | 76,800 | 3,686,400 | 0.24% |
| + mlp.c_fc + mlp.c_proj (8·(1600+6400) each) | 204,800 | 9,830,400 | 0.63% |

To try the bigger set:

```
uv run gpt2lora-train --config configs/xl-dolly.toml \
    'lora.targets=["attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj"]'
```

Matching uses the end of each module's qualified name, on a dot boundary.
`"attn.c_proj"` matches `transformer.h.7.attn.c_proj` but not
`transformer.h.7.mlp.c_proj`. A bare `"c_proj"` would match both. `lm_head`
and the embeddings are never adapted.

## How apply_lora changes the model

`apply_lora(model, cfg)`:

1. sets `requires_grad = False` on every parameter;
2. replaces each matching `nn.Linear` with a `LoRALinear` that holds the
   original layer as `.base` and adds `lora_A` and `lora_B`;
3. returns the sorted list of replaced names. It raises `ValueError` if
   nothing matched or if LoRA is already applied.

State-dict keys change to match. `transformer.h.0.attn.c_attn.weight` becomes
`transformer.h.0.attn.c_attn.base.weight`, and the new
`transformer.h.0.attn.c_attn.lora_A` and `.lora_B` appear. This is why
`load_weights` must run *before* `apply_lora`. It is also why the model always
calls projections as modules (`self.c_attn(x)`) and never through `.weight`:
an access to `.weight` would bypass the adapter.

Frozen does not mean gradients stop at the frozen layers. To update the LoRA
matrices in layer 3, the gradient has to flow backwards through layers 47 down
to 4, frozen or not. PyTorch skips computing *weight* gradients for frozen
parameters, but it still computes gradients with respect to activations. Note
04 counts what that costs.

## Merging

After training, the update can be folded into the base weight:

```
W ← W + (alpha / r) · B · A      (cast to W's dtype)
```

`merge()` (and `merge_lora(model)` for the whole model) does this. Afterwards
the forward pass runs only the base layer, so the adapter adds no inference
cost. `unmerge()` subtracts the update again. W is float16, so a merge followed
by an unmerge restores W only up to rounding, not bit for bit. Adapter files
always store A and B themselves, never merged weights.

`lora_disabled(model)` is a context manager that switches every adapter off
temporarily. `--compare` in `gpt2lora-sample` and `gpt2lora-eval` uses it to
run the base model and the tuned model from one 3 GB copy in memory.

## Adapters as small files

`save_adapter` writes only `lora_A` and `lora_B`, in float32, to a safetensors
file. Its metadata holds the `LoRAConfig` (as JSON) and a dict such as the base
model name and training step. For the default XL setup that is 3,686,400 × 4
bytes ≈ 14.7 MB, about 1/200 of the 3.12 GB base file. You can keep many
adapters (Dolly, Shakespeare, your own data) for one copy of the base weights.

To use one, rebuild in the fixed order:

```
create_model -> load_weights (base) -> apply_lora (adapter's config) -> load_lora_state_dict
```

`load_adapter` returns the tensors, the `LoRAConfig` and the metadata, so the
same r, alpha and targets are applied before the tensors are loaded.

## Where this lives in the code

- `src/gpt2lora/lora.py`: `LoRALinear` (`forward`, `merge`, `unmerge`),
  `apply_lora`, `lora_parameters`, `lora_state_dict`, `load_lora_state_dict`,
  `merge_lora`, `unmerge_lora`, `lora_disabled`, `count_parameters`,
  `save_adapter`, `load_adapter`.
- `src/gpt2lora/config.py`: `LoRAConfig` (r, alpha, dropout, targets).
- `src/gpt2lora/train.py`: `build_model` calls `apply_lora` after loading
  weights; the optimizer only sees `lora_parameters(model)`.
- Paper: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021.
