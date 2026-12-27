# 04 · Fitting GPT-2 XL in 8 GB

The Mac has 8 GB of unified memory, shared by macOS, your apps, the CPU and the
GPU. Metal recommends that one process keep its GPU memory under 5.33 GiB
(5.72 GB). GPT-2 XL takes 6.23 GB in float32, so the weights alone break the
limit before training starts. Four choices bring the training run under
the cap (measured: 4.07 GiB held by the Metal driver at peak):

- float16 weights and activations (3.12 GB)
- LoRA, so the optimizer state is only 59 MB
- gradient checkpointing, so activations stay around 0.2 GB
- one 512-token sequence per micro-batch

This note goes through the budget, then the costs: float16 needs loss
scaling, and checkpointing makes each step about 50% slower.

## The machine

- Apple M2, 8 GB unified memory, fanless MacBook Air (Mac14,2), macOS 26.
- `torch.mps.recommended_max_memory()` = 5.33 GiB. That is Metal's working-set
  recommendation. Past it, macOS starts compressing memory and swapping to
  disk.
- Measured MPS matmul throughput (2048 × 2048, PyTorch 2.16):

| dtype | TFLOPS |
|---|---|
| float32 | 2.35 |
| float16 | 2.54 |
| bfloat16 | 1.24 |

Two things stand out. float16 is barely faster than float32 for matmuls, so
the reason to use it is **memory**: half the bytes per weight. And bfloat16
runs at about half speed on this GPU, so the usual advice to "just use bf16"
does not apply here.

## The budget (estimates, XL, 512 tokens, batch 1)

| item | arithmetic | size |
|---|---|---|
| frozen base weights, fp16 | 1,557,611,200 × 2 B | 3.12 GB |
| LoRA weights + grads + AdamW m, v | 3,686,400 × (4+4+4+4) B | 0.06 GB |
| checkpointed block inputs | 48 × 512 × 1,600 × 2 B | 0.08 GB |
| one block's activations during recompute | rule of thumb below | ~0.06 GB |
| logits, fp16 | 512 × 50,257 × 2 B | 0.05 GB |
| logits upcast to fp32 for the loss | 512 × 50,257 × 4 B | 0.10 GB |
| gradient of the logits | same shape | ~0.10 GB |
| **total** | | **≈ 3.6 GB** |

Measured with `configs/xl-bench.toml` (random weights, no download; the log
prints GiB): `allocated` 3.06 GiB, `driver` 4.07 GiB (4.4 GB), peak process
footprint 4.4 GiB. `allocated` is sampled between steps, when activations
are already freed, so it is roughly weights + LoRA state. The in-step peak
shows up in `driver`, because Metal keeps freed blocks cached; it lands a
little above the table's 3.6 GB because of that caching and temporary
buffers. With two sequences per micro-batch the driver reached 5.07 GiB,
right under the 5.33 GiB cap, and the Mac began swapping: steps got slower and erratic
(37–166 tokens/s instead of a steady 188).

The logits deserve a second look. One sequence of 512 positions × 50,257
vocabulary entries is 25.7M numbers, so the output layer's activations
outweigh all 48 checkpointed block inputs. The loss runs in float32 for
accuracy (a log-softmax over 50,257 entries in fp16 loses precision), which
adds the 103 MB copy.

## float16 and dynamic loss scaling

float16 and bfloat16 both use 16 bits, but split them differently:

| | exponent bits | mantissa bits | largest | smallest normal |
|---|---|---|---|---|
| float16 | 5 | 10 | 65,504 | 6.1e-5 |
| bfloat16 | 8 | 7 | 3.4e38 | 1.2e-38 |

bfloat16 has float32's range, so nothing overflows or underflows. float16 is
more precise but has a narrow range. Gradients flowing backwards through 48
layers are often tiny. In float16, anything below about 6e-8 (the smallest
subnormal) becomes zero, and that signal is lost before it reaches the LoRA
weights.

Loss scaling works around this. Before `backward()`, the loss gets multiplied
by a scale S (initially 2¹² = 4,096). Every gradient along the way is then S
times larger. A gradient of 1e-8 would round to 0 in float16, but scaled it
becomes 4.1e-5, which float16 can store.
The LoRA gradients arrive in float32. Before clipping and the optimizer step,
we divide them by S. Choosing S is the dynamic part:

- If any gradient is inf or NaN, S was too big and something overflowed. We
  skip this optimizer step and halve S.
- After 200 overflow-free steps in a row, we double S, to use as much range
  as possible.

A few skipped steps at the start are normal while S settles. Skips that keep
happening point to a real problem, such as a learning rate that is too high.
With `dtype = "float32"` or `"bfloat16"`, the scaler is disabled and does
nothing.

## Gradient checkpointing

Backpropagation needs the intermediate values (activations) from the
forward pass. A common rule of thumb (Korthikanti et al., 2022) puts one
layer's activations at `s·h·(34 + 5·a·s/h)` bytes in 16-bit precision. Here s
is the sequence length, h the width and a the number of heads. For XL at 512
tokens:

```
512 × 1600 × (34 + 5 × 25 × 512 / 1600) = 512 × 1600 × 74 ≈ 60.6 MB per layer
× 48 layers ≈ 2.9 GB
```

With 3.12 GB of weights on top, that is far past the cap. This is a rough
estimate. The rule assumes the attention matrices (the `5·a·s/h` term) and
the dropout masks are stored. With dropout off there are no masks, and fused
attention kernels, where the backend has them, avoid storing the attention
matrix, so the real figure can be lower. Even the optimistic version (the
`34` term alone, about 1.3 GB) leaves little headroom, and it doubles at
1,024 tokens.

Checkpointing keeps only each block's *input* (512 × 1,600 × 2 B = 1.6 MB per
block) and throws the rest away. In the backward pass, each block's forward is
rerun from its saved input just before that block's gradients are needed. Only
one block's full activations exist at any time.

The cost is one extra forward pass. Counting FLOPs per token for N parameters:

| pass | without checkpointing | with checkpointing |
|---|---|---|
| forward | 2N | 2N |
| recompute | – | 2N |
| backward through activations | 2N | 2N |
| backward for weight gradients | skipped (frozen) | skipped (frozen) |
| **total** | **4N** | **6N** |

The base weights are frozen, so the usual third chunk of backward work
(weight gradients, another 2N) is skipped. The LoRA weight gradients are
tiny. Checkpointing therefore costs 50% more compute and saves gigabytes. To
see the trade on your own machine, try
`uv run gpt2lora-train --config configs/xl-bench.toml grad_checkpointing=false`
and compare memory and tokens/s. Expect it to struggle or swap.

## Speed: estimate, then measurement

The first three bullets are the estimate made before anything ran. The last
one is the measurement from `configs/xl-bench.toml`.

- 6 × 1.56B ≈ 9.3 GFLOP per training token.
- If we achieve 1–1.5 TFLOPS (40–60% of the measured fp16 matmul peak), that
  is about 107–160 tokens/s.
- One optimizer step in `configs/xl-dolly.toml` is 16 × 512 = 8,192 tokens,
  so about 50–80 s per step.
- Measured: **188 tokens/s** (5.5 s per 1,024 tokens). That is about 44 s
  per step and about 3.2 hours for the 260-step Dolly run. 188 × 9.3 GFLOP ≈
  1.75 TFLOPS, about 69% of the measured fp16 matmul peak, better than the
  estimate.

A fanless Air throttles under sustained load. Expect tokens/s to drop after
the first stretch of a long run, and watch the `tok/s` column in the log
rather than trusting the first few steps. Keep the laptop plugged in and on a
hard surface, not on a bed or cushion.

## KV cache memory when sampling

Generation needs no gradients and no optimizer, but it does keep a key/value
cache (note 07). For XL, each token costs 48 layers × 2 (K and V) × 1,600 × 2
bytes = 307 KB. A full 1,024-token context is 315 MB per sequence, and
`--num-samples 4` makes that 1.26 GB. Weights plus one cache fit easily.

## Swap, disk and heat

When memory runs out, macOS first compresses pages, then swaps them to the
internal SSD. A run that swaps does not crash, but it can be many times
slower. Activity Monitor → Memory shows "Memory Pressure" (green, yellow,
red) and "Swap Used". Yellow is acceptable, and sustained red means cut
something.

Swap files live on the same disk as everything else. The weights take
3.12 GB, prepared data and run directories take a few hundred MB more, and
swap can grow by several GB. With 11 GB free, that leaves too little room.
Aim for **about 25 GB free** before a long run. When the disk fills during
swapping, macOS can stall or kill apps.

Things that help, in order of effect:

1. Quit browsers, Electron apps and anything else that holds GPU memory.
2. Reduce `block_size` (for example `block_size=256`). Activations and logits
   shrink in proportion. Raise `grad_accum_steps` if you want to keep the
   tokens per step.
3. Set `sample_interval=0` during long runs, so generation buffers never
   coexist with training state.

## Where this lives in the code

- `src/gpt2lora/device.py`: `pick_device`, `dtype_from_str`, `memory_stats` /
  `format_memory` (the numbers in each log line), `empty_cache`.
- `src/gpt2lora/train.py`: `LossScaler` (scale, `unscale_and_check`,
  `update`), `build_model` (calls `set_gradient_checkpointing`).
- `src/gpt2lora/model.py`: `GPT.set_gradient_checkpointing`, and the per-block
  `torch.utils.checkpoint` call in `GPT.forward` (`use_reentrant=False`). The
  loss is computed in float32.
- `configs/xl-bench.toml`: memory and speed check with random XL weights and
  synthetic tokens.
