# 06 · The training loop

`train()` in `src/gpt2lora/train.py` is one loop that you can read top to
bottom. Each optimizer step runs 16 forward/backward passes of one 512-token
sequence, which is 8,192 tokens. It unscales and checks the float16 gradients,
clips them, and takes one AdamW step on the 3.7M LoRA parameters only. The
learning rate warms up for 20 steps and then follows a cosine curve down to
10% of its peak. Every 50 steps the loop scores the same validation windows,
and the best result is saved as `adapter-best.safetensors`. Every 25 steps,
and on Ctrl-C, it writes an atomic checkpoint, so a long run on a laptop can
stop at any point and resume where it left off.

## One step, in outline

```python
lr = get_lr(step_idx, cfg)
optimizer.zero_grad(set_to_none=True)
for _ in range(cfg.grad_accum_steps):                  # 16
    x, y = train_ds.get_batch(cfg.micro_batch_size, rng)   # [1, 512] each
    _, loss = model(x.to(device), y.to(device))
    loss = loss / cfg.grad_accum_steps
    scaler.scale(loss).backward()                      # grads ADD into .grad
ok = scaler.unscale_and_check(params)                  # divide by S; inf/nan?
scaler.update(found_inf=not ok)
if ok:
    gnorm = clip_grad_norm_(params, cfg.grad_clip)     # 1.0
    optimizer.step()                                   # skipped if not ok
```

## AdamW on the LoRA parameters only

```python
params = lora_parameters(model)                         # 96 A's and 96 B's for XL
optimizer = torch.optim.AdamW(params, lr=2e-4, betas=(0.9, 0.999), weight_decay=0.0)
```

AdamW keeps two float32 buffers (m and v) for every parameter it optimizes.
For all 1.56B weights that would be 12.5 GB, more than the whole machine. The
frozen weights have no gradients and never change, so the optimizer only gets
the LoRA matrices: 2 × 3,686,400 × 4 bytes ≈ 29.5 MB of state. Weight decay
defaults to 0. Decay on LoRA weights would pull ΔW = B·A towards zero, which
means towards the base model. That can act as a mild regulariser if you want
one (`weight_decay=0.01`).

## Gradient accumulation

Memory allows one 512-token sequence per forward/backward (note 04). The
gradient from one sequence is very noisy, because one Dolly example might be
poetry and the next a SQL question. `backward()` *adds* into `.grad`, so
running 16 micro-batches before a single optimizer step gives the gradient of
the 16 together. Each loss is divided by 16, so the sum is the gradient of the
*mean* loss. Without that, the step size would grow with `grad_accum_steps`.

One subtlety: each micro-batch's loss is already a mean over *its own*
target tokens. Accumulating this way gives each sequence equal weight, not
each token. A window with 100 response tokens counts as much as one with 400.
That is a common, simple choice. Weighting by tokens would need the target
counts of all 16 sequences before the first backward.

## Learning-rate schedule

`get_lr(step, cfg)` takes the 0-based step index. With the Dolly config
(`learning_rate = 2e-4`, `warmup_steps = 20`, `max_steps = 260`,
`min_lr_ratio = 0.1`):

| step index | phase | learning rate |
|---|---|---|
| 0 | warmup: lr × 1/20 | 1.0e-5 |
| 9 | warmup: lr × 10/20 | 1.0e-4 |
| 19 | warmup ends | 2.0e-4 |
| 140 | cosine, halfway | 1.1e-4 |
| 259 | cosine, end | ≈ 2.0e-5 |

```
progress = (step - warmup) / (max_steps - warmup)          # 0 -> 1
lr = min_lr + 0.5 * (1 + cos(pi * progress)) * (max_lr - min_lr)
```

Why warm up? At the start, Adam's moment estimates rest on one or two
gradients, so the first updates are erratic. Starting small keeps them
harmless while the statistics settle. Why a cosine? Large steps early make
fast progress, and small steps late let the weights settle instead of
bouncing around. Changing `max_steps` on resume reshapes the curve from that
point on, so pick it before you start if you can.

## Loss scaling and skipped steps

In float16 the scaler multiplies each loss by S (initially 4,096) before
`backward()`. Afterwards `unscale_and_check` divides the float32 LoRA
gradients by S and checks them for inf/NaN (note 04 explains why). If it
finds any, the optimizer step is **skipped**, S is halved, and the log line
ends in `SKIPPED (inf/nan gradients)`. A skipped step still counts towards
`max_steps`, so the schedule stays on time. A few skips early on are normal.
Many skips mean something is wrong (often a learning rate that is too high).
The log shows the current `scale`.

## Gradient clipping

After unscaling, `clip_grad_norm_` measures the norm of all LoRA gradients
taken together as one long vector. If it is above `grad_clip` (1.0), every
gradient is scaled down so the norm becomes exactly 1.0. The direction stays
the same and only the size is capped. This keeps one unusual batch from
throwing the adapter far off course. Order matters: clipping before
unscaling would compare a gradient that is still 4,096× too large against
1.0. The log's `gnorm` is the norm *before* clipping. Values well above 1
every step suggest the learning rate is too high. With `grad_clip=0`, the
norm is still measured and logged but not capped.

## Evaluation with fixed seeds

`estimate_val_loss` puts the model in eval mode (dropout off, LoRA's too).
It averages the loss over `eval_iters` (10) validation windows, and draws
those windows from a **new generator with the same seed on every call**.
Every evaluation in a run scores exactly the same 10 windows, so a change in
val loss comes from the model, not from a luckier sample. Ten 512-token
windows are a small sample, so treat the absolute number as rough. Its trend
is what you should watch. For a full number over the whole split, use
`gpt2lora-eval`, which walks every window once (`iter_sequential`).

Evaluation runs at step 0 (before any update, the pretrained baseline), every
`eval_interval` steps, and at the final step. When val loss beats the best so
far, the adapter is saved to `adapter-best.safetensors`. If you train for too
long, train loss keeps falling while val loss turns upwards. `adapter.safetensors`
then holds the latest weights, and `adapter-best` holds the ones from before
it started to overfit.

At `sample_interval` steps (and at step 0), the loop also generates from each
of `sample_prompts`, with temperature 0.8, top-k 50 and the run's seed, and
appends the results to `samples.md` under `## step N`. The seed is the same
every time, so the samples show how the adapter changes the answers rather
than different random draws.

## Logs

Every `log_interval` steps, one line is printed and one JSON object is
appended to `log.jsonl`:

```
step 12/260 | loss 1.912 | lr 1.20e-04 | gnorm 0.41 | 188 tok/s | 43.6s/step | mem allocated=3.06G driver=4.07G peak_rss=0.42G | eta 3h00m | scale 4096
```

(Speed and memory are from the measured bench run in note 04; loss and gnorm
are illustrative.) `log.jsonl` also gets
`eval` events. Each write appends and closes the file, so `tail -f
runs/xl-dolly/log.jsonl` works while training runs, and the file is complete
up to the last event even after a crash. The ETA uses an exponential moving
average of step time, so the slow first steps (kernel compilation, memory
warm-up) soon stop distorting it.

## Checkpoints, written atomically

Every `save_interval` (25) steps, at the end, and on Ctrl-C, the loop writes:

- `checkpoint.pt`, holding:
  - the step, the LoRA tensors, the AdamW state and the loss-scaler state
  - the data RNG state and the CPU torch RNG state
  - the best val loss and the full config
  That comes to about 45 MB for the default XL adapter. The base weights are
  never in it.
- `adapter.safetensors`: the latest adapter (about 15 MB), ready for
  `gpt2lora-sample`.

`_save_checkpoint` writes `checkpoint.pt.tmp` and then calls `os.replace()`
to move it over `checkpoint.pt`. On one filesystem that rename is atomic. A
crash, a Ctrl-C or a dead battery in the middle of a save leaves either the
old complete checkpoint or the new complete one, never a truncated file that
would lose hours of training. Adapters are saved the same way.

## Ctrl-C and resume

Ctrl-C saves the last *completed* step. Its weights, optimizer state and
data-RNG state all describe the same moment, so resuming repeats the
interrupted step from its start. To continue, run the same command again:

```
uv run gpt2lora-train --config configs/xl-dolly.toml
```

With `resume = true` (the default) and a `checkpoint.pt` in `out_dir`, the
loop restores everything and carries on with the next step. The data RNG is
restored too, so the resumed run draws the same batches an uninterrupted run
would have. The GPU's dropout RNG is not saved, so dropout masks differ after
a resume, which doesn't matter in practice. The checkpoint's `model`,
`init_from` and `lora` settings must match the config, because an adapter of
a different shape cannot continue. Other settings can change. To train
further, raise `max_steps`:

```
uv run gpt2lora-train --config configs/xl-dolly.toml max_steps=600
```

`resume=false` starts a fresh run in the same `out_dir`. It overwrites the
checkpoint and deletes the old `log.jsonl`, `samples.md` and
`adapter-best.safetensors`, so use a new `out_dir` if you want to keep them.

## Where this lives in the code

- `src/gpt2lora/train.py`: `get_lr`, `build_model`, `LossScaler`,
  `estimate_val_loss`, `_save_checkpoint` (temp file + `os.replace`),
  `_check_resume_compatible`, `_write_samples`, `train`, and `main` (the
  `gpt2lora-train` CLI).
- `src/gpt2lora/config.py`: `TrainConfig` (every knob above),
  `load_train_config` (TOML + `key=value` overrides).
- `src/gpt2lora/lora.py`: `lora_parameters`, `lora_state_dict`,
  `save_adapter`.
- `src/gpt2lora/data.py`: `TokenDataset.get_batch` (training windows),
  `iter_sequential` (full evaluation).
