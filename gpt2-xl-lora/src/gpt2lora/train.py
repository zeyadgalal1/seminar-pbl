"""The training loop: LoRA fine-tuning of GPT-2 (`gpt2lora-train`).

    gpt2lora-train --config configs/xl-dolly.toml
    gpt2lora-train --config configs/xl-dolly.toml learning_rate=1e-4 max_steps=800

Read `train()` top to bottom: it is the whole story. The ideas, each explained where
it happens:

- Only the LoRA matrices are trained, so only they go into AdamW (build the optimizer).
- Gradient accumulation turns many 1-sequence micro-batches into one big batch.
- The learning rate warms up, then follows a cosine down (get_lr).
- float16 needs dynamic loss scaling so small gradients don't round to zero (LossScaler).
- The gradient norm is clipped so one bad batch can't wreck the adapter.
- Checkpoints are written atomically and hold everything needed to resume exactly,
  and Ctrl-C saves one before exiting.

Files in cfg.out_dir: config.json, log.jsonl, checkpoint.pt, adapter.safetensors,
adapter-best.safetensors, samples.md (see notes/00-design.md).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import Tensor

from gpt2lora.config import TrainConfig, load_train_config, validate
from gpt2lora.data import format_prompt, load_dataset
from gpt2lora.device import (
    dtype_from_str,
    empty_cache,
    format_memory,
    memory_stats,
    pick_device,
    set_seed,
    synchronize,
)
from gpt2lora.lora import (
    LoRALinear,
    apply_lora,
    count_parameters,
    load_lora_state_dict,
    lora_parameters,
    lora_state_dict,
    save_adapter,
)
from gpt2lora.model import GPT
from gpt2lora.sample import complete, load_base_model

# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Learning rate for optimizer step `step` (0-based): linear warmup, then cosine decay.

    Warmup: at the start Adam's moment estimates are built from one or two gradients,
    so its first updates are noisy. Ramping the LR from lr/warmup_steps up to lr over
    the first warmup_steps steps keeps those early updates small until the
    statistics settle.

    Cosine decay: large steps early make fast progress, small steps late let the
    weights settle into a minimum instead of bouncing around it. Half a cosine is a
    smooth path from lr down to lr * min_lr_ratio, reached at max_steps.
    """
    max_lr = cfg.learning_rate
    min_lr = max_lr * cfg.min_lr_ratio
    if step < cfg.warmup_steps:
        return max_lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)  # 0 → 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 → 0
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_model(cfg: TrainConfig, device: torch.device) -> GPT:
    """GPT-2 ready for LoRA training, in the order every entry point uses:

    create_model (init="empty" when pretrained weights will fill it) → load_weights
    (if pretrained) → apply_lora (freezes everything, wraps the target layers) →
    set_gradient_checkpointing.

    The first two steps live in sample.load_base_model, shared with sampling and eval.
    """
    model = load_base_model(cfg, device)
    apply_lora(model, cfg.lora)
    # Checkpointing trades ~1 extra forward pass per step for not storing every
    # layer's activations: the difference between fitting in 8 GB and not.
    model.set_gradient_checkpointing(cfg.grad_checkpointing)
    return model


# ---------------------------------------------------------------------------
# Dynamic loss scaling for float16
# ---------------------------------------------------------------------------


class LossScaler:
    """Dynamic loss scaling, so float16 gradients don't underflow to zero.

    float16 has a 5-bit exponent: values below ~6e-8 round to 0, and many gradients
    in a deep network are that small. Multiplying the loss by a large factor S before
    backward() multiplies every gradient by S too (chain rule), which lifts them into
    float16's range. The LoRA gradients are float32, so before the optimizer step we
    divide them by S again and the update is exactly what it would have been.

    If S is too big some gradient overflows to inf. So S is dynamic: on any inf/nan we
    skip that optimizer step and halve S; after `growth_interval` clean steps in a row
    we try doubling it. S ends up just below the overflow point.

    bfloat16 has float32's exponent range and float32 doesn't need any of this, so for
    those dtypes the scaler is disabled and every method is a no-op. (torch.amp's
    GradScaler does the same job; this class writes it out to show how it works.)
    """

    def __init__(self, enabled: bool, init_scale: float = 2.0**12, growth_interval: int = 200):
        self.enabled = enabled
        self.loss_scale = float(init_scale) if enabled else 1.0
        self.growth_interval = growth_interval
        self.good_steps = 0  # clean steps since the scale last changed

    def scale(self, loss: Tensor) -> Tensor:
        return loss * self.loss_scale if self.enabled else loss

    @torch.no_grad()
    def unscale_and_check(self, params: Iterable[torch.nn.Parameter]) -> bool:
        """Divide the gradients by the scale in place. False if any is inf/nan (skip the step)."""
        if not self.enabled:
            return True
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return True
        for g in grads:
            g.mul_(1.0 / self.loss_scale)
        # Stack the per-tensor checks so there is one GPU→CPU sync, not one per tensor.
        return bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item())

    def update(self, found_inf: bool) -> None:
        if not self.enabled:
            return
        if found_inf:
            self.loss_scale /= 2.0
            self.good_steps = 0
        else:
            self.good_steps += 1
            if self.good_steps >= self.growth_interval:
                self.loss_scale *= 2.0
                self.good_steps = 0

    def state_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "loss_scale": self.loss_scale,
                "good_steps": self.good_steps, "growth_interval": self.growth_interval}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # A run that switches dtype on resume (e.g. float32 → float16) keeps the
        # fresh initial scale instead of the meaningless 1.0 of a disabled scaler.
        if self.enabled and state.get("enabled", True):
            self.loss_scale = float(state["loss_scale"])
            self.good_steps = int(state["good_steps"])
            self.growth_interval = int(state["growth_interval"])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def estimate_val_loss(model: GPT, dataset, cfg: TrainConfig, device: torch.device) -> float:
    """Mean loss over cfg.eval_iters random validation batches of cfg.micro_batch_size.

    The batches come from a NEW generator with the same seed every call, so every
    evaluation of a run scores exactly the same windows: changes between evals are
    the model changing, not the sample. Eval mode turns dropout off (LoRA's too).
    """
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(cfg.seed)
    n = max(1, cfg.eval_iters)
    total = 0.0
    for _ in range(n):
        x, y = dataset.get_batch(cfg.micro_batch_size, rng)
        _, loss = model(x.to(device), y.to(device))
        total += loss.item()
    model.train(was_training)
    return total / n


# ---------------------------------------------------------------------------
# Checkpoints and run files
# ---------------------------------------------------------------------------


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """torch.save to a temp file, then os.replace it over `path`.

    os.replace is atomic on one filesystem: a crash, a Ctrl-C or a dead battery
    in the middle of saving leaves either the old complete checkpoint or the new
    complete one, never a truncated file that would lose a multi-hour run.
    """
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _check_resume_compatible(saved: dict[str, Any], cfg: TrainConfig, path: Path) -> None:
    """The adapter in a checkpoint only makes sense on the same base model and LoRA shape."""
    problems = []
    for key in ("model", "init_from"):
        if saved.get(key) != getattr(cfg, key):
            problems.append(f"{key}: checkpoint has {saved.get(key)!r}, config has {getattr(cfg, key)!r}")
    if saved.get("lora") != dataclasses.asdict(cfg.lora):
        problems.append(f"lora: checkpoint has {saved.get('lora')}, config has {dataclasses.asdict(cfg.lora)}")
    if problems:
        raise ValueError(
            f"cannot resume from {path}, it was trained with different settings:\n  "
            + "\n  ".join(problems)
            + "\nUse the original settings, a new out_dir, or resume=false to start over "
              "(which overwrites this run)."
        )


def _log_event(path: Path, record: dict[str, Any]) -> None:
    # Append and close every time: the file is complete up to the last event even
    # if the process dies, and you can `tail -f` it while training runs.
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"


def _due(step: int, interval: int, max_steps: int) -> bool:
    """Every `interval` steps (0 disables) and at the final step."""
    return interval > 0 and (step % interval == 0 or step == max_steps)


def _write_samples(model: GPT, cfg: TrainConfig, step: int, path: Path) -> None:
    """Generate from every sample prompt and append them to samples.md under '## step N'.

    The sampling seed is the same at every step, so the samples in samples.md show
    how the adapter changes the model's answers rather than different random draws.
    """
    parts = [f"## step {step}\n"]
    for prompt in cfg.sample_prompts:
        text = format_prompt(prompt) if cfg.sample_instruct else prompt
        out = complete(model, text, max_new_tokens=cfg.sample_max_new_tokens,
                       temperature=0.8, top_k=50, seed=cfg.seed)[0]
        shown = out if cfg.sample_instruct else prompt + out  # instruct: response only
        quoted = "\n".join("> " + line for line in prompt.splitlines() or [""])
        parts.append(f"{quoted}\n\n````text\n{shown}\n````\n")
        print(f"--- sample (step {step}) ---\n{shown}\n---")
    with open(path, "a") as f:
        f.write("\n".join(parts) + "\n")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Run (or resume) a LoRA fine-tune described by `cfg`; return a summary dict."""
    validate(cfg)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    adapter_path = out_dir / "adapter.safetensors"
    best_path = out_dir / "adapter-best.safetensors"
    log_path = out_dir / "log.jsonl"
    samples_path = out_dir / "samples.md"

    def summary(steps_done: int, best: float, final_loss: float | None, interrupted: bool = False):
        return {
            "steps_done": steps_done,
            "best_val_loss": best if math.isfinite(best) else None,
            "final_train_loss": final_loss,
            "adapter_path": str(adapter_path) if adapter_path.exists() else None,
            "best_adapter_path": str(best_path) if best_path.exists() else None,
            "out_dir": str(out_dir),
            "interrupted": interrupted,
        }

    # --- 1. Resume? Look at the checkpoint before spending time building the model.
    ckpt = None
    if cfg.resume and ckpt_path.exists():
        # weights_only=True: the file holds only tensors and plain Python values, and
        # loading it this way can't run code hidden in a tampered pickle.
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        _check_resume_compatible(ckpt["config"], cfg, ckpt_path)
        if ckpt["step"] >= cfg.max_steps:
            print(f"{ckpt_path} is already at step {ckpt['step']} (max_steps = {cfg.max_steps}): "
                  f"nothing to do. Raise max_steps to train further.")
            return summary(ckpt["step"], ckpt["best_val_loss"], None)
    else:
        if ckpt_path.exists():
            print(f"resume = false: starting a fresh run in {out_dir} (overwrites its checkpoint)")
        # A fresh run starts its own log and samples, and drops a stale best adapter.
        for p in (log_path, samples_path, best_path):
            p.unlink(missing_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")

    # --- 2. Device, model, data.
    device = pick_device(cfg.device)
    dtype = dtype_from_str(cfg.dtype)
    set_seed(cfg.seed)  # random init, LoRA's A init and dropout are reproducible
    t_load = time.perf_counter()
    model = build_model(cfg, device)
    params = lora_parameters(model)
    assert all(p.dtype == torch.float32 for p in params), "LoRA parameters must be float32"
    trainable, total = count_parameters(model)
    n_lora_layers = sum(isinstance(m, LoRALinear) for m in model.modules())
    mem_after_load = format_memory(device)
    load_seconds = time.perf_counter() - t_load

    vocab_size = cfg.model_config().vocab_size
    train_ds = load_dataset(cfg.data_dir, "train", cfg.block_size, vocab_size=vocab_size)
    val_ds = load_dataset(cfg.data_dir, "val", cfg.block_size, vocab_size=vocab_size) if cfg.eval_interval > 0 else None

    source = cfg.weights_path if cfg.init_from == "pretrained" else "random init"
    epochs = cfg.tokens_per_step * cfg.max_steps / len(train_ds)
    print(f"device {device} | dtype {cfg.dtype} | model {cfg.model} ({source}, loaded in {load_seconds:.1f}s)")
    print(f"params: {total:,} total | {trainable:,} trainable ({100 * trainable / total:.2f}%) | "
          f"LoRA r={cfg.lora.r} alpha={cfg.lora.alpha:g} on {n_lora_layers} layers ({', '.join(cfg.lora.targets)})")
    print(f"tokens per step: {cfg.tokens_per_step:,} = micro_batch {cfg.micro_batch_size} x "
          f"block {cfg.block_size} x grad_accum {cfg.grad_accum_steps}")
    print(f"memory after model load: {mem_after_load}")
    print(f"data {cfg.data_dir}: train {len(train_ds):,} tokens"
          + (f" | val {len(val_ds):,} tokens" if val_ds is not None else "")
          + f" | {cfg.max_steps} steps = {epochs:.2f} epochs")

    # --- 3. Optimizer. Only the LoRA parameters go in. AdamW keeps two float32 moment
    # tensors per parameter it optimizes: for all 1.56B weights of GPT-2 XL that would
    # be 12.5 GB, more than the whole machine. The frozen weights have no gradients and
    # never change, so there is nothing to optimize there anyway; the LoRA matrices are a
    # few million numbers, so the optimizer state is a few tens of MB. They are float32
    # because Adam's small updates would be rounded away in float16.
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2),
                                  weight_decay=cfg.weight_decay)
    scaler = LossScaler(enabled=dtype == torch.float16)
    # The data order comes from this generator. Its state goes into every checkpoint,
    # so a resumed run draws the same batches an uninterrupted run would have.
    rng = np.random.default_rng(cfg.seed)
    step = 0  # optimizer steps completed
    best_val_loss = math.inf
    if ckpt is not None:
        load_lora_state_dict(model, ckpt["lora_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])  # moves its state to the params' device
        scaler.load_state_dict(ckpt["scaler"])
        rng.bit_generator.state = ckpt["numpy_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        best_val_loss = ckpt["best_val_loss"]
        step = ckpt["step"]
        print(f"resumed from {ckpt_path} at step {step} (best val loss {best_val_loss:.4f})")
        del ckpt
    start_step = step
    rng_state = rng.bit_generator.state  # data-RNG state that matches `step`

    last_val: tuple[int, float] | None = None  # (step, val loss) of the latest eval
    last_saved_step: int | None = None

    def save(at_step: int) -> None:
        """checkpoint.pt (everything needed to resume) and adapter.safetensors (to use)."""
        nonlocal last_saved_step
        _save_checkpoint(ckpt_path, {
            "step": at_step,
            "lora_state_dict": {k: v.cpu() for k, v in lora_state_dict(model).items()},
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "numpy_rng": rng_state,
            "torch_rng": torch.get_rng_state(),
            "best_val_loss": best_val_loss,
            "config": cfg.to_dict(),
        })
        val = last_val[1] if last_val is not None and last_val[0] == at_step else None
        save_adapter(adapter_path, model, cfg.lora,
                     {"base_model": cfg.model, "step": at_step, "val_loss": val, "data_dir": cfg.data_dir})
        last_saved_step = at_step

    def evaluate_and_sample(at_step: int) -> None:
        nonlocal best_val_loss, last_val
        if val_ds is not None and _due(at_step, cfg.eval_interval, cfg.max_steps):
            val_loss = estimate_val_loss(model, val_ds, cfg, device)
            last_val = (at_step, val_loss)
            note = f"(best {best_val_loss:.4f})"
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_adapter(best_path, model, cfg.lora,
                             {"base_model": cfg.model, "step": at_step, "val_loss": val_loss,
                              "data_dir": cfg.data_dir})
                note = f"(new best, saved {best_path.name})"
            print(f"step {at_step}/{cfg.max_steps} | val loss {val_loss:.4f} {note}")
            _log_event(log_path, {"event": "eval", "step": at_step, "val_loss": val_loss,
                                  "best_val_loss": best_val_loss, "time": time.time()})
            empty_cache(device)  # hand eval's activation memory back before training resumes
        if cfg.sample_prompts and _due(at_step, cfg.sample_interval, cfg.max_steps):
            model.eval()
            _write_samples(model, cfg, at_step, samples_path)
            model.train()
            empty_cache(device)

    # --- 4. The loop.
    print(f"training steps {start_step + 1}..{cfg.max_steps}")
    train_loss: float | None = None
    step_time_avg: float | None = None
    skipped = 0
    interrupted = False
    model.train()  # dropout on; gradient checkpointing only runs in train mode
    try:
        if step == 0:
            # Baseline before any update: the pretrained model's val loss and samples,
            # so you can see what fine-tuning changes.
            evaluate_and_sample(0)
        for step_idx in range(start_step, cfg.max_steps):
            t0 = time.perf_counter()
            lr = get_lr(step_idx, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            # Gradient accumulation. Memory allows only micro_batch_size sequences per
            # forward/backward, and one 512-token sequence gives a very noisy gradient.
            # backward() ADDS into .grad, so running grad_accum_steps micro-batches before
            # one optimizer step gives the gradient of the whole big batch. Dividing each
            # loss by grad_accum_steps makes that the gradient of the MEAN loss (a plain sum
            # would make the step size grow with grad_accum_steps).
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for _ in range(cfg.grad_accum_steps):
                x, y = train_ds.get_batch(cfg.micro_batch_size, rng)
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum_steps
                loss_sum += loss.detach()  # stays on the device: no sync per micro-batch
                scaler.scale(loss).backward()

            ok = scaler.unscale_and_check(params)
            scaler.update(found_inf=not ok)
            gnorm = math.inf
            if ok:
                # Clip the global gradient norm: one unusual batch can produce a huge
                # gradient, and capping the update size stops it from wrecking the
                # adapter. With grad_clip = 0, max_norm=inf only measures the norm.
                max_norm = cfg.grad_clip if cfg.grad_clip > 0 else math.inf
                gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm).item()
                ok = math.isfinite(gnorm)  # without a scaler (fp32/bf16), still never apply nan
            if ok:
                optimizer.step()
            else:
                skipped += 1
            step = step_idx + 1
            rng_state = rng.bit_generator.state

            synchronize(device)  # wait for the GPU, or the timing below would be fiction
            dt = time.perf_counter() - t0
            train_loss = loss_sum.item()
            # Exponential moving average of the step time for the ETA: smooth, and it
            # forgets the slow first steps (kernel compilation, memory warm-up).
            step_time_avg = dt if step_time_avg is None else 0.9 * step_time_avg + 0.1 * dt

            # Log at every log_interval, and also the first step of a run (quick feedback).
            if cfg.log_interval > 0 and (_due(step, cfg.log_interval, cfg.max_steps) or step == start_step + 1):
                tok_s = cfg.tokens_per_step / dt
                eta = _format_duration(step_time_avg * (cfg.max_steps - step))
                line = (f"step {step}/{cfg.max_steps} | loss {train_loss:.3f} | lr {lr:.2e} | "
                        f"gnorm {gnorm:.3g} | {tok_s:,.0f} tok/s | {dt:.3g}s/step | "
                        f"mem {format_memory(device)} | eta {eta}")
                if scaler.enabled:
                    line += f" | scale {scaler.loss_scale:g}"
                if not ok:
                    line += " | SKIPPED (inf/nan gradients)"
                print(line, flush=True)
                _log_event(log_path, {
                    "event": "train", "step": step, "loss": train_loss, "lr": lr,
                    "gnorm": gnorm if math.isfinite(gnorm) else None, "tok_per_s": tok_s,
                    "step_time": dt, "loss_scale": scaler.loss_scale, "skipped_steps": skipped,
                    "time": time.time(), "memory": memory_stats(device),
                })

            evaluate_and_sample(step)
            if cfg.save_interval > 0 and step % cfg.save_interval == 0:
                save(step)
        if last_saved_step != step:
            save(step)
    except KeyboardInterrupt:
        # Save the last COMPLETED step: its weights, optimizer state and data-RNG state
        # all match, so resuming repeats the interrupted step from its start.
        print(f"\ninterrupted: saving a checkpoint for step {step} ...", flush=True)
        save(step)
        print(f"saved {ckpt_path}. To continue, run the same command again "
              f"(with resume = true, the default); training restarts after step {step}.")
        interrupted = True

    if not interrupted:
        best = f"{best_val_loss:.4f}" if math.isfinite(best_val_loss) else "n/a"
        print(f"done: {step} steps | best val loss {best} | adapter {adapter_path}")
    return summary(step, best_val_loss, train_loss, interrupted)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gpt2lora-train",
        description="LoRA fine-tuning of GPT-2. Settings come from a TOML config, "
                    "then key=value overrides, e.g. learning_rate=1e-4 lora.r=16.",
    )
    parser.add_argument("--config", help="TOML run config (see configs/)")
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides")
    args = parser.parse_intermixed_args(argv)
    try:
        train(load_train_config(args.config, args.overrides))
    except FileNotFoundError as e:  # missing config, data or weights: a message, not a traceback
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()
