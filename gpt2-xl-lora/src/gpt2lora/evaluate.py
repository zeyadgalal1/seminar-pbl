"""Loss and perplexity of a model (optionally with a LoRA adapter) on a dataset split.

    gpt2lora-eval --config configs/xl-dolly.toml \\
        --adapter runs/xl-dolly/adapter-best.safetensors --compare --max-batches 50

Unlike the quick estimate during training (a few random windows), this walks the
split in order with non-overlapping windows (`iter_sequential`), so every target
token is scored once and the number is reproducible.

Perplexity = exp(mean loss per target token): the model is "as unsure as if it had
to pick uniformly among that many tokens" at each step. ln(50257) ≈ 10.8, so an
untrained model sits near perplexity 50257, and GPT-2 XL on ordinary English text
is somewhere in the tens.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import torch

from gpt2lora.config import load_train_config
from gpt2lora.data import IGNORE_INDEX, load_dataset
from gpt2lora.device import pick_device, set_seed
from gpt2lora.lora import lora_disabled
from gpt2lora.model import GPT
from gpt2lora.sample import attach_adapter, load_base_model


@torch.no_grad()
def evaluate_loss(model: GPT, dataset, batch_size: int, device: torch.device,
                  max_batches: int | None = None) -> dict[str, Any]:
    """Mean loss over all target tokens of the split (or its first `max_batches` batches).

    The model's loss is the mean over one batch's targets. Instruction data masks out
    prompt tokens, so batches hold different numbers of targets; multiplying each
    batch's mean back by its count and dividing by the grand total gives the true
    per-token mean instead of a mean of means.
    """
    model.eval()
    total_loss, total_tokens, n_batches = 0.0, 0, 0
    for x, y in dataset.iter_sequential(batch_size, max_batches):
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        n = int((y != IGNORE_INDEX).sum())
        total_loss += loss.item() * n
        total_tokens += n
        n_batches += 1
        if n_batches % 25 == 0:
            print(f"  {n_batches} batches, running loss {total_loss / max(total_tokens, 1):.4f}", flush=True)
    if total_tokens == 0:
        raise ValueError("no target tokens to evaluate (split too small for block_size?)")
    mean = total_loss / total_tokens
    return {"loss": mean, "perplexity": math.exp(mean), "target_tokens": total_tokens, "batches": n_batches}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gpt2lora-eval",
        description="Mean target-token loss and perplexity of the base model and/or an adapter.",
    )
    parser.add_argument("--config", help="TOML run config: model, weights, data_dir, block_size, device ...")
    parser.add_argument("--adapter", help="LoRA adapter .safetensors (without it: the base model)")
    parser.add_argument("--compare", action="store_true", help="evaluate base and adapter side by side")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--max-batches", type=int, help="stop after N batches (default: whole split)")
    parser.add_argument("--out", help="also write the results to this JSON file")
    parser.add_argument("overrides", nargs="*", metavar="key=value",
                        help="config overrides, e.g. micro_batch_size=4 device=cpu")
    args = parser.parse_intermixed_args(argv)
    if args.compare and not args.adapter:
        parser.error("--compare needs --adapter (it compares the base model with the adapter)")
    try:
        _run(args)
    except FileNotFoundError as e:  # missing config, data, weights or adapter: a message, not a traceback
        raise SystemExit(f"error: {e}") from None


def _run(args: argparse.Namespace) -> None:
    cfg = load_train_config(args.config, args.overrides)
    device = pick_device(cfg.device)
    set_seed(cfg.seed)  # a random-init base is then the same one train.py built
    model = load_base_model(cfg, device)
    meta = attach_adapter(model, args.adapter, cfg.model) if args.adapter else None
    dataset = load_dataset(cfg.data_dir, args.split, cfg.block_size, vocab_size=cfg.model_config().vocab_size)
    print(f"{cfg.model} on {cfg.data_dir} [{args.split}]: {len(dataset):,} tokens, "
          f"windows of {cfg.block_size}, batch {cfg.micro_batch_size}, device {device}")

    variants: list[tuple[str, Any]] = []
    if args.adapter and args.compare:
        variants.append(("base", lambda: lora_disabled(model)))
    variants.append(("adapter" if args.adapter else "base", nullcontext))

    results: dict[str, dict[str, Any]] = {}
    for name, context in variants:
        print(f"evaluating {name} ...", flush=True)
        with context():
            results[name] = evaluate_loss(model, dataset, cfg.micro_batch_size, device, args.max_batches)

    first = next(iter(results.values()))
    print(f"\n{args.split}: {first['batches']} batches, {first['target_tokens']:,} target tokens")
    print(f"{'':10}{'loss':>10}{'perplexity':>14}")
    for name, r in results.items():
        print(f"{name:10}{r['loss']:>10.4f}{r['perplexity']:>14.2f}")
    if "base" in results and "adapter" in results:
        print(f"{'change':10}{results['adapter']['loss'] - results['base']['loss']:>+10.4f}")

    if args.out:
        report = {"model": cfg.model, "data_dir": cfg.data_dir, "split": args.split,
                  "block_size": cfg.block_size, "adapter": args.adapter, "adapter_metadata": meta,
                  "results": results}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
