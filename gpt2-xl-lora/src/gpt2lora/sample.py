"""Generate text with GPT-2, with or without a LoRA adapter (`gpt2lora-sample`).

    gpt2lora-sample --prompt "The meaning of life is"
    gpt2lora-sample --config configs/xl-dolly.toml \\
        --adapter runs/xl-dolly/adapter-best.safetensors --instruct \\
        --prompt "Give three tips for staying focused." --compare

Without --prompt it runs an interactive loop. The helpers here (load_base_model,
attach_adapter, complete) are also what train.py and evaluate.py use to build a model
and to write samples, so there is one code path for "load GPT-2" and "generate".
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import torch

from gpt2lora.config import TrainConfig, load_train_config
from gpt2lora.data import EOT_TOKEN, format_prompt, get_tokenizer
from gpt2lora.device import dtype_from_str, format_memory, pick_device, set_seed
from gpt2lora.lora import apply_lora, load_adapter, load_lora_state_dict, lora_disabled
from gpt2lora.model import GPT, create_model
from gpt2lora.weights import default_weights_path, load_weights

# ---------------------------------------------------------------------------
# Building a model for inference (shared with train.py and evaluate.py)
# ---------------------------------------------------------------------------


def load_base_model(cfg: TrainConfig, device: torch.device) -> GPT:
    """GPT-2 *without* LoRA: OpenAI's weights from cfg.weights_path, or a random init.

    For pretrained weights the model is created with init="empty" (no point filling
    1.5B parameters with random numbers that load_weights overwrites right away).
    The weights file is checked before anything is allocated, so a missing download
    fails in a second with a useful message instead of after building the model.
    """
    pretrained = cfg.init_from == "pretrained"
    if pretrained and not Path(cfg.weights_path).exists():
        out = "" if Path(cfg.weights_path) == default_weights_path(cfg.model) else f" --out {cfg.weights_path}"
        raise FileNotFoundError(
            f"GPT-2 weights not found at {cfg.weights_path!r}.\n"
            f"Download and convert them once (several GB: do it on your home network):\n"
            f"    gpt2lora-download --model {cfg.model}{out}\n"
            f"or set init_from = \"random\" for a smoke test that needs no weights."
        )
    model = create_model(cfg.model_config(), device=device, dtype=dtype_from_str(cfg.dtype),
                         init="empty" if pretrained else "random")
    if pretrained:
        load_weights(model, cfg.weights_path)
    return model


def attach_adapter(model: GPT, path: str | Path, model_name: str | None = None) -> dict[str, Any]:
    """Add the LoRA adapter saved at `path` to `model`; return the adapter's metadata.

    The adapter file stores the LoRAConfig it was trained with (rank, alpha, which
    layers), and we must wrap exactly those layers with exactly that rank before the
    saved A and B matrices fit, so apply_lora uses the saved config, not the current
    run config.
    """
    state_dict, lora_cfg, meta = load_adapter(path)
    base = meta.get("base_model")
    if model_name is not None and base is not None and base != model_name:
        raise ValueError(f"adapter {path} was trained on {base!r}, but the model is {model_name!r}; "
                         f"pass --model {base} (or a config for {base})")
    apply_lora(model, lora_cfg)
    load_lora_state_dict(model, state_dict)
    return meta


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@torch.no_grad()
def complete(model: GPT, text: str, *, max_new_tokens: int, temperature: float = 0.8,
             top_k: int | None = 50, top_p: float | None = None, num_samples: int = 1,
             seed: int = 1337) -> list[str]:
    """Continue `text`; return `num_samples` continuations (new text only, cut at EOT).

    All samples are generated as one batch (rows of the same prompt), which is much
    faster than one at a time. The sampling RNG is a fresh CPU generator seeded with
    `seed`, so the same call gives the same text: that is what makes "base vs adapter"
    comparisons and samples at different training steps comparable. (A CPU generator
    also gives the same random numbers whatever device the model is on.)
    """
    enc = get_tokenizer()
    device = next(model.parameters()).device
    # encode_ordinary: a literal "<|endoftext|>" in the prompt stays plain text, the same
    # rule data.py uses. An empty prompt starts from EOT, like GPT-2's unconditional samples.
    ids = enc.encode_ordinary(text) or [EOT_TOKEN]
    idx = torch.tensor([ids] * num_samples, dtype=torch.long, device=device)
    generator = torch.Generator().manual_seed(seed)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                         eos_token_id=EOT_TOKEN, generator=generator)
    texts = []
    for row in out[:, len(ids):].tolist():  # generate returns the full prompt first
        if EOT_TOKEN in row:  # EOT ends the document; rows that stopped early are padded with it
            row = row[: row.index(EOT_TOKEN)]
        texts.append(enc.decode(row))
    return texts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpt2lora-sample",
        description="Generate text with GPT-2, optionally with a LoRA adapter. "
                    "Without --prompt, starts an interactive loop.",
    )
    p.add_argument("--config", help="TOML run config: supplies model, weights_path, init_from, "
                                     "dtype, device, seed and sample_instruct (flags below override)")
    p.add_argument("--model", help="model preset (default gpt2-xl)")
    p.add_argument("--weights", help="converted weights file (default weights/<model>-fp16.safetensors)")
    p.add_argument("--init-from", choices=["pretrained", "random"],
                   help="random needs no weights (only useful for smoke tests)")
    p.add_argument("--adapter", help="LoRA adapter .safetensors written by gpt2lora-train")
    p.add_argument("--prompt", help="prompt text; omit for an interactive loop")
    p.add_argument("--instruct", action=argparse.BooleanOptionalAction, default=None,
                   help="wrap the prompt in the instruction template and print only the response")
    p.add_argument("--compare", action="store_true",
                   help="print the base model and the adapter on the same prompt and seed")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--top-k", type=int, default=50, help="0 disables")
    p.add_argument("--top-p", type=float, default=0.95, help="1.0 disables")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, help="default: the config's seed (1337)")
    p.add_argument("--device", help="auto | mps | cuda | cpu (default auto)")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], help="default float16")
    return p


def _resolve_config(args: argparse.Namespace) -> TrainConfig:
    """Config file (or defaults), then CLI flags on top. Only the model fields matter here."""
    cfg = load_train_config(args.config) if args.config else TrainConfig()
    if args.model and args.model != cfg.model:
        cfg.model = args.model
        cfg.weights_path = str(default_weights_path(args.model))  # the config's file is for another model
    if args.weights:
        cfg.weights_path = args.weights
    if args.init_from:
        cfg.init_from = args.init_from
    if args.dtype:
        cfg.dtype = args.dtype
    if args.device:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = args.seed
    cfg.model_config()  # fail early on an unknown model name
    return cfg


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.compare and not args.adapter:
        parser.error("--compare needs --adapter (it compares the base model with the adapter)")
    try:
        _run(args)
    except FileNotFoundError as e:  # missing config, weights or adapter: a message, not a traceback
        raise SystemExit(f"error: {e}") from None


def _run(args: argparse.Namespace) -> None:
    cfg = _resolve_config(args)
    # TrainConfig defaults to sample_instruct=true, so only a real config file may turn it on.
    instruct = args.instruct if args.instruct is not None else (cfg.sample_instruct if args.config else False)

    device = pick_device(cfg.device)
    # Seeding before building makes a random-init model the same one train.py built with
    # this seed, so an adapter trained on a random tiny model still fits its base.
    set_seed(cfg.seed)
    source = cfg.weights_path if cfg.init_from == "pretrained" else "random init"
    print(f"loading {cfg.model} ({source}) on {device} in {cfg.dtype} ...", flush=True)
    model = load_base_model(cfg, device)
    if args.adapter:
        meta = attach_adapter(model, args.adapter, cfg.model)
        print(f"adapter {args.adapter} (step {meta.get('step')}, val loss {meta.get('val_loss')})")
    model.eval()  # no dropout at inference
    print(f"memory: {format_memory(device)}")

    settings = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p if args.top_p < 1.0 else None,
        num_samples=args.num_samples,
        seed=cfg.seed,
    )
    # (label, context-manager factory). Factories, because a @contextmanager object such
    # as lora_disabled(model) can be entered only once and we reuse these per prompt.
    if args.compare:
        variants = [("base model", lambda: lora_disabled(model)), ("with adapter", nullcontext)]
    else:
        variants = [(None, nullcontext)]

    def respond(prompt: str) -> None:
        text = format_prompt(prompt) if instruct else prompt
        for label, context in variants:
            if label:
                print(f"\n=== {label} ===")
            t0 = time.perf_counter()
            with context():  # same seed for both variants: differences come from the adapter
                outputs = complete(model, text, **settings)
            for i, out in enumerate(outputs):
                if len(outputs) > 1:
                    print(f"--- sample {i + 1} ---")
                # Instruct mode shows only the response; plain mode shows the continued text.
                print(out if instruct else prompt + out)
            print(f"[{time.perf_counter() - t0:.1f}s]", flush=True)

    if args.prompt is not None:
        respond(args.prompt)
        return

    print("Interactive mode: type a prompt and press Enter. 'quit' or Ctrl-D exits.")
    while True:
        try:
            prompt = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip() in ("quit", "exit"):
            break
        if not prompt.strip():
            continue
        try:
            respond(prompt)
        except KeyboardInterrupt:  # Ctrl-C stops this generation, not the session
            print("\n(interrupted)")


if __name__ == "__main__":
    main()
