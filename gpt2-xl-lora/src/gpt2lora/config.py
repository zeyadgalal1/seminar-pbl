"""Configuration: model shapes, LoRA settings, training settings, and TOML loading.

Everything a run needs is in a `TrainConfig`. It is built from a TOML file plus
optional `key=value` overrides from the command line, e.g.

    gpt2lora-train --config configs/xl-dolly.toml learning_rate=1e-4 lora.r=16
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Model shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPTConfig:
    """Shape of a GPT-2 model. The defaults are GPT-2 small (124M)."""

    block_size: int = 1024  # max context length (GPT-2 learned 1024 position embeddings)
    vocab_size: int = 50257  # GPT-2 BPE vocabulary (50,000 merges + 256 bytes + <|endoftext|>)
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0  # embedding / attention / residual dropout
    layer_norm_eps: float = 1e-5


MODEL_PRESETS: dict[str, GPTConfig] = {
    "gpt2": GPTConfig(n_layer=12, n_head=12, n_embd=768),  # 124M
    "gpt2-medium": GPTConfig(n_layer=24, n_head=16, n_embd=1024),  # 355M
    "gpt2-large": GPTConfig(n_layer=36, n_head=20, n_embd=1280),  # 774M
    "gpt2-xl": GPTConfig(n_layer=48, n_head=25, n_embd=1600),  # 1558M
    # Tiny shape for tests and smoke runs. Random init only: no weights exist for it.
    "tiny": GPTConfig(block_size=128, n_layer=2, n_head=2, n_embd=64),
}

# Where OpenAI's published weights live on the Hugging Face Hub.
HF_REPOS: dict[str, str] = {
    "gpt2": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
    "gpt2-xl": "openai-community/gpt2-xl",
}


def get_model_config(name: str, **overrides: Any) -> GPTConfig:
    """Return the preset shape `name`, with optional field overrides (e.g. dropout=0.1)."""
    if name not in MODEL_PRESETS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODEL_PRESETS)}")
    return dataclasses.replace(MODEL_PRESETS[name], **overrides)


# ---------------------------------------------------------------------------
# LoRA and training settings
# ---------------------------------------------------------------------------


@dataclass
class LoRAConfig:
    r: int = 8  # rank of the low-rank update B @ A
    alpha: float = 16.0  # update is scaled by alpha / r
    dropout: float = 0.05  # dropout on the LoRA branch input
    # Linear layers to adapt, matched against the end of each module's qualified
    # name on a dot boundary ("attn.c_attn" matches "transformer.h.7.attn.c_attn").
    # Also available: "mlp.c_fc", "mlp.c_proj".
    targets: list[str] = field(default_factory=lambda: ["attn.c_attn", "attn.c_proj"])


@dataclass
class TrainConfig:
    # --- model ---
    model: str = "gpt2-xl"  # key into MODEL_PRESETS
    init_from: str = "pretrained"  # "pretrained" (load weights_path) or "random" (no download; tests, benchmarks)
    weights_path: str = "weights/gpt2-xl-fp16.safetensors"
    # dtype of the frozen base weights and activations: "float16" | "bfloat16" | "float32".
    # float16 is the default because bf16 matmuls run at half speed on the M2.
    # LoRA weights are always float32; float16 training uses dynamic loss scaling.
    dtype: str = "float16"
    grad_checkpointing: bool = True
    dropout: float = 0.0  # model dropout (LoRA has its own, in lora.dropout)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    # --- data ---
    data_dir: str = "data/dolly"  # output of gpt2lora-prepare, or "synthetic" for random tokens
    block_size: int = 512  # tokens per training sequence (<= 1024)

    # --- optimisation ---
    micro_batch_size: int = 1  # sequences per forward/backward
    grad_accum_steps: int = 16  # micro-batches per optimizer step
    max_steps: int = 400  # optimizer steps
    learning_rate: float = 2e-4  # peak LR
    min_lr_ratio: float = 0.1  # cosine decays to learning_rate * min_lr_ratio
    warmup_steps: int = 20  # linear warmup steps
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0  # max global grad norm; 0 disables

    # --- eval / sampling / logging (an interval of 0 disables that action) ---
    eval_interval: int = 50
    eval_iters: int = 10  # val batches per evaluation
    sample_interval: int = 100
    sample_prompts: list[str] = field(default_factory=list)
    sample_instruct: bool = True  # wrap sample prompts in the instruction template
    sample_max_new_tokens: int = 64
    log_interval: int = 1

    # --- checkpointing ---
    out_dir: str = "runs/xl-dolly"
    save_interval: int = 25
    resume: bool = True  # continue from out_dir/checkpoint.pt if it exists

    # --- misc ---
    seed: int = 1337
    device: str = "auto"  # auto | mps | cuda | cpu   (ROCm GPUs show up as cuda)

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.block_size * self.grad_accum_steps

    def model_config(self) -> GPTConfig:
        return get_model_config(self.model, dropout=self.dropout)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _coerce(name: str, current: Any, value: Any) -> Any:
    """Match `value` to the type of the field's current value where that is safe."""
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{name}: expected true/false, got {value!r}")
        return value
    if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(current, int) and isinstance(value, float):
        if not value.is_integer():
            raise TypeError(f"{name}: expected an integer, got {value!r}")
        return int(value)
    if isinstance(current, list) and isinstance(value, str):
        return [value]
    return value


def _update(obj: Any, data: dict[str, Any], prefix: str = "") -> None:
    known = {f.name: f for f in dataclasses.fields(obj)}
    for key, value in data.items():
        full = f"{prefix}{key}"
        if key not in known:
            raise KeyError(f"unknown config key {full!r}; known keys: {sorted(known)}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"{full}: expected a table, got {value!r}")
            _update(current, value, prefix=f"{full}.")
        else:
            setattr(obj, key, _coerce(full, current, value))


def _parse_value(text: str) -> Any:
    """Parse an override value as a TOML value; fall back to a bare string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def parse_overrides(overrides: Sequence[str]) -> dict[str, Any]:
    """Turn ["lora.r=16", "out_dir=runs/x"] into {"lora": {"r": 16}, "out_dir": "runs/x"}."""
    nested: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key=value")
        key, text = item.split("=", 1)
        parts = key.strip().split(".")
        node = nested
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(text.strip())
    return nested


def load_train_config(path: str | Path | None = None, overrides: Sequence[str] = ()) -> TrainConfig:
    """Build a TrainConfig from defaults, then the TOML file at `path`, then `overrides`."""
    cfg = TrainConfig()
    if path is not None:
        with open(path, "rb") as f:
            _update(cfg, tomllib.load(f))
    if overrides:
        _update(cfg, parse_overrides(overrides))
    validate(cfg)
    return cfg


def train_config_from_dict(data: dict[str, Any]) -> TrainConfig:
    """Rebuild a TrainConfig from `TrainConfig.to_dict()` output (e.g. from a checkpoint)."""
    cfg = TrainConfig()
    _update(cfg, data)
    return cfg


def validate(cfg: TrainConfig) -> None:
    mc = cfg.model_config()  # raises on unknown model
    if cfg.init_from not in ("pretrained", "random"):
        raise ValueError(f"init_from must be 'pretrained' or 'random', got {cfg.init_from!r}")
    if cfg.dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"dtype must be float16, bfloat16 or float32, got {cfg.dtype!r}")
    if not 1 <= cfg.block_size <= mc.block_size:
        raise ValueError(f"block_size must be in [1, {mc.block_size}] for {cfg.model}, got {cfg.block_size}")
    if cfg.micro_batch_size < 1 or cfg.grad_accum_steps < 1 or cfg.max_steps < 1:
        raise ValueError("micro_batch_size, grad_accum_steps and max_steps must be >= 1")
    if cfg.lora.r < 1:
        raise ValueError("lora.r must be >= 1")
    if not cfg.lora.targets:
        raise ValueError("lora.targets must name at least one layer")
