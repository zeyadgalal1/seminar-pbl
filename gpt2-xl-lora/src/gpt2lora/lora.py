"""LoRA: Low-Rank Adaptation of a frozen model (Hu et al., 2021, arXiv:2106.09685).

The idea in one paragraph. Fine-tuning changes a pretrained weight W (shape
[out, in]) into W + ΔW. The LoRA paper's hypothesis is that the useful ΔW has a
low "intrinsic rank", so instead of learning a full [out, in] matrix we learn two
thin ones and write

    ΔW = (alpha / r) · B @ A        A: [r, in],  B: [out, r],  r << min(in, out)

W itself stays FROZEN: no gradients, no optimizer state, and it can stay in
float16. For one GPT-2 XL attention projection (in=1600, out=4800) a full update
has 7.7M numbers; with r=8 LoRA trains 8·(1600 + 4800) = 51,200, about 150x fewer.
That is what lets a 1.56B-parameter model be fine-tuned in 8 GB: the optimizer only
holds state for the tiny A and B matrices.

Details that follow the paper (and Microsoft's reference implementation, loralib):

- B starts at zero and A at a small random value, so ΔW = 0 at step 0: a freshly
  wrapped model computes exactly what the pretrained model computes, and training
  starts from the pretrained behaviour rather than from a random perturbation of it.
  (A must not also be zero, or both gradients would be zero forever.)
- The update is scaled by alpha / r. The paper notes that with Adam, tuning alpha is
  roughly the same as tuning the learning rate, so they fix alpha and let the scaling
  "reduce the need to retune hyperparameters when we vary r".
- Because ΔW has W's shape, it can be added into W after training ("merging"). The
  merged model is an ordinary model: zero extra inference latency, which the paper
  stresses as an advantage over adapter layers. Subtracting it again ("unmerging")
  gives the base model back, so one base can serve many adapters.

Here A and B are always float32 even when the base is float16: they are small, so
full precision costs little memory, and float32 master weights keep the many tiny
AdamW updates from being rounded away.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch import Tensor

from .config import LoRAConfig

__all__ = [
    "LoRALinear",
    "apply_lora",
    "lora_parameters",
    "lora_state_dict",
    "load_lora_state_dict",
    "merge_lora",
    "unmerge_lora",
    "lora_disabled",
    "count_parameters",
    "save_adapter",
    "load_adapter",
]


class LoRALinear(nn.Module):
    """An nn.Linear with a trainable low-rank update:  y = x Wᵀ + b + s · x Aᵀ Bᵀ.

    The original layer is kept as `self.base` (frozen, in its own dtype), so the
    pretrained weight's state-dict key becomes e.g. "...attn.c_attn.base.weight",
    and the new parameters are "...attn.c_attn.lora_A" / "...attn.c_attn.lora_B".

    Flags:
      merged  - ΔW has been added into base.weight; forward runs the base layer only.
      enabled - when False the LoRA branch is skipped (base-model behaviour), which is
                how `lora_disabled` compares base vs adapted outputs without copying
                the model.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear wraps nn.Linear, got {type(base).__name__}")
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")

        self.base = base
        # Freeze the pretrained weights: LoRA's whole point is that W never changes
        # during training, so it needs no gradient and no optimizer state.
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / r

        # A and B live next to W (same device) but in float32 whatever W's dtype is.
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=torch.float32))
        # Same init as nn.Linear's default (and loralib): uniform with bound 1/sqrt(in).
        # B is zero, so B @ A = 0 and the wrapped layer starts as the identity edit.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Dropout on the LoRA branch's input only (the frozen path never sees it).
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.merged = False
        self.enabled = True

    # Read-only proxies, so code that inspects a Linear (shapes, dtype, device) keeps
    # working on a wrapped one. They are properties, not registered parameters, so the
    # weight is not counted twice by .parameters() or saved twice by state_dict().
    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged or not self.enabled:
            # Merged: ΔW is already inside base.weight, adding it again would double it.
            # Disabled: we want the pretrained model's output.
            return out
        # Compute the branch in float32 (A and B's dtype). Multiplying x by A first
        # gives an [..., r] tensor, so we never build the [out, in] matrix B @ A:
        # the cost is r·(in + out) per token instead of in·out.
        h = self.lora_dropout(x).to(self.lora_A.dtype)
        delta = (h @ self.lora_A.T @ self.lora_B.T) * self.scaling
        # Cast back so the layer's output dtype is the base's (e.g. float16). Autograd
        # casts the gradient back to float32 on the way into A and B.
        return out + delta.to(out.dtype)

    def delta_weight(self) -> Tensor:
        """ΔW = (alpha / r) · B @ A as a float32 [out, in] tensor (W's layout)."""
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """Fold ΔW into the frozen weight, W ← W + ΔW, so inference costs nothing extra.

        The sum is done in float32 and rounded to W's dtype once. With a float16 base
        that rounding loses information, so merge() followed by unmerge() gives back W
        only approximately (to within about one float16 ulp per element), not exactly.
        For a bit-exact base model, use `lora_disabled` instead of unmerging.
        Calling merge() on an already merged layer does nothing.
        """
        if self.merged:
            return
        w = self.base.weight
        w.copy_((w.float() + self.delta_weight()).to(w.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Undo merge(): W ← W - ΔW (approximate for float16 W, see merge()). No-op if not merged."""
        if not self.merged:
            return
        w = self.base.weight
        w.copy_((w.float() - self.delta_weight()).to(w.dtype))
        self.merged = False

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"r={self.r}, alpha={self.alpha:g}, merged={self.merged}, enabled={self.enabled}")


# ---------------------------------------------------------------------------
# Applying LoRA to a model
# ---------------------------------------------------------------------------


def _matches(name: str, target: str) -> bool:
    """True if module name `name` ends with `target` on a dot boundary.

    "attn.c_attn" matches "transformer.h.3.attn.c_attn" but not
    "transformer.h.3.xattn.c_attn"; "c_proj" matches attn.c_proj and mlp.c_proj.
    """
    return name == target or name.endswith("." + target)


def _lora_layers(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    """Yield (qualified name, layer) for every LoRALinear in the model."""
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def _named_lora_params(model: nn.Module) -> dict[str, nn.Parameter]:
    """{"<layer>.lora_A": A, "<layer>.lora_B": B, ...}, with the same keys as model.state_dict()."""
    out: dict[str, nn.Parameter] = {}
    for name, layer in _lora_layers(model):
        prefix = f"{name}." if name else ""
        out[prefix + "lora_A"] = layer.lora_A
        out[prefix + "lora_B"] = layer.lora_B
    return out


def apply_lora(model: nn.Module, cfg: LoRAConfig) -> list[str]:
    """Freeze the whole model, then wrap every targeted nn.Linear in a LoRALinear.

    Afterwards only lora_A / lora_B are trainable: embeddings, LayerNorms, biases and
    every untargeted Linear stay frozen. Returns the sorted names of replaced modules.

    Raises ValueError (before changing anything) if LoRA is already applied to the
    model, or if no nn.Linear matches any of cfg.targets.
    """
    already = [name for name, _ in _lora_layers(model)]
    if already:
        raise ValueError(f"LoRA is already applied to this model (e.g. {already[0]!r})")

    # Collect first, replace afterwards: never mutate a module tree while iterating it.
    matched = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and any(_matches(name, t) for t in cfg.targets)
    ]
    if not matched:
        linears = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
        raise ValueError(f"no nn.Linear matched LoRA targets {cfg.targets}; "
                         f"some Linear layers in this model: {linears[:8]}")

    for p in model.parameters():
        p.requires_grad_(False)

    for name in matched:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)  # "" is the model itself
        base = getattr(parent, child_name)
        setattr(parent, child_name, LoRALinear(base, cfg.r, cfg.alpha, cfg.dropout))
    return sorted(matched)


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The trainable LoRA parameters (A and B of every layer): what the optimizer gets."""
    return list(_named_lora_params(model).values())


def lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Only the adapter: {"<layer>.lora_A": A, "<layer>.lora_B": B}, detached.

    The keys match model.state_dict(), so an adapter is a few MB instead of the 3 GB
    base model. Tensors are not copied; save_adapter() moves them to CPU float32.
    """
    return {k: p.detach() for k, p in _named_lora_params(model).items()}


def load_lora_state_dict(model: nn.Module, state_dict: dict[str, Tensor], strict: bool = True) -> None:
    """Copy adapter tensors into the model's existing LoRA parameters, in place.

    Each tensor is cast to its parameter's device and dtype, so an adapter saved as CPU
    float32 loads straight into a model on MPS. With strict=True, missing or unexpected
    keys raise; shape mismatches always raise (like nn.Module.load_state_dict, the
    error is a RuntimeError listing every problem). Refuses to load into merged layers,
    because the merged weight would still contain the old ΔW.
    """
    merged = [name for name, layer in _lora_layers(model) if layer.merged]
    if merged:
        raise RuntimeError(f"cannot load LoRA weights into merged layers {merged}; call unmerge_lora first")

    params = _named_lora_params(model)
    missing = sorted(params.keys() - state_dict.keys())
    unexpected = sorted(state_dict.keys() - params.keys())
    mismatched = [
        f"{k}: checkpoint {tuple(state_dict[k].shape)} vs model {tuple(params[k].shape)}"
        for k in sorted(params.keys() & state_dict.keys())
        if state_dict[k].shape != params[k].shape
    ]

    problems = []
    if strict and missing:
        problems.append(f"missing keys: {missing}")
    if strict and unexpected:
        problems.append(f"unexpected keys: {unexpected}")
    if mismatched:
        problems.append(f"shape mismatches: {mismatched}")
    if problems:
        raise RuntimeError("error loading LoRA state dict:\n  " + "\n  ".join(problems))

    with torch.no_grad():
        for k in params.keys() & state_dict.keys():
            params[k].copy_(state_dict[k])  # copy_ converts device and dtype


def merge_lora(model: nn.Module) -> None:
    """Merge every LoRA layer (W ← W + ΔW): the model then runs at base-model speed."""
    for _, layer in _lora_layers(model):
        layer.merge()


def unmerge_lora(model: nn.Module) -> None:
    """Unmerge every LoRA layer (W ← W - ΔW): float32-accurate for float32 W, approximate for float16."""
    for _, layer in _lora_layers(model):
        layer.unmerge()


@contextmanager
def lora_disabled(model: nn.Module):
    """Inside the block the model behaves like the base model (every LoRA branch skipped).

    Useful for "base vs adapted" comparisons with a single copy of the weights. The
    previous enabled flags are restored on exit, even after an exception. Raises
    RuntimeError if any layer is merged, since its ΔW is baked into the weight and
    skipping the branch would not remove it.
    """
    named = list(_lora_layers(model))
    merged = [name for name, layer in named if layer.merged]
    if merged:
        raise RuntimeError(f"lora_disabled needs unmerged layers, but {merged} are merged; call unmerge_lora first")
    layers = [layer for _, layer in named]
    previous = [layer.enabled for layer in layers]
    for layer in layers:
        layer.enabled = False
    try:
        yield model
    finally:
        for layer, was_enabled in zip(layers, previous):
            layer.enabled = was_enabled


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts.

    model.parameters() yields each Parameter object once, so a tied weight (GPT-2's
    lm_head.weight is transformer.wte.weight) is counted once, not twice.
    """
    params = list(model.parameters())
    trainable = sum(p.numel() for p in params if p.requires_grad)
    total = sum(p.numel() for p in params)
    return trainable, total


# ---------------------------------------------------------------------------
# Adapter files
# ---------------------------------------------------------------------------


def save_adapter(path: str | Path, model: nn.Module, cfg: LoRAConfig, metadata: dict[str, Any] | None = None) -> None:
    """Write the adapter (LoRA tensors only) to a .safetensors file.

    Tensors are stored as CPU float32. safetensors metadata must be str -> str, so the
    LoRA config and the free-form `metadata` dict (base model name, step, ...) are
    stored as JSON strings under "lora_config" and "metadata". The file is written to
    a temporary name and renamed, so an interrupted save never leaves a broken adapter.
    """
    from safetensors.torch import save_file

    sd = lora_state_dict(model)
    if not sd:
        raise ValueError("model has no LoRA layers; call apply_lora first")
    tensors = {k: v.to(device="cpu", dtype=torch.float32).contiguous() for k, v in sd.items()}
    file_meta = {
        "lora_config": json.dumps(dataclasses.asdict(cfg)),
        "metadata": json.dumps(metadata or {}, default=str),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp), metadata=file_meta)
    os.replace(tmp, path)


def load_adapter(path: str | Path) -> tuple[dict[str, Tensor], LoRAConfig, dict[str, Any]]:
    """Read a save_adapter file: (CPU float32 state dict, LoRAConfig, metadata dict).

    The config tells you how to call apply_lora before load_lora_state_dict:

        sd, lora_cfg, meta = load_adapter("runs/xl-dolly/adapter.safetensors")
        apply_lora(model, lora_cfg)
        load_lora_state_dict(model, sd)
    """
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        file_meta = f.metadata() or {}
        state_dict = {k: f.get_tensor(k) for k in f.keys()}
    if "lora_config" not in file_meta:
        raise ValueError(f"{path} is not a LoRA adapter file (no 'lora_config' in its metadata)")
    cfg = LoRAConfig(**json.loads(file_meta["lora_config"]))
    metadata = json.loads(file_meta.get("metadata", "{}"))
    return state_dict, cfg, metadata
