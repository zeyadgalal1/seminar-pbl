"""Tests for gpt2lora.lora on toy module trees that mirror GPT-2's module names.

gpt2lora.model is deliberately not imported here: these tests pin down LoRA's own
behaviour (zero-init identity, freezing, merging, adapter files) on tiny CPU models.
"""

from __future__ import annotations

import copy
import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from gpt2lora.config import LoRAConfig
from gpt2lora.lora import (
    LoRALinear,
    apply_lora,
    count_parameters,
    load_adapter,
    load_lora_state_dict,
    lora_disabled,
    lora_parameters,
    lora_state_dict,
    merge_lora,
    save_adapter,
    unmerge_lora,
)

C, V, N_LAYER = 16, 32, 2  # width, vocab, layers


# ---------------------------------------------------------------------------
# A toy "GPT-2": same module names, much simpler maths
# ---------------------------------------------------------------------------


class ToyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(C, 3 * C)
        self.c_proj = nn.Linear(C, C)

    def forward(self, x):
        q, k, v = self.c_attn(x).split(C, dim=-1)
        return self.c_proj(q * torch.sigmoid(k) + v)  # not attention, but uses both Linears


class ToyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc = nn.Linear(C, 4 * C)
        self.c_proj = nn.Linear(4 * C, C)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(C)
        self.attn = ToyAttn()
        self.ln_2 = nn.LayerNorm(C)
        self.mlp = ToyMLP()

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class ToyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(V, C),
            h=nn.ModuleList([ToyBlock() for _ in range(N_LAYER)]),
            ln_f=nn.LayerNorm(C),
        ))
        self.lm_head = nn.Linear(C, V, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied, as in GPT-2

    def forward(self, idx):
        x = self.transformer.wte(idx)
        for block in self.transformer.h:
            x = block(x)
        return self.lm_head(self.transformer.ln_f(x))


def make_models(targets=("attn.c_attn", "attn.c_proj"), r=4, alpha=8.0, dropout=0.0):
    """(untouched base model, identical copy with LoRA applied, LoRAConfig, replaced names)."""
    base = ToyGPT().eval()
    cfg = LoRAConfig(r=r, alpha=alpha, dropout=dropout, targets=list(targets))
    model = copy.deepcopy(base)
    names = apply_lora(model, cfg)
    return base, model.eval(), cfg, names


def randomize_B(model, std=0.1):
    """B starts at zero; give it values so the adapter actually changes the output."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(0.0, std)


def idx_batch():
    return torch.randint(0, V, (2, 5))


def lora_layers(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


# ---------------------------------------------------------------------------
# LoRALinear
# ---------------------------------------------------------------------------


def test_lora_linear_init_and_proxies():
    base = nn.Linear(12, 20)
    layer = LoRALinear(base, r=4, alpha=8.0)
    assert layer.base is base and layer.scaling == 2.0
    assert layer.lora_A.shape == (4, 12) and layer.lora_B.shape == (20, 4)
    assert layer.lora_A.dtype == layer.lora_B.dtype == torch.float32
    assert torch.count_nonzero(layer.lora_B) == 0           # B = 0 → ΔW = 0
    assert torch.count_nonzero(layer.lora_A) > 0            # A random, or nothing ever learns
    assert layer.lora_A.abs().max() <= 1 / math.sqrt(12)    # kaiming_uniform_(a=√5) bound
    assert layer.in_features == 12 and layer.out_features == 20
    assert layer.weight is base.weight and layer.bias is base.bias
    assert not any(p.requires_grad for p in base.parameters())
    # The proxies are not extra parameters: only base.weight, base.bias, A, B.
    assert sorted(n for n, _ in layer.named_parameters()) == ["base.bias", "base.weight", "lora_A", "lora_B"]


def test_lora_linear_rejects_bad_args():
    with pytest.raises(TypeError):
        LoRALinear(nn.Conv1d(3, 3, 1), r=2, alpha=2)
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(3, 3), r=0, alpha=2)


def test_gpt2_xl_shaped_layer_trainable_count():
    # meta device: no memory allocated, and A/B must follow the base weight's device.
    layer = LoRALinear(nn.Linear(1600, 4800, device="meta"), r=8, alpha=16)
    assert layer.lora_A.device.type == "meta" and layer.lora_B.device.type == "meta"
    trainable, total = count_parameters(layer)
    assert trainable == 8 * (1600 + 4800) == 51_200
    assert total == 1600 * 4800 + 4800 + 51_200


def test_forward_matches_formula():
    torch.manual_seed(1)
    layer = LoRALinear(nn.Linear(6, 5), r=2, alpha=6.0)
    randomize_B(layer)
    x = torch.randn(3, 6)
    expected = layer.base(x) + 3.0 * x @ (layer.lora_B @ layer.lora_A).T
    torch.testing.assert_close(layer(x), expected)


def test_float16_base_keeps_dtype_and_float32_grads():
    base = nn.Linear(16, 24).half()
    layer = LoRALinear(base, r=4, alpha=8)
    randomize_B(layer)
    x = torch.randn(3, 16, dtype=torch.float16, requires_grad=True)
    y = layer(x)
    assert y.dtype == torch.float16
    y.float().sum().backward()
    assert layer.lora_A.grad.dtype == torch.float32 and layer.lora_B.grad.dtype == torch.float32
    assert torch.count_nonzero(layer.lora_A.grad) > 0 and torch.count_nonzero(layer.lora_B.grad) > 0
    assert base.weight.grad is None and base.weight.dtype == torch.float16
    assert x.grad.dtype == torch.float16  # gradients still flow to earlier layers


def test_dropout_only_in_train_mode():
    layer = LoRALinear(nn.Linear(32, 32), r=4, alpha=8, dropout=0.5)
    randomize_B(layer)
    x = torch.randn(4, 32)
    layer.train()
    assert not torch.equal(layer(x), layer(x))  # different dropout masks
    layer.eval()
    assert torch.equal(layer(x), layer(x))


# ---------------------------------------------------------------------------
# apply_lora: matching, freezing, identity at init
# ---------------------------------------------------------------------------


def test_zero_init_is_identity():
    # Even with dropout active in train mode: B = 0 makes the branch exactly zero.
    base, model, _, _ = make_models(targets=["c_attn", "c_proj", "c_fc"], dropout=0.1)
    model.train()
    idx = idx_batch()
    assert torch.equal(model(idx), base(idx))


def test_only_lora_params_trainable():
    base, model, cfg, names = make_models()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith((".lora_A", ".lora_B")) for n in trainable)
    assert len(trainable) == 2 * len(names) == 2 * 2 * N_LAYER
    assert lora_parameters(model) == [p for p in model.parameters() if p.requires_grad]
    expected = N_LAYER * cfg.r * ((C + 3 * C) + (C + C))  # r·(in + out) for c_attn and c_proj
    assert count_parameters(model)[0] == expected


def test_state_dict_key_names():
    _, model, _, _ = make_models()
    keys = set(model.state_dict())
    assert "transformer.h.0.attn.c_attn.base.weight" in keys
    assert "transformer.h.0.attn.c_attn.base.bias" in keys
    assert "transformer.h.0.attn.c_attn.lora_A" in keys
    assert "transformer.h.0.attn.c_attn.lora_B" in keys
    assert "transformer.h.0.mlp.c_fc.weight" in keys  # not targeted, untouched
    assert set(lora_state_dict(model)) == {k for k in keys if k.endswith(("lora_A", "lora_B"))}
    assert not any(t.requires_grad for t in lora_state_dict(model).values())


def test_target_matching_on_dot_boundaries():
    model = nn.ModuleDict({"transformer": nn.ModuleDict({"h": nn.ModuleList([
        nn.ModuleDict({"attn": nn.ModuleDict({"c_attn": nn.Linear(4, 12)}),
                       "xattn": nn.ModuleDict({"c_attn": nn.Linear(4, 12)})})
        for _ in range(2)])})})
    names = apply_lora(model, LoRAConfig(r=2, targets=["attn.c_attn"]))
    assert names == ["transformer.h.0.attn.c_attn", "transformer.h.1.attn.c_attn"]
    assert isinstance(model["transformer"]["h"][0]["xattn"]["c_attn"], nn.Linear)


def test_short_target_matches_every_layer_of_that_name():
    _, _, _, names = make_models(targets=["c_proj"])
    assert names == sorted(f"transformer.h.{i}.{kind}.c_proj" for i in range(N_LAYER) for kind in ("attn", "mlp"))


def test_returns_sorted_names_and_wraps_lm_head():
    _, model, _, names = make_models(targets=["lm_head", "mlp.c_fc"])
    assert names == sorted(names) and "lm_head" in names
    # Wrapping keeps the tie: base.weight is still the embedding's Parameter.
    assert model.lm_head.base.weight is model.transformer.wte.weight


@pytest.mark.parametrize("targets", [["proj"], ["ln_1"], ["attn.c_att"], ["nothing"]])
def test_no_match_raises(targets):
    model = ToyGPT()
    before = {n: p.requires_grad for n, p in model.named_parameters()}
    with pytest.raises(ValueError, match="no nn.Linear matched"):
        apply_lora(model, LoRAConfig(targets=targets))  # "ln_1" matches, but is not a Linear
    # Nothing was changed: not even the freezing.
    assert {n: p.requires_grad for n, p in model.named_parameters()} == before


def test_applying_twice_raises():
    _, model, cfg, _ = make_models()
    with pytest.raises(ValueError, match="already applied"):
        apply_lora(model, cfg)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def test_gradients_reach_A_and_B():
    _, model, _, _ = make_models()
    idx = idx_batch()
    # Step 0: B = 0, so dL/dA = 0 (A's gradient passes through B) but dL/dB != 0.
    F.cross_entropy(model(idx).view(-1, V), idx.view(-1)).backward()
    layer = model.transformer.h[0].attn.c_attn
    assert torch.count_nonzero(layer.lora_B.grad) > 0
    assert torch.count_nonzero(layer.lora_A.grad) == 0
    assert model.transformer.wte.weight.grad is None and layer.base.weight.grad is None
    # One optimizer step makes B non-zero, and from then on A learns too.
    opt = torch.optim.SGD(lora_parameters(model), lr=0.1)
    opt.step()
    opt.zero_grad()
    F.cross_entropy(model(idx).view(-1, V), idx.view(-1)).backward()
    assert torch.count_nonzero(layer.lora_A.grad) > 0
    assert all(p.grad.dtype == torch.float32 for p in lora_parameters(model))


# ---------------------------------------------------------------------------
# Merging and disabling
# ---------------------------------------------------------------------------


def test_merge_matches_lora_forward_and_unmerge_restores():
    _, model, _, _ = make_models(targets=["c_attn", "c_proj", "c_fc"])
    randomize_B(model)
    idx = idx_batch()
    w0 = {n: m.base.weight.clone() for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    with torch.no_grad():
        y_lora = model(idx)
        merge_lora(model)
        assert all(m.merged for m in lora_layers(model))
        y_merged = model(idx)
        merge_lora(model)  # merging twice must not add ΔW twice
        y_merged_again = model(idx)
        unmerge_lora(model)
        y_unmerged = model(idx)
    torch.testing.assert_close(y_merged, y_lora, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y_merged_again, y_merged)
    torch.testing.assert_close(y_unmerged, y_lora, rtol=1e-5, atol=1e-5)
    for n, m in model.named_modules():
        if isinstance(m, LoRALinear):
            assert not m.merged
            torch.testing.assert_close(m.base.weight, w0[n], rtol=0, atol=1e-6)


def test_merge_with_float16_base_is_approximate():
    layer = LoRALinear(nn.Linear(32, 48).half(), r=4, alpha=8)
    randomize_B(layer)
    w0 = layer.base.weight.clone()
    x = torch.randn(5, 32, dtype=torch.float16)
    with torch.no_grad():
        y_lora = layer(x)
        layer.merge()
        y_merged = layer(x)
        layer.unmerge()
    assert y_merged.dtype == torch.float16
    torch.testing.assert_close(y_merged, y_lora, rtol=1e-2, atol=1e-2)
    # Two float16 roundings: close to the original weights, not necessarily bit-equal.
    torch.testing.assert_close(layer.base.weight, w0, rtol=0, atol=1e-3)


def test_lora_disabled_gives_base_output_and_restores():
    base, model, _, _ = make_models()
    randomize_B(model)
    idx = idx_batch()
    y_base, y_lora = base(idx), model(idx)
    assert not torch.allclose(y_base, y_lora)
    with lora_disabled(model):
        assert all(not m.enabled for m in lora_layers(model))
        torch.testing.assert_close(model(idx), y_base)
    assert all(m.enabled for m in lora_layers(model))
    torch.testing.assert_close(model(idx), y_lora)
    # Flags are restored even if the block raises.
    with pytest.raises(KeyError):
        with lora_disabled(model):
            raise KeyError("boom")
    assert all(m.enabled for m in lora_layers(model))


def test_lora_disabled_refuses_merged_model():
    _, model, _, _ = make_models()
    merge_lora(model)
    with pytest.raises(RuntimeError, match="merged"):
        with lora_disabled(model):
            pass


# ---------------------------------------------------------------------------
# State dicts and adapter files
# ---------------------------------------------------------------------------


def test_save_load_adapter_round_trip(tmp_path):
    _, model, cfg, _ = make_models(dropout=0.05)
    randomize_B(model)
    path = tmp_path / "sub" / "adapter.safetensors"
    meta = {"base_model": "toy", "step": 7, "val_loss": 1.25}
    save_adapter(path, model, cfg, meta)

    # The raw file: string metadata holding JSON.
    with safe_open(str(path), framework="pt") as f:
        raw = f.metadata()
    assert json.loads(raw["lora_config"]) == {"r": 4, "alpha": 8.0, "dropout": 0.05,
                                              "targets": ["attn.c_attn", "attn.c_proj"]}
    assert json.loads(raw["metadata"]) == meta

    sd, cfg2, meta2 = load_adapter(path)
    assert cfg2 == cfg and meta2 == meta
    expected = lora_state_dict(model)
    assert sd.keys() == expected.keys()
    for k, v in sd.items():
        assert v.device.type == "cpu" and v.dtype == torch.float32
        assert torch.equal(v, expected[k])

    # A different model with the same config, loaded from the file, computes the same.
    fresh = copy.deepcopy(model)  # same base weights...
    with torch.no_grad():
        for m in lora_layers(fresh):  # ...but different A and B
            m.lora_A.normal_()
            m.lora_B.zero_()
    idx = idx_batch()
    assert not torch.allclose(fresh(idx), model(idx))
    load_lora_state_dict(fresh, sd)
    torch.testing.assert_close(fresh(idx), model(idx))


def test_save_adapter_without_lora_raises(tmp_path):
    with pytest.raises(ValueError):
        save_adapter(tmp_path / "a.safetensors", ToyGPT(), LoRAConfig())


def test_load_keeps_parameter_identity_device_and_dtype():
    _, model, _, _ = make_models()
    params_before = lora_parameters(model)
    sd = {k: torch.ones_like(v, dtype=torch.float64) for k, v in lora_state_dict(model).items()}
    load_lora_state_dict(model, sd)
    params_after = lora_parameters(model)
    assert all(a is b for a, b in zip(params_before, params_after))  # copied in place
    assert all(p.dtype == torch.float32 and torch.all(p == 1) for p in params_after)
    assert all(p.requires_grad for p in params_after)


def test_strict_loading_errors():
    _, model, _, _ = make_models()
    sd = dict(lora_state_dict(model))
    missing_key = "transformer.h.1.attn.c_proj.lora_B"

    partial = {k: v for k, v in sd.items() if k != missing_key}
    with pytest.raises(RuntimeError, match="missing keys.*" + missing_key.replace(".", r"\.")):
        load_lora_state_dict(model, partial)
    load_lora_state_dict(model, partial, strict=False)  # fine when not strict

    extra = {**sd, "transformer.h.0.mlp.c_fc.lora_A": torch.zeros(4, C)}
    with pytest.raises(RuntimeError, match=r"unexpected keys.*mlp\.c_fc\.lora_A"):
        load_lora_state_dict(model, extra)
    load_lora_state_dict(model, extra, strict=False)

    # Shape mismatches raise even when not strict: e.g. an adapter trained with another r.
    wrong = {**sd, "transformer.h.0.attn.c_attn.lora_A": torch.zeros(8, C)}
    for strict in (True, False):
        with pytest.raises(RuntimeError, match=r"shape mismatches.*\(8, 16\).*\(4, 16\)"):
            load_lora_state_dict(model, wrong, strict=strict)


def test_loading_into_merged_model_raises():
    _, model, _, _ = make_models()
    sd = lora_state_dict(model)
    merge_lora(model)
    with pytest.raises(RuntimeError, match="unmerge"):
        load_lora_state_dict(model, sd)


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------


def test_count_parameters_counts_tied_weights_once():
    model = ToyGPT()
    per_block = (C * 3 * C + 3 * C) + (C * C + C) + (C * 4 * C + 4 * C) + (4 * C * C + C) + 2 * (2 * C)
    expected_total = V * C + N_LAYER * per_block + 2 * C  # wte (= lm_head) once, ln_f
    assert count_parameters(model) == (expected_total, expected_total)
    cfg = LoRAConfig(r=2, targets=["attn.c_attn"])
    apply_lora(model, cfg)
    lora = N_LAYER * 2 * (C + 3 * C)
    assert count_parameters(model) == (lora, expected_total + lora)
