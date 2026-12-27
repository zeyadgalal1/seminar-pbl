"""Integration tests: the real GPT model with LoRA applied (tiny shapes, CPU unless marked mps)."""

from __future__ import annotations

import pytest
import torch

from gpt2lora.config import LoRAConfig
from gpt2lora.lora import (
    apply_lora,
    count_parameters,
    load_adapter,
    load_lora_state_dict,
    lora_disabled,
    lora_parameters,
    merge_lora,
    save_adapter,
    unmerge_lora,
)
from gpt2lora.model import create_model

LORA = LoRAConfig(r=8, alpha=16.0, dropout=0.0, targets=["attn.c_attn", "attn.c_proj"])


def _model(tiny_config, dtype=torch.float32, device="cpu"):
    model = create_model(tiny_config, device=device, dtype=dtype, init="random")
    model.eval()
    return model


def _randomise_lora(model, scale=0.05):
    with torch.no_grad():
        for p in lora_parameters(model):
            p.normal_(0, scale)


def _batch(tiny_config, B=2, T=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, tiny_config.vocab_size, (B, T), generator=g)
    return x, torch.roll(x, -1, dims=1)


def test_fresh_lora_is_identity_and_only_lora_trains(tiny_config):
    model = _model(tiny_config)
    x, _ = _batch(tiny_config)
    before, _ = model(x)
    replaced = apply_lora(model, LORA)
    after, _ = model(x)
    assert torch.equal(before, after)
    assert len(replaced) == 2 * tiny_config.n_layer
    trainable, total = count_parameters(model)
    C = tiny_config.n_embd
    per_layer = 8 * (C + 3 * C) + 8 * (C + C)
    assert trainable == per_layer * tiny_config.n_layer
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    assert model.lm_head.weight is model.transformer.wte.weight


def test_gradient_checkpointing_matches_with_lora(tiny_config):
    x, y = _batch(tiny_config)
    grads = []
    for ckpt in (False, True):
        torch.manual_seed(0)
        model = _model(tiny_config)
        apply_lora(model, LORA)
        _randomise_lora(model)
        model.set_gradient_checkpointing(ckpt)
        model.train()
        _, loss = model(x, y)
        loss.backward()
        grads.append([p.grad.clone() for p in lora_parameters(model)])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_lora_training_reduces_loss(tiny_config):
    model = _model(tiny_config)
    apply_lora(model, LORA)
    model.set_gradient_checkpointing(True)
    model.train()
    opt = torch.optim.AdamW(lora_parameters(model), lr=1e-2)
    # A repeating 8-token pattern: once a period has been seen, attention can copy it,
    # so even an attention-only adapter on a frozen random model can learn it.
    pattern = torch.randint(0, tiny_config.vocab_size, (8,), generator=torch.Generator().manual_seed(1))
    seq = pattern.repeat(5)  # 40 tokens
    x, y = seq[:-1].unsqueeze(0).repeat(4, 1), seq[1:].unsqueeze(0).repeat(4, 1)
    first = None
    for _ in range(40):
        _, loss = model(x, y)
        first = loss.item() if first is None else first
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert loss.item() < first - 0.5


def test_merge_disable_and_cached_generation(tiny_config):
    model = _model(tiny_config)
    x, _ = _batch(tiny_config, B=1, T=16)
    base_logits, _ = model(x)
    apply_lora(model, LORA)
    _randomise_lora(model)
    lora_logits, _ = model(x)
    assert not torch.allclose(base_logits, lora_logits)

    with lora_disabled(model):
        torch.testing.assert_close(model(x)[0], base_logits)

    merge_lora(model)
    torch.testing.assert_close(model(x)[0], lora_logits, rtol=1e-4, atol=1e-4)
    unmerge_lora(model)
    torch.testing.assert_close(model(x)[0], lora_logits, rtol=1e-4, atol=1e-4)

    cached = model.generate(x, 12, temperature=0.0, use_cache=True)
    uncached = model.generate(x, 12, temperature=0.0, use_cache=False)
    assert torch.equal(cached, uncached)


def test_adapter_round_trip_on_real_model(tiny_config, tmp_path):
    model = _model(tiny_config)
    apply_lora(model, LORA)
    _randomise_lora(model)
    x, _ = _batch(tiny_config, B=1, T=16)
    expected, _ = model(x)
    path = tmp_path / "adapter.safetensors"
    save_adapter(path, model, LORA, {"base_model": "tiny", "step": 3})

    state, cfg, meta = load_adapter(path)
    assert cfg == LORA and meta["step"] == 3
    fresh = _model(tiny_config)
    # same base weights as `model`, so only the adapter differs
    fresh.load_state_dict({k.replace(".base.", "."): v for k, v in model.state_dict().items()
                           if "lora_" not in k})
    apply_lora(fresh, cfg)
    load_lora_state_dict(fresh, state)
    torch.testing.assert_close(fresh(x)[0], expected)


def test_float16_base_with_float32_lora_grads(tiny_config):
    model = _model(tiny_config, dtype=torch.float16)
    apply_lora(model, LORA)
    model.set_gradient_checkpointing(True)
    model.train()
    x, y = _batch(tiny_config, B=2, T=16)
    logits, loss = model(x, y)
    assert logits.dtype == torch.float16 and loss.dtype == torch.float32
    loss.backward()
    for p in lora_parameters(model):
        assert p.dtype == torch.float32 and p.grad is not None and p.grad.dtype == torch.float32


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_mps_float16_train_step(tiny_config):
    model = _model(tiny_config, dtype=torch.float16, device="mps")
    apply_lora(model, LORA)
    model.set_gradient_checkpointing(True)
    model.train()
    x, y = (t.to("mps") for t in _batch(tiny_config, B=2, T=32))
    _, loss = model(x, y)
    (loss * 1024).backward()
    grads = [p.grad for p in lora_parameters(model)]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    out = model.generate(x[:1, :8], 8, temperature=0.0)
    assert out.shape == (1, 16)
