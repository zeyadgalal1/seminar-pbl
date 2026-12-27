"""Tests for model.py: shapes, loss, Hugging Face parity, KV cache, checkpointing,
generation, create_model and parameter counting. CPU and the tiny shape only."""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn.functional as F

import gpt2lora.model as model_module
from gpt2lora.model import GPT, KVCache, _sample_next, create_model

EOS = 50256


def make_cache(config, batch_size: int, max_len: int, dtype=torch.float32) -> KVCache:
    return KVCache(config.n_layer, batch_size, max_len, config.n_head,
                   config.n_embd // config.n_head, "cpu", dtype)


def random_tokens(config, *shape: int) -> torch.Tensor:
    return torch.randint(0, config.vocab_size, shape)


# ---------------------------------------------------------------------------
# Forward and loss
# ---------------------------------------------------------------------------


def test_forward_shapes_and_loss(tiny_config):
    model = GPT(tiny_config).eval()
    V = tiny_config.vocab_size
    idx = random_tokens(tiny_config, 2, 16)
    targets = random_tokens(tiny_config, 2, 16)
    targets[0, :5] = -100
    targets[1, 10:] = -100

    logits, loss = model(idx, targets)
    assert logits.shape == (2, 16, V)
    assert loss.ndim == 0 and loss.dtype == torch.float32

    keep = targets != -100
    expected = F.cross_entropy(logits[keep], targets[keep])  # mean over real targets only
    torch.testing.assert_close(loss, expected)

    logits_only, no_loss = model(idx)
    assert no_loss is None
    torch.testing.assert_close(logits_only, logits)


def test_all_ignored_targets_give_zero_loss(tiny_config):
    model = GPT(tiny_config).train()
    idx = random_tokens(tiny_config, 2, 8)
    _, loss = model(idx, torch.full_like(idx, -100))
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()  # must not produce NaN gradients either
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_too_long_input_raises(tiny_config):
    model = GPT(tiny_config)
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros(1, tiny_config.block_size + 1, dtype=torch.long))


def test_parameter_names_and_linear_layout(tiny_config):
    """Names match HF GPT-2 and projections are nn.Linear [out, in] with biases."""
    model = GPT(tiny_config)
    C = tiny_config.n_embd
    shapes = {name: tuple(p.shape) for name, p in model.state_dict().items()}
    assert shapes["transformer.h.0.attn.c_attn.weight"] == (3 * C, C)
    assert shapes["transformer.h.0.attn.c_proj.weight"] == (C, C)
    assert shapes["transformer.h.1.mlp.c_fc.weight"] == (4 * C, C)
    assert shapes["transformer.h.1.mlp.c_proj.weight"] == (C, 4 * C)
    for layer in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
        assert f"transformer.h.0.{layer}.bias" in shapes
        assert isinstance(model.get_submodule(f"transformer.h.0.{layer}"), torch.nn.Linear)
    assert {"transformer.wte.weight", "transformer.wpe.weight", "transformer.ln_f.weight",
            "lm_head.weight"} <= shapes.keys()
    assert model.lm_head.weight is model.transformer.wte.weight


# ---------------------------------------------------------------------------
# Parity with Hugging Face transformers
# ---------------------------------------------------------------------------

# HF's Conv1D layers store weights [in, out]; ours are nn.Linear [out, in].
CONV1D_WEIGHTS = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def hf_to_ours(hf_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Minimal HF -> our-name mapping, written here so this test does not depend on weights.py."""
    out = {}
    for name, tensor in hf_state.items():
        name = name.removeprefix("transformer.")
        # Skip causal-mask buffers (note the leading dot: "c_attn.bias" must be kept)
        # and lm_head, which is tied to wte.
        if name.endswith((".attn.bias", ".attn.masked_bias")) or name.startswith("lm_head"):
            continue
        if name.endswith(CONV1D_WEIGHTS):
            tensor = tensor.t()
        out["transformer." + name] = tensor
    return out


def test_logits_match_huggingface(tiny_config):
    transformers = pytest.importorskip("transformers")
    hf_config = transformers.GPT2Config(
        vocab_size=tiny_config.vocab_size, n_positions=tiny_config.block_size,
        n_embd=tiny_config.n_embd, n_layer=tiny_config.n_layer, n_head=tiny_config.n_head,
        activation_function="gelu_new", resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        layer_norm_epsilon=tiny_config.layer_norm_eps,
    )
    hf = transformers.GPT2LMHeadModel(hf_config).eval()  # random init from the config: no download
    with torch.no_grad():
        # HF initialises biases to 0 and LayerNorms to 1/0; perturb everything so a
        # wrong bias or LayerNorm mapping would actually show up in the logits.
        for p in hf.parameters():
            p.add_(0.02 * torch.randn_like(p))
        # With std-0.02 weights attention is almost uniform and GELU almost linear, so
        # e.g. exact-vs-tanh GELU would hide below 1e-4. Larger weights put both in
        # their non-linear range (wrong GELU then differs by ~2e-4; correct is ~5e-7).
        for block in hf.transformer.h:
            block.mlp.c_fc.weight.mul_(10)
            block.attn.c_attn.weight.mul_(5)

    ours = GPT(tiny_config).eval()
    missing, unexpected = ours.load_state_dict(hf_to_ours(hf.state_dict()), strict=False)
    assert unexpected == [] and missing == ["lm_head.weight"]  # lm_head is wte (tied)
    assert ours.num_params() == sum(p.numel() for p in hf.parameters())

    idx = random_tokens(tiny_config, 2, 24)
    with torch.no_grad():
        expected = hf(idx).logits
        logits, _ = ours(idx)
    # Tighter than 1e-4 on purpose: float32 agreement is ~5e-7, a real bug is >= 1e-4.
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------


def test_kv_cache_incremental_matches_full_forward(tiny_config):
    model = GPT(tiny_config).eval()
    idx = random_tokens(tiny_config, 2, 20)
    with torch.no_grad():
        full, _ = model(idx)
        cache = make_cache(tiny_config, 2, 20)
        pieces = [model(idx[:, :8], kv_cache=cache)[0]]  # prefill: plain causal attention
        pieces.append(model(idx[:, 8:12], kv_cache=cache)[0])  # chunk after a prefix: explicit mask
        for t in range(12, 20):  # one token at a time: attend to everything cached
            pieces.append(model(idx[:, t:t + 1], kv_cache=cache)[0])
    assert cache.length == 20
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):  # the cache is full
        model(idx[:, :1], kv_cache=cache)


def test_kv_cache_respects_block_size(tiny_config):
    model = GPT(tiny_config).eval()
    cache = make_cache(tiny_config, 1, tiny_config.block_size + 8)
    with torch.no_grad():
        model(random_tokens(tiny_config, 1, tiny_config.block_size - 2), kv_cache=cache)
        with pytest.raises(ValueError, match="block_size"):
            model(random_tokens(tiny_config, 1, 3), kv_cache=cache)  # positions would run out


def test_greedy_generate_same_with_and_without_cache(tiny_config):
    model = GPT(tiny_config)
    idx = random_tokens(tiny_config, 2, 5)
    with_cache = model.generate(idx, 12, temperature=0, use_cache=True)
    without = model.generate(idx, 12, temperature=0, use_cache=False)
    assert torch.equal(with_cache, without)


# ---------------------------------------------------------------------------
# Gradient checkpointing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frozen_embeddings", [False, True], ids=["all-trainable", "frozen-embeddings"])
def test_gradient_checkpointing_same_loss_and_grads(tiny_config, frozen_embeddings):
    # Dropout on, to check that the recomputed forward replays the same dropout masks.
    model = GPT(dataclasses.replace(tiny_config, dropout=0.1)).train()
    if frozen_embeddings:  # the LoRA situation: the first Block's input has no grad
        model.transformer.wte.weight.requires_grad_(False)
        model.transformer.wpe.weight.requires_grad_(False)
    idx = random_tokens(tiny_config, 2, 16)
    targets = random_tokens(tiny_config, 2, 16)

    def loss_and_grads():
        model.zero_grad(set_to_none=True)
        torch.manual_seed(123)
        _, loss = model(idx, targets)
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}

    loss_plain, grads_plain = loss_and_grads()
    model.set_gradient_checkpointing(True)
    loss_ckpt, grads_ckpt = loss_and_grads()

    torch.testing.assert_close(loss_ckpt, loss_plain)
    assert grads_ckpt.keys() == grads_plain.keys() and len(grads_plain) > 0
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name], atol=1e-6, rtol=1e-5, msg=name)


def test_checkpointing_only_when_training_without_cache(tiny_config, monkeypatch):
    calls = []
    real_checkpoint = model_module.checkpoint

    def spy(fn, *args, **kwargs):
        calls.append(kwargs)
        return real_checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(model_module, "checkpoint", spy)
    model = GPT(tiny_config)
    model.set_gradient_checkpointing(True)
    idx = random_tokens(tiny_config, 1, 8)

    model.train()
    model(idx)
    assert len(calls) == tiny_config.n_layer
    assert all(kw.get("use_reentrant") is False for kw in calls)

    calls.clear()
    model(idx, kv_cache=make_cache(tiny_config, 1, 8))  # training mode, but with a cache
    model.eval()
    model(idx)
    assert calls == []

    model.set_gradient_checkpointing(False)
    model.train()
    model(idx)
    assert calls == []


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def test_generate_shape_and_prompt_kept(tiny_config):
    model = GPT(tiny_config)
    idx = random_tokens(tiny_config, 2, 5)
    out = model.generate(idx, 7, temperature=0)
    assert out.shape == (2, 12) and out.dtype == torch.long
    assert torch.equal(out[:, :5], idx)
    assert torch.equal(model.generate(idx, 0), idx)


def scripted(model: GPT, script: torch.Tensor, monkeypatch) -> list[int]:
    """Make step i of generation put all probability on script[:, i] (the real forward
    still runs, so the KV cache bookkeeping is exercised). Returns a call counter."""
    real_forward = model.forward
    calls = [0]

    def forward(idx, targets=None, kv_cache=None):
        logits, loss = real_forward(idx, targets, kv_cache)
        fake = torch.full_like(logits, -1e4)
        fake[:, -1].scatter_(1, script[:, calls[0], None], 0.0)
        calls[0] += 1
        return fake, loss

    monkeypatch.setattr(model, "forward", forward)
    return calls


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_stops_at_eos_and_pads_finished_rows(tiny_config, monkeypatch, use_cache):
    model = GPT(tiny_config)
    script = torch.tensor([[5, 7, EOS, 9, 9, 9, 9, 9],
                           [5, 6, 6, 6, EOS, 9, 9, 9]])
    calls = scripted(model, script, monkeypatch)
    idx = torch.tensor([[1, 2], [3, 4]])
    out = model.generate(idx, max_new_tokens=8, temperature=0, eos_token_id=EOS, use_cache=use_cache)
    # Row 0 finished at step 3 and is padded with EOS (its scripted 9s are replaced);
    # generation stops once row 1 also produces EOS, after 5 of the 8 allowed tokens.
    expected = torch.tensor([[1, 2, 5, 7, EOS, EOS, EOS],
                             [3, 4, 5, 6, 6, 6, EOS]])
    assert torch.equal(out, expected)
    assert calls[0] == 5


def test_generate_without_eos_runs_full_length(tiny_config, monkeypatch):
    model = GPT(tiny_config)
    scripted(model, torch.tensor([[EOS, 1, EOS, 2]]), monkeypatch)
    out = model.generate(torch.tensor([[0]]), max_new_tokens=4, temperature=0)  # no eos_token_id
    assert out.tolist() == [[0, EOS, 1, EOS, 2]]


def test_generate_crops_long_prompts_to_block_size(tiny_config):
    model = GPT(tiny_config)
    bs = tiny_config.block_size

    long_prompt = random_tokens(tiny_config, 1, bs + 10)
    out = model.generate(long_prompt, 5, temperature=0)
    # Cropped to the last bs - 1 tokens, so only one new token fits in the context.
    assert out.shape == (1, bs + 11)
    assert torch.equal(out[:, :-1], long_prompt)  # the full prompt is still returned
    cropped = model.generate(long_prompt[:, -(bs - 1):], 1, temperature=0)
    assert torch.equal(out[:, -1], cropped[:, -1])

    near_full = random_tokens(tiny_config, 1, bs - 3)
    assert model.generate(near_full, 10, temperature=0).shape == (1, bs)  # stops at block_size


def test_generate_temperature_zero_is_deterministic(tiny_config):
    model = GPT(tiny_config)
    idx = random_tokens(tiny_config, 2, 4)
    a = model.generate(idx, 8, temperature=0)
    b = model.generate(idx, 8, temperature=0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)
    # Keeping only the top token (top_k=1, or a tiny nucleus) is greedy too.
    assert torch.equal(model.generate(idx, 8, temperature=1.0, top_k=1), a)
    assert torch.equal(model.generate(idx, 8, temperature=1.0, top_p=1e-6), a)


def test_generate_seeded_generator_is_reproducible(tiny_config):
    model = GPT(tiny_config)
    idx = random_tokens(tiny_config, 2, 4)

    def sample(seed):
        return model.generate(idx, 10, temperature=1.0, top_k=50, top_p=0.9,
                              generator=torch.Generator().manual_seed(seed))

    assert torch.equal(sample(42), sample(42))
    assert not torch.equal(sample(42), sample(43))


def test_generate_restores_train_eval_mode(tiny_config):
    model = GPT(tiny_config)
    idx = random_tokens(tiny_config, 1, 3)
    model.train()
    model.generate(idx, 2)
    assert model.training and all(m.training for m in model.modules())
    model.eval()
    model.generate(idx, 2)
    assert not model.training


def test_generate_rejects_bad_arguments(tiny_config):
    model = GPT(tiny_config)
    idx = random_tokens(tiny_config, 1, 3)
    with pytest.raises(ValueError):
        model.generate(idx[:, :0], 2)  # empty prompt
    with pytest.raises(ValueError):
        model.generate(idx, 2, temperature=-1.0)
    with pytest.raises(ValueError):
        model.generate(idx, 2, top_p=0.0)
    with pytest.raises(ValueError):
        model.generate(idx, 2, top_k=0)


def test_top_k_and_top_p_filtering():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = probs.log().expand(4000, 4)  # 4000 independent draws in one call
    gen = torch.Generator().manual_seed(0)

    def drawn(**kwargs) -> set[int]:
        return set(_sample_next(logits, 1.0, generator=gen, **{"top_k": None, "top_p": None, **kwargs})
                   .flatten().tolist())

    assert drawn() == {0, 1, 2, 3}
    assert drawn(top_k=2) == {0, 1}
    assert drawn(top_p=0.75) == {0, 1}  # 0.5 < 0.75, so token 1 is needed; 0.8 >= 0.75 stops
    assert drawn(top_p=0.5) == {0}  # the top token alone reaches 0.5
    assert drawn(top_p=0.81) == {0, 1, 2}


# ---------------------------------------------------------------------------
# create_model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_create_model_dtype_device_and_tying(tiny_config, dtype):
    model = create_model(tiny_config, device="cpu", dtype=dtype)
    for name, p in model.named_parameters():
        assert p.dtype == dtype and p.device.type == "cpu", name
    assert model.lm_head.weight is model.transformer.wte.weight
    assert model.num_params() == GPT(tiny_config).num_params()

    idx = random_tokens(tiny_config, 1, 6)
    logits, loss = model(idx, idx)
    assert logits.dtype == dtype
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_create_model_builds_on_meta_then_allocates_in_target_dtype(tiny_config, monkeypatch):
    """The only real allocation is in the target dtype: no float32 copy of a float16 model."""
    seen = []
    real_init = GPT.init_weights

    def spy(self):
        w = self.transformer.wte.weight
        seen.append((w.device.type, w.dtype))
        real_init(self)

    monkeypatch.setattr(GPT, "init_weights", spy)
    create_model(tiny_config, dtype=torch.float16)
    assert seen == [("meta", torch.float32), ("cpu", torch.float16)]


def test_create_model_random_init_statistics(tiny_config):
    model = create_model(tiny_config, init="random")
    proj_std = 0.02 / (2 * tiny_config.n_layer) ** 0.5
    assert model.transformer.wte.weight.std().item() == pytest.approx(0.02, rel=0.02)
    assert model.transformer.wpe.weight.std().item() == pytest.approx(0.02, rel=0.1)
    h0 = model.transformer.h[0]
    assert h0.attn.c_attn.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert h0.mlp.c_fc.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert h0.attn.c_proj.weight.std().item() == pytest.approx(proj_std, rel=0.1)
    assert h0.mlp.c_proj.weight.std().item() == pytest.approx(proj_std, rel=0.1)
    assert abs(model.transformer.wte.weight.mean().item()) < 1e-3
    assert torch.all(h0.attn.c_attn.bias == 0) and torch.all(h0.mlp.c_proj.bias == 0)
    assert torch.all(h0.ln_1.weight == 1) and torch.all(h0.ln_1.bias == 0)
    assert torch.all(model.transformer.ln_f.weight == 1)


def test_create_model_empty_then_load(tiny_config):
    source = create_model(tiny_config).eval()
    model = create_model(tiny_config, dtype=torch.float32, init="empty").eval()
    assert model.lm_head.weight is model.transformer.wte.weight
    model.load_state_dict(source.state_dict())
    assert model.lm_head.weight is model.transformer.wte.weight  # load copies in place
    idx = random_tokens(tiny_config, 1, 6)
    with torch.no_grad():
        torch.testing.assert_close(model(idx)[0], source(idx)[0])


def test_create_model_rejects_unknown_init(tiny_config):
    with pytest.raises(ValueError):
        create_model(tiny_config, init="pretrained")


# ---------------------------------------------------------------------------
# num_params
# ---------------------------------------------------------------------------


def test_num_params(tiny_config):
    model = GPT(tiny_config)
    V, C, L, T = (tiny_config.vocab_size, tiny_config.n_embd, tiny_config.n_layer,
                  tiny_config.block_size)
    # Per Block: two LayerNorms (2C each), c_attn (3C^2 + 3C), attn.c_proj (C^2 + C),
    # c_fc (4C^2 + 4C), mlp.c_proj (4C^2 + C). Plus wte, wpe, ln_f; lm_head is wte.
    expected = V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C
    every = [p for _, p in model.named_parameters(remove_duplicate=False)]  # wte twice
    unique = {id(p): p.numel() for p in every}
    assert len(unique) == len(every) - 1  # exactly one shared tensor: wte / lm_head
    assert model.num_params() == sum(unique.values()) == expected
    assert model.num_params(non_embedding=True) == expected - T * C
