"""GPT-2, written from scratch: attention, MLP, transformer blocks, KV cache, sampling.

The architecture follows OpenAI's GPT-2 (and Karpathy's build-nanogpt) exactly, so
the published weights load one-to-one:

    token + position embeddings -> n_layer x Block -> final LayerNorm -> lm_head

Each Block is "pre-LayerNorm": x = x + attn(ln_1(x)); x = x + mlp(ln_2(x)).

Module and parameter names deliberately match Hugging Face's GPT-2
(`transformer.h.0.attn.c_attn.weight`, ...), so converting a checkpoint is a
rename-free copy. The one layout difference: HF stores projections as `Conv1D`
with weights shaped [in, out]; we use plain `nn.Linear`, shaped [out, in], and
weights.py transposes on conversion.

Memory matters on an 8 GB Mac, which drives two choices here:
- `create_model` builds the network on the "meta" device (shapes only, no
  storage) and allocates it once, directly in the target dtype and device. GPT-2
  XL in float16 is 3.1 GB; we never hold its 6.2 GB float32 version.
- Optional gradient checkpointing per Block trades recomputation for activation
  memory during training.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from gpt2lora.config import GPTConfig

IGNORE_INDEX = -100  # target value that contributes no loss (same as PyTorch's default)


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------


class KVCache:
    """Keys and values of tokens already processed, so generation is O(T) per step.

    Without a cache, generating token t means re-running the whole prefix of t
    tokens through the model. But the keys/values of earlier tokens never change
    (attention is causal), so we store them and feed the model only the newest
    token. Memory: 2 * n_layer * B * max_len * C values; for GPT-2 XL at 1024
    tokens in float16 that is about 300 MiB per sequence.

    Every layer writes its new k, v during a forward pass (`update`), and
    GPT.forward calls `advance` once at the end, because all layers must see the
    same `length` (the number of tokens cached *before* this forward pass).
    """

    def __init__(self, n_layer: int, batch_size: int, max_len: int, n_head: int,
                 head_dim: int, device, dtype) -> None:
        shape = (n_layer, batch_size, n_head, max_len, head_dim)
        # Preallocate once: growing tensors with torch.cat every step would
        # reallocate (and copy) the whole cache for every token.
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.length = 0  # tokens already cached

    def update(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write k,v [B, n_head, T, head_dim] at positions [length, length+T) for this
        layer; return all cached k,v [B, n_head, length+T, head_dim]."""
        start, end = self.length, self.length + k.size(2)
        if end > self.max_len:
            raise ValueError(f"KVCache is full: {end} tokens > max_len {self.max_len}")
        self.k[layer_idx, :, :, start:end] = k
        self.v[layer_idx, :, :, start:end] = v
        return self.k[layer_idx, :, :, :end], self.v[layer_idx, :, :, :end]

    def advance(self, n: int) -> None:
        """Mark n more tokens as cached. Called by GPT.forward after all layers."""
        self.length += n


# ---------------------------------------------------------------------------
# Transformer pieces
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    One Linear (c_attn) produces queries, keys and values for all heads at once;
    another (c_proj) mixes the heads' outputs back into the residual stream.
    Both are always called as modules (`self.c_attn(x)`) so LoRA can swap them
    for wrapped versions without this code knowing.
    """

    def __init__(self, config: GPTConfig, layer_idx: int = 0) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(f"n_embd {config.n_embd} is not divisible by n_head {config.n_head}")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.layer_idx = layer_idx  # which slot of the KV cache this layer uses
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, kv_cache: KVCache | None = None) -> Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # [B, T, C] -> [B, n_head, T, head_dim]: each head attends independently.
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        past = 0
        if kv_cache is not None:
            past = kv_cache.length
            k, v = kv_cache.update(self.layer_idx, k, v)  # now [B, nh, past + T, hd]

        # Attention dropout only while training; SDPA does not look at self.training.
        dropout_p = self.dropout if self.training else 0.0
        if past == 0:
            # Ordinary causal attention over T tokens (training, or the cache prefill).
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        elif T == 1:
            # One new token: it may look at every cached token and itself, so no mask.
            # (is_causal=True would be wrong here: SDPA aligns its triangle to the
            # top-left, letting the single query see only the first key.)
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        else:
            # Several new tokens after a cached prefix: query i sits at absolute
            # position past + i and may attend keys 0 .. past + i.
            mask = torch.ones(T, past + T, dtype=torch.bool, device=q.device).tril(diagonal=past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble the heads
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network: expand 4x, GELU, project back."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        # GPT-2 was trained with the tanh approximation of GELU ("gelu_new" in HF);
        # the exact erf version gives slightly different outputs from the same weights.
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Transformer block with pre-LayerNorm residual connections.

    Normalising *before* each sub-layer (GPT-2's choice) keeps a clean residual
    path x -> x + f(x) from input to output, which makes deep stacks train stably.
    """

    def __init__(self, config: GPTConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, kv_cache: KVCache | None = None) -> Tensor:
        x = x + self.attn(self.ln_1(x), kv_cache)
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class GPT(nn.Module):
    """GPT-2 language model. Use `create_model` to build large models memory-efficiently."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embeddings
            wpe=nn.Embedding(config.block_size, config.n_embd),  # learned position embeddings
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.tie_weights()
        self.init_weights()

    def init_weights(self) -> None:
        """GPT-2 init, in place, any device/dtype: Linear/Embedding N(0, 0.02);
        attn.c_proj and mlp.c_proj N(0, 0.02/sqrt(2*n_layer)); biases 0; LayerNorm 1/0.

        The two c_proj layers write into the residual stream, which receives
        2 * n_layer such additions; shrinking their init keeps the variance of the
        residual stream from growing with depth (GPT-2 paper, section 2.3).
        On the meta device these calls do nothing, which is what create_model wants.
        """
        proj_std = 0.02 / math.sqrt(2 * self.config.n_layer)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                is_proj = name.endswith("attn.c_proj") or name.endswith("mlp.c_proj")
                nn.init.normal_(module.weight, mean=0.0, std=proj_std if is_proj else 0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def tie_weights(self) -> None:
        """Share one matrix between the input embedding and the output projection.

        GPT-2 does this (it saves V x C = 80M parameters in XL, and the published
        checkpoints contain no separate lm_head). Anything that replaces parameter
        objects, such as nn.Module.to_empty(), breaks the tie, so call this again.
        """
        self.lm_head.weight = self.transformer.wte.weight

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Recompute each Block's activations during backward instead of storing them.

        Costs roughly one extra forward pass per step, but only each Block's input
        is kept alive, which is what lets GPT-2 XL train in 8 GB.
        """
        self.gradient_checkpointing = enabled

    def forward(self, idx: Tensor, targets: Tensor | None = None,
                kv_cache: KVCache | None = None) -> tuple[Tensor, Tensor | None]:
        """idx [B, T]. Returns (logits [B, T, V] in model dtype, loss or None).
        loss = cross-entropy computed in float32 over positions where targets != -100,
        reduction sum / max(count, 1) (so an all-ignored batch gives loss 0, not NaN).
        Positions start at kv_cache.length when a cache is given. Raises ValueError if
        past + T > block_size. Gradient checkpointing (torch.utils.checkpoint,
        use_reentrant=False) applies per Block when enabled, training, and no cache."""
        B, T = idx.size()
        past = kv_cache.length if kv_cache is not None else 0
        if past + T > self.config.block_size:
            raise ValueError(f"sequence of {past + T} tokens (cached {past} + new {T}) is longer "
                             f"than block_size {self.config.block_size}")

        pos = torch.arange(past, past + T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)  # [B, T, C] (+ broadcast [T, C])
        x = self.transformer.drop(x)

        use_checkpointing = self.gradient_checkpointing and self.training and kv_cache is None
        for block in self.transformer.h:
            if use_checkpointing:
                # use_reentrant=False is the modern implementation. Unlike the old
                # reentrant one, it computes correct gradients even when the Block's
                # input does not require grad, which is exactly the LoRA case: the
                # embeddings are frozen, so x has requires_grad=False. It also replays
                # the RNG state, so dropout masks match between forward and recompute.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x, kv_cache)
        if kv_cache is not None:
            kv_cache.advance(T)  # only now: every layer had to see the same `past`

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # float32 for the softmax: a 50257-way log-sum-exp in float16 loses precision.
            # Sum, then divide by the number of real targets ourselves: PyTorch's "mean"
            # divides by zero (NaN) when every position is ignored, which can happen
            # with instruction masking and a short window.
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=IGNORE_INDEX, reduction="sum")
            n_targets = (targets != IGNORE_INDEX).sum()
            loss = loss / n_targets.clamp(min=1)
        return logits, loss

    def num_params(self, non_embedding: bool = False) -> int:
        """Number of parameters, tied weights counted once.

        non_embedding=True subtracts the position embeddings, the nanoGPT
        convention: the token embedding stays counted because, being tied to
        lm_head, it is also the model's final layer.
        """
        n = sum(p.numel() for p in self.parameters())  # parameters() skips duplicates
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    @torch.no_grad()
    def generate(self, idx: Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, top_p: float | None = None,
                 eos_token_id: int | None = None, use_cache: bool = True,
                 generator: torch.Generator | None = None) -> Tensor:
        """Returns [B, T + n]. temperature == 0 → greedy. Uses a KVCache (prefill the
        prompt, then one token at a time) unless use_cache=False. Prompt longer than
        block_size - 1 is cropped to its last block_size - 1 tokens; generation stops at
        block_size total. Stops early once every row has produced eos_token_id (rows
        that finished are padded with eos). Restores the model's train/eval mode.

        The returned tensor always starts with the full, uncropped `idx`, so
        `out[:, idx.size(1):]` is exactly the new tokens. `generator` makes sampling
        reproducible; it may live on the CPU even when the model is on a GPU.
        """
        if idx.dim() != 2 or idx.size(1) == 0:
            raise ValueError("idx must be [B, T] with T >= 1 (start an empty prompt with EOT)")
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")

        was_training = self.training
        self.eval()  # no dropout while sampling
        try:
            block_size = self.config.block_size
            # Keep the last block_size - 1 prompt tokens, leaving room for one new token.
            context = idx[:, max(0, idx.size(1) - (block_size - 1)):]
            n_new = max(0, min(max_new_tokens, block_size - context.size(1)))
            B = idx.size(0)

            cache = None
            if use_cache:
                weight = self.transformer.wte.weight
                cache = KVCache(self.config.n_layer, B, context.size(1) + n_new, self.config.n_head,
                                self.config.n_embd // self.config.n_head, weight.device, weight.dtype)

            finished = torch.zeros(B, dtype=torch.bool, device=idx.device)
            new_tokens: list[Tensor] = []
            model_input = context
            for _ in range(n_new):
                # With a cache, the first call prefills the prompt and later calls feed
                # just the newest token; without one, re-run the whole context each time.
                logits, _ = self(model_input, kv_cache=cache)
                next_token = _sample_next(logits[:, -1, :].float(), temperature, top_k, top_p,
                                          generator)  # [B, 1]
                if eos_token_id is not None:
                    # Rows that already finished keep emitting eos as padding.
                    next_token = next_token.masked_fill(finished[:, None], eos_token_id)
                    finished |= next_token[:, 0] == eos_token_id
                new_tokens.append(next_token)
                context = torch.cat([context, next_token], dim=1)
                model_input = next_token if use_cache else context
                if eos_token_id is not None and bool(finished.all()):
                    break
            return torch.cat([idx, *new_tokens], dim=1)
        finally:
            self.train(was_training)


def _sample_next(logits: Tensor, temperature: float, top_k: int | None, top_p: float | None,
                 generator: torch.Generator | None) -> Tensor:
    """Pick the next token [B, 1] from float32 logits [B, V]."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)  # greedy: deterministic
    logits = logits / temperature  # < 1 sharpens the distribution, > 1 flattens it
    if top_k is not None:
        # Keep only the k most likely tokens.
        kth_best = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None and top_p < 1.0:
        # Nucleus sampling: keep the smallest set of most likely tokens whose total
        # probability reaches top_p. A token is dropped if the tokens ranked above it
        # already reach top_p, so the most likely token always survives.
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        drop = sorted_probs.cumsum(dim=-1) - sorted_probs >= top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
        # torch.multinomial accepts unnormalised weights, so no renormalisation needed.
    if generator is not None and generator.device != probs.device:
        # A generator only drives sampling on its own device (e.g. a CPU generator
        # with an MPS model): sample there, then move the token back.
        return torch.multinomial(probs.to(generator.device), 1, generator=generator).to(probs.device)
    return torch.multinomial(probs, 1, generator=generator)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def create_model(config: GPTConfig, device="cpu", dtype=torch.float32,
                 init: str = "random") -> GPT:
    """Build on the meta device (no memory), materialise directly on `device` in `dtype`
    with to_empty(), re-tie lm_head/wte, then init_weights() if init == "random".
    init == "empty" leaves weights uninitialised for weights.load_weights(). This is how
    GPT-2 XL is built without ever holding a 6 GB fp32 copy.

    The naive `GPT(config).to(device, torch.float16)` would first allocate and
    randomly initialise every parameter in float32 on the CPU (6.2 GB for XL),
    then make a float16 copy, which an 8 GB machine cannot afford.
    """
    if init not in ("random", "empty"):
        raise ValueError(f"init must be 'random' or 'empty', got {init!r}")
    with torch.device("meta"):
        model = GPT(config)  # shapes only: meta tensors have no storage
    model = model.to(dtype=dtype)  # still meta, so this changes metadata only
    # Allocate real (uninitialised) storage. to_empty() creates new Parameter objects,
    # so wte and lm_head become two separate tensors here (the extra V x C copy is
    # freed as soon as we re-tie) and the tie must be restored.
    model = model.to_empty(device=device)
    model.tie_weights()
    if init == "random":
        model.init_weights()
    return model
