# 07 · Sampling and the KV cache

A language model outputs a score (logit) for each of the 50,257 tokens that
could come next. Generating text is a loop: pick a token from those scores,
append it, and ask again. This note covers two things. First, how to pick:
greedy, temperature, top-k and top-p, and what each does to the
distribution. Second, how to avoid redoing work. A KV cache stores each
layer's keys and values for tokens already seen, so each new token costs one
pass over one position instead of a pass over the whole context. For GPT-2 XL
the cache costs about 307 KB per token.

## From logits to a token

`generate` takes the logits at the last position, upcasts them to float32,
and hands them to `_sample_next`. The steps, in order:

```
temperature == 0  ->  argmax (greedy), done
logits / temperature
top-k:   keep the k highest logits, set the rest to -inf
softmax  ->  probabilities
top-p:   keep the smallest high-probability set whose total reaches p
sample one token from what is left
```

**Greedy** (`--temperature 0`) always takes the most likely token. It is
deterministic, which makes it useful for tests and comparisons. With base
models it often falls into loops, repeating a phrase or sentence, because
once a phrase is likely it tends to stay likely.

**Temperature** divides the logits before the softmax. Worked example with
three tokens whose logits are [2, 1, 0]:

| temperature | probabilities |
|---|---|
| 0.5 | 0.867, 0.117, 0.016 |
| 1.0 | 0.665, 0.245, 0.090 |
| 2.0 | 0.506, 0.307, 0.186 |

Below 1 sharpens the distribution (safer, more repetitive). Above 1 flattens it
(more varied, more mistakes). The CLI default is 0.8.

**Top-k** (`--top-k 50`) removes everything outside the 50 most likely tokens.
Out of 50,257 tokens, most have tiny probabilities. Each is unlikely on its
own, but together they add up, so sampling a few hundred tokens would hit some
of them. Top-k cuts that tail off.

**Top-p**, or nucleus sampling (`--top-p 0.95`), adapts the cut to the
model's confidence. Sort the probabilities in descending order, and drop a
token if the tokens ranked above it already add up to at least p. Example
with p = 0.9 and probabilities [0.50, 0.30, 0.15, 0.05]:

```
probability mass ranked above each token: 0, 0.50, 0.80, 0.95
drop where that is >= 0.9:                keep, keep, keep, drop
```

When the model is confident (one token at 0.97), only that token survives.
When it is unsure, many do. The top token always survives. The kept
probabilities are not renormalised, because `torch.multinomial` accepts
unnormalised weights.

**Seeds.** `--seed` (default 1337) makes sampling reproducible. `complete()`
creates a fresh CPU `torch.Generator` seeded with it, and `generate` passes
that to `torch.multinomial`. The model is on MPS, so `_sample_next` moves the
probabilities to the CPU, samples there, and moves the token back. Same seed,
same machine and same software give the same text.

`--top-k 0` turns top-k off, and `--top-p 1.0` turns top-p off.

## Why generation without a cache is slow

Causal attention means token t only looks at positions 0..t. Without a cache,
`generate(use_cache=False)` runs the whole growing context through all 48
layers to get one new token. For a 100-token prompt and 200 new tokens:

```
no cache:   100 + 101 + ... + 299 = 39,900 token-positions processed
with cache: 100 (prompt, once) + 200 (one per new token) = 300
```

That is 133× less work, and the gap grows roughly with the square of the
length.

## What the cache stores, and why that is enough

In each attention layer, every position produces a query, a key and a value.
Position t's output depends on its own query and on the keys and values of
positions 0..t. Because attention is causal, the keys and values of earlier
positions never change when tokens are added after them. So we compute them
once and keep them:

- **Prefill:** the prompt goes through in one forward pass with the usual
  causal mask, and each layer writes its K and V into the cache.
- **Decode:** for each new token, the model gets a sequence of length 1. Each
  layer computes q, k, v for that one position, appends k and v to the cache,
  and attends over everything cached so far.

Old queries are not kept, because nothing needs them again. MLP outputs are
not kept either, because each new position needs its own.

Three details in `model.py`:

1. **Positions.** The new token's position embedding is `wpe[past]`, where
   `past = kv_cache.length`. Every layer must see the same `past`, so the
   cache only advances (`kv_cache.advance(T)`) after all 48 layers have run.
2. **The mask in decode.** A single new query may see every cached key, so
   no mask is needed. Passing `is_causal=True` here would be *wrong*:
   `scaled_dot_product_attention` aligns its causal triangle to the top-left,
   so one query would see only the first key. With several new tokens after a
   cached prefix, the code builds an explicit mask, `tril(diagonal=past)`.
3. **Preallocation.** K and V live in two tensors of shape
   `[n_layer, B, n_head, max_len, head_dim]`, allocated once. Growing them
   with `torch.cat` every step would copy the whole cache for every token.
   `max_len` is the prompt length plus the tokens requested.

Training does not use the cache. Teacher forcing already processes all
positions at once.

## How big is the cache?

Per token, per sequence:

```
48 layers × 2 (K and V) × 1,600 (25 heads × 64) × 2 bytes (fp16) = 307,200 bytes ≈ 307 KB
```

A full 1,024-token context is 315 MB (300 MiB). With `--num-samples 4` the
batch is 4 rows, so 1.26 GB. Next to the 3.12 GB of weights, that fits for
sampling on its own. During training, the cache sits on top of the training
state, which is why note 04 suggests `sample_interval=0` when memory is
tight.

## How fast can it be?

First the estimate, then the measurement. Each decode step does about 2 × 1.56B
= 3.1 GFLOP, which is small. It also has to read all 3.12 GB of weights from
memory. At batch 1, memory bandwidth limits generation more than arithmetic
does. Apple's spec for the M2 is 100 GB/s, so the ceiling is roughly 100 /
3.12 ≈ 32 tokens per second, and real throughput will be lower. In principle,
batching several samples (`--num-samples`) reuses each weight read for
several rows, so a few extra samples cost little extra time.

Measured on this Mac (XL, fp16, random weights, 32-token prompt, 64 new
tokens, greedy): **14.5 tokens/s with the KV cache and 7.1 without**. That is
about 14.5 × 3.12 GB ≈ 45 GB/s of weight reads, roughly half the bandwidth
ceiling. The gap between cached and uncached grows with length: without the
cache every new token reprocesses the whole sequence so far.

## Context limit and stopping

- GPT-2 has 1,024 positions. A prompt longer than 1,023 tokens is cropped to
  its last 1,023, and generation stops once the context holds 1,024 tokens.
  The returned tensor still starts with the full, uncropped prompt, so
  `out[:, len(prompt):]` is exactly the new text.
- With `eos_token_id` set, a row that produces `<|endoftext|>` is finished.
  Its later positions are padded with EOT, and the loop ends early once every
  row has finished. `complete()` in `sample.py`, which the CLI and the
  training-time samples both use, always passes EOT and cuts each output
  there. EOT means "end of document" for the base model, and the tuned model
  was trained to emit it right after its answer (note 05).

## The sampling CLI

```
uv run gpt2lora-sample --prompt "The meaning of life is"                 # base XL
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors \
    --instruct --prompt "Give three tips for staying focused while studying."
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors \
    --instruct --compare --prompt "What is a black hole?"
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors --instruct
```

The last command has no `--prompt`, so it starts an interactive loop (type
`quit` or press Ctrl-D to leave, and Ctrl-C to stop one generation).
`--instruct` wraps your text with `format_prompt` and prints only the
response. Without `--config`, it is off by default. With a config, it follows
the config's `sample_instruct`. `--compare` needs `--adapter`. It generates
twice with the same prompt and seed, once with the adapters switched off
(`lora_disabled`) and once with them on, from a single copy of the weights.
The adapter file records its LoRA settings and base model. `attach_adapter`
uses them, and refuses an adapter trained on a different GPT-2 size.

## What to expect

GPT-2 is a base model. It continues text and has no built-in notion of
following instructions. XL stays coherent for a few paragraphs, then drifts.
After Dolly tuning, it answers in the template's format and stops at the
end. The answers often sound plausible and are often wrong: a few hours of
LoRA teach format, style and vocabulary far more reliably than facts. A
Shakespeare adapter changes the voice, not the plot logic.

## Where this lives in the code

- `src/gpt2lora/model.py`: `KVCache` (`update`, `advance`, `length`),
  `CausalSelfAttention.forward` (prefill / decode / chunk masks),
  `GPT.forward` (positions from `kv_cache.length`), `GPT.generate`,
  `_sample_next` (temperature, top-k, top-p, greedy).
- `src/gpt2lora/sample.py`: `load_base_model`, `attach_adapter`, `complete`
  (seeded CPU generator, cut at EOT), and `main`, the `gpt2lora-sample` CLI
  (`--instruct`, `--compare`, interactive loop).
- `src/gpt2lora/data.py`: `format_prompt`, `EOT_TOKEN`.
- `src/gpt2lora/lora.py`: `lora_disabled` (for `--compare`).
