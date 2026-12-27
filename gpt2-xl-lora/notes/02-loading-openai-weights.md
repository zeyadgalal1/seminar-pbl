# 02 · Loading OpenAI's weights

OpenAI's GPT-2 XL checkpoint on Hugging Face is one 6.43 GB `model.safetensors`
file of float32 tensors. We need it on disk as float16 in our own naming and
layout, and we have about 11 GB of free disk and 8 GB of RAM to do it with.
The straightforward route is to download the file, load it, convert it and
save it. That needs 9.5 GB of disk at the peak and more RAM than the machine
has. Instead we read the file's small JSON header and then fetch each tensor
on its own with an HTTP Range request. Each tensor is converted as it arrives
(renamed, transposed, cast to fp16) and written straight into the output file.
The model gets built on PyTorch's "meta" device, so no full-size float32 copy
exists at any point. This note explains the file format and each of those
steps.

## The safetensors format, byte by byte

```
bytes 0..7          N, the header length (unsigned 64-bit, little-endian)
bytes 8..8+N-1      JSON header
bytes 8+N..end      raw tensor data, packed back to back
```

The header maps each tensor name to its dtype, shape and byte range *within
the data section*:

```json
{"__metadata__": {"format": "pt"},
 "h.0.attn.c_attn.weight": {"dtype": "F32", "shape": [1600, 4800],
                            "data_offsets": [BEGIN, END]}, ...}
```

For GPT-2 XL, N = 58,564, so tensor data starts at byte 8 + 58,564 = 58,572.
A tensor with offsets `[BEGIN, END]` lives at absolute bytes
`58,572 + BEGIN` through `58,572 + END - 1`. The format has no compression and
nothing pickled, so any tensor can be read by seeking to its offset. That is
what makes partial downloads possible.

## What is in OpenAI's file

628 tensors, all `F32`. That is 580 parameters plus 48 masks:

- 4 top-level ones: `wte.weight`, `wpe.weight`, `ln_f.weight`, `ln_f.bias`.
- 12 per block × 48 blocks = 576: `h.{i}.ln_1.*`, `h.{i}.attn.c_attn.*`,
  `h.{i}.attn.c_proj.*`, `h.{i}.ln_2.*`, `h.{i}.mlp.c_fc.*`, `h.{i}.mlp.c_proj.*`.
- 48 causal-mask buffers `h.{i}.attn.bias`, one per layer, each of shape
  `[1, 1, 1024, 1024]`. At 4,194,304 bytes each, that is 201,326,592 bytes
  in total. These are not learned. They are the lower-triangular 0/1 mask
  that the original code multiplied into the attention scores. We skip them,
  because `scaled_dot_product_attention(..., is_causal=True)` does the same
  job.

The sizes add up exactly: 8 + 58,564 + 1,557,611,200 × 4 + 201,326,592 =
6,431,829,964 bytes, the file size. Of the 6,431,771,392 data bytes, we
download 6,431,771,392 − 201,326,592 = 6,230,444,800 (≈ 6.23 GB).

**Gotcha:** never skip the masks by suffix. `h.0.attn.c_attn.bias`, the real
query/key/value bias, also *ends with* `attn.bias`. A filter like
`name.endswith("attn.bias")` matches 96 tensors (202,248,192 bytes) instead
of 48 and silently throws away every QKV bias. This project's own first byte
count made exactly this mistake. Compare the last two dotted parts instead:
`name.split(".")[-2:] == ["attn", "bias"]` (or `["attn", "masked_bias"]`, a
scalar that some older files also contain).

Two more differences from our model. The names have no `transformer.` prefix,
and there is no `lm_head.weight`, because it is tied to `wte` (note 01).
`convert_hf_name` adds the prefix and returns `None` for anything we skip.

## Conv1D versus nn.Linear

OpenAI's code was written in TensorFlow, and Hugging Face reproduces its layout
with a class called `Conv1D`. Despite the name, it is just a linear layer that
stores its weight as `[in, out]` and computes `x @ W + b`. PyTorch's
`nn.Linear` stores `[out, in]` and computes `x @ W.T + b`. So the four
projection weights get transposed on the way in:

| HF name | HF shape | our shape |
|---|---|---|
| `attn.c_attn.weight` | [1600, 4800] | [4800, 1600] |
| `attn.c_proj.weight` | [1600, 1600] | [1600, 1600] |
| `mlp.c_fc.weight` | [1600, 6400] | [6400, 1600] |
| `mlp.c_proj.weight` | [6400, 1600] | [1600, 6400] |

Watch the second row. `attn.c_proj` is square, so if you forget to transpose
it, every shape check still passes and the model just produces garbage. That
is why the tests compare logits against Hugging Face's own GPT-2 on a tiny
random model, instead of only checking shapes. Biases and LayerNorm parameters
are 1-D and need no change.

## Streaming the download

`download_and_convert` works like this:

1. **Read the header.** A Range request for the first 8 bytes gives N, and a
   second one for bytes 8 to 8+N-1 gives the JSON. Together that is about
   58 KB, and it tells us every tensor's name, shape and byte range.
2. **Plan the output.** We drop the mask buffers, rename everything, and swap
   the shapes of the four Conv1D weights. Every output tensor is fp16, so the
   output header and every output byte offset are known before any weights
   arrive. We write the header to `<out>.partial` and extend the file to its
   final size. On APFS this makes a sparse file, so disk blocks are only used
   as tensors get written.
3. **Fetch tensor by tensor.** For each tensor we send
   `Range: bytes=START-END` (inclusive end). Tensors that need no transpose
   stream in pieces of `chunk_bytes` (64 MiB). The biggest is `wte`: 50,257 ×
   1,600 × 4 bytes = 321.6 MB in fp32, or 160.8 MB once cast to fp16. The
   Conv1D weights are fetched whole, because a transpose needs the full
   matrix. The largest of them, `mlp.c_fc`, is 41 MB.
4. **Convert and write.** Each piece is interpreted as float32, transposed if
   needed, cast to fp16, and written at its offset in `<out>.partial`.
5. **Verify and rename.** We check every expected name and shape against
   `expected_shapes(config)` and then rename `<out>.partial` to
   `weights/gpt2-xl-fp16.safetensors`. A file with the final name is always
   complete.

Costs: 6.23 GB downloaded (the 201 MB of masks are never fetched), 3.12 GB
written, and peak memory of about one 64 MiB chunk or one 41 MB Conv1D
weight. Peak disk is the output file alone, because the 6.43 GB original
never lands on disk.

The `huggingface.co/.../resolve/main/model.safetensors` URL answers with a
302 redirect to a CDN, and the CDN supports Range requests. The CDN URL is
signed and expires, so every request goes to the original resolve URL and
follows the redirect again. Failed requests are retried with backoff.

## Resuming

A 6 GB download over home Wi-Fi will sometimes break. As each tensor finishes,
its name is added to `<out>.progress.json`. Rerunning the same command reopens
`<out>.partial`, skips the tensors already listed, and fetches the rest. The
most you can lose is one tensor's worth of download.

```
uv run gpt2lora-download --model gpt2-xl        # prints sizes, free disk; asks to confirm
uv run gpt2lora-download --model gpt2-xl        # after an interruption: continues
```

Before it starts, the CLI prints the download size, the output size and the
free disk space. It refuses to run if free disk is less than the output size
plus 1 GiB, unless you pass `--force`. `--yes` skips the confirmation prompt.

## Is float16 good enough for the weights?

float16 keeps 10 mantissa bits, so rounding a weight changes it by at most
about 1 part in 2,000 (2⁻¹¹ ≈ 0.05%). Its range reaches ±65,504, far beyond
GPT-2's weights, which are small numbers. The rounding errors are tiny and
point in random directions, so they mostly cancel. The output file is half the
size, and fp16 is also the compute dtype we train in (note 04).
`--dtype float32` writes a full-precision file (6.23 GB) if you want one for
comparison, and `--dtype bfloat16` is also accepted.

## Building XL without a float32 copy

The naive way is `GPT(config)`, then load, then `.half()`. That first
allocates and randomly initialises 6.23 GB of float32 on the CPU, and on an
8 GB Mac the CPU and GPU share the same memory. Then it overwrites all of it.
`create_model` avoids this:

```python
with torch.device("meta"):
    model = GPT(config)                   # shapes but no storage: 0 bytes
model = model.to(dtype=torch.float16)     # still meta: only metadata changes
model = model.to_empty(device="mps")      # allocate 3.12 GB, contents uninitialised
model.tie_weights()                       # to_empty split wte and lm_head; re-tie
load_weights(model, path)                 # (weights.py) fill each parameter in place
```

On the meta device a module records shapes and dtypes but allocates nothing,
so building a 1.56B-parameter model costs no memory and takes milliseconds.
`to_empty` then gives each parameter real but uninitialised storage. It does
not know about weight tying, though. It creates separate new tensors for
`wte.weight` and `lm_head.weight`, so we tie them again before loading.

`load_weights` opens the converted file with `safe_open` and reads one tensor
at a time on the CPU. It checks the name and shape, then copies the tensor
into the matching parameter, which casts it to that parameter's dtype and
device. With `strict=True`, a missing tensor or a wrong shape is an error and
never a silent skip. Peak memory is the model (3.12 GB) plus one tensor.

## Where this lives in the code

- `src/gpt2lora/weights.py`: `HF_URL`, `convert_hf_name`, `needs_transpose`,
  `convert_hf_tensor`, `expected_shapes`, `default_weights_path`,
  `read_remote_header`, `download_and_convert`, `load_weights`,
  `load_hf_state_dict`, and `main` (the `gpt2lora-download` CLI).
- `src/gpt2lora/model.py`: `create_model` (meta device + `to_empty` + re-tie),
  `GPT.tie_weights`.
- `src/gpt2lora/config.py`: `HF_REPOS` (which Hugging Face repo each model
  comes from).
- `tests/`: the tests use only tiny random models. Nothing downloads GPT-2 weights.
