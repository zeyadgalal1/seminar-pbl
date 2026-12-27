# gpt2-xl-lora

LoRA fine-tuning of OpenAI's published GPT-2 XL (1.56B parameters) on an 8 GB
M2 MacBook Air, written from scratch in PyTorch in the style of Karpathy's
build-nanogpt. The model, weight loading, LoRA, data pipeline, training loop
and sampler are all here and small enough to read. The notes in `notes/`
explain each part and why it is built the way it is.

## What to expect

- **GPT-2 is a base model.** It continues text. It has no built-in idea of
  questions and answers, and it will not follow instructions until you teach
  it a format.
- **Fine-tuning teaches style, format and vocabulary much more reliably than
  facts.** After the Dolly run, XL answers in the template's format and stops
  at the end of its answer. The answers often sound plausible and are often
  wrong. A Shakespeare adapter changes the voice, not the plot logic.
- **XL stays coherent for a few paragraphs**, then drifts.
- **It is slow.** XL trains at a measured 188 tokens/s on this Mac, so the
  Dolly run (one pass, 260 steps) takes about 3–4 hours.

Why XL instead of the 124M model? Zero-shot results from the GPT-2 paper:

| | small | medium | large | XL |
|---|---|---|---|---|
| parameters | 124M | 355M | 774M | 1,558M |
| LAMBADA accuracy (%) | 45.99 | 55.48 | 60.12 | 63.24 |
| WikiText-103 perplexity | 37.50 | 26.37 | 22.05 | 17.48 |

## Results

Both demo runs, on the 8 GB M2 Air, with the configs in `configs/` unchanged.
LoRA r=8 on `attn.c_attn` and `attn.c_proj`: 3.69M trainable parameters
(0.24% of 1.56B). Val loss is the mean over 10 fixed validation batches
(`eval_iters = 10`). No steps were skipped for inf/nan gradients in either run.

### Dolly-15k (instruction following): `configs/xl-dolly.toml`

260 steps (one pass over 2.12M training tokens), 3 h 45 m, median 172 tokens/s.
Loss counts only the response tokens.

| Step | Val loss | Perplexity |
|---|---|---|
| 0 (base GPT-2 XL) | 2.448 | 11.6 |
| 50 | 2.000 | 7.4 |
| 100 | 1.957 | 7.1 |
| 150 | 1.941 | 7.0 |
| 200 | 1.936 | 6.9 |
| 260 | **1.929** | **6.9** |

Most of the gain comes in the first 50 steps. After step 150 the curve is
nearly flat.

| Prompt | Base model (step 0) | After 260 steps |
|---|---|---|
| *Give three tips for staying focused while studying.* | "You have completed the task. The task asked you to read and respond to a message…" | "1. Always stay in the present moment: The purpose of studying is for you to develop a skill. Therefore, the best way to stay focused on the goal is to stay in the present moment…" |
| *Explain what a neural network is to a ten-year-old.* | Repeats the question as a numbered list, five times | "A neural network is a type of artificial intelligence system that takes in large amounts of data and generates a series of predictions for the future based on that data…" |

The tuned model answers instead of continuing the prompt. The training-time
samples are capped at 64 new tokens (`sample_max_new_tokens`), which cut the
study-tips answer off after its first tip. With `--max-new-tokens 200` it
writes a second tip ("2. Be mindful of how you feel: While studying, you need
to take breaks…") and runs out of room again. The tips are long and repeat
themselves. At step 100 the same prompt gave three short tips that fit ("Turn
off your phone. Do yoga. Remember your goals and stick to them!"). Answers
vary a lot between checkpoints. The neural-network explanation is fluent but
not pitched at a ten-year-old. All samples are in `runs/xl-dolly/samples.md`.

### Tiny Shakespeare (style): `configs/xl-shakespeare.toml`

80 steps (about two passes over 321k tokens), 63 min, median 181 tokens/s.

| Step | Val loss | Perplexity |
|---|---|---|
| 0 (base GPT-2 XL) | 3.927 | 50.8 |
| 20 | 3.247 | 25.7 |
| 40 | 3.155 | 23.5 |
| 60 | 3.132 | 22.9 |
| 80 | **3.125** | **22.8** |

Prompt `First Citizen:\nWhat news`, base model: "…do you have for us today?
Hollywood Reporter: A new film adaptation of 'The Martian'…". After 80 steps
it writes a script, with speaker names on their own lines (`Hans:`,
`Izana:`) and short verse-like lines. The vocabulary is still mostly modern.
Adding `mlp.c_fc` and `mlp.c_proj` to the LoRA targets or raising the
learning rate are the next things to try. More steps alone will not help
much: the val loss has stopped improving.

### Speed in practice

Steady state is 45–50 s per 8,192-token step, close to the benchmark's 44 s.
Other apps slow it down a lot, because the 8 GB of unified memory is shared
with the GPU. In the Dolly run, steps took up to 65–75 s (the slowest single
step: 31 tokens/s) while MATLAB, a browser and a leaking utility pushed the Mac
into 4–8 GB of swap. Closing them brought it back to about 46 s. **Close
memory-heavy apps before a long run.**

## Hardware notes

Built around one machine: Apple M2, 8 GB unified memory, fanless MacBook Air
(Mac14,2), macOS 26, PyTorch 2.16.

- **GPU memory cap.** `torch.mps.recommended_max_memory()` is 5.33 GiB.
  XL in float32 is 6.23 GB, so it cannot even be held in float32. The run
  keeps the frozen weights in float16 (3.12 GB), trains only LoRA matrices,
  and uses gradient checkpointing at 512 tokens × batch 1. Measured peak:
  4.07–4.19 GiB held by the Metal driver.
- **float16, not bfloat16.** Measured MPS matmul throughput: fp32 2.35
  TFLOPS, fp16 2.54, bf16 1.24. bf16 is half speed here, so float16 is the
  default, with dynamic loss scaling. The LoRA weights stay float32.
- **Disk.** The converted weights take 3.12 GB. When memory runs short,
  macOS swaps to the same disk. **Have about 25 GB free before training**
  (this machine had about 11 GB when the project was written).
- **Heat.** A fanless Air throttles on long runs. Expect tokens/s to drop
  after a while.
- **Other machines.** `device = "auto"` picks MPS, then CUDA (including
  ROCm), then CPU.

Speed and memory, measured on this Mac with `configs/xl-bench.toml` (random
weights, same compute as the real run): **188 tokens/s**. Memory: 3.06 GiB
of tensors between steps (weights + LoRA state), 4.07 GiB held by the Metal
driver (this includes the in-step peak), 4.4 GiB peak process footprint, all
under the 5.33 GiB cap. The log's `G` values are GiB. That is ~44 s per 8,192-token step: about 3.2 hours for
the 260-step Dolly run and about an hour for Shakespeare, before any
throttling. Two sequences per micro-batch was slower, not faster (the driver
reached 5.07 GiB and the Mac started swapping), so micro-batch 1 is the default.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in
`.python-version`.

```
uv sync                 # create .venv, install torch, numpy, tiktoken, safetensors, requests
uv run pytest           # CPU, tiny random models, no network, no GPT-2 weights
uv run gpt2lora-train --config configs/tiny-smoke.toml   # seconds: whole pipeline, tiny model
```

Tests that need the internet are marked `network` and are skipped by default
(`uv run pytest -m network` runs them). No test downloads GPT-2 weights.

## Steps at home

### 1. Download and convert the weights (on a good network)

```
uv run gpt2lora-download --model gpt2-xl
```

This reads the 6.43 GB float32 `model.safetensors` from Hugging Face
(`openai-community/gpt2-xl`) tensor by tensor with HTTP Range requests. It
skips the 48 causal-mask buffers (201 MB), so the download is about 6.23 GB.
Each tensor is converted on the fly and written to
`weights/gpt2-xl-fp16.safetensors` (3.12 GB). The original file never lands
on disk. Before starting, the command prints the sizes and your free disk
space and asks for confirmation (`--yes` skips the question). It refuses if
free space is below the output size + 1 GiB, unless you pass `--force`.

**If it is interrupted, run the same command again.** It resumes from the
last finished tensor (`weights/gpt2-xl-fp16.safetensors.partial` plus a
`.progress.json`). The final file appears only after every name and shape
has been checked.

To try the whole pipeline on real weights first, use the 124M model (about a
0.5 GB download): `uv run gpt2lora-download --model gpt2`. Then add
`model=gpt2 weights_path=weights/gpt2-fp16.safetensors out_dir=runs/gpt2-dolly`
to the train command below, and `--model gpt2` to the sample commands.

### 2. Check memory and speed

```
uv run gpt2lora-train --config configs/xl-bench.toml
```

This builds XL with **random** weights and feeds it random tokens, using the
real training settings (fp16, LoRA, checkpointing, 512 tokens). It needs no
download, so you can run it before step 1. Each log line shows `tok/s`,
seconds per step and memory (`allocated`, `driver`, `peak_rss`). The first
step is slow (warm-up), so read the later ones. Random tokens can't be
learned, so the loss stays near ln(50,257) ≈ 10.8. Compare your tok/s with
the 188 measured here: 8,192 / tok/s = seconds per Dolly step.

### 3. Prepare data

```
uv run gpt2lora-prepare dolly          # -> data/dolly  (instruction data)
uv run gpt2lora-prepare shakespeare    # -> data/shakespeare  (plain text)
```

Each downloads its raw file once into `data/raw/` and tokenises it into
`uint16` token files. Prepared Dolly has 13,361 train and 698 val examples
(2,124,378 train tokens). 952 examples longer than 512 tokens are dropped
(`--max-tokens 512`, matching the training block size). Tiny Shakespeare
has 321,126 train and 16,901 val tokens.

### 4. Train

```
uv run gpt2lora-train --config configs/xl-dolly.toml
```

260 steps × 8,192 tokens ≈ 2.13M tokens, about one pass over Dolly's
training split (about 3–4 hours). The
loop evaluates and samples once before the first update (the pretrained
baseline). `configs/xl-shakespeare.toml` is a shorter run: 80 steps,
about two passes over the text.

Everything goes into the run directory (`out_dir`, here `runs/xl-dolly/`):

| file | what |
|---|---|
| `config.json` | the fully resolved config |
| `log.jsonl` | one JSON object per train/eval event |
| `checkpoint.pt` | LoRA weights, optimizer, loss scaler, step, RNG state, best val loss, config (~45 MB); written atomically |
| `adapter.safetensors` | latest adapter (~15 MB), usable on its own with the base weights |
| `adapter-best.safetensors` | adapter with the best val loss so far |
| `samples.md` | samples from `sample_prompts`, appended every `sample_interval` steps |

### 5. Watch it

Each printed line shows step, loss, learning rate, gradient norm, tokens/s,
step time, memory and ETA (plus the loss scale in fp16). In another
terminal:

```
tail -f runs/xl-dolly/log.jsonl          # every event as it is written
grep '"eval"' runs/xl-dolly/log.jsonl    # just the validation losses
open runs/xl-dolly/samples.md            # how the answers change over training
```

Keep Activity Monitor's Memory tab open for the first few steps. "Memory
Pressure" should stay green or yellow.

### 6. Stop and resume

Press **Ctrl-C** at any time. The loop saves a checkpoint for the last
completed step and exits. To continue, **run the same command again**: with
`resume = true` (the default) it picks up at the next step, with the same
data order. To train further after a run finishes, raise `max_steps`:

```
uv run gpt2lora-train --config configs/xl-dolly.toml max_steps=600
```

A resumed run must keep the same `model`, `init_from` and `lora` settings.
`resume=false` starts over in the same `out_dir` and deletes its old log,
samples and best adapter.

### 7. Sample

```
uv run gpt2lora-sample --prompt "The meaning of life is"     # the base model
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors \
    --instruct --prompt "Give three tips for staying focused while studying."
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors --instruct
```

XL generates about 14.5 tokens/s on this Mac (measured), so a 200-token
answer takes about 15 seconds. The last command has no `--prompt`, so it
runs an interactive loop (`quit` or Ctrl-D to leave). `--instruct` wraps your text in the training template and
prints only the response. Useful flags, with their defaults:

```
--max-new-tokens 200   --temperature 0.8 (0 = greedy)   --top-k 50 (0 = off)
--top-p 0.95 (1.0 = off)   --num-samples 1   --seed 1337
```

For the Shakespeare adapter, leave out `--instruct` and give it the start of
a scene: `--prompt "ROMEO:"`.

### 8. Compare base and tuned

```
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors \
    --instruct --compare --prompt "Explain what a neural network is to a ten-year-old."
```

`--compare` generates twice with the same prompt and seed, with the adapter
switched off and on, from one copy of the weights in memory.

### 9. Evaluate

```
uv run gpt2lora-eval --config configs/xl-dolly.toml \
    --adapter runs/xl-dolly/adapter-best.safetensors --compare
```

This prints the mean loss per target token and the perplexity on the val
split, for the base model and the adapter side by side. Unlike the quick
estimate during training, it scores every val window once. Add
`--max-batches 50` for a faster partial result, or `--out results.json` to
save the numbers. As an estimate, the full Dolly val split (about 0.1M
tokens) takes minutes per variant.

## Using your own data

**Instruction data** is JSONL, one object per line (a JSON list also works).
Accepted field names: `instruction` | `prompt` | `question`, then `input` |
`context` (optional), then `response` | `output` | `answer`.

```json
{"instruction": "Rewrite this sentence in plain English.", "input": "Pursuant to the aforementioned agreement, payment is due.", "response": "As agreed, you need to pay now."}
{"question": "What is the boiling point of water at sea level in Celsius?", "answer": "100 degrees."}
```

```
uv run gpt2lora-prepare instruct my_data.jsonl --out data/mine --max-tokens 512
uv run gpt2lora-train --config configs/xl-dolly.toml data_dir=data/mine out_dir=runs/mine
```

Loss is computed on the response and the final `<|endoftext|>` only, so the
model learns to answer and to stop. Malformed records are skipped and
counted. See `notes/05-data-and-loss-masking.md` for the details.

**Plain text** (to learn a style) is one or more UTF-8 files. Every token is
learned:

```
uv run gpt2lora-prepare text my_writing/*.txt --out data/mytext
uv run gpt2lora-train --config configs/xl-shakespeare.toml data_dir=data/mytext out_dir=runs/mytext \
    'sample_prompts=["The first line of my story"]'
```

How long to train: the training script prints how many epochs `max_steps`
works out to. One to three passes is a sensible range for small datasets.
Watch whether val loss starts to rise.

## Configs and overrides

| config | what |
|---|---|
| `configs/tiny-smoke.toml` | tiny random model, synthetic data, CPU, seconds. Checks the pipeline |
| `configs/xl-bench.toml` | XL with random weights and synthetic tokens. Checks memory and speed, no download |
| `configs/xl-dolly.toml` | the main run: XL + LoRA on Dolly, 260 steps |
| `configs/xl-shakespeare.toml` | XL + LoRA on Tiny Shakespeare, 80 steps |

Any field of `TrainConfig` (`src/gpt2lora/config.py`) can be overridden on
the command line as `key=value`. Nested LoRA fields use `lora.`. Values are
parsed as TOML, so quote lists for the shell. Unknown keys are an error.

```
uv run gpt2lora-train --config configs/xl-dolly.toml learning_rate=1e-4 out_dir=runs/lr1e-4
uv run gpt2lora-train --config configs/xl-dolly.toml lora.r=16 lora.alpha=32
uv run gpt2lora-train --config configs/xl-dolly.toml \
    'lora.targets=["attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj"]'
uv run gpt2lora-train --config configs/xl-dolly.toml block_size=256 grad_accum_steps=32
```

Main knobs: `block_size` (tokens per sequence), `micro_batch_size`,
`grad_accum_steps`, `max_steps`, `learning_rate`, `warmup_steps`,
`eval_interval`, `sample_interval`, `save_interval` (0 disables any of the
last three), `dtype`, `grad_checkpointing`, `device`.

## Troubleshooting

**Memory pressure and swap.** If step time suddenly jumps and tok/s
collapses, macOS is probably swapping. Check Activity Monitor → Memory
(Memory Pressure, Swap Used). In order:

1. Close other apps, especially browsers, Electron apps and video calls.
2. Run with `block_size=256 grad_accum_steps=32` (same tokens per step,
   about half the activation and logit memory).
3. Set `sample_interval=0`.

**MPS out of memory.** PyTorch stops with an "MPS backend out of memory"
error that suggests `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`. That variable
sets PyTorch's allocation limit as a multiple of Metal's recommended working
set (5.33 GiB here). `0.0` removes the limit altogether (see PyTorch's MPS
environment-variable docs for the default). **It is risky.** Past physical
memory, macOS swaps heavily, the whole machine can become unresponsive, and
with little free disk the swap files can fill it. Try the memory reductions
above first. If you still want to try it, save your work and watch Activity
Monitor:

```
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 uv run gpt2lora-train --config configs/xl-dolly.toml
```

**Low disk.** Weights take 3.12 GB, each run directory about 60–80 MB, and
swap can take several GB. Aim for about 25 GB free. While the download is
in progress, the `.partial` file is sparse and grows as tensors arrive. To
abandon a download, delete `weights/*.partial` and
`weights/*.progress.json`.

**Thermal throttling.** On a fanless Air, tok/s falls after a while under
sustained load. Keep the laptop plugged in, on a hard surface, and avoid
other heavy work. The ETA is a moving average, so it adjusts.

**Skipped steps.** `SKIPPED (inf/nan gradients)` means the fp16 loss scale
was too high. The scaler halves it and carries on. A few early skips are
normal. Skips that keep coming suggest a lower `learning_rate`.

**"GPT-2 weights not found".** Run step 1, or set `init_from=random` for a
smoke test.

**"cannot resume ... different settings".** The checkpoint was trained with
other `model` / `init_from` / `lora` settings. Use the original settings, a
new `out_dir`, or `resume=false`.

## Project layout

```
src/gpt2lora/
  config.py     GPTConfig, MODEL_PRESETS, LoRAConfig, TrainConfig, TOML + key=value loading
  device.py     device choice, dtypes, seeding, memory stats
  model.py      GPT-2: attention, MLP, blocks, KV cache, generate, create_model
  lora.py       LoRALinear, apply_lora, merge, lora_disabled, adapter files
  weights.py    streaming download + conversion of OpenAI's weights; load_weights
  data.py       tokenizer, instruction template, prepare_text/prepare_instruct, datasets
  prepare.py    gpt2lora-prepare
  train.py      gpt2lora-train: the training loop
  sample.py     gpt2lora-sample
  evaluate.py   gpt2lora-eval
configs/        TOML run configs
tests/          pytest; tiny models on CPU; no network by default
notes/          learning notes (below)
weights/ data/ runs/   created at run time, git-ignored
```

## Notes

| note | topic |
|---|---|
| [00 · Design](notes/00-design.md) | module contracts, CLIs, file formats |
| [01 · GPT-2 architecture](notes/01-gpt2-architecture.md) | blocks, attention, MLP, tied embeddings, XL's parameters by component |
| [02 · Loading OpenAI's weights](notes/02-loading-openai-weights.md) | safetensors byte layout, Conv1D vs Linear, streaming Range download, meta device |
| [03 · LoRA](notes/03-lora.md) | the math, init, scaling, which layers, merging, adapter files |
| [04 · Fitting XL in 8 GB](notes/04-fitting-xl-in-8gb.md) | memory budget, fp16 vs bf16, loss scaling, checkpointing, swap and heat |
| [05 · Data and loss masking](notes/05-data-and-loss-masking.md) | template, masks, packing, example-boundary windows, file formats |
| [06 · The training loop](notes/06-training-loop.md) | AdamW, accumulation, schedule, clipping, eval, checkpoints, resume |
| [07 · Sampling and the KV cache](notes/07-sampling-and-kv-cache.md) | temperature, top-k, top-p, greedy, KV cache and its size |

## Credits and licences

- **build-nanogpt** by Andrej Karpathy: the reference this code follows.
- **GPT-2**: Radford et al., "Language Models are Unsupervised Multitask
  Learners", OpenAI, 2019. Weights by OpenAI under a modified MIT licence,
  downloaded from the `openai-community` repositories on Hugging Face.
- **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models",
  2021.
- **databricks-dolly-15k**: Databricks, CC BY-SA 3.0. If you share an adapter
  trained on it, read the attribution and share-alike terms first.
- **Tiny Shakespeare**: from Karpathy's char-rnn repository.
- The instruction template follows the Stanford Alpaca prompt format.
- The activation-memory rule of thumb in note 04 is from Korthikanti et al.,
  "Reducing Activation Recomputation in Large Transformer Models", 2022.
