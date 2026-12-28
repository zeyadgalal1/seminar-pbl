# gpt2-xl-lora

LoRA fine-tuning of OpenAI's published GPT-2 XL (1.56B parameters) on an 8 GB
M2 MacBook Air, written from scratch in PyTorch in the style of Karpathy's
[build-nanogpt](https://github.com/karpathy/build-nanogpt). The model, weight
loading, LoRA, data pipeline, training loop and sampler are all here and small
enough to read. The notes in `notes/` explain each part.

XL was chosen over the 124M model because it is much stronger zero-shot:
63.2% vs 46.0% on LAMBADA, and WikiText-103 perplexity 17.5 vs 37.5 (GPT-2
paper).

## Results

Two runs on the 8 GB M2 Air, with the configs in `configs/` unchanged. LoRA
rank 8 on the attention layers trains 3.69M parameters (0.24% of the model).
Val loss is the mean over 10 fixed validation batches.

| Run | Teaches | Steps | Time | Val loss |
|---|---|---|---|---|
| `xl-dolly` | following instructions (Dolly-15k) | 260 (1 epoch) | 3 h 45 m | 2.448 → 1.929 |
| `xl-shakespeare` | a writing style (Tiny Shakespeare) | 80 (2 epochs) | 63 min | 3.927 → 3.125 |

In both runs about 85% of the drop came in the first quarter of training, and
the curve was flat by the end, so more steps would add little.

### Before and after fine-tuning

Five questions, each answered by the base model and by the Dolly adapter. Both
got the same prompt template and seed, with temperature 0.8, top-k 50, top-p
0.95 and up to 200 new tokens, one sample each.

| Question | Base GPT-2 XL | After Dolly fine-tuning |
|---|---|---|
| *What is the capital of Japan?* | "You have chosen Tokyo." Then it writes its own new questions ("What is the capital of India? … You have chosen New Delhi.") until cut off. | "Tokyo" |
| *Explain why the sky is blue in two sentences.* | "You have an assignment to write a response to the sky is blue question… The sky is blue because the sun shines through the clouds and casts a shadow on the ground…" until cut off. | "The sky is blue because it is bright and blue because it is overcast." |
| *Give three tips for saving money as a student.* | "You have an appointment at 6:00PM tomorrow to attend a workshop for students at our office…", repeated until cut off. | "1. Always check your own bank account balances 2. Always check the balance of your parents' bank account 3. Always check the balance of your school account" |
| *What is the difference between a virus and a bacterium?* | "You have an infection. / You have a virus. / You have a bacterium.", repeated until cut off. | "A virus is an infectious material which spreads by spreading from one living organism to another… A bacterium is an organism that lives within an environment. The bacterium produces spores and uses these spores to reproduce…" |
| *Write a short poem about the ocean.* | A numbered list that repeats "The ocean is love." | "The ocean is an immense ocean. The ocean is a vast expanse of water." The second sentence repeats until cut off. |

**Fine-tuning fixed the format, not the facts.** The tuned model answers every
question, and stops on its own in four of five. The base model never stops
before the 200-token limit. Only "Tokyo" is fully right, though: air scatters
blue light more than red, and bacteria mostly reproduce by splitting, not by
spores. The poem shows the tuned model can still get stuck repeating itself.

The Shakespeare adapter learned the play layout (speaker names on their own
lines, short verse-like lines) but kept modern wording. Adding `mlp.c_fc` and
`mlp.c_proj` to the LoRA targets is the next thing to try.

## How XL fits in 8 GB

- **float16 weights.** XL in float32 is 6.23 GB, more than the GPU's 5.33 GiB
  cap (`torch.mps.recommended_max_memory()`). The frozen weights are kept in
  float16 (3.12 GB). Only the LoRA matrices train, in float32.
- **float16, not bfloat16.** On the M2, float16 matmuls ran at 2.54 TFLOPS and
  bfloat16 at 1.24, so training uses float16 with dynamic loss scaling.
- **Small steps.** One 512-token sequence per micro-batch, with gradient
  checkpointing, accumulated 16 times: 8,192 tokens per optimizer step. Two
  sequences per micro-batch pushed the Mac into swap.
- **Measured.** 4.1–4.2 GiB held by the Metal driver, 43–47 s per step (about
  180 tokens/s), and generation at 14.5 tokens/s with the KV cache.

**Close memory-heavy apps before a long run.** The GPU shares the 8 GB with
everything else. In the Dolly run, other open apps pushed the Mac into 4–8 GB
of swap, and steps took 58–75 s instead of 47 s until they were closed. Keep
about 25 GB of disk free for the weights and swap.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned.

```
uv sync                                                  # install dependencies into .venv
uv run pytest                                            # 169 tests on CPU: no network, no weights
uv run gpt2lora-train --config configs/tiny-smoke.toml   # whole pipeline on a tiny model, in seconds
```

## Usage

```
uv run gpt2lora-download --model gpt2-xl               # the weights, once (6.23 GB download)
uv run gpt2lora-prepare dolly                          # or: shakespeare
uv run gpt2lora-train --config configs/xl-dolly.toml   # about 3-4 hours
uv run gpt2lora-sample --adapter runs/xl-dolly/adapter-best.safetensors \
    --instruct --compare --prompt "What is the capital of Japan?"
uv run gpt2lora-eval --config configs/xl-dolly.toml \
    --adapter runs/xl-dolly/adapter-best.safetensors --compare
```

- **Download.** Streams `openai-community/gpt2-xl` from Hugging Face tensor by
  tensor with HTTP Range requests, and writes
  `weights/gpt2-xl-fp16.safetensors` (3.12 GB). The float32 file never lands
  on disk. If it is interrupted, run it again and it resumes. To test the
  pipeline on real weights first, try `--model gpt2` (about 0.5 GB).
- **Check speed first (optional).** `configs/xl-bench.toml` runs XL with
  random weights and tokens at the real settings, and needs no download.
  8,192 ÷ its tokens/s = seconds per step.
- **Train.** Each log line shows loss, learning rate, tokens/s, memory and
  ETA. Output goes into `runs/xl-dolly/`: `log.jsonl`, `samples.md`,
  `checkpoint.pt`, and the 15 MB `adapter.safetensors` and
  `adapter-best.safetensors`. **Ctrl-C saves a checkpoint, and running the
  same command again resumes.** To train further, raise `max_steps`.
- **Sample and evaluate.** `--instruct` wraps the prompt in the training
  template. Leave it out for the Shakespeare adapter (`--prompt "ROMEO:"`).
  Without `--prompt`, the sampler runs an interactive loop. `--compare` runs
  the base model and the adapter side by side with the same seed. Sampling
  defaults: `--max-new-tokens 200 --temperature 0.8 --top-k 50 --top-p 0.95
  --seed 1337`.

## Your own data

Instruction data is JSONL with `instruction` (or `prompt`, `question`), an
optional `input` (or `context`), and `response` (or `output`, `answer`). Loss
counts only the response and the final `<|endoftext|>`, so the model learns to
answer and to stop. Plain-text files teach a style, and every token counts.

```
uv run gpt2lora-prepare instruct my_data.jsonl --out data/mine --max-tokens 512
uv run gpt2lora-prepare text my_writing/*.txt --out data/mytext
uv run gpt2lora-train --config configs/xl-dolly.toml data_dir=data/mine out_dir=runs/mine
```

For small datasets, one to three passes is a sensible range. Stop if val loss
starts to rise.

## Configs and overrides

| Config | What it does |
|---|---|
| `tiny-smoke` | tiny random model on CPU; checks the pipeline in seconds |
| `xl-bench` | XL with random weights; checks memory and speed |
| `xl-dolly` | the main run: Dolly, 260 steps |
| `xl-shakespeare` | Tiny Shakespeare, 80 steps |

Any `TrainConfig` field (`src/gpt2lora/config.py`) can be overridden on the
command line as `key=value`. Values are parsed as TOML, and LoRA fields take a
`lora.` prefix:

```
uv run gpt2lora-train --config configs/xl-dolly.toml learning_rate=1e-4 lora.r=16 out_dir=runs/r16
```

## Troubleshooting

- **Steps suddenly slow down:** macOS is swapping. Close other apps, then try
  `block_size=256 grad_accum_steps=32` (same tokens per step, about half the
  activation memory) or `sample_interval=0`.
- **"MPS backend out of memory":** use the memory reductions above. The error
  suggests `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, but that removes PyTorch's
  memory limit and can freeze the whole Mac.
- **`SKIPPED (inf/nan gradients)`:** the float16 loss scale was too high, and
  the scaler halves it. A few early skips are normal. If they keep coming,
  lower `learning_rate`.
- **"cannot resume … different settings":** use the run's original `model`
  and `lora` settings, a new `out_dir`, or `resume=false`.

## Layout and notes

```
src/gpt2lora/   config, device, model, lora, weights, data, prepare, train, sample, evaluate
configs/        TOML run configs
tests/          pytest; tiny models on CPU
notes/          learning notes (below)
weights/ data/ runs/   created at run time, git-ignored
```

| Note | Topic |
|---|---|
| [00 · Design](notes/00-design.md) | module contracts, CLIs, file formats |
| [01 · GPT-2 architecture](notes/01-gpt2-architecture.md) | blocks, attention, MLP, tied embeddings |
| [02 · Loading OpenAI's weights](notes/02-loading-openai-weights.md) | safetensors layout, Conv1D vs Linear, streaming download |
| [03 · LoRA](notes/03-lora.md) | the math, init, scaling, merging, adapter files |
| [04 · Fitting XL in 8 GB](notes/04-fitting-xl-in-8gb.md) | memory budget, fp16 vs bf16, loss scaling, checkpointing |
| [05 · Data and loss masking](notes/05-data-and-loss-masking.md) | template, masks, example-boundary windows |
| [06 · The training loop](notes/06-training-loop.md) | AdamW, accumulation, schedule, eval, checkpoints, resume |
| [07 · Sampling and the KV cache](notes/07-sampling-and-kv-cache.md) | temperature, top-k, top-p, KV cache |

## Credits and licences

- **build-nanogpt** by Andrej Karpathy: the reference this code follows.
- **GPT-2**: Radford et al., "Language Models are Unsupervised Multitask
  Learners", OpenAI, 2019. Weights by OpenAI under a modified MIT licence,
  from the `openai-community` repositories on Hugging Face.
- **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models",
  2021.
- **databricks-dolly-15k**: Databricks, CC BY-SA 3.0. If you share an adapter
  trained on it, read the attribution and share-alike terms first.
- **Tiny Shakespeare**: from Karpathy's char-rnn repository.
- The instruction template follows the Stanford Alpaca prompt format.
- The activation-memory rule of thumb in note 04 is from Korthikanti et al.,
  "Reducing Activation Recomputation in Large Transformer Models", 2022.
