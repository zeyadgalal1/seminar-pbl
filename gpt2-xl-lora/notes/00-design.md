# 00 · Design and module contracts

This project fine-tunes OpenAI's published GPT-2 weights (target: GPT-2 XL, 1.56B
parameters) with LoRA on an 8 GB M2 MacBook Air. Everything (model, weight
loading, LoRA, data, training loop, sampling) is written from scratch in PyTorch,
in the style of Karpathy's build-nanogpt.

This file is the contract between modules. Names, signatures and file formats
here are fixed; implementations must follow them exactly.

## Hardware facts this design is built around (measured on this Mac)

- Apple M2, 8 GB unified memory, fanless MacBook Air (Mac14,2), macOS 26.
- PyTorch 2.16 MPS: matmul ~2.5 TFLOPS fp16, ~2.35 fp32, **~1.2 bf16** (bf16 is
  half speed here) → default compute dtype is **float16** with dynamic loss scaling.
- `torch.mps.recommended_max_memory()` = 5.33 GiB. GPT-2 XL in fp16 is 3.1 GB (2.9 GiB), so
  training needs gradient checkpointing and micro-batch 1 at 512 tokens.
- Disk is tight (~11 GB free). Weights are stored once, as fp16 (3.1 GB).
- Measured XL + LoRA training (configs/xl-bench.toml, random weights): 188 tokens/s
  at micro-batch 1 × 512 tokens; Metal driver 4.07 GiB. Micro-batch 2 reaches 5.07 GiB
  and swaps (slower), so micro-batch 1 is the default.

## Package layout and ownership

```
src/gpt2lora/
  config.py     GPTConfig, MODEL_PRESETS, HF_REPOS, LoRAConfig, TrainConfig, load_train_config   (done)
  device.py     pick_device, dtype_from_str, set_seed, synchronize, empty_cache, memory_stats     (done)
  model.py      GPT-2 model, KV cache, generation, create_model
  lora.py       LoRALinear, apply_lora, adapter save/load, merge, lora_disabled
  weights.py    streaming download+convert of HF weights, load_weights, `gpt2lora-download` CLI
  data.py       tokenizer, instruction template, prepare_text/prepare_instruct, datasets
  prepare.py    `gpt2lora-prepare` CLI
  train.py      `gpt2lora-train` CLI + training loop
  sample.py     `gpt2lora-sample` CLI
  evaluate.py   `gpt2lora-eval` CLI
configs/        TOML run configs
tests/          pytest; tiny models on CPU; no network by default
notes/          learning notes (this file is 00)
```

## Shared conventions

- Python 3.12, type hints, `from __future__ import annotations`, docstrings that
  explain *why*, since this is a learning project. No new dependencies beyond
  torch, numpy, tiktoken, safetensors, requests (+ pytest, transformers for tests).
- `IGNORE_INDEX = -100`: target positions with this value contribute no loss.
- `EOT_TOKEN = 50256` (`<|endoftext|>`), separates documents/examples.
- Tests: CPU, tiny shapes (`MODEL_PRESETS["tiny"]`), fast (< ~20 s per file),
  deterministic. Tests needing the internet are marked `@pytest.mark.network`
  (deselected by default). **Nothing ever downloads GPT-2 weights.**

## model.py

Module names match Hugging Face GPT-2 naming so weights map one-to-one. All
projections are `nn.Linear` in PyTorch's `[out_features, in_features]` layout
(HF stores them as `Conv1D` `[in, out]`; weights.py transposes on conversion).

```python
class KVCache:
    def __init__(self, n_layer: int, batch_size: int, max_len: int, n_head: int,
                 head_dim: int, device, dtype): ...
    length: int                       # tokens already cached
    def update(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write k,v [B, n_head, T, head_dim] at positions [length, length+T) for this
        layer; return all cached k,v [B, n_head, length+T, head_dim]."""
    def advance(self, n: int) -> None: ...   # called by GPT.forward after all layers

class CausalSelfAttention(nn.Module):   # attributes: c_attn: Linear(C, 3C), c_proj: Linear(C, C)
class MLP(nn.Module):                   # c_fc: Linear(C, 4C), GELU(approximate="tanh"), c_proj: Linear(4C, C)
class Block(nn.Module):                 # ln_1, attn, ln_2, mlp ; pre-LayerNorm residual

class GPT(nn.Module):
    # self.transformer = ModuleDict(wte=Embedding(V, C), wpe=Embedding(block_size, C),
    #                               drop=Dropout, h=ModuleList[Block], ln_f=LayerNorm(C))
    # self.lm_head = Linear(C, V, bias=False), weight TIED to transformer.wte.weight
    def __init__(self, config: GPTConfig): ...     # calls self.init_weights()
    config: GPTConfig
    gradient_checkpointing: bool                    # default False
    def init_weights(self) -> None:
        """GPT-2 init, in place, any device/dtype: Linear/Embedding N(0, 0.02);
        attn.c_proj and mlp.c_proj N(0, 0.02/sqrt(2*n_layer)); biases 0; LayerNorm 1/0."""
    def tie_weights(self) -> None:                  # lm_head.weight = transformer.wte.weight
    def set_gradient_checkpointing(self, enabled: bool = True) -> None
    def forward(self, idx: LongTensor, targets: LongTensor | None = None,
                kv_cache: KVCache | None = None) -> tuple[Tensor, Tensor | None]:
        """idx [B, T]. Returns (logits [B, T, V] in model dtype, loss or None).
        loss = cross-entropy computed in float32 over positions where targets != -100,
        reduction sum / max(count, 1) (so an all-ignored batch gives loss 0, not NaN).
        Positions start at kv_cache.length when a cache is given. Raises ValueError if
        past + T > block_size. Gradient checkpointing (torch.utils.checkpoint,
        use_reentrant=False) applies per Block when enabled, training, and no cache."""
    def num_params(self, non_embedding: bool = False) -> int   # tied weights counted once
    @torch.no_grad()
    def generate(self, idx: LongTensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, top_p: float | None = None,
                 eos_token_id: int | None = None, use_cache: bool = True,
                 generator: torch.Generator | None = None) -> LongTensor:
        """Returns [B, T + n]. temperature == 0 → greedy. Uses a KVCache (prefill the
        prompt, then one token at a time) unless use_cache=False. Prompt longer than
        block_size - 1 is cropped to its last block_size - 1 tokens; generation stops at
        block_size total. Stops early once every row has produced eos_token_id (rows
        that finished are padded with eos). Restores the model's train/eval mode."""

def create_model(config: GPTConfig, device="cpu", dtype=torch.float32,
                 init: str = "random") -> GPT:
    """Build on the meta device (no memory), materialise directly on `device` in `dtype`
    with to_empty(), re-tie lm_head/wte, then init_weights() if init == "random".
    init == "empty" leaves weights uninitialised for weights.load_weights(). This is how
    GPT-2 XL is built without ever holding a 6 GB fp32 copy."""
```

Attention uses `F.scaled_dot_product_attention`. Projection layers must be called
as modules (`self.c_attn(x)`), never through `.weight` directly, so LoRA can wrap them.

## lora.py

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0): ...
    base: nn.Linear            # frozen (requires_grad False), keeps its dtype (e.g. fp16)
    lora_A: nn.Parameter       # [r, in_features], float32, kaiming_uniform_(a=sqrt(5))
    lora_B: nn.Parameter       # [out_features, r], float32, zeros → starts as the identity edit
    scaling: float             # alpha / r
    merged: bool; enabled: bool
    in_features, out_features, weight, bias  # read-only proxies to base
    def forward(self, x):      # base(x) + (dropout(x).float() @ A.T @ B.T * scaling).to(base dtype)
    def merge(self) -> None    # W += (B @ A * scaling) cast to W.dtype; then forward = base only
    def unmerge(self) -> None

def apply_lora(model: nn.Module, cfg: LoRAConfig) -> list[str]
    # Freeze EVERY parameter, then replace each nn.Linear whose qualified name ends with a
    # target on a dot boundary. Returns sorted replaced names. ValueError if none match or
    # if LoRA is already applied. After this, state-dict keys look like
    # "transformer.h.0.attn.c_attn.base.weight" and "transformer.h.0.attn.c_attn.lora_A".
def lora_parameters(model) -> list[nn.Parameter]
def lora_state_dict(model) -> dict[str, Tensor]          # only lora_A / lora_B, detached
def load_lora_state_dict(model, state_dict, strict: bool = True) -> None
def merge_lora(model) -> None ; def unmerge_lora(model) -> None
@contextmanager
def lora_disabled(model)                                   # base-model behaviour inside the block
def count_parameters(model) -> tuple[int, int]             # (trainable, total), shared counted once
def save_adapter(path, model, cfg: LoRAConfig, metadata: dict | None = None) -> None
    # safetensors file: lora_state_dict on CPU in float32; safetensors metadata holds
    # "lora_config" (JSON of LoRAConfig) and "metadata" (JSON of the dict, e.g. base model, step)
def load_adapter(path) -> tuple[dict[str, Tensor], LoRAConfig, dict]
```

Order of operations everywhere: `create_model` → `load_weights` (pretrained) →
`apply_lora` → `set_gradient_checkpointing` → `load_lora_state_dict` (resume/sample).

## weights.py

Facts about the source file (read from its header, without downloading weights):
`https://huggingface.co/openai-community/gpt2-xl/resolve/main/model.safetensors`
is 6,431,829,964 bytes; 8-byte header length = 58,564; 628 tensors, all `F32`;
metadata `{"format": "pt"}`; names have **no** `transformer.` prefix and there is
**no** `lm_head` (tied). 48 tensors (one per layer) are causal-mask buffers
`h.{i}.attn.bias` `[1,1,1024,1024]` (201,326,592 bytes; also `attn.masked_bias` in
some files) that are skipped; the other 580 are parameters. Match mask buffers on
the last two dotted name parts (`attn`, `bias`), never with `endswith("attn.bias")`,
which would also drop the real `attn.c_attn.bias`. Download ≈ 6.23 GB. Conv1D weights `[in, out]`: `attn.c_attn.weight [1600, 4800]`,
`attn.c_proj.weight [1600, 1600]`, `mlp.c_fc.weight [1600, 6400]`,
`mlp.c_proj.weight [6400, 1600]` must be transposed. HF redirects (302) to a CDN
that supports `Range` requests.

```python
HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/model.safetensors"
def convert_hf_name(name: str) -> str | None
    # "h.0.attn.c_attn.weight" → "transformer.h.0.attn.c_attn.weight"; mask buffers and
    # lm_head → None (skip). Accepts names already prefixed with "transformer.".
def needs_transpose(name: str) -> bool                     # the four Conv1D weight kinds
def convert_hf_tensor(name: str, tensor: Tensor) -> tuple[str, Tensor] | None
def expected_shapes(config: GPTConfig) -> dict[str, tuple[int, ...]]   # our names, no lm_head
def default_weights_path(model_name: str, dtype: str = "float16") -> Path
    # Path("weights") / f"{model_name}-fp16.safetensors" (fp16 | bf16 | fp32)
def read_remote_header(url: str, session=None) -> tuple[dict, int]
    # (tensor index without "__metadata__", byte offset where tensor data starts)
def download_and_convert(model_name: str = "gpt2-xl", out_path=None, dtype: str = "float16",
                         revision: str = "main", url: str | None = None,
                         chunk_bytes: int = 64 * 2**20, session=None,
                         progress: bool = True) -> Path:
    """Stream each needed tensor with HTTP Range requests, convert name/layout/dtype, and
    write a safetensors file in OUR naming and nn.Linear layout. Peak memory is about one
    tensor; peak disk is the output file only. Resumable: writes `<out>.partial` plus
    `<out>.progress.json` (completed tensor names); rerunning skips finished tensors.
    Retries each request with backoff; always requests the original resolve URL (CDN
    links are signed and expire). Verifies names/shapes at the end, then renames to
    `out_path`. File metadata: format="gpt2lora-v1", model_name, dtype, source url,
    revision."""
def load_weights(model: GPT, path, strict: bool = True) -> None
    # Load a download_and_convert file into an existing (un-LoRA'd) model, one tensor at a
    # time (safe_open, CPU), casting to each parameter's dtype/device. Strict: every
    # expected name present with the right shape. Keeps lm_head tied.
def load_hf_state_dict(model: GPT, state_dict: dict[str, Tensor]) -> None
    # Same, from an in-memory HF-format state dict (used by tests / parity checks).
def main(argv=None) -> None
    # gpt2lora-download [--model gpt2-xl] [--out PATH] [--dtype float16] [--revision main]
    #                   [--yes] [--force]
    # Prints download size (skipping mask buffers), output size, free disk; refuses if free
    # disk < output size + 1 GiB unless --force; asks for confirmation unless --yes.
```

## data.py

On-disk format of a prepared dataset directory:

| file | dtype | meaning |
|---|---|---|
| `train.bin`, `val.bin` | uint16 | token stream; every document/example ends with EOT |
| `train_mask.bin`, `val_mask.bin` | uint8 | instruct only; same length; 1 = token is a training target |
| `train_starts.npy`, `val_starts.npy` | int64 | instruct only; offset where each example starts |
| `meta.json` | JSON | `{"format": "text"\|"instruct", "tokenizer": "gpt2", "template": "alpaca"\|null, "splits": {"train": {"tokens": n, "documents": k}, "val": {...}}, "dropped_too_long": n, "sources": [...]}` |

Instruction template (Alpaca style). The `### Input:` section appears only when
the input/context is non-empty. Loss mask is 0 for every prompt token (through
the newline after `### Response:`) and 1 for the response tokens and the final EOT.

```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{response}<|endoftext|>
```

```python
EOT_TOKEN = 50256 ; IGNORE_INDEX = -100
def get_tokenizer() -> tiktoken.Encoding                  # cached tiktoken "gpt2"
def format_prompt(instruction: str, input: str = "") -> str   # template up to "### Response:\n"
def normalize_example(record: dict) -> tuple[str, str, str]
    # (instruction, input, response); accepts instruction|prompt|question,
    # input|context, response|output|answer. ValueError on missing fields.
def encode_instruct_example(enc, instruction: str, input: str, response: str)
    -> tuple[list[int], list[int]]                         # tokens, mask (equal lengths)
def prepare_text(inputs: Sequence[Path], out_dir: Path, val_frac: float = 0.05) -> dict
    # each file is a document (EOT appended); each file's tokens split: first
    # (1 - val_frac) → train, rest → val. Returns meta.
def prepare_instruct(inputs: Sequence[Path], out_dir: Path, val_frac: float = 0.05,
                     seed: int = 1337, max_tokens: int = 1024) -> dict
    # JSONL (or a JSON list) of records; shuffle with seed; split; drop examples longer
    # than max_tokens (counted in meta). Returns meta.
DATASET_URLS = {"dolly": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
                "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"}
def download_file(url: str, dest: Path) -> Path           # skip if dest exists; atomic write

class TokenDataset:
    def __init__(self, data_dir, split: str, block_size: int): ...   # np.memmap
    has_mask: bool
    def __len__(self) -> int                                 # tokens in split
    def get_batch(self, batch_size: int, rng: np.random.Generator) -> tuple[LongTensor, LongTensor]:
        """CPU tensors x, y [batch_size, block_size]; y = x shifted by one; y = -100 where
        mask == 0. If starts exist, each window begins at a random example start (with
        enough room); otherwise at a uniform random offset."""
    def iter_sequential(self, batch_size: int, max_batches: int | None = None):
        """Deterministic non-overlapping windows over the split (for full evaluation)."""

class SyntheticDataset:     # same interface; random tokens; for benchmarks and tests
    def __init__(self, block_size: int, vocab_size: int = 50257, n_tokens: int = 1_000_000, seed: int = 0)

def load_dataset(data_dir: str, split: str, block_size: int, vocab_size: int = 50257)
    # "synthetic" → SyntheticDataset, else TokenDataset
```

## prepare.py

```
gpt2lora-prepare text INPUT... --out DIR [--val-frac 0.05]
gpt2lora-prepare instruct INPUT... --out DIR [--val-frac 0.05] [--max-tokens 1024] [--seed 1337]
gpt2lora-prepare dolly       [--out data/dolly]       [--raw-dir data/raw] [--max-tokens 512]
gpt2lora-prepare shakespeare [--out data/shakespeare] [--raw-dir data/raw]
```
`def main(argv: list[str] | None = None) -> None`. Prints a summary of meta.json.

## train.py

```python
def get_lr(step: int, cfg: TrainConfig) -> float
    # linear warmup from lr/warmup to lr over warmup_steps, cosine to lr*min_lr_ratio at max_steps
def build_model(cfg: TrainConfig, device: torch.device) -> GPT
    # create_model(init="empty"|"random") → load_weights if pretrained → apply_lora →
    # set_gradient_checkpointing(cfg.grad_checkpointing)
class LossScaler:            # dynamic loss scaling for float16; a no-op when disabled
    def __init__(self, enabled: bool, init_scale: float = 2.0**12, growth_interval: int = 200)
    def scale(self, loss) -> Tensor ; def unscale_and_check(self, params) -> bool  # False = inf/nan → skip step
    def update(self, found_inf: bool) -> None ; state_dict()/load_state_dict()
@torch.no_grad()
def estimate_val_loss(model, dataset, cfg, device) -> float   # fixed-seed batches, comparable across evals
def train(cfg: TrainConfig) -> dict                           # summary: steps, best_val_loss, adapter path
def main(argv=None) -> None   # gpt2lora-train --config PATH [key=value ...]
```

Run directory `cfg.out_dir`: `config.json` (resolved config), `log.jsonl` (one JSON
object per log/eval event), `checkpoint.pt` (LoRA state, optimizer, scaler, step,
RNG states, best val loss, config dict; written atomically via temp file + rename),
`adapter.safetensors` (latest), `adapter-best.safetensors` (best val loss),
`samples.md` (samples appended at each sample_interval). Ctrl-C saves a checkpoint
and exits cleanly. Each log line shows step, loss, lr, grad norm, tokens/s, step
time, memory, ETA.

## sample.py

```
gpt2lora-sample [--config PATH] [--model gpt2-xl] [--weights PATH] [--init-from pretrained|random]
                [--adapter PATH] [--prompt TEXT] [--instruct] [--compare]
                [--max-new-tokens 200] [--temperature 0.8] [--top-k 50] [--top-p 0.95]
                [--num-samples 1] [--seed 1337] [--device auto] [--dtype float16]
```
No `--prompt` → interactive loop. `--instruct` wraps the prompt with `format_prompt`
and stops at EOT. `--compare` prints base model vs adapter on the same prompt and seed.

## evaluate.py

```
gpt2lora-eval --config PATH [--adapter PATH] [--compare] [--split val] [--max-batches N] [key=value ...]
```
Mean loss over target tokens and perplexity on a split (via `iter_sequential`);
`--compare` reports base and adapted side by side.
