# 05 · Data and loss masking

GPT-2 only ever learned to continue text. Instruction tuning, here, means
showing it many examples laid out in one fixed text format: a preamble, the
instruction, an optional input, then the response. After enough of them, the
model continues `### Response:` with an answer and then stops. Two details
decide whether this works. First, the loss counts only the response tokens
and the final `<|endoftext|>`, not the prompt. Second, each training window
starts at the beginning of an example. `gpt2lora-prepare` turns raw data into
flat `uint16` token files plus a mask and a list of example starts. The
training loop then reads random 512-token windows from those files without
loading them into memory.

## Two kinds of data

| format | source | what is learned | windows start |
|---|---|---|---|
| `text` | plain text files (Tiny Shakespeare, your notes) | every token | anywhere |
| `instruct` | JSONL of instruction/input/response (Dolly, your own) | response + EOT only | at an example start |

**databricks-dolly-15k** has about 15,000 instruction/response pairs written
by Databricks employees (CC BY-SA 3.0). Each record has `instruction`,
`context` (often empty), `response` and `category`. **Tiny Shakespeare** is
about 1 MB of plays in a single file, roughly 340k GPT-2 tokens.

## The template

```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{response}<|endoftext|>
```

The `### Input:` section is left out when the input is empty. This is the
Alpaca format. The text itself does not matter much, but it has to be
identical in training and at sampling time. At sampling time,
`gpt2lora-sample --instruct` feeds `format_prompt(instruction, input)`, which
is the template up to and including the newline after `### Response:`, and
lets the model write the rest.

Sizes, measured with the GPT-2 tokenizer: the preamble line plus its blank
line is 19 tokens. A prompt with a one-sentence instruction ("Give three tips
for staying focused while studying.") is 39 tokens. A short three-line answer
is about 26.

## Tokenising prompt and response separately

`encode_instruct_example` builds each example as

```python
prompt_ids   = enc.encode_ordinary(format_prompt(instruction, input))
response_ids = enc.encode_ordinary(response.strip()) + [EOT_TOKEN]   # EOT_TOKEN = 50256
tokens = prompt_ids + response_ids
mask   = [0] * len(prompt_ids) + [1] * len(response_ids)
```

Why not encode the whole string at once? In general, BPE can merge characters
*across* a boundary. Suppose the response kept a leading blank line. Then the
prompt's final `\n` and the response's first `\n` would encode jointly as one
`\n\n` token (id 628). That token is half prompt and half response, so no mask
boundary would be correct. This code strips every field, and GPT-2's
pre-tokenizer always splits the prompt's final `\n` from the word after it,
so the joint encoding happens to give the same tokens here. Encoding
separately means we don't have to rely on that. It also guarantees two
things:

1. the mask boundary always falls between two tokens, and
2. the prompt tokens in training are exactly the tokens `format_prompt`
   produces at sampling time, so the model sees the same prefix in both
   places.

`<|endoftext|>` is appended as the token id 50256. `encode_ordinary` turns a
literal `<|endoftext|>` string inside the data into plain characters, so a
record cannot smuggle in a fake end of example. The only real EOT is the one
added here.

## The loss mask

For the training targets, y is x shifted by one position. A target counts only
if its mask value is 1, and otherwise becomes `-100` (`IGNORE_INDEX`), which
the cross-entropy skips:

```
tokens:   [Below] [ is] ... [###] [ Response] [:] [\n] [1] [.] [ Put] ... [<eot>]
mask:       0      0   ...   0       0         0    0   1   1    1    ...    1
```

What the model is trained to do:

- Predict the first response token from the `\n` after `### Response:`.
- Predict each later response token from everything before it.
- Predict `<|endoftext|>` when the answer is complete.

The last point is what makes generation stop. Leave EOT out of the mask, and
a tuned model runs past its answer, often straight into a new "Below is an
instruction" block.

Why not learn the prompt as well? The 19-token preamble is identical in every
example, so the model would quickly predict it almost perfectly. Those easy
tokens would make the loss look better than it is, and they would take
gradient signal away from the part we care about. The instructions themselves
are not what we want the model to imitate. The cost is that each step has
fewer target tokens: a 512-token window might contain 300 targets instead of
512.

The model's loss is `sum over targets / max(count, 1)`. A window made only of
prompt tokens (possible when a Dolly context is longer than 512 tokens) gives
a loss of 0, not NaN.

## Packing and example-boundary windows

All examples of a split are concatenated into one long stream, and each
example ends with EOT. `train_starts.npy` records the offset where each one
begins. `TokenDataset.get_batch` picks a random example start s among those
with `s + 513 <= len(tokens)`, then takes `x = tokens[s : s+512]` and
`y = tokens[s+1 : s+513]`. Target `y[t]` is masked by `mask[s+t+1]`, the mask
of the token being predicted.

Why not pad each example to its own 512-token sequence? Dolly examples are
short. Prepared Dolly has 2,124,378 training tokens over 13,361 examples,
about 159 tokens each, so padding would spend roughly two-thirds of each
sequence's compute on padding. Packing
fills the window: after the first example's EOT, the window carries on into
the next example or two. There is no attention mask between them. The EOT
separates them, which is also how GPT-2 saw separate documents during
pretraining.

Why start at example boundaries instead of uniform random offsets? A random
offset usually lands in the middle of an example. The window then opens with
half a response whose instruction has been cut off, and the model is trained
to continue an answer to a question it cannot see. Starting at a boundary
makes the first example in every window complete (if it fits). It also puts
the template at position 0, as at sampling time. Only the last example in a
window can be cut short. Its visible response tokens are still valid
targets, since everything before them is in the window.

Two limits follow:

- Examples longer than `max_tokens` are dropped at prepare time and counted
  in `meta.json` as `dropped_too_long`. `gpt2lora-prepare dolly` defaults to
  `--max-tokens 512`, matching the training `block_size`, so every kept
  example fits in one window together with its EOT. For Dolly that drops 952
  of 15,011 examples. `gpt2lora-prepare instruct` defaults to 1,024 (the
  whole context). The split happens *before* the drop, so changing
  `max_tokens` never moves an example from train to val.
- If you keep examples longer than `block_size` (for example `instruct` data
  at the default 1,024 with `block_size = 512`), each is seen only up to its
  512th token, and the rest of its response is never trained on. Either
  match `--max-tokens` to `block_size`, or raise `block_size` (memory
  permitting, see note 04).

For `text` data there are no starts. Windows begin at uniform random offsets,
and every token is a target.

## Train / validation split

- **instruct:** examples are shuffled with `seed` (1337), then the last
  `val_frac` (5%) become validation. For Dolly that leaves 13,361 train and
  698 val examples after the long ones are dropped. Shuffling matters
  because Dolly's file is grouped by category, and the validation set should
  look like the training set.
- **text:** each input file is one document (EOT appended). The first 95% of
  its tokens go to train and the last 5% to val. The train piece also gets an
  EOT at the cut, so one file never runs straight into the next. For Tiny
  Shakespeare, that gives 321,126 train and 16,901 val tokens.

For evaluation, `iter_sequential` ignores example starts. It tiles the split
with non-overlapping 512-token windows, so every target is scored exactly
once. Only the last partial window gets dropped.

## Files on disk

```
data/dolly/
  train.bin  val.bin               uint16 token ids
  train_mask.bin  val_mask.bin     uint8, 1 = training target (instruct only)
  train_starts.npy  val_starts.npy int64 example offsets (instruct only)
  meta.json                        format, tokenizer, template, counts, sources
```

`uint16` works because the vocabulary has 50,257 entries, under 65,536. That
halves the size compared with int32: Dolly's 2.1M training tokens take
4.2 MB. The files are read
with `np.memmap`, so a batch touches only the bytes it needs, and the OS page
cache keeps hot data in RAM without the program loading anything up front.

## Your own data

Instruction data is JSONL, one record per line (a JSON list also works).
Field names are flexible. `instruction` | `prompt` | `question`; `input` |
`context` (optional); `response` | `output` | `answer`.

```json
{"instruction": "Translate to French.", "input": "Good morning.", "response": "Bonjour."}
{"prompt": "What is the capital of Peru?", "answer": "Lima."}
```

```
uv run gpt2lora-prepare instruct my_data.jsonl --out data/mine --max-tokens 512
uv run gpt2lora-prepare text notes/*.txt --out data/mytext
uv run gpt2lora-train --config configs/xl-dolly.toml data_dir=data/mine out_dir=runs/mine
```

Fields are stripped of surrounding whitespace. A record with a missing or
empty instruction or response, or a JSONL line that isn't valid JSON, is
skipped and counted, and the first five problems are printed. A JSON list
that fails to parse stops preparation. Re-running `prepare` into the same
directory overwrites it.

## Where this lives in the code

- `src/gpt2lora/data.py`: `EOT_TOKEN`, `IGNORE_INDEX`, `get_tokenizer`,
  `format_prompt`, `normalize_example`, `encode_instruct_example`,
  `prepare_text`, `prepare_instruct`, `DATASET_URLS`, `download_file`,
  `TokenDataset` (`get_batch`, `iter_sequential`), `SyntheticDataset`,
  `load_dataset`.
- `src/gpt2lora/prepare.py`: the `gpt2lora-prepare` CLI (`text`, `instruct`,
  `dolly`, `shakespeare`).
- `src/gpt2lora/model.py`: `GPT.forward` computes the masked loss.
