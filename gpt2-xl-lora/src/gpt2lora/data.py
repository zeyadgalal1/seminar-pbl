"""Data: tokenizer, instruction template, dataset preparation and batch sampling.

Two kinds of dataset are prepared into a directory of flat binary files:

* ``text``: plain documents (e.g. Shakespeare). Every token is a training target.
* ``instruct``: instruction/response pairs (e.g. Dolly). Each example is rendered
  with an Alpaca-style template and only the *response* is a training target.

The on-disk format is deliberately simple (raw arrays, no framing, see the table
in notes/00-design.md). Training opens the files with ``np.memmap``, so a dataset
of any size costs almost no RAM, and a batch is just a few slices of an array.

    out_dir/
      train.bin, val.bin               uint16 token stream, each document/example ends with EOT
      train_mask.bin, val_mask.bin     uint8, instruct only: 1 = this token is a target
      train_starts.npy, val_starts.npy int64, instruct only: where each example starts
      meta.json                        what was prepared, how, and how much
"""

from __future__ import annotations

import functools
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import requests
import tiktoken
import torch

EOT_TOKEN = 50256  # <|endoftext|>: GPT-2's only special token; separates documents/examples
IGNORE_INDEX = -100  # target value that cross-entropy skips (PyTorch's default ignore_index)

DATASET_URLS = {
    "dolly": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}

# Token ids are stored as uint16: the GPT-2 vocabulary has 50257 entries, which fits
# under 2**16 = 65536. That is 2 bytes per token instead of 8 for int64, so files
# (and the OS page cache holding them) are 4x smaller. Batches become int64 only
# when they are sliced out, because PyTorch wants int64 class indices for targets.
TOKEN_DTYPE = np.uint16
MASK_DTYPE = np.uint8
STARTS_DTYPE = np.int64  # offsets can exceed 65535, so they need a wide type


# ---------------------------------------------------------------------------
# Tokenizer and instruction template
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def get_tokenizer() -> tiktoken.Encoding:
    """GPT-2's byte-level BPE tokenizer (cached: building it parses 50k merges)."""
    return tiktoken.get_encoding("gpt2")


PROMPT_HEADER = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
)


def format_prompt(instruction: str, input: str = "") -> str:
    """Render the Alpaca-style prompt, ending with "### Response:\\n".

    The "### Input:" section is only included when `input` is non-empty after
    stripping, so examples without context don't carry an empty, meaningless
    section. Sampling uses this same function, so the model sees at inference
    exactly the prompt shape it was trained on.
    """
    instruction, input = instruction.strip(), input.strip()
    prompt = f"{PROMPT_HEADER}### Instruction:\n{instruction}\n\n"
    if input:
        prompt += f"### Input:\n{input}\n\n"
    return prompt + "### Response:\n"


# Different datasets spell the same three fields differently (Dolly says
# "context", Alpaca says "input" and "output", Q&A sets say "question"/"answer").
# The first key present (and not null) wins.
_INSTRUCTION_KEYS = ("instruction", "prompt", "question")
_INPUT_KEYS = ("input", "context")
_RESPONSE_KEYS = ("response", "output", "answer")


def _get_field(record: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(f"field {key!r} must be a string, got {type(value).__name__}")
        return value.strip()
    return ""


def normalize_example(record: dict) -> tuple[str, str, str]:
    """Return (instruction, input, response) from a record with any common key spelling.

    Fields are stripped of surrounding whitespace. `input` is optional and may be
    empty. A missing or empty instruction or response raises ValueError: an empty
    response would teach the model nothing except to stop immediately.
    """
    if not isinstance(record, dict):
        raise ValueError(f"expected a JSON object, got {type(record).__name__}")
    instruction = _get_field(record, _INSTRUCTION_KEYS)
    input = _get_field(record, _INPUT_KEYS)
    response = _get_field(record, _RESPONSE_KEYS)
    if not instruction:
        raise ValueError(f"missing or empty instruction (looked for {', '.join(_INSTRUCTION_KEYS)})")
    if not response:
        raise ValueError(f"missing or empty response (looked for {', '.join(_RESPONSE_KEYS)})")
    return instruction, input, response


def encode_instruct_example(
    enc: tiktoken.Encoding, instruction: str, input: str, response: str
) -> tuple[list[int], list[int]]:
    """Tokenize one example; return (tokens, mask) of equal length.

    mask is 0 for every prompt token and 1 for every response token plus the
    final EOT. Why a mask at all: we want the model to learn to *answer*
    instructions, not to generate instructions, so loss is only taken on the
    response. Why EOT is a target: that is how the model learns to stop.

    Prompt and response are encoded separately so the mask boundary falls
    exactly between them by construction. (Encoding the joined string would give
    the same tokens here, because GPT-2's pre-tokenizer always splits the "\\n"
    that ends the prompt from the text after it, but separate encoding doesn't
    rely on that.) `encode_ordinary` treats a literal "<|endoftext|>" inside user
    text as plain characters, so data can't inject a fake end-of-example; the
    only real EOT is the one appended here.
    """
    prompt_tokens = enc.encode_ordinary(format_prompt(instruction, input))
    response_tokens = enc.encode_ordinary(response.strip()) + [EOT_TOKEN]
    tokens = prompt_tokens + response_tokens
    mask = [0] * len(prompt_tokens) + [1] * len(response_tokens)
    return tokens, mask


# ---------------------------------------------------------------------------
# Preparing a dataset directory
# ---------------------------------------------------------------------------


def _check_val_frac(val_frac: float) -> None:
    if not 0.0 <= val_frac < 1.0:
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")


def _num_val(n: int, val_frac: float) -> int:
    """How many of `n` items (tokens or examples) go to the val split.

    At least 1 whenever val_frac > 0, so a tiny dataset still gets a val split
    (round() alone would give 0 for, say, 3 examples at 5%), and at most n - 1, so
    train is never empty.
    """
    if val_frac == 0 or n < 2:
        return 0
    return min(max(1, round(n * val_frac)), n - 1)


def _concat(parts: list[np.ndarray], dtype: Any) -> np.ndarray:
    return np.concatenate(parts).astype(dtype, copy=False) if parts else np.zeros(0, dtype=dtype)


def _write_meta(out_dir: Path, meta: dict) -> None:
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def prepare_text(inputs: Sequence[Path], out_dir: Path, val_frac: float = 0.05) -> dict:
    """Tokenize plain-text files into `out_dir` (format "text"). Returns the meta dict.

    Each file is one document with EOT appended. Each document is split by
    position: its first (1 - val_frac) of tokens go to train and the rest to val.
    Splitting inside each file (rather than holding out whole files) means one big
    file like Shakespeare still gets a val split, and val text is contiguous text
    the model has never seen.

    The train piece of a split document also gets an EOT at the cut, so every
    document in train.bin ends with EOT as the format promises, and the end of
    one file never runs straight into the start of the next.
    """
    _check_val_frac(val_frac)
    enc = get_tokenizer()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pieces: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    for path in inputs:
        text = Path(path).read_text(encoding="utf-8")
        if not text.strip():
            print(f"skipping empty file {path}")
            continue
        doc = enc.encode_ordinary(text) + [EOT_TOKEN]
        n_val = _num_val(len(doc), val_frac)
        if n_val == 0:
            pieces["train"].append(np.array(doc, dtype=TOKEN_DTYPE))
        else:
            cut = len(doc) - n_val
            pieces["train"].append(np.array(doc[:cut] + [EOT_TOKEN], dtype=TOKEN_DTYPE))
            pieces["val"].append(np.array(doc[cut:], dtype=TOKEN_DTYPE))
    if not pieces["train"]:
        raise ValueError("no non-empty input files")

    splits = {}
    for split, docs in pieces.items():
        tokens = _concat(docs, TOKEN_DTYPE)
        tokens.tofile(out_dir / f"{split}.bin")
        splits[split] = {"tokens": int(len(tokens)), "documents": len(docs)}
        # A text dataset has no masks or starts. Remove any left over from an
        # earlier instruct run in the same directory; TokenDataset decides whether
        # a split is masked by whether these files exist.
        (out_dir / f"{split}_mask.bin").unlink(missing_ok=True)
        (out_dir / f"{split}_starts.npy").unlink(missing_ok=True)

    meta = {
        "format": "text",
        "tokenizer": "gpt2",
        "template": None,
        "splits": splits,
        "dropped_too_long": 0,
        "sources": [str(p) for p in inputs],
    }
    _write_meta(out_dir, meta)
    return meta


def _load_records(path: Path) -> tuple[list[tuple[str, Any]], list[str]]:
    """Read a JSONL file or a JSON list. Returns ([(location, record)], [parse errors]).

    A JSONL line that isn't valid JSON is reported, not fatal: one bad line in a
    15k-line file shouldn't stop preparation. A broken JSON list is fatal, since
    nothing in it can be trusted.
    """
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        records = json.loads(text)
        return [(f"{path}[{i}]", r) for i, r in enumerate(records)], []
    records, errors = [], []
    # split("\n"), not splitlines(): splitlines also breaks on characters such as
    # U+2028 that can legally appear unescaped inside a JSON string.
    for lineno, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            records.append((f"{path}:{lineno}", json.loads(line)))
        except json.JSONDecodeError as e:
            errors.append(f"{path}:{lineno}: invalid JSON ({e.msg})")
    return records, errors


def prepare_instruct(
    inputs: Sequence[Path],
    out_dir: Path,
    val_frac: float = 0.05,
    seed: int = 1337,
    max_tokens: int = 1024,
) -> dict:
    """Tokenize instruction data into `out_dir` (format "instruct"). Returns the meta dict.

    Steps: read every record (JSONL or a JSON list), normalize it (malformed
    records are counted and skipped), shuffle with `seed`, split, then encode each
    example and drop those longer than `max_tokens`.

    Why shuffle: source files are often sorted (Dolly is grouped by category), and
    the val split must look like train. Why split *before* dropping: which
    examples land in val then does not depend on `max_tokens`, so changing it
    never moves an example from train into val. Why drop long examples: a window
    starts at an example's first token, so anything beyond the context length
    could never be seen together with its instruction.
    """
    _check_val_frac(val_frac)
    enc = get_tokenizer()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples: list[tuple[str, str, str]] = []
    malformed: list[str] = []
    for path in inputs:
        records, errors = _load_records(Path(path))
        malformed += errors
        for where, record in records:
            try:
                examples.append(normalize_example(record))
            except ValueError as e:
                malformed.append(f"{where}: {e}")

    n = len(examples)
    if n == 0:
        raise ValueError(f"no valid examples in {[str(p) for p in inputs]}")
    if val_frac > 0 and n < 2:
        raise ValueError("need at least 2 examples to make train and val splits (or use val_frac=0)")

    order = np.random.default_rng(seed).permutation(n)
    n_val = _num_val(n, val_frac)
    split_ids = {"train": order[: n - n_val], "val": order[n - n_val :]}

    dropped = 0
    splits = {}
    for split, ids in split_ids.items():
        tok_parts, mask_parts, starts = [], [], []
        offset = 0
        for i in ids:
            tokens, mask = encode_instruct_example(enc, *examples[i])
            if len(tokens) > max_tokens:
                dropped += 1
                continue
            starts.append(offset)
            offset += len(tokens)
            tok_parts.append(np.array(tokens, dtype=TOKEN_DTYPE))
            mask_parts.append(np.array(mask, dtype=MASK_DTYPE))
        if len(ids) > 0 and not starts:
            raise ValueError(
                f"every {split} example is longer than max_tokens={max_tokens}; raise max_tokens"
            )
        _concat(tok_parts, TOKEN_DTYPE).tofile(out_dir / f"{split}.bin")
        _concat(mask_parts, MASK_DTYPE).tofile(out_dir / f"{split}_mask.bin")
        np.save(out_dir / f"{split}_starts.npy", np.array(starts, dtype=STARTS_DTYPE))
        splits[split] = {"tokens": offset, "documents": len(starts)}

    print(
        f"read {n + len(malformed)} records: {n} valid, {len(malformed)} malformed (skipped), "
        f"{dropped} longer than max_tokens={max_tokens} (dropped)"
    )
    for message in malformed[:5]:
        print(f"  malformed: {message}")
    if len(malformed) > 5:
        print(f"  ... and {len(malformed) - 5} more")

    meta = {
        "format": "instruct",
        "tokenizer": "gpt2",
        "template": "alpaca",
        "splits": splits,
        "dropped_too_long": dropped,
        "sources": [str(p) for p in inputs],
    }
    _write_meta(out_dir, meta)
    return meta


_DOWNLOAD_CHUNK = 1 << 20  # 1 MiB


def download_file(url: str, dest: Path) -> Path:
    """Download `url` to `dest`, unless `dest` already exists. Returns `dest`.

    The body is streamed (never held in memory) into a temporary file in the same
    directory, which is renamed to `dest` only once complete. os.replace is atomic
    within one filesystem, so an interrupted download never leaves a truncated
    file at `dest` that the "already exists" check would later trust.
    """
    dest = Path(dest)
    if dest.exists():
        print(f"{dest} exists, skipping download")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    tmp = Path(tmp_name)
    print(f"downloading {url}")
    try:
        # "identity" asks the server not to gzip, so Content-Length is the real size.
        headers = {"Accept-Encoding": "identity"}
        with os.fdopen(fd, "wb") as f, requests.get(url, stream=True, timeout=60, headers=headers) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            for chunk in r.iter_content(_DOWNLOAD_CHUNK):
                f.write(chunk)
                done += len(chunk)
                of_total = f" / {total / 2**20:.1f}" if total else ""
                print(f"\r  {done / 2**20:.1f}{of_total} MiB", end="", flush=True)
        print()
        os.replace(tmp, dest)
    except BaseException:  # includes Ctrl-C: never leave the temp file behind
        tmp.unlink(missing_ok=True)
        raise
    return dest


# ---------------------------------------------------------------------------
# Datasets: sampling training windows
# ---------------------------------------------------------------------------


class _WindowDataset:
    """Shared batching logic over a token array with an optional loss mask and starts.

    A window at offset o is block_size + 1 consecutive tokens: x is the first
    block_size and y the last block_size, so y[t] is the token that follows x[t]
    and the model learns to predict the next token at every position at once.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        block_size: int,
        mask: np.ndarray | None = None,
        starts: np.ndarray | None = None,
        name: str = "dataset",
    ) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if len(tokens) < block_size + 1:
            raise ValueError(
                f"{name} has {len(tokens)} tokens, but block_size={block_size} needs at least "
                f"{block_size + 1} (one window plus the next-token target); use a smaller "
                f"block_size or more data"
            )
        if mask is not None and len(mask) != len(tokens):
            raise ValueError(f"{name}: mask has {len(mask)} entries for {len(tokens)} tokens")
        self.tokens = tokens
        self.block_size = block_size
        self.mask = mask
        self.has_mask = mask is not None
        self.starts = starts
        # Only starts that leave room for a full window can be sampled. An example
        # starting within block_size tokens of the end would run off the array.
        self.window_starts: np.ndarray | None = None
        if starts is not None:
            eligible = starts[starts + block_size + 1 <= len(tokens)]
            if len(eligible) > 0:
                self.window_starts = eligible

    def __len__(self) -> int:
        """Number of tokens in the split."""
        return len(self.tokens)

    def _windows(self, offsets: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        B = self.block_size
        chunk = np.stack([self.tokens[o : o + B + 1] for o in offsets]).astype(np.int64)
        x = np.ascontiguousarray(chunk[:, :-1])
        y = chunk[:, 1:].copy()
        if self.mask is not None:
            # y[:, t] is the token at position o + t + 1, so whether it is a target is
            # decided by mask[o + t + 1]: prompt tokens (mask 0) get IGNORE_INDEX.
            m = np.stack([self.mask[o + 1 : o + B + 1] for o in offsets])
            y[m == 0] = IGNORE_INDEX
        return torch.from_numpy(x), torch.from_numpy(y)

    def get_batch(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Random batch (x, y): CPU int64 tensors of shape [batch_size, block_size].

        y is x shifted left by one, with IGNORE_INDEX where the target is not a
        training token (mask 0). With example starts, each window begins at a
        random example start, so the model always sees an instruction from its
        first token, as it will when sampling; a window that began mid-example
        would score response tokens whose instruction is out of view. Without
        starts (plain text, or no start leaves room), windows begin at uniform
        random offsets. The caller owns `rng`, which keeps sampling reproducible.
        """
        if self.window_starts is not None:
            offsets = rng.choice(self.window_starts, size=batch_size)
        else:
            offsets = rng.integers(0, len(self.tokens) - self.block_size, size=batch_size)
        return self._windows(offsets)

    def iter_sequential(
        self, batch_size: int, max_batches: int | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield deterministic, non-overlapping windows over the split, in order.

        Window k starts at k * block_size, so the targets of consecutive windows
        tile the split and every target is scored exactly once. Windows ignore
        example starts: evaluation wants every token once, not a sample. The final
        partial window (fewer than block_size targets) is dropped, so up to
        block_size - 1 tokens at the end are never scored, and the last batch may
        hold fewer than batch_size windows. `max_batches` stops early.
        """
        n_windows = (len(self.tokens) - 1) // self.block_size
        offsets = np.arange(n_windows, dtype=np.int64) * self.block_size
        if max_batches is not None:
            offsets = offsets[: max_batches * batch_size]
        for i in range(0, len(offsets), batch_size):
            yield self._windows(offsets[i : i + batch_size])


class TokenDataset(_WindowDataset):
    """One split ("train" or "val") of a directory written by prepare_text/prepare_instruct.

    Files are opened with np.memmap (read-only): the OS pages in only the bytes a
    batch touches and can evict them under memory pressure, so a dataset far
    larger than RAM costs almost nothing on an 8 GB machine. A split is masked
    (has_mask) when its `<split>_mask.bin` exists.
    """

    def __init__(self, data_dir: str | Path, split: str, block_size: int) -> None:
        data_dir = Path(data_dir)
        bin_path = data_dir / f"{split}.bin"
        if not bin_path.exists():
            raise FileNotFoundError(f"{bin_path} not found; prepare the data first with gpt2lora-prepare")
        name = f"split {split!r} of {data_dir}"
        n_tokens = bin_path.stat().st_size // np.dtype(TOKEN_DTYPE).itemsize
        if n_tokens == 0:  # checked here because np.memmap refuses empty files
            raise ValueError(f"{name} is empty (was it prepared with val_frac=0?)")
        tokens = np.memmap(bin_path, dtype=TOKEN_DTYPE, mode="r")

        mask_path = data_dir / f"{split}_mask.bin"
        starts_path = data_dir / f"{split}_starts.npy"
        mask = np.memmap(mask_path, dtype=MASK_DTYPE, mode="r") if mask_path.exists() else None
        starts = np.load(starts_path).astype(np.int64) if starts_path.exists() else None

        meta_path = data_dir / "meta.json"
        self.meta: dict = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.split = split
        super().__init__(tokens, block_size, mask=mask, starts=starts, name=name)


class SyntheticDataset(_WindowDataset):
    """Uniformly random tokens with the TokenDataset interface (has_mask False).

    For benchmarks and tests: measures speed and memory without preparing any
    data. A model can't learn anything from it beyond the unigram distribution,
    so loss should settle near ln(vocab_size).
    """

    def __init__(
        self, block_size: int, vocab_size: int = 50257, n_tokens: int = 1_000_000, seed: int = 0
    ) -> None:
        dtype = TOKEN_DTYPE if vocab_size <= 2**16 else np.int64
        tokens = np.random.default_rng(seed).integers(0, vocab_size, size=n_tokens, dtype=dtype)
        super().__init__(tokens, block_size, name="synthetic dataset")


def load_dataset(
    data_dir: str, split: str, block_size: int, vocab_size: int = 50257
) -> TokenDataset | SyntheticDataset:
    """Return SyntheticDataset when data_dir == "synthetic", else TokenDataset.

    Synthetic train and val use different seeds (0 and 1), so val isn't
    literally the training data.
    """
    if str(data_dir) == "synthetic":
        return SyntheticDataset(block_size, vocab_size=vocab_size, seed=0 if split == "train" else 1)
    return TokenDataset(data_dir, split, block_size)
