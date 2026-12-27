"""Download OpenAI's GPT-2 weights from the Hugging Face Hub and load them into our model.

The problem
-----------
GPT-2 XL is published as one 6.4 GB float32 file. This Mac has 8 GB of RAM (shared
with the GPU) and about 11 GB of free disk. We want a 3.1 GB float16 file in *our*
naming and layout, and we never want to hold the 6.4 GB file in memory, or even on
disk. So we never download the file as a whole. We read its header, then fetch each
tensor we need with an HTTP `Range` request, convert it, and write it straight into
the output file.

The safetensors format (why this is possible at all)
----------------------------------------------------
A `.safetensors` file is three parts laid end to end:

    [ 8 bytes ][ N bytes                                ][ tensor data ...       ]
      N as a    JSON header, e.g.                         raw little-endian bytes,
      little-   {"__metadata__": {"format": "pt"},        tensors back to back
      endian    "wte.weight": {"dtype": "F32",
      uint64     "shape": [50257, 1600],
                 "data_offsets": [BEGIN, END]}, ...}

`data_offsets` are relative to the start of the data section (byte 8 + N). So with
two small Range requests (8 bytes, then N bytes) we know exactly where every tensor
lives, and we can fetch any one of them alone. There is no compression and no
pickle: the bytes of a tensor are just its values in row-major order.

What the conversion does
------------------------
1. Names: HF's GPT-2 file names tensors "h.0.attn.c_attn.weight". Our model nests
   them under `transformer.` exactly like HF's GPT2LMHeadModel, so we just add that
   prefix ("transformer.h.0.attn.c_attn.weight").
2. Layout: OpenAI's original TensorFlow code computed projections as `x @ W + b` with
   W stored as [in, out]. HF kept that as a `Conv1D` module. PyTorch's `nn.Linear`
   stores W as [out, in] and computes `x @ W.T + b`. Same maths, transposed storage,
   so the four projection weights (c_attn, attn.c_proj, c_fc, mlp.c_proj) are
   transposed once here and never again.
3. Skipped tensors: old HF checkpoints saved the causal mask as a buffer,
   `h.{i}.attn.bias` = tril(ones) of shape [1, 1, 1024, 1024] (4 MB of float32 per
   layer, 201 MB in XL), and sometimes `h.{i}.attn.masked_bias` (the scalar -1e4). They
   are not learned. Our attention uses `scaled_dot_product_attention(is_causal=True)`,
   so we skip them. Careful: `h.{i}.attn.c_attn.bias` (the real QKV bias) *also* ends in
   the letters "attn.bias". We match on the dot boundary (".attn" + ".bias") so it is
   kept. There is no `lm_head.weight` in the file: the output projection is tied to
   (is the same tensor as) the token embedding `wte`.
4. dtype: float32 -> float16 (or bfloat16, or kept as float32), chunk by chunk.

Memory and disk
---------------
Tensors that need no transpose (wte alone is 321 MB of float32) are streamed in chunks
of `chunk_bytes`: fetch a chunk, convert it, write it at its offset in the output.
Tensors that need a transpose are fetched whole (at most 41 MB in XL), because a
transpose needs the full matrix. Peak RAM is about one chunk or one such tensor. The
only file on disk is the output itself, written as `<out>.partial` and renamed when it
has been verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import torch
from safetensors import safe_open
from torch import Tensor, nn

from .config import HF_REPOS, MODEL_PRESETS, GPTConfig, get_model_config
from .device import dtype_from_str

HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/model.safetensors"

FORMAT = "gpt2lora-v1"  # our file's metadata["format"]; HF files say "pt"

# Retry policy for every HTTP request. Tests set BACKOFF_SECONDS to 0.
MAX_ATTEMPTS = 5
BACKOFF_SECONDS = 1.0  # waits 1, 2, 4, 8 s between the 5 attempts
TIMEOUT = (10, 60)  # (connect, read) seconds
PROGRESS_INTERVAL = 2.0  # seconds between progress lines

# safetensors dtype codes <-> torch dtypes, for the dtypes this project uses.
_ST_TO_TORCH: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}
_TORCH_TO_ST = {v: k for k, v in _ST_TO_TORCH.items()}
_SHORT_DTYPE = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}

# A real GPT-2 header is ~58 KB. Anything enormous means the server did not send us a
# safetensors file at all (an HTML error page decodes to a nonsense length).
_MAX_HEADER_BYTES = 100 * 2**20


class DownloadError(RuntimeError):
    """The server did something we cannot (or should not) work around."""


# ---------------------------------------------------------------------------
# Name and layout mapping (HF GPT-2 -> our model)
# ---------------------------------------------------------------------------

# Every learned tensor in GPT-2, in HF naming without the "transformer." prefix.
_PARAM_RE = re.compile(
    r"(wte|wpe)\.weight"
    r"|ln_f\.(weight|bias)"
    r"|h\.\d+\.(ln_1|ln_2|attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.(weight|bias)"
)

# The weights HF stores as Conv1D [in, out]; nn.Linear wants [out, in].
_CONV1D_WEIGHTS = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def _is_mask_buffer(name: str) -> bool:
    # Compare whole dotted components: "h.0.attn.bias" is a mask, but
    # "h.0.attn.c_attn.bias" is the QKV bias and its last two parts are ["c_attn", "bias"].
    return name.split(".")[-2:] in (["attn", "bias"], ["attn", "masked_bias"])


def convert_hf_name(name: str) -> str | None:
    """Map an HF GPT-2 tensor name to ours, or None for tensors we skip.

    "h.0.attn.c_attn.weight" -> "transformer.h.0.attn.c_attn.weight". Names that already
    start with "transformer." (GPT2LMHeadModel state dicts) are accepted too. The causal
    mask buffers and `lm_head.weight` (tied to wte) map to None. Anything else raises,
    because it means the file is not a GPT-2 checkpoint we understand.
    """
    short = name.removeprefix("transformer.")
    if short == "lm_head.weight" or _is_mask_buffer(short):
        return None
    if _PARAM_RE.fullmatch(short):
        return "transformer." + short
    raise ValueError(f"unexpected tensor {name!r}: not part of GPT-2")


def needs_transpose(name: str) -> bool:
    """True for the four projection weights HF stores as Conv1D [in, out] (either naming)."""
    return name.endswith(_CONV1D_WEIGHTS)


def convert_hf_tensor(name: str, tensor: Tensor) -> tuple[str, Tensor] | None:
    """(our name, tensor in nn.Linear layout), or None for skipped tensors. dtype is kept."""
    ours = convert_hf_name(name)
    if ours is None:
        return None
    if needs_transpose(name):
        tensor = tensor.t().contiguous()
    return ours, tensor


def expected_shapes(config: GPTConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor a converted file must contain (our names and layout), in model order.

    `lm_head.weight` is absent: it is the same tensor as `transformer.wte.weight`.
    """
    C, V = config.n_embd, config.vocab_size
    shapes: dict[str, tuple[int, ...]] = {
        "transformer.wte.weight": (V, C),
        "transformer.wpe.weight": (config.block_size, C),
    }
    for i in range(config.n_layer):
        p = f"transformer.h.{i}."
        shapes[p + "ln_1.weight"] = (C,)
        shapes[p + "ln_1.bias"] = (C,)
        shapes[p + "attn.c_attn.weight"] = (3 * C, C)  # [out, in]: q, k, v stacked
        shapes[p + "attn.c_attn.bias"] = (3 * C,)
        shapes[p + "attn.c_proj.weight"] = (C, C)
        shapes[p + "attn.c_proj.bias"] = (C,)
        shapes[p + "ln_2.weight"] = (C,)
        shapes[p + "ln_2.bias"] = (C,)
        shapes[p + "mlp.c_fc.weight"] = (4 * C, C)
        shapes[p + "mlp.c_fc.bias"] = (4 * C,)
        shapes[p + "mlp.c_proj.weight"] = (C, 4 * C)
        shapes[p + "mlp.c_proj.bias"] = (C,)
    shapes["transformer.ln_f.weight"] = (C,)
    shapes["transformer.ln_f.bias"] = (C,)
    return shapes


def default_weights_path(model_name: str, dtype: str = "float16") -> Path:
    """weights/<model>-fp16.safetensors (or -bf16 / -fp32), relative to the working dir."""
    if dtype not in _SHORT_DTYPE:
        raise ValueError(f"unknown dtype {dtype!r}; choose from {sorted(_SHORT_DTYPE)}")
    return Path("weights") / f"{model_name}-{_SHORT_DTYPE[dtype]}.safetensors"


def _hf_url(model_name: str, revision: str) -> str:
    if model_name not in HF_REPOS:
        raise ValueError(f"no published weights for {model_name!r}; pass an explicit url")
    return HF_URL.format(repo=HF_REPOS[model_name], revision=revision)


# ---------------------------------------------------------------------------
# HTTP: one Range request, with retries
# ---------------------------------------------------------------------------


class _Transient(Exception):
    """A failure worth retrying (5xx, 429, short read)."""


def _fetch_into(session: requests.Session, url: str, start: int, buf: memoryview) -> None:
    """Fill `buf` with bytes [start, start + len(buf)) of the file at `url`.

    Every attempt requests the original URL. The Hub answers with a 302 to a signed CDN
    URL that expires, so we let requests follow the redirect afresh each time instead
    of remembering where it pointed.
    """
    end = start + len(buf) - 1  # Range is inclusive at both ends
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            # stream=True: look at the status line before any body is read. If the server
            # ignores Range and answers 200, the body is the *whole* file (6.4 GB).
            with session.get(url, headers={"Range": f"bytes={start}-{end}"},
                             stream=True, timeout=TIMEOUT) as r:
                if r.status_code == 200:
                    raise DownloadError(
                        f"server ignored the Range request (200 instead of 206) for {url}; "
                        "refusing to download the whole file")
                if r.status_code == 429 or r.status_code >= 500:
                    raise _Transient(f"HTTP {r.status_code}")
                if r.status_code != 206:
                    r.raise_for_status()  # 4xx: wrong URL, gated repo, ... not retryable
                    raise DownloadError(f"unexpected HTTP {r.status_code} from {url}")
                content_range = r.headers.get("Content-Range", "")
                if content_range and not content_range.startswith(f"bytes {start}-{end}/"):
                    raise DownloadError(f"asked for bytes {start}-{end}, got {content_range!r}")
                pos = 0
                for piece in r.iter_content(chunk_size=2**20):
                    if pos + len(piece) > len(buf):
                        raise DownloadError(f"server sent more than the {len(buf)} bytes asked for")
                    buf[pos:pos + len(piece)] = piece
                    pos += len(piece)
                if pos != len(buf):
                    raise _Transient(f"short read: {pos} of {len(buf)} bytes")
                return
        except (_Transient, requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            if attempt == MAX_ATTEMPTS:
                raise DownloadError(f"bytes {start}-{end} of {url}: {e} (gave up after "
                                    f"{MAX_ATTEMPTS} attempts)") from e
            wait = BACKOFF_SECONDS * 2 ** (attempt - 1)
            print(f"  retrying in {wait:.0f}s after: {e}", file=sys.stderr)
            time.sleep(wait)


def _fetch(session: requests.Session, url: str, start: int, length: int) -> bytearray:
    buf = bytearray(length)
    _fetch_into(session, url, start, memoryview(buf))
    return buf


def _read_header(session: requests.Session, url: str) -> tuple[dict[str, Any], int, bytes]:
    """(parsed header incl. __metadata__, offset of the data section, raw header bytes)."""
    (n,) = struct.unpack("<Q", _fetch(session, url, 0, 8))  # little-endian uint64
    if not 2 <= n <= _MAX_HEADER_BYTES:
        raise DownloadError(f"{url} does not look like a safetensors file (header length {n})")
    raw = bytes(_fetch(session, url, 8, n))
    if not raw.startswith(b"{"):
        raise DownloadError(f"{url} does not look like a safetensors file")
    return json.loads(raw), 8 + n, raw


def read_remote_header(url: str, session: requests.Session | None = None) -> tuple[dict, int]:
    """Read a remote safetensors header with two small Range requests.

    Returns (tensor index without "__metadata__", byte offset where tensor data starts).
    Index entries look like {"dtype": "F32", "shape": [...], "data_offsets": [b, e]}.
    """
    own = session is None
    session = session or requests.Session()
    try:
        header, data_start, _ = _read_header(session, url)
    finally:
        if own:
            session.close()
    header.pop("__metadata__", None)
    return header, data_start


# ---------------------------------------------------------------------------
# Planning: where each tensor comes from and where it goes
# ---------------------------------------------------------------------------


@dataclass
class _Tensor:
    name: str  # our name
    src_dtype: torch.dtype
    src_shape: tuple[int, ...]  # HF layout
    src_start: int  # absolute byte offset in the source file
    src_nbytes: int
    out_start: int  # absolute byte offset in the output file
    transpose: bool


@dataclass
class _Plan:
    url: str
    tensors: list[_Tensor]  # in source order, so reads walk the file front to back
    out_prefix: bytes  # 8-byte length + padded JSON header of the output file
    out_size: int  # total bytes of the output file
    download_bytes: int  # header + tensors we need; mask buffers excluded
    skipped: list[tuple[str, int]]  # (source name, bytes) of tensors we do not fetch
    fingerprint: str  # changes if the source header or our output layout changes


def _make_plan(session: requests.Session, url: str, model_name: str, dtype: str,
               revision: str) -> _Plan:
    """Read the source header and work out the whole output file before fetching data.

    Every name, shape and dtype is checked here, so a wrong --model fails in a second
    instead of after gigabytes.
    """
    out_dtype = dtype_from_str(dtype)
    out_elem = out_dtype.itemsize
    expected = expected_shapes(get_model_config(model_name))
    header, data_start, raw_header = _read_header(session, url)
    header.pop("__metadata__", None)

    sources: dict[str, tuple[str, dict]] = {}  # our name -> (source name, index entry)
    skipped: list[tuple[str, int]] = []
    for src_name, info in header.items():
        begin, end = info["data_offsets"]
        ours = convert_hf_name(src_name)
        if ours is None:
            skipped.append((src_name, end - begin))
            continue
        if ours not in expected:
            raise ValueError(f"source tensor {src_name!r} does not fit model {model_name!r} "
                             "(wrong --model?)")
        if info["dtype"] not in _ST_TO_TORCH:
            raise ValueError(f"{src_name}: unsupported dtype {info['dtype']}")
        shape = tuple(info["shape"])
        ours_shape = shape[::-1] if needs_transpose(src_name) else shape
        if ours_shape != expected[ours]:
            raise ValueError(f"{src_name}: shape {list(shape)} does not fit {model_name} "
                             f"(expected {list(expected[ours])} after conversion)")
        sources[ours] = (src_name, info)
    missing = [n for n in expected if n not in sources]
    if missing:
        raise ValueError(f"source file lacks {len(missing)} tensors of {model_name}, "
                         f"e.g. {missing[:3]}")

    # Output header: our names in model order, packed back to back. safetensors wants
    # the data section to cover exactly the listed tensors, with no gaps.
    out_header: dict[str, Any] = {"__metadata__": {
        "format": FORMAT, "model_name": model_name, "dtype": dtype,
        "source_url": url, "revision": revision,
    }}
    offset = 0
    for name, shape in expected.items():
        nbytes = math.prod(shape) * out_elem
        out_header[name] = {"dtype": _TORCH_TO_ST[out_dtype], "shape": list(shape),
                            "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    out_json = json.dumps(out_header, separators=(",", ":")).encode()
    # Pad with spaces (valid JSON whitespace) so the data starts on an 8-byte boundary,
    # which lets readers memory-map tensors with aligned addresses. safetensors does this too.
    out_json += b" " * (-len(out_json) % 8)
    out_prefix = struct.pack("<Q", len(out_json)) + out_json

    tensors = []
    for name, (src_name, info) in sources.items():
        begin, end = info["data_offsets"]
        tensors.append(_Tensor(
            name=name, src_dtype=_ST_TO_TORCH[info["dtype"]], src_shape=tuple(info["shape"]),
            src_start=data_start + begin, src_nbytes=end - begin,
            out_start=len(out_prefix) + out_header[name]["data_offsets"][0],
            transpose=needs_transpose(src_name)))
    tensors.sort(key=lambda t: t.src_start)

    return _Plan(
        url=url, tensors=tensors, out_prefix=out_prefix, out_size=len(out_prefix) + offset,
        download_bytes=data_start + sum(t.src_nbytes for t in tensors), skipped=skipped,
        fingerprint=hashlib.sha256(raw_header + b"\0" + out_prefix).hexdigest())


# ---------------------------------------------------------------------------
# Download + convert
# ---------------------------------------------------------------------------


def _as_bytes(t: Tensor):
    """The raw bytes of a tensor, without copying (numpy has no bfloat16, but uint8 works)."""
    return t.contiguous().reshape(-1).view(torch.uint8).numpy()


def _copy_tensor(session: requests.Session, url: str, t: _Tensor, f, out_dtype: torch.dtype,
                 chunk_bytes: int, on_bytes) -> None:
    """Fetch one tensor, convert it, and write it at its place in the output file."""
    src_elem = t.src_dtype.itemsize
    # Chunk boundaries fall on whole elements, so every chunk decodes on its own.
    step = max(1, chunk_bytes // src_elem) * src_elem

    def check(x: Tensor) -> Tensor:
        if not torch.isfinite(x).all():  # e.g. a value beyond float16's max of 65504
            raise ValueError(f"{t.name}: non-finite values after converting to {out_dtype}")
        return x

    if t.transpose:
        # A transpose needs the whole matrix: gather it, then transpose and convert.
        buf = bytearray(t.src_nbytes)
        view = memoryview(buf)
        for off in range(0, t.src_nbytes, step):
            n = min(step, t.src_nbytes - off)
            _fetch_into(session, url, t.src_start + off, view[off:off + n])
            on_bytes(n)
        w = torch.frombuffer(buf, dtype=t.src_dtype).view(t.src_shape)
        out = check(w.to(out_dtype).t().contiguous())  # [in, out] -> [out, in]
        f.seek(t.out_start)
        f.write(_as_bytes(out))
        return

    # No transpose: stream. Element k of the source is element k of the output, so a
    # chunk at source byte `off` lands at output byte off / src_elem * out_elem.
    buf = bytearray(min(step, t.src_nbytes))
    view = memoryview(buf)
    for off in range(0, t.src_nbytes, step):
        n = min(step, t.src_nbytes - off)
        _fetch_into(session, url, t.src_start + off, view[:n])
        on_bytes(n)
        x = torch.frombuffer(buf, dtype=t.src_dtype, count=n // src_elem)
        f.seek(t.out_start + off // src_elem * out_dtype.itemsize)
        f.write(_as_bytes(check(x.to(out_dtype))))


class _Progress:
    """Prints bytes done/total, speed and ETA at most every PROGRESS_INTERVAL seconds."""

    def __init__(self, total: int, done: int, enabled: bool):
        self.total, self.done, self.enabled = total, done, enabled
        self.start_done = done
        self.t0 = self.last = time.time()

    def __call__(self, n: int) -> None:
        self.done += n
        now = time.time()
        if self.enabled and now - self.last >= PROGRESS_INTERVAL:
            self.last = now
            print(self.line(now), flush=True)

    def line(self, now: float) -> str:
        rate = (self.done - self.start_done) / max(now - self.t0, 1e-9)
        eta = (self.total - self.done) / rate if rate > 0 else float("inf")
        eta_s = f"{int(eta // 60)}m{int(eta % 60):02d}s" if math.isfinite(eta) else "?"
        pct = 100 * self.done / max(self.total, 1)
        return (f"  {_fmt_bytes(self.done)} / {_fmt_bytes(self.total)} ({pct:.1f}%)  "
                f"{rate / 1e6:.1f} MB/s  ETA {eta_s}")


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1000
    return f"{n:.2f} GB"


def _load_progress(path: Path, fingerprint: str) -> set[str] | None:
    """Finished tensor names from an earlier run, or None if unusable / for another source."""
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if state.get("fingerprint") != fingerprint:
        return None
    return set(state.get("done", []))


def _save_progress(path: Path, fingerprint: str, done: set[str]) -> None:
    # Write-then-rename, so a crash mid-write never leaves a half-written progress file.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"fingerprint": fingerprint, "done": sorted(done)}))
    os.replace(tmp, path)


def _verify(path: Path, model_name: str, dtype: str) -> None:
    """Open a converted file and check its metadata, names, shapes and dtype (no data read)."""
    expected = expected_shapes(get_model_config(model_name))
    code = _TORCH_TO_ST[dtype_from_str(dtype)]
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: not a gpt2lora file (metadata {meta})")
        if meta.get("model_name") != model_name or meta.get("dtype") != dtype:
            raise ValueError(f"{path} holds {meta.get('model_name')} in {meta.get('dtype')}, "
                             f"not {model_name} in {dtype}")
        names = set(f.keys())
        if names != set(expected):
            raise ValueError(f"{path}: missing {sorted(set(expected) - names)[:3]}, "
                             f"unexpected {sorted(names - set(expected))[:3]}")
        for name, shape in expected.items():
            s = f.get_slice(name)
            if tuple(s.get_shape()) != shape or s.get_dtype() != code:
                raise ValueError(f"{path}: {name} is {s.get_dtype()} {s.get_shape()}, "
                                 f"expected {code} {list(shape)}")


def download_and_convert(model_name: str = "gpt2-xl", out_path: str | Path | None = None,
                         dtype: str = "float16", revision: str = "main",
                         url: str | None = None, chunk_bytes: int = 64 * 2**20,
                         session: requests.Session | None = None,
                         progress: bool = True) -> Path:
    """Stream each needed tensor with HTTP Range requests, convert name/layout/dtype, and
    write a safetensors file in OUR naming and nn.Linear layout. Peak memory is about one
    tensor; peak disk is the output file only. Resumable: writes `<out>.partial` plus
    `<out>.progress.json` (completed tensor names); rerunning skips finished tensors.
    Retries each request with backoff; always requests the original resolve URL (CDN
    links are signed and expire). Verifies names/shapes at the end, then renames to
    `out_path`. File metadata: format="gpt2lora-v1", model_name, dtype, source url,
    revision.

    If `out_path` already exists it is verified and returned without any network access.
    """
    out_dtype = dtype_from_str(dtype)
    url = url or _hf_url(model_name, revision)
    out_path = Path(out_path) if out_path is not None else default_weights_path(model_name, dtype)
    say = print if progress else (lambda *a, **k: None)

    if out_path.exists():
        _verify(out_path, model_name, dtype)
        say(f"{out_path} already exists and checks out; nothing to do")
        return out_path

    partial = out_path.with_name(out_path.name + ".partial")
    progress_file = out_path.with_name(out_path.name + ".progress.json")
    own = session is None
    session = session or requests.Session()
    try:
        plan = _make_plan(session, url, model_name, dtype, revision)

        done = None
        if partial.exists() and partial.stat().st_size == plan.out_size:
            done = _load_progress(progress_file, plan.fingerprint)
            if done is None and progress_file.exists():
                say("source file or settings changed since the last attempt; starting over")
        if done is None:
            # Fresh start: write the header, then set the file to its final size. On APFS
            # (and most filesystems) truncate() makes a sparse file, so disk blocks are only
            # used as tensors are written; hence main() checks free space up front.
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(partial, "wb") as f:
                f.write(plan.out_prefix)
                f.truncate(plan.out_size)
            done = set()
            _save_progress(progress_file, plan.fingerprint, done)
        elif done:
            say(f"resuming: {len(done)} of {len(plan.tensors)} tensors already done")

        todo = [t for t in plan.tensors if t.name not in done]
        already = plan.download_bytes - sum(t.src_nbytes for t in todo)
        meter = _Progress(plan.download_bytes, already, enabled=progress)
        with open(partial, "r+b") as f:
            for t in todo:
                _copy_tensor(session, url, t, f, out_dtype, chunk_bytes, meter)
                # Make sure the bytes are on disk *before* we claim the tensor is done.
                f.flush()
                os.fsync(f.fileno())
                done.add(t.name)
                _save_progress(progress_file, plan.fingerprint, done)
    finally:
        if own:
            session.close()

    if progress:
        print(meter.line(time.time()), flush=True)
    _verify(partial, model_name, dtype)
    os.replace(partial, out_path)  # atomic: out_path is either absent or complete
    progress_file.unlink(missing_ok=True)
    say(f"wrote {out_path} ({_fmt_bytes(plan.out_size)})")
    return out_path


# ---------------------------------------------------------------------------
# Loading into a model
# ---------------------------------------------------------------------------


def _model_params(model: nn.Module) -> dict[str, nn.Parameter]:
    """Parameters to fill, by name, excluding lm_head (it is wte under another name)."""
    params = dict(model.named_parameters(remove_duplicate=False))
    lora = [n for n in params if ".base." in n or "lora_A" in n or "lora_B" in n]
    if lora:
        raise RuntimeError(f"model already has LoRA applied ({lora[0]}); call load_weights "
                           "before apply_lora")
    params.pop("lm_head.weight", None)
    return params


def _check_names(params: dict[str, Any], names: set[str], what: str) -> None:
    missing = sorted(set(params) - names)
    unexpected = sorted(names - set(params))
    if missing or unexpected:
        raise ValueError(f"{what} does not match the model: {len(missing)} missing "
                       f"(e.g. {missing[:3]}), {len(unexpected)} unexpected "
                       f"(e.g. {unexpected[:3]})")


@torch.no_grad()
def _copy_param(p: nn.Parameter, name: str, t: Tensor) -> None:
    if t.shape != p.shape:
        raise ValueError(f"{name}: file has shape {list(t.shape)}, model has {list(p.shape)}")
    # copy_ casts to the parameter's dtype and moves to its device; writing into the
    # existing parameter keeps it the same object, so ties and optimizers stay valid.
    p.copy_(t)


def _retie(model: nn.Module) -> None:
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    elif hasattr(model, "lm_head") and hasattr(model, "transformer"):
        model.lm_head.weight = model.transformer.wte.weight
    if hasattr(model, "lm_head") and hasattr(model, "transformer"):
        if model.lm_head.weight is not model.transformer.wte.weight:
            raise RuntimeError("lm_head.weight is not tied to transformer.wte.weight")


def load_weights(model: nn.Module, path: str | Path, strict: bool = True) -> None:
    """Load a download_and_convert file into an existing (un-LoRA'd) model.

    One tensor at a time: safe_open reads only the tensor asked for, so peak extra memory
    is one CPU tensor (wte, 160 MB in XL fp16), never the whole 3.1 GB file. Each tensor
    is cast to its parameter's dtype and copied to its device. Strict: every expected
    name present with the right shape, nothing extra. lm_head stays tied to wte.
    """
    params = _model_params(model)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        names = set(f.keys())
        if strict:
            fmt = (f.metadata() or {}).get("format")
            hint = "" if fmt == FORMAT else (
                f" (file format is {fmt!r}, not {FORMAT!r}: convert HF files with "
                "gpt2lora-download)")
            _check_names(params, names, f"{path}{hint}")
        for name in names:
            if name in params:
                _copy_param(params[name], name, f.get_tensor(name))
    _retie(model)


def load_hf_state_dict(model: nn.Module, state_dict: dict[str, Tensor]) -> None:
    """Like load_weights, from an in-memory HF-format state dict (e.g. transformers'
    GPT2LMHeadModel.state_dict()). Names are mapped and Conv1D weights transposed."""
    params = _model_params(model)
    converted = {}
    for name, tensor in state_dict.items():
        item = convert_hf_tensor(name, tensor)
        if item is not None:
            converted[item[0]] = item[1]
    _check_names(params, set(converted), "state dict")
    for name, t in converted.items():
        _copy_param(params[name], name, t)
    _retie(model)


# ---------------------------------------------------------------------------
# CLI: gpt2lora-download
# ---------------------------------------------------------------------------


def _allocated_bytes(path: Path) -> int:
    """Disk space a (possibly sparse) file really uses: st_blocks counts 512-byte blocks."""
    try:
        return path.stat().st_blocks * 512
    except OSError:
        return 0


def _existing_dir(path: Path) -> Path:
    p = path.resolve().parent
    while not p.exists():
        p = p.parent
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="gpt2lora-download",
        description="Stream OpenAI's GPT-2 weights from the Hugging Face Hub and convert them "
                    "to this project's format (our names, nn.Linear layout, chosen dtype).")
    ap.add_argument("--model", default="gpt2-xl", choices=sorted(MODEL_PRESETS))
    ap.add_argument("--out", type=Path, default=None,
                    help="output file (default: weights/<model>-fp16.safetensors)")
    ap.add_argument("--dtype", default="float16", choices=sorted(_SHORT_DTYPE))
    ap.add_argument("--revision", default="main", help="Hub branch, tag or commit")
    ap.add_argument("--url", default=None,
                    help="read model.safetensors from this URL instead of the Hub (a mirror)")
    ap.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--force", action="store_true", help="skip the free disk space check")
    args = ap.parse_args(argv)

    out = args.out or default_weights_path(args.model, args.dtype)
    if out.exists():
        print(f"{out} already exists; delete it to download again")
        return
    try:
        url = args.url or _hf_url(args.model, args.revision)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None

    with requests.Session() as session:
        try:
            plan = _make_plan(session, url, args.model, args.dtype, args.revision)
        except (ValueError, DownloadError, requests.RequestException) as e:
            raise SystemExit(f"error: {e}") from None
        partial = out.with_name(out.name + ".partial")
        already = _allocated_bytes(partial)
        free = shutil.disk_usage(_existing_dir(out)).free
        skipped = sum(n for _, n in plan.skipped)
        print(f"model        {args.model} -> {args.dtype}")
        print(f"source       {url}")
        print(f"download     {_fmt_bytes(plan.download_bytes)} ({len(plan.tensors)} tensors; "
              f"skipping {len(plan.skipped)} mask buffers, {_fmt_bytes(skipped)})")
        print(f"output       {_fmt_bytes(plan.out_size)} -> {out}")
        if already:
            print(f"resume       {partial} exists ({_fmt_bytes(already)} on disk)")
        print(f"free disk    {_fmt_bytes(free)}")

        needed = plan.out_size - already + 2**30  # keep 1 GiB spare
        if free < needed and not args.force:
            raise SystemExit(f"error: need {_fmt_bytes(needed)} free (output + 1 GiB spare), "
                             f"have {_fmt_bytes(free)}; free some space or pass --force")
        if not args.yes:
            try:
                answer = input("Download and convert? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("aborted")
                return
        try:
            download_and_convert(args.model, out, dtype=args.dtype, revision=args.revision,
                                 url=url, session=session, progress=True)
        except KeyboardInterrupt:
            raise SystemExit("\ninterrupted; run the same command again to resume") from None


if __name__ == "__main__":
    main()
