"""Tests for weights.py.

Nothing here touches the internet. A fake Hugging Face GPT-2 file (tiny shape, HF
naming, Conv1D layout, float32, with the causal-mask buffers) is served by a local
HTTP server on 127.0.0.1 that behaves like huggingface.co + its CDN: the "resolve"
URL answers 302 to the file URL, and the file URL honours Range requests with 206.
The server can also inject 500s, short reads, or ignore Range (answer 200).
"""

from __future__ import annotations

import http.server
import json
import re
import struct
import threading
import types
from pathlib import Path

import pytest
import requests
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from gpt2lora import weights
from gpt2lora.config import get_model_config
from gpt2lora.weights import (
    DownloadError,
    convert_hf_name,
    convert_hf_tensor,
    default_weights_path,
    download_and_convert,
    expected_shapes,
    load_hf_state_dict,
    load_weights,
    needs_transpose,
    read_remote_header,
)

TINY = get_model_config("tiny")  # 2 layers, 64 wide, 128 context, vocab 50257
CHUNK = 2**20  # 1 MiB chunks: wte (50257 x 64 x 4 B = 12.9 MB) streams in 13 pieces


# ---------------------------------------------------------------------------
# Fixtures: a fake HF file, its converted twin, and a local "Hub"
# ---------------------------------------------------------------------------


def make_hf_state_dict(cfg, seed: int = 0) -> dict[str, torch.Tensor]:
    """What OpenAI's GPT-2 looks like on the Hub: no "transformer." prefix, Conv1D
    weights stored [in, out], causal-mask buffers, no lm_head."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g) * 0.1

    C, T = cfg.n_embd, cfg.block_size
    sd = {"wte.weight": rnd(cfg.vocab_size, C), "wpe.weight": rnd(T, C)}
    for i in range(cfg.n_layer):
        p = f"h.{i}."
        sd[p + "ln_1.weight"], sd[p + "ln_1.bias"] = 1 + rnd(C), rnd(C)
        sd[p + "attn.bias"] = torch.tril(torch.ones(T, T)).view(1, 1, T, T)  # mask buffer
        sd[p + "attn.c_attn.weight"], sd[p + "attn.c_attn.bias"] = rnd(C, 3 * C), rnd(3 * C)
        sd[p + "attn.c_proj.weight"], sd[p + "attn.c_proj.bias"] = rnd(C, C), rnd(C)
        sd[p + "ln_2.weight"], sd[p + "ln_2.bias"] = 1 + rnd(C), rnd(C)
        sd[p + "mlp.c_fc.weight"], sd[p + "mlp.c_fc.bias"] = rnd(C, 4 * C), rnd(4 * C)
        sd[p + "mlp.c_proj.weight"], sd[p + "mlp.c_proj.bias"] = rnd(4 * C, C), rnd(C)
    sd["h.0.attn.masked_bias"] = torch.tensor(-1e4)  # some older files have this too
    sd["ln_f.weight"], sd["ln_f.bias"] = 1 + rnd(C), rnd(C)
    return sd


def ours(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Reference conversion of an HF state dict: our names and nn.Linear layout."""
    out = {}
    for name, t in sd.items():
        item = convert_hf_tensor(name, t)
        if item is not None:
            out[item[0]] = item[1]
    return out


def local_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


@pytest.fixture(scope="module")
def hf_source(tmp_path_factory) -> tuple[Path, dict[str, torch.Tensor]]:
    sd = make_hf_state_dict(TINY)
    path = tmp_path_factory.mktemp("hub") / "model.safetensors"
    save_file(sd, str(path), metadata={"format": "pt"})
    return path, sd


@pytest.fixture(scope="module")
def converted_file(tmp_path_factory, hf_source) -> Path:
    """A file in our format (float32), as download_and_convert would write it."""
    path = tmp_path_factory.mktemp("ours") / "tiny-fp32.safetensors"
    save_file(ours(hf_source[1]), str(path),
              metadata={"format": "gpt2lora-v1", "model_name": "tiny", "dtype": "float32"})
    return path


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(weights, "BACKOFF_SECONDS", 0.0)


RESOLVE_PATH = "/openai-community/tiny/resolve/main/model.safetensors"
FILE_PATH = "/cdn/model.safetensors"


class FakeHub:
    """huggingface.co + CDN on 127.0.0.1.

    `url` is the "resolve" URL (302 -> `direct_url`). Knobs: `fail_next` (answer that
    many file requests with 500), `short_next` (send that many truncated bodies),
    `ignore_range` (answer 200 + the whole file). `hits` logs (path, Range, status).
    """

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)
        self.fail_next = 0
        self.short_next = 0
        self.ignore_range = False
        self.hits: list[tuple[str, str | None, int]] = []
        self.bytes_sent = 0
        self.lock = threading.Lock()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.url = self.base + RESOLVE_PATH
        self.direct_url = self.base + FILE_PATH

    def reset_log(self) -> None:
        with self.lock:
            self.hits.clear()
            self.bytes_sent = 0

    def file_hits(self) -> list[tuple[str, str | None, int]]:
        return [h for h in self.hits if h[0] == FILE_PATH]

    def ranges(self) -> list[tuple[int, int]]:
        """Byte ranges [a, b] served with 206."""
        out = []
        for _, rng, status in self.file_hits():
            if status == 206:
                a, b = re.fullmatch(r"bytes=(\d+)-(\d+)", rng).groups()
                out.append((int(a), int(b)))
        return out

    def _handler(hub):  # noqa: N805  (hub is the FakeHub; self is the request handler)
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # keep-alive, like real servers

            def log_message(self, *args):
                pass

            def _empty(self, status, **headers):
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                rng = self.headers.get("Range")
                if self.path == RESOLVE_PATH:
                    with hub.lock:
                        hub.hits.append((self.path, rng, 302))
                    return self._empty(302, Location=hub.direct_url)
                if self.path != FILE_PATH:
                    return self._empty(404)
                size = hub.file_path.stat().st_size
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng or "")
                with hub.lock:
                    fail = hub.fail_next > 0
                    hub.fail_next -= fail
                    short = not fail and hub.short_next > 0
                    hub.short_next -= short
                    if fail:
                        status = 500
                    elif m and not hub.ignore_range:
                        status = 206
                    else:
                        status = 200
                    hub.hits.append((self.path, rng, status))
                if status == 500:
                    return self._empty(500)
                a, b = (int(m[1]), min(int(m[2]), size - 1)) if status == 206 else (0, size - 1)
                self.send_response(status)
                self.send_header("Content-Length", str(b - a + 1))
                self.send_header("Accept-Ranges", "bytes")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
                self.end_headers()
                remaining = b - a + 1
                if short:
                    remaining //= 2  # promise the full length, send half, hang up
                    self.close_connection = True
                try:
                    with open(hub.file_path, "rb") as f:
                        f.seek(a)
                        while remaining > 0:
                            piece = f.read(min(remaining, 2**16))
                            self.wfile.write(piece)
                            remaining -= len(piece)
                            with hub.lock:
                                hub.bytes_sent += len(piece)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

        return Handler

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def hub(hf_source):
    server = FakeHub(hf_source[0])
    yield server
    server.stop()


def needed_bytes(path: Path) -> int:
    """Header plus every tensor that is not a mask buffer: what a download should fetch."""
    header, data_start = local_header(path)
    return data_start + sum(e - b for name, info in header.items()
                            for b, e in [info["data_offsets"]] if convert_hf_name(name))


# ---------------------------------------------------------------------------
# Name and layout mapping
# ---------------------------------------------------------------------------


def test_convert_hf_name():
    assert convert_hf_name("wte.weight") == "transformer.wte.weight"
    assert convert_hf_name("h.11.attn.c_attn.weight") == "transformer.h.11.attn.c_attn.weight"
    assert convert_hf_name("h.0.mlp.c_proj.bias") == "transformer.h.0.mlp.c_proj.bias"
    assert convert_hf_name("ln_f.bias") == "transformer.ln_f.bias"
    # GPT2LMHeadModel state dicts already carry the prefix
    assert convert_hf_name("transformer.h.0.ln_2.weight") == "transformer.h.0.ln_2.weight"
    # skipped: causal masks and the tied lm_head
    for skip in ["h.3.attn.bias", "h.3.attn.masked_bias", "transformer.h.0.attn.bias",
                 "lm_head.weight"]:
        assert convert_hf_name(skip) is None


def test_qkv_bias_is_not_mistaken_for_a_mask():
    # "h.0.attn.c_attn.bias" ends with the letters "attn.bias" too; it is the real QKV bias.
    assert convert_hf_name("h.0.attn.c_attn.bias") == "transformer.h.0.attn.c_attn.bias"
    assert convert_hf_name("h.0.attn.bias") is None
    assert convert_hf_name("h.0.attn.masked_bias") is None


def test_unknown_names_raise():
    with pytest.raises(ValueError, match="not part of GPT-2"):
        convert_hf_name("model.layers.0.self_attn.q_proj.weight")


def test_needs_transpose():
    for name in ["h.0.attn.c_attn.weight", "h.0.attn.c_proj.weight", "h.0.mlp.c_fc.weight",
                 "transformer.h.5.mlp.c_proj.weight"]:
        assert needs_transpose(name)
    for name in ["h.0.attn.c_attn.bias", "h.0.ln_1.weight", "wte.weight", "wpe.weight",
                 "transformer.ln_f.weight"]:
        assert not needs_transpose(name)


def test_conv1d_transpose_gives_the_same_linear_map():
    # HF Conv1D computes x @ W + b with W [in, out]; nn.Linear computes x @ W.T + b with
    # W [out, in]. Transposing once on conversion makes them the same function.
    W, b, x = torch.randn(8, 24), torch.randn(24), torch.randn(3, 8)
    name, W_lin = convert_hf_tensor("h.0.attn.c_attn.weight", W)
    assert name == "transformer.h.0.attn.c_attn.weight" and W_lin.shape == (24, 8)
    assert torch.allclose(x @ W + b, F.linear(x, W_lin, b), atol=1e-6)
    assert convert_hf_tensor("h.0.attn.bias", torch.ones(1, 1, 4, 4)) is None
    _, bias = convert_hf_tensor("h.0.attn.c_attn.bias", b)
    assert torch.equal(bias, b)


def test_expected_shapes_match_the_real_gpt2_xl_file():
    shapes = expected_shapes(get_model_config("gpt2-xl"))
    assert len(shapes) == 580  # 628 tensors in the Hub file minus 48 attn.bias masks
    assert "lm_head.weight" not in shapes
    assert shapes["transformer.h.0.attn.c_attn.weight"] == (4800, 1600)
    assert shapes["transformer.h.47.mlp.c_proj.weight"] == (1600, 6400)
    n_params = sum(torch.Size(s).numel() for s in shapes.values())
    assert n_params == 1_557_611_200  # GPT-2 XL, embeddings tied
    # Measured facts of the Hub file: 6,431,829,964 bytes, header 58,564 bytes. The data
    # section is exactly our parameters plus 48 float32 masks of 1024 x 1024.
    assert 8 + 58_564 + 4 * n_params + 48 * 4 * 1024 * 1024 == 6_431_829_964


def test_default_weights_path():
    assert default_weights_path("gpt2-xl") == Path("weights/gpt2-xl-fp16.safetensors")
    assert default_weights_path("gpt2", "bfloat16") == Path("weights/gpt2-bf16.safetensors")
    assert default_weights_path("gpt2", "float32") == Path("weights/gpt2-fp32.safetensors")
    with pytest.raises(ValueError):
        default_weights_path("gpt2", "int8")


def test_hf_url_is_the_resolve_url():
    assert weights._hf_url("gpt2-xl", "main") == (
        "https://huggingface.co/openai-community/gpt2-xl/resolve/main/model.safetensors")
    with pytest.raises(ValueError, match="no published weights"):
        weights._hf_url("tiny", "main")


# ---------------------------------------------------------------------------
# Remote header + download_and_convert against the local hub
# ---------------------------------------------------------------------------


def test_read_remote_header(hub, hf_source):
    index, data_start = read_remote_header(hub.url)
    expect_index, expect_start = local_header(hf_source[0])
    assert index == expect_index and data_start == expect_start
    assert "__metadata__" not in index
    assert hub.ranges() == [(0, 7), (8, data_start - 1)]  # two small Range requests


@pytest.mark.parametrize("dtype, torch_dtype", [("float16", torch.float16),
                                                ("bfloat16", torch.bfloat16)])
def test_download_and_convert(hub, hf_source, tmp_path, dtype, torch_dtype):
    src_path, src = hf_source
    out = tmp_path / "w" / "tiny.safetensors"
    path = download_and_convert("tiny", out, dtype=dtype, url=hub.url, chunk_bytes=CHUNK,
                                progress=False)
    assert path == out and out.exists()
    assert not out.with_name(out.name + ".partial").exists()
    assert not out.with_name(out.name + ".progress.json").exists()

    ref = ours(src)
    with safe_open(str(out), framework="pt") as f:
        assert f.metadata() == {"format": "gpt2lora-v1", "model_name": "tiny", "dtype": dtype,
                                "source_url": hub.url, "revision": "main"}
        assert set(f.keys()) == set(expected_shapes(TINY))
        for name, shape in expected_shapes(TINY).items():
            t = f.get_tensor(name)
            assert t.dtype == torch_dtype and tuple(t.shape) == shape, name
            # same rounding as a plain cast: the conversion adds no error of its own
            assert torch.equal(t, ref[name].to(torch_dtype)), name
    # the output header is padded so tensor data starts on an 8-byte boundary
    assert local_header(out)[1] % 8 == 0

    # Mask buffers were never fetched: exactly header + needed tensors went over the wire.
    assert hub.bytes_sent == needed_bytes(src_path) < src_path.stat().st_size
    # wte was streamed in several chunks, none larger than chunk_bytes
    assert max(b - a + 1 for a, b in hub.ranges()) <= CHUNK
    wte_info = local_header(src_path)[0]["wte.weight"]
    wte_bytes = wte_info["data_offsets"][1] - wte_info["data_offsets"][0]
    assert len(hub.ranges()) >= wte_bytes // CHUNK
    # every request went through the resolve URL (CDN links expire, so never reuse them)
    assert hub.hits[0][0] == RESOLVE_PATH
    assert sum(h[0] == RESOLVE_PATH for h in hub.hits) == len(hub.file_hits())

    # A second call finds the finished file, verifies it, and makes no requests.
    hub.reset_log()
    assert download_and_convert("tiny", out, dtype=dtype, url=hub.url, progress=False) == out
    assert hub.hits == []


def test_progress_output(hub, tmp_path, capsys):
    download_and_convert("tiny", tmp_path / "w.safetensors", url=hub.url, chunk_bytes=CHUNK,
                         progress=True)
    text = capsys.readouterr().out
    assert "MB/s" in text and "ETA" in text and "wrote" in text


class SimulatedCrash(Exception):
    pass


class CrashingSession(requests.Session):
    """A session that dies (like a killed process) on its (n+1)-th request."""

    def __init__(self, n: int):
        super().__init__()
        self.n, self.calls = n, 0

    def get(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.n:
            raise SimulatedCrash
        return super().get(*args, **kwargs)


def crash_after_tensors(hub, out: Path, n_tensors: int) -> set[str]:
    """Run a download that dies after `n_tensors` small tensors; return what it finished."""
    session = CrashingSession(2 + n_tensors)  # 2 header requests, then 1 per small tensor
    with pytest.raises(SimulatedCrash):
        download_and_convert("tiny", out, url=hub.url, chunk_bytes=CHUNK, session=session,
                             progress=False)
    assert not out.exists()
    assert out.with_name(out.name + ".partial").exists()
    done = set(json.loads(out.with_name(out.name + ".progress.json").read_text())["done"])
    assert len(done) == n_tensors
    return done


def test_resume_skips_finished_tensors(hub, hf_source, tmp_path):
    src_path, src = hf_source
    out = tmp_path / "w.safetensors"
    done = crash_after_tensors(hub, out, n_tensors=6)

    hub.reset_log()
    download_and_convert("tiny", out, url=hub.url, chunk_bytes=CHUNK, progress=False)

    # No byte of a finished tensor was requested again.
    header, data_start = local_header(src_path)
    finished = [(data_start + b, data_start + e - 1) for name, info in header.items()
                if convert_hf_name(name) in done for b, e in [info["data_offsets"]]]
    for a, b in hub.ranges():
        for fa, fb in finished:
            assert b < fa or a > fb, "a finished tensor was fetched again"
    done_bytes = sum(fb - fa + 1 for fa, fb in finished)
    assert hub.bytes_sent == needed_bytes(src_path) - done_bytes

    ref = ours(src)
    with safe_open(str(out), framework="pt") as f:
        for name in expected_shapes(TINY):
            assert torch.equal(f.get_tensor(name), ref[name].half()), name
    assert not out.with_name(out.name + ".progress.json").exists()


def test_changed_source_restarts(hub, tmp_path):
    out = tmp_path / "w.safetensors"
    done = crash_after_tensors(hub, out, n_tensors=6)

    # The Hub file changes between attempts (new revision): new values, new header.
    new_sd = make_hf_state_dict(TINY, seed=1)
    new_path = tmp_path / "hub2" / "model.safetensors"
    new_path.parent.mkdir()
    save_file(new_sd, str(new_path), metadata={"format": "pt", "note": "v2"})
    hub.file_path = new_path

    hub.reset_log()
    download_and_convert("tiny", out, url=hub.url, chunk_bytes=CHUNK, progress=False)
    assert hub.bytes_sent == needed_bytes(new_path)  # everything fetched again
    ref = ours(new_sd)
    with safe_open(str(out), framework="pt") as f:
        for name in done | {"transformer.wte.weight"}:
            assert torch.equal(f.get_tensor(name), ref[name].half()), name


def test_retries_transient_errors(hub, hf_source, tmp_path):
    hub.fail_next = 2  # two 500s
    hub.short_next = 1  # then one truncated body
    out = download_and_convert("tiny", tmp_path / "w.safetensors", url=hub.url,
                               chunk_bytes=CHUNK, progress=False)
    statuses = [h[2] for h in hub.file_hits()]
    assert statuses[:2] == [500, 500]
    assert out.exists()
    with safe_open(str(out), framework="pt") as f:
        ref = ours(hf_source[1])
        assert torch.equal(f.get_tensor("transformer.wpe.weight"),
                           ref["transformer.wpe.weight"].half())


def test_gives_up_after_max_attempts(hub, tmp_path):
    hub.fail_next = 100
    with pytest.raises(DownloadError, match="gave up"):
        download_and_convert("tiny", tmp_path / "w.safetensors", url=hub.url, progress=False)
    assert len(hub.file_hits()) == weights.MAX_ATTEMPTS


def test_aborts_if_server_ignores_range(hub, tmp_path):
    hub.ignore_range = True
    out = tmp_path / "w.safetensors"
    with pytest.raises(DownloadError, match="200 instead of 206"):
        download_and_convert("tiny", out, url=hub.url, progress=False)
    assert len(hub.file_hits()) == 1  # no retry: retrying would not help
    assert not out.exists() and not out.with_name(out.name + ".partial").exists()


def test_wrong_model_fails_before_downloading_data(hub, tmp_path):
    with pytest.raises(ValueError, match="does not fit"):
        download_and_convert("gpt2", tmp_path / "w.safetensors", url=hub.url, progress=False)
    assert len(hub.ranges()) == 2  # header only


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_main_downloads(hub, tmp_path, capsys):
    out = tmp_path / "tiny-fp16.safetensors"
    weights.main(["--model", "tiny", "--url", hub.url, "--out", str(out), "--yes"])
    assert out.exists()
    text = capsys.readouterr().out
    assert "download" in text and "free disk" in text and str(out) in text
    assert "skipping 3 mask buffers" in text  # 2 x attn.bias + 1 x attn.masked_bias

    weights.main(["--model", "tiny", "--url", hub.url, "--out", str(out), "--yes"])
    assert "already exists" in capsys.readouterr().out


def test_main_refuses_when_disk_is_too_full(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(weights.shutil, "disk_usage",
                        lambda path: types.SimpleNamespace(total=10**12, used=10**12, free=10**6))
    out = tmp_path / "tiny-fp16.safetensors"
    args = ["--model", "tiny", "--url", hub.url, "--out", str(out), "--yes"]
    with pytest.raises(SystemExit, match="need .* free"):
        weights.main(args)
    assert not out.exists() and not out.with_name(out.name + ".partial").exists()
    assert len(hub.ranges()) == 2  # only the header was read

    weights.main(args + ["--force"])  # --force skips the check
    assert out.exists()


def test_main_asks_for_confirmation(hub, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    out = tmp_path / "tiny-fp16.safetensors"
    weights.main(["--model", "tiny", "--url", hub.url, "--out", str(out)])
    assert "aborted" in capsys.readouterr().out
    assert not out.exists() and len(hub.ranges()) == 2


# ---------------------------------------------------------------------------
# load_weights / load_hf_state_dict
# ---------------------------------------------------------------------------


class StandInGPT(nn.Module):
    """Same parameter names and layout as model.GPT (no forward pass needed here)."""

    def __init__(self, cfg):
        super().__init__()
        C = cfg.n_embd

        def block() -> nn.Module:
            b = nn.Module()
            b.ln_1, b.ln_2 = nn.LayerNorm(C), nn.LayerNorm(C)
            b.attn, b.mlp = nn.Module(), nn.Module()
            b.attn.c_attn, b.attn.c_proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
            b.mlp.c_fc, b.mlp.c_proj = nn.Linear(C, 4 * C), nn.Linear(4 * C, C)
            return b

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, C), wpe=nn.Embedding(cfg.block_size, C),
            h=nn.ModuleList([block() for _ in range(cfg.n_layer)]), ln_f=nn.LayerNorm(C)))
        self.lm_head = nn.Linear(C, cfg.vocab_size, bias=False)
        self.tie_weights()

    def tie_weights(self) -> None:
        self.lm_head.weight = self.transformer.wte.weight


def assert_loaded(model: nn.Module, ref: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    assert set(params) == set(ref)  # named_parameters lists the tied lm_head once, as wte
    for name, p in params.items():
        assert torch.equal(p, ref[name].to(p.dtype)), name
    assert model.lm_head.weight is model.transformer.wte.weight


def test_stand_in_matches_expected_shapes():
    model = StandInGPT(TINY)
    assert {n: tuple(p.shape) for n, p in model.named_parameters()} == expected_shapes(TINY)


def test_load_weights(converted_file, hf_source):
    model = StandInGPT(TINY)
    before = {n: p for n, p in model.named_parameters()}
    load_weights(model, converted_file)
    assert_loaded(model, ours(hf_source[1]))
    # parameters were filled in place, not replaced (optimizers and ties stay valid)
    assert all(p is before[n] for n, p in model.named_parameters())


def test_load_weights_casts_and_reties(converted_file, hf_source):
    model = StandInGPT(TINY).half()
    model.lm_head.weight = nn.Parameter(torch.zeros_like(model.lm_head.weight))  # untie
    load_weights(model, converted_file)  # float32 file into a float16 model
    assert model.transformer.wte.weight.dtype == torch.float16
    assert_loaded(model, ours(hf_source[1]))


def test_load_downloaded_file(hub, hf_source, tmp_path):
    out = download_and_convert("tiny", tmp_path / "w.safetensors", url=hub.url,
                               chunk_bytes=CHUNK, progress=False)
    model = StandInGPT(TINY)
    load_weights(model, out)
    ref = {n: t.half().float() for n, t in ours(hf_source[1]).items()}
    assert_loaded(model, ref)


def test_load_weights_strict(tmp_path, hf_source):
    ref = ours(hf_source[1])
    missing = tmp_path / "missing.safetensors"
    save_file({n: t for n, t in ref.items() if n != "transformer.ln_f.bias"}, str(missing))
    with pytest.raises(ValueError, match="1 missing"):
        load_weights(StandInGPT(TINY), missing)
    model = StandInGPT(TINY)
    load_weights(model, missing, strict=False)  # loads everything that is there
    assert torch.equal(model.transformer.ln_f.weight, ref["transformer.ln_f.weight"])

    wrong = tmp_path / "wrong.safetensors"
    save_file({**ref, "transformer.wpe.weight": torch.zeros(64, TINY.n_embd)}, str(wrong))
    with pytest.raises(ValueError, match="shape"):
        load_weights(StandInGPT(TINY), wrong)

    hf_file = tmp_path / "hf.safetensors"  # an unconverted HF file gets a hint
    save_file({"wte.weight": torch.zeros(2, 2)}, str(hf_file), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="gpt2lora-download"):
        load_weights(StandInGPT(TINY), hf_file)


def test_load_weights_refuses_lora_models(converted_file):
    class FakeLoRA(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.lora_A = nn.Parameter(torch.zeros(2, base.in_features))

    model = StandInGPT(TINY)
    model.transformer.h[0].attn.c_attn = FakeLoRA(model.transformer.h[0].attn.c_attn)
    with pytest.raises(RuntimeError, match="before apply_lora"):
        load_weights(model, converted_file)


def test_load_hf_state_dict(hf_source):
    src = hf_source[1]
    model = StandInGPT(TINY)
    load_hf_state_dict(model, src)
    assert_loaded(model, ours(src))

    # transformers' GPT2LMHeadModel naming: prefixed, with an explicit lm_head.weight
    prefixed = {f"transformer.{k}": v for k, v in src.items()}
    prefixed["lm_head.weight"] = src["wte.weight"]
    model = StandInGPT(TINY)
    load_hf_state_dict(model, prefixed)
    assert_loaded(model, ours(src))

    with pytest.raises(ValueError, match="missing"):
        load_hf_state_dict(StandInGPT(TINY), {k: v for k, v in src.items() if k != "wpe.weight"})


def test_load_weights_into_real_model(converted_file, hf_source):
    model_mod = pytest.importorskip("gpt2lora.model")
    model = model_mod.create_model(TINY, init="empty")
    load_weights(model, converted_file)
    assert_loaded(model, ours(hf_source[1]))
    model.eval()
    logits, _ = model(torch.zeros(1, 4, dtype=torch.long))
    assert logits.shape == (1, 4, TINY.vocab_size) and torch.isfinite(logits).all()
