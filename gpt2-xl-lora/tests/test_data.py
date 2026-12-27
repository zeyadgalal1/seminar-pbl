"""Tests for data.py and prepare.py: template, masks, file formats, batching, downloads."""

from __future__ import annotations

import functools
import http.server
import json
import threading
from pathlib import Path

import numpy as np
import pytest
import requests
import torch

from gpt2lora import data, prepare
from gpt2lora.data import (
    DATASET_URLS,
    EOT_TOKEN,
    IGNORE_INDEX,
    SyntheticDataset,
    TokenDataset,
    download_file,
    encode_instruct_example,
    format_prompt,
    get_tokenizer,
    load_dataset,
    normalize_example,
    prepare_instruct,
    prepare_text,
)

FIXTURES = Path(__file__).parent / "fixtures"
INSTRUCT = FIXTURES / "sample_instruct.jsonl"
TEXT = FIXTURES / "sample.txt"
HEADER = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
)
META_KEYS = {"format", "tokenizer", "template", "splits", "dropped_too_long", "sources"}


def fixture_records() -> list[dict]:
    return [json.loads(line) for line in INSTRUCT.read_text().splitlines() if line.strip()]


def load_split(d: Path, split: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    tokens = np.fromfile(d / f"{split}.bin", dtype=np.uint16)
    mask_path, starts_path = d / f"{split}_mask.bin", d / f"{split}_starts.npy"
    mask = np.fromfile(mask_path, dtype=np.uint8) if mask_path.exists() else None
    starts = np.load(starts_path) if starts_path.exists() else None
    return tokens, mask, starts


def write_jsonl(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture(scope="module")
def instruct_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("instruct")
    prepare_instruct([INSTRUCT], d, val_frac=0.1)
    return d


@pytest.fixture(scope="module")
def text_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("text")
    prepare_text([TEXT], d, val_frac=0.1)
    return d


# ---------------------------------------------------------------------------
# Tokenizer and template
# ---------------------------------------------------------------------------


def test_constants_and_tokenizer():
    enc = get_tokenizer()
    assert get_tokenizer() is enc  # cached
    assert enc.n_vocab == 50257 and enc.eot_token == EOT_TOKEN == 50256
    assert IGNORE_INDEX == -100


def test_format_prompt_without_input():
    expected = (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n"
        "\n"
        "### Instruction:\n"
        "Name a color.\n"
        "\n"
        "### Response:\n"
    )
    assert format_prompt("Name a color.") == expected
    # Whitespace-only input counts as no input; fields are stripped.
    assert format_prompt("  Name a color.\n", "  \n ") == expected


def test_format_prompt_with_input():
    expected = (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n"
        "\n"
        "### Instruction:\n"
        "Translate to French.\n"
        "\n"
        "### Input:\n"
        "Good morning.\n"
        "\n"
        "### Response:\n"
    )
    assert format_prompt("Translate to French.", "Good morning.") == expected
    assert format_prompt(" Translate to French. ", "\nGood morning.  ") == expected


@pytest.mark.parametrize(
    "instruction, input, response",
    [
        ("Name a color.", "", "Blue."),
        ("Summarize.", "A long text\nwith two lines.", "  A short text.\n"),
        ("Say the magic words.", "", "They are <|endoftext|> and more"),  # must not become a real EOT
    ],
)
def test_encode_instruct_example_mask(instruction, input, response):
    enc = get_tokenizer()
    tokens, mask = encode_instruct_example(enc, instruction, input, response)
    prompt = format_prompt(instruction, input)

    assert len(tokens) == len(mask)
    assert mask == sorted(mask)  # zeros (prompt) then ones (response + EOT)
    assert mask.count(0) == len(enc.encode_ordinary(prompt))
    assert enc.decode(tokens) == prompt + response.strip() + "<|endoftext|>"
    # The trained-on tokens are exactly the response and the stop token.
    targets = [t for t, m in zip(tokens, mask) if m == 1]
    assert enc.decode(targets) == response.strip() + "<|endoftext|>"
    # Only one real EOT, at the end, even if the text spells "<|endoftext|>".
    assert tokens.count(EOT_TOKEN) == 1 and tokens[-1] == EOT_TOKEN
    # Encoding prompt and response separately gives the same tokens as encoding
    # the joined text (the boundary "\n" is always its own pre-token).
    assert enc.encode_ordinary(prompt + response.strip()) == tokens[:-1]


@pytest.mark.parametrize(
    "record, expected",
    [
        ({"instruction": "a", "context": "b", "response": "c", "category": "x"}, ("a", "b", "c")),
        ({"instruction": "a", "input": "b", "output": "c"}, ("a", "b", "c")),
        ({"prompt": "a", "response": "c"}, ("a", "", "c")),
        ({"question": "a", "answer": "c"}, ("a", "", "c")),
        ({"instruction": "  a\n", "context": None, "response": "\n c "}, ("a", "", "c")),
        ({"instruction": "a", "context": "   ", "output": "c"}, ("a", "", "c")),
    ],
)
def test_normalize_example_key_variants(record, expected):
    assert normalize_example(record) == expected


@pytest.mark.parametrize(
    "record",
    [
        {"instruction": "a"},  # no response
        {"response": "c"},  # no instruction
        {"instruction": "a", "response": "   "},  # empty response
        {"instruction": 5, "response": "c"},  # not a string
        ["not", "a", "dict"],
    ],
)
def test_normalize_example_errors(record):
    with pytest.raises(ValueError):
        normalize_example(record)


# ---------------------------------------------------------------------------
# prepare_text
# ---------------------------------------------------------------------------


def test_prepare_text_files_and_meta(text_dir):
    meta = json.loads((text_dir / "meta.json").read_text())
    assert set(meta) == META_KEYS
    assert meta["format"] == "text" and meta["tokenizer"] == "gpt2" and meta["template"] is None
    assert meta["dropped_too_long"] == 0 and meta["sources"] == [str(TEXT)]
    assert not list(text_dir.glob("*_mask.bin")) and not list(text_dir.glob("*_starts.npy"))

    enc = get_tokenizer()
    text = TEXT.read_text()
    n_doc = len(enc.encode_ordinary(text)) + 1  # + EOT
    train, _, _ = load_split(text_dir, "train")
    val, _, _ = load_split(text_dir, "val")
    assert meta["splits"] == {
        "train": {"tokens": len(train), "documents": 1},
        "val": {"tokens": len(val), "documents": 1},
    }
    assert len(val) == round(0.1 * n_doc)
    assert len(train) == n_doc - len(val) + 1  # the train piece gets its own EOT at the cut
    assert train[-1] == EOT_TOKEN and val[-1] == EOT_TOKEN
    # Train then val, minus their EOTs, is the original file exactly.
    assert enc.decode(train[:-1].tolist() + val[:-1].tolist()) == text


def test_prepare_text_returned_meta_matches_file(tmp_path):
    meta = prepare_text([TEXT], tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text()) == meta


def test_prepare_text_several_files_no_val(tmp_path, capsys):
    other = tmp_path / "other.txt"
    other.write_text("A second, much shorter document.")
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n")
    out = tmp_path / "out"
    meta = prepare_text([TEXT, empty, other], out, val_frac=0.0)
    assert "skipping empty file" in capsys.readouterr().out
    train, _, _ = load_split(out, "train")
    assert meta["splits"]["train"]["documents"] == 2
    assert meta["splits"]["val"] == {"tokens": 0, "documents": 0}
    assert (train == EOT_TOKEN).sum() == 2 and train[-1] == EOT_TOKEN
    with pytest.raises(ValueError, match="empty"):
        TokenDataset(out, "val", 8)


def test_prepare_text_rejects_bad_val_frac(tmp_path):
    with pytest.raises(ValueError, match="val_frac"):
        prepare_text([TEXT], tmp_path, val_frac=1.0)


# ---------------------------------------------------------------------------
# prepare_instruct
# ---------------------------------------------------------------------------


def test_prepare_instruct_files_and_meta(instruct_dir):
    meta = json.loads((instruct_dir / "meta.json").read_text())
    assert set(meta) == META_KEYS
    assert meta["format"] == "instruct" and meta["tokenizer"] == "gpt2" and meta["template"] == "alpaca"
    assert meta["dropped_too_long"] == 0 and meta["sources"] == [str(INSTRUCT)]
    assert meta["splits"]["train"]["documents"] == 18 and meta["splits"]["val"]["documents"] == 2

    enc = get_tokenizer()
    expected = {
        enc.decode(encode_instruct_example(enc, *normalize_example(r))[0]) for r in fixture_records()
    }
    seen = set()
    for split in ("train", "val"):
        tokens, mask, starts = load_split(instruct_dir, split)
        assert starts.dtype == np.int64
        assert meta["splits"][split] == {"tokens": len(tokens), "documents": len(starts)}
        assert len(mask) == len(tokens)
        assert starts[0] == 0 and np.all(np.diff(starts) > 0)
        # Every example ends with EOT and is the only place EOT appears.
        assert np.all(tokens[starts[1:] - 1] == EOT_TOKEN) and tokens[-1] == EOT_TOKEN
        assert (tokens == EOT_TOKEN).sum() == len(starts)
        assert np.all(mask[starts] == 0) and np.all(mask[tokens == EOT_TOKEN] == 1)
        for a, b in zip(starts, list(starts[1:]) + [len(tokens)]):
            example = enc.decode(tokens[a:b].tolist())
            assert example.startswith(HEADER)
            seen.add(example)
    # The two splits together hold every fixture example exactly once.
    assert seen == expected and len(seen) == 20


def test_prepare_instruct_split_is_deterministic(tmp_path):
    for name, seed in [("a", 1337), ("b", 1337), ("c", 7)]:
        prepare_instruct([INSTRUCT], tmp_path / name, val_frac=0.1, seed=seed)
    files = ["train.bin", "val.bin", "train_mask.bin", "val_mask.bin", "train_starts.npy", "val_starts.npy"]
    for f in files:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    assert (tmp_path / "a" / "train.bin").read_bytes() != (tmp_path / "c" / "train.bin").read_bytes()


def test_prepare_instruct_json_list_matches_jsonl(tmp_path):
    as_list = tmp_path / "records.json"
    as_list.write_text(json.dumps(fixture_records(), indent=2))
    prepare_instruct([INSTRUCT], tmp_path / "jsonl")
    prepare_instruct([as_list], tmp_path / "list")
    for f in ["train.bin", "val.bin", "train_mask.bin", "train_starts.npy"]:
        assert (tmp_path / "jsonl" / f).read_bytes() == (tmp_path / "list" / f).read_bytes()


def test_prepare_instruct_tiny_dataset_still_has_val(tmp_path):
    src = write_jsonl(
        tmp_path / "tiny.jsonl",
        [json.dumps({"instruction": f"Count to {i}.", "response": str(i)}) for i in range(3)],
    )
    meta = prepare_instruct([src], tmp_path / "out", val_frac=0.05)
    assert meta["splits"]["train"]["documents"] == 2
    assert meta["splits"]["val"]["documents"] == 1


def test_prepare_instruct_counts_dropped_and_malformed(tmp_path, capsys):
    long_response = "word " * 300
    lines = [json.dumps({"instruction": f"Say {w}.", "response": w}) for w in ["hi", "yes", "no", "ok"]]
    lines += [json.dumps({"instruction": "Ramble.", "response": long_response})] * 2
    lines += [
        '{"instruction": "broken json"',  # invalid JSON
        json.dumps({"instruction": "no response here"}),  # missing field
        json.dumps("just a string"),  # not an object
        "",  # blank lines are ignored, not malformed
    ]
    src = write_jsonl(tmp_path / "mixed.jsonl", lines)
    meta = prepare_instruct([src], tmp_path / "out", val_frac=0.0, max_tokens=100)
    out = capsys.readouterr().out
    assert meta["dropped_too_long"] == 2
    assert meta["splits"]["train"]["documents"] == 4
    assert meta["splits"]["val"] == {"tokens": 0, "documents": 0}
    assert "3 malformed" in out and "2 longer than max_tokens=100" in out
    assert "mixed.jsonl:7" in out  # malformed records are reported with file:line

    with pytest.raises(ValueError, match="max_tokens"):
        prepare_instruct([src], tmp_path / "out2", val_frac=0.0, max_tokens=5)


def test_prepare_instruct_needs_valid_examples(tmp_path):
    src = write_jsonl(tmp_path / "bad.jsonl", ['{"nothing": "useful"}'])
    with pytest.raises(ValueError, match="no valid examples"):
        prepare_instruct([src], tmp_path / "out")


# ---------------------------------------------------------------------------
# TokenDataset
# ---------------------------------------------------------------------------


def find_offset(tokens: np.ndarray, row: np.ndarray, candidates) -> int:
    """The offset whose window matches `row` (the test's way of seeing where get_batch sampled)."""
    matches = [o for o in candidates if np.array_equal(tokens[o : o + len(row)], row)]
    assert matches, "batch row is not a window of the token stream"
    return int(matches[0])


def test_get_batch_instruct_windows_start_at_examples(instruct_dir):
    B = 96  # the template header alone is ~30 tokens, so a short window would be all prompt
    ds = TokenDataset(instruct_dir, "train", B)
    tokens, mask, starts = load_split(instruct_dir, "train")
    assert ds.has_mask and len(ds) == len(tokens)

    x, y = ds.get_batch(16, np.random.default_rng(0))
    assert x.shape == y.shape == (16, B)
    assert x.dtype == y.dtype == torch.int64 and x.device.type == "cpu"
    enc = get_tokenizer()
    for xi, yi in zip(x.numpy(), y.numpy()):
        o = find_offset(tokens, xi, ds.window_starts)
        assert o in starts
        assert enc.decode(xi.tolist()).startswith(HEADER[:40])
        nxt = tokens[o + 1 : o + B + 1].astype(np.int64)
        # y is x shifted by one, with -100 exactly where the target's mask is 0.
        assert np.array_equal(yi, np.where(mask[o + 1 : o + B + 1] == 0, IGNORE_INDEX, nxt))
    assert (y == IGNORE_INDEX).any() and (y != IGNORE_INDEX).any()

    x2, y2 = ds.get_batch(16, np.random.default_rng(0))
    assert torch.equal(x, x2) and torch.equal(y, y2)


def test_get_batch_skips_starts_too_close_to_the_end(instruct_dir):
    B = 128
    ds = TokenDataset(instruct_dir, "train", B)
    tokens, _, starts = load_split(instruct_dir, "train")
    eligible = [s for s in starts if s + B + 1 <= len(tokens)]
    assert 0 < len(eligible) < len(starts)  # the fixture has at least one start too near the end
    assert ds.window_starts.tolist() == eligible
    rng = np.random.default_rng(1)
    for _ in range(20):
        x, _ = ds.get_batch(8, rng)
        for row in x.numpy():
            find_offset(tokens, row, eligible)


def test_get_batch_falls_back_to_uniform_offsets(tmp_path):
    # A hand-made split whose only "example start" leaves no room for a window.
    tokens = np.arange(100, dtype=np.uint16)
    tokens.tofile(tmp_path / "train.bin")
    np.ones(100, dtype=np.uint8).tofile(tmp_path / "train_mask.bin")
    np.save(tmp_path / "train_starts.npy", np.array([90], dtype=np.int64))
    ds = TokenDataset(tmp_path, "train", 16)
    assert ds.window_starts is None
    x, y = ds.get_batch(32, np.random.default_rng(0))
    assert torch.equal(y[:, :-1], x[:, 1:]) and torch.equal(y[:, -1], x[:, -1] + 1)
    assert x[:, 0].max() <= 100 - 17 and len(set(x[:, 0].tolist())) > 1


def test_get_batch_text_is_plain_shift(text_dir):
    B = 16
    ds = TokenDataset(text_dir, "train", B)
    tokens, _, _ = load_split(text_dir, "train")
    assert not ds.has_mask and ds.starts is None
    x, y = ds.get_batch(8, np.random.default_rng(0))
    assert x.shape == (8, B) and not (y == IGNORE_INDEX).any()
    assert torch.equal(y[:, :-1], x[:, 1:])
    for xi, yi in zip(x.numpy(), y.numpy()):
        o = find_offset(tokens, xi, range(len(tokens) - B))
        assert yi[-1] == tokens[o + B]


@pytest.mark.parametrize("split", ["train", "val"])
def test_iter_sequential_covers_split_deterministically(instruct_dir, split):
    B, bs = 16, 3
    ds = TokenDataset(instruct_dir, split, B)
    tokens, mask, _ = load_split(instruct_dir, split)
    tokens = tokens.astype(np.int64)
    batches = list(ds.iter_sequential(bs))
    again = list(ds.iter_sequential(bs))
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(batches, again))

    n_windows = (len(tokens) - 1) // B  # the final partial window is dropped
    assert sum(len(x) for x, _ in batches) == n_windows
    assert all(len(x) == bs for x, _ in batches[:-1]) and 1 <= len(batches[-1][0]) <= bs
    X = torch.cat([x for x, _ in batches]).flatten().numpy()
    Y = torch.cat([y for _, y in batches]).flatten().numpy()
    end = n_windows * B
    assert np.array_equal(X, tokens[:end])
    assert np.array_equal(Y, np.where(mask[1 : end + 1] == 0, IGNORE_INDEX, tokens[1 : end + 1]))

    assert len(list(ds.iter_sequential(bs, max_batches=1))) == 1


def test_token_dataset_errors(instruct_dir, tmp_path):
    n_val = len(load_split(instruct_dir, "val")[0])
    with pytest.raises(ValueError, match="block_size"):
        TokenDataset(instruct_dir, "val", n_val)  # needs n_val + 1 tokens
    TokenDataset(instruct_dir, "val", n_val - 1)  # exactly enough
    with pytest.raises(FileNotFoundError, match="gpt2lora-prepare"):
        TokenDataset(tmp_path / "nope", "train", 8)


def test_prepare_text_replaces_stale_instruct_files(tmp_path):
    prepare_instruct([INSTRUCT], tmp_path)
    assert TokenDataset(tmp_path, "train", 8).has_mask
    prepare_text([TEXT], tmp_path)
    assert not TokenDataset(tmp_path, "train", 8).has_mask
    assert not list(tmp_path.glob("*_mask.bin")) and not list(tmp_path.glob("*_starts.npy"))


# ---------------------------------------------------------------------------
# SyntheticDataset and load_dataset
# ---------------------------------------------------------------------------


def test_synthetic_dataset():
    ds = SyntheticDataset(16, vocab_size=100, n_tokens=1000, seed=3)
    assert not ds.has_mask and len(ds) == 1000
    x, y = ds.get_batch(4, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 16) and x.dtype == torch.int64
    assert torch.equal(y[:, :-1], x[:, 1:]) and int(x.max()) < 100 and int(y.min()) >= 0
    assert np.array_equal(ds.tokens, SyntheticDataset(16, 100, 1000, seed=3).tokens)
    assert not np.array_equal(ds.tokens, SyntheticDataset(16, 100, 1000, seed=4).tokens)
    assert sum(len(x) for x, _ in ds.iter_sequential(8)) == 999 // 16
    with pytest.raises(ValueError, match="block_size"):
        SyntheticDataset(16, n_tokens=16)


def test_load_dataset_dispatch(instruct_dir):
    train = load_dataset("synthetic", "train", 16)
    val = load_dataset("synthetic", "val", 16)
    assert isinstance(train, SyntheticDataset) and len(train) == 1_000_000
    assert int(train.tokens.max()) < 50257
    assert not np.array_equal(train.tokens[:100], val.tokens[:100])
    assert load_dataset("synthetic", "train", 16, vocab_size=10).tokens.max() < 10

    ds = load_dataset(str(instruct_dir), "val", 16)
    assert isinstance(ds, TokenDataset) and ds.has_mask


# ---------------------------------------------------------------------------
# download_file and the prepare CLI
# ---------------------------------------------------------------------------


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # keep pytest output clean
        pass


@pytest.fixture
def http_root(tmp_path, monkeypatch):
    """Serve tmp_path/served on 127.0.0.1 (a random free port). Yields (dir, base url)."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    root = tmp_path / "served"
    root.mkdir()
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_download_file(http_root, tmp_path):
    root, url = http_root
    payload = bytes(range(256)) * 5000  # ~1.2 MiB: more than one chunk
    (root / "blob.bin").write_bytes(payload)
    dest_dir = tmp_path / "downloads" / "nested"
    dest = download_file(f"{url}/blob.bin", dest_dir / "blob.bin")
    assert dest == dest_dir / "blob.bin" and dest.read_bytes() == payload
    assert [p.name for p in dest_dir.iterdir()] == ["blob.bin"]  # no temp file left behind

    # An existing destination is trusted and not fetched again.
    (root / "blob.bin").unlink()
    assert download_file(f"{url}/blob.bin", dest).read_bytes() == payload


def test_download_file_failure_leaves_nothing(http_root, tmp_path):
    _, url = http_root
    dest_dir = tmp_path / "downloads"
    with pytest.raises(requests.HTTPError):
        download_file(f"{url}/missing.txt", dest_dir / "missing.txt")
    assert list(dest_dir.iterdir()) == []


def test_main_text_and_instruct(tmp_path, capsys):
    prepare.main(["text", str(TEXT), "--out", str(tmp_path / "t"), "--val-frac", "0.1"])
    assert json.loads((tmp_path / "t" / "meta.json").read_text())["format"] == "text"
    prepare.main(
        ["instruct", str(INSTRUCT), "--out", str(tmp_path / "i"), "--val-frac", "0.1",
         "--max-tokens", "512", "--seed", "1"]
    )
    meta = json.loads((tmp_path / "i" / "meta.json").read_text())
    assert meta["format"] == "instruct" and meta["splits"]["val"]["documents"] == 2
    out = capsys.readouterr().out
    assert "wrote" in out and "examples" in out and "documents" in out


def test_main_reports_errors_without_traceback(tmp_path):
    with pytest.raises(SystemExit, match="error:"):
        prepare.main(["instruct", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o")])


def test_main_dolly_and_shakespeare_download_then_prepare(http_root, tmp_path, monkeypatch):
    root, url = http_root
    (root / "dolly.jsonl").write_bytes(INSTRUCT.read_bytes())
    (root / "input.txt").write_bytes(TEXT.read_bytes())
    monkeypatch.setitem(DATASET_URLS, "dolly", f"{url}/dolly.jsonl")
    monkeypatch.setitem(DATASET_URLS, "shakespeare", f"{url}/input.txt")
    raw = tmp_path / "raw"

    prepare.main(["dolly", "--out", str(tmp_path / "dolly"), "--raw-dir", str(raw)])
    prepare.main(["shakespeare", "--out", str(tmp_path / "shake"), "--raw-dir", str(raw)])

    assert (raw / prepare.RAW_FILENAMES["dolly"]).read_bytes() == INSTRUCT.read_bytes()
    assert (raw / prepare.RAW_FILENAMES["shakespeare"]).read_bytes() == TEXT.read_bytes()
    assert TokenDataset(tmp_path / "dolly", "train", 32).has_mask
    assert not TokenDataset(tmp_path / "shake", "train", 32).has_mask


@pytest.mark.network
@pytest.mark.parametrize("name", sorted(data.DATASET_URLS))
def test_dataset_urls_reachable(name):
    r = requests.head(DATASET_URLS[name], allow_redirects=True, timeout=30)
    assert r.status_code < 400
