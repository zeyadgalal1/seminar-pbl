"""`gpt2lora-prepare`: tokenize raw data into a dataset directory for training.

    gpt2lora-prepare text INPUT... --out DIR [--val-frac 0.05]
    gpt2lora-prepare instruct INPUT... --out DIR [--val-frac 0.05] [--max-tokens 1024] [--seed 1337]
    gpt2lora-prepare dolly [--max-tokens 512]       [--out data/dolly]       [--raw-dir data/raw]
    gpt2lora-prepare shakespeare [--out data/shakespeare] [--raw-dir data/raw]

`text` and `instruct` work on local files. `dolly` and `shakespeare` first
download the raw file into --raw-dir (skipped if it is already there), then run
`instruct` or `text` on it with the default settings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

from gpt2lora.data import DATASET_URLS, download_file, prepare_instruct, prepare_text

# File names for the raw downloads. Shakespeare's URL ends in a generic
# "input.txt", so both get descriptive names.
RAW_FILENAMES = {
    "dolly": "databricks-dolly-15k.jsonl",
    "shakespeare": "tinyshakespeare.txt",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpt2lora-prepare", description="Tokenize a dataset into train/val token files."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("text", help="plain-text files; every token is a training target")
    p.add_argument("inputs", nargs="+", type=Path, metavar="INPUT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-frac", type=float, default=0.05)

    p = sub.add_parser("instruct", help="JSONL / JSON-list instruction data; loss on responses only")
    p.add_argument("inputs", nargs="+", type=Path, metavar="INPUT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1337)

    p = sub.add_parser("dolly", help="download databricks-dolly-15k, then prepare it as instruct")
    p.add_argument("--out", type=Path, default=Path("data/dolly"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    # Matches the training block_size in configs/xl-dolly.toml, so no example is cut off mid-response.
    p.add_argument("--max-tokens", type=int, default=512)

    p = sub.add_parser("shakespeare", help="download tiny Shakespeare, then prepare it as text")
    p.add_argument("--out", type=Path, default=Path("data/shakespeare"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    return parser


def print_summary(out_dir: Path, meta: dict) -> None:
    unit = "examples" if meta["format"] == "instruct" else "documents"
    template = f", template {meta['template']}" if meta["template"] else ""
    print(f"wrote {out_dir} ({meta['format']}{template}, tokenizer {meta['tokenizer']})")
    for split, info in meta["splits"].items():
        print(f"  {split:5s} {info['tokens']:>12,} tokens  {info['documents']:>8,} {unit}")
    if meta["format"] == "instruct":
        print(f"  dropped as too long: {meta['dropped_too_long']:,}")
    print(f"  sources: {', '.join(meta['sources'])}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "text":
            meta = prepare_text(args.inputs, args.out, val_frac=args.val_frac)
        elif args.command == "instruct":
            meta = prepare_instruct(
                args.inputs, args.out, val_frac=args.val_frac, seed=args.seed, max_tokens=args.max_tokens
            )
        else:  # dolly | shakespeare
            raw = download_file(DATASET_URLS[args.command], args.raw_dir / RAW_FILENAMES[args.command])
            if args.command == "dolly":
                meta = prepare_instruct([raw], args.out, max_tokens=args.max_tokens)
            else:
                meta = prepare_text([raw], args.out)
    except (OSError, ValueError, requests.RequestException) as e:
        # Bad input is the user's to fix, not a bug: show the message, not a traceback.
        raise SystemExit(f"error: {e}") from e
    print_summary(args.out, meta)


if __name__ == "__main__":
    main()
