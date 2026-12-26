"""Rerun the authors' released NCM Sudoku models (easy, medium, hard).

This does not train anything. It clones HazyResearch/ncm, downloads the released
Sudoku checkpoints and test boards, and runs the authors' evaluation script.

    python run_sudoku.py --n 20      quick check on 20 puzzles
    python run_sudoku.py             full 2,000 puzzles per difficulty
"""
import argparse
import os
import subprocess
import sys
import time

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "ncm")
COMMIT = "d1acbf2acbac25a790b6c178a9aad1a7e32580a4"  # authors' code version used

# "default": soft decisions on, as the config ships. "argmax": soft decisions off.
MODES = {"default": [], "argmax": ["--no-soft-decisions"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="only the first n puzzles")
    args = ap.parse_args()

    if not os.path.isdir(CODE):
        subprocess.run(["git", "clone", "https://github.com/HazyResearch/ncm.git", CODE], check=True)
    subprocess.run(["git", "-C", CODE, "checkout", "-q", COMMIT], check=True)

    weights = os.path.join(ROOT, "artifacts")
    data = os.path.join(ROOT, "data")
    snapshot_download("hazyresearch/ncm-checkpoints", allow_patterns="sudoku/*", local_dir=weights)
    snapshot_download("hazyresearch/ncm-datasets", repo_type="dataset",
                      allow_patterns="sudoku/*", local_dir=data)

    results = os.path.join(ROOT, "results")
    os.makedirs(results, exist_ok=True)
    suffix = f"_n{args.n}" if args.n else ""
    for level in ("easy", "medium", "hard"):
        for mode, flags in MODES.items():
            name = f"{level}_{mode}{suffix}"
            cmd = [sys.executable, "evaluate.py",
                   "--config", f"config/eval/sudoku-{level}.yaml",
                   "--checkpoint-dir", os.path.join(weights, "sudoku", level),
                   "--data-dir", os.path.join(data, "sudoku", level),
                   "--out", os.path.join(results, "shards", name)] + flags
            if args.n:
                cmd += ["--n", str(args.n)]
            print(f"=== {name}", flush=True)
            start = time.time()
            run = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
            report = run.stdout + run.stderr + f"\nseconds: {time.time() - start:.0f}\n"
            print(report)
            with open(os.path.join(results, name + ".txt"), "w", encoding="utf-8") as f:
                f.write(report)
            if run.returncode != 0:
                sys.exit(f"{name} failed; see results/shards/{name}/shard_0.log")


if __name__ == "__main__":
    main()
