"""Tests for train.py, sample.py and evaluate.py: tiny random models on CPU, no network."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import pytest
import torch

from gpt2lora import evaluate, sample
from gpt2lora import train as train_mod
from gpt2lora.config import LoRAConfig, TrainConfig
from gpt2lora.data import prepare_text
from gpt2lora.lora import load_adapter
from gpt2lora.train import LossScaler, build_model, get_lr, train


def tiny_cfg(out_dir: Path, **overrides) -> TrainConfig:
    """A run that takes about a second: tiny model, random init, synthetic tokens, CPU."""
    cfg = TrainConfig(
        model="tiny", init_from="random", dtype="float32", device="cpu", grad_checkpointing=True,
        data_dir="synthetic", block_size=32, micro_batch_size=2, grad_accum_steps=2,
        max_steps=4, learning_rate=1e-3, warmup_steps=1,
        eval_interval=2, eval_iters=2, sample_interval=4, sample_prompts=["Hello"],
        sample_instruct=False, sample_max_new_tokens=6, log_interval=1,
        save_interval=2, out_dir=str(out_dir), resume=True, seed=1337,
        lora=LoRAConfig(r=4, alpha=8.0, dropout=0.0),
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def read_log(out_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]


def write_toml(path: Path, out_dir: Path, data_dir: str = "synthetic") -> Path:
    path.write_text(
        'model = "tiny"\ninit_from = "random"\ndtype = "float32"\ndevice = "cpu"\n'
        f'data_dir = "{data_dir}"\nblock_size = 32\nmicro_batch_size = 2\ngrad_accum_steps = 2\n'
        "max_steps = 3\nlearning_rate = 1e-3\nwarmup_steps = 1\neval_interval = 3\neval_iters = 2\n"
        'sample_interval = 3\nsample_prompts = ["Hello", "Once upon"]\nsample_instruct = false\n'
        f'sample_max_new_tokens = 5\nsave_interval = 0\nout_dir = "{out_dir}"\n'
        "[lora]\nr = 4\nalpha = 8.0\ndropout = 0.0\n"
    )
    return path


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory) -> tuple[Path, Path]:
    """(config TOML, run dir) of a finished 3-step tiny run, shared by the CLI tests."""
    root = tmp_path_factory.mktemp("trained")
    toml = write_toml(root / "tiny.toml", root / "run")
    train_mod.main(["--config", str(toml)])
    return toml, root / "run"


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------


def test_get_lr_warmup_peak_and_end():
    cfg = TrainConfig(learning_rate=1e-3, warmup_steps=10, max_steps=110, min_lr_ratio=0.1)
    assert get_lr(0, cfg) == pytest.approx(1e-4)  # lr / warmup_steps
    assert get_lr(4, cfg) == pytest.approx(5e-4)  # linear ramp
    assert get_lr(9, cfg) == pytest.approx(1e-3)  # warmup ends at the peak
    assert get_lr(10, cfg) == pytest.approx(1e-3)  # cosine starts at the peak
    assert get_lr(60, cfg) == pytest.approx(1e-4 + 0.5 * 9e-4)  # halfway down the cosine
    assert get_lr(110, cfg) == pytest.approx(1e-4)  # lr * min_lr_ratio at max_steps
    assert get_lr(500, cfg) == pytest.approx(1e-4)  # and stays there
    lrs = [get_lr(s, cfg) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))  # monotone decay


def test_get_lr_without_warmup():
    cfg = TrainConfig(learning_rate=2e-4, warmup_steps=0, max_steps=50, min_lr_ratio=0.0)
    assert get_lr(0, cfg) == pytest.approx(2e-4)
    assert get_lr(50, cfg) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# LossScaler
# ---------------------------------------------------------------------------


def _param_with_grad(values: list[float]) -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.zeros(len(values)))
    p.grad = torch.tensor(values)
    return p


def test_loss_scaler_scales_and_unscales():
    scaler = LossScaler(enabled=True, init_scale=8.0)
    assert scaler.scale(torch.tensor(2.0)).item() == 16.0
    p = _param_with_grad([8.0, -16.0])
    assert scaler.unscale_and_check([p]) is True
    assert p.grad.tolist() == [1.0, -2.0]


def test_loss_scaler_skips_on_inf_and_halves():
    scaler = LossScaler(enabled=True, init_scale=1024.0, growth_interval=3)
    assert scaler.unscale_and_check([_param_with_grad([1.0, math.inf])]) is False
    assert scaler.unscale_and_check([_param_with_grad([math.nan])]) is False
    scaler.update(found_inf=True)
    assert scaler.loss_scale == 512.0
    assert scaler.good_steps == 0


def test_loss_scaler_grows_after_interval():
    scaler = LossScaler(enabled=True, init_scale=64.0, growth_interval=3)
    scaler.update(found_inf=False)
    scaler.update(found_inf=False)
    assert scaler.loss_scale == 64.0
    scaler.update(found_inf=False)  # third clean step in a row
    assert scaler.loss_scale == 128.0
    scaler.update(found_inf=False)
    scaler.update(found_inf=True)  # an overflow resets the clean-step count
    scaler.update(found_inf=False)
    scaler.update(found_inf=False)
    assert scaler.loss_scale == 64.0


def test_loss_scaler_state_round_trip():
    a = LossScaler(enabled=True, init_scale=256.0, growth_interval=5)
    a.update(found_inf=True)
    a.update(found_inf=False)
    b = LossScaler(enabled=True)
    b.load_state_dict(a.state_dict())
    assert (b.loss_scale, b.good_steps, b.growth_interval) == (128.0, 1, 5)


def test_loss_scaler_disabled_is_a_no_op():
    scaler = LossScaler(enabled=False)
    loss = torch.tensor(3.0)
    assert scaler.scale(loss) is loss
    p = _param_with_grad([math.inf])
    assert scaler.unscale_and_check([p]) is True
    scaler.update(found_inf=True)
    assert scaler.loss_scale == 1.0


# ---------------------------------------------------------------------------
# build_model
# ---------------------------------------------------------------------------


def test_build_model_only_lora_is_trainable(tmp_path):
    model = build_model(tiny_cfg(tmp_path), torch.device("cpu"))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    assert model.gradient_checkpointing


def test_build_model_missing_weights_says_how_to_download(tmp_path):
    cfg = tiny_cfg(tmp_path, init_from="pretrained", weights_path=str(tmp_path / "missing.safetensors"))
    with pytest.raises(FileNotFoundError, match="gpt2lora-download"):
        build_model(cfg, torch.device("cpu"))


# ---------------------------------------------------------------------------
# Training runs
# ---------------------------------------------------------------------------


def test_train_end_to_end_writes_run_files(tmp_path, capsys):
    toml = write_toml(tmp_path / "tiny.toml", tmp_path / "run")
    train_mod.main(["--config", str(toml), "max_steps=4", "eval_interval=2", "save_interval=2"])
    out = capsys.readouterr().out
    run = tmp_path / "run"

    for name in ("config.json", "log.jsonl", "checkpoint.pt", "adapter.safetensors",
                 "adapter-best.safetensors", "samples.md"):
        assert (run / name).exists(), name
    assert not list(run.glob("*.tmp"))  # atomic writes leave no temp files behind

    assert json.loads((run / "config.json").read_text())["max_steps"] == 4  # overrides applied
    assert "trainable" in out and "tokens per step: 128" in out
    assert "step 4/4 | loss" in out and "tok/s" in out and "eta" in out

    log = read_log(run)
    assert [e["step"] for e in log if e["event"] == "train"] == [1, 2, 3, 4]
    assert [e["step"] for e in log if e["event"] == "eval"] == [0, 2, 4]  # baseline + interval
    assert all(math.isfinite(e["loss"]) and e["lr"] > 0 for e in log if e["event"] == "train")

    samples = (run / "samples.md").read_text()
    assert "## step 0" in samples and "## step 3" in samples and "## step 4" in samples
    assert samples.count("Once upon") >= 3

    ckpt = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["step"] == 4 and ckpt["config"]["model"] == "tiny"
    assert set(ckpt) >= {"lora_state_dict", "optimizer", "scaler", "numpy_rng", "torch_rng",
                         "best_val_loss", "config"}
    state, lora_cfg, meta = load_adapter(run / "adapter.safetensors")
    assert lora_cfg.r == 4 and meta["base_model"] == "tiny" and meta["step"] == 4
    assert meta["val_loss"] == pytest.approx(log[-1]["val_loss"])
    assert all(k.endswith(("lora_A", "lora_B")) for k in state)


def test_training_loss_goes_down(tmp_path):
    text = tmp_path / "repeat.txt"
    text.write_text("The quick brown fox jumps over the lazy dog. " * 300)
    prepare_text([text], tmp_path / "data", val_frac=0.1)
    cfg = tiny_cfg(tmp_path / "run", data_dir=str(tmp_path / "data"), micro_batch_size=4,
                   grad_accum_steps=1, max_steps=40, learning_rate=1e-2, warmup_steps=2,
                   eval_interval=40, sample_interval=0, save_interval=0, resume=False)
    summary = train(cfg)
    log = read_log(tmp_path / "run")
    losses = [e["loss"] for e in log if e["event"] == "train"]
    vals = [e["val_loss"] for e in log if e["event"] == "eval"]
    # Only LoRA trains; the tiny model's frozen random embeddings (std 0.02, width 64)
    # cap every logit at about ±1.3, so the loss can't fall far below ~9.5 from
    # ln(50257) = 10.8. A drop of 0.3 nats is still far beyond run-to-run noise.
    assert sum(losses[-5:]) / 5 < losses[0] - 0.3
    assert vals[-1] < vals[0] - 0.3  # the held-out end of the text improves too
    assert summary["steps_done"] == 40 and summary["best_val_loss"] == pytest.approx(vals[-1])
    assert summary["final_train_loss"] == pytest.approx(losses[-1])


def test_float16_run_uses_the_loss_scaler(tmp_path, capsys):
    cfg = tiny_cfg(tmp_path / "run", dtype="float16", max_steps=2, eval_interval=0,
                   sample_interval=0, save_interval=0)
    summary = train(cfg)
    assert summary["steps_done"] == 2
    assert "| scale 4096" in capsys.readouterr().out
    ckpt = torch.load(tmp_path / "run" / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["scaler"]["enabled"] and ckpt["scaler"]["loss_scale"] == 4096.0


def test_resume_continues_from_saved_step(tmp_path, capsys):
    run = tmp_path / "run"
    assert train(tiny_cfg(run, max_steps=4))["steps_done"] == 4
    capsys.readouterr()

    summary = train(tiny_cfg(run, max_steps=6))
    out = capsys.readouterr().out
    assert "resumed from" in out and "at step 4" in out
    assert summary["steps_done"] == 6
    train_steps = [e["step"] for e in read_log(run) if e["event"] == "train"]
    assert train_steps == [1, 2, 3, 4, 5, 6]  # log.jsonl is appended to, not restarted

    summary = train(tiny_cfg(run, max_steps=6))  # already done: says so, trains nothing
    assert "nothing to do" in capsys.readouterr().out
    assert summary["steps_done"] == 6


def test_resume_with_different_lora_rank_errors(tmp_path):
    run = tmp_path / "run"
    train(tiny_cfg(run, max_steps=2))
    with pytest.raises(ValueError, match="lora"):
        train(tiny_cfg(run, max_steps=4, lora=LoRAConfig(r=8, alpha=8.0, dropout=0.0)))


def test_ctrl_c_saves_checkpoint_and_resume_matches_uninterrupted_run(tmp_path, monkeypatch, capsys):
    cfg_args = dict(max_steps=5, eval_interval=0, sample_interval=0, save_interval=0)
    train(tiny_cfg(tmp_path / "straight", **cfg_args))

    real_load_dataset = train_mod.load_dataset

    class InterruptingDataset:
        """Raises KeyboardInterrupt on the 7th batch: steps 1-3 finish, step 4 doesn't."""

        def __init__(self, ds):
            self.ds, self.calls = ds, 0

        def __len__(self):
            return len(self.ds)

        def get_batch(self, batch_size, rng):
            self.calls += 1
            if self.calls == 7:
                raise KeyboardInterrupt
            return self.ds.get_batch(batch_size, rng)

    def fake_load_dataset(data_dir, split, block_size, vocab_size=50257):
        ds = real_load_dataset(data_dir, split, block_size, vocab_size)
        return InterruptingDataset(ds) if split == "train" else ds

    monkeypatch.setattr(train_mod, "load_dataset", fake_load_dataset)
    summary = train(tiny_cfg(tmp_path / "interrupted", **cfg_args))
    assert summary["interrupted"] and summary["steps_done"] == 3
    assert "run the same command again" in capsys.readouterr().out
    ckpt = torch.load(tmp_path / "interrupted" / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["step"] == 3

    monkeypatch.setattr(train_mod, "load_dataset", real_load_dataset)
    assert train(tiny_cfg(tmp_path / "interrupted", **cfg_args))["steps_done"] == 5
    # Same weights, optimizer state and data order were restored, so the result is
    # the same adapter as the run that was never interrupted.
    a, _, _ = load_adapter(tmp_path / "straight" / "adapter.safetensors")
    b, _, _ = load_adapter(tmp_path / "interrupted" / "adapter.safetensors")
    assert a.keys() == b.keys()
    for key in a:
        torch.testing.assert_close(a[key], b[key])


# ---------------------------------------------------------------------------
# sample.py and evaluate.py CLIs
# ---------------------------------------------------------------------------

TINY_SAMPLE_ARGS = ["--model", "tiny", "--init-from", "random", "--device", "cpu",
                    "--dtype", "float32", "--max-new-tokens", "8"]


def test_sample_cli_base_model(capsys):
    sample.main([*TINY_SAMPLE_ARGS, "--prompt", "Hello there", "--num-samples", "2"])
    out = capsys.readouterr().out
    assert out.count("Hello there") == 2 and "--- sample 2 ---" in out


def test_sample_cli_is_reproducible_with_a_seed(capsys):
    sample.main([*TINY_SAMPLE_ARGS, "--prompt", "Hello", "--seed", "7"])
    first = capsys.readouterr().out
    sample.main([*TINY_SAMPLE_ARGS, "--prompt", "Hello", "--seed", "7"])
    second = capsys.readouterr().out
    strip = lambda s: [line for line in s.splitlines() if not line.startswith(("[", "memory"))]
    assert strip(first) == strip(second)


def test_sample_cli_compare_with_adapter(trained_run, capsys):
    toml, run = trained_run
    sample.main(["--config", str(toml), "--adapter", str(run / "adapter.safetensors"),
                 "--prompt", "Hello", "--compare", "--max-new-tokens", "6"])
    out = capsys.readouterr().out
    assert "=== base model ===" in out and "=== with adapter ===" in out
    assert "step 3" in out  # adapter metadata is reported


def test_sample_cli_instruct_prints_only_the_response(trained_run, capsys):
    toml, run = trained_run
    sample.main(["--config", str(toml), "--adapter", str(run / "adapter-best.safetensors"),
                 "--prompt", "Name a colour.", "--instruct", "--max-new-tokens", "6"])
    out = capsys.readouterr().out
    assert "### Response" not in out and "Name a colour." not in out


def test_sample_cli_interactive(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("Once upon a time\n\nquit\n"))
    sample.main(TINY_SAMPLE_ARGS)
    out = capsys.readouterr().out
    assert "Interactive mode" in out and "Once upon a time" in out


def test_sample_cli_compare_needs_adapter():
    with pytest.raises(SystemExit):
        sample.main([*TINY_SAMPLE_ARGS, "--prompt", "Hi", "--compare"])


def test_cli_missing_weights_exits_with_download_hint(tmp_path):
    missing = str(tmp_path / "missing.safetensors")  # init_from defaults to pretrained
    with pytest.raises(SystemExit, match="gpt2lora-download"):
        sample.main(["--model", "tiny", "--weights", missing, "--device", "cpu", "--prompt", "Hi"])
    with pytest.raises(SystemExit, match="gpt2lora-download"):
        evaluate.main(["model=tiny", f"weights_path={missing!r}", "device=cpu", "block_size=32"])


def test_eval_cli_base_model(trained_run, tmp_path, capsys):
    toml, _ = trained_run
    out_json = tmp_path / "eval.json"
    evaluate.main(["--config", str(toml), "--max-batches", "2", "--out", str(out_json)])
    out = capsys.readouterr().out
    assert "perplexity" in out
    report = json.loads(out_json.read_text())
    base = report["results"]["base"]
    assert base["batches"] == 2 and base["target_tokens"] == 2 * 2 * 32
    assert abs(base["loss"] - math.log(50257)) < 0.5  # random model on random tokens
    assert base["perplexity"] == pytest.approx(math.exp(base["loss"]))


def test_eval_cli_compare_with_adapter(trained_run, tmp_path, capsys):
    toml, run = trained_run
    out_json = tmp_path / "eval.json"
    evaluate.main(["--config", str(toml), "--adapter", str(run / "adapter.safetensors"), "--compare",
                   "--max-batches", "2", "--out", str(out_json), "micro_batch_size=1"])
    out = capsys.readouterr().out
    assert "base" in out and "adapter" in out and "change" in out
    report = json.loads(out_json.read_text())
    assert set(report["results"]) == {"base", "adapter"}
    assert report["results"]["adapter"]["target_tokens"] == 2 * 32  # override applied
    assert report["adapter_metadata"]["base_model"] == "tiny"
