from __future__ import annotations

from pathlib import Path

import pytest

from gpt2lora.config import (
    MODEL_PRESETS,
    load_train_config,
    parse_overrides,
    train_config_from_dict,
)

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.toml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = load_train_config(path)
    assert cfg.model in MODEL_PRESETS


def test_overrides_are_typed():
    cfg = load_train_config(None, ["learning_rate=3e-4", "lora.r=16", "lora.alpha=32",
                                   "out_dir=runs/x", "resume=false", "dtype=bfloat16"])
    assert cfg.learning_rate == 3e-4 and cfg.lora.r == 16 and cfg.lora.alpha == 32.0
    assert isinstance(cfg.lora.alpha, float)
    assert cfg.out_dir == "runs/x" and cfg.resume is False and cfg.dtype == "bfloat16"


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        load_train_config(None, ["learning_rat=1e-4"])


def test_invalid_values_rejected():
    with pytest.raises(ValueError):
        load_train_config(None, ["block_size=2048"])
    with pytest.raises(ValueError):
        load_train_config(None, ["dtype=int8"])


def test_round_trip():
    cfg = load_train_config(None, ["lora.targets=['attn.c_attn','mlp.c_fc']"])
    again = train_config_from_dict(cfg.to_dict())
    assert again == cfg and again.lora.targets == ["attn.c_attn", "mlp.c_fc"]


def test_parse_overrides_nesting():
    assert parse_overrides(["a.b.c=1", "a.d=x"]) == {"a": {"b": {"c": 1}, "d": "x"}}


def test_xl_preset_size():
    xl = MODEL_PRESETS["gpt2-xl"]
    assert (xl.n_layer, xl.n_head, xl.n_embd) == (48, 25, 1600)
