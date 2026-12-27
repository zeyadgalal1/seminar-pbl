"""Shared pytest fixtures. Tests run on CPU with tiny shapes and never touch the network."""

from __future__ import annotations

import pytest
import torch

from gpt2lora.config import GPTConfig, get_model_config


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)
    yield


@pytest.fixture
def tiny_config() -> GPTConfig:
    """2 layers, 2 heads, 64 wide, 128 context, real GPT-2 vocab size."""
    return get_model_config("tiny")
