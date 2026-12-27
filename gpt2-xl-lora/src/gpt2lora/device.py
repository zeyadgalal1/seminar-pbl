"""Device, dtype, seeding and memory helpers shared by every entry point."""

from __future__ import annotations

import random
import resource
import sys

import numpy as np
import torch

DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def pick_device(preference: str = "auto") -> torch.device:
    """Return the requested device; "auto" picks mps, then cuda (also AMD ROCm), then cpu."""
    if preference != "auto":
        dev = torch.device(preference)
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("device 'mps' requested but this PyTorch build cannot use the Apple GPU")
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but no CUDA/ROCm GPU is available")
        return dev
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dtype_from_str(name: str) -> torch.dtype:
    try:
        return DTYPES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}; choose from {sorted(DTYPES)}") from None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings are honest."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def memory_stats(device: torch.device) -> dict[str, float]:
    """Memory in GiB: tensors allocated on the device, what the driver holds, and peak process RSS."""
    gib = 2**30
    stats: dict[str, float] = {}
    if device.type == "mps":
        stats["allocated"] = torch.mps.current_allocated_memory() / gib
        stats["driver"] = torch.mps.driver_allocated_memory() / gib
    elif device.type == "cuda":
        stats["allocated"] = torch.cuda.memory_allocated(device) / gib
        stats["driver"] = torch.cuda.memory_reserved(device) / gib
        stats["peak"] = torch.cuda.max_memory_allocated(device) / gib
    # ru_maxrss is bytes on macOS, KiB on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["peak_rss"] = rss / gib if sys.platform == "darwin" else rss * 1024 / gib
    return stats


def format_memory(device: torch.device) -> str:
    return " ".join(f"{k}={v:.2f}G" for k, v in memory_stats(device).items())
