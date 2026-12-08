"""Device selection, reproducibility, checkpoint and I/O helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def available_devices() -> list[str]:
    """List every device this machine can train on, e.g. ['cpu', 'cuda:0', 'mps']."""
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def select_device(requested: str = "auto") -> torch.device:
    """Resolve a user device string into a `torch.device`.

    * ``auto``   -> first CUDA GPU, else Apple Metal GPU (MPS), else CPU
    * ``cuda``   -> ``cuda:0``
    * ``cuda:N`` -> the N-th NVIDIA GPU (validated)
    * ``mps``    -> Apple Metal GPU
    * ``cpu``
    """
    requested = requested.strip().lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{requested}' requested but CUDA is not available. "
                f"Available devices: {available_devices()}"
            )
        index = int(requested.split(":", 1)[1]) if ":" in requested else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"GPU index {index} out of range: this machine has "
                f"{torch.cuda.device_count()} CUDA device(s)."
            )
        return torch.device(f"cuda:{index}")

    if requested == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise RuntimeError(f"MPS is not available. Available devices: {available_devices()}")
        return torch.device("mps")

    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unknown device '{requested}'. Use auto, cpu, cuda, cuda:N or mps.")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        return f"{device} ({props.name}, {props.total_memory / 1024**3:.1f} GB)"
    if device.type == "mps":
        return "mps (Apple Metal GPU)"
    return f"cpu ({os.cpu_count()} logical cores)"


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Load a checkpoint written by `train.py`.

    Tensors are always loaded onto the CPU (some devices, e.g. Apple MPS, cannot hold float64 tensors);
    `model.load_state_dict` then copies the weights onto whatever device the model lives on.
    `device` is kept for backwards compatibility and ignored."""
    del device
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)
