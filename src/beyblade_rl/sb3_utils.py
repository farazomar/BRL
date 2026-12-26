"""Stable-Baselines3 checkpoint helpers."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import PPO


def load_ppo(path: str | Path, **kwargs: Any) -> PPO:
    """Load an SB3 PPO .zip checkpoint safely across PyTorch versions.

    PyTorch 2.16+ raises ``PytorchStreamReader failed reading file
    .data/serialization_id`` when ``torch.load`` receives a
    ``zipfile.ZipExtFile`` directly (as SB3 2.9.2 does). Temporarily wrapping
    ``torch.load`` to buffer ``ZipExtFile`` entries in ``io.BytesIO`` avoids
    that incompatibility without altering checkpoint files or dependencies.
    """
    orig_load = torch.load

    def _compat_load(f: Any, *args: Any, **load_kwargs: Any) -> Any:
        if isinstance(f, zipfile.ZipExtFile):
            f = io.BytesIO(f.read())
        return orig_load(f, *args, **load_kwargs)

    torch.load = _compat_load  # type: ignore[assignment]
    try:
        return PPO.load(str(path), **kwargs)
    finally:
        torch.load = orig_load
