"""
src/utils/reproducibility.py

Deterministic seeding, git/file checksums, and hardware/environment metadata collection.
"""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import random
import subprocess
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn


def set_deterministic_seed(seed: int) -> None:
    """Sets Python, NumPy, and PyTorch seeds with deterministic cuDNN settings."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_commit_hash(repo_dir: Optional[Path] = None) -> str:
    """Returns current HEAD commit hash or 'untracked' if not a git repo."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "untracked"


def sha256_file(path: Path) -> str:
    """Computes SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_system_info(
    device: torch.device,
    model: Optional[nn.Module] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collects reproducible hardware, library, and runtime metadata."""
    info: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.platform(),
        "device": str(device),
        "nondeterministic_ops_note": "3D MaxPool backward and AMP fp16 reductions may introduce minor nondeterminism on CUDA.",
    }
    if model is not None:
        info["model_parameter_count"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        info["vram_total_mb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2)
    if extra:
        info.update(extra)
    return info

