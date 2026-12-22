"""
src/generators/latent_dataset.py

Shared latent-space infrastructure for Phase 5 (A3) and Phases 6-7 (Diffusion / Flow).
Handles fold-isolated latent encoding, training-only normalization statistics,
denormalization, and decoding using frozen SpatialVAE3D checkpoints.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from src.generators.vae3d import SpatialVAE3D


class LatentNormalizer:
    """Per-channel (1, C, 1, 1, 1) mean/std computed strictly from fold training latents."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean = mean.view(1, -1, 1, 1, 1).float()
        self.std = std.view(1, -1, 1, 1, 1).float().clamp(min=1e-6)

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean.to(z.device)) / self.std.to(z.device)

    def denormalize(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.std.to(z_norm.device) + self.mean.to(z_norm.device)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "mean": [round(float(x), 6) for x in self.mean.view(-1).tolist()],
            "std": [round(float(x), 6) for x in self.std.view(-1).tolist()],
        }

    @classmethod
    def from_latents(cls, latents: torch.Tensor) -> "LatentNormalizer":
        # latents: (N, C, D, H, W)
        mean = latents.float().mean(dim=(0, 2, 3, 4))
        std = latents.float().std(dim=(0, 2, 3, 4), unbiased=False)
        return cls(mean, std)

    @classmethod
    def from_json(cls, path: Path) -> "LatentNormalizer":
        data = json.loads(path.read_text())
        return cls(torch.tensor(data["mean"]), torch.tensor(data["std"]))


class FoldLatentDataset(Dataset):
    """Dataset of pre-encoded fold-specific latent tensors + labels + provenance."""

    def __init__(self, pt_path: Path, normalize: bool = True, stats_path: Path | None = None):
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.latents: torch.Tensor = payload["latents"].float()
        self.labels: List[int] = list(payload["labels"])
        self.patient_ids: List[str] = list(payload["patient_ids"])
        self.volume_ids: List[str] = list(payload["volume_ids"])
        self.normalizer = LatentNormalizer.from_json(stats_path) if (normalize and stats_path is not None) else None

    def __len__(self) -> int:
        return self.latents.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        z = self.latents[idx]
        if self.normalizer is not None:
            z = self.normalizer.normalize(z.unsqueeze(0)).squeeze(0)
        return z, torch.tensor(float(self.labels[idx]), dtype=torch.float32), self.patient_ids[idx], self.volume_ids[idx]


def load_frozen_vae(checkpoint_path: Path, device: torch.device) -> SpatialVAE3D:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mcfg = ckpt["model_config"]
    model = SpatialVAE3D(
        in_channels=int(mcfg["in_channels"]),
        latent_channels=int(mcfg["latent_channels"]),
        base_channels=tuple(mcfg["base_channels"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model

