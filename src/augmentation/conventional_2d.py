"""Mild conventional 2D ultrasound data augmentation (A1)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def apply_conventional_2d(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """
    Apply mild, ultrasound-appropriate 2D transforms to (1, H, W) tensor in [0, 1]:
    - Rotation in [-10, +10] degrees
    - Isotropic scale in [0.95, 1.05]
    - Translation in [-5%, +5%]
    - Brightness/contrast jitter (+-10%)
    - Mild Gaussian noise (std <= 0.015)
    """
    if x.ndim != 3 or x.size(0) != 1:
        raise ValueError(f"Expected (1, H, W) tensor, got {tuple(x.shape)}")

    angle_rad = float(rng.uniform(-10.0, 10.0)) * np.pi / 180.0
    scale = float(rng.uniform(0.95, 1.05))
    tx = float(rng.uniform(-0.05, 0.05))
    ty = float(rng.uniform(-0.05, 0.05))

    cos_a = np.cos(angle_rad) / scale
    sin_a = np.sin(angle_rad) / scale
    theta = torch.tensor(
        [[[cos_a, -sin_a, tx], [sin_a, cos_a, ty]]],
        dtype=torch.float32,
        device=x.device,
    )
    grid = F.affine_grid(theta, size=(1, 1, x.size(1), x.size(2)), align_corners=False)
    out = F.grid_sample(
        x.unsqueeze(0).float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).squeeze(0)

    # Mild intensity jitter inside non-zero foreground
    fg = out > 0.0
    if bool(fg.any()):
        contrast = float(rng.uniform(0.90, 1.10))
        shift = float(rng.uniform(-0.05, 0.05))
        noise_std = float(rng.uniform(0.0, 0.015))
        noise = torch.from_numpy(rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)).to(out.device)
        vals = out[fg] * contrast + shift + noise[fg]
        out = out.clone()
        out[fg] = torch.clamp(vals, 0.0, 1.0)

    return torch.clamp(out, 0.0, 1.0)

