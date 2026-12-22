"""
src/augmentation/conventional.py

A0 (Identity) and A1 (Conventional 3D Augmentation) implementations.
All transforms are anatomically conservative and preserve (1, 80, 80, 80) shape
and [0.0, 1.0] intensity bounds.
"""

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.augmentation.base import BaseAugmentor


class IdentityAugmentor(BaseAugmentor):
    """A0: Original dataset without augmentation."""

    method_id = "A0"
    is_synthetic = False

    def apply(self, volume: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return volume.clone(), {"method": "identity"}


class Conventional3DAugmentor(BaseAugmentor):
    """
    A1: Anatomically conservative 3D spatial + intensity augmentation:
      - Random axial/coronal flips (W and/or H axes, never arbitrary 90-deg axis swaps)
      - Small in-plane rotation (+/- max_rot_deg) and 3D translation (+/- max_shift_vox)
      - Intensity gain/bias, gamma contrast, and mild Gaussian noise
    """

    method_id = "A1"
    is_synthetic = True

    def __init__(
        self,
        p_flip_w: float = 0.5,
        p_flip_h: float = 0.25,
        max_rot_deg: float = 10.0,
        max_shift_vox: float = 4.0,
        gain_range: Tuple[float, float] = (0.9, 1.1),
        bias_range: Tuple[float, float] = (-0.05, 0.05),
        gamma_range: Tuple[float, float] = (0.9, 1.1),
        noise_std_max: float = 0.02,
    ):
        self.p_flip_w = p_flip_w
        self.p_flip_h = p_flip_h
        self.max_rot_deg = max_rot_deg
        self.max_shift_vox = max_shift_vox
        self.gain_range = gain_range
        self.bias_range = bias_range
        self.gamma_range = gamma_range
        self.noise_std_max = noise_std_max

    def apply(self, volume: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if volume.ndim != 4 or volume.shape[0] != 1:
            raise ValueError(f"Expected (1, D, H, W) tensor, got {tuple(volume.shape)}")

        v = volume.clone().float()
        _, d, h, w = v.shape

        flip_w = bool(rng.random() < self.p_flip_w)
        flip_h = bool(rng.random() < self.p_flip_h)
        if flip_w:
            v = torch.flip(v, dims=[3])
        if flip_h:
            v = torch.flip(v, dims=[2])

        angle_deg = float(rng.uniform(-self.max_rot_deg, self.max_rot_deg))
        shift_z = float(rng.uniform(-self.max_shift_vox, self.max_shift_vox))
        shift_y = float(rng.uniform(-self.max_shift_vox, self.max_shift_vox))
        shift_x = float(rng.uniform(-self.max_shift_vox, self.max_shift_vox))

        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        tz = 2.0 * shift_z / max(1, d - 1)
        ty = 2.0 * shift_y / max(1, h - 1)
        tx = 2.0 * shift_x / max(1, w - 1)

        theta = torch.tensor(
            [[
                [cos_a, -sin_a, 0.0, tx],
                [sin_a,  cos_a, 0.0, ty],
                [0.0,    0.0,   1.0, tz],
            ]],
            dtype=torch.float32,
            device=v.device,
        )
        grid = F.affine_grid(theta, size=(1, 1, d, h, w), align_corners=False)
        v = F.grid_sample(v.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(0)

        gain = float(rng.uniform(*self.gain_range))
        bias = float(rng.uniform(*self.bias_range))
        gamma = float(rng.uniform(*self.gamma_range))
        noise_std = float(rng.uniform(0.0, self.noise_std_max))

        v = torch.clamp(v, 0.0, 1.0)
        v = torch.pow(v, gamma)
        v = v * gain + bias
        if noise_std > 0.0:
            noise_np = rng.normal(0.0, noise_std, size=tuple(v.shape)).astype(np.float32)
            v = v + torch.from_numpy(noise_np).to(v.device)
        v = torch.clamp(v, 0.0, 1.0)

        params = {
            "flip_w": flip_w,
            "flip_h": flip_h,
            "angle_deg": round(angle_deg, 3),
            "shift_vox": [round(shift_z, 3), round(shift_y, 3), round(shift_x, 3)],
            "gain": round(gain, 4),
            "bias": round(bias, 4),
            "gamma": round(gamma, 4),
            "noise_std": round(noise_std, 4),
        }
        return v, params


class OnlineTransformWrapper:
    """Deterministic-per-call wrapper for PyTorch Dataset `transform` argument."""

    def __init__(self, augmentor: BaseAugmentor, seed: int = 42):
        self.augmentor = augmentor
        self.rng = np.random.default_rng(seed)

    def __call__(self, volume: torch.Tensor) -> torch.Tensor:
        out, _ = self.augmentor.apply(volume, self.rng)
        return out

