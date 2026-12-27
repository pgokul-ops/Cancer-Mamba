"""Class-conditional 2D Latent U-Net shared in design by Latent Diffusion (A4) and Rectified Flow (A5)."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class CondResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = _gn(out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = _gn(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class LatentUNet2D(nn.Module):
    """Conditional 2D U-Net operating on (B, 8, 28, 28) spatial latents with continuous time t."""

    def __init__(
        self,
        latent_channels: int = 8,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2),
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        cond_dim = base_channels * 2
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(base_channels),
            nn.Linear(base_channels, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.class_emb = nn.Embedding(num_classes, cond_dim)

        c1 = base_channels * channel_mults[0]
        c2 = base_channels * channel_mults[1]

        self.in_conv = nn.Conv2d(latent_channels, c1, kernel_size=3, padding=1)
        self.enc1 = CondResBlock2D(c1, c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)  # 28 -> 14
        self.enc2 = CondResBlock2D(c1, c2, cond_dim)

        self.mid1 = CondResBlock2D(c2, c2, cond_dim)
        self.mid2 = CondResBlock2D(c2, c2, cond_dim)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")  # 14 -> 28
        self.dec2 = CondResBlock2D(c2 + c1, c1, cond_dim)
        self.dec1 = CondResBlock2D(c1 + c1, c1, cond_dim)
        self.out_norm = _gn(c1)
        self.out_conv = nn.Conv2d(c1, latent_channels, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(t) + self.class_emb(y.long())
        h0 = self.in_conv(z)
        h1 = self.enc1(h0, cond)
        h2 = self.enc2(self.down1(h1), cond)

        m = self.mid2(self.mid1(h2, cond), cond)
        u = self.up1(m)
        if u.shape[-2:] != h1.shape[-2:]:
            u = F.interpolate(u, size=h1.shape[-2:], mode="nearest")
        d2 = self.dec2(torch.cat([u, h1], dim=1), cond)
        d1 = self.dec1(torch.cat([d2, h0], dim=1), cond)
        return self.out_conv(F.silu(self.out_norm(d1)))

