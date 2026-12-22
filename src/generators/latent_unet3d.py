"""
src/generators/latent_unet3d.py

Shared compact 3D conditional UNet backbone operating on (B, 8, 10, 10, 10)
normalized VAE latents. Supports continuous time conditioning t in [0, 1]
for reuse across Phase 6 (Latent Diffusion) and Phase 7 (Rectified Flow).
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous or discrete time t of shape (B,)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock3DCond(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, num_groups: int = 8):
        super().__init__()
        g_in = min(num_groups, in_ch)
        while in_ch % g_in != 0 and g_in > 1:
            g_in -= 1
        g_out = min(num_groups, out_ch)
        while out_ch % g_out != 0 and g_out > 1:
            g_out -= 1

        self.norm1 = nn.GroupNorm(g_in, in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(g_out, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class LatentUNet3D(nn.Module):
    """
    Compact 3D UNet for (B, 8, 10, 10, 10) latents:
      - Base channels: 32, multipliers [1, 2] -> 32 (10^3) <-> 64 (5^3)
      - Continuous time embedding + learned binary class embedding
      - Reusable identically in Phase 6 (DDPM/DDIM) and Phase 7 (Rectified Flow)
    """

    def __init__(
        self,
        latent_channels: int = 8,
        base_channels: int = 32,
        channel_mults: Tuple[int, int] = (1, 2),
        num_classes: int = 2,
        cond_dim: int = 128,
    ):
        super().__init__()
        c1 = base_channels * channel_mults[0]  # 32
        c2 = base_channels * channel_mults[1]  # 64
        self.latent_channels = latent_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.cond_dim = cond_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.class_emb = nn.Embedding(num_classes, cond_dim)

        self.in_conv = nn.Conv3d(latent_channels, c1, kernel_size=3, padding=1)
        self.enc1 = ResBlock3DCond(c1, c1, cond_dim)
        self.down = nn.Conv3d(c1, c1, kernel_size=3, stride=2, padding=1)  # 10 -> 5

        self.mid1 = ResBlock3DCond(c1, c2, cond_dim)
        self.mid2 = ResBlock3DCond(c2, c2, cond_dim)

        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)  # 5 -> 10
        self.dec1 = ResBlock3DCond(c2 + c1, c1, cond_dim)
        self.out_norm = nn.GroupNorm(min(8, c1), c1)
        self.out_conv = nn.Conv3d(c1, latent_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 8, 10, 10, 10) latent tensor
            t: (B,) continuous time in [0, 1] (or scaled timestep)
            y: (B,) integer class labels in {0, 1}
        """
        t_emb = self.time_mlp(sinusoidal_time_embedding(t * 1000.0, self.cond_dim))
        c_emb = self.class_emb(y.long())
        cond = t_emb + c_emb

        h0 = self.enc1(self.in_conv(x), cond)  # (B, 32, 10, 10, 10)
        h_down = self.down(h0)                   # (B, 32, 5, 5, 5)
        h_mid = self.mid2(self.mid1(h_down, cond), cond)  # (B, 64, 5, 5, 5)

        h_up = self.up(h_mid)                    # (B, 64, 10, 10, 10)
        if h_up.shape[2:] != h0.shape[2:]:
            h_up = F.interpolate(h_up, size=h0.shape[2:], mode="trilinear", align_corners=False)
        h_dec = self.dec1(torch.cat([h_up, h0], dim=1), cond)
        return self.out_conv(F.silu(self.out_norm(h_dec)))

    def get_config(self) -> Dict[str, object]:
        return {
            "latent_channels": self.latent_channels,
            "base_channels": self.base_channels,
            "channel_mults": list(self.channel_mults),
            "cond_dim": self.cond_dim,
            "param_count": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

