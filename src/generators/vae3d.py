"""
src/generators/vae3d.py

Lightweight fully convolutional 3D Variational Autoencoder (SpatialVAE3D)
for (B, 1, 80, 80, 80) normalized [0, 1] CT volumes.
Produces spatial latent tensors of shape (B, latent_channels, 10, 10, 10)
reusable by Phase 6 (Latent Diffusion) and Phase 7 (Rectified Flow).
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, num_groups: int = 8):
        super().__init__()
        groups = min(num_groups, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatialVAE3D(nn.Module):
    """
    Encoder: (B, 1, 80, 80, 80) -> 16 (40^3) -> 32 (20^3) -> 64 (10^3)
    Latent heads: mu, logvar of shape (B, latent_channels, 10, 10, 10)
    Decoder: (B, latent_channels, 10, 10, 10) -> 64 -> 32 (20^3) -> 16 (40^3) -> 1 (80^3) + Sigmoid
    """

    def __init__(self, in_channels: int = 1, latent_channels: int = 8, base_channels: Tuple[int, int, int] = (16, 32, 64)):
        super().__init__()
        c1, c2, c3 = base_channels
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.base_channels = base_channels

        self.encoder = nn.Sequential(
            ConvBlock3D(in_channels, c1, stride=2),  # 80 -> 40
            ConvBlock3D(c1, c2, stride=2),           # 40 -> 20
            ConvBlock3D(c2, c3, stride=2),           # 20 -> 10
        )
        self.conv_mu = nn.Conv3d(c3, latent_channels, kernel_size=3, padding=1)
        self.conv_logvar = nn.Conv3d(c3, latent_channels, kernel_size=3, padding=1)

        self.decoder_in = ConvBlock3D(latent_channels, c3, stride=1)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            ConvBlock3D(c3, c2, stride=1),  # 10 -> 20
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            ConvBlock3D(c2, c1, stride=1),  # 20 -> 40
        )
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            ConvBlock3D(c1, c1, stride=1),  # 40 -> 80
        )
        self.out_conv = nn.Conv3d(c1, in_channels, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.conv_mu(h)
        logvar = self.conv_logvar(h).clamp(-20.0, 20.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_in(z)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        return torch.sigmoid(self.out_conv(h))

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x)
        return self.decode(mu)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar

    def get_config(self) -> Dict[str, object]:
        return {
            "in_channels": self.in_channels,
            "latent_channels": self.latent_channels,
            "base_channels": list(self.base_channels),
            "latent_shape": [self.latent_channels, 10, 10, 10],
            "param_count": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

