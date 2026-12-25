"""Lightweight 2D spatial Variational Autoencoder: (B, 1, 224, 224) -> (B, 8, 28, 28)."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _gn(ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            _gn(ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SpatialVAE2D(nn.Module):
    """Fully convolutional 2D spatial VAE preserving (B, latent_channels, 28, 28) structure."""

    def __init__(self, in_channels: int = 1, latent_channels: int = 8) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        # 224 -> 112 -> 56 -> 28
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            ResBlock2D(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            ResBlock2D(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            ResBlock2D(128),
            _gn(128),
            nn.SiLU(),
        )
        self.conv_mu = nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)
        self.conv_logvar = nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)

        self.decoder_in = nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1)
        # 28 -> 56 -> 112 -> 224
        self.decoder = nn.Sequential(
            ResBlock2D(128),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            ResBlock2D(64),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            ResBlock2D(32),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            _gn(16),
            nn.SiLU(),
            nn.Conv2d(16, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.conv_mu(h)
        logvar = torch.clamp(self.conv_logvar(h), min=-20.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.decoder_in(z))

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x)
        return self.decode(mu)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z

    def loss_function(self, x: torch.Tensor, kl_weight: float = 1e-4) -> Dict[str, torch.Tensor]:
        x_hat, mu, logvar, _ = self.forward(x)
        recon = F.l1_loss(x_hat, x, reduction="mean")
        # Mean KL per latent element in float32 for AMP stability
        mu_f, lv_f = mu.float(), logvar.float()
        kl = -0.5 * torch.mean(1.0 + lv_f - mu_f.pow(2) - lv_f.exp())
        total = recon + kl_weight * kl
        return {"loss": total, "recon_loss": recon.detach(), "kl_loss": kl.detach()}

