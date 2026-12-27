"""
Native 2D port of Cancer-Mamba's FlatMamba3D (models/flat_mamba.py).

Full-sequence Mamba over raster-order patch tokens (no windowing or token reduction):
  [B, 1, 224, 224] -> PatchEmbedding2D (patch_size=8 -> 784 tokens, d_model=128)
  -> 4 x MambaBlock(d_model=128, d_state=16, expand=1.5, d_conv=4, dropout=0.2)
  -> LayerNorm(128) -> [mean, max] pooling (B, 256)
  -> Linear(256, 128) -> GELU -> Dropout(0.2) -> Linear(128, num_classes).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from src.models.hierarchical_mamba_2d import MambaBlock, PatchEmbedding2D


class FlatMamba2D(nn.Module):
    """Native 2D port of Cancer-Mamba's FlatMamba3D."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        d_model: int = 128,
        n_layers: int = 4,
        patch_size: int = 8,
        image_shape: Tuple[int, int] = (224, 224),
        d_state: int = 16,
        expand: float = 1.5,
        d_conv: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding2D(
            in_channels=in_channels,
            d_model=d_model,
            patch_size=patch_size,
            image_shape=image_shape,
            add_pos_embed=True,
        )
        self.num_patches = self.patch_embed.num_patches
        self.layers = nn.ModuleList(
            [
                MambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    expand=expand,
                    d_conv=d_conv,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x, return_grid=False)  # (B, L, d_model)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.norm(tokens)
        pooled = torch.cat([tokens.mean(dim=1), tokens.max(dim=1).values], dim=-1)
        return self.classifier(pooled)

