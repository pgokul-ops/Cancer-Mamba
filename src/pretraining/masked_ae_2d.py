"""
Native 2D port of Cancer-Mamba's self-supervised masked pretraining:
  - PatchMasker2D (mask_ratio=0.45, strategy='hybrid')
  - HierarchicalMambaMAE2D (port of models/masked_autoencoder.py)
  - TinyCNN2DAutoencoder (port of models/cnn_autoencoder.py matched to TinyCNN2D 16/32/64/64)
  - load_pretrained_backbone_weights() for downstream fine-tuning without leaking classifier head.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.classifiers_2d import TinyCNN2D
from src.models.hierarchical_mamba_2d import HierarchicalMamba2D


def patchify_image(x: torch.Tensor, patch_size: int = 8) -> torch.Tensor:
    """(B, C, H, W) -> (B, (H/P)*(W/P), C*P*P)."""
    b, c, h, w = x.shape
    p = patch_size
    gy, gx = h // p, w // p
    x = x.view(b, c, gy, p, gx, p).permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.view(b, gy * gx, c * p * p)


def unpatchify_image(patches: torch.Tensor, patch_size: int = 8, image_shape: Tuple[int, int] = (224, 224), channels: int = 1) -> torch.Tensor:
    """(B, N, C*P*P) -> (B, C, H, W)."""
    b = patches.shape[0]
    p = patch_size
    gy, gx = image_shape[0] // p, image_shape[1] // p
    x = patches.view(b, gy, gx, channels, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.view(b, channels, image_shape[0], image_shape[1])


def mask_to_pixel_mask(mask: torch.Tensor, patch_size: int = 8, image_shape: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """(B, N) binary patch mask -> (B, 1, H, W) binary pixel mask."""
    b = mask.shape[0]
    gy, gx = image_shape[0] // patch_size, image_shape[1] // patch_size
    m = mask.view(b, 1, gy, 1, gx, 1).expand(b, 1, gy, patch_size, gx, patch_size).contiguous()
    return m.view(b, 1, image_shape[0], image_shape[1])


class PatchMasker2D(nn.Module):
    """2D patch masker supporting 'random', 'block', and 'hybrid' (50% random / 50% window-block)."""

    def __init__(
        self,
        image_shape: Tuple[int, int] = (224, 224),
        patch_size: int = 8,
        window_size: int = 2,
        mask_ratio: float = 0.45,
        strategy: str = "hybrid",
    ) -> None:
        super().__init__()
        self.image_shape = image_shape
        self.patch_size = patch_size
        self.window_size = window_size
        self.mask_ratio = mask_ratio
        self.strategy = strategy
        self.grid_size = (image_shape[0] // patch_size, image_shape[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

    @torch.no_grad()
    def forward(self, batch_size: int, device: torch.device, mask_ratio: float | None = None) -> torch.Tensor:
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        gy, gx = self.grid_size
        n_mask = max(1, int(round(self.num_patches * ratio)))
        mask = torch.zeros(batch_size, self.num_patches, device=device, dtype=torch.float32)

        for i in range(batch_size):
            use_block = (self.strategy == "block") or (self.strategy == "hybrid" and (i % 2 == 1))
            if use_block and gy % self.window_size == 0 and gx % self.window_size == 0:
                w = self.window_size
                sy, sx = gy // w, gx // w
                nw = sy * sx
                nw_mask = max(1, int(round(nw * ratio)))
                perm_w = torch.randperm(nw, device=device)[:nw_mask]
                w_mask = torch.zeros(nw, device=device, dtype=torch.float32)
                w_mask[perm_w] = 1.0
                grid_m = w_mask.view(sy, sx, 1, 1).expand(sy, sx, w, w).permute(0, 2, 1, 3).contiguous()
                mask[i] = grid_m.view(-1)
            else:
                perm = torch.randperm(self.num_patches, device=device)[:n_mask]
                mask[i, perm] = 1.0
        return mask


class MambaDecoderBlock2D(nn.Module):
    """Lightweight 2D spatial refinement block (port of Cancer-Mamba MambaDecoderBlock3D)."""

    def __init__(self, d_dec: int = 64) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(d_dec, d_dec, kernel_size=3, padding=1, groups=d_dec)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=d_dec)
        self.act = nn.GELU()
        self.pwconv = nn.Conv2d(d_dec, d_dec, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pwconv(self.act(self.norm(self.dwconv(x))))


class HierarchicalMambaMAE2D(nn.Module):
    """Native 2D port of Cancer-Mamba's HierarchicalMambaMAE."""

    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 128,
        d_dec: int = 64,
        patch_size: int = 8,
        image_shape: Tuple[int, int] = (224, 224),
        window_size: int = 2,
        local_layers: int = 2,
        global_layers: int = 2,
        token_reduction: str = "learned_proj",
        mask_ratio: float = 0.45,
        mask_strategy: str = "hybrid",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.image_shape = image_shape
        self.window_size = window_size
        self.d_dec = d_dec
        self.pixels_per_patch = in_channels * patch_size * patch_size

        self.encoder = HierarchicalMamba2D(
            in_channels=in_channels,
            num_classes=5,
            d_model=d_model,
            patch_size=patch_size,
            image_shape=image_shape,
            window_size=window_size,
            local_layers=local_layers,
            global_layers=global_layers,
            token_reduction=token_reduction,
        )
        self.grid_size = self.encoder.patch_embed.grid_size
        self.window_grid = (self.grid_size[0] // window_size, self.grid_size[1] // window_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        self.masker = PatchMasker2D(
            image_shape=image_shape,
            patch_size=patch_size,
            window_size=window_size,
            mask_ratio=mask_ratio,
            strategy=mask_strategy,
        )
        self.decoder_proj = nn.Linear(d_model, (window_size ** 2) * d_dec)
        self.decoder_blocks = nn.Sequential(
            MambaDecoderBlock2D(d_dec=d_dec),
            MambaDecoderBlock2D(d_dec=d_dec),
        )
        self.recon_head = nn.Linear(d_dec, self.pixels_per_patch)

    def forward_encoder(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        grid_tokens = self.encoder.patch_embed(x, return_grid=True)
        mask_grid = mask.view(b, self.grid_size[0], self.grid_size[1], 1)
        masked_grid = grid_tokens * (1.0 - mask_grid) + self.mask_token * mask_grid
        local_tokens = self.encoder.local_stage(masked_grid)
        regional_tokens = self.encoder.token_reduction(local_tokens)
        return self.encoder.norm(self.encoder.global_stage(regional_tokens))

    def forward_decoder(self, regional_tokens: torch.Tensor) -> torch.Tensor:
        b = regional_tokens.shape[0]
        w = self.window_size
        sy, sx = self.window_grid
        dec = self.decoder_proj(regional_tokens).view(b, sy, sx, w, w, self.d_dec)
        dec = dec.permute(0, 5, 1, 3, 2, 4).contiguous().view(b, self.d_dec, self.grid_size[0], self.grid_size[1])
        dec = self.decoder_blocks(dec)
        dec = dec.permute(0, 2, 3, 1).contiguous().view(b, self.grid_size[0] * self.grid_size[1], self.d_dec)
        return torch.sigmoid(self.recon_head(dec))

    def forward(self, x: torch.Tensor, mask_ratio: float | None = None) -> Dict[str, torch.Tensor]:
        mask = self.masker(x.shape[0], x.device, mask_ratio=mask_ratio)
        regional_tokens = self.forward_encoder(x, mask)
        pred_patches = self.forward_decoder(regional_tokens)
        target_patches = patchify_image(x, self.patch_size)
        m_bool = mask > 0.5
        loss = F.smooth_l1_loss(pred_patches[m_bool], target_patches[m_bool], beta=0.05)
        loss_all = F.smooth_l1_loss(pred_patches, target_patches, beta=0.05)
        recon_img = unpatchify_image(pred_patches, self.patch_size, self.image_shape, self.in_channels)
        return {"loss": loss, "loss_all": loss_all, "recon_image": recon_img, "mask": mask}


class TinyCNN2DAutoencoder(nn.Module):
    """Native 2D port of TinyCNN3DAutoencoder matched to TinyCNN2D (16/32/64/64)."""

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 8,
        image_shape: Tuple[int, int] = (224, 224),
        mask_ratio: float = 0.45,
        mask_strategy: str = "hybrid",
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.image_shape = image_shape
        self.encoder = TinyCNN2D(in_channels=in_channels, num_classes=5, dropout=0.3)
        self.backbone = nn.Sequential(*list(self.encoder.features.children())[:-1])  # -> (B, 64, 28, 28)
        self.masker = PatchMasker2D(
            image_shape=image_shape,
            patch_size=patch_size,
            window_size=2,
            mask_ratio=mask_ratio,
            strategy=mask_strategy,
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2),
            nn.Conv2d(16, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, mask_ratio: float | None = None) -> Dict[str, torch.Tensor]:
        mask = self.masker(x.shape[0], x.device, mask_ratio=mask_ratio)
        pix_mask = mask_to_pixel_mask(mask, self.patch_size, self.image_shape)
        x_masked = x * (1.0 - pix_mask)
        feat = self.backbone(x_masked)
        recon = self.decoder(feat)
        m_bool = pix_mask > 0.5
        loss = F.smooth_l1_loss(recon[m_bool], x[m_bool], beta=0.05)
        loss_all = F.smooth_l1_loss(recon, x, beta=0.05)
        return {"loss": loss, "loss_all": loss_all, "recon_image": recon, "mask": mask}


def load_pretrained_backbone_weights(model: nn.Module, encoder_state_dict: Dict[str, torch.Tensor], arch_family: str) -> None:
    """Copy pretrained encoder backbone weights into a downstream classifier, keeping its classifier head untouched."""
    if arch_family == "mamba":
        backbone_prefixes = ("patch_embed.", "local_stage.", "token_reduction.", "global_stage.", "norm.")
        filtered = {k: v for k, v in encoder_state_dict.items() if k.startswith(backbone_prefixes)}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        non_cls_missing = [k for k in missing if not k.startswith("classifier.")]
        if non_cls_missing or unexpected:
            raise RuntimeError(f"Mamba backbone transfer mismatch: missing={non_cls_missing}, unexpected={unexpected}")
    elif arch_family == "cnn":
        filtered = {k: v for k, v in encoder_state_dict.items() if k.startswith("features.")}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        non_cls_missing = [k for k in missing if not k.startswith("classifier.")]
        if non_cls_missing or unexpected:
            raise RuntimeError(f"CNN backbone transfer mismatch: missing={non_cls_missing}, unexpected={unexpected}")
    else:
        raise ValueError(f"Unknown arch_family: {arch_family}")

