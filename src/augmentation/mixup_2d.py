"""2D batch Mixup (A2) for 5-class classification."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def apply_mixup_2d(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
    num_classes: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mix (B, 1, H, W) images and one-hot (B, C) targets using Beta(alpha, alpha)."""
    y_oh = F.one_hot(y.long(), num_classes=num_classes).float()
    if alpha <= 0.0 or x.size(0) < 2:
        return x, y_oh
    lam = float(rng.beta(alpha, alpha))
    perm = torch.from_numpy(rng.permutation(x.size(0))).to(x.device)
    mixed_x = lam * x + (1.0 - lam) * x[perm]
    mixed_y = lam * y_oh + (1.0 - lam) * y_oh[perm]
    return mixed_x, mixed_y


def soft_cross_entropy_loss(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()

