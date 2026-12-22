"""
src/augmentation/mixup.py

A2: 3D Mixup training-time regularization interface.
Note: Mixup is treated strictly as a training-time regularization method with soft labels,
NOT as clinically validated synthetic patient generation.
"""

from typing import Tuple

import numpy as np
import torch


class Mixup3D:
    def __init__(self, alpha: float = 0.2, seed: int = 42):
        if alpha <= 0.0:
            raise ValueError("alpha must be > 0 for Mixup3D")
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        if batch_size < 2:
            return x, y
        lam = float(self.rng.beta(self.alpha, self.alpha))
        perm = torch.randperm(batch_size, device=x.device)
        mixed_x = lam * x + (1.0 - lam) * x[perm]
        mixed_y = lam * y + (1.0 - lam) * y[perm]
        return mixed_x, mixed_y

