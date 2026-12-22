"""
src/augmentation/mixup.py

A2: Controlled 3D Volumetric Mixup training-time regularization.
Note: Mixup is treated strictly as a training-time regularization method with soft labels,
NOT as clinically validated synthetic patient generation.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import torch


class Mixup3D:
    """
    Standard Mixup: linear interpolation between complete 3D input tensors and
    their corresponding binary labels using lambda ~ Beta(alpha, alpha) and
    a reproducible within-batch permutation.
    """

    def __init__(self, alpha: float = 0.2, seed: int = 42):
        if alpha <= 0.0:
            raise ValueError("alpha must be > 0 for Mixup3D")
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.reset_diagnostics()

    def reset_diagnostics(self) -> None:
        self.lambdas: List[float] = []
        self.total_pairs: int = 0
        self.same_class_pairs: int = 0
        self.cross_class_pairs: int = 0
        self.self_pairs: int = 0

    def get_state(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "lambdas": list(self.lambdas),
            "total_pairs": self.total_pairs,
            "same_class_pairs": self.same_class_pairs,
            "cross_class_pairs": self.cross_class_pairs,
            "self_pairs": self.self_pairs,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        self.rng.bit_generator.state = state["rng_state"]
        self.lambdas = list(state.get("lambdas", []))
        self.total_pairs = int(state.get("total_pairs", 0))
        self.same_class_pairs = int(state.get("same_class_pairs", 0))
        self.cross_class_pairs = int(state.get("cross_class_pairs", 0))
        self.self_pairs = int(state.get("self_pairs", 0))

    def get_diagnostics(self) -> Dict[str, Any]:
        n = max(1, self.total_pairs)
        lam_arr = np.array(self.lambdas, dtype=float) if self.lambdas else np.array([0.0])
        return {
            "alpha": self.alpha,
            "num_batches": len(self.lambdas),
            "total_pairs": self.total_pairs,
            "same_class_fraction": round(self.same_class_pairs / n, 4),
            "cross_class_fraction": round(self.cross_class_pairs / n, 4),
            "self_pair_fraction": round(self.self_pairs / n, 4),
            "lambda_mean": round(float(np.mean(lam_arr)), 4),
            "lambda_std": round(float(np.std(lam_arr)), 4),
            "lambda_min": round(float(np.min(lam_arr)), 4),
            "lambda_max": round(float(np.max(lam_arr)), 4),
            "lambdas": [round(x, 5) for x in self.lambdas],
        }

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        if batch_size < 2:
            return x, y

        lam = float(self.rng.beta(self.alpha, self.alpha))
        perm_np = self.rng.permutation(batch_size)
        perm = torch.from_numpy(perm_np).to(device=x.device, dtype=torch.long)

        # Track pairing diagnostics on original binary labels
        y_flat = y.detach().cpu().view(-1).round().to(torch.long).numpy()
        for i in range(batch_size):
            j = int(perm_np[i])
            self.total_pairs += 1
            if i == j:
                self.self_pairs += 1
            if y_flat[i] == y_flat[j]:
                self.same_class_pairs += 1
            else:
                self.cross_class_pairs += 1
        self.lambdas.append(lam)

        mixed_x = lam * x + (1.0 - lam) * x[perm]
        mixed_y = lam * y + (1.0 - lam) * y[perm]
        return mixed_x, mixed_y
