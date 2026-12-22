"""
src/generators/rectified_flow.py

Single-stage Class-Conditional 3D Latent Rectified Flow (straight-path flow matching):
  - t = 0: standard Gaussian noise z_noise
  - t = 1: normalized training latent z_data
  - z_t = (1 - t) * z_noise + t * z_data
  - target_velocity = z_data - z_noise
  - Inference integrates dz/dt = v_theta(z, t, y) from t = 0 to t = 1 via Euler or Heun.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RectifiedFlow3D(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def interpolate_path(
        self, z_noise: torch.Tensor, z_data: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Straight-path interpolation:
          z_t = (1 - t) * z_noise + t * z_data
          target_velocity = z_data - z_noise
        """
        t_view = t.view(-1, 1, 1, 1, 1)
        z_t = (1.0 - t_view) * z_noise + t_view * z_data
        target_v = z_data - z_noise
        return z_t, target_v

    def training_loss(self, z_0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Velocity-prediction MSE loss on uniformly sampled t in [0, 1]."""
        b = z_0.size(0)
        z_noise = torch.randn_like(z_0)
        t = torch.rand((b,), device=z_0.device, dtype=torch.float32)
        z_t, target_v = self.interpolate_path(z_noise, z_0, t)
        v_pred = self.backbone(z_t, t, y)
        return F.mse_loss(v_pred.float(), target_v.float(), reduction="mean")

    @torch.no_grad()
    def sample_ode(
        self,
        num_samples: int,
        y: torch.Tensor,
        latent_shape: Tuple[int, int, int, int] = (8, 10, 10, 10),
        num_steps: int = 50,
        method: str = "euler",
        generator: Optional[torch.Generator] = None,
        z_init: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Any:
        """
        Integrates dz/dt = v_theta(z, t, y) from t = 0 to t = 1.
        Supports 'euler' (1 NFE/step) and 'heun' (2 NFE/step).
        """
        p = next(self.backbone.parameters(), None)
        device = p.device if p is not None else (z_init.device if z_init is not None else torch.device("cpu"))
        if z_init is not None:
            z = z_init.clone().to(device=device, dtype=torch.float32)
        else:
            z = torch.randn((num_samples, *latent_shape), device=device, generator=generator, dtype=torch.float32)
        y = y.to(device)

        dt = 1.0 / float(num_steps)
        nfe = 0
        step_max_abs: List[float] = []
        nan_steps = 0

        for k in range(num_steps):
            t_cur = float(k) * dt
            t_tensor = torch.full((num_samples,), t_cur, device=device, dtype=torch.float32)
            v1 = self.backbone(z, t_tensor, y).float()
            nfe += 1

            if method == "euler":
                z = z + dt * v1
            elif method == "heun":
                z_pred = z + dt * v1
                t_next = torch.full((num_samples,), float(k + 1) * dt, device=device, dtype=torch.float32)
                v2 = self.backbone(z_pred, t_next, y).float()
                nfe += 1
                z = z + 0.5 * dt * (v1 + v2)
            else:
                raise ValueError(f"Unknown ODE method: {method}")

            if torch.isnan(z).any() or torch.isinf(z).any():
                nan_steps += 1
            step_max_abs.append(round(float(z.abs().max().item()), 4))

        if return_diagnostics:
            diag = {
                "method": method,
                "num_steps": num_steps,
                "nfe": nfe,
                "nan_steps": nan_steps,
                "final_max_abs": step_max_abs[-1] if step_max_abs else 0.0,
                "peak_max_abs": max(step_max_abs) if step_max_abs else 0.0,
            }
            return z, diag
        return z

