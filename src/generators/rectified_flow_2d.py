"""Class-conditional 2D Latent Rectified Flow (A5): straight-path flow matching + Euler-50 / Heun."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RectifiedFlow2D(nn.Module):
    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def interpolate_path(
        self, z_noise: torch.Tensor, z_data: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_view = t.view(-1, 1, 1, 1)
        z_t = (1.0 - t_view) * z_noise + t_view * z_data
        target_v = z_data - z_noise
        return z_t, target_v

    def training_loss(self, z_data: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z_noise = torch.randn_like(z_data)
        t = torch.rand((z_data.size(0),), device=z_data.device, dtype=torch.float32)
        z_t, target_v = self.interpolate_path(z_noise, z_data, t)
        pred_v = self.net(z_t, t, y)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample_ode(
        self,
        num_samples: int,
        y: torch.Tensor,
        latent_shape: tuple[int, int, int] = (8, 28, 28),
        num_steps: int = 50,
        method: str = "euler",
        generator: Optional[torch.Generator] = None,
        z_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        params = list(self.parameters())
        device = params[0].device if params else (z_init.device if z_init is not None else y.device)
        y = y.to(device)
        z = (
            z_init.to(device)
            if z_init is not None
            else torch.randn((num_samples, *latent_shape), device=device, generator=generator)
        )
        dt = 1.0 / float(num_steps)

        for i in range(num_steps):
            t_cur = torch.full((num_samples,), float(i) * dt, device=device, dtype=torch.float32)
            v1 = self.net(z, t_cur, y)
            if method == "euler":
                z = z + dt * v1
            elif method == "heun":
                t_next = torch.full((num_samples,), float(i + 1) * dt, device=device, dtype=torch.float32)
                z_pred = z + dt * v1
                v2 = self.net(z_pred, t_next, y)
                z = z + 0.5 * dt * (v1 + v2)
            else:
                raise ValueError(f"Unknown ODE method: {method}")
        return z
