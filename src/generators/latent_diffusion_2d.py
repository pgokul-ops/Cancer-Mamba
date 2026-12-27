"""Class-conditional 2D Latent Diffusion (A4): cosine schedule, epsilon-prediction, DDIM-50."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-4, 0.9999).float()


class LatentDiffusion2D(nn.Module):
    def __init__(self, net: nn.Module, num_timesteps: int = 1000) -> None:
        super().__init__()
        self.net = net
        self.num_timesteps = num_timesteps
        betas = cosine_beta_schedule(num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def training_loss(self, z0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b = z0.size(0)
        t_idx = torch.randint(0, self.num_timesteps, (b,), device=z0.device, dtype=torch.long)
        noise = torch.randn_like(z0)
        sa = self.sqrt_alphas_cumprod[t_idx].view(-1, 1, 1, 1)
        so = self.sqrt_one_minus_alphas_cumprod[t_idx].view(-1, 1, 1, 1)
        zt = sa * z0 + so * noise
        t_cont = t_idx.float() / float(self.num_timesteps - 1)
        pred_eps = self.net(zt, t_cont, y)
        return F.mse_loss(pred_eps, noise)

    @torch.no_grad()
    def ddim_sample(
        self,
        num_samples: int,
        y: torch.Tensor,
        latent_shape: tuple[int, int, int] = (8, 28, 28),
        num_steps: int = 50,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        z0_clip: float = 5.0,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        y = y.to(device)
        z = torch.randn((num_samples, *latent_shape), device=device, generator=generator)
        step_indices = torch.linspace(self.num_timesteps - 1, 0, num_steps, dtype=torch.long, device=device)

        for i in range(len(step_indices)):
            t_cur = int(step_indices[i].item())
            t_cont = torch.full((num_samples,), float(t_cur) / float(self.num_timesteps - 1), device=device)
            eps = self.net(z, t_cont, y)
            a_cur = self.alphas_cumprod[t_cur]
            pred_z0 = (z - torch.sqrt(1.0 - a_cur) * eps) / torch.sqrt(a_cur)
            if z0_clip > 0:
                pred_z0 = torch.clamp(pred_z0, -z0_clip, z0_clip)

            if i == len(step_indices) - 1:
                z = pred_z0
                break
            t_next = int(step_indices[i + 1].item())
            a_next = self.alphas_cumprod[t_next]
            sigma = eta * torch.sqrt((1.0 - a_next) / (1.0 - a_cur) * (1.0 - a_cur / a_next))
            dir_zt = torch.sqrt(torch.clamp(1.0 - a_next - sigma ** 2, min=0.0)) * eps
            noise = torch.randn(z.shape, device=device, generator=generator) if eta > 0 else 0.0
            z = torch.sqrt(a_next) * pred_z0 + dir_zt + sigma * noise

        return z

