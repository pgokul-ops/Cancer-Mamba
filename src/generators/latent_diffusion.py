"""
src/generators/latent_diffusion.py

Class-conditional 3D Denoising Diffusion Probabilistic Model (DDPM) with
1,000 timesteps, cosine noise schedule, epsilon-prediction MSE loss, and
deterministic 50-step DDIM (eta=0) sampling on normalized VAE latents.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_alpha_bar_schedule(num_timesteps: int = 1000, s: float = 0.008) -> torch.Tensor:
    steps = num_timesteps + 1
    t = torch.linspace(0, num_timesteps, steps, dtype=torch.float64) / num_timesteps
    alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clamp(betas, min=1e-5, max=0.999)
    return torch.cumprod(1.0 - betas, dim=0).float()


class LatentDiffusion3D(nn.Module):
    def __init__(self, backbone: nn.Module, num_timesteps: int = 1000):
        super().__init__()
        self.backbone = backbone
        self.num_timesteps = num_timesteps
        alpha_bars = cosine_alpha_bar_schedule(num_timesteps)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def q_sample(self, z_0: torch.Tensor, t_idx: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward noising: z_t = sqrt(alpha_bar_t) * z_0 + sqrt(1 - alpha_bar_t) * eps."""
        s1 = self.sqrt_alpha_bars[t_idx][:, None, None, None, None]
        s2 = self.sqrt_one_minus_alpha_bars[t_idx][:, None, None, None, None]
        return s1 * z_0 + s2 * noise

    def training_loss(self, z_0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b = z_0.size(0)
        t_idx = torch.randint(0, self.num_timesteps, (b,), device=z_0.device, dtype=torch.long)
        noise = torch.randn_like(z_0)
        z_t = self.q_sample(z_0, t_idx, noise)
        t_cont = t_idx.float() / float(self.num_timesteps - 1)
        eps_pred = self.backbone(z_t, t_cont, y)
        return F.mse_loss(eps_pred.float(), noise.float(), reduction="mean")

    @torch.no_grad()
    def ddim_sample(
        self,
        num_samples: int,
        y: torch.Tensor,
        latent_shape: Tuple[int, int, int, int] = (8, 10, 10, 10),
        num_steps: int = 50,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Deterministic DDIM sampling (eta=0) from Gaussian noise."""
        device = self.alpha_bars.device
        z = torch.randn((num_samples, *latent_shape), device=device, generator=generator, dtype=torch.float32)
        y = y.to(device)

        step_indices = torch.linspace(self.num_timesteps - 1, 0, num_steps, dtype=torch.long, device=device)
        for i in range(num_steps):
            t_cur = int(step_indices[i].item())
            t_cont = torch.full((num_samples,), float(t_cur) / float(self.num_timesteps - 1), device=device)
            eps_pred = self.backbone(z, t_cont, y).float()

            ab_cur = self.alpha_bars[t_cur]
            z0_pred = (z - torch.sqrt(1.0 - ab_cur) * eps_pred) / torch.sqrt(ab_cur)
            z0_pred = z0_pred.clamp(-5.0, 5.0)

            if i == num_steps - 1:
                z = z0_pred
                break

            t_prev = int(step_indices[i + 1].item())
            ab_prev = self.alpha_bars[t_prev]
            sigma = eta * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_cur) * (1.0 - ab_cur / ab_prev))
            dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma ** 2, min=0.0)) * eps_pred
            noise = torch.randn_like(z) if eta > 0.0 else 0.0
            z = torch.sqrt(ab_prev) * z0_pred + dir_xt + sigma * noise

        return z

