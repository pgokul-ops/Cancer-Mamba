"""
src/generators/vae_trainer.py

Dedicated trainer for SpatialVAE3D with:
  - L1 reconstruction loss (mean per voxel)
  - Numerically stable FP32 KL divergence (mean per latent element)
  - Linear KL warmup schedule
  - AdamW, AMP mixed precision, gradient clipping, checkpointing & resume
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.generators.vae3d import SpatialVAE3D


def compute_vae_losses(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes normalized VAE losses:
      - recon_loss: mean L1 error per voxel
      - kl_loss: mean KL(q(z|x) || N(0, I)) per latent element (computed in FP32)
      - total_loss = recon_loss + beta * kl_loss
    """
    recon_loss = F.l1_loss(x_hat.float(), x.float(), reduction="mean")
    mu_f = mu.float()
    lv_f = logvar.float().clamp(-20.0, 20.0)
    kl_loss = -0.5 * torch.mean(1.0 + lv_f - mu_f.pow(2) - lv_f.exp())
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


class VAETrainer:
    def __init__(
        self,
        model: SpatialVAE3D,
        device: torch.device,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        kl_weight: float = 0.01,
        kl_warmup_steps: int = 200,
        use_amp: bool = True,
        max_grad_norm: float = 1.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.kl_weight = float(kl_weight)
        self.kl_warmup_steps = max(1, int(kl_warmup_steps))
        self.use_amp = use_amp and device.type == "cuda"
        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def current_beta(self, step: int) -> float:
        return self.kl_weight * min(1.0, float(step + 1) / float(self.kl_warmup_steps))

    def save_checkpoint(
        self,
        path: Path,
        step: int,
        epoch: int,
        history: List[Dict[str, Any]],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_config": self.model.get_config(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "step": step,
                "epoch": epoch,
                "history": history,
            },
            tmp,
        )
        tmp.replace(path)

    def load_checkpoint(self, path: Path) -> Tuple[int, int, List[Dict[str, Any]]]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        return int(ckpt["step"]), int(ckpt["epoch"]), list(ckpt["history"])

    def fit(
        self,
        train_loader: DataLoader,
        max_steps: int,
        checkpoint_path: Optional[Path] = None,
        resume: bool = True,
    ) -> Dict[str, Any]:
        step = 0
        epoch = 0
        history: List[Dict[str, Any]] = []
        if resume and checkpoint_path is not None and checkpoint_path.exists():
            step, epoch, history = self.load_checkpoint(checkpoint_path)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t0 = time.time()
        self.model.train()

        while step < max_steps:
            epoch += 1
            rec_vals, kl_vals, tot_vals, gn_vals = [], [], [], []
            mu_means, mu_stds = [], []

            for x, _y, _pids, _vids in train_loader:
                if step >= max_steps:
                    break
                x = x.to(self.device)
                beta = self.current_beta(step)
                self.optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    x_hat, mu, logvar = self.model(x)
                    loss, recon_l, kl_l = compute_vae_losses(x, x_hat, mu, logvar, beta)

                if torch.isnan(loss) or torch.isinf(loss):
                    raise RuntimeError(f"NaN/Inf VAE loss at step={step}")

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm))
                self.scaler.step(self.optimizer)
                self.scaler.update()

                step += 1
                rec_vals.append(float(recon_l.item()))
                kl_vals.append(float(kl_l.item()))
                tot_vals.append(float(loss.item()))
                gn_vals.append(gn)
                mu_means.append(float(mu.detach().mean().item()))
                mu_stds.append(float(mu.detach().std().item()))

            history.append({
                "epoch": epoch,
                "step": step,
                "beta": round(self.current_beta(max(0, step - 1)), 6),
                "recon_loss": round(float(np.mean(rec_vals)), 5),
                "kl_loss": round(float(np.mean(kl_vals)), 5),
                "total_loss": round(float(np.mean(tot_vals)), 5),
                "grad_norm": round(float(np.mean(gn_vals)), 4),
                "mu_mean": round(float(np.mean(mu_means)), 4),
                "mu_std": round(float(np.mean(mu_stds)), 4),
                "lr": self.optimizer.param_groups[0]["lr"],
            })

            if checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path, step, epoch, history)

        duration = round(time.time() - t0, 3)
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "steps": step,
            "epochs": epoch,
            "train_duration_sec": duration,
            "peak_vram_mb": peak_vram,
            "history": history,
        }

    @torch.no_grad()
    def evaluate_reconstruction(self, val_loader: DataLoader) -> Dict[str, Any]:
        """Evaluates MAE, MSE, PSNR, SSIM, KL, and per-channel latent variance."""
        self.model.eval()
        maes, mses, psnrs, ssims, kls = [], [], [], [], []
        mus = []
        t0 = time.time()
        n_vols = 0

        for x, _y, _pids, _vids in val_loader:
            x = x.to(self.device)
            n_vols += x.size(0)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                mu, logvar = self.model.encode(x)
                x_hat = self.model.decode(mu)
                _, recon_l, kl_l = compute_vae_losses(x, x_hat, mu, logvar, self.kl_weight)

            xf = x.float()
            xhf = x_hat.float()
            mse = float(F.mse_loss(xhf, xf, reduction="mean").item())
            psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))

            # Global 3D SSIM per sample
            c1, c2 = 0.01 ** 2, 0.03 ** 2
            for b in range(xf.size(0)):
                vx, vy = xf[b], xhf[b]
                ux, uy = vx.mean(), vy.mean()
                vx_v, vy_v = vx.var(unbiased=False), vy.var(unbiased=False)
                cov = ((vx - ux) * (vy - uy)).mean()
                ssim = float(((2 * ux * uy + c1) * (2 * cov + c2)) / ((ux**2 + uy**2 + c1) * (vx_v + vy_v + c2)))
                ssims.append(ssim)

            maes.append(float(recon_l.item()))
            mses.append(mse)
            psnrs.append(psnr)
            kls.append(float(kl_l.item()))
            mus.append(mu.detach().cpu().float())

        elapsed = max(1e-6, time.time() - t0)
        mu_cat = torch.cat(mus, dim=0)  # (N, C, 10, 10, 10)
        per_ch_var = mu_cat.var(dim=(0, 2, 3, 4), unbiased=False).tolist()

        return {
            "num_volumes": n_vols,
            "mae": round(float(np.mean(maes)), 5),
            "mse": round(float(np.mean(mses)), 6),
            "psnr_db": round(float(np.mean(psnrs)), 3),
            "ssim": round(float(np.mean(ssims)), 4),
            "kl_per_element": round(float(np.mean(kls)), 5),
            "latent_mean": round(float(mu_cat.mean().item()), 5),
            "latent_std": round(float(mu_cat.std().item()), 5),
            "per_channel_variance": [round(float(v), 5) for v in per_ch_var],
            "throughput_vols_per_sec": round(n_vols / elapsed, 2),
        }

