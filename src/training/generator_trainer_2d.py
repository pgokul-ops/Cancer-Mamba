"""Trainers for SpatialVAE2D and conditional LatentDiffusion2D / RectifiedFlow2D with EMA."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


class VAETrainer2D:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        kl_weight: float = 1e-4,
        kl_warmup_steps: int = 500,
        use_amp: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.kl_weight = kl_weight
        self.kl_warmup_steps = kl_warmup_steps
        self.use_amp = bool(use_amp and device.type == "cuda")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(self, loader: DataLoader, max_steps: int, checkpoint_path: Optional[Path] = None) -> Dict[str, Any]:
        t0 = time.time()
        step = 0
        if checkpoint_path is not None and checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            step = int(ckpt["step"])

        self.model.train()
        last_losses: Dict[str, float] = {}
        while step < max_steps:
            for x, _, _, _ in loader:
                if step >= max_steps:
                    break
                x = x.to(self.device, non_blocking=True)
                w = self.kl_weight * min(1.0, float(step + 1) / float(max(1, self.kl_warmup_steps)))
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    out = self.model.loss_function(x, kl_weight=w)
                    loss = out["loss"]
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                step += 1
                last_losses = {
                    "loss": float(loss.detach().item()),
                    "recon": float(out["recon_loss"].item()),
                    "kl": float(out["kl_loss"].item()),
                }

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scaler_state_dict": self.scaler.state_dict(),
                    "step": step,
                },
                checkpoint_path,
            )
        return {"steps": step, "duration_sec": round(time.time() - t0, 2), **last_losses}


class LatentGenTrainer2D:
    """Shared EMA trainer for LatentDiffusion2D (A4) and RectifiedFlow2D (A5)."""

    def __init__(
        self,
        gen_model: nn.Module,
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.999,
        use_amp: bool = True,
    ) -> None:
        self.model = gen_model.to(device)
        self.ema_model = copy.deepcopy(self.model).to(device).eval()
        self.device = device
        self.ema_decay = ema_decay
        self.use_amp = bool(use_amp and device.type == "cuda")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(self, loader: DataLoader, max_steps: int, checkpoint_path: Optional[Path] = None) -> Dict[str, Any]:
        t0 = time.time()
        step = 0
        if checkpoint_path is not None and checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.ema_model.load_state_dict(ckpt["ema_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            step = int(ckpt["step"])

        self.model.train()
        last_loss = 0.0
        while step < max_steps:
            for z, y in loader:
                if step >= max_steps:
                    break
                z = z.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    loss = self.model.training_loss(z, y)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                update_ema(self.ema_model, self.model, self.ema_decay)
                step += 1
                last_loss = float(loss.detach().item())

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "ema_state_dict": self.ema_model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scaler_state_dict": self.scaler.state_dict(),
                    "step": step,
                },
                checkpoint_path,
            )
        return {"steps": step, "duration_sec": round(time.time() - t0, 2), "final_loss": round(last_loss, 6)}

