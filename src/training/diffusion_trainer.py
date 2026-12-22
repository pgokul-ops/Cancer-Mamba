"""
src/training/diffusion_trainer.py

Trainer for LatentDiffusion3D with AdamW, AMP, gradient clipping,
EMA weights (decay=0.999), and full checkpointing & resume.
"""

import copy
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.generators.latent_diffusion import LatentDiffusion3D


class DiffusionTrainer:
    def __init__(
        self,
        diffusion: LatentDiffusion3D,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.999,
        use_amp: bool = True,
        max_grad_norm: float = 1.0,
    ):
        self.diffusion = diffusion.to(device)
        self.device = device
        self.ema_decay = float(ema_decay)
        self.use_amp = use_amp and device.type == "cuda"
        self.max_grad_norm = max_grad_norm

        self.ema_backbone = copy.deepcopy(self.diffusion.backbone).to(device)
        self.ema_backbone.eval()
        for p in self.ema_backbone.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.diffusion.backbone.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    @torch.no_grad()
    def _update_ema(self) -> None:
        for p_ema, p_cur in zip(self.ema_backbone.parameters(), self.diffusion.backbone.parameters()):
            p_ema.data.mul_(self.ema_decay).add_(p_cur.data, alpha=1.0 - self.ema_decay)

    def _capture_rng(self) -> Dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def _restore_rng(self, st: Optional[Dict[str, Any]]) -> None:
        if not st:
            return
        random.setstate(st["python"])
        np.random.set_state(st["numpy"])
        torch.set_rng_state(st["torch"].cpu())
        if st.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])

    def save_checkpoint(self, path: Path, step: int, epoch: int, history: List[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "backbone_state_dict": self.diffusion.backbone.state_dict(),
                "ema_backbone_state_dict": self.ema_backbone.state_dict(),
                "backbone_config": self.diffusion.backbone.get_config(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "step": step,
                "epoch": epoch,
                "rng_state": self._capture_rng(),
                "history": history,
            },
            tmp,
        )
        tmp.replace(path)

    def load_checkpoint(self, path: Path) -> Tuple[int, int, List[Dict[str, Any]]]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.diffusion.backbone.load_state_dict(ckpt["backbone_state_dict"])
        self.ema_backbone.load_state_dict(ckpt["ema_backbone_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self._restore_rng(ckpt.get("rng_state"))
        return int(ckpt["step"]), int(ckpt["epoch"]), list(ckpt["history"])

    @torch.no_grad()
    def evaluate_loss(self, loader: DataLoader, use_ema: bool = True) -> float:
        orig_bb = self.diffusion.backbone
        if use_ema:
            self.diffusion.backbone = self.ema_backbone
        self.diffusion.backbone.eval()
        losses = []
        for z, y, _p, _v in loader:
            z = z.to(self.device)
            y = y.to(self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                losses.append(float(self.diffusion.training_loss(z, y).item()))
        self.diffusion.backbone = orig_bb
        return round(float(np.mean(losses)), 6)

    def fit(
        self,
        train_loader: DataLoader,
        max_steps: int,
        val_loader: Optional[DataLoader] = None,
        eval_every: int = 500,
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
        while step < max_steps:
            epoch += 1
            self.diffusion.backbone.train()
            ep_losses, ep_gnorms = [], []

            for z, y, _p, _v in train_loader:
                if step >= max_steps:
                    break
                z = z.to(self.device)
                y = y.to(self.device)
                self.optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    loss = self.diffusion.training_loss(z, y)

                if torch.isnan(loss) or torch.isinf(loss):
                    raise RuntimeError(f"NaN/Inf diffusion loss at step={step}")

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                gn = float(torch.nn.utils.clip_grad_norm_(self.diffusion.backbone.parameters(), self.max_grad_norm))
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self._update_ema()

                step += 1
                ep_losses.append(float(loss.item()))
                ep_gnorms.append(gn)

                if val_loader is not None and (step % eval_every == 0 or step == max_steps):
                    vloss = self.evaluate_loss(val_loader, use_ema=True)
                    history.append({
                        "step": step,
                        "epoch": epoch,
                        "train_loss": round(float(np.mean(ep_losses)), 6),
                        "val_loss_ema": vloss,
                        "grad_norm": round(float(np.mean(ep_gnorms)), 4),
                        "lr": self.optimizer.param_groups[0]["lr"],
                    })
                    self.diffusion.backbone.train()

            if val_loader is None and ep_losses:
                history.append({
                    "step": step,
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(ep_losses)), 6),
                    "grad_norm": round(float(np.mean(ep_gnorms)), 4),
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
            "throughput_samples_per_sec": round((step * (train_loader.batch_size or 1)) / max(1e-6, duration), 1),
            "peak_vram_mb": peak_vram,
            "history": history,
        }

