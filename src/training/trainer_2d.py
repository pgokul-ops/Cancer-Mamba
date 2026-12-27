"""2D classifier trainer supporting AMP, Mixup, durable checkpointing, and resume."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.augmentation.mixup_2d import apply_mixup_2d, soft_cross_entropy_loss
from src.evaluation.metrics_5class import compute_5class_metrics
from src.utils.reproducibility import restore_rng_state, save_rng_state


class OVTrainer2D:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        use_amp: bool = True,
        max_grad_norm: float = 1.0,
        mixup_alpha: float = 0.0,
        mixup_seed: int = 42,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.use_amp = bool(use_amp and device.type == "cuda")
        self.max_grad_norm = max_grad_norm
        self.mixup_alpha = float(mixup_alpha)
        self.mixup_rng = np.random.default_rng(mixup_seed)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(
        self,
        train_loader: DataLoader,
        max_optimizer_steps: int,
        checkpoint_path: Optional[Path] = None,
        resume: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.time()
        step = 0
        epoch = 0
        seen_ids: List[str] = []
        loss_hist: List[float] = []

        if resume and checkpoint_path is not None and checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            step = int(ckpt["optimizer_step"])
            epoch = int(ckpt["epoch"])
            seen_ids = list(ckpt.get("seen_ids", []))
            loss_hist = list(ckpt.get("loss_hist", []))
            self.mixup_rng.bit_generator.state = ckpt["mixup_rng_state"]
            restore_rng_state(ckpt["rng_state"])

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        self.model.train()
        sampler = train_loader.sampler
        while step < max_optimizer_steps:
            if hasattr(sampler, "set_epoch_and_offset"):
                sampler.set_epoch_and_offset(epoch, 0)
            for x, y, img_ids, _ in train_loader:
                if step >= max_optimizer_steps:
                    break
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                seen_ids.extend(list(img_ids))

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    if self.mixup_alpha > 0.0:
                        xm, ym = apply_mixup_2d(x, y, self.mixup_alpha, num_classes=5, rng=self.mixup_rng)
                        logits = self.model(xm)
                        loss = soft_cross_entropy_loss(logits, ym)
                    else:
                        logits = self.model(x)
                        loss = self.criterion(logits, y)

                self.scaler.scale(loss).backward()
                if self.max_grad_norm > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                step += 1
                loss_hist.append(float(loss.detach().item()))
            epoch += 1

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scaler_state_dict": self.scaler.state_dict(),
                    "optimizer_step": step,
                    "epoch": epoch,
                    "seen_ids": seen_ids,
                    "loss_hist": loss_hist,
                    "mixup_rng_state": self.mixup_rng.bit_generator.state,
                    "rng_state": save_rng_state(),
                },
                checkpoint_path,
            )

        peak_vram = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2))
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "optimizer_steps": step,
            "epochs_started": epoch,
            "train_duration_sec": round(time.time() - t0, 2),
            "peak_vram_mb": round(peak_vram, 2),
            "final_train_loss": round(float(np.mean(loss_hist[-20:])), 6) if loss_hist else None,
            "total_sample_draws": len(seen_ids),
            "unique_samples_seen": len(set(seen_ids)),
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, Any]:
        self.model.eval()
        all_logits, all_y, all_ids = [], [], []
        for x, y, img_ids, _ in loader:
            x = x.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(x)
            all_logits.append(logits.detach().cpu().numpy())
            all_y.append(y.numpy())
            all_ids.extend(list(img_ids))

        logits_np = np.concatenate(all_logits, axis=0)
        y_np = np.concatenate(all_y, axis=0)
        metrics = compute_5class_metrics(y_np, logits_np)
        metrics["image_ids"] = all_ids
        metrics["y_true"] = y_np.tolist()
        metrics["logits"] = logits_np.tolist()
        return metrics

