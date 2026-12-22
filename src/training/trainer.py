"""
src/training/trainer.py

Fixed-optimizer-update-budget trainer for OV-Augment, supporting:
  - Mixed precision (AMP) + GradScaler + gradient accumulation + optional LR scheduler
  - Fixed max_optimizer_steps (fair comparison across dataset expansion factors)
  - Full checkpoint saving & interrupted-training resume (weights, optimizer, scheduler,
    scaler, optimizer_step, RNG states, and intra-epoch batch cursor)
  - Peak VRAM, training duration, and inference duration tracking
"""

from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import evaluate_predictions


class OVTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: Optional[float] = 0.6,
        use_amp: bool = True,
        grad_accum_steps: int = 1,
        max_grad_norm: float = 1.0,
        scheduler: Optional[Any] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.use_amp = use_amp and device.type == "cuda"
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler

        if pos_weight is not None:
            wt = torch.tensor([pos_weight], device=device, dtype=torch.float32)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=wt)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _capture_rng_state(self) -> Dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def _restore_rng_state(self, rng_state: Optional[Dict[str, Any]]) -> None:
        if not rng_state:
            return
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"].cpu())
        if rng_state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["cuda"]])

    def save_checkpoint(
        self,
        path: Path,
        optimizer_step: int,
        epoch: int,
        batch_cursor: int,
        accum_count: int,
        history: List[Dict[str, Any]],
        batch_transform: Optional[Any] = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".pt.tmp")
        bt_state = batch_transform.get_state() if (batch_transform is not None and hasattr(batch_transform, "get_state")) else None
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                "scaler_state_dict": self.scaler.state_dict(),
                "optimizer_step": optimizer_step,
                "epoch": epoch,
                "batch_cursor": batch_cursor,
                "accum_count": accum_count,
                "rng_state": self._capture_rng_state(),
                "batch_transform_state": bt_state,
                "history": history,
            },
            tmp_path,
        )
        tmp_path.replace(path)

    def load_checkpoint(
        self,
        path: Path,
        batch_transform: Optional[Any] = None,
    ) -> Tuple[int, int, int, int, List[Dict[str, Any]]]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if batch_transform is not None and ckpt.get("batch_transform_state") is not None and hasattr(batch_transform, "set_state"):
            batch_transform.set_state(ckpt["batch_transform_state"])
        self._restore_rng_state(ckpt.get("rng_state"))
        return (
            int(ckpt["optimizer_step"]),
            int(ckpt["epoch"]),
            int(ckpt.get("batch_cursor", 0)),
            int(ckpt.get("accum_count", 0)),
            list(ckpt["history"]),
        )

    def fit(
        self,
        train_loader: DataLoader,
        max_optimizer_steps: int,
        checkpoint_path: Optional[Path] = None,
        resume: bool = True,
        stop_after_steps: Optional[int] = None,
        batch_transform: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Dict[str, Any]:
        """
        Trains until max_optimizer_steps (or stop_after_steps for interruption testing).
        Supports exact resume from checkpoint_path including RNG and intra-epoch batch cursor.
        """
        optimizer_step = 0
        epoch = 0
        resume_batch_cursor = 0
        accum_count = 0
        history: List[Dict[str, Any]] = []

        if resume and checkpoint_path is not None and checkpoint_path.exists():
            optimizer_step, epoch, resume_batch_cursor, accum_count, history = self.load_checkpoint(
                checkpoint_path, batch_transform=batch_transform
            )

        target_steps = min(max_optimizer_steps, stop_after_steps) if stop_after_steps is not None else max_optimizer_steps

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t_start = time.time()
        self.model.train()
        if accum_count == 0:
            self.optimizer.zero_grad()

        while optimizer_step < target_steps:
            if resume_batch_cursor == 0:
                epoch += 1
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch_and_offset"):
                bs = train_loader.batch_size or 1
                sampler.set_epoch_and_offset(epoch, resume_batch_cursor * bs)
            ep_loss = 0.0
            ep_batches = 0
            interrupted_mid_epoch = False

            for enum_idx, (x, y, _pids, _vids) in enumerate(train_loader):
                batch_idx = resume_batch_cursor + enum_idx
                if optimizer_step >= target_steps:
                    interrupted_mid_epoch = True
                    if checkpoint_path is not None:
                        self.save_checkpoint(checkpoint_path, optimizer_step, epoch, batch_idx, accum_count, history, batch_transform=batch_transform)
                    break

                x = x.to(self.device)
                y = y.to(self.device).unsqueeze(1)

                if batch_transform is not None:
                    x, y = batch_transform(x, y)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(x)
                    loss = self.criterion(logits, y)
                    loss_scaled = loss / self.grad_accum_steps

                if torch.isnan(loss) or torch.isinf(loss):
                    raise RuntimeError(f"NaN/Inf loss encountered at optimizer_step={optimizer_step}")

                self.scaler.scale(loss_scaled).backward()
                accum_count += 1
                ep_loss += float(loss.item())
                ep_batches += 1

                if accum_count >= self.grad_accum_steps:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    self.optimizer.zero_grad()
                    accum_count = 0
                    optimizer_step += 1

                if optimizer_step >= target_steps:
                    total_batches = resume_batch_cursor + len(train_loader)
                    interrupted_mid_epoch = (batch_idx + 1) < total_batches
                    if checkpoint_path is not None and interrupted_mid_epoch:
                        self.save_checkpoint(checkpoint_path, optimizer_step, epoch, batch_idx + 1, accum_count, history, batch_transform=batch_transform)
                    break

            resume_batch_cursor = 0
            if not interrupted_mid_epoch:
                history.append({
                    "epoch": epoch,
                    "optimizer_step": optimizer_step,
                    "mean_loss": round(ep_loss / max(1, ep_batches), 6),
                })
                if checkpoint_path is not None:
                    self.save_checkpoint(checkpoint_path, optimizer_step, epoch, 0, accum_count, history, batch_transform=batch_transform)

        train_duration_sec = round(time.time() - t_start, 3)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        return {
            "optimizer_steps": optimizer_step,
            "epochs_completed": epoch,
            "train_duration_sec": train_duration_sec,
            "peak_vram_mb": peak_vram_mb,
            "history": history,
        }

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader, threshold: float = 0.5) -> Dict[str, Any]:
        """Runs deterministic inference on val_loader and computes patient/volume metrics."""
        self.model.eval()
        t_start = time.time()
        predictions = []

        for x, y, pids, vids in val_loader:
            x = x.to(self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(x).squeeze(-1)
            logits_cpu = logits.detach().cpu().tolist()
            if isinstance(logits_cpu, float):
                logits_cpu = [logits_cpu]

            for pid, vid, logit_val, label_val in zip(pids, vids, logits_cpu, y.tolist()):
                predictions.append({
                    "patient_id": pid,
                    "volume_id": vid,
                    "logit": float(logit_val),
                    "label": float(label_val),
                })

        infer_duration_sec = round(time.time() - t_start, 3)
        eval_res = evaluate_predictions(predictions, threshold=threshold)
        eval_res["inference_duration_sec"] = infer_duration_sec
        return eval_res
