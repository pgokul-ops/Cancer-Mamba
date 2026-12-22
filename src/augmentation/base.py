"""
src/augmentation/base.py

Shared augmentation and dataset-size expansion interface for OV-Augment (A0-A5).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.data.manifest import ManifestEntry, verify_no_leakage


SUPPORTED_EXPANSION_FACTORS = (1, 2, 4, 8, 16)


class BaseAugmentor(ABC):
    method_id: str = "BASE"
    is_synthetic: bool = False

    @abstractmethod
    def apply(self, volume: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Applies transformation to a (1, D, H, W) tensor and returns (tensor, params_dict)."""

    def expand_fold_offline(
        self,
        entries: Sequence[ManifestEntry],
        expansion_factor: int,
        out_dir: Path,
        seed: int,
        data_root: Path | None = None,
    ) -> List[ManifestEntry]:
        """
        Deterministically expands ONLY the 'train' split of `entries` by `expansion_factor`
        (1x, 2x, 4x, 8x, 16x), saving augmented tensors to `out_dir` and returning the
        combined (train + augmented + untouched val/test) manifest.
        """
        if expansion_factor not in SUPPORTED_EXPANSION_FACTORS:
            raise ValueError(f"Unsupported expansion_factor={expansion_factor}; expected {SUPPORTED_EXPANSION_FACTORS}")

        verify_no_leakage(entries)
        train_entries = [e for e in entries if e.split == "train"]
        eval_entries = [e for e in entries if e.split != "train"]

        if expansion_factor == 1 or self.method_id == "A0":
            return list(train_entries) + list(eval_entries)

        n_orig = len(train_entries)
        n_extra = (expansion_factor - 1) * n_orig
        rng = np.random.default_rng(seed)
        out_dir.mkdir(parents=True, exist_ok=True)

        augmented_entries: List[ManifestEntry] = []
        for k in range(n_extra):
            src = train_entries[k % n_orig]
            src_path = Path(src.file_path)
            if not src_path.exists() and data_root is not None and not src_path.is_absolute():
                src_path = data_root / src_path

            payload = torch.load(src_path, map_location="cpu", weights_only=False)
            vol = payload["volume"] if isinstance(payload, dict) else payload
            if vol.ndim == 3:
                vol = vol.unsqueeze(0)
            vol = vol.float()

            aug_vol, params = self.apply(vol, rng)
            aug_id = f"{src.volume_id}__{self.method_id}_x{expansion_factor}_s{seed}_{k:04d}"
            aug_path = out_dir / f"{aug_id}.pt"
            torch.save({"volume": aug_vol.cpu(), "source_volume_id": src.volume_id}, aug_path)

            augmented_entries.append(
                ManifestEntry(
                    volume_id=aug_id,
                    patient_id=src.patient_id,
                    source_volume_ids=[src.volume_id],
                    fold=src.fold,
                    split="train",
                    label=src.label,
                    is_synthetic=True,
                    augmentation_method=self.method_id,
                    augmentation_params=params,
                    seed=seed,
                    generator_checkpoint_id=None,
                    file_path=str(aug_path),
                )
            )

        combined = list(train_entries) + augmented_entries + list(eval_entries)
        verify_no_leakage(combined)
        return combined
