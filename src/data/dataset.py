"""
src/data/dataset.py

PyTorch Dataset for OV-Augment, ported from Cancer-Mamba's VolumeDataset with
immutable manifest support and strict train-only augmentation enforcement.
"""

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from src.data.manifest import ManifestEntry, build_fold_manifest, verify_no_leakage


def resolve_cancer_mamba_root(explicit_root: Optional[Union[str, Path]] = None) -> Path:
    """Resolves the read-only Cancer-Mamba data root."""
    if explicit_root is not None:
        return Path(explicit_root)
    env_root = os.environ.get("CANCER_MAMBA_ROOT")
    if env_root:
        return Path(env_root)
    default_local = Path("/home/gokul-p/Project/Cancer-Mamba")
    if default_local.exists():
        return default_local
    return Path.cwd()


class OVAugmentDataset(Dataset):
    """
    Loads 3D CT volume tensors from a verified ManifestEntry list.
    Enforces:
      - Never augments validation or test splits.
      - Never assigns real patient IDs to synthetic samples without explicit provenance.
      - Preserves expected (1, 80, 80, 80) float32 tensor shape.
    """

    def __init__(
        self,
        entries: Sequence[ManifestEntry],
        split: str,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        data_root: Optional[Path] = None,
        preload: bool = False,
    ):
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        if split in ("val", "test") and transform is not None:
            raise ValueError(f"LEAKAGE GUARD: transform must be None for '{split}' split!")

        verify_no_leakage(entries)
        self.entries = [e for e in entries if e.split == split]
        self.split = split
        self.transform = transform
        self.data_root = data_root
        self._cache: Dict[int, torch.Tensor] = {}

        if preload:
            for idx in range(len(self.entries)):
                self._cache[idx] = self._load_tensor(self.entries[idx].file_path)

    def _load_tensor(self, file_path: str) -> torch.Tensor:
        p = Path(file_path)
        if not p.exists() and self.data_root is not None and not p.is_absolute():
            p = self.data_root / p
        payload = torch.load(p, map_location="cpu", weights_only=False)
        vol = payload["volume"] if isinstance(payload, dict) else payload
        if vol.ndim == 3:
            vol = vol.unsqueeze(0)
        return vol.float()

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        entry = self.entries[idx]
        vol = self._cache[idx].clone() if idx in self._cache else self._load_tensor(entry.file_path)

        if self.transform is not None and self.split == "train":
            vol = self.transform(vol)

        label = torch.tensor(float(entry.label), dtype=torch.float32)
        pid = entry.patient_id if entry.patient_id is not None else f"SYNTH_{entry.volume_id}"
        return vol, label, pid, entry.volume_id


def build_datasets_for_fold(
    patient_index_path: Union[str, Path],
    splits_path: Union[str, Path],
    val_fold: int,
    train_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    data_root: Optional[Path] = None,
    preload: bool = False,
) -> Tuple[OVAugmentDataset, OVAugmentDataset, List[ManifestEntry]]:
    """Convenience builder returning (train_dataset, val_dataset, manifest_entries)."""
    entries = build_fold_manifest(
        patient_index_path=patient_index_path,
        splits_path=splits_path,
        val_folds=[val_fold],
        data_root=data_root,
    )
    train_ds = OVAugmentDataset(entries, split="train", transform=train_transform, data_root=data_root, preload=preload)
    val_ds = OVAugmentDataset(entries, split="val", transform=None, data_root=data_root, preload=preload)
    return train_ds, val_ds, entries

