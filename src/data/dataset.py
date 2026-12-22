"""
src/data/dataset.py

PyTorch Dataset for OV-Augment, supporting:
  - Zero-copy A0-R replication via manifest entries
  - Deterministic A1 reconstruction from stored augmentation_params
  - Strict train-only augmentation enforcement
"""

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from src.augmentation.conventional import Conventional3DAugmentor
from src.data.manifest import ManifestEntry, build_fold_manifest, verify_no_leakage


def resolve_cancer_mamba_root(explicit_root: Optional[Union[str, Path]] = None) -> Path:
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
    """Loads 3D CT volume tensors from a verified ManifestEntry list."""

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
        self._raw_cache: Dict[str, torch.Tensor] = {}
        self._item_cache: Dict[int, torch.Tensor] = {}
        self._a1_reconstructor = Conventional3DAugmentor()

        if preload:
            for idx in range(len(self.entries)):
                self._item_cache[idx] = self._materialize_entry(self.entries[idx])

    def _load_raw(self, file_path: str) -> torch.Tensor:
        if file_path in self._raw_cache:
            return self._raw_cache[file_path].clone()
        p = Path(file_path)
        if not p.exists() and self.data_root is not None and not p.is_absolute():
            p = self.data_root / p
        payload = torch.load(p, map_location="cpu", weights_only=False)
        vol = payload["volume"] if isinstance(payload, dict) else payload
        if vol.ndim == 3:
            vol = vol.unsqueeze(0)
        vol = vol.float()
        self._raw_cache[file_path] = vol
        return vol.clone()

    def _materialize_entry(self, entry: ManifestEntry) -> torch.Tensor:
        vol = self._load_raw(entry.file_path)
        if (
            entry.is_synthetic
            and entry.augmentation_method == "A1"
            and "angle_deg" in entry.augmentation_params
        ):
            vol = self._a1_reconstructor.apply_with_params(vol, entry.augmentation_params)
        return vol

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        entry = self.entries[idx]
        vol = self._item_cache[idx].clone() if idx in self._item_cache else self._materialize_entry(entry)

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
    entries = build_fold_manifest(
        patient_index_path=patient_index_path,
        splits_path=splits_path,
        val_folds=[val_fold],
        data_root=data_root,
    )
    train_ds = OVAugmentDataset(entries, split="train", transform=train_transform, data_root=data_root, preload=preload)
    val_ds = OVAugmentDataset(entries, split="val", transform=None, data_root=data_root, preload=preload)
    return train_ds, val_ds, entries
