"""
src/training/sampler.py

Resumable deterministic sampler for shuffle=True training.
Generates a deterministic per-epoch permutation from (base_seed, epoch) and
supports resuming from an exact intra-epoch sample offset.
"""

from typing import Iterator, List

import torch
from torch.utils.data import Sampler


class ResumableShuffleSampler(Sampler[int]):
    def __init__(self, data_source_len: int, base_seed: int = 42):
        self.data_source_len = data_source_len
        self.base_seed = base_seed
        self.epoch = 0
        self.start_sample_idx = 0

    def set_epoch_and_offset(self, epoch: int, start_sample_idx: int = 0) -> None:
        self.epoch = epoch
        self.start_sample_idx = start_sample_idx

    def _get_permutation(self) -> List[int]:
        g = torch.Generator()
        g.manual_seed(self.base_seed + self.epoch * 100003)
        return torch.randperm(self.data_source_len, generator=g).tolist()

    def __iter__(self) -> Iterator[int]:
        perm = self._get_permutation()
        return iter(perm[self.start_sample_idx:])

    def __len__(self) -> int:
        return max(0, self.data_source_len - self.start_sample_idx)


class PatientUniformSampler(Sampler[int]):
    """Draws each unique patient uniformly per epoch, then one eligible volume uniformly per patient."""

    def __init__(self, patient_ids: List[str], base_seed: int = 42):
        self.patient_ids = list(patient_ids)
        self.base_seed = base_seed
        self.epoch = 0
        self.start_sample_idx = 0

        groups = {}
        for idx, pid in enumerate(self.patient_ids):
            groups.setdefault(pid, []).append(idx)
        self.unique_patients = sorted(groups.keys())
        self.patient_to_indices = [groups[p] for p in self.unique_patients]

    def set_epoch_and_offset(self, epoch: int, start_sample_idx: int = 0) -> None:
        self.epoch = epoch
        self.start_sample_idx = start_sample_idx

    def _get_permutation(self) -> List[int]:
        g = torch.Generator()
        g.manual_seed(self.base_seed + self.epoch * 100003)
        p_perm = torch.randperm(len(self.unique_patients), generator=g).tolist()
        out: List[int] = []
        for p_idx in p_perm:
            vol_indices = self.patient_to_indices[p_idx]
            if len(vol_indices) == 1:
                out.append(vol_indices[0])
            else:
                pick = int(torch.randint(0, len(vol_indices), (1,), generator=g).item())
                out.append(vol_indices[pick])
        return out

    def __iter__(self) -> Iterator[int]:
        perm = self._get_permutation()
        return iter(perm[self.start_sample_idx:])

    def __len__(self) -> int:
        return max(0, len(self.unique_patients) - self.start_sample_idx)


