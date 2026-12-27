"""Deterministic resumable shuffle sampler."""

from __future__ import annotations

from typing import Iterator, List

import numpy as np
from torch.utils.data import Sampler


class ResumableShuffleSampler(Sampler[int]):
    """Deterministic epoch-indexed permutation sampler with mid-epoch offset resume."""

    def __init__(self, data_source_len: int, base_seed: int = 42) -> None:
        self.n = int(data_source_len)
        self.base_seed = int(base_seed)
        self.epoch = 0
        self.offset = 0

    def set_epoch_and_offset(self, epoch: int, offset: int) -> None:
        self.epoch = int(epoch)
        self.offset = int(offset)

    def _perm_for_epoch(self, ep: int) -> List[int]:
        rng = np.random.default_rng(self.base_seed + ep * 10007)
        return rng.permutation(self.n).tolist()

    def __iter__(self) -> Iterator[int]:
        perm = self._perm_for_epoch(self.epoch)
        if self.offset > 0:
            perm = perm[self.offset :]
        return iter(perm)

    def __len__(self) -> int:
        return max(0, self.n - self.offset)

