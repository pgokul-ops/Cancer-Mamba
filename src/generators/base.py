"""
src/generators/base.py

Clean fold-isolated interfaces for generative augmentation methods:
  - A3: Lightweight 3D Variational Autoencoder (latent interpolation)
  - A4: Lightweight 3D Latent Diffusion
  - A5: Latent Rectified Flow / Flow Matching

Not implemented or trained in this initial development stage.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.data.manifest import ManifestEntry


class BaseGenerativeAugmentor(ABC):
    method_id: str = "GEN_BASE"

    @abstractmethod
    def fit(self, train_entries: Sequence[ManifestEntry], fold: int, save_dir: Path) -> str:
        """
        Fits the generative model strictly on `train_entries` for `fold`.
        Returns a generator_checkpoint_id.
        """

    @abstractmethod
    def sample(
        self,
        num_samples: int,
        fold: int,
        seed: int,
        out_dir: Path,
        checkpoint_id: str,
    ) -> List[ManifestEntry]:
        """
        Generates `num_samples` synthetic volumes with patient_id=None (no fabricated
        real patient identities) and is_synthetic=True.
        """


class VAE3DAugmentorStub(BaseGenerativeAugmentor):
    method_id = "A3"

    def fit(self, train_entries: Sequence[ManifestEntry], fold: int, save_dir: Path) -> str:
        raise NotImplementedError("A3 (3D VAE) is scheduled for a subsequent implementation stage.")

    def sample(self, num_samples: int, fold: int, seed: int, out_dir: Path, checkpoint_id: str) -> List[ManifestEntry]:
        raise NotImplementedError("A3 (3D VAE) is scheduled for a subsequent implementation stage.")


class LatentDiffusion3DAugmentorStub(BaseGenerativeAugmentor):
    method_id = "A4"

    def fit(self, train_entries: Sequence[ManifestEntry], fold: int, save_dir: Path) -> str:
        raise NotImplementedError("A4 (3D Latent Diffusion) is scheduled for a subsequent implementation stage.")

    def sample(self, num_samples: int, fold: int, seed: int, out_dir: Path, checkpoint_id: str) -> List[ManifestEntry]:
        raise NotImplementedError("A4 (3D Latent Diffusion) is scheduled for a subsequent implementation stage.")


class RectifiedFlow3DAugmentorStub(BaseGenerativeAugmentor):
    method_id = "A5"

    def fit(self, train_entries: Sequence[ManifestEntry], fold: int, save_dir: Path) -> str:
        raise NotImplementedError("A5 (Latent Rectified Flow) is scheduled for a subsequent implementation stage.")

    def sample(self, num_samples: int, fold: int, seed: int, out_dir: Path, checkpoint_id: str) -> List[ManifestEntry]:
        raise NotImplementedError("A5 (Latent Rectified Flow) is scheduled for a subsequent implementation stage.")

