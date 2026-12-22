"""
src/augmentation/conventional.py

A0 (Identity), A0-R (Non-generative Replication Control), and A1 (Conventional 3D Augmentation).
Frozen Phase 3 A1 policy (audited for [0, 1] normalized 80x80x80 pelvic/abdominal CT):
  - Flipping: DISABLED (p_flip_w=0.0, p_flip_h=0.0) to preserve left-right/AP anatomical asymmetry.
  - Rotation: +/- 8.0 deg in axial plane (bilinear, border padding).
  - Translation: +/- 3.0 voxels along Z/Y/X (bilinear, border padding).
  - Isotropic scaling: [0.95, 1.05] (bilinear, border padding).
  - Gamma contrast: [0.92, 1.08] on [0, 1] normalized intensities.
  - Intensity gain/bias: gain in [0.92, 1.08], bias in [-0.04, 0.04].
  - Additive Gaussian noise: std in [0.0, 0.015], clipped to [0.0, 1.0].
"""

import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.augmentation.base import BaseAugmentor
from src.data.manifest import ManifestEntry, verify_no_leakage


class IdentityAugmentor(BaseAugmentor):
    """A0: Original dataset without augmentation."""

    method_id = "A0"
    is_synthetic = False

    def apply(self, volume: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return volume.clone(), {"method": "identity"}


class ReplicationControlAugmentor(BaseAugmentor):
    """
    A0-R: Non-generative dataset replication control.
    Expands training manifests by repeating original training entries without
    duplicating tensor files on disk or altering voxel intensities.
    """

    method_id = "A0-R"
    is_synthetic = False

    def apply(self, volume: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return volume.clone(), {"method": "replication"}

    def expand_manifest_zero_copy(
        self,
        entries: Sequence[ManifestEntry],
        expansion_factor: int,
    ) -> List[ManifestEntry]:
        if expansion_factor not in (1, 2, 4, 8, 16):
            raise ValueError(f"Unsupported expansion_factor={expansion_factor}")
        verify_no_leakage(entries)
        train_entries = [e for e in entries if e.split == "train"]
        eval_entries = [e for e in entries if e.split != "train"]
        if expansion_factor == 1:
            return list(train_entries) + list(eval_entries)

        n_orig = len(train_entries)
        n_extra = (expansion_factor - 1) * n_orig
        rep_entries: List[ManifestEntry] = []
        for k in range(n_extra):
            src = train_entries[k % n_orig]
            rep_entries.append(
                ManifestEntry(
                    volume_id=f"{src.volume_id}__A0-R_x{expansion_factor}_{k:04d}",
                    patient_id=src.patient_id,
                    source_volume_ids=[src.volume_id],
                    fold=src.fold,
                    split="train",
                    label=src.label,
                    is_synthetic=False,
                    augmentation_method="A0-R",
                    augmentation_params={"replica_index": k, "expansion_factor": expansion_factor},
                    seed=None,
                    generator_checkpoint_id=None,
                    file_path=src.file_path,
                )
            )
        combined = list(train_entries) + rep_entries + list(eval_entries)
        verify_no_leakage(combined)
        return combined


class Conventional3DAugmentor(BaseAugmentor):
    """A1: Anatomically conservative 3D spatial + intensity augmentation for [0, 1] CT."""

    method_id = "A1"
    is_synthetic = True

    def __init__(
        self,
        p_flip_w: float = 0.0,
        p_flip_h: float = 0.0,
        max_rot_deg: float = 8.0,
        max_shift_vox: float = 3.0,
        scale_range: Tuple[float, float] = (0.95, 1.05),
        gain_range: Tuple[float, float] = (0.92, 1.08),
        bias_range: Tuple[float, float] = (-0.04, 0.04),
        gamma_range: Tuple[float, float] = (0.92, 1.08),
        noise_std_max: float = 0.015,
    ):
        self.p_flip_w = p_flip_w
        self.p_flip_h = p_flip_h
        self.max_rot_deg = max_rot_deg
        self.max_shift_vox = max_shift_vox
        self.scale_range = scale_range
        self.gain_range = gain_range
        self.bias_range = bias_range
        self.gamma_range = gamma_range
        self.noise_std_max = noise_std_max

    def sample_params(self, rng: np.random.Generator) -> Dict[str, Any]:
        return {
            "flip_w": bool(rng.random() < self.p_flip_w),
            "flip_h": bool(rng.random() < self.p_flip_h),
            "angle_deg": round(float(rng.uniform(-self.max_rot_deg, self.max_rot_deg)), 4),
            "scale": round(float(rng.uniform(*self.scale_range)), 4),
            "shift_vox": [
                round(float(rng.uniform(-self.max_shift_vox, self.max_shift_vox)), 4),
                round(float(rng.uniform(-self.max_shift_vox, self.max_shift_vox)), 4),
                round(float(rng.uniform(-self.max_shift_vox, self.max_shift_vox)), 4),
            ],
            "gain": round(float(rng.uniform(*self.gain_range)), 4),
            "bias": round(float(rng.uniform(*self.bias_range)), 4),
            "gamma": round(float(rng.uniform(*self.gamma_range)), 4),
            "noise_std": round(float(rng.uniform(0.0, self.noise_std_max)), 5),
            "noise_seed": int(rng.integers(0, 2**31 - 1)),
            "interp": "bilinear",
            "padding": "border",
        }

    def apply_with_params(self, volume: torch.Tensor, params: Dict[str, Any]) -> torch.Tensor:
        if volume.ndim != 4 or volume.shape[0] != 1:
            raise ValueError(f"Expected (1, D, H, W) tensor, got {tuple(volume.shape)}")

        v = volume.clone().float()
        _, d, h, w = v.shape

        if params.get("flip_w", False):
            v = torch.flip(v, dims=[3])
        if params.get("flip_h", False):
            v = torch.flip(v, dims=[2])

        rad = math.radians(float(params["angle_deg"]))
        inv_s = 1.0 / float(params.get("scale", 1.0))
        cos_a, sin_a = math.cos(rad) * inv_s, math.sin(rad) * inv_s
        sz, sy, sx = params["shift_vox"]
        tz = 2.0 * sz / max(1, d - 1)
        ty = 2.0 * sy / max(1, h - 1)
        tx = 2.0 * sx / max(1, w - 1)

        theta = torch.tensor(
            [[
                [cos_a, -sin_a, 0.0, tx],
                [sin_a,  cos_a, 0.0, ty],
                [0.0,    0.0,   inv_s, tz],
            ]],
            dtype=torch.float32,
            device=v.device,
        )
        grid = F.affine_grid(theta, size=(1, 1, d, h, w), align_corners=False)
        v = F.grid_sample(v.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(0)

        v = torch.clamp(v, 0.0, 1.0)
        v = torch.pow(v, float(params["gamma"]))
        v = v * float(params["gain"]) + float(params["bias"])
        noise_std = float(params.get("noise_std", 0.0))
        if noise_std > 0.0:
            nrng = np.random.default_rng(int(params["noise_seed"]))
            noise_np = nrng.normal(0.0, noise_std, size=tuple(v.shape)).astype(np.float32)
            v = v + torch.from_numpy(noise_np).to(v.device)
        return torch.clamp(v, 0.0, 1.0)

    def apply(self, volume: torch.Tensor, rng: np.random.Generator) -> Tuple[torch.Tensor, Dict[str, Any]]:
        params = self.sample_params(rng)
        return self.apply_with_params(volume, params), params

    def build_nested_manifest(
        self,
        entries: Sequence[ManifestEntry],
        expansion_factor: int,
        aug_seed: int,
    ) -> List[ManifestEntry]:
        """
        Builds a deterministic, nested A1 manifest (2x subset of 4x subset of 8x)
        without duplicating original tensor files. Augmentation parameters are stored
        in each ManifestEntry for exact deterministic reconstruction.
        """
        if expansion_factor not in (1, 2, 4, 8):
            raise ValueError(f"Unsupported expansion_factor={expansion_factor}; expected 1, 2, 4, 8")
        verify_no_leakage(entries)
        train_entries = [e for e in entries if e.split == "train"]
        eval_entries = [e for e in entries if e.split != "train"]
        if expansion_factor == 1:
            return list(train_entries) + list(eval_entries)

        n_orig = len(train_entries)
        n_extra = (expansion_factor - 1) * n_orig
        rng = np.random.default_rng(aug_seed)

        aug_entries: List[ManifestEntry] = []
        for k in range(n_extra):
            src = train_entries[k % n_orig]
            params = self.sample_params(rng)
            params["expansion_factor"] = expansion_factor
            params["aug_index"] = k
            aug_id = f"{src.volume_id}__A1_s{aug_seed}_{k:04d}"
            aug_entries.append(
                ManifestEntry(
                    volume_id=aug_id,
                    patient_id=src.patient_id,
                    source_volume_ids=[src.volume_id],
                    fold=src.fold,
                    split="train",
                    label=src.label,
                    is_synthetic=True,
                    augmentation_method="A1",
                    augmentation_params=params,
                    seed=aug_seed,
                    generator_checkpoint_id=None,
                    file_path=src.file_path,
                )
            )
        combined = list(train_entries) + aug_entries + list(eval_entries)
        verify_no_leakage(combined)
        return combined


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class OnlineTransformWrapper:
    """Deterministic-per-call wrapper for PyTorch Dataset `transform` argument."""

    def __init__(self, augmentor: BaseAugmentor, seed: int = 42):
        self.augmentor = augmentor
        self.rng = np.random.default_rng(seed)

    def __call__(self, volume: torch.Tensor) -> torch.Tensor:
        out, _ = self.augmentor.apply(volume, self.rng)
        return out
