"""
src/generators/latent_interpolation.py

A3 (Latent-Space Interpolation) and A3-R (VAE Reconstruction Control).
Strictly enforces fold isolation and cross-patient same-class pairing.
"""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.data.manifest import ManifestEntry, verify_no_leakage
from src.generators.vae3d import SpatialVAE3D


@torch.no_grad()
def build_a3r_reconstruction_manifest(
    entries: Sequence[ManifestEntry],
    vae: SpatialVAE3D,
    device: torch.device,
    out_dir: Path,
    checkpoint_id: str,
    data_root: Path,
    save_tensors: bool = True,
) -> List[ManifestEntry]:
    """
    A3-R (2x): Encodes original training volumes to posterior means mu and decodes
    without interpolation, retaining original labels.
    """
    verify_no_leakage(entries)
    train_entries = [e for e in entries if e.split == "train"]
    eval_entries = [e for e in entries if e.split != "train"]
    if save_tensors:
        out_dir.mkdir(parents=True, exist_ok=True)
    vae.eval()

    recon_entries: List[ManifestEntry] = []
    for k, src in enumerate(train_entries):
        vid = f"{src.volume_id}__A3-R_{k:04d}"
        out_path = out_dir / f"{vid}.pt"
        if save_tensors:
            p = Path(src.file_path)
            if not p.exists() and not p.is_absolute():
                p = data_root / p
            payload = torch.load(p, map_location="cpu", weights_only=False)
            vol = (payload["volume"] if isinstance(payload, dict) else payload).float()
            if vol.ndim == 3:
                vol = vol.unsqueeze(0)
            x_hat = vae.reconstruct(vol.unsqueeze(0).to(device)).squeeze(0).cpu().half()
            torch.save({"volume": x_hat, "dtype_stored": "float16", "source_volume_id": src.volume_id}, out_path)

        recon_entries.append(
            ManifestEntry(
                volume_id=vid,
                patient_id=src.patient_id,
                source_volume_ids=[src.volume_id],
                fold=src.fold,
                split="train",
                label=src.label,
                is_synthetic=True,
                augmentation_method="A3-R",
                augmentation_params={"precision": "float16", "source_idx": k},
                seed=None,
                generator_checkpoint_id=checkpoint_id,
                file_path=str(out_path) if save_tensors else src.file_path,
            )
        )

    combined = list(train_entries) + recon_entries + list(eval_entries)
    verify_no_leakage(combined)
    return combined


@torch.no_grad()
def build_a3_nested_interpolation(
    entries: Sequence[ManifestEntry],
    latents_mu: torch.Tensor,
    vae: SpatialVAE3D,
    device: torch.device,
    out_dir: Path,
    checkpoint_id: str,
    aug_seed: int,
    max_expansion: int = 8,
    t_range: Tuple[float, float] = (0.1, 0.4),
    save_tensors: bool = True,
) -> Dict[int, List[ManifestEntry]]:
    """
    A3 (nested 2x, 4x, 8x):
      1. Select anchor training volume i.
      2. Select partner training volume j from a DIFFERENT real patient with SAME label.
      3. z_new = (1 - t) * mu_i + t * mu_j, t ~ Uniform(0.1, 0.4).
      4. Decode z_new and save as float16 tensor.
    Returns dict mapping {2: entries_2x, 4: entries_4x, 8: entries_8x}.
    """
    verify_no_leakage(entries)
    train_entries = [e for e in entries if e.split == "train"]
    eval_entries = [e for e in entries if e.split != "train"]
    assert len(train_entries) == latents_mu.size(0), "Latent count mismatch!"

    n_orig = len(train_entries)
    n_extra_max = (max_expansion - 1) * n_orig
    rng = np.random.default_rng(aug_seed)
    if save_tensors:
        out_dir.mkdir(parents=True, exist_ok=True)
    vae.eval()

    # Precompute eligible partner indices for each anchor (different patient, same class)
    eligible_partners: List[List[int]] = []
    for i, anc in enumerate(train_entries):
        cands = [
            j for j, part in enumerate(train_entries)
            if part.patient_id != anc.patient_id and int(round(part.label)) == int(round(anc.label))
        ]
        if not cands:
            raise RuntimeError(f"No same-class cross-patient partner for {anc.volume_id}")
        eligible_partners.append(cands)

    synth_entries: List[ManifestEntry] = []
    for k in range(n_extra_max):
        anc_idx = k % n_orig
        anc = train_entries[anc_idx]
        part_idx = int(rng.choice(eligible_partners[anc_idx]))
        part = train_entries[part_idx]
        assert anc.patient_id != part.patient_id
        assert int(round(anc.label)) == int(round(part.label))

        t = float(rng.uniform(t_range[0], t_range[1]))
        vid = f"SYNTH_A3_f{anc.fold}_s{aug_seed}_{k:04d}"
        out_path = out_dir / f"{vid}.pt"
        if save_tensors:
            z_a = latents_mu[anc_idx].to(device)
            z_p = latents_mu[part_idx].to(device)
            z_new = (1.0 - t) * z_a + t * z_p
            x_synth = vae.decode(z_new.unsqueeze(0)).squeeze(0).cpu().half()
            torch.save(
                {
                    "volume": x_synth,
                    "dtype_stored": "float16",
                    "anchor_volume_id": anc.volume_id,
                    "partner_volume_id": part.volume_id,
                    "t": t,
                },
                out_path,
            )
        synth_entries.append(
            ManifestEntry(
                volume_id=vid,
                patient_id=None,  # Synthetic interpolation between 2 real patients
                source_volume_ids=[anc.volume_id, part.volume_id],
                fold=anc.fold,
                split="train",
                label=anc.label,
                is_synthetic=True,
                augmentation_method="A3",
                augmentation_params={
                    "anchor_idx": anc_idx,
                    "partner_idx": part_idx,
                    "anchor_patient_id": anc.patient_id,
                    "partner_patient_id": part.patient_id,
                    "t": round(t, 5),
                    "precision": "float16",
                    "aug_index": k,
                },
                seed=aug_seed,
                generator_checkpoint_id=checkpoint_id,
                file_path=str(out_path) if save_tensors else anc.file_path,
            )
        )

    nested: Dict[int, List[ManifestEntry]] = {}
    for exp in (2, 4, 8):
        if exp <= max_expansion:
            n_take = (exp - 1) * n_orig
            comb = list(train_entries) + synth_entries[:n_take] + list(eval_entries)
            verify_no_leakage(comb)
            nested[exp] = comb
    return nested

