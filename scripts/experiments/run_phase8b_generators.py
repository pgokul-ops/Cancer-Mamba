#!/usr/bin/env python3
"""Phase 8B Steps 3-8: Train independent G1 and G2 generator replicates (VAE + A3 + A4 + A5) across 5 folds."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase5_vae_and_gen import encode_train_latents
from scripts.experiments.run_phase7_flow_and_gen import audit_fold_a5
from src.data.dataset import OVAugmentDataset, resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, save_manifest, verify_no_leakage
from src.generators.latent_dataset import LatentNormalizer
from src.generators.latent_diffusion import LatentDiffusion3D
from src.generators.latent_interpolation import build_a3_nested_interpolation
from src.generators.latent_unet3d import LatentUNet3D
from src.generators.rectified_flow import RectifiedFlow3D
from src.generators.vae3d import SpatialVAE3D
from src.training.diffusion_trainer import DiffusionTrainer
from src.generators.vae_trainer import VAETrainer
from src.utils.reproducibility import set_deterministic_seed, sha256_file


class _Latent4TupleDataset(Dataset):
    def __init__(self, z: torch.Tensor, y: torch.Tensor, pids: List[str], vids: List[str]):
        self.z, self.y, self.pids, self.vids = z, y, pids, vids

    def __len__(self) -> int:
        return len(self.z)

    def __getitem__(self, idx: int):
        return self.z[idx], self.y[idx], self.pids[idx], self.vids[idx]


def train_and_gen_replicate_fold(
    rep_id: int,
    fold: int,
    device: torch.device,
    data_root: Path,
    out_root: Path,
) -> Dict[str, Any]:
    rep_dir = out_root / f"G{rep_id}" / f"fold_{fold}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    report_path = rep_dir / "replicate_fold_report.json"
    if report_path.exists():
        return json.loads(report_path.read_text())

    vae_seed = rep_id * 10000 + 3000 + fold
    prior_seed = rep_id * 10000 + 4000 + fold
    prior_aug_seed = rep_id * 10000 + 5000 + fold
    a3_aug_seed = 2000 + fold  # Matched anchor/partner/t policy across G0, G1, G2

    entries = build_fold_manifest(
        data_root / "data/processed/patient_index.json",
        data_root / "data/splits/folds_v1.json",
        val_folds=[fold],
        data_root=data_root,
    )
    verify_no_leakage(entries, val_folds=[fold])

    # 1. Train SpatialVAE3D (485,681 params, 800 steps)
    set_deterministic_seed(vae_seed)
    ds_tr = OVAugmentDataset(entries, split="train", data_root=data_root, preload=True)
    dl_tr_shuf = DataLoader(ds_tr, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(vae_seed))
    dl_tr_seq = DataLoader(ds_tr, batch_size=4, shuffle=False)

    vae_ckpt = rep_dir / f"vae_fold_{fold}.pt"
    vae = SpatialVAE3D(in_channels=1, latent_channels=8)
    vae_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    assert vae_params == 485681, f"Unexpected VAE params={vae_params}"

    vae_trainer = VAETrainer(vae, device=device, learning_rate=3e-4, kl_weight=0.01, kl_warmup_steps=200, use_amp=True)
    if not vae_ckpt.exists():
        vae_stats = vae_trainer.fit(dl_tr_shuf, max_steps=800, checkpoint_path=vae_ckpt, resume=True)
    else:
        vae_trainer.load_checkpoint(vae_ckpt)
        vae_stats = {"steps": 800, "resumed": True}
    vae_sha = sha256_file(vae_ckpt)
    vae_eval = vae_trainer.evaluate_reconstruction(dl_tr_seq)

    lat_payload = encode_train_latents(vae, dl_tr_seq, device)
    lat_path = rep_dir / f"latents_fold_{fold}.pt"
    torch.save(lat_payload, lat_path)
    normalizer = LatentNormalizer.from_latents(lat_payload["latents"])
    norm_path = rep_dir / f"latent_norm_fold_{fold}.json"
    norm_path.write_text(json.dumps(normalizer.to_dict(), indent=2))

    # 2. Generate A3 8x manifest (using replicate-specific VAE latents)
    nested_a3 = build_a3_nested_interpolation(
        entries, lat_payload["latents"], vae, device, Path(f"/tmp/p8b_g{rep_id}_f{fold}"),
        vae_sha[:12], aug_seed=a3_aug_seed, max_expansion=8, save_tensors=False,
    )
    a3_meta = save_manifest(nested_a3[8], rep_dir, stem="manifest_a3_x8")

    # Shared latent DataLoader for A4 & A5
    raw_latents = lat_payload["latents"].float()
    norm_latents = normalizer.normalize(raw_latents)
    labels = [int(x) for x in lat_payload["labels"]]
    labels_t = torch.tensor(labels, dtype=torch.long)
    n_orig = len(labels)
    n_0 = sum(1 for y in labels if y == 0)
    n_1 = sum(1 for y in labels if y == 1)

    # 3. Train A4 LatentDiffusion3D (683,816 params, 4,000 steps) & DDIM-50 generation
    set_deterministic_seed(prior_seed)
    diff_bb = LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2), num_classes=2, cond_dim=128)
    assert sum(p.numel() for p in diff_bb.parameters() if p.requires_grad) == 683816
    diff_model = LatentDiffusion3D(diff_bb, num_timesteps=1000)
    diff_loader = DataLoader(
        _Latent4TupleDataset(norm_latents, labels_t, lat_payload["patient_ids"], lat_payload["volume_ids"]),
        batch_size=16, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(prior_seed),
    )
    diff_trainer = DiffusionTrainer(
        diff_model, device=device, learning_rate=1e-4, weight_decay=1e-4,
        ema_decay=0.999, use_amp=True, max_grad_norm=1.0,
    )
    diff_ckpt = rep_dir / f"diffusion_fold_{fold}.pt"
    diff_stats = diff_trainer.fit(diff_loader, max_steps=4000, checkpoint_path=diff_ckpt, resume=True)
    diff_loaded = torch.load(diff_ckpt, map_location=device, weights_only=False)
    diff_model.backbone.load_state_dict(diff_loaded["ema_backbone_state_dict"])
    diff_model.to(device).eval()
    diff_sha = sha256_file(diff_ckpt)

    rng_diff = torch.Generator(device=device).manual_seed(prior_aug_seed)
    a4_blocks, a4_labels = [], []
    t_d0 = time.time()
    for _ in range(7):
        by = torch.tensor([0] * n_0 + [1] * n_1, dtype=torch.long, device=device)
        z_gen = diff_model.ddim_sample(
            num_samples=n_orig, y=by, latent_shape=(8, 10, 10, 10),
            num_steps=50, eta=0.0, generator=rng_diff,
        )
        a4_blocks.append(normalizer.denormalize(z_gen.cpu()))
        a4_labels.extend(by.cpu().tolist())
    a4_gen_sec = round(time.time() - t_d0, 2)
    a4_latents_cat = torch.cat(a4_blocks, dim=0)
    torch.save({"latents": a4_latents_cat.half(), "labels": a4_labels, "fold": fold, "rep": rep_id, "prior_aug_seed": prior_aug_seed}, rep_dir / f"latents_a4_fold_{fold}.pt")
    a4_audit = audit_fold_a5(fold, norm_latents, labels, a4_latents_cat.float(), a4_labels, normalizer, vae, device)

    # 4. Train A5 RectifiedFlow3D (683,816 params, 4,000 steps) & Euler-50 generation
    set_deterministic_seed(prior_seed)
    flow_bb = LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2), num_classes=2, cond_dim=128)
    flow_model = RectifiedFlow3D(flow_bb)
    flow_loader = DataLoader(
        _Latent4TupleDataset(norm_latents, labels_t, lat_payload["patient_ids"], lat_payload["volume_ids"]),
        batch_size=16, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(prior_seed),
    )
    flow_trainer = DiffusionTrainer(
        flow_model, device=device, learning_rate=1e-4, weight_decay=1e-4,
        ema_decay=0.999, use_amp=True, max_grad_norm=1.0,
    )
    flow_ckpt = rep_dir / f"flow_fold_{fold}.pt"
    flow_stats = flow_trainer.fit(flow_loader, max_steps=4000, checkpoint_path=flow_ckpt, resume=True)
    flow_loaded = torch.load(flow_ckpt, map_location=device, weights_only=False)
    flow_model.backbone.load_state_dict(flow_loaded["ema_backbone_state_dict"])
    flow_model.to(device).eval()
    flow_sha = sha256_file(flow_ckpt)

    rng_flow = torch.Generator(device=device).manual_seed(prior_aug_seed)
    a5_blocks, a5_labels = [], []
    t_f0 = time.time()
    for _ in range(7):
        by = torch.tensor([0] * n_0 + [1] * n_1, dtype=torch.long, device=device)
        z_gen, diag = flow_model.sample_ode(
            num_samples=n_orig, y=by, latent_shape=(8, 10, 10, 10),
            num_steps=50, method="euler", generator=rng_flow, return_diagnostics=True,
        )
        assert diag["nan_steps"] == 0
        a5_blocks.append(normalizer.denormalize(z_gen.cpu()))
        a5_labels.extend(by.cpu().tolist())
    a5_gen_sec = round(time.time() - t_f0, 2)
    a5_latents_cat = torch.cat(a5_blocks, dim=0)
    torch.save({"latents": a5_latents_cat.half(), "labels": a5_labels, "fold": fold, "rep": rep_id, "prior_aug_seed": prior_aug_seed}, rep_dir / f"latents_a5_fold_{fold}.pt")
    a5_audit = audit_fold_a5(fold, norm_latents, labels, a5_latents_cat.float(), a5_labels, normalizer, vae, device)

    report = {
        "rep_id": rep_id,
        "fold": fold,
        "seeds": {"vae_seed": vae_seed, "a3_aug_seed": a3_aug_seed, "prior_seed": prior_seed, "prior_aug_seed": prior_aug_seed},
        "vae_sha256": vae_sha,
        "vae_train_sec": vae_stats.get("train_duration_sec"),
        "vae_recon_eval": vae_eval,
        "a3_manifest_sha256": a3_meta["checksum"],
        "diffusion_sha256": diff_sha,
        "diffusion_train_sec": diff_stats.get("train_duration_sec"),
        "diffusion_gen_sec": a4_gen_sec,
        "a4_audit": a4_audit,
        "flow_sha256": flow_sha,
        "flow_train_sec": flow_stats.get("train_duration_sec"),
        "flow_gen_sec": a5_gen_sec,
        "a5_audit": a5_audit,
    }
    report_path.write_text(json.dumps(report, indent=2))

    del ds_tr, vae, diff_model, flow_model, diff_trainer, flow_trainer, vae_trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def save_replicate_slice_panel(out_root: Path, device: torch.device) -> None:
    """Plot Fold-0 axial slice comparison across available replicates (G0, G1, G2) for A4 and A5."""
    avail = []
    for rep_label in ["G0", "G1", "G2"]:
        if rep_label == "G0":
            vae_ckpt = REPO_ROOT / "runs" / "phase5_vae" / "fold_0" / "vae_fold_0.pt"
            a4_pt = REPO_ROOT / "runs" / "phase6_diffusion" / "fold_0" / "latents_a4_fold_0.pt"
            a5_pt = REPO_ROOT / "runs" / "phase7_flow" / "fold_0" / "latents_a5_fold_0.pt"
        else:
            rdir = out_root / rep_label / "fold_0"
            vae_ckpt = rdir / "vae_fold_0.pt"
            a4_pt = rdir / "latents_a4_fold_0.pt"
            a5_pt = rdir / "latents_a5_fold_0.pt"
        if vae_ckpt.exists() and a4_pt.exists() and a5_pt.exists():
            avail.append((rep_label, vae_ckpt, a4_pt, a5_pt))
    if not avail:
        return
    fig, axes = plt.subplots(2, len(avail), figsize=(3 * len(avail), 6), squeeze=False)
    from src.generators.latent_dataset import load_frozen_vae
    for col, (rep_label, vae_ckpt, a4_pt, a5_pt) in enumerate(avail):
        vae = load_frozen_vae(vae_ckpt, device)
        d4 = torch.load(a4_pt, map_location="cpu", weights_only=False)
        d5 = torch.load(a5_pt, map_location="cpu", weights_only=False)
        with torch.no_grad():
            v4 = vae.decode(d4["latents"][0:1].float().to(device)).squeeze().cpu().numpy()[40]
            v5 = vae.decode(d5["latents"][0:1].float().to(device)).squeeze().cpu().numpy()[40]
        axes[0, col].imshow(v4, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, col].set_title(f"{rep_label} — A4 Diffusion")
        axes[1, col].imshow(v5, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, col].set_title(f"{rep_label} — A5 Flow")
        for r in (0, 1):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
    fig.suptitle("Phase 8B: Fold-0 Representative Axial Slices Across Generator Replicates")
    fig.tight_layout()
    fig.savefig(out_root / "replicate_slices_fold0.png", dpi=200)
    fig.savefig(out_root / "replicate_slices_fold0.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_cancer_mamba_root()
    out_root = REPO_ROOT / "runs" / "phase8b_generators"
    out_root.mkdir(parents=True, exist_ok=True)

    all_reports = []
    for rep_id in args.replicates:
        for fold in args.folds:
            print(f"=== Phase 8B Generator Replicate G{rep_id}, Fold {fold} ===", flush=True)
            rep = train_and_gen_replicate_fold(rep_id, fold, device, data_root, out_root)
            all_reports.append(rep)
            print(
                f"G{rep_id} f{fold} done: VAE_SSIM={rep['vae_recon_eval']['ssim']:.4f}, "
                f"A4_s2r={rep['a4_audit']['s2r_nn_mean']:.2f}, A5_s2r={rep['a5_audit']['s2r_nn_mean']:.2f}",
                flush=True,
            )

    (out_root / "all_replicates_summary.json").write_text(json.dumps(all_reports, indent=2))
    save_replicate_slice_panel(out_root, device)


if __name__ == "__main__":
    main()
