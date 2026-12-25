#!/usr/bin/env python3
"""OV-Augment-US: Pilot & Full 162-Run Matrix Runner (generators + 2D classifiers)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.augmentation.conventional_2d import apply_conventional_2d
from src.data.dataset import CLASSES, UltrasoundTensorDataset
from src.generators.latent_diffusion_2d import LatentDiffusion2D
from src.generators.latent_unet2d import LatentUNet2D
from src.generators.rectified_flow_2d import RectifiedFlow2D
from src.generators.vae2d import SpatialVAE2D
from src.models.classifiers_2d import build_classifier, get_param_count
from src.training.generator_trainer_2d import LatentGenTrainer2D, VAETrainer2D
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer_2d import OVTrainer2D
from src.utils.reproducibility import set_deterministic_seed

SEEDS = [42, 100, 200]
GEN_SEEDS = {"G0": 1000, "G1": 2000, "G2": 3000}
CLASSIFIERS = ["tiny_cnn_2d", "resnet18"]
OPTIMIZER_STEPS = 400
BATCH_SIZE = 32
VAE_STEPS = 3000
GEN_STEPS = 4000


def load_splits() -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]]]:
    tensor_dict = torch.load(REPO_ROOT / "data" / "processed" / "images_224_u8.pt", map_location="cpu", weights_only=False)
    manifest = json.loads((REPO_ROOT / "data" / "splits" / "manifest_us_v1.json").read_text())
    return tensor_dict, manifest["entries"]


def entries_to_arrays(tensor_dict: Dict[str, torch.Tensor], entries: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[int], List[str], List[str]]:
    imgs = torch.stack([tensor_dict[e["image_id"]].unsqueeze(0) for e in entries], dim=0)  # uint8 (N,1,224,224)
    lbls = [int(e["label"]) for e in entries]
    ids = [e["image_id"] for e in entries]
    fams = [e["family_id"] for e in entries]
    return imgs, lbls, ids, fams


def train_and_sample_generator_rep(
    rep_name: str,
    t25_imgs_u8: torch.Tensor,
    t25_lbls: List[int],
    t25_ids: List[str],
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    g_seed = GEN_SEEDS[rep_name]
    rep_dir = out_dir / "generators" / rep_name
    rep_dir.mkdir(parents=True, exist_ok=True)
    qa_file = rep_dir / "gen_qa.json"
    if qa_file.exists() and (rep_dir / "synth_a5.pt").exists():
        return json.loads(qa_file.read_text())

    set_deterministic_seed(g_seed)
    t25_ds = UltrasoundTensorDataset(t25_imgs_u8, t25_lbls, t25_ids, t25_ids)
    vae_loader = DataLoader(t25_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # 1. Train SpatialVAE2D
    vae = SpatialVAE2D(in_channels=1, latent_channels=8)
    vt = VAETrainer2D(vae, device=device, lr=3e-4, kl_weight=1e-4, kl_warmup_steps=500, use_amp=True)
    vae_stats = vt.fit(vae_loader, max_steps=VAE_STEPS, checkpoint_path=rep_dir / "vae_ckpt.pt")

    # Encode train_25pct posterior means & evaluate reconstruction QA
    vae.eval()
    t25_f = t25_imgs_u8.float() / 255.0
    mus, recons = [], []
    with torch.no_grad():
        for i in range(0, len(t25_f), 64):
            xb = t25_f[i : i + 64].to(device)
            mu, _ = vae.encode(xb)
            xh = vae.decode(mu)
            mus.append(mu.cpu())
            recons.append(xh.cpu())
    mu_all = torch.cat(mus, dim=0)
    recon_all = torch.cat(recons, dim=0)
    recon_u8 = (recon_all * 255.0).round().clamp(0, 255).to(torch.uint8)
    torch.save({"images_u8": recon_u8, "labels": t25_lbls}, rep_dir / "vae_recons.pt")

    mae = float(F.l1_loss(recon_all, t25_f).item())
    mse = float(F.mse_loss(recon_all, t25_f).item())
    psnr = float(10.0 * np.log10(1.0 / max(1e-12, mse)))

    lat_mean = mu_all.mean(dim=(0, 2, 3), keepdim=True)
    lat_std = mu_all.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-5)
    mu_norm = (mu_all - lat_mean) / lat_std
    y_t = torch.tensor(t25_lbls, dtype=torch.long)

    # 2. A3: same-class, different-source latent interpolation (7x = 2821 samples)
    rng_a3 = np.random.default_rng(g_seed + 11)
    by_cls = {c: [i for i, lbl in enumerate(t25_lbls) if lbl == c] for c in range(len(CLASSES))}
    a3_imgs, a3_lbls = [], []
    for _ in range(7):
        for i, c in enumerate(t25_lbls):
            pool = [j for j in by_cls[c] if j != i]
            j = int(rng_a3.choice(pool if pool else by_cls[c]))
            lam = float(rng_a3.uniform(0.2, 0.8))
            z_interp = (1.0 - lam) * mu_all[i : i + 1] + lam * mu_all[j : j + 1]
            with torch.no_grad():
                x_dec = vae.decode(z_interp.to(device)).cpu()
            a3_imgs.append((x_dec.squeeze(0) * 255.0).round().clamp(0, 255).to(torch.uint8))
            a3_lbls.append(c)
    torch.save({"images_u8": torch.stack(a3_imgs, dim=0), "labels": a3_lbls}, rep_dir / "synth_a3.pt")

    # 3. Train LatentDiffusion2D (A4) & LatentRectifiedFlow2D (A5)
    z_loader = DataLoader(TensorDataset(mu_norm, y_t), batch_size=BATCH_SIZE, shuffle=True)

    set_deterministic_seed(g_seed + 22)
    unet_diff = LatentUNet2D(latent_channels=8, base_channels=64, channel_mults=(1, 2), num_classes=5)
    diff = LatentDiffusion2D(unet_diff, num_timesteps=1000)
    dt = LatentGenTrainer2D(diff, device=device, lr=1e-4, ema_decay=0.999, use_amp=True)
    diff_stats = dt.fit(z_loader, max_steps=GEN_STEPS, checkpoint_path=rep_dir / "diff_ckpt.pt")

    set_deterministic_seed(g_seed + 22)
    unet_flow = LatentUNet2D(latent_channels=8, base_channels=64, channel_mults=(1, 2), num_classes=5)
    assert get_param_count(unet_diff) == get_param_count(unet_flow)
    flow = RectifiedFlow2D(unet_flow)
    ft = LatentGenTrainer2D(flow, device=device, lr=1e-4, ema_decay=0.999, use_amp=True)
    flow_stats = ft.fit(z_loader, max_steps=GEN_STEPS, checkpoint_path=rep_dir / "flow_ckpt.pt")

    # 4. Sample nested x8 (7x = 2821 synthetic images) preserving train_25pct class proportions
    target_labels = t25_lbls * 7
    def _sample_and_decode(model_obj: Any, kind: str, s_seed: int) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(s_seed)
        imgs_out = []
        for i in range(0, len(target_labels), 64):
            yb = torch.tensor(target_labels[i : i + 64], dtype=torch.long, device=device)
            if kind == "diff":
                zn = model_obj.ddim_sample(len(yb), yb, num_steps=50, eta=0.0, generator=gen)
            else:
                zn = model_obj.sample_ode(len(yb), yb, num_steps=50, method="euler", generator=gen)
            z_raw = zn * lat_std.to(device) + lat_mean.to(device)
            with torch.no_grad():
                xd = vae.decode(z_raw).cpu()
            imgs_out.append((xd * 255.0).round().clamp(0, 255).to(torch.uint8))
        return torch.cat(imgs_out, dim=0)

    t0_sd = time.time()
    a4_u8 = _sample_and_decode(dt.ema_model, "diff", g_seed + 33)
    diff_sample_sec = round(time.time() - t0_sd, 2)
    t0_sf = time.time()
    a5_u8 = _sample_and_decode(ft.ema_model, "flow", g_seed + 33)
    flow_sample_sec = round(time.time() - t0_sf, 2)

    torch.save({"images_u8": a4_u8, "labels": target_labels}, rep_dir / "synth_a4.pt")
    torch.save({"images_u8": a5_u8, "labels": target_labels}, rep_dir / "synth_a5.pt")

    # 5. QA: finite check, nearest-neighbor cosine similarity to train_25pct, duplicate rate, sample grid
    def _nn_cos(synth_u8: torch.Tensor) -> Dict[str, float]:
        sf = F.normalize((synth_u8[:400].float() / 255.0).flatten(1), dim=1)
        rf = F.normalize(t25_f.flatten(1), dim=1)
        sims = sf @ rf.T
        max_s = sims.max(dim=1).values
        return {
            "finite": bool(torch.isfinite(synth_u8.float()).all()),
            "nn_cos_mean": round(float(max_s.mean().item()), 4),
            "nn_cos_max": round(float(max_s.max().item()), 4),
            "exact_dup_frac_vs_real": round(float((max_s > 0.9999).float().mean().item()), 4),
        }

    # Save sample grid for G0
    if rep_name == "G0":
        fig, axes = plt.subplots(4, 5, figsize=(10, 8))
        row_names = ["Real (25%)", "VAE Recon", "A4 Diff (DDIM-50)", "A5 Flow (Euler-50)"]
        for c in range(5):
            idx_c = t25_lbls.index(c)
            axes[0, c].imshow(t25_f[idx_c, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[1, c].imshow((recon_u8[idx_c, 0].float() / 255.0).numpy(), cmap="gray", vmin=0, vmax=1)
            axes[2, c].imshow((a4_u8[idx_c, 0].float() / 255.0).numpy(), cmap="gray", vmin=0, vmax=1)
            axes[3, c].imshow((a5_u8[idx_c, 0].float() / 255.0).numpy(), cmap="gray", vmin=0, vmax=1)
            axes[0, c].set_title(CLASSES[c], fontsize=9)
        for r in range(4):
            axes[r, 0].set_ylabel(row_names[r], fontsize=9)
            for c in range(5):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
        fig.tight_layout()
        fig.savefig(rep_dir / "sample_grid_g0.png", dpi=150)
        plt.close(fig)

    qa = {
        "rep": rep_name,
        "gen_seed": g_seed,
        "unet_params": get_param_count(unet_diff),
        "vae_params": get_param_count(vae),
        "vae_stats": vae_stats,
        "vae_recon_qa": {"mae": round(mae, 5), "mse": round(mse, 6), "psnr": round(psnr, 2)},
        "diff_stats": {**diff_stats, "sample_sec": diff_sample_sec, "qa": _nn_cos(a4_u8)},
        "flow_stats": {**flow_stats, "sample_sec": flow_sample_sec, "qa": _nn_cos(a5_u8)},
    }
    qa_file.write_text(json.dumps(qa, indent=2))
    del vae, diff, flow, dt, ft
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return qa


def build_conventional_a1(t25_imgs_u8: torch.Tensor, t25_lbls: List[int], out_dir: Path) -> Path:
    p = out_dir / "generators" / "conv_a1_x8.pt"
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)
    t25_f = t25_imgs_u8.float() / 255.0
    aug_imgs, aug_lbls = [], []
    for _ in range(7):
        for i, lbl in enumerate(t25_lbls):
            xa = apply_conventional_2d(t25_f[i], rng)
            aug_imgs.append((xa * 255.0).round().clamp(0, 255).to(torch.uint8))
            aug_lbls.append(lbl)
    torch.save({"images_u8": torch.stack(aug_imgs, dim=0), "labels": aug_lbls}, p)
    return p


def run_single_classifier(
    run_id: str,
    clf_name: str,
    seed: int,
    tr_imgs_u8: torch.Tensor,
    tr_lbls: List[int],
    tr_ids: List[str],
    val_ds: UltrasoundTensorDataset,
    test_ds: UltrasoundTensorDataset | None,
    device: torch.device,
    out_dir: Path,
    mixup_alpha: float = 0.0,
) -> Dict[str, Any]:
    res_file = out_dir / "runs" / f"{run_id}.json"
    if res_file.exists():
        return json.loads(res_file.read_text())
    res_file.parent.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
    model = build_classifier(clf_name, num_classes=5, pretrained=(clf_name == "resnet18"))
    lr = 1e-3 if clf_name == "tiny_cnn_2d" else 3e-4

    tr_ds = UltrasoundTensorDataset(tr_imgs_u8, tr_lbls, tr_ids, tr_ids)
    sampler = ResumableShuffleSampler(len(tr_ds), base_seed=seed)
    tr_loader = DataLoader(
        tr_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    va_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    trainer = OVTrainer2D(
        model, device=device, learning_rate=lr, weight_decay=1e-4,
        use_amp=True, mixup_alpha=mixup_alpha, mixup_seed=seed + 500,
    )
    ckpt_path = out_dir / "checkpoints" / f"{run_id}.pt"
    fit_stats = trainer.fit(tr_loader, max_optimizer_steps=OPTIMIZER_STEPS, checkpoint_path=ckpt_path, resume=True)
    val_ev = trainer.evaluate(va_loader)

    out = {
        "run_id": run_id,
        "classifier": clf_name,
        "param_count": get_param_count(model),
        "seed": seed,
        "train_size": len(tr_ds),
        "fit_stats": fit_stats,
        "val_metrics": {k: v for k, v in val_ev.items() if k not in ("logits", "y_true", "image_ids")},
        "val_logits": val_ev["logits"],
    }
    if test_ds is not None:
        te_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
        te_ev = trainer.evaluate(te_loader)
        out["test_metrics"] = {k: v for k, v in te_ev.items() if k not in ("logits", "y_true", "image_ids")}
        out["test_logits"] = te_ev["logits"]

    res_file.write_text(json.dumps(out))
    del model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "runs" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tensor_dict, entries = load_splits()
    tr_all_e = [e for e in entries if e["split"] == "train"]
    tr_25_e = [e for e in entries if e["in_train_25pct"]]
    va_e = [e for e in entries if e["split"] == "val"]
    te_e = [e for e in entries if e["split"] == "test"]

    t25_u8, t25_lbls, t25_ids, _ = entries_to_arrays(tensor_dict, tr_25_e)
    t100_u8, t100_lbls, t100_ids, _ = entries_to_arrays(tensor_dict, tr_all_e)
    va_u8, va_lbls, va_ids, va_fams = entries_to_arrays(tensor_dict, va_e)
    te_u8, te_lbls, te_ids, te_fams = entries_to_arrays(tensor_dict, te_e)
    val_ds = UltrasoundTensorDataset(va_u8, va_lbls, va_ids, va_fams)
    test_ds = UltrasoundTensorDataset(te_u8, te_lbls, te_ids, te_fams)

    if args.mode == "pilot":
        t0 = time.time()
        r_tiny = run_single_classifier("pilot_tiny_a0_s42", "tiny_cnn_2d", 42, t25_u8, t25_lbls, t25_ids, val_ds, None, device, out_dir)
        r_res = run_single_classifier("pilot_res18_a0_s42", "resnet18", 42, t25_u8, t25_lbls, t25_ids, val_ds, None, device, out_dir)
        qa_g0 = train_and_sample_generator_rep("G0", t25_u8, t25_lbls, t25_ids, device, out_dir)
        a4_data = torch.load(out_dir / "generators" / "G0" / "synth_a4.pt", map_location="cpu", weights_only=False)
        n_1x = len(t25_u8)
        x2_u8 = torch.cat([t25_u8, a4_data["images_u8"][:n_1x]], dim=0)
        x2_lbls = t25_lbls + a4_data["labels"][:n_1x]
        x2_ids = t25_ids + [f"a4_{i}" for i in range(n_1x)]
        r_a4 = run_single_classifier("pilot_tiny_a4_x2_s42", "tiny_cnn_2d", 42, x2_u8, x2_lbls, x2_ids, val_ds, None, device, out_dir)

        pilot_wall = round(time.time() - t0, 2)
        est_gen_sec = (qa_g0["vae_stats"]["duration_sec"] + qa_g0["diff_stats"]["duration_sec"] + qa_g0["flow_stats"]["duration_sec"] + qa_g0["diff_stats"]["sample_sec"] + qa_g0["flow_stats"]["sample_sec"]) * 3.0
        est_clf_sec = 81 * (r_tiny["fit_stats"]["train_duration_sec"] + r_res["fit_stats"]["train_duration_sec"])
        est_total_sec = est_gen_sec + est_clf_sec
        est_cu = (est_total_sec / 3600.0) * 1.4  # conservative 1.4 CU/hr on T4

        summary = {
            "pilot_wall_sec": pilot_wall,
            "tiny_a0": r_tiny["val_metrics"],
            "tiny_a0_sec": r_tiny["fit_stats"]["train_duration_sec"],
            "res18_a0": r_res["val_metrics"],
            "res18_a0_sec": r_res["fit_stats"]["train_duration_sec"],
            "tiny_a4_x2": r_a4["val_metrics"],
            "g0_qa": qa_g0,
            "projected_full_study": {
                "est_gen_sec": round(est_gen_sec, 1),
                "est_clf_sec": round(est_clf_sec, 1),
                "est_total_min": round(est_total_sec / 60.0, 1),
                "est_cu_at_1_4_per_hr": round(est_cu, 2),
                "fits_30_cu_cap": est_cu < 25.0,
            },
        }
        (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return

    # FULL 162-RUN MATRIX
    a1_path = build_conventional_a1(t25_u8, t25_lbls, out_dir)
    a1_data = torch.load(a1_path, map_location="cpu", weights_only=False)
    n1 = len(t25_u8)

    gen_qas = {}
    gen_data = {}
    for gname in ["G0", "G1", "G2"]:
        gen_qas[gname] = train_and_sample_generator_rep(gname, t25_u8, t25_lbls, t25_ids, device, out_dir)
        gd = out_dir / "generators" / gname
        gen_data[gname] = {
            "A3R": torch.load(gd / "vae_recons.pt", map_location="cpu", weights_only=False),
            "A3": torch.load(gd / "synth_a3.pt", map_location="cpu", weights_only=False),
            "A4": torch.load(gd / "synth_a4.pt", map_location="cpu", weights_only=False),
            "A5": torch.load(gd / "synth_a5.pt", map_location="cpu", weights_only=False),
        }

    # Build 27 configs per (classifier, seed) = 21 G0 + 6 (G1/G2 at x8 for A3/A4/A5) -> 27 * 2 * 3 = 162 runs!
    configs: List[Tuple[str, torch.Tensor, List[int], List[str], float]] = []
    configs.append(("A0_x1_G0", t25_u8, t25_lbls, t25_ids, 0.0))
    for k in (2, 4, 8):
        configs.append((f"A0R_x{k}_G0", t25_u8.repeat(k, 1, 1, 1), t25_lbls * k, [f"{x}_r{r}" for r in range(k) for x in t25_ids], 0.0))
        n_syn = (k - 1) * n1
        configs.append((f"A1_x{k}_G0", torch.cat([t25_u8, a1_data["images_u8"][:n_syn]]), t25_lbls + a1_data["labels"][:n_syn], t25_ids + [f"a1_{i}" for i in range(n_syn)], 0.0))
    for alpha, tag in [(0.1, "01"), (0.2, "02"), (0.5, "05")]:
        configs.append((f"A2_a{tag}_G0", t25_u8, t25_lbls, t25_ids, alpha))

    a3r = gen_data["G0"]["A3R"]
    configs.append(("A3R_x2_G0", torch.cat([t25_u8, a3r["images_u8"]]), t25_lbls + a3r["labels"], t25_ids + [f"a3r_{i}" for i in range(n1)], 0.0))

    for gname in ["G0", "G1", "G2"]:
        ks = (2, 4, 8) if gname == "G0" else (8,)
        for mname in ["A3", "A4", "A5"]:
            sd = gen_data[gname][mname]
            for k in ks:
                n_syn = (k - 1) * n1
                configs.append((
                    f"{mname}_x{k}_{gname}",
                    torch.cat([t25_u8, sd["images_u8"][:n_syn]]),
                    t25_lbls + sd["labels"][:n_syn],
                    t25_ids + [f"{mname}_{gname}_{i}" for i in range(n_syn)],
                    0.0,
                ))
    configs.append(("Full100_G0", t100_u8, t100_lbls, t100_ids, 0.0))
    assert len(configs) == 27, f"Expected 27 configs, got {len(configs)}"

    completed = 0
    for clf_name in CLASSIFIERS:
        for seed in SEEDS:
            for cfg_name, u8_x, lbls_x, ids_x, alpha in configs:
                run_id = f"{clf_name}__{cfg_name}__s{seed}"
                run_single_classifier(run_id, clf_name, seed, u8_x, lbls_x, ids_x, val_ds, test_ds, device, out_dir, mixup_alpha=alpha)
                completed += 1
                if completed % 18 == 0:
                    print(f"[full] Progress: {completed}/162 runs completed", flush=True)

    print(f"[full] All {completed} runs completed cleanly.")


if __name__ == "__main__":
    main()

