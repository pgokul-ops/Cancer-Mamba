#!/usr/bin/env python3
"""OV-Augment-US v2 Pipeline: Corrected 162-run matrix + 30-run Full100 2x extension (compact artifacts)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_ovus_pipeline import (
    BATCH_SIZE,
    CLASSIFIERS,
    GEN_SEEDS,
    OPTIMIZER_STEPS,
    SEEDS,
    build_conventional_a1,
    entries_to_arrays,
    train_and_sample_generator_rep,
)
from src.augmentation.conventional_2d import apply_conventional_2d
from src.data.dataset import CLASSES, UltrasoundTensorDataset
from src.generators.vae2d import SpatialVAE2D
from src.models.classifiers_2d import build_classifier, get_param_count
from src.training.generator_trainer_2d import VAETrainer2D
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer_2d import OVTrainer2D
from src.utils.reproducibility import set_deterministic_seed


def load_v2_splits() -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]], str]:
    tensor_dict = torch.load(REPO_ROOT / "data" / "processed" / "images_224_u8.pt", map_location="cpu", weights_only=False)
    manifest = json.loads((REPO_ROOT / "data" / "splits" / "manifest_us_v2.json").read_text())
    return tensor_dict, manifest["entries"], manifest["manifest_sha256"]


def run_v2_classifier(
    run_id: str,
    clf_name: str,
    seed: int,
    tr_imgs_u8: torch.Tensor,
    tr_lbls: List[int],
    tr_ids: List[str],
    val_ds: UltrasoundTensorDataset,
    test_ds: UltrasoundTensorDataset,
    device: torch.device,
    out_dir: Path,
    manifest_sha: str,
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
    te_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    trainer = OVTrainer2D(
        model, device=device, learning_rate=lr, weight_decay=1e-4,
        use_amp=True, mixup_alpha=mixup_alpha, mixup_seed=seed + 500,
    )
    fit_stats = trainer.fit(tr_loader, max_optimizer_steps=OPTIMIZER_STEPS, checkpoint_path=None, resume=False)
    val_ev = trainer.evaluate(va_loader)
    te_ev = trainer.evaluate(te_loader)

    out = {
        "run_id": run_id,
        "manifest_v2_sha256": manifest_sha,
        "classifier": clf_name,
        "param_count": get_param_count(model),
        "seed": seed,
        "train_size": len(tr_ds),
        "fit_stats": fit_stats,
        "val_metrics": {k: v for k, v in val_ev.items() if k not in ("logits", "y_true", "image_ids")},
        "val_logits": val_ev["logits"],
        "test_metrics": {k: v for k, v in te_ev.items() if k not in ("logits", "y_true", "image_ids")},
        "test_logits": te_ev["logits"],
    }
    res_file.write_text(json.dumps(out))
    del model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_matrix162(
    t25_u8: torch.Tensor, t25_lbls: List[int], t25_ids: List[str],
    t100_u8: torch.Tensor, t100_lbls: List[int], t100_ids: List[str],
    val_ds: UltrasoundTensorDataset, test_ds: UltrasoundTensorDataset,
    device: torch.device, out_dir: Path, manifest_sha: str,
) -> None:
    a1_path = build_conventional_a1(t25_u8, t25_lbls, out_dir)
    a1_data = torch.load(a1_path, map_location="cpu", weights_only=False)
    n1 = len(t25_u8)

    gen_data = {}
    for gname in ["G0", "G1", "G2"]:
        train_and_sample_generator_rep(gname, t25_u8, t25_lbls, t25_ids, device, out_dir)
        gd = out_dir / "generators" / gname
        gen_data[gname] = {
            "A3R": torch.load(gd / "vae_recons.pt", map_location="cpu", weights_only=False),
            "A3": torch.load(gd / "synth_a3.pt", map_location="cpu", weights_only=False),
            "A4": torch.load(gd / "synth_a4.pt", map_location="cpu", weights_only=False),
            "A5": torch.load(gd / "synth_a5.pt", map_location="cpu", weights_only=False),
        }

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
    assert len(configs) == 27

    completed = 0
    for clf_name in CLASSIFIERS:
        for seed in SEEDS:
            for cfg_name, u8_x, lbls_x, ids_x, alpha in configs:
                run_id = f"{clf_name}__{cfg_name}__s{seed}"
                run_v2_classifier(run_id, clf_name, seed, u8_x, lbls_x, ids_x, val_ds, test_ds, device, out_dir, manifest_sha, mixup_alpha=alpha)
                completed += 1
                if completed % 27 == 0:
                    print(f"[v2_matrix162] Progress: {completed}/162", flush=True)


def run_full100_ext(
    t100_u8: torch.Tensor, t100_lbls: List[int], t100_ids: List[str], t100_fams: List[str],
    val_ds: UltrasoundTensorDataset, test_ds: UltrasoundTensorDataset,
    device: torch.device, out_dir: Path, manifest_sha: str,
) -> None:
    """30-run Full100 2x extension: A0R_x2 (6), A1_x2 (6), A3_x2 across G0/G1/G2 (18)."""
    ext_dir = out_dir / "full100_ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    n_full = len(t100_u8)

    # 1. Full100 Conventional 2x
    conv_path = ext_dir / "full100_conv_x2.pt"
    if not conv_path.exists():
        rng_c = np.random.default_rng(888)
        t100_f = t100_u8.float() / 255.0
        aug_imgs = [(apply_conventional_2d(t100_f[i], rng_c) * 255.0).round().clamp(0, 255).to(torch.uint8) for i in range(n_full)]
        torch.save({"images_u8": torch.stack(aug_imgs, dim=0), "labels": t100_lbls}, conv_path)
    conv_data = torch.load(conv_path, map_location="cpu", weights_only=False)

    # 2. Train 3 fresh SpatialVAE2D replicates on all 1,588 real TRAIN images (~11,800 steps = matching pilot passes/img)
    vae_steps_full = int(round(3000 * (n_full / 405.0)))
    a3_datasets = {}
    for gname in ["G0", "G1", "G2"]:
        g_seed = GEN_SEEDS[gname] + 5000
        g_dir = ext_dir / gname
        g_dir.mkdir(parents=True, exist_ok=True)
        a3_path = g_dir / "full100_a3_x2.pt"
        if not a3_path.exists():
            set_deterministic_seed(g_seed)
            ds_full = UltrasoundTensorDataset(t100_u8, t100_lbls, t100_ids, t100_fams)
            loader = DataLoader(ds_full, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
            vae = SpatialVAE2D(in_channels=1, latent_channels=8)
            vt = VAETrainer2D(vae, device=device, lr=3e-4, kl_weight=1e-4, kl_warmup_steps=500, use_amp=True)
            vae_stats = vt.fit(loader, max_steps=vae_steps_full, checkpoint_path=g_dir / "vae_full100_ckpt.pt")

            vae.eval()
            t100_f = t100_u8.float() / 255.0
            mus, recons = [], []
            with torch.no_grad():
                for i in range(0, n_full, 64):
                    xb = t100_f[i : i + 64].to(device)
                    mu, _ = vae.encode(xb)
                    mus.append(mu.cpu())
                    recons.append(vae.decode(mu).cpu())
            mu_all = torch.cat(mus, dim=0)
            recon_all = torch.cat(recons, dim=0)
            mse = float(F.mse_loss(recon_all, t100_f).item())
            psnr = float(10.0 * np.log10(1.0 / max(1e-12, mse)))

            # Same-class, DIFFERENT-family latent interpolation (1 synthetic per real image)
            rng_i = np.random.default_rng(g_seed + 11)
            by_cls = {c: [i for i, lbl in enumerate(t100_lbls) if lbl == c] for c in range(len(CLASSES))}
            syn_imgs, prov = [], []
            for i, (lbl, fam_i) in enumerate(zip(t100_lbls, t100_fams)):
                diff_fam_pool = [j for j in by_cls[lbl] if t100_fams[j] != fam_i]
                j = int(rng_i.choice(diff_fam_pool if diff_fam_pool else [k for k in by_cls[lbl] if k != i]))
                lam = float(rng_i.uniform(0.2, 0.8))
                z_int = (1.0 - lam) * mu_all[i : i + 1] + lam * mu_all[j : j + 1]
                with torch.no_grad():
                    x_dec = vae.decode(z_int.to(device)).cpu()
                syn_imgs.append((x_dec.squeeze(0) * 255.0).round().clamp(0, 255).to(torch.uint8))
                prov.append({
                    "synth_idx": i,
                    "label": lbl,
                    "class_name": CLASSES[lbl],
                    "anchor_id": t100_ids[i],
                    "anchor_family": fam_i,
                    "partner_id": t100_ids[j],
                    "partner_family": t100_fams[j],
                    "lambda": round(lam, 6),
                })
            syn_u8 = torch.stack(syn_imgs, dim=0)
            # Check exact duplicates & NN cosine
            sf = F.normalize((syn_u8[:400].float() / 255.0).flatten(1), dim=1)
            rf = F.normalize(t100_f.flatten(1), dim=1)
            max_s = (sf @ rf.T).max(dim=1).values
            qa = {
                "vae_steps": vae_steps_full,
                "vae_stats": vae_stats,
                "psnr": round(psnr, 2),
                "finite": bool(torch.isfinite(syn_u8.float()).all()),
                "nn_cos_mean": round(float(max_s.mean().item()), 4),
                "nn_cos_max": round(float(max_s.max().item()), 4),
                "exact_dup_frac": round(float((max_s > 0.9999).float().mean().item()), 4),
            }
            (g_dir / "full100_a3_qa.json").write_text(json.dumps(qa, indent=2))
            torch.save({"images_u8": syn_u8, "labels": t100_lbls, "provenance": prov}, a3_path)
            del vae
            gc.collect()
        a3_datasets[gname] = torch.load(a3_path, map_location="cpu", weights_only=False)

    ext_configs = [
        ("Full100_A0R_x2_G0", t100_u8.repeat(2, 1, 1, 1), t100_lbls * 2, [f"{x}_r{r}" for r in range(2) for x in t100_ids]),
        ("Full100_A1_x2_G0", torch.cat([t100_u8, conv_data["images_u8"]]), t100_lbls + conv_data["labels"], t100_ids + [f"f100_a1_{i}" for i in range(n_full)]),
    ] + [
        (f"Full100_A3_x2_{g}", torch.cat([t100_u8, a3_datasets[g]["images_u8"]]), t100_lbls + a3_datasets[g]["labels"], t100_ids + [f"f100_a3_{g}_{i}" for i in range(n_full)])
        for g in ["G0", "G1", "G2"]
    ]

    done = 0
    for clf_name in CLASSIFIERS:
        for seed in SEEDS:
            for cfg_name, u8_x, lbls_x, ids_x in ext_configs:
                run_id = f"{clf_name}__{cfg_name}__s{seed}"
                run_v2_classifier(run_id, clf_name, seed, u8_x, lbls_x, ids_x, val_ds, test_ds, device, out_dir, manifest_sha)
                done += 1
    print(f"[v2_full100_ext] Completed {done}/30 runs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["matrix162", "full100_ext", "both"], required=True)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "runs" / "v2_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tensor_dict, entries, manifest_sha = load_v2_splits()
    tr_all_e = [e for e in entries if e["split"] == "train"]
    tr_25_e = [e for e in entries if e["in_train_25pct"]]
    va_e = [e for e in entries if e["split"] == "val"]
    te_e = [e for e in entries if e["split"] == "test"]

    t25_u8, t25_lbls, t25_ids, _ = entries_to_arrays(tensor_dict, tr_25_e)
    t100_u8, t100_lbls, t100_ids, t100_fams = entries_to_arrays(tensor_dict, tr_all_e)
    va_u8, va_lbls, va_ids, va_fams = entries_to_arrays(tensor_dict, va_e)
    te_u8, te_lbls, te_ids, te_fams = entries_to_arrays(tensor_dict, te_e)
    val_ds = UltrasoundTensorDataset(va_u8, va_lbls, va_ids, va_fams)
    test_ds = UltrasoundTensorDataset(te_u8, te_lbls, te_ids, te_fams)

    if args.stage in ("matrix162", "both"):
        run_matrix162(t25_u8, t25_lbls, t25_ids, t100_u8, t100_lbls, t100_ids, val_ds, test_ds, device, out_dir, manifest_sha)
    if args.stage in ("full100_ext", "both"):
        run_full100_ext(t100_u8, t100_lbls, t100_ids, t100_fams, val_ds, test_ds, device, out_dir, manifest_sha)


if __name__ == "__main__":
    main()

