#!/usr/bin/env python3
"""
Cancer-Mamba Architecture Suite on OV-Augment-US v2:
  - --mode bench: T4 cost & throughput pilot (FlatMamba2D, patch=4, window=1, MAE/CNN-AE pretraining)
  - --mode pretrain: 3-seed masked pretraining on v2 real TRAIN (1,588) only
  - --mode full --variant <name|all>: 18-run Full100 matrix per variant
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_ovus_pipeline import BATCH_SIZE, OPTIMIZER_STEPS, SEEDS, entries_to_arrays
from scripts.experiments.run_ovus_v2_pipeline import load_v2_splits
from src.data.dataset import UltrasoundTensorDataset
from src.models.classifiers_2d import TinyCNN2D, get_param_count
from src.models.flat_mamba_2d import FlatMamba2D
from src.models.hierarchical_mamba_2d import HierarchicalMamba2D
from src.pretraining.masked_ae_2d import (
    HierarchicalMambaMAE2D,
    TinyCNN2DAutoencoder,
    load_pretrained_backbone_weights,
)
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer_2d import OVTrainer2D
from src.utils.reproducibility import set_deterministic_seed

NEW_ARCH_VARIANTS = [
    "flat_mamba",
    "hier_w1",
    "hier_w5",
    "hier_w10",
    "hier_p4",
    "hier_p16",
    "hier_d64",
    "hier_d96",
    "hier_meanpool",
]
PRETRAIN_DOWNSTREAM_VARIANTS = [
    "hier_mae_pretrain",
    "cnn_ae_pretrain",
]
ALL_VARIANTS = NEW_ARCH_VARIANTS + PRETRAIN_DOWNSTREAM_VARIANTS

CONFIG_NAMES = [
    "Full100_G0",
    "Full100_A0R_x2_G0",
    "Full100_A1_x2_G0",
    "Full100_A3_x2_G0",
    "Full100_A3_x2_G1",
    "Full100_A3_x2_G2",
]

# 40 epochs over 1,588 TRAIN images at batch_size=32 (~50 steps/epoch) -> 2,000 steps
PRETRAIN_STEPS = 2000


def _model_sha(model: nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(model.state_dict().items()):
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def build_variant_model(variant: str) -> nn.Module:
    if variant == "hier_w2":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, window_size=2)
    if variant == "flat_mamba":
        return FlatMamba2D(in_channels=1, num_classes=5, d_model=128, n_layers=4, patch_size=8, dropout=0.2)
    if variant == "hier_w1":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, window_size=1)
    if variant == "hier_w5":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, window_size=5)
    if variant == "hier_w10":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, window_size=10)
    if variant == "hier_p4":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, patch_size=4)
    if variant == "hier_p16":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, patch_size=16)
    if variant == "hier_d64":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, d_model=64)
    if variant == "hier_d96":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, d_model=96)
    if variant == "hier_meanpool":
        return HierarchicalMamba2D(in_channels=1, num_classes=5, token_reduction="mean_pool")
    if variant == "hier_mae_pretrain":
        return HierarchicalMamba2D(in_channels=1, num_classes=5)
    if variant == "cnn_ae_pretrain":
        return TinyCNN2D(in_channels=1, num_classes=5, dropout=0.3)
    raise ValueError(f"Unknown variant: {variant}")


@torch.no_grad()
def measure_inference_throughput(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    n_imgs = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for x, _, _, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            _ = model(x)
        n_imgs += x.size(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.time() - t0)
    return round(n_imgs / dt, 2)


def pretrain_one(
    arch_type: str,
    seed: int,
    tr_u8: torch.Tensor,
    tr_lbls: List[int],
    tr_ids: List[str],
    device: torch.device,
    out_dir: Path,
    manifest_sha: str,
    max_steps: int = PRETRAIN_STEPS,
) -> Dict[str, Any]:
    pdir = out_dir / "pretrain" / f"{arch_type}_s{seed}"
    enc_path = pdir / "encoder.pt"
    meta_path = pdir / "pretrain_meta.json"
    if enc_path.exists() and meta_path.exists() and max_steps == PRETRAIN_STEPS:
        return json.loads(meta_path.read_text())
    pdir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
    if arch_type == "mamba_mae":
        model: nn.Module = HierarchicalMambaMAE2D(
            in_channels=1, d_model=128, d_dec=64, patch_size=8, window_size=2,
            mask_ratio=0.45, mask_strategy="hybrid",
        ).to(device)
    elif arch_type == "cnn_ae":
        model = TinyCNN2DAutoencoder(
            in_channels=1, patch_size=8, mask_ratio=0.45, mask_strategy="hybrid",
        ).to(device)
    else:
        raise ValueError(f"Unknown pretrain arch_type: {arch_type}")

    tr_ds = UltrasoundTensorDataset(tr_u8, tr_lbls, tr_ids, tr_ids)
    sampler = ResumableShuffleSampler(len(tr_ds), base_seed=seed)
    loader = DataLoader(
        tr_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.time()

    step = 0
    epoch = 0
    last_loss = 0.0
    model.train()
    while step < max_steps:
        sampler.set_epoch_and_offset(epoch, 0)
        epoch += 1
        for x, _, _, _ in loader:
            if step >= max_steps:
                break
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            last_loss = float(loss.item())
            step += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    else:
        peak_vram = 0.0
    wall = round(time.time() - t0, 2)

    if max_steps == PRETRAIN_STEPS:
        torch.save(
            {
                "arch_type": arch_type,
                "seed": seed,
                "steps": step,
                "manifest_v2_sha256": manifest_sha,
                "encoder_state_dict": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()},
            },
            enc_path,
        )
    meta = {
        "arch_type": arch_type,
        "seed": seed,
        "steps": step,
        "train_images": len(tr_ds),
        "total_params": get_param_count(model),
        "encoder_params": get_param_count(model.encoder),
        "final_masked_loss": round(last_loss, 6),
        "wall_sec": wall,
        "peak_vram_mb": peak_vram,
        "manifest_v2_sha256": manifest_sha,
    }
    if max_steps == PRETRAIN_STEPS:
        meta_path.write_text(json.dumps(meta, indent=2))
    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def run_one_classifier(
    variant: str,
    cfg_name: str,
    seed: int,
    tr_u8: torch.Tensor,
    tr_lbls: List[int],
    tr_ids: List[str],
    val_ds: UltrasoundTensorDataset,
    test_ds: Optional[UltrasoundTensorDataset],
    device: torch.device,
    out_dir: Path,
    manifest_sha: str,
    max_steps: int = OPTIMIZER_STEPS,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    run_id = f"{variant}__{cfg_name}__s{seed}"
    res_file = out_dir / "runs" / variant / f"{run_id}.json"
    if save_artifacts and verify_classifier_run_complete(out_dir, variant, run_id, manifest_sha):
        return json.loads(res_file.read_text())
    if save_artifacts:
        res_file.parent.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
    model = build_variant_model(variant)

    pretrain_ckpt_sha = None
    if variant in ("hier_mae_pretrain", "cnn_ae_pretrain"):
        arch_key = "mamba_mae" if variant == "hier_mae_pretrain" else "cnn_ae"
        fam_key = "mamba" if variant == "hier_mae_pretrain" else "cnn"
        enc_path = out_dir / "pretrain" / f"{arch_key}_s{seed}" / "encoder.pt"
        if not enc_path.exists():
            raise FileNotFoundError(f"Missing pretrain encoder {enc_path}. Run --mode pretrain first.")
        ckpt = torch.load(enc_path, map_location="cpu", weights_only=False)
        load_pretrained_backbone_weights(model, ckpt["encoder_state_dict"], arch_family=fam_key)
        pretrain_ckpt_sha = hashlib.sha256(enc_path.read_bytes()).hexdigest()

    init_sha = _model_sha(model)
    tr_ds = UltrasoundTensorDataset(tr_u8, tr_lbls, tr_ids, tr_ids)
    sampler = ResumableShuffleSampler(len(tr_ds), base_seed=seed)
    tr_loader = DataLoader(
        tr_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    va_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    trainer = OVTrainer2D(model, device=device, learning_rate=0.001, weight_decay=0.0001, use_amp=True)
    fit_stats = trainer.fit(tr_loader, max_optimizer_steps=max_steps, checkpoint_path=None, resume=False)
    val_ev = trainer.evaluate(va_loader)

    out: Dict[str, Any] = {
        "run_id": run_id,
        "variant": variant,
        "config": cfg_name,
        "seed": seed,
        "manifest_v2_sha256": manifest_sha,
        "init_weight_sha256": init_sha,
        "pretrain_ckpt_sha256": pretrain_ckpt_sha,
        "param_count": get_param_count(model),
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
        out["inference_imgs_per_sec"] = measure_inference_throughput(model, te_loader, device)

    if save_artifacts:
        wdir = out_dir / "weights" / variant
        wdir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu().half() for k, v in model.state_dict().items()}, wdir / f"{run_id}_fp16.pt")
        res_file.write_text(json.dumps(out))

    del model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def build_18_configs(t100_u8: torch.Tensor, t100_lbls: List[int], t100_ids: List[str]) -> List[Any]:
    ext_dir = REPO_ROOT / "runs" / "v2_full" / "full100_ext"
    conv_data = torch.load(ext_dir / "full100_conv_x2.pt", map_location="cpu", weights_only=False)
    n_full = len(t100_u8)
    configs = [
        ("Full100_G0", t100_u8, t100_lbls, t100_ids),
        ("Full100_A0R_x2_G0", t100_u8.repeat(2, 1, 1, 1), t100_lbls * 2, [f"{x}_r{r}" for r in range(2) for x in t100_ids]),
        ("Full100_A1_x2_G0", torch.cat([t100_u8, conv_data["images_u8"]]), t100_lbls + conv_data["labels"], t100_ids + [f"f100_a1_{i}" for i in range(n_full)]),
    ]
    for g in ["G0", "G1", "G2"]:
        a3_data = torch.load(ext_dir / g / "full100_a3_x2.pt", map_location="cpu", weights_only=False)
        configs.append((
            f"Full100_A3_x2_{g}",
            torch.cat([t100_u8, a3_data["images_u8"]]),
            t100_lbls + a3_data["labels"],
            t100_ids + [f"f100_a3_{g}_{i}" for i in range(n_full)],
        ))
    return configs


def verify_classifier_run_complete(out_dir: Path, variant: str, run_id: str, manifest_sha: str) -> bool:
    res_file = out_dir / "runs" / variant / f"{run_id}.json"
    w_file = out_dir / "weights" / variant / f"{run_id}_fp16.pt"
    if not (res_file.exists() and w_file.exists()):
        return False
    try:
        d = json.loads(res_file.read_text())
        return (
            d.get("run_id") == run_id
            and d.get("manifest_v2_sha256") == manifest_sha
            and d.get("fit_stats", {}).get("optimizer_steps") == OPTIMIZER_STEPS
            and len(d.get("test_logits", [])) == 348
        )
    except Exception:
        return False


def verify_pretrain_complete(out_dir: Path, arch_type: str, seed: int, manifest_sha: str) -> bool:
    pdir = out_dir / "pretrain" / f"{arch_type}_s{seed}"
    enc_path = pdir / "encoder.pt"
    meta_path = pdir / "pretrain_meta.json"
    if not (enc_path.exists() and meta_path.exists()):
        return False
    try:
        m = json.loads(meta_path.read_text())
        return m.get("manifest_v2_sha256") == manifest_sha and m.get("steps") == PRETRAIN_STEPS
    except Exception:
        return False


def build_suite_manifest(out_dir: Path, manifest_sha: str) -> Dict[str, Any]:
    ext_dir = REPO_ROOT / "runs" / "v2_full" / "full100_ext"
    provenance = {
        "manifest_v2_sha256": manifest_sha,
        "conv_x2_sha256": hashlib.sha256((ext_dir / "full100_conv_x2.pt").read_bytes()).hexdigest(),
    }
    for g in ("G0", "G1", "G2"):
        p = ext_dir / g / "full100_a3_x2.pt"
        provenance[f"a3_{g}_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Verify archived hier_w2 baselines
    m2d_dir = REPO_ROOT / "runs" / "v2_mamba2d" / "runs"
    archived_hier_w2 = sorted(p.name for p in m2d_dir.glob("mamba2d__Full100*.json"))
    assert len(archived_hier_w2) == 18, f"Expected 18 archived hier_w2 runs, got {len(archived_hier_w2)}"
    for fname in archived_hier_w2:
        d = json.loads((m2d_dir / fname).read_text())
        assert d["manifest_v2_sha256"] == manifest_sha, f"Hash mismatch in archived {fname}"

    pretrain_jobs = []
    for arch in ("mamba_mae", "cnn_ae"):
        for seed in SEEDS:
            pretrain_jobs.append({
                "job_id": f"pretrain__{arch}__s{seed}",
                "arch_type": arch,
                "seed": seed,
                "steps": PRETRAIN_STEPS,
                "batch": "batch6_pretrain_downstream",
            })

    def _assign_batch(variant: str, cfg_name: str) -> str:
        if variant in PRETRAIN_DOWNSTREAM_VARIANTS:
            return "batch6_pretrain_downstream"
        if cfg_name == "Full100_G0":
            return "batch1_real_only"
        if variant in ("hier_w1", "hier_w5", "hier_w10", "hier_p16"):
            return "batch2_hier_fast_a"
        if variant in ("hier_d64", "hier_d96", "hier_meanpool"):
            return "batch3_hier_fast_b"
        if variant == "flat_mamba":
            return "batch4_flat_aug"
        if variant == "hier_p4":
            return "batch5_p4_aug"
        raise ValueError(f"Unassigned batch for {variant}, {cfg_name}")

    classifier_jobs = []
    for variant in ALL_VARIANTS:
        for cfg_name in CONFIG_NAMES:
            for seed in SEEDS:
                classifier_jobs.append({
                    "run_id": f"{variant}__{cfg_name}__s{seed}",
                    "variant": variant,
                    "config": cfg_name,
                    "seed": seed,
                    "steps": OPTIMIZER_STEPS,
                    "batch": _assign_batch(variant, cfg_name),
                })

    assert len(pretrain_jobs) == 6
    assert len(classifier_jobs) == 198
    assert len({j["run_id"] for j in classifier_jobs}) == 198

    # Derive cost projection directly from manifest + bench_projection.json
    bench_file = out_dir / "bench_projection.json"
    projection: Dict[str, Any] = {}
    if bench_file.exists():
        bench = json.loads(bench_file.read_text())
        cb = bench["classifier_benchmarks"]
        pb = bench["pretrain_benchmarks"]
        sec_map = {k: v["est_400_sec"] for k, v in cb.items()}
        sec_map["hier_mae_pretrain"] = 170.0
        sec_map["cnn_ae_pretrain"] = 5.0
        psec_map = {k: v["est_2000_sec"] for k, v in pb.items()}

        batch_secs: Dict[str, float] = {}
        for j in classifier_jobs:
            batch_secs[j["batch"]] = batch_secs.get(j["batch"], 0.0) + sec_map[j["variant"]]
        for j in pretrain_jobs:
            batch_secs[j["batch"]] = batch_secs.get(j["batch"], 0.0) + psec_map[j["arch_type"]]
        # Add ~180s to batch1 for matched hier_w2 vs flat_mamba timing
        batch_secs["batch1_real_only"] = batch_secs.get("batch1_real_only", 0.0) + 180.0

        total_sec = sum(batch_secs.values())
        projection = {
            "total_classifier_fits": len(classifier_jobs),
            "total_pretrain_runs": len(pretrain_jobs),
            "total_hours": round(total_sec / 3600.0, 2),
            "est_remaining_cu_at_1_32": round((total_sec / 3600.0) * 1.32, 2),
            "est_remaining_cu_at_1_40": round((total_sec / 3600.0) * 1.40, 2),
            "est_remaining_cu_at_1_96": round((total_sec / 3600.0) * 1.96, 2),
            "pilot_cu_spent": 1.07,
            "est_total_cu_at_1_40": round(1.07 + (total_sec / 3600.0) * 1.40, 2),
            "est_total_cu_at_1_96": round(1.07 + (total_sec / 3600.0) * 1.96, 2),
            "batch_hours": {k: round(v / 3600.0, 3) for k, v in sorted(batch_secs.items())},
        }

    manifest = {
        "provenance": provenance,
        "reused_baselines": {
            "hier_w2_runs_dir": "runs/v2_mamba2d/runs",
            "hier_w2_count": len(archived_hier_w2),
            "cnn_runs_dir": "runs/v2_full/runs",
        },
        "pretrain_jobs": pretrain_jobs,
        "classifier_jobs": classifier_jobs,
        "projection": projection,
    }
    (out_dir / "suite_manifest.json").write_text(json.dumps(manifest, indent=2))
    (REPO_ROOT / "scripts" / "experiments" / "mamba_suite_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def run_matched_primary_bench(
    t100_u8: torch.Tensor,
    t100_lbls: List[int],
    t100_ids: List[str],
    test_ds: UltrasoundTensorDataset,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Matched same-T4 timing comparison: hier_w2 vs flat_mamba with identical warmup, batch size, AMP, and backend."""
    bench_out: Dict[str, Any] = {}
    tr_ds = UltrasoundTensorDataset(t100_u8, t100_lbls, t100_ids, t100_ids)
    te_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    for variant in ("hier_w2", "flat_mamba"):
        set_deterministic_seed(42)
        model = build_variant_model(variant)
        sampler = ResumableShuffleSampler(len(tr_ds), base_seed=42)
        tr_loader = DataLoader(
            tr_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
            generator=torch.Generator().manual_seed(42), num_workers=0,
        )
        trainer = OVTrainer2D(model, device=device, learning_rate=0.001, weight_decay=0.0001, use_amp=True)
        # 10-step warmup before timed 400-step benchmark
        _ = trainer.fit(tr_loader, max_optimizer_steps=10, checkpoint_path=None, resume=False)
        set_deterministic_seed(42)
        model = build_variant_model(variant)
        sampler = ResumableShuffleSampler(len(tr_ds), base_seed=42)
        tr_loader = DataLoader(
            tr_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
            generator=torch.Generator().manual_seed(42), num_workers=0,
        )
        trainer = OVTrainer2D(model, device=device, learning_rate=0.001, weight_decay=0.0001, use_amp=True)
        fit_stats = trainer.fit(tr_loader, max_optimizer_steps=OPTIMIZER_STEPS, checkpoint_path=None, resume=False)
        inf_ips = measure_inference_throughput(model, te_loader, device)
        bench_out[variant] = {
            "param_count": get_param_count(model),
            "train_duration_sec": fit_stats["train_duration_sec"],
            "peak_vram_mb": fit_stats["peak_vram_mb"],
            "inference_imgs_per_sec": inf_ips,
        }
        del model, trainer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (out_dir / "matched_primary_bench.json").write_text(json.dumps(bench_out, indent=2))
    return bench_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["manifest", "bench", "pretrain", "batch", "full"], required=True)
    parser.add_argument("--variant", default="all")
    parser.add_argument("--batch", default="")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--configs", nargs="*", default=None)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "runs" / "v2_mamba_suite"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tensor_dict, entries, manifest_sha = load_v2_splits()
    tr_all_e = [e for e in entries if e["split"] == "train"]
    va_e = [e for e in entries if e["split"] == "val"]
    te_e = [e for e in entries if e["split"] == "test"]

    t100_u8, t100_lbls, t100_ids, _ = entries_to_arrays(tensor_dict, tr_all_e)
    va_u8, va_lbls, va_ids, va_fams = entries_to_arrays(tensor_dict, va_e)
    te_u8, te_lbls, te_ids, te_fams = entries_to_arrays(tensor_dict, te_e)
    val_ds = UltrasoundTensorDataset(va_u8, va_lbls, va_ids, va_fams)
    test_ds = UltrasoundTensorDataset(te_u8, te_lbls, te_ids, te_fams)

    if args.mode == "manifest":
        manifest = build_suite_manifest(out_dir, manifest_sha)
        print(json.dumps({
            "provenance": manifest["provenance"],
            "reused_baselines": manifest["reused_baselines"],
            "pretrain_jobs": len(manifest["pretrain_jobs"]),
            "classifier_jobs": len(manifest["classifier_jobs"]),
            "projection": manifest["projection"],
        }, indent=2))
        return

    if args.mode == "bench":
        # Benchmark 100 steps per classifier variant and 200 steps per pretrainer for fast, accurate T4 cost projection.
        bench_specs = [
            ("flat_mamba", 100),
            ("hier_p4", 100),
            ("hier_w1", 100),
            ("hier_w5", 100),
            ("hier_w10", 100),
            ("hier_p16", 100),
            ("hier_d64", 100),
            ("hier_d96", 100),
            ("hier_meanpool", 100),
        ]
        results: Dict[str, Any] = {"classifier_benchmarks": {}, "pretrain_benchmarks": {}}
        for v, steps in bench_specs:
            r = run_one_classifier(
                v, "bench", 42, t100_u8, t100_lbls, t100_ids, val_ds, test_ds,
                device, out_dir, manifest_sha, max_steps=steps, save_artifacts=False,
            )
            est_400_sec = r["fit_stats"]["train_duration_sec"] * (400.0 / steps)
            results["classifier_benchmarks"][v] = {
                "measured_steps": steps,
                "measured_sec": r["fit_stats"]["train_duration_sec"],
                "est_400_sec": round(est_400_sec, 2),
                "est_18_runs_hr": round((est_400_sec * 18.0) / 3600.0, 3),
                "peak_vram_mb": r["fit_stats"]["peak_vram_mb"],
                "param_count": r["param_count"],
                "inference_imgs_per_sec": r.get("inference_imgs_per_sec", 0.0),
            }
            print(f"[bench] {v}: {results['classifier_benchmarks'][v]}", flush=True)
            (out_dir / "bench_projection.json").write_text(json.dumps(results, indent=2))

        for p_arch in ("mamba_mae", "cnn_ae"):
            pm = pretrain_one(p_arch, 42, t100_u8, t100_lbls, t100_ids, device, out_dir, manifest_sha, max_steps=200)
            est_full_sec = pm["wall_sec"] * (PRETRAIN_STEPS / 200.0)
            results["pretrain_benchmarks"][p_arch] = {
                "measured_steps": 200,
                "measured_sec": pm["wall_sec"],
                "est_2000_sec": round(est_full_sec, 2),
                "est_3_seeds_hr": round((est_full_sec * 3.0) / 3600.0, 3),
                "peak_vram_mb": pm["peak_vram_mb"],
                "total_params": pm["total_params"],
            }
            print(f"[bench] {p_arch}: {results['pretrain_benchmarks'][p_arch]}", flush=True)
            (out_dir / "bench_projection.json").write_text(json.dumps(results, indent=2))

        # Pretrained downstream variants reuse hier_w2 (170s) and TinyCNN2D (~5s)
        default_18_hr = (170.0 * 18.0) / 3600.0
        cnn_18_hr = (5.0 * 18.0) / 3600.0
        cls_hr = sum(v["est_18_runs_hr"] for v in results["classifier_benchmarks"].values()) + default_18_hr + cnn_18_hr
        pre_hr = sum(v["est_3_seeds_hr"] for v in results["pretrain_benchmarks"].values())
        total_hr = cls_hr + pre_hr
        # T4 burn rate: nominal 1.40 CU/hr, conservative 1.96 CU/hr
        results["projection"] = {
            "total_classifier_fits": len(ALL_VARIANTS) * len(CONFIG_NAMES) * len(SEEDS),
            "total_pretrain_runs": 6,
            "total_estimated_hours": round(total_hr, 2),
            "est_cu_at_1_4": round(total_hr * 1.40, 2),
            "est_cu_at_1_96": round(total_hr * 1.96, 2),
            "fits_20_cu_cap_nominal": (total_hr * 1.40) < 18.0,
            "fits_20_cu_cap_conservative": (total_hr * 1.96) < 18.0,
        }
        (out_dir / "bench_projection.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))
        return

    if args.mode == "pretrain":
        pre_summary = []
        for arch in ("mamba_mae", "cnn_ae"):
            for seed in SEEDS:
                pre_summary.append(pretrain_one(arch, seed, t100_u8, t100_lbls, t100_ids, device, out_dir, manifest_sha))
        (out_dir / "pretrain_summary.json").write_text(json.dumps(pre_summary, indent=2))
        print(json.dumps(pre_summary, indent=2))
        return

    if args.mode == "batch":
        if not args.batch:
            raise ValueError("--batch is required when --mode batch is set.")
        manifest_path = out_dir / "suite_manifest.json"
        if not manifest_path.exists():
            manifest_path = REPO_ROOT / "scripts" / "experiments" / "mamba_suite_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else build_suite_manifest(out_dir, manifest_sha)
        cfg_map = {name: (u8, lbls, ids) for name, u8, lbls, ids in build_18_configs(t100_u8, t100_lbls, t100_ids)}

        # Run pretrain jobs assigned to this batch first (e.g. batch6_pretrain_downstream)
        pjobs = [j for j in manifest["pretrain_jobs"] if j["batch"] == args.batch]
        for pj in pjobs:
            if not verify_pretrain_complete(out_dir, pj["arch_type"], pj["seed"], manifest_sha):
                pretrain_one(pj["arch_type"], pj["seed"], t100_u8, t100_lbls, t100_ids, device, out_dir, manifest_sha)

        cjobs = [j for j in manifest["classifier_jobs"] if j["batch"] == args.batch]
        if args.variants:
            cjobs = [j for j in cjobs if j["variant"] in set(args.variants)]
        if args.configs:
            cjobs = [j for j in cjobs if j["config"] in set(args.configs)]
        if not cjobs and not pjobs:
            raise ValueError(f"No jobs found for batch={args.batch}")

        if args.batch == "batch1_real_only":
            run_matched_primary_bench(t100_u8, t100_lbls, t100_ids, test_ds, device, out_dir)

        for idx, cj in enumerate(cjobs, 1):
            v, cfg_name, seed = cj["variant"], cj["config"], cj["seed"]
            tr_u8, tr_lbls, tr_ids = cfg_map[cfg_name]
            t_start = time.time()
            run_one_classifier(
                v, cfg_name, seed, tr_u8, tr_lbls, tr_ids,
                val_ds, test_ds, device, out_dir, manifest_sha,
            )
            print(f"[{args.batch}] ({idx}/{len(cjobs)}) {cj['run_id']} done in {time.time() - t_start:.1f}s", flush=True)
        return

    variants = ALL_VARIANTS if args.variant == "all" else [args.variant]
    configs = build_18_configs(t100_u8, t100_lbls, t100_ids)
    for variant in variants:
        if variant not in ALL_VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        for cfg_name, tr_u8, tr_lbls, tr_ids in configs:
            for seed in SEEDS:
                run_one_classifier(
                    variant, cfg_name, seed, tr_u8, tr_lbls, tr_ids,
                    val_ds, test_ds, device, out_dir, manifest_sha,
                )
        print(f"[suite] Completed 18 runs for {variant}")


if __name__ == "__main__":
    main()

