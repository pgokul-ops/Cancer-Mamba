#!/usr/bin/env python3
"""Run HierarchicalMamba2D on OV-Augment-US v2: smoke test + 18-run Full100 comparison."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_ovus_pipeline import BATCH_SIZE, OPTIMIZER_STEPS, SEEDS, entries_to_arrays
from scripts.experiments.run_ovus_v2_pipeline import load_v2_splits
from src.data.dataset import UltrasoundTensorDataset
from src.models.classifiers_2d import get_param_count
from src.models.hierarchical_mamba_2d import HierarchicalMamba2D
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer_2d import OVTrainer2D
from src.utils.reproducibility import set_deterministic_seed


def _model_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(model.state_dict().items()):
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_one(
    cfg_name: str,
    seed: int,
    tr_u8: torch.Tensor,
    tr_lbls: List[int],
    tr_ids: List[str],
    val_ds: UltrasoundTensorDataset,
    test_ds: UltrasoundTensorDataset | None,
    device: torch.device,
    out_dir: Path,
    manifest_sha: str,
    save_weights: bool = True,
) -> Dict[str, Any]:
    run_id = f"mamba2d__{cfg_name}__s{seed}"
    res_file = out_dir / "runs" / f"{run_id}.json"
    if res_file.exists():
        return json.loads(res_file.read_text())
    res_file.parent.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(seed)
    model = HierarchicalMamba2D(
        in_channels=1,
        num_classes=5,
        d_model=128,
        patch_size=8,
        image_shape=(224, 224),
        window_size=2,
        local_layers=2,
        global_layers=2,
        token_reduction="learned_proj",
        d_state=16,
        expand=1.5,
        d_conv=4,
        dropout=0.2,
    )
    init_sha = _model_sha(model)

    tr_ds = UltrasoundTensorDataset(tr_u8, tr_lbls, tr_ids, tr_ids)
    sampler = ResumableShuffleSampler(len(tr_ds), base_seed=seed)
    tr_loader = DataLoader(
        tr_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    va_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    trainer = OVTrainer2D(
        model, device=device, learning_rate=0.001, weight_decay=0.0001, use_amp=True,
    )
    fit_stats = trainer.fit(tr_loader, max_optimizer_steps=OPTIMIZER_STEPS, checkpoint_path=None, resume=False)
    val_ev = trainer.evaluate(va_loader)

    if save_weights:
        wdir = out_dir / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        fp16_sd = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
        torch.save(fp16_sd, wdir / f"{run_id}_fp16.pt")

    out: Dict[str, Any] = {
        "run_id": run_id,
        "config": cfg_name,
        "seed": seed,
        "manifest_v2_sha256": manifest_sha,
        "init_weight_sha256": init_sha,
        "param_count": get_param_count(model),
        "train_size": len(tr_ds),
        "fit_stats": fit_stats,
        "val_metrics": {k: v for k, v in val_ev.items() if k not in ("logits", "y_true", "image_ids")},
        "val_logits": val_ev["logits"],
    }
    if test_ds is not None:
        te_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
        te_ev = trainer.evaluate(te_loader)
        out["test_metrics"] = {k: v for k, v in te_ev.items() if k not in ("logits", "y_true", "image_ids")},
        out["test_metrics"] = out["test_metrics"][0]
        out["test_logits"] = te_ev["logits"]

    res_file.write_text(json.dumps(out))
    del model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full18"], required=True)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "runs" / "v2_mamba2d"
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

    if args.mode == "smoke":
        t0 = time.time()
        r = run_one("smoke_Full100_G0", 42, t100_u8, t100_lbls, t100_ids, val_ds, None, device, out_dir, manifest_sha, save_weights=False)
        wall = time.time() - t0
        proj_18_min = (wall * 18.0) / 60.0
        proj_18_cu = (wall * 18.0 / 3600.0) * 1.4
        smoke_summary = {
            "smoke_wall_sec": round(wall, 2),
            "train_sec": r["fit_stats"]["train_duration_sec"],
            "peak_vram_mb": r["fit_stats"]["peak_vram_mb"],
            "param_count": r["param_count"],
            "val_macro_f1": r["val_metrics"]["macro_f1"],
            "proj_18_min": round(proj_18_min, 1),
            "proj_18_cu": round(proj_18_cu, 3),
            "fits_2_cu_cap": proj_18_cu < 1.8,
        }
        (out_dir / "smoke_summary.json").write_text(json.dumps(smoke_summary, indent=2))
        print(json.dumps(smoke_summary, indent=2))
        return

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

    done = 0
    for seed in SEEDS:
        for cfg_name, u8_x, lbls_x, ids_x in configs:
            run_one(cfg_name, seed, u8_x, lbls_x, ids_x, val_ds, test_ds, device, out_dir, manifest_sha, save_weights=True)
            done += 1
            print(f"[mamba2d_full18] Completed {done}/18: {cfg_name} s{seed}", flush=True)


if __name__ == "__main__":
    main()

