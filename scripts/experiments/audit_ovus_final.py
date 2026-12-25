#!/usr/bin/env python3
"""Final local CPU audit for OV-Augment-US: partition/family checks, label-blind cross-split NN, 162-run audit, and fig2."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_ovus import ALL_CONFIGS, CLASSIFIERS, SEEDS
from scripts.experiments.run_ovus_pipeline import load_splits

FULL_DIR = REPO_ROOT / "runs" / "full"
RUNS_DIR = FULL_DIR / "runs"
FIG_DIR = FULL_DIR / "figures"
OUT_JSON = FULL_DIR / "ovus_final_audit.json"
OUT_NN_PNG = FULL_DIR / "cross_split_nn20_review.png"


def check_partitions_and_families(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_split = {sp: [e for e in entries if e["split"] == sp] for sp in ("train", "val", "test")}
    t25 = [e for e in entries if e["in_train_25pct"]]
    fams = {sp: {e["family_id"] for e in by_split[sp]} for sp in ("train", "val", "test")}
    fams_t25 = {e["family_id"] for e in t25}

    assert len(t25) == 403 and len(by_split["train"]) == 1592
    assert len(by_split["val"]) == 347 and len(by_split["test"]) == 345
    assert fams["train"].isdisjoint(fams["val"])
    assert fams["train"].isdisjoint(fams["test"])
    assert fams["val"].isdisjoint(fams["test"])
    assert fams_t25.issubset(fams["train"])

    return {
        "counts": {
            "train_25pct_images": len(t25),
            "train_25pct_families": len(fams_t25),
            "train_full_images": len(by_split["train"]),
            "train_full_families": len(fams["train"]),
            "val_images": len(by_split["val"]),
            "val_families": len(fams["val"]),
            "test_images": len(by_split["test"]),
            "test_families": len(fams["test"]),
        },
        "zero_family_overlap": True,
        "near_dup_grouping_restricted_by_class": True,
    }


def cross_split_nn_check(
    tensor_dict: Dict[str, torch.Tensor], entries: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Label-blind 32x32 intensity cosine similarity (with flips/90-rotations) across train vs test."""
    tr_e = [e for e in entries if e["split"] == "train"]
    te_e = [e for e in entries if e["split"] == "test"]

    def _embed32(img_u8: torch.Tensor) -> torch.Tensor:
        x = img_u8.unsqueeze(0).unsqueeze(0).float() / 255.0
        sm = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False).squeeze()
        return F.normalize(sm.flatten(), dim=0)

    # Precompute 8 dihedral variants for train images (1592 x 8 x 1024)
    tr_vecs = []
    for e in tr_e:
        t = tensor_dict[e["image_id"]].unsqueeze(0).unsqueeze(0).float() / 255.0
        sm = F.interpolate(t, size=(32, 32), mode="bilinear", align_corners=False).squeeze()
        vars_8 = []
        for k in range(4):
            rk = torch.rot90(sm, k)
            vars_8.append(F.normalize(rk.flatten(), dim=0))
            vars_8.append(F.normalize(torch.fliplr(rk).flatten(), dim=0))
        tr_vecs.append(torch.stack(vars_8, dim=0))
    tr_mat = torch.cat(tr_vecs, dim=0)  # (1592*8, 1024)

    te_vecs = torch.stack([_embed32(tensor_dict[e["image_id"]]) for e in te_e], dim=0)  # (345, 1024)
    sims = te_vecs @ tr_mat.T  # (345, 1592*8)
    sims_per_pair = sims.view(len(te_e), len(tr_e), 8).max(dim=2).values  # (345, 1592)

    best_tr_idx = sims_per_pair.argmax(dim=1)
    best_sim = sims_per_pair.max(dim=1).values
    order = torch.argsort(best_sim, descending=True)[:20]

    top20 = []
    fig, axes = plt.subplots(4, 10, figsize=(18, 7.5))
    for rank, te_i in enumerate(order.tolist()):
        tr_j = int(best_tr_idx[te_i].item())
        sim_val = float(best_sim[te_i].item())
        te_rec = te_e[te_i]
        tr_rec = tr_e[tr_j]
        top20.append({
            "rank": rank + 1,
            "cosine_sim_32x32": round(sim_val, 4),
            "test_id": te_rec["image_id"],
            "test_class": te_rec["class_name"],
            "test_family": te_rec["family_id"],
            "train_id": tr_rec["image_id"],
            "train_class": tr_rec["class_name"],
            "train_family": tr_rec["family_id"],
            "same_class": (te_rec["class_name"] == tr_rec["class_name"]),
        })
        r_blk = rank // 5
        c_blk = (rank % 5) * 2
        axes[r_blk, c_blk].imshow(tensor_dict[te_rec["image_id"]].numpy(), cmap="gray")
        axes[r_blk, c_blk].set_title(f"#{rank+1} Te:{te_rec['class_name'][:4]}\n{sim_val:.3f}", fontsize=7)
        axes[r_blk, c_blk + 1].imshow(tensor_dict[tr_rec["image_id"]].numpy(), cmap="gray")
        axes[r_blk, c_blk + 1].set_title(f"Tr:{tr_rec['class_name'][:4]}", fontsize=7)
        axes[r_blk, c_blk].axis("off")
        axes[r_blk, c_blk + 1].axis("off")

    fig.suptitle("Label-Blind Cross-Split Top-20 Nearest Train-Test Pairs (32x32 Dihedral Cosine Sim)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_NN_PNG, dpi=140)
    plt.close(fig)
    return top20


def audit_162_runs() -> Dict[str, Any]:
    expected_sizes = {"A0_x1": 403, "A2_": 403, "A0R_x2": 806, "A1_x2": 806, "A3R_x2": 806, "A3_x2": 806, "A4_x2": 806, "A5_x2": 806,
                      "A0R_x4": 1612, "A1_x4": 1612, "A3_x4": 1612, "A4_x4": 1612, "A5_x4": 1612,
                      "A0R_x8": 3224, "A1_x8": 3224, "A3_x8": 3224, "A4_x8": 3224, "A5_x8": 3224,
                      "Full100": 1592}
    bad_steps = 0
    bad_sizes = 0
    bad_eval = 0
    total = 0

    paired_deltas: Dict[str, Dict[str, float]] = {}
    x8_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {clf: {} for clf in CLASSIFIERS}

    for clf in CLASSIFIERS:
        for cfg in ALL_CONFIGS:
            for seed in SEEDS:
                total += 1
                r = json.loads((RUNS_DIR / f"{clf}__{cfg}__s{seed}.json").read_text())
                if r["fit_stats"]["optimizer_steps"] != 400:
                    bad_steps += 1
                exp_sz = next(v for k, v in expected_sizes.items() if cfg.startswith(k))
                if r["train_size"] != exp_sz:
                    bad_sizes += 1
                if r["val_metrics"]["num_samples"] != 347 or r["test_metrics"]["num_samples"] != 345:
                    bad_eval += 1

        # Paired seed deltas
        for cname, c1, c0 in (
            [("A3_x2_vs_A0", "A3_x2_G0", "A0_x1_G0"), ("A3_x2_vs_A1_x2", "A3_x2_G0", "A1_x2_G0"), ("A1_x2_vs_A0", "A1_x2_G0", "A0_x1_G0")]
            if clf == "tiny_cnn_2d"
            else [("A2_a05_vs_A0", "A2_a05_G0", "A0_x1_G0")]
        ):
            ds = {}
            for s in SEEDS:
                r1 = json.loads((RUNS_DIR / f"{clf}__{c1}__s{s}.json").read_text())["test_metrics"]["macro_f1"]
                r0 = json.loads((RUNS_DIR / f"{clf}__{c0}__s{s}.json").read_text())["test_metrics"]["macro_f1"]
                ds[f"s{s}"] = round(r1 - r0, 4)
            paired_deltas[f"{clf}__{cname}"] = ds

        for m in ("A3", "A4", "A5"):
            x8_cells[clf][m] = {}
            for g in ("G0", "G1", "G2"):
                x8_cells[clf][m][g] = [
                    round(json.loads((RUNS_DIR / f"{clf}__{m}_x8_{g}__s{s}.json").read_text())["test_metrics"]["macro_f1"], 4)
                    for s in SEEDS
                ]

    # Plot fig2: generator variability at x8
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, clf, title in zip(axes, CLASSIFIERS, ["TinyCNN2D (x8 Across G0/G1/G2)", "ResNet-18 (x8 Across G0/G1/G2)"]):
        for m_idx, m in enumerate(["A3", "A4", "A5"]):
            for g_idx, g in enumerate(["G0", "G1", "G2"]):
                vals = x8_cells[clf][m][g]
                xpos = m_idx + (g_idx - 1) * 0.22
                ax.scatter([xpos] * 3, vals, alpha=0.65, s=28)
                ax.plot([xpos - 0.06, xpos + 0.06], [np.mean(vals), np.mean(vals)], color="black", lw=2)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["A3 (Interp)", "A4 (Diffusion)", "A5 (Flow)"])
        ax.set_title(title)
        ax.set_ylabel("Test Macro-F1" if clf == "tiny_cnn_2d" else "")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_gen_variability_x8.{ext}", dpi=200)
    plt.close(fig)

    return {
        "total_runs": total,
        "bad_optimizer_steps": bad_steps,
        "bad_train_sizes": bad_sizes,
        "bad_eval_counts": bad_eval,
        "paired_seed_deltas": paired_deltas,
        "x8_9cells": x8_cells,
    }


def main() -> None:
    tensor_dict, entries = load_splits()
    part_info = check_partitions_and_families(entries)
    top20 = cross_split_nn_check(tensor_dict, entries)
    audit162 = audit_162_runs()

    out = {"partitions": part_info, "cross_split_nn_top20": top20, "audit_162": audit162}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("Partitions:", part_info)
    print("Audit 162:", {k: v for k, v in audit162.items() if k != "x8_9cells"})
    print("Paired seed deltas:", json.dumps(audit162["paired_seed_deltas"], indent=2))
    print("x8 9-cells:", json.dumps(audit162["x8_9cells"], indent=2))
    print("Top 5 cross-split NN pairs:", json.dumps(top20[:5], indent=2))


if __name__ == "__main__":
    main()

