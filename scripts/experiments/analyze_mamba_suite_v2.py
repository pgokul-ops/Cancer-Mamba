#!/usr/bin/env python3
"""Analyze the complete Cancer-Mamba architecture suite + masked pretraining on OV-Augment-US v2."""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_ovus import _family_grouped_bootstrap, _macro_f1_np
from scripts.experiments.run_ovus_pipeline import SEEDS, entries_to_arrays
from scripts.experiments.run_ovus_v2_pipeline import load_v2_splits
from src.data.dataset import CLASSES

SUITE_DIR = REPO_ROOT / "runs" / "v2_mamba_suite"
FIG_DIR = SUITE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_NAMES = [
    "Full100_G0",
    "Full100_A0R_x2_G0",
    "Full100_A1_x2_G0",
    "Full100_A3_x2_G0",
    "Full100_A3_x2_G1",
    "Full100_A3_x2_G2",
]

ALL_MODELS = [
    "hier_w2",
    "flat_mamba",
    "hier_w1",
    "hier_w5",
    "hier_w10",
    "hier_p4",
    "hier_p16",
    "hier_d64",
    "hier_d96",
    "hier_meanpool",
    "hier_mae_pretrain",
    "cnn_ae_pretrain",
    "tiny_cnn_2d",
    "resnet18",
]


def _load_run(model: str, cfg: str, seed: int) -> Dict[str, Any]:
    if model == "hier_w2":
        p = REPO_ROOT / "runs" / "v2_mamba2d" / "runs" / f"mamba2d__{cfg}__s{seed}.json"
    elif model in ("tiny_cnn_2d", "resnet18"):
        p = REPO_ROOT / "runs" / "v2_full" / "runs" / f"{model}__{cfg}__s{seed}.json"
    else:
        p = SUITE_DIR / "runs" / model / f"{model}__{cfg}__s{seed}.json"
    return json.loads(p.read_text())


def _per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int = 5) -> List[float]:
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    return [round(float(x), 4) for x in rec]


def main() -> None:
    tensor_dict, entries, manifest_sha = load_v2_splits()
    te_e = [e for e in entries if e["split"] == "test"]
    _, te_lbls, _, te_fams = entries_to_arrays(tensor_dict, te_e)
    y_true = np.asarray(te_lbls, dtype=np.int64)

    matched_bench = json.loads((SUITE_DIR / "matched_primary_bench.json").read_text())
    bench_proj = json.loads((SUITE_DIR / "bench_projection.json").read_text())

    rows = []
    logits_cache: Dict[tuple, List[np.ndarray]] = {}
    cm_cache: Dict[str, Any] = {}

    for model in ALL_MODELS:
        for cfg in CONFIG_NAMES:
            f1s, accs, times, vrams, ips_list, params_list = [], [], [], [], [], []
            recalls = []
            cm_sum = np.zeros((5, 5), dtype=np.int64)
            lgs = []
            for seed in SEEDS:
                d = _load_run(model, cfg, seed)
                lg = np.asarray(d["test_logits"], dtype=np.float64)
                lgs.append(lg)
                pred = np.argmax(lg, axis=1)
                f1s.append(_macro_f1_np(y_true, pred))
                accs.append(float(np.mean(pred == y_true)))
                recalls.append(_per_class_recall(y_true, pred))
                cm_sum += np.bincount(y_true * 5 + pred, minlength=25).reshape(5, 5)
                fs = d.get("fit_stats", {})
                times.append(float(fs.get("train_duration_sec", 0.0)))
                vrams.append(float(fs.get("peak_vram_mb", 0.0)))
                if "inference_imgs_per_sec" in d:
                    ips_list.append(float(d["inference_imgs_per_sec"]))
                params_list.append(int(d.get("param_count", 0)))

            logits_cache[(model, cfg)] = lgs
            if cfg == "Full100_G0":
                cm_cache[model] = cm_sum.tolist()

            mean_rec = np.mean(np.asarray(recalls), axis=0)
            rows.append({
                "model": model,
                "config": cfg,
                "params": int(np.mean(params_list)),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_sd": round(float(np.std(f1s, ddof=0)), 4),
                "acc_mean": round(float(np.mean(accs)), 4),
                "acc_sd": round(float(np.std(accs, ddof=0)), 4),
                "train_sec_mean": round(float(np.mean(times)), 2),
                "peak_vram_mb": round(float(np.mean(vrams)), 2),
                "inf_imgs_per_sec": round(float(np.mean(ips_list)), 2) if ips_list else None,
                "recall_c0": round(float(mean_rec[0]), 4),
                "recall_c1": round(float(mean_rec[1]), 4),
                "recall_c2": round(float(mean_rec[2]), 4),
                "recall_c3": round(float(mean_rec[3]), 4),
                "recall_c4": round(float(mean_rec[4]), 4),
            })

        # Pooled A3 across G0/G1/G2 (9 fits)
        a3_lgs = (
            logits_cache[(model, "Full100_A3_x2_G0")]
            + logits_cache[(model, "Full100_A3_x2_G1")]
            + logits_cache[(model, "Full100_A3_x2_G2")]
        )
        logits_cache[(model, "Full100_A3_x2_pooled")] = a3_lgs
        a3_f1s = [_macro_f1_np(y_true, np.argmax(lg, axis=1)) for lg in a3_lgs]
        a3_accs = [float(np.mean(np.argmax(lg, axis=1) == y_true)) for lg in a3_lgs]
        rows.append({
            "model": model,
            "config": "Full100_A3_x2_pooled",
            "params": int([r["params"] for r in rows if r["model"] == model][0]),
            "macro_f1_mean": round(float(np.mean(a3_f1s)), 4),
            "macro_f1_sd": round(float(np.std(a3_f1s, ddof=0)), 4),
            "acc_mean": round(float(np.mean(a3_accs)), 4),
            "acc_sd": round(float(np.std(a3_accs, ddof=0)), 4),
            "train_sec_mean": None,
            "peak_vram_mb": None,
            "inf_imgs_per_sec": None,
            "recall_c0": None, "recall_c1": None, "recall_c2": None, "recall_c3": None, "recall_c4": None,
        })

    df = pd.DataFrame(rows)
    df.to_csv(SUITE_DIR / "suite_results_table.csv", index=False)

    # Paired family-grouped bootstrap contrasts
    contrasts: Dict[str, Any] = {}

    # 1. Primary comparison: flat_mamba vs hier_w2
    for cfg in ("Full100_G0", "Full100_A0R_x2_G0", "Full100_A1_x2_G0", "Full100_A3_x2_pooled"):
        contrasts[f"flat_vs_hier_w2__{cfg}"] = _family_grouped_bootstrap(
            logits_cache[("flat_mamba", cfg)], logits_cache[("hier_w2", cfg)], y_true, te_fams,
        )

    # 2. Architecture axes vs hier_w2 on Full100_G0
    for m in ("hier_w1", "hier_w5", "hier_w10", "hier_p4", "hier_p16", "hier_d64", "hier_d96", "hier_meanpool"):
        contrasts[f"{m}_vs_hier_w2__Full100_G0"] = _family_grouped_bootstrap(
            logits_cache[(m, "Full100_G0")], logits_cache[("hier_w2", "Full100_G0")], y_true, te_fams,
        )

    # 3. Masked pretraining vs random-init
    for cfg in ("Full100_G0", "Full100_A0R_x2_G0", "Full100_A1_x2_G0", "Full100_A3_x2_pooled"):
        contrasts[f"hier_mae_vs_scratch__{cfg}"] = _family_grouped_bootstrap(
            logits_cache[("hier_mae_pretrain", cfg)], logits_cache[("hier_w2", cfg)], y_true, te_fams,
        )
        contrasts[f"cnn_ae_vs_scratch__{cfg}"] = _family_grouped_bootstrap(
            logits_cache[("cnn_ae_pretrain", cfg)], logits_cache[("tiny_cnn_2d", cfg)], y_true, te_fams,
        )

    # 4. Augmentation effects within every architecture
    for m in ALL_MODELS:
        for aug in ("Full100_A0R_x2_G0", "Full100_A1_x2_G0", "Full100_A3_x2_pooled"):
            contrasts[f"{m}__{aug}_vs_real"] = _family_grouped_bootstrap(
                logits_cache[(m, aug)], logits_cache[(m, "Full100_G0")], y_true, te_fams,
            )

    # Pretraining metadata
    pretrain_meta = {}
    for arch in ("mamba_mae", "cnn_ae"):
        pretrain_meta[arch] = [
            json.loads((SUITE_DIR / "pretrain" / f"{arch}_s{s}" / "pretrain_meta.json").read_text())
            for s in SEEDS
        ]

    # Plots: Accuracy (Macro-F1 on Full100_G0) vs Runtime & VRAM
    g0 = df[df["config"] == "Full100_G0"].copy()
    # Use bench_projection throughput where archived runs lacked inf_imgs_per_sec
    for idx, row in g0.iterrows():
        m = row["model"]
        if pd.isna(row["inf_imgs_per_sec"]) and m in bench_proj["classifier_benchmarks"]:
            g0.loc[idx, "inf_imgs_per_sec"] = bench_proj["classifier_benchmarks"][m]["inference_imgs_per_sec"]
        elif m == "hier_w2":
            g0.loc[idx, "inf_imgs_per_sec"] = matched_bench["hier_w2"]["inference_imgs_per_sec"]

    color_map = {
        "tiny_cnn_2d": "#4C78A8",
        "cnn_ae_pretrain": "#72B7B2",
        "resnet18": "#E45756",
        "hier_mae_pretrain": "#54A24B",
    }

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    for _, r in g0.iterrows():
        c = color_map.get(r["model"], "#F58518")
        marker = "s" if r["model"] in ("hier_mae_pretrain", "cnn_ae_pretrain") else ("^" if r["model"] == "resnet18" else "o")
        ax.errorbar(r["train_sec_mean"], r["macro_f1_mean"], yerr=r["macro_f1_sd"], fmt=marker, color=c, markersize=8, capsize=3)
        ax.annotate(r["model"], (r["train_sec_mean"], r["macro_f1_mean"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("T4 Training Time per 400 Optimizer Steps (seconds)")
    ax.set_ylabel("Test Macro-F1 (Full100 Real-Only, 3-seed mean ± SD)")
    ax.set_title("OV-Augment-US v2: Accuracy vs. T4 Training Runtime (Real-Only Full100)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_vs_runtime.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    for _, r in g0.iterrows():
        c = color_map.get(r["model"], "#F58518")
        marker = "s" if r["model"] in ("hier_mae_pretrain", "cnn_ae_pretrain") else ("^" if r["model"] == "resnet18" else "o")
        ax.errorbar(r["peak_vram_mb"], r["macro_f1_mean"], yerr=r["macro_f1_sd"], fmt=marker, color=c, markersize=8, capsize=3)
        ax.annotate(r["model"], (r["peak_vram_mb"], r["macro_f1_mean"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Peak Allocated T4 VRAM (MB)")
    ax.set_ylabel("Test Macro-F1 (Full100 Real-Only, 3-seed mean ± SD)")
    ax.set_title("OV-Augment-US v2: Accuracy vs. Peak T4 VRAM (Real-Only Full100)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_vs_vram.png")
    plt.close(fig)

    out = {
        "manifest_v2_sha256": manifest_sha,
        "matched_primary_bench": matched_bench,
        "pretrain_meta": pretrain_meta,
        "contrasts": contrasts,
        "confusion_matrices_real_only_sum3seeds": cm_cache,
    }
    (SUITE_DIR / "suite_analysis.json").write_text(json.dumps(out, indent=2))
    print("Saved suite_results_table.csv, suite_analysis.json, and figures.")
    print(g0[["model", "params", "macro_f1_mean", "macro_f1_sd", "acc_mean", "train_sec_mean", "peak_vram_mb"]].to_string(index=False))


if __name__ == "__main__":
    main()

