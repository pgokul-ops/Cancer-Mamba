#!/usr/bin/env python3
"""Analyze Phase 10B Stage 2 matched baseline matrix (B00, B01, B10, B11) and A0_v2 comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
from src.evaluation.metrics import compute_binary_classification_metrics

MATRIX_DIR = REPO_ROOT / "runs" / "phase10b_matrix"
PHASE9_DIR = REPO_ROOT / "runs" / "phase9" / "stability_20seed"
OUT_JSON = REPO_ROOT / "runs" / "phase10b" / "phase10b_stage2_analysis.json"
FIG_DIR = REPO_ROOT / "runs" / "phase10b" / "figures"

CONFIGS = ["B00", "B01", "B10", "B11"]
SEEDS_20 = [42, 100, 200] + [300 + 100 * i for i in range(17)]
FOLDS = [0, 1, 2, 3, 4]
BUDGETS = ["480", "960"]


def _load_matrix_records() -> Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]:
    data: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}
    for cfg in CONFIGS:
        cfg_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for seed in SEEDS_20:
            for fold in FOLDS:
                p = MATRIX_DIR / cfg / f"s{seed}_f{fold}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing result file: {p}")
                cfg_map[(seed, fold)] = json.loads(p.read_text(encoding="utf-8"))
        data[cfg] = cfg_map
    return data


def _load_phase9_records() -> Dict[Tuple[int, int], Dict[str, Any]]:
    p9_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for seed in SEEDS_20:
        for fold in FOLDS:
            p = PHASE9_DIR / f"s{seed}_f{fold}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing Phase 9 result file: {p}")
            p9_map[(seed, fold)] = json.loads(p.read_text(encoding="utf-8"))
    return p9_map


def verify_pairing(data: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]) -> Dict[str, Any]:
    init_mismatches = 0
    draw_vol_mismatches = 0
    draw_pat_mismatches = 0
    for seed in SEEDS_20:
        for fold in FOLDS:
            init_hashes = {data[cfg][(seed, fold)]["init_weight_sha256"] for cfg in CONFIGS}
            if len(init_hashes) != 1:
                init_mismatches += 1
            if data["B00"][(seed, fold)]["draw_sequence_sha256"] != data["B10"][(seed, fold)]["draw_sequence_sha256"]:
                draw_vol_mismatches += 1
            if data["B01"][(seed, fold)]["draw_sequence_sha256"] != data["B11"][(seed, fold)]["draw_sequence_sha256"]:
                draw_pat_mismatches += 1
    return {
        "total_seed_fold_pairs": len(SEEDS_20) * len(FOLDS),
        "init_weight_mismatches": init_mismatches,
        "volume_sampler_draw_mismatches_B00_vs_B10": draw_vol_mismatches,
        "patient_sampler_draw_mismatches_B01_vs_B11": draw_pat_mismatches,
        "all_verified": (init_mismatches == 0 and draw_vol_mismatches == 0 and draw_pat_mismatches == 0),
    }


def _seed_oof_df(records: Dict[Tuple[int, int], Dict[str, Any]], seed: int, budget: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for fold in FOLDS:
        b = records[(seed, fold)]["budgets"][budget]
        for row in b["val_patient_table"]:
            rows.append({
                "patient_id": row["patient_id"],
                "true_label": int(row["true_label"]),
                "predicted_prob": float(row["predicted_prob"]),
                "fold": fold,
            })
    df = pd.DataFrame(rows)
    assert len(df) == 72 and df["patient_id"].nunique() == 72, f"Expected 72 unique OOF patients, got {len(df)}"
    return df


def _dist_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def summarize_config(
    records: Dict[Tuple[int, int], Dict[str, Any]],
    budget: str,
    is_phase9: bool = False,
) -> Tuple[Dict[str, Any], List[pd.DataFrame], List[float], pd.DataFrame]:
    seed_dfs: List[pd.DataFrame] = []
    oof_aucs: List[float] = []
    oof_pr_aucs: List[float] = []
    oof_briers: List[float] = []
    oof_baccs: List[float] = []
    oof_f1s: List[float] = []
    oof_sens: List[float] = []
    oof_spec: List[float] = []
    within_fold_means: List[float] = []
    fold_aucs: Dict[int, List[float]] = {f: [] for f in FOLDS}
    train_aucs: List[float] = []
    pos_draw_rates: List[float] = []
    min_draws: List[int] = []
    max_draws: List[int] = []
    durations: List[float] = []
    peak_vrams: List[float] = []

    for seed in SEEDS_20:
        df = _seed_oof_df(records, seed, budget)
        seed_dfs.append(df)
        m = compute_binary_classification_metrics(df["true_label"].to_numpy(), df["predicted_prob"].to_numpy(), threshold=0.5)
        oof_aucs.append(float(m["roc_auc"]))
        oof_pr_aucs.append(float(m["pr_auc"]))
        oof_briers.append(float(m["brier_score"]))
        oof_baccs.append(float(m["balanced_accuracy"]))
        oof_f1s.append(float(m["f1"]))
        oof_sens.append(float(m["sensitivity"]))
        oof_spec.append(float(m["specificity"]))

        f_aucs = []
        for fold in FOLDS:
            b = records[(seed, fold)]["budgets"][budget]
            f_auc = float(b["val_patient_level"]["roc_auc"])
            f_aucs.append(f_auc)
            fold_aucs[fold].append(f_auc)
            train_aucs.append(float(b["train_patient_level"]["roc_auc"]))
            if not is_phase9:
                pos_draw_rates.append(float(b["realized_pos_draw_rate"]))
                min_draws.append(int(b["min_patient_draws"]))
                max_draws.append(int(b["max_patient_draws"]))
                durations.append(float(b["train_duration_sec"]))
                peak_vrams.append(float(b["peak_vram_mb"]))
        within_fold_means.append(float(np.mean(f_aucs)))

    all_preds = pd.concat([df.assign(seed=SEEDS_20[i]) for i, df in enumerate(seed_dfs)], ignore_index=True)
    pat_sd_df = (
        all_preds.groupby(["patient_id", "fold", "true_label"], as_index=False)["predicted_prob"]
        .agg(mean_prob="mean", sd_prob=lambda x: float(np.std(x, ddof=1)))
    )

    summary = {
        "pooled_oof_roc_auc": _dist_stats(oof_aucs),
        "within_fold_roc_auc": _dist_stats(within_fold_means),
        "per_fold_roc_auc": {f"fold_{f}": _dist_stats(fold_aucs[f]) for f in FOLDS},
        "pooled_oof_pr_auc": _dist_stats(oof_pr_aucs),
        "pooled_oof_brier": _dist_stats(oof_briers),
        "pooled_oof_balanced_accuracy": _dist_stats(oof_baccs),
        "pooled_oof_f1": _dist_stats(oof_f1s),
        "pooled_oof_sensitivity": _dist_stats(oof_sens),
        "pooled_oof_specificity": _dist_stats(oof_spec),
        "train_roc_auc_mean": float(np.mean(train_aucs)),
        "train_roc_auc_sd": float(np.std(train_aucs, ddof=1)),
        "patient_pred_sd": _dist_stats(pat_sd_df["sd_prob"].tolist()),
        "per_seed_oof_aucs": {str(SEEDS_20[i]): oof_aucs[i] for i in range(len(SEEDS_20))},
    }
    if not is_phase9:
        summary["sampling_and_compute"] = {
            "realized_pos_draw_rate_mean": float(np.mean(pos_draw_rates)),
            "realized_pos_draw_rate_sd": float(np.std(pos_draw_rates, ddof=1)),
            "min_patient_draws_min": int(np.min(min_draws)),
            "max_patient_draws_max": int(np.max(max_draws)),
            "train_duration_sec_mean": float(np.mean(durations)),
            "train_duration_sec_total": float(np.sum(durations)),
            "peak_vram_mb_max": float(np.max(peak_vrams)),
        }
    return summary, seed_dfs, oof_aucs, pat_sd_df


def _mean_roc_auc_multi_seed(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact vectorized mean ROC-AUC across seeds (S, N) matching sklearn roc_auc_score."""
    pos_mask = y_true == 1
    neg_mask = ~pos_mask
    pos_scores = probs[:, pos_mask][:, :, None]  # (S, N_pos, 1)
    neg_scores = probs[:, neg_mask][:, None, :]  # (S, 1, N_neg)
    auc_per_seed = (
        (pos_scores > neg_scores).mean(axis=(1, 2))
        + 0.5 * (pos_scores == neg_scores).mean(axis=(1, 2))
    )
    return float(np.mean(auc_per_seed))


def fast_paired_patient_bootstrap(
    cand_dfs: List[pd.DataFrame],
    ref_dfs: List[pd.DataFrame],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    y_true = cand_dfs[0]["true_label"].to_numpy()
    pids = cand_dfs[0]["patient_id"].tolist()
    for df in cand_dfs + ref_dfs:
        assert df["patient_id"].tolist() == pids, "Patient alignment mismatch!"

    cand_probs = np.stack([df["predicted_prob"].to_numpy() for df in cand_dfs], axis=0)
    ref_probs = np.stack([df["predicted_prob"].to_numpy() for df in ref_dfs], axis=0)
    n_pat = len(y_true)

    obs_cand = _mean_roc_auc_multi_seed(y_true, cand_probs)
    obs_ref = _mean_roc_auc_multi_seed(y_true, ref_probs)
    obs_delta = obs_cand - obs_ref

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        cb = _mean_roc_auc_multi_seed(yb, cand_probs[:, idx])
        rb = _mean_roc_auc_multi_seed(yb, ref_probs[:, idx])
        deltas.append(cb - rb)

    arr = np.asarray(deltas, dtype=np.float64)
    ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "obs_cand_auc": round(obs_cand, 4),
        "obs_ref_auc": round(obs_ref, 4),
        "obs_delta": round(obs_delta, 4),
        "boot_se": round(float(np.std(arr, ddof=1)), 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value_exploratory": round(min(1.0, p_two), 4),
        "n_replicates": len(arr),
    }


def fast_paired_interaction_bootstrap(
    b11_dfs: List[pd.DataFrame],
    b01_dfs: List[pd.DataFrame],
    b10_dfs: List[pd.DataFrame],
    b00_dfs: List[pd.DataFrame],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    y_true = b11_dfs[0]["true_label"].to_numpy()
    pids = b11_dfs[0]["patient_id"].tolist()
    for df in b11_dfs + b01_dfs + b10_dfs + b00_dfs:
        assert df["patient_id"].tolist() == pids, "Patient alignment mismatch!"

    p11 = np.stack([df["predicted_prob"].to_numpy() for df in b11_dfs], axis=0)
    p01 = np.stack([df["predicted_prob"].to_numpy() for df in b01_dfs], axis=0)
    p10 = np.stack([df["predicted_prob"].to_numpy() for df in b10_dfs], axis=0)
    p00 = np.stack([df["predicted_prob"].to_numpy() for df in b00_dfs], axis=0)
    n_pat = len(y_true)

    obs_d1 = _mean_roc_auc_multi_seed(y_true, p11) - _mean_roc_auc_multi_seed(y_true, p01)
    obs_d0 = _mean_roc_auc_multi_seed(y_true, p10) - _mean_roc_auc_multi_seed(y_true, p00)
    obs_inter = obs_d1 - obs_d0

    rng = np.random.default_rng(seed)
    inters = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        d1 = _mean_roc_auc_multi_seed(yb, p11[:, idx]) - _mean_roc_auc_multi_seed(yb, p01[:, idx])
        d0 = _mean_roc_auc_multi_seed(yb, p10[:, idx]) - _mean_roc_auc_multi_seed(yb, p00[:, idx])
        inters.append(d1 - d0)

    arr = np.asarray(inters, dtype=np.float64)
    ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "obs_b11_minus_b01": round(obs_d1, 4),
        "obs_b10_minus_b00": round(obs_d0, 4),
        "obs_interaction": round(obs_inter, 4),
        "boot_se": round(float(np.std(arr, ddof=1)), 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value_exploratory": round(min(1.0, p_two), 4),
        "n_replicates": len(arr),
    }


def compare_pair(
    name: str,
    cand_dfs: List[pd.DataFrame],
    cand_aucs: List[float],
    ref_dfs: List[pd.DataFrame],
    ref_aucs: List[float],
) -> Dict[str, Any]:
    deltas = [c - r for c, r in zip(cand_aucs, ref_aucs)]
    n_pos = sum(1 for d in deltas if d > 0)
    n_neg = sum(1 for d in deltas if d < 0)
    n_zero = sum(1 for d in deltas if d == 0)
    mean_d = float(np.mean(deltas))
    reversal_count = n_neg if mean_d >= 0 else n_pos
    boot = fast_paired_patient_bootstrap(cand_dfs, ref_dfs, n_boot=5000, seed=2026)
    return {
        "name": name,
        "paired_seed_delta": _dist_stats(deltas),
        "per_seed_deltas": deltas,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": n_zero,
        "direction_reversal_count": reversal_count,
        "direction_reversal_fraction": float(reversal_count / len(deltas)),
        "patient_bootstrap": boot,
    }


def make_figures(
    summaries: Dict[str, Dict[str, Any]],
    comparisons: Dict[str, Dict[str, Any]],
    pat_sds: Dict[str, pd.DataFrame],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Pooled OOF ROC-AUC across 20 seeds (480 and 960)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    labels_all = ["A0_v2", "B00", "B01", "B10", "B11"]
    for ax, budget in zip(axes, BUDGETS):
        vals = [list(summaries[f"{lbl}_{budget}"]["per_seed_oof_aucs"].values()) for lbl in labels_all]
        bp = ax.boxplot(vals, labels=labels_all, patch_artist=True, showmeans=True)
        colors = ["#999999", "#4C72B0", "#55A868", "#C44E52", "#8172B3"]
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.axhline(0.5, ls="--", color="black", lw=0.8, alpha=0.6)
        ax.set_title(f"{budget} Optimizer Steps (20 Seeds)")
        ax.set_ylabel("Pooled OOF ROC-AUC" if budget == "480" else "")
    fig.suptitle("Phase 10B Matched Baseline Comparison: Pooled OOF ROC-AUC")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_matched_baseline_aucs.{ext}", dpi=200)
    plt.close(fig)

    # Fig 2: Paired per-seed deltas at 480 and 960 steps
    comp_keys = ["B11_minus_B01", "B01_minus_B00", "B10_minus_B00", "B11_minus_B10", "B00_minus_A0_v2"]
    comp_labels = ["B11-B01\n(Main)", "B01-B00\n(Pat|P0)", "B10-B00\n(P1|Vol)", "B11-B10\n(Pat|P1)", "B00-A0_v2\n(Cohort)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, budget in zip(axes, BUDGETS):
        dvals = [comparisons[f"{k}_{budget}"]["per_seed_deltas"] for k in comp_keys]
        bp = ax.boxplot(dvals, labels=comp_labels, patch_artist=True, showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#4C72B0")
            patch.set_alpha(0.5)
        ax.axhline(0.0, ls="--", color="black", lw=0.8)
        ax.set_title(f"Paired Seed Deltas ({budget} Steps)")
        ax.set_ylabel("Delta Pooled OOF ROC-AUC" if budget == "480" else "")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_paired_seed_deltas.{ext}", dpi=200)
    plt.close(fig)

    # Fig 3: Per-fold ROC-AUC at 480 steps
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(5)
    w = 0.18
    for idx, cfg in enumerate(CONFIGS):
        means = [summaries[f"{cfg}_480"]["per_fold_roc_auc"][f"fold_{f}"]["mean"] for f in FOLDS]
        sds = [summaries[f"{cfg}_480"]["per_fold_roc_auc"][f"fold_{f}"]["sd"] for f in FOLDS]
        ax.bar(x + (idx - 1.5) * w, means, w, yerr=sds, capsize=3, label=cfg, alpha=0.85)
    ax.axhline(0.5, ls="--", color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in FOLDS])
    ax.set_ylabel("ROC-AUC (Mean ± SD across 20 seeds)")
    ax.set_title("Per-Fold ROC-AUC at 480 Steps")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_per_fold_comparison.{ext}", dpi=200)
    plt.close(fig)

    # Fig 4: Per-patient prediction SD across 20 seeds at 480 steps
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sd_vals = [pat_sds[f"{cfg}_480"]["sd_prob"].tolist() for cfg in CONFIGS]
    bp = ax.boxplot(sd_vals, labels=CONFIGS, patch_artist=True, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#55A868")
        patch.set_alpha(0.55)
    ax.set_ylabel("Across-Seed SD of Predicted Probability")
    ax.set_title("Per-Patient Prediction Variability (72 Patients, 20 Seeds, 480 Steps)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_patient_pred_variability.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    data = _load_matrix_records()
    p9_data = _load_phase9_records()
    pairing = verify_pairing(data)
    if not pairing["all_verified"]:
        raise RuntimeError(f"Pairing verification failed: {pairing}")

    summaries: Dict[str, Dict[str, Any]] = {}
    seed_dfs_map: Dict[str, List[pd.DataFrame]] = {}
    oof_aucs_map: Dict[str, List[float]] = {}
    pat_sds: Dict[str, pd.DataFrame] = {}

    for budget in BUDGETS:
        for cfg in CONFIGS:
            key = f"{cfg}_{budget}"
            s, dfs, aucs, psd = summarize_config(data[cfg], budget, is_phase9=False)
            summaries[key] = s
            seed_dfs_map[key] = dfs
            oof_aucs_map[key] = aucs
            pat_sds[key] = psd

        p9_key = f"A0_v2_{budget}"
        s9, dfs9, aucs9, psd9 = summarize_config(p9_data, budget, is_phase9=True)
        summaries[p9_key] = s9
        seed_dfs_map[p9_key] = dfs9
        oof_aucs_map[p9_key] = aucs9
        pat_sds[p9_key] = psd9

    comparisons: Dict[str, Dict[str, Any]] = {}
    for budget in BUDGETS:
        pairs = [
            ("B11_minus_B01", "B11", "B01"),
            ("B01_minus_B00", "B01", "B00"),
            ("B10_minus_B00", "B10", "B00"),
            ("B11_minus_B10", "B11", "B10"),
            ("B00_minus_A0_v2", "B00", "A0_v2"),
        ]
        for cname, cand, ref in pairs:
            ckey = f"{cand}_{budget}"
            rkey = f"{ref}_{budget}"
            comparisons[f"{cname}_{budget}"] = compare_pair(
                f"{cname} ({budget})",
                seed_dfs_map[ckey],
                oof_aucs_map[ckey],
                seed_dfs_map[rkey],
                oof_aucs_map[rkey],
            )
        # Verify vectorized bootstrap matches reference implementation on 20 replicates
        ref_check = paired_patient_bootstrap(
            seed_dfs_map[f"B11_{budget}"], seed_dfs_map[f"B01_{budget}"], n_boot=20, seed=2026
        )
        fast_check = fast_paired_patient_bootstrap(
            seed_dfs_map[f"B11_{budget}"], seed_dfs_map[f"B01_{budget}"], n_boot=20, seed=2026
        )
        assert ref_check == fast_check, f"Bootstrap mismatch: {ref_check} != {fast_check}"

        # Interaction: (B11 - B01) - (B10 - B00)
        inter_boot = fast_paired_interaction_bootstrap(
            seed_dfs_map[f"B11_{budget}"],
            seed_dfs_map[f"B01_{budget}"],
            seed_dfs_map[f"B10_{budget}"],
            seed_dfs_map[f"B00_{budget}"],
            n_boot=5000,
            seed=2026,
        )
        inter_deltas = [
            (b11 - b01) - (b10 - b00)
            for b11, b01, b10, b00 in zip(
                oof_aucs_map[f"B11_{budget}"],
                oof_aucs_map[f"B01_{budget}"],
                oof_aucs_map[f"B10_{budget}"],
                oof_aucs_map[f"B00_{budget}"],
            )
        ]
        comparisons[f"interaction_{budget}"] = {
            "name": f"(B11-B01)-(B10-B00) ({budget})",
            "paired_seed_delta": _dist_stats(inter_deltas),
            "patient_bootstrap": inter_boot,
        }

    make_figures(summaries, comparisons, pat_sds)

    out = {
        "pairing_verification": pairing,
        "summaries": summaries,
        "comparisons": comparisons,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    for budget in BUDGETS:
        print(f"\n=== Budget {budget} ===")
        for cfg in ["A0_v2"] + CONFIGS:
            s = summaries[f"{cfg}_{budget}"]
            print(
                f"{cfg:6s}: OOF_AUC={s['pooled_oof_roc_auc']['mean']:.4f}+/-{s['pooled_oof_roc_auc']['sd']:.4f} "
                f"WithinFold={s['within_fold_roc_auc']['mean']:.4f} "
                f"F0={s['per_fold_roc_auc']['fold_0']['mean']:.4f} "
                f"PR={s['pooled_oof_pr_auc']['mean']:.4f} Brier={s['pooled_oof_brier']['mean']:.4f}"
            )
        c = comparisons[f"B11_minus_B01_{budget}"]
        b = c["patient_bootstrap"]
        print(
            f"Main B11-B01: delta={b['obs_delta']:+.4f}, 95% CI [{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}], "
            f"rev={c['direction_reversal_count']}/20, p_expl={b['p_value_exploratory']:.4f}"
        )


if __name__ == "__main__":
    main()

