#!/usr/bin/env python3
"""Phase 10C: Baseline decomposition (H0-H3), 5x5 fold-pair AUC decomposition, and randomness/verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
from scripts.experiments.analyze_phase10b_stage2 import (
    _mean_roc_auc_multi_seed,
    fast_paired_patient_bootstrap,
)
from src.models.tiny_cnn3d import TinyCNN3D

SEEDS_20 = [42, 100, 200] + [300 + 100 * i for i in range(17)]
SEEDS_3 = [42, 100, 200]
FOLDS = [0, 1, 2, 3, 4]
CONFIGS = ["B00", "B01", "B10", "B11"]
BUDGETS = ["480", "960"]

OUT_DIR = REPO_ROOT / "runs" / "phase10c"
OUT_JSON = OUT_DIR / "phase10c_analysis.json"
OUT_FOLD_PAIRS_CSV = OUT_DIR / "fold_pair_tables.csv"


def _ckpt_path(seed: int, fold: int) -> Path:
    if seed == 42:
        return REPO_ROOT / "runs" / "phase4_mixup" / "A0_x1_s42_v2" / f"fold_{fold}" / "checkpoint_last.pt"
    return REPO_ROOT / "runs" / "phase3_matrix" / f"A0_x1_s{seed}" / f"fold_{fold}" / "checkpoint_last.pt"


def _vol_pred_path(seed: int, fold: int) -> Path:
    return REPO_ROOT / "runs" / "phase8a_matrix" / f"A0_v2_b480_s{seed}" / f"fold_{fold}" / "volume_predictions.csv"


def run_inventory(manifest_entries: List[Dict[str, Any]], pindex: Dict[str, Any]) -> Dict[str, Any]:
    per_seed = {}
    for seed in SEEDS_20:
        has_p9 = all((REPO_ROOT / "runs" / "phase9" / "stability_20seed" / f"s{seed}_f{f}.json").exists() for f in FOLDS)
        has_vol_logits = all(_vol_pred_path(seed, f).exists() for f in FOLDS)
        has_480_ckpt = all(_ckpt_path(seed, f).exists() for f in FOLDS)
        has_b00 = all((REPO_ROOT / "runs" / "phase10b_matrix" / "B00" / f"s{seed}_f{f}.json").exists() for f in FOLDS)
        per_seed[str(seed)] = {
            "phase9_patient_table": has_p9,
            "hist_159_volume_logits": has_vol_logits,
            "hist_480_checkpoint": has_480_ckpt,
            "b00_predictions": has_b00,
        }

    mapped_hist_p0 = 0
    repaired_p0_present = 0
    for e in manifest_entries:
        pid = e["patient_id"]
        v_idx = int(e["volume_id"].split("_vol")[1])
        ve = pindex[pid]["volumes"][v_idx - 1]
        if (CM_ROOT / ve["cached_path"]).exists():
            mapped_hist_p0 += 1
        if (REPO_ROOT / e["p0_rel_path"]).exists():
            repaired_p0_present += 1

    return {
        "n_phase9_seeds": len(SEEDS_20),
        "identifiable_H0_H1_H2_H3_seeds": SEEDS_3,
        "missing_H1_H2_seeds": [s for s in SEEDS_20 if s not in SEEDS_3],
        "v3_series_total": len(manifest_entries),
        "v3_mapped_hist_p0_present": mapped_hist_p0,
        "v3_repaired_p0_present": repaired_p0_present,
        "minimum_rerun_for_missing_17_seeds": (
            "85 trajectories (17 seeds x 5 folds x 480 steps on historical 159-volume P0) "
            "saving per-volume logits and 480-step checkpoints (not launched)."
        ),
        "per_seed": per_seed,
    }


def _agg_patient_from_volume_df(vdf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, grp in vdf.groupby("patient_id", sort=True):
        mean_logit = float(grp["logit"].mean())
        prob = float(1.0 / (1.0 + np.exp(-mean_logit)))
        rows.append({
            "patient_id": pid,
            "true_label": int(grp["true_label"].iloc[0]),
            "mean_logit": mean_logit,
            "predicted_prob": prob,
            "fold": int(grp["fold"].iloc[0]),
            "num_volumes": len(grp),
        })
    return pd.DataFrame(rows)


def _eval_checkpoint_on_tensors(
    ckpt_path: Path,
    entries: List[Dict[str, Any]],
    use_repaired: bool,
    pindex: Dict[str, Any],
) -> pd.DataFrame:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt["optimizer_step"]) == 480, f"Expected 480 steps in {ckpt_path}, got {ckpt['optimizer_step']}"
    model = TinyCNN3D(in_channels=1, num_classes=1)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    rows = []
    with torch.no_grad():
        for e in entries:
            if use_repaired:
                tpath = REPO_ROOT / e["p0_rel_path"]
            else:
                v_idx = int(e["volume_id"].split("_vol")[1])
                ve = pindex[e["patient_id"]]["volumes"][v_idx - 1]
                tpath = CM_ROOT / ve["cached_path"]
            x = torch.load(tpath, map_location="cpu", weights_only=False)
            if isinstance(x, dict):
                x = x["volume"]
            if x.ndim == 3:
                x = x.unsqueeze(0).unsqueeze(0)
            elif x.ndim == 4:
                x = x.unsqueeze(0)
            logit = float(model(x.float()).squeeze().item())
            rows.append({
                "patient_id": e["patient_id"],
                "volume_id": e["volume_id"],
                "true_label": int(e["label"]),
                "fold": int(e["fold"]),
                "logit": logit,
            })
    return pd.DataFrame(rows)


def pairwise_auc_decomposition(df: pd.DataFrame) -> Dict[str, Any]:
    """Exact pairwise ROC-AUC decomposition into same-fold (243) and cross-fold (972) pairs."""
    pos_df = df[df["true_label"] == 1].reset_index(drop=True)
    neg_df = df[df["true_label"] == 0].reset_index(drop=True)

    p_pos = pos_df["predicted_prob"].to_numpy()[:, None]
    p_neg = neg_df["predicted_prob"].to_numpy()[None, :]
    f_pos = pos_df["fold"].to_numpy()[:, None]
    f_neg = neg_df["fold"].to_numpy()[None, :]

    wins = (p_pos > p_neg).astype(np.float64) + 0.5 * (p_pos == p_neg).astype(np.float64)
    same_mask = (f_pos == f_neg)
    cross_mask = ~same_mask

    n_same = int(same_mask.sum())
    n_cross = int(cross_mask.sum())
    n_total = int(wins.size)
    assert n_same == 243 and n_cross == 972 and n_total == 1215, (
        f"Unexpected pair counts: same={n_same}, cross={n_cross}, total={n_total}"
    )

    within_auc = float(wins[same_mask].mean())
    cross_auc = float(wins[cross_mask].mean())
    pooled_auc = float(wins.mean())
    reconstructed = 0.20 * within_auc + 0.80 * cross_auc
    assert abs(pooled_auc - reconstructed) < 1e-12, f"Mismatch: {pooled_auc} vs {reconstructed}"

    sk_auc = float(roc_auc_score(df["true_label"], df["predicted_prob"]))
    assert abs(pooled_auc - sk_auc) < 1e-12, f"Sklearn mismatch: {pooled_auc} vs {sk_auc}"

    cell_aucs = np.zeros((5, 5), dtype=np.float64)
    cell_counts = np.zeros((5, 5), dtype=int)
    for r in FOLDS:
        for c in FOLDS:
            mask_rc = (f_pos == r) & (f_neg == c)
            cell_counts[r, c] = int(mask_rc.sum())
            cell_aucs[r, c] = float(wins[mask_rc].mean())

    return {
        "n_same_fold_pairs": n_same,
        "n_cross_fold_pairs": n_cross,
        "n_total_pairs": n_total,
        "within_fold_pair_weighted_auc": within_auc,
        "cross_fold_auc": cross_auc,
        "pooled_auc": pooled_auc,
        "max_identity_err": abs(pooled_auc - reconstructed),
        "cell_counts": cell_counts,
        "cell_aucs": cell_aucs,
    }


def compute_h0_h3(manifest_entries: List[Dict[str, Any]], pindex: Dict[str, Any]) -> Dict[str, Any]:
    # Build mapping from historical StudyUID_SeriesUID -> v3 entry
    hist_to_v3: Dict[str, Dict[str, Any]] = {}
    for e in manifest_entries:
        v_idx = int(e["volume_id"].split("_vol")[1])
        ve = pindex[e["patient_id"]]["volumes"][v_idx - 1]
        hist_vid = ve["study_id"] + "_" + ve["series_id"]
        hist_to_v3[hist_vid] = e

    per_seed_results: Dict[str, Any] = {}
    h_dfs: Dict[str, List[pd.DataFrame]] = {h: [] for h in ["H0", "H1", "H2", "H3"]}
    max_ckpt_repro_logit_diff = 0.0

    for seed in SEEDS_3:
        # H0: historical 159-volume logits
        v_h0_list = []
        for f in FOLDS:
            df_f = pd.read_csv(_vol_pred_path(seed, f))
            df_f["fold"] = f
            v_h0_list.append(df_f)
        v_h0 = pd.concat(v_h0_list, ignore_index=True)
        p_h0 = _agg_patient_from_volume_df(v_h0)

        # H1: filter to 87 v3 source series
        v_h1 = v_h0[v_h0["volume_id"].isin(hist_to_v3)].copy()
        assert len(v_h1) == 87, f"Expected 87 filtered series, got {len(v_h1)}"
        p_h1 = _agg_patient_from_volume_df(v_h1)

        # Sanity check + H2: evaluate frozen 480-step checkpoints on historical P0 vs repaired P0
        v_h1_repro_list = []
        v_h2_list = []
        for f in FOLDS:
            f_entries = [e for e in manifest_entries if int(e["fold"]) == f]
            ckpt = _ckpt_path(seed, f)
            v_h1_repro_list.append(_eval_checkpoint_on_tensors(ckpt, f_entries, use_repaired=False, pindex=pindex))
            v_h2_list.append(_eval_checkpoint_on_tensors(ckpt, f_entries, use_repaired=True, pindex=pindex))

        v_h1_repro = pd.concat(v_h1_repro_list, ignore_index=True)
        # Match historical volume_id to compare logit difference
        v_h1_repro["hist_vid"] = [
            pindex[e["patient_id"]]["volumes"][int(e["volume_id"].split("_vol")[1]) - 1]["study_id"]
            + "_"
            + pindex[e["patient_id"]]["volumes"][int(e["volume_id"].split("_vol")[1]) - 1]["series_id"]
            for e in [next(x for x in manifest_entries if x["volume_id"] == vid) for vid in v_h1_repro["volume_id"]]
        ]
        merged = v_h1.merge(v_h1_repro, left_on="volume_id", right_on="hist_vid", suffixes=("_csv", "_ckpt"))
        diff = float((merged["logit_csv"] - merged["logit_ckpt"]).abs().max())
        max_ckpt_repro_logit_diff = max(max_ckpt_repro_logit_diff, diff)

        v_h2 = pd.concat(v_h2_list, ignore_index=True)
        p_h2 = _agg_patient_from_volume_df(v_h2)

        # H3: Stage 2 B00 at 480 steps
        rows_h3 = []
        for f in FOLDS:
            b = json.loads((REPO_ROOT / "runs" / "phase10b_matrix" / "B00" / f"s{seed}_f{f}.json").read_text())
            for r in b["budgets"]["480"]["val_patient_table"]:
                rows_h3.append({
                    "patient_id": r["patient_id"],
                    "true_label": int(r["true_label"]),
                    "mean_logit": float(r["mean_logit"]),
                    "predicted_prob": float(r["predicted_prob"]),
                    "fold": f,
                    "num_volumes": int(r["num_volumes"]),
                })
        p_h3 = pd.DataFrame(rows_h3).sort_values("patient_id").reset_index(drop=True)

        # Align patient order
        for name, pdf in [("H0", p_h0), ("H1", p_h1), ("H2", p_h2), ("H3", p_h3)]:
            pdf = pdf.sort_values("patient_id").reset_index(drop=True)
            h_dfs[name].append(pdf)

        d_h0 = pairwise_auc_decomposition(p_h0)
        d_h1 = pairwise_auc_decomposition(p_h1)
        d_h2 = pairwise_auc_decomposition(p_h2)
        d_h3 = pairwise_auc_decomposition(p_h3)

        d10 = d_h1["pooled_auc"] - d_h0["pooled_auc"]
        d21 = d_h2["pooled_auc"] - d_h1["pooled_auc"]
        d32 = d_h3["pooled_auc"] - d_h2["pooled_auc"]
        d30 = d_h3["pooled_auc"] - d_h0["pooled_auc"]
        assert abs((d10 + d21 + d32) - d30) < 1e-12

        per_seed_results[str(seed)] = {
            "H0": {k: v for k, v in d_h0.items() if k not in ("cell_counts", "cell_aucs")},
            "H1": {k: v for k, v in d_h1.items() if k not in ("cell_counts", "cell_aucs")},
            "H2": {k: v for k, v in d_h2.items() if k not in ("cell_counts", "cell_aucs")},
            "H3": {k: v for k, v in d_h3.items() if k not in ("cell_counts", "cell_aucs")},
            "deltas_pooled": {
                "H1_minus_H0": d10,
                "H2_minus_H1": d21,
                "H3_minus_H2": d32,
                "H3_minus_H0": d30,
            },
        }

    mean_summary = {}
    for h in ["H0", "H1", "H2", "H3"]:
        aucs = [per_seed_results[str(s)][h]["pooled_auc"] for s in SEEDS_3]
        w_aucs = [per_seed_results[str(s)][h]["within_fold_pair_weighted_auc"] for s in SEEDS_3]
        c_aucs = [per_seed_results[str(s)][h]["cross_fold_auc"] for s in SEEDS_3]
        mean_summary[h] = {
            "pooled_auc_mean": float(np.mean(aucs)),
            "pooled_auc_sd": float(np.std(aucs, ddof=1)),
            "within_fold_auc_mean": float(np.mean(w_aucs)),
            "cross_fold_auc_mean": float(np.mean(c_aucs)),
        }
    mean_deltas = {
        k: float(np.mean([per_seed_results[str(s)]["deltas_pooled"][k] for s in SEEDS_3]))
        for k in ["H1_minus_H0", "H2_minus_H1", "H3_minus_H2", "H3_minus_H0"]
    }
    return {
        "max_ckpt_repro_logit_diff_fp32_vs_amp": max_ckpt_repro_logit_diff,
        "per_seed": per_seed_results,
        "three_seed_mean": mean_summary,
        "three_seed_mean_deltas": mean_deltas,
    }


def _load_seed_dfs_20(cfg: str, budget: str) -> List[pd.DataFrame]:
    dfs = []
    for seed in SEEDS_20:
        rows = []
        for f in FOLDS:
            if cfg == "A0_v2":
                rec = json.loads((REPO_ROOT / "runs" / "phase9" / "stability_20seed" / f"s{seed}_f{f}.json").read_text())
            else:
                rec = json.loads((REPO_ROOT / "runs" / "phase10b_matrix" / cfg / f"s{seed}_f{f}.json").read_text())
            for r in rec["budgets"][budget]["val_patient_table"]:
                rows.append({
                    "patient_id": r["patient_id"],
                    "true_label": int(r["true_label"]),
                    "predicted_prob": float(r["predicted_prob"]),
                    "fold": f,
                })
        dfs.append(pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True))
    return dfs


def analyze_fold_decomposition_and_randomness() -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    decomp_summary: Dict[str, Any] = {}
    fold_pair_rows: List[Dict[str, Any]] = []
    all_seed_decomps: Dict[str, Dict[str, List[Dict[str, Any]]]] = {b: {} for b in BUDGETS}

    for budget in BUDGETS:
        for cfg in ["A0_v2"] + CONFIGS:
            dfs = _load_seed_dfs_20(cfg, budget)
            decomps = [pairwise_auc_decomposition(df) for df in dfs]
            all_seed_decomps[budget][cfg] = decomps

            pooled = [d["pooled_auc"] for d in decomps]
            within = [d["within_fold_pair_weighted_auc"] for d in decomps]
            cross = [d["cross_fold_auc"] for d in decomps]
            max_err = max(d["max_identity_err"] for d in decomps)

            decomp_summary[f"{cfg}_{budget}"] = {
                "pooled_mean": float(np.mean(pooled)),
                "pooled_sd": float(np.std(pooled, ddof=1)),
                "within_pair_weighted_mean": float(np.mean(within)),
                "within_pair_weighted_sd": float(np.std(within, ddof=1)),
                "cross_fold_mean": float(np.mean(cross)),
                "cross_fold_sd": float(np.std(cross, ddof=1)),
                "max_identity_err": float(max_err),
            }

            cell_stack = np.stack([d["cell_aucs"] for d in decomps], axis=0)  # (20, 5, 5)
            counts = decomps[0]["cell_counts"]
            for r in FOLDS:
                for c in FOLDS:
                    fold_pair_rows.append({
                        "config": cfg,
                        "budget": budget,
                        "pos_fold": r,
                        "neg_fold": c,
                        "pair_count": int(counts[r, c]),
                        "auc_mean": float(np.mean(cell_stack[:, r, c])),
                        "auc_sd": float(np.std(cell_stack[:, r, c], ddof=1)),
                        "is_same_fold": (r == c),
                    })

    # Per-seed paired effects for B11-B01 and B10-B00
    paired_effects: Dict[str, Any] = {}
    for budget in BUDGETS:
        for cname, cand, ref in [("B11_minus_B01", "B11", "B01"), ("B10_minus_B00", "B10", "B00")]:
            c_list = all_seed_decomps[budget][cand]
            r_list = all_seed_decomps[budget][ref]
            per_seed = []
            for idx, seed in enumerate(SEEDS_20):
                per_seed.append({
                    "seed": seed,
                    "delta_pooled": c_list[idx]["pooled_auc"] - r_list[idx]["pooled_auc"],
                    "delta_within": c_list[idx]["within_fold_pair_weighted_auc"] - r_list[idx]["within_fold_pair_weighted_auc"],
                    "delta_cross": c_list[idx]["cross_fold_auc"] - r_list[idx]["cross_fold_auc"],
                })
            df_p = pd.DataFrame(per_seed)
            paired_effects[f"{cname}_{budget}"] = {
                "pooled_mean": float(df_p["delta_pooled"].mean()),
                "pooled_sd": float(df_p["delta_pooled"].std(ddof=1)),
                "pooled_neg_count": int((df_p["delta_pooled"] < 0).sum()),
                "within_mean": float(df_p["delta_within"].mean()),
                "within_sd": float(df_p["delta_within"].std(ddof=1)),
                "within_neg_count": int((df_p["delta_within"] < 0).sum()),
                "cross_mean": float(df_p["delta_cross"].mean()),
                "cross_sd": float(df_p["delta_cross"].std(ddof=1)),
                "cross_neg_count": int((df_p["delta_cross"] < 0).sum()),
                "per_seed": per_seed,
            }

    # Per-patient within-fold opposite-class misranked fraction across 20 seeds (480 steps)
    pat_misrank: Dict[str, Any] = {}
    a0_dfs = _load_seed_dfs_20("A0_v2", "480")
    # Identify the 7 Fold 0 patients from A0_v2 480 steps (threshold error on seed-mean prediction)
    a0_all = pd.concat([df.assign(seed=SEEDS_20[i]) for i, df in enumerate(a0_dfs)], ignore_index=True)
    f0_means = a0_all[a0_all["fold"] == 0].groupby(["patient_id", "true_label"], as_index=False)["predicted_prob"].mean()
    seven_pids = set(f0_means[(f0_means["predicted_prob"] >= 0.5).astype(int) != f0_means["true_label"]]["patient_id"].tolist())
    assert len(seven_pids) == 7, f"Expected 7 Fold 0 patients, got {len(seven_pids)}"

    for cfg in ["A0_v2"] + CONFIGS:
        dfs = _load_seed_dfs_20(cfg, "480")
        pids = dfs[0]["patient_id"].tolist()
        folds = dfs[0]["fold"].to_numpy()
        labels = dfs[0]["true_label"].to_numpy()
        mis_mat = np.zeros((len(SEEDS_20), len(pids)), dtype=np.float64)
        for s_idx, df in enumerate(dfs):
            probs = df["predicted_prob"].to_numpy()
            for i in range(len(pids)):
                opp = (folds == folds[i]) & (labels != labels[i])
                if labels[i] == 1:
                    wrong = (probs[opp] > probs[i]).astype(np.float64) + 0.5 * (probs[opp] == probs[i]).astype(np.float64)
                else:
                    wrong = (probs[opp] < probs[i]).astype(np.float64) + 0.5 * (probs[opp] == probs[i]).astype(np.float64)
                mis_mat[s_idx, i] = float(wrong.mean())

        pat_means = mis_mat.mean(axis=0)
        pat_sds = mis_mat.std(axis=0, ddof=1)
        seven_mask = np.array([p in seven_pids for p in pids])
        other_mask = ~seven_mask
        pat_misrank[cfg] = {
            "all_72_mean_of_means": float(pat_means.mean()),
            "all_72_median_of_means": float(np.median(pat_means)),
            "all_72_mean_across_seed_sd": float(pat_sds.mean()),
            "fold0_7_subgroup_mean": float(pat_means[seven_mask].mean()),
            "fold0_7_subgroup_sd": float(pat_sds[seven_mask].mean()),
            "other_65_mean": float(pat_means[other_mask].mean()),
        }

    return decomp_summary, pd.DataFrame(fold_pair_rows), paired_effects, pat_misrank


def verify_vectorized_auc_and_bootstrap() -> Dict[str, Any]:
    """Compare vectorized AUC and fast_paired_patient_bootstrap against sklearn reference."""
    rng = np.random.default_rng(12345)
    # Synthetic paired multi-seed DataFrames WITH ties and repeated bootstrap patients
    n_pat = 30
    pids = [f"P{i:02d}" for i in range(n_pat)]
    y_true = np.array([1] * 18 + [0] * 12)
    cand_dfs, ref_dfs = [], []
    for _ in range(5):
        # Quantized probabilities to force ties
        cp = np.round(rng.uniform(0.0, 1.0, size=n_pat), 1)
        rp = np.round(rng.uniform(0.0, 1.0, size=n_pat), 1)
        cand_dfs.append(pd.DataFrame({"patient_id": pids, "true_label": y_true, "predicted_prob": cp}))
        ref_dfs.append(pd.DataFrame({"patient_id": pids, "true_label": y_true, "predicted_prob": rp}))

    # 1. Exact single-sample check with ties
    c_mat = np.stack([d["predicted_prob"].to_numpy() for d in cand_dfs], axis=0)
    vec_auc = _mean_roc_auc_multi_seed(y_true, c_mat)
    sk_auc = float(np.mean([roc_auc_score(y_true, c_mat[s]) for s in range(5)]))
    assert abs(vec_auc - sk_auc) < 1e-12

    # 2. Full 500-replicate bootstrap comparison (including ties & repeated patients)
    ref_boot = paired_patient_bootstrap(cand_dfs, ref_dfs, n_boot=500, seed=99)
    fast_boot = fast_paired_patient_bootstrap(cand_dfs, ref_dfs, n_boot=500, seed=99)
    for k in ("obs_cand_auc", "obs_ref_auc", "obs_delta", "boot_se", "ci_95_low", "ci_95_high", "n_replicates"):
        assert ref_boot[k] == fast_boot[k], f"Mismatch on {k}: {ref_boot[k]} vs {fast_boot[k]}"
    p_diff_syn = abs(ref_boot["p_value_exploratory"] - fast_boot["p_value_exploratory"])
    assert p_diff_syn <= 0.005, f"p_value diff too large: {p_diff_syn}"

    # 3. Real Stage 2 B11 vs B01 (480 steps) check for 200 replicates
    b11_dfs = _load_seed_dfs_20("B11", "480")
    b01_dfs = _load_seed_dfs_20("B01", "480")
    real_ref = paired_patient_bootstrap(b11_dfs, b01_dfs, n_boot=200, seed=2026)
    real_fast = fast_paired_patient_bootstrap(b11_dfs, b01_dfs, n_boot=200, seed=2026)
    for k in ("obs_cand_auc", "obs_ref_auc", "obs_delta", "boot_se", "ci_95_low", "ci_95_high", "n_replicates"):
        assert real_ref[k] == real_fast[k], f"Real mismatch on {k}: {real_ref[k]} vs {real_fast[k]}"
    p_diff_real = abs(real_ref["p_value_exploratory"] - real_fast["p_value_exploratory"])
    assert p_diff_real <= 0.01, f"Real p_value diff too large: {p_diff_real}"

    return {
        "synthetic_with_ties_vec_vs_sklearn_diff": abs(vec_auc - sk_auc),
        "synthetic_500_boot_exact_ci_se_match": True,
        "synthetic_500_boot_p_diff": round(p_diff_syn, 4),
        "real_B11_vs_B01_200_boot_exact_ci_se_match": True,
        "real_B11_vs_B01_200_boot_p_diff": round(p_diff_real, 4),
        "single_class_bootstrap_policy": "Skipped via `if len(np.unique(yb)) < 2: continue`; recorded in `n_replicates`.",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((REPO_ROOT / "runs" / "phase10b" / "frozen_v3_training_manifest.json").read_text())
    pindex = json.loads((CM_ROOT / "data" / "processed" / "patient_index.json").read_text())

    inventory = run_inventory(manifest["entries"], pindex)
    h0_h3 = compute_h0_h3(manifest["entries"], pindex)
    decomp_summary, fold_pair_df, paired_effects, pat_misrank = analyze_fold_decomposition_and_randomness()
    verification = verify_vectorized_auc_and_bootstrap()

    fold_pair_df.to_csv(OUT_FOLD_PAIRS_CSV, index=False)
    out = {
        "inventory": inventory,
        "h0_to_h3_480_steps": h0_h3,
        "auc_decomposition_summary": decomp_summary,
        "paired_effects_decomposition": paired_effects,
        "patient_within_fold_misranking_480": pat_misrank,
        "verification": verification,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_FOLD_PAIRS_CSV}")
    print("\n=== H0-H3 (3 canonical seeds: 42, 100, 200) ===")
    for h, vals in h0_h3["three_seed_mean"].items():
        print(f"{h}: pooled={vals['pooled_auc_mean']:.4f}+/-{vals['pooled_auc_sd']:.4f}, within={vals['within_fold_auc_mean']:.4f}, cross={vals['cross_fold_auc_mean']:.4f}")
    print("Mean deltas:", {k: round(v, 4) for k, v in h0_h3["three_seed_mean_deltas"].items()})
    print("Max ckpt repro logit diff:", h0_h3["max_ckpt_repro_logit_diff_fp32_vs_amp"])
    print("\n=== Verification ===", verification)


if __name__ == "__main__":
    main()
