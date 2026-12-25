#!/usr/bin/env python3
"""Phase 10E Stage B: Verify H3_replay parity, pairing, 2x2 contrasts, and patient-level bootstrap CIs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.analyze_phase10b_stage2 import (
    fast_paired_interaction_bootstrap,
    fast_paired_patient_bootstrap,
)
from scripts.experiments.analyze_phase10c import (
    FOLDS,
    SEEDS_3,
    pairwise_auc_decomposition,
)
from src.evaluation.metrics import compute_binary_classification_metrics

MATRIX_DIR = REPO_ROOT / "runs" / "phase10e_matrix"
STAGE2_B00_DIR = REPO_ROOT / "runs" / "phase10b_matrix" / "B00"
OUT_JSON = REPO_ROOT / "runs" / "phase10e" / "phase10e_stage_b.json"

CELLS = ["K0", "K1", "J0", "H3_replay"]


def verify_artifacts_and_pairing() -> Dict[str, Any]:
    ckpt_count = len(list((MATRIX_DIR / "checkpoints").glob("*.pt")))
    init_mismatches = 0
    draw_mismatches = 0
    h3_max_prob_diff = 0.0
    h3_max_auc_diff = 0.0

    for seed in SEEDS_3:
        for fold in FOLDS:
            k0 = json.loads((MATRIX_DIR / "K0" / f"s{seed}_f{fold}.json").read_text())
            k1 = json.loads((MATRIX_DIR / "K1" / f"s{seed}_f{fold}.json").read_text())
            j0 = json.loads((MATRIX_DIR / "J0" / f"s{seed}_f{fold}.json").read_text())
            h3 = json.loads((MATRIX_DIR / "H3_replay" / f"s{seed}_f{fold}.json").read_text())

            if len({k0["init_weight_sha256"], k1["init_weight_sha256"], j0["init_weight_sha256"], h3["init_weight_sha256"]}) != 1:
                init_mismatches += 1
            if len({k0["draw_sequence_sha256"], k1["draw_sequence_sha256"], j0["draw_sequence_sha256"], h3["draw_sequence_sha256"]}) != 1:
                draw_mismatches += 1

            b00 = json.loads((STAGE2_B00_DIR / f"s{seed}_f{fold}.json").read_text())["budgets"]["480"]
            t_h3 = pd.DataFrame(h3["val_patient_table"]).sort_values("patient_id").reset_index(drop=True)
            t_b00 = pd.DataFrame(b00["val_patient_table"]).sort_values("patient_id").reset_index(drop=True)
            assert t_h3["patient_id"].tolist() == t_b00["patient_id"].tolist()
            pdiff = float((t_h3["predicted_prob"] - t_b00["predicted_prob"]).abs().max())
            h3_max_prob_diff = max(h3_max_prob_diff, pdiff)
            adiff = abs(float(h3["val_patient_level"]["roc_auc"]) - float(b00["val_patient_level"]["roc_auc"]))
            h3_max_auc_diff = max(h3_max_auc_diff, adiff)

    return {
        "checkpoints_saved": ckpt_count,
        "init_weight_mismatches": init_mismatches,
        "draw_sequence_mismatches": draw_mismatches,
        "h3_replay_vs_stage2_b00_max_prob_diff": h3_max_prob_diff,
        "h3_replay_vs_stage2_b00_max_fold_auc_diff": h3_max_auc_diff,
    }


def load_cell_seed_dfs(cell: str) -> tuple[List[pd.DataFrame], Dict[str, Any]]:
    dfs = []
    per_seed = {}
    for seed in SEEDS_3:
        rows = []
        fold_aucs = {}
        for fold in FOLDS:
            rec = json.loads((MATRIX_DIR / cell / f"s{seed}_f{fold}.json").read_text())
            fold_aucs[f"fold_{fold}"] = float(rec["val_patient_level"]["roc_auc"])
            for r in rec["val_patient_table"]:
                rows.append({
                    "patient_id": r["patient_id"],
                    "true_label": int(r["true_label"]),
                    "predicted_prob": float(r["predicted_prob"]),
                    "fold": fold,
                })
        df = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
        dfs.append(df)
        dec = pairwise_auc_decomposition(df)
        m = compute_binary_classification_metrics(df["true_label"].to_numpy(), df["predicted_prob"].to_numpy(), threshold=0.5)
        per_seed[str(seed)] = {
            "pooled_oof_roc_auc": dec["pooled_auc"],
            "within_fold_pair_weighted_auc": dec["within_fold_pair_weighted_auc"],
            "cross_fold_auc": dec["cross_fold_auc"],
            "brier_score": float(m["brier_score"]),
            "pr_auc": float(m["pr_auc"]),
            "per_fold_roc_auc": fold_aucs,
        }
    return dfs, per_seed


def main() -> None:
    ver = verify_artifacts_and_pairing()
    cell_dfs: Dict[str, List[pd.DataFrame]] = {}
    cell_summaries: Dict[str, Any] = {}

    for c in CELLS:
        dfs, ps = load_cell_seed_dfs(c)
        cell_dfs[c] = dfs
        aucs = [ps[str(s)]["pooled_oof_roc_auc"] for s in SEEDS_3]
        w_aucs = [ps[str(s)]["within_fold_pair_weighted_auc"] for s in SEEDS_3]
        briers = [ps[str(s)]["brier_score"] for s in SEEDS_3]
        cell_summaries[c] = {
            "per_seed": ps,
            "pooled_oof_roc_auc_mean": float(np.mean(aucs)),
            "pooled_oof_roc_auc_sd": float(np.std(aucs, ddof=1)),
            "within_fold_auc_mean": float(np.mean(w_aucs)),
            "brier_mean": float(np.mean(briers)),
            "per_fold_mean": {
                f"fold_{f}": float(np.mean([ps[str(s)]["per_fold_roc_auc"][f"fold_{f}"] for s in SEEDS_3]))
                for f in FOLDS
            },
        }

    contrasts = {}
    for cname, cand, ref in [
        ("H3_replay_minus_K0", "H3_replay", "K0"),
        ("K1_minus_K0", "K1", "K0"),
        ("H3_replay_minus_J0", "H3_replay", "J0"),
        ("H3_replay_minus_K1", "H3_replay", "K1"),
    ]:
        per_seed_d = {
            str(s): (
                cell_summaries[cand]["per_seed"][str(s)]["pooled_oof_roc_auc"]
                - cell_summaries[ref]["per_seed"][str(s)]["pooled_oof_roc_auc"]
            )
            for s in SEEDS_3
        }
        per_seed_w = {
            str(s): (
                cell_summaries[cand]["per_seed"][str(s)]["within_fold_pair_weighted_auc"]
                - cell_summaries[ref]["per_seed"][str(s)]["within_fold_pair_weighted_auc"]
            )
            for s in SEEDS_3
        }
        boot = fast_paired_patient_bootstrap(cell_dfs[cand], cell_dfs[ref], n_boot=5000, seed=2026)
        contrasts[cname] = {
            "per_seed_pooled_delta": per_seed_d,
            "per_seed_within_delta": per_seed_w,
            "mean_pooled_delta": float(np.mean(list(per_seed_d.values()))),
            "mean_within_delta": float(np.mean(list(per_seed_w.values()))),
            "patient_bootstrap": boot,
        }

    inter_per_seed = {
        str(s): (
            contrasts["H3_replay_minus_J0"]["per_seed_pooled_delta"][str(s)]
            - contrasts["K1_minus_K0"]["per_seed_pooled_delta"][str(s)]
        )
        for s in SEEDS_3
    }
    inter_boot = fast_paired_interaction_bootstrap(
        cell_dfs["H3_replay"], cell_dfs["J0"], cell_dfs["K1"], cell_dfs["K0"], n_boot=5000, seed=2026
    )
    contrasts["interaction"] = {
        "per_seed_pooled_delta": inter_per_seed,
        "mean_pooled_delta": float(np.mean(list(inter_per_seed.values()))),
        "patient_bootstrap": inter_boot,
    }

    out = {"verification": ver, "cells": cell_summaries, "contrasts": contrasts}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Verification:", ver)
    for c in CELLS:
        s = cell_summaries[c]
        print(f"{c:10s}: pooled={s['pooled_oof_roc_auc_mean']:.4f}+/-{s['pooled_oof_roc_auc_sd']:.4f}, within={s['within_fold_auc_mean']:.4f}, brier={s['brier_mean']:.4f}")
    for cname, cv in contrasts.items():
        b = cv["patient_bootstrap"]
        print(f"{cname:20s}: mean={cv['mean_pooled_delta']:+.4f}, seeds={ {k: round(v,4) for k,v in cv['per_seed_pooled_delta'].items()} }, CI=[{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}]")


if __name__ == "__main__":
    main()

