#!/usr/bin/env python3
"""Phase 8A Steps 1-2: Canonical protocol audit, cumulative experiment integrity verification, and trivial baselines."""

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

from src.data.dataset import resolve_cancer_mamba_root
from src.data.manifest import build_fold_manifest, verify_no_leakage
from src.evaluation.metrics import compute_binary_classification_metrics
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count


SEEDS = [42, 100, 200]


def get_config_seed_dirs() -> Dict[str, Dict[int, Path]]:
    return {
        "A0_x1": {
            42: REPO_ROOT / "runs" / "20261222_045637_baseline_a0_5fold",
            100: REPO_ROOT / "runs" / "phase3_matrix" / "A0_x1_s100",
            200: REPO_ROOT / "runs" / "phase3_matrix" / "A0_x1_s200",
        },
        "A0_v2": {
            42: REPO_ROOT / "runs" / "phase4_mixup" / "A0_x1_s42_v2",
            100: REPO_ROOT / "runs" / "phase3_matrix" / "A0_x1_s100",
            200: REPO_ROOT / "runs" / "phase3_matrix" / "A0_x1_s200",
        },
        **{
            f"A0-R_x{k}": {s: REPO_ROOT / "runs" / "phase3_matrix" / f"A0-R_x{k}_s{s}" for s in SEEDS}
            for k in (2, 4, 8)
        },
        **{
            f"A1_x{k}": {s: REPO_ROOT / "runs" / "phase3_matrix" / f"A1_x{k}_s{s}" for s in SEEDS}
            for k in (2, 4, 8)
        },
        **{
            f"A2_alpha{a}": {s: REPO_ROOT / "runs" / "phase4_mixup" / f"A2_alpha{a}_s{s}" for s in SEEDS}
            for a in ("01", "02", "05")
        },
        "A3-R_x2": {s: REPO_ROOT / "runs" / "phase5_matrix" / f"A3-R_x2_s{s}" for s in SEEDS},
        **{
            f"A3_x{k}": {s: REPO_ROOT / "runs" / "phase5_matrix" / f"A3_x{k}_s{s}" for s in SEEDS}
            for k in (2, 4, 8)
        },
        **{
            f"A4_x{k}": {s: REPO_ROOT / "runs" / "phase6_matrix" / f"A4_x{k}_s{s}" for s in SEEDS}
            for k in (2, 4, 8)
        },
        **{
            f"A5_x{k}": {s: REPO_ROOT / "runs" / "phase7_matrix" / f"A5_x{k}_s{s}" for s in SEEDS}
            for k in (2, 4, 8)
        },
    }


def audit_historical_runs(data_root: Path) -> Dict[str, Any]:
    patient_index_path = data_root / "data/processed/patient_index.json"
    splits_path = data_root / "data/splits/folds_v1.json"

    # Build ground-truth fold -> val patient -> label map
    gt_fold_patients: Dict[int, Dict[str, int]] = {}
    gt_fold_train_vols: Dict[int, int] = {}
    for f in range(5):
        entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[f], data_root=data_root)
        verify_no_leakage(entries, val_folds=[f])
        gt_fold_patients[f] = {e.patient_id: int(e.label) for e in entries if e.split == "val"}
        gt_fold_train_vols[f] = sum(1 for e in entries if e.split == "train")

    all_gt_patients = {}
    for f, pmap in gt_fold_patients.items():
        all_gt_patients.update(pmap)
    assert len(all_gt_patients) == 72, f"Expected 72 OOF patients, got {len(all_gt_patients)}"

    ref_params = get_model_param_count(TinyCNN3D())
    assert ref_params == 73097

    cfg_map = get_config_seed_dirs()
    audit_rows: List[Dict[str, Any]] = []
    issues: List[str] = []

    for cfg_name, seed_dirs in cfg_map.items():
        exp_factor = float(cfg_name.split("_x")[1]) if "_x" in cfg_name else 1.0
        for seed, rdir in seed_dirs.items():
            completed_folds = 0
            seen_patients: Dict[str, int] = {}
            steps_ok = True
            expansion_ok = True
            labels_ok = True
            folds_ok = True
            fold_seed_vals = []

            for f in range(5):
                fdir = rdir / f"fold_{f}"
                m_path = fdir / "metrics.json"
                if not m_path.exists():
                    issues.append(f"{cfg_name} s{seed} fold_{f}: missing metrics.json")
                    continue
                completed_folds += 1
                m = json.loads(m_path.read_text())
                sm = m.get("summary", m)

                steps = sm.get("optimizer_steps") or sm.get("steps")
                if steps != 480:
                    steps_ok = False
                    issues.append(f"{cfg_name} s{seed} fold_{f}: optimizer_steps={steps} != 480")

                if "fold_seed" in sm:
                    fold_seed_vals.append(sm["fold_seed"])

                n_train = sm.get("n_train_total") or sm.get("n_train_volumes")
                if n_train is not None:
                    expected_n = int(round(gt_fold_train_vols[f] * exp_factor))
                    if int(n_train) != expected_n:
                        expansion_ok = False
                        issues.append(f"{cfg_name} s{seed} fold_{f}: n_train={n_train} != {expected_n}")

                # Check patient predictions CSV
                pat_csv = fdir / "patient_predictions.csv"
                if not pat_csv.exists():
                    pat_csv = fdir / "predictions_patient.csv"
                if not pat_csv.exists():
                    issues.append(f"{cfg_name} s{seed} fold_{f}: missing patient predictions CSV")
                    continue

                pdf = pd.read_csv(pat_csv)
                for row in pdf.to_dict(orient="records"):
                    pid = str(row["patient_id"])
                    lbl = int(row["true_label"])
                    if pid not in gt_fold_patients[f]:
                        folds_ok = False
                        issues.append(f"{cfg_name} s{seed} fold_{f}: unexpected patient {pid}")
                    elif gt_fold_patients[f][pid] != lbl:
                        labels_ok = False
                        issues.append(f"{cfg_name} s{seed} fold_{f}: label mismatch for {pid}")
                    if pid in seen_patients:
                        issues.append(f"{cfg_name} s{seed}: duplicate patient {pid}")
                    seen_patients[pid] = lbl

            n_oof = len(seen_patients)
            if n_oof != 72:
                issues.append(f"{cfg_name} s{seed}: n_oof={n_oof} != 72")

            # Protocol note
            if cfg_name == "A0_x1" and seed == 42:
                proto_status = "LEGACY_SHUFFLE_TRUE"
            elif cfg_name.startswith("A5"):
                proto_status = "NONCANONICAL_FOLD_SEED (seed+fold instead of seed*100+fold)"
            else:
                proto_status = "CANONICAL_480"

            audit_rows.append({
                "config": cfg_name,
                "seed": seed,
                "completed_folds": completed_folds,
                "unique_oof_patients": n_oof,
                "steps_ok": steps_ok,
                "expansion_ok": expansion_ok,
                "labels_ok": labels_ok,
                "folds_ok": folds_ok,
                "fold_seed_vals": fold_seed_vals,
                "protocol_status": proto_status,
            })

    return {
        "tinycnn3d_params": ref_params,
        "gt_oof_patients": 72,
        "total_config_seeds_audited": len(audit_rows),
        "total_issues": len(issues),
        "issues": issues,
        "rows": audit_rows,
    }


def compute_trivial_baselines(data_root: Path) -> Dict[str, Any]:
    patient_index_path = data_root / "data/processed/patient_index.json"
    splits_path = data_root / "data/splits/folds_v1.json"

    oof_prev_true, oof_prev_prob = [], []
    oof_maj_true, oof_maj_prob = [], []
    per_fold = []

    for f in range(5):
        entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[f], data_root=data_root)
        verify_no_leakage(entries, val_folds=[f])

        # Patient-level unique labels on training and validation folds
        train_pat_lbl = {}
        val_pat_lbl = {}
        for e in entries:
            if e.split == "train":
                train_pat_lbl[e.patient_id] = int(e.label)
            elif e.split == "val":
                val_pat_lbl[e.patient_id] = int(e.label)

        p_train = float(np.mean(list(train_pat_lbl.values())))
        maj_class = 1.0 if p_train >= 0.5 else 0.0

        f_true = [val_pat_lbl[pid] for pid in sorted(val_pat_lbl.keys())]
        f_prev_p = [p_train] * len(f_true)
        f_maj_p = [maj_class] * len(f_true)

        oof_prev_true.extend(f_true)
        oof_prev_prob.extend(f_prev_p)
        oof_maj_true.extend(f_true)
        oof_maj_prob.extend(f_maj_p)

        per_fold.append({
            "fold": f,
            "n_train_patients": len(train_pat_lbl),
            "n_val_patients": len(val_pat_lbl),
            "train_pos_prevalence": round(p_train, 4),
            "majority_class": int(maj_class),
            "prevalence_predictor": compute_binary_classification_metrics(np.array(f_true), np.array(f_prev_p), 0.5),
            "majority_predictor": compute_binary_classification_metrics(np.array(f_true), np.array(f_maj_p), 0.5),
        })

    pooled_prev = compute_binary_classification_metrics(np.array(oof_prev_true), np.array(oof_prev_prob), 0.5)
    pooled_maj = compute_binary_classification_metrics(np.array(oof_maj_true), np.array(oof_maj_prob), 0.5)
    mean_fold_prev_auc = round(float(np.mean([r["prevalence_predictor"]["roc_auc"] for r in per_fold])), 4)
    mean_fold_maj_auc = round(float(np.mean([r["majority_predictor"]["roc_auc"] for r in per_fold])), 4)

    return {
        "note": "PR-AUC computed via sklearn.metrics.average_precision_score",
        "prevalence_predictor": {
            "pooled_oof": pooled_prev,
            "mean_fold_roc_auc": mean_fold_prev_auc,
        },
        "majority_predictor": {
            "pooled_oof": pooled_maj,
            "mean_fold_roc_auc": mean_fold_maj_auc,
        },
        "per_fold": per_fold,
    }


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase8a"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = resolve_cancer_mamba_root()

    audit = audit_historical_runs(data_root)
    (out_dir / "canonical_audit_report.json").write_text(json.dumps(audit, indent=2))

    trivial = compute_trivial_baselines(data_root)
    (out_dir / "trivial_baselines.json").write_text(json.dumps(trivial, indent=2))

    print(f"Audited {audit['total_config_seeds_audited']} config-seed runs; issues={audit['total_issues']}")
    if audit["issues"]:
        for iss in audit["issues"][:20]:
            print("  ISSUE:", iss)
    noncanon = [r for r in audit["rows"] if r["protocol_status"] != "CANONICAL_480"]
    print(f"Non-canonical config-seeds ({len(noncanon)}):")
    for r in noncanon:
        print(f"  {r['config']} s{r['seed']}: {r['protocol_status']}")
    print("\nTrivial Prevalence Predictor (Pooled OOF):", trivial["prevalence_predictor"]["pooled_oof"])
    print("Trivial Majority Predictor (Pooled OOF):", trivial["majority_predictor"]["pooled_oof"])


if __name__ == "__main__":
    main()
