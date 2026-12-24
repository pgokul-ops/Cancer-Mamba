#!/usr/bin/env python3
"""Phase 9 Steps 1-2: Full Dataset, Label, and Preprocessing Information-Loss Audit (read-only on Cancer-Mamba)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
if str(CM_ROOT) not in sys.path:
    sys.path.insert(0, str(CM_ROOT))

try:
    from preprocessing.dicom import reconstruct_volume_from_dicom
except ImportError:
    reconstruct_volume_from_dicom = None


def audit_dataset_and_labels(out_dir: Path) -> Dict[str, Any]:
    clin_df = pd.read_csv(CM_ROOT / "DATA" / "ClinicalData101515.csv")
    clin_df["patient_id"] = clin_df["Unnamed: 0"].astype(str).str.strip()
    meta_df = pd.read_csv(CM_ROOT / "DATA" / "metadata.csv")
    pindex = json.loads((CM_ROOT / "data" / "processed" / "patient_index.json").read_text())
    folds = json.loads((CM_ROOT / "data" / "splits" / "folds_v1.json").read_text())
    manifest = json.loads((CM_ROOT / "data" / "manifests" / "manifest_v1.json").read_text())

    # Check label_v2 correctness against ClinicalData101515.csv
    clin_map = clin_df.set_index("patient_id").to_dict(orient="index")
    patients_dict = pindex.get("patients", pindex)

    censor_violations = 0
    label_mismatches = 0
    eligible_patients = []
    excluded_patients = []
    vols_per_patient = []
    studies_per_patient = []
    within_patient_l1_sims = []

    for pid, pinfo in sorted(patients_dict.items()):
        lbl2 = pinfo.get("label_v2")
        crow = clin_map.get(pid)
        if crow is None:
            excluded_patients.append({"pid_idx": len(excluded_patients), "reason": "missing_clinical"})
            continue

        os_days = pd.to_numeric(crow.get("OS"), errors="coerce")
        is_dead = crow.get("DeadatFollowUp")
        # Expected label_v2: 1 if Dead & OS < 1825; 0 if OS >= 1825; None if censored < 1825
        if pd.notna(is_dead) and bool(is_dead) and pd.notna(os_days) and os_days < 1825:
            expected = 1
        elif pd.notna(os_days) and os_days >= 1825:
            expected = 0
        else:
            expected = None

        if lbl2 is not None and expected is None:
            censor_violations += 1
        if lbl2 != expected:
            label_mismatches += 1

        vols = pinfo.get("volumes", [])
        if lbl2 is not None and len(vols) > 0:
            eligible_patients.append(pid)
            vols_per_patient.append(len(vols))
            studies_per_patient.append(len(set(v.get("study_id") for v in vols)))

            # Near-duplicate check for multi-volume patients
            if len(vols) > 1:
                loaded_vs = []
                for v in vols:
                    t = torch.load(CM_ROOT / v["cached_path"], map_location="cpu", weights_only=False)["volume"].float().numpy().ravel()
                    loaded_vs.append(t)
                for i in range(len(loaded_vs)):
                    for j in range(i + 1, len(loaded_vs)):
                        mae = float(np.mean(np.abs(loaded_vs[i] - loaded_vs[j])))
                        within_patient_l1_sims.append(mae)
        else:
            excluded_patients.append({"reason": "censored_lt_5yr_or_missing_os"})

    # Fold integrity check
    fold_pid_sets = {k: set(v) for k, v in folds["folds"].items()}
    overlaps = 0
    keys = list(fold_pid_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlaps += len(fold_pid_sets[keys[i]] & fold_pid_sets[keys[j]])

    # Acquisition manufacturer & StudyDate check from metadata.csv + manifest_v1.json
    elig_set = set(eligible_patients)
    series_by_id = {s["series_id"]: s for s in manifest["series"]}
    manufacturers = Counter()
    slice_thickness_vals = []
    for pid in eligible_patients:
        for v in patients_dict[pid]["volumes"]:
            s = series_by_id.get(v["series_id"], {})
            manufacturers[str(s.get("manufacturer", "UNKNOWN"))] += 1
            sp = s.get("spacing", [])
            if len(sp) == 3:
                slice_thickness_vals.append(float(sp[2]))

    # Check StudyDate spread for multi-study patients in metadata.csv
    multi_study_pids = [pid for pid, ns in zip(eligible_patients, studies_per_patient) if ns > 1]
    study_date_cols = [c for c in meta_df.columns if "Date" in c or "date" in c]

    report = {
        "total_patients_in_index": len(patients_dict),
        "eligible_patients_label_v2": len(eligible_patients),
        "excluded_patients_count": len(excluded_patients),
        "total_eligible_volumes": int(sum(vols_per_patient)),
        "censor_before_5yr_violations": censor_violations,
        "label_v2_mismatches": label_mismatches,
        "fold_patient_overlaps": overlaps,
        "vols_per_patient_stats": {
            "min": int(min(vols_per_patient)),
            "median": float(np.median(vols_per_patient)),
            "mean": round(float(np.mean(vols_per_patient)), 3),
            "max": int(max(vols_per_patient)),
            "patients_with_gt1_vol": int(sum(1 for x in vols_per_patient if x > 1)),
            "patients_with_gt1_study": int(sum(1 for x in studies_per_patient if x > 1)),
        },
        "within_patient_pairwise_mae": {
            "num_pairs": len(within_patient_l1_sims),
            "min": round(float(min(within_patient_l1_sims)), 5) if within_patient_l1_sims else None,
            "median": round(float(np.median(within_patient_l1_sims)), 5) if within_patient_l1_sims else None,
            "near_dup_lt_0_01": int(sum(1 for x in within_patient_l1_sims if x < 0.01)),
        },
        "manufacturer_counts": dict(manufacturers),
        "metadata_date_columns": study_date_cols,
        "raw_spacing_z_stats_mm": {
            "min": round(float(min(slice_thickness_vals)), 3),
            "median": round(float(np.median(slice_thickness_vals)), 3),
            "max": round(float(max(slice_thickness_vals)), 3),
        },
    }
    return report


def audit_preprocessing_info_loss(out_dir: Path) -> Dict[str, Any]:
    pindex = json.loads((CM_ROOT / "data" / "processed" / "patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data" / "manifests" / "manifest_v1.json").read_text())
    series_by_id = {s["series_id"]: s for s in manifest["series"]}

    orig_shapes, orig_spacings, target_spacings = [], [], []
    orig_fovs_mm, retained_fovs_mm = [], []
    vol_retention_fracs = []
    fg_fracs, border_touch_fracs = [], []
    resampled_shapes = []

    sample_vis_candidates = []

    for pid, pinfo in sorted(pindex.get("patients", pindex).items()):
        if pinfo.get("label_v2") is None:
            continue
        for v in pinfo.get("volumes", []):
            pl = torch.load(CM_ROOT / v["cached_path"], map_location="cpu", weights_only=False)
            vol = pl["volume"].squeeze(0).float().numpy()  # (80, 80, 80)
            oshape = pl["original_shape"]     # (X, Y, Z)
            ospace = pl["original_spacing"]   # (dx, dy, dz)
            tspace = pl["spacing"]            # (1.5, 1.5, 3.0)

            orig_shapes.append(oshape)
            orig_spacings.append(ospace)
            target_spacings.append(tspace)

            # Physical FOV in mm: (X, Y, Z)
            ofov = [oshape[i] * ospace[i] for i in range(3)]
            rfov = [80 * tspace[i] for i in range(3)]
            orig_fovs_mm.append(ofov)
            retained_fovs_mm.append(rfov)

            # Resampled shape before 80x80x80 center crop/pad
            rshape = [int(round(oshape[i] * ospace[i] / tspace[i])) for i in range(3)]
            resampled_shapes.append(rshape)

            # Physical volume retention fraction (capped at 1.0 per axis)
            frac_xyz = [min(1.0, rfov[i] / max(1e-6, ofov[i])) for i in range(3)]
            vol_retention_fracs.append(frac_xyz[0] * frac_xyz[1] * frac_xyz[2])

            fg_fracs.append(float(np.mean(vol > 0.01)))
            # Check whether tissue (>0.05) touches the X/Y boundaries of the 80x80x80 crop
            touches_xy = (
                np.mean(vol[:, 0, :] > 0.05) > 0.05
                or np.mean(vol[:, -1, :] > 0.05) > 0.05
                or np.mean(vol[:, :, 0] > 0.05) > 0.05
                or np.mean(vol[:, :, -1] > 0.05) > 0.05
            )
            border_touch_fracs.append(float(touches_xy))

            if len(sample_vis_candidates) < 2:
                s = series_by_id.get(v["series_id"], {})
                if s.get("path"):
                    sample_vis_candidates.append((pid, v, s["path"], vol, oshape, ospace))

    osh = np.array(orig_shapes)
    osp = np.array(orig_spacings)
    ofv = np.array(orig_fovs_mm)
    rsh = np.array(resampled_shapes)

    # Generate matched original DICOM vs processed 80x80x80 slice figure
    if sample_vis_candidates and reconstruct_volume_from_dicom is not None:
        fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
        for row_idx, (pid, vinfo, raw_path, proc_vol, oshape, ospace) in enumerate(sample_vis_candidates):
            img, err = reconstruct_volume_from_dicom(
                CM_ROOT / raw_path, expected_instances=None, series_id=vinfo["series_id"]
            )
            if img is not None:
                import SimpleITK as sitk
                arr_hu = sitk.GetArrayFromImage(img)  # (Z, Y, X)
                arr_norm = np.clip((arr_hu - (-135.0)) / 350.0, 0.0, 1.0)
                oz, oy, ox = arr_norm.shape
                orig_slices = [arr_norm[oz // 2, :, :], arr_norm[:, oy // 2, :], arr_norm[:, :, ox // 2]]
                proc_slices = [proc_vol[40, :, :], proc_vol[:, 40, :], proc_vol[:, :, 40]]
                titles = ["Orig Axial", "Orig Coronal", "Orig Sagittal", "Proc Axial", "Proc Coronal", "Proc Sagittal"]
                for col_idx, (sl, t) in enumerate(zip(orig_slices + proc_slices, titles)):
                    ax = axes[row_idx, col_idx]
                    ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")
                    if row_idx == 0:
                        ax.set_title(t, fontsize=9)
                    if col_idx == 0:
                        ax.set_ylabel(f"Sample {row_idx+1}\n{oshape[0]}x{oshape[1]}x{oshape[2]}", fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
        fig.suptitle("Phase 9 Preprocessing Audit: Full-FOV Original CT vs Center-Cropped 80×80×80 (120×120×240 mm)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / "preproc_orig_vs_80x80x80.png", dpi=200)
        fig.savefig(out_dir / "preproc_orig_vs_80x80x80.pdf")
        plt.close(fig)

    return {
        "n_eligible_volumes": len(orig_shapes),
        "resampling_mode": "mode_a (1.5mm x 1.5mm x 3.0mm)",
        "roi_mode": "full_volume (center crop/pad to 80x80x80)",
        "hu_window": [-135.0, 215.0],
        "retained_physical_fov_mm": [120.0, 120.0, 240.0],
        "original_shape_median_xyz": [float(np.median(osh[:, i])) for i in range(3)],
        "original_spacing_median_mm": [round(float(np.median(osp[:, i])), 4) for i in range(3)],
        "original_fov_mm_median": [round(float(np.median(ofv[:, i])), 1) for i in range(3)],
        "original_fov_mm_min_max": [
            [round(float(ofv[:, i].min()), 1), round(float(ofv[:, i].max()), 1)] for i in range(3)
        ],
        "resampled_shape_median_xyz": [float(np.median(rsh[:, i])) for i in range(3)],
        "physical_volume_retained_mean": round(float(np.mean(vol_retention_fracs)), 4),
        "physical_volume_retained_min": round(float(np.min(vol_retention_fracs)), 4),
        "physical_volume_retained_max": round(float(np.max(vol_retention_fracs)), 4),
        "processed_foreground_fraction_mean": round(float(np.mean(fg_fracs)), 4),
        "volumes_clipping_xy_crop_boundary_frac": round(float(np.mean(border_touch_fracs)), 4),
    }


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase9"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_rep = audit_dataset_and_labels(out_dir)
    pp_rep = audit_preprocessing_info_loss(out_dir)
    full = {"dataset_and_labels": ds_rep, "preprocessing": pp_rep}
    (out_dir / "phase9_data_preproc_audit.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
