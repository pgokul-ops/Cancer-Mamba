#!/usr/bin/env python3
"""Phase 10A: Physical crop reconstruction, 159 overlays, scan timing/contrast audit, patient weighting, and Fold-0 pathology."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
for p in (str(REPO_ROOT), str(CM_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocessing.dicom import get_sorted_dicom_files, reconstruct_volume_from_dicom
from preprocessing.resampling import standardize_volume
from src.data.crop_geometry import (
    compute_body_foreground_coverage,
    compute_crop_box_on_original,
    compute_p1_body_box_spec,
)
from src.data.manifest import build_fold_manifest
from src.training.sampler import ResumableShuffleSampler


def _save_overlay_png(
    arr_hu: np.ndarray,
    proc_vol: np.ndarray,
    bounds_zyx: list,
    out_png: Path,
    anon_label: str,
    spacing_xyz: tuple,
) -> None:
    arr_n = np.clip((arr_hu + 135.0) / 350.0, 0.0, 1.0)
    oz, oy, ox = arr_n.shape
    (z0, z1), (y0, y1), (x0, x1) = bounds_zyx
    zc, yc, xc = int((z0 + z1) / 2), int((y0 + y1) / 2), int((x0 + x1) / 2)
    zc = min(max(0, zc), oz - 1)
    yc = min(max(0, yc), oy - 1)
    xc = min(max(0, xc), ox - 1)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.5))
    # Top row: Original CT with red 120x120x240 mm crop box
    views = [
        (arr_n[zc, :, :], (x0, y0, x1 - x0, y1 - y0), f"Orig Axial (z={zc}/{oz})"),
        (arr_n[:, yc, :], (x0, z0, x1 - x0, z1 - z0), f"Orig Coronal (y={yc}/{oy})"),
        (arr_n[:, :, xc], (y0, z0, y1 - y0, z1 - z0), f"Orig Sagittal (x={xc}/{ox})"),
    ]
    for col, (sl, (rx, ry, rw, rh), title) in enumerate(views):
        ax = axes[0, col]
        ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")
        rect = patches.Rectangle((rx, ry), rw, rh, linewidth=1.6, edgecolor="red", facecolor="none")
        ax.add_patch(rect)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    # Bottom row: Stored 80^3 slices
    proc_views = [
        (proc_vol[40, :, :], "Stored 80^3 Axial"),
        (proc_vol[:, 40, :], "Stored 80^3 Coronal"),
        (proc_vol[:, :, 40], "Stored 80^3 Sagittal"),
    ]
    for col, (sl, title) in enumerate(proc_views):
        ax = axes[1, col]
        ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"{anon_label} | orig={ox}x{oy}x{oz} sp={spacing_xyz[0]:.2f}x{spacing_xyz[1]:.2f}x{spacing_xyz[2]:.2f}mm", fontsize=9.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def run_crop_and_timing_audit(out_dir: Path) -> pd.DataFrame:
    pindex = json.loads((CM_ROOT / "data/processed/patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data/manifests/manifest_v1.json").read_text())
    meta_df = pd.read_csv(CM_ROOT / "DATA/metadata.csv")
    meta_by_series = meta_df.set_index("Series UID").to_dict(orient="index")
    smap = {s["series_id"]: s for s in manifest["series"]}

    elig_pids = sorted([pid for pid, info in pindex.items() if info.get("label_v2") is not None])
    anon_map = {pid: f"P{i+1:03d}" for i, pid in enumerate(elig_pids)}

    rows = []
    review_rows = []
    overlays_dir = out_dir / "overlays"

    for pid in elig_pids:
        pinfo = pindex[pid]
        anon_pid = anon_map[pid]
        tss = pid.split("-")[1]  # TCGA Tissue Source Site code
        study_dates = set()
        for v_idx, v in enumerate(pinfo["volumes"]):
            sid = v["series_id"]
            s_entry = smap.get(sid, {})
            m_entry = meta_by_series.get(sid, {})
            raw_dir = CM_ROOT / s_entry["path"]
            pt_payload = torch.load(CM_ROOT / v["cached_path"], map_location="cpu", weights_only=False)
            stored_vol = pt_payload["volume"].squeeze(0).float().numpy()

            img, err = reconstruct_volume_from_dicom(raw_dir, expected_instances=None, series_id=sid)
            assert err is None and img is not None, f"Failed DICOM reconstruct for {anon_pid} {sid}: {err}"

            repro_vol, _ = standardize_volume(img, target_shape=(80, 80, 80), resampling_mode="mode_a", roi_mode="full_volume")
            repro_max_diff = float(np.max(np.abs(repro_vol - stored_vol)))

            arr_hu = sitk.GetArrayFromImage(img)  # (Z, Y, X)
            orig_size_xyz = img.GetSize()
            orig_spacing_xyz = img.GetSpacing()

            box = compute_crop_box_on_original(orig_size_xyz, orig_spacing_xyz)
            fg = compute_body_foreground_coverage(arr_hu, box["orig_crop_bounds_zyx"])
            p1 = compute_p1_body_box_spec(arr_hu, orig_spacing_xyz)

            # Read DICOM header tags from first sorted file
            sorted_files = get_sorted_dicom_files(raw_dir, sid)
            ds0 = pydicom.dcmread(sorted_files[0], stop_before_pixels=True)
            contrast_agent = str(ds0.get("ContrastBolusAgent", "")).strip()
            image_type = str(ds0.get("ImageType", ""))
            study_date = str(m_entry.get("Study Date", ds0.get("StudyDate", ""))).strip()
            study_dates.add(study_date)

            ov_path = overlays_dir / anon_pid / f"vol_{v_idx+1:02d}.png"
            _save_overlay_png(
                arr_hu, stored_vol, box["orig_crop_bounds_zyx"], ov_path,
                f"{anon_pid}_vol{v_idx+1:02d} ({v.get('role_tag')})", orig_spacing_xyz
            )

            rows.append({
                "anon_pid": anon_pid,
                "pid": pid,
                "tss_site": tss,
                "fold": int(pinfo["fold"]),
                "label_v2": int(pinfo["label_v2"]),
                "vol_idx": v_idx + 1,
                "n_patient_vols": len(pinfo["volumes"]),
                "n_patient_studies": len(set(x["study_id"] for x in pinfo["volumes"])),
                "study_date": study_date,
                "role_tag": v.get("role_tag", ""),
                "series_desc": v.get("series_description", ""),
                "manufacturer": str(s_entry.get("manufacturer", "UNKNOWN")),
                "contrast_agent": contrast_agent if contrast_agent else "NONE_RECORDED",
                "has_contrast_tag": bool(contrast_agent),
                "is_localizer": "LOCALIZER" in image_type.upper() or orig_size_xyz[2] <= 5,
                "is_chest_or_lung_series": v.get("role_tag", "") in ("chest_std", "lung_window"),
                "orig_x": orig_size_xyz[0], "orig_y": orig_size_xyz[1], "orig_z": orig_size_xyz[2],
                "dx": round(orig_spacing_xyz[0], 4), "dy": round(orig_spacing_xyz[1], 4), "dz": round(orig_spacing_xyz[2], 4),
                "repro_max_abs_diff": repro_max_diff,
                "scan_cov_frac": round(box["scan_volume_coverage_frac"], 4),
                "body_fg_cov_frac": round(fg["body_foreground_coverage_frac"], 4),
                "p1_eff_iso_mm": p1["p1_effective_iso_spacing_mm"],
                "p1_downsample_ratio": p1["p1_inplane_downsampling_ratio"],
            })
            # Outcome-blinded review sheet (no label_v2, no pid!)
            review_rows.append({
                "anon_pid": anon_pid,
                "vol_idx": v_idx + 1,
                "overlay_rel_path": f"overlays/{anon_pid}/vol_{v_idx+1:02d}.png",
                "role_tag": v.get("role_tag", ""),
                "orig_shape_xyz": f"{orig_size_xyz[0]}x{orig_size_xyz[1]}x{orig_size_xyz[2]}",
                "scan_cov_frac": round(box["scan_volume_coverage_frac"], 4),
                "body_fg_cov_frac": round(fg["body_foreground_coverage_frac"], 4),
                "anatomical_region_retained": "",
                "pelvis_adnexa_visible": "",
                "notes": "",
            })

    df = pd.DataFrame(rows)
    df.drop(columns=["pid"]).to_csv(out_dir / "volume_audit_deidentified.csv", index=False)
    pd.DataFrame(review_rows).to_csv(out_dir / "anatomical_review_sheet.csv", index=False)
    return df


def audit_patient_weighting_and_folds(vol_df: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """Trace A0_v2 ResumableShuffleSampler draws per patient and Fold 0 vs other folds."""
    patient_index_path = CM_ROOT / "data/processed/patient_index.json"
    splits_path = CM_ROOT / "data/splits/folds_v1.json"

    sampler_stats = []
    for f in range(5):
        entries = build_fold_manifest(patient_index_path, splits_path, val_folds=[f], data_root=CM_ROOT)
        tr_e = [e for e in entries if e.split == "train"]
        n_tr = len(tr_e)
        # 480 steps * batch_size 4 = 1920 volume draws
        sampler = ResumableShuffleSampler(n_tr, base_seed=4200 + f)
        draws = []
        ep = 1
        while len(draws) < 1920:
            sampler.set_epoch_and_offset(ep, 0)
            draws.extend(list(iter(sampler)))
            ep += 1
        draws = draws[:1920]
        pat_counts = Counter(tr_e[i].patient_id for i in draws)
        vol_counts = Counter(e.patient_id for e in tr_e)
        pat_lbls = {e.patient_id: int(e.label) for e in tr_e}

        exp_per_vol = 1920.0 / n_tr
        obs_vals = list(pat_counts.values())
        vol_weighted_pos_rate = float(np.mean([int(e.label) for e in tr_e]))
        pat_level_pos_rate = float(np.mean(list(pat_lbls.values())))
        sampler_stats.append({
            "fold": f,
            "n_train_volumes": n_tr,
            "n_train_patients": len(pat_lbls),
            "expected_draws_per_volume": round(exp_per_vol, 2),
            "obs_draws_per_patient_min": int(min(obs_vals)),
            "obs_draws_per_patient_median": float(np.median(obs_vals)),
            "obs_draws_per_patient_max": int(max(obs_vals)),
            "patient_level_pos_rate": round(pat_level_pos_rate, 4),
            "volume_weighted_pos_rate": round(vol_weighted_pos_rate, 4),
        })

    # Patient-level summary across folds
    pat_df = vol_df.groupby(["anon_pid", "fold", "label_v2", "tss_site"]).agg(
        n_vols=("vol_idx", "count"),
        n_studies=("n_patient_studies", "first"),
        manufacturer=("manufacturer", "first"),
        has_chest_or_lung=("is_chest_or_lung_series", "any"),
        has_contrast=("has_contrast_tag", "any"),
        dz_median=("dz", "median"),
        body_fg_cov_mean=("body_fg_cov_frac", "mean"),
    ).reset_index()

    fold_profiles = []
    for f in range(5):
        va_p = pat_df[pat_df["fold"] == f]
        tr_p = pat_df[pat_df["fold"] != f]
        # Combinations of (manufacturer, label_v2) or (tss_site) in val that are rare/absent in train
        tr_sites = Counter(tr_p["tss_site"])
        va_sites = Counter(va_p["tss_site"])
        unseen_sites = [s for s in va_sites if tr_sites[s] == 0]
        tr_mfg_lbl = Counter(zip(tr_p["manufacturer"], tr_p["label_v2"]))
        va_mfg_lbl = Counter(zip(va_p["manufacturer"], va_p["label_v2"]))
        rare_mfg_lbl = {f"{k[0]}_y{k[1]}": {"val": v, "train": tr_mfg_lbl[k]} for k, v in va_mfg_lbl.items() if tr_mfg_lbl[k] <= 2}

        fold_profiles.append({
            "fold": f,
            "n_val_patients": int(len(va_p)),
            "n_val_pos": int(va_p["label_v2"].sum()),
            "n_val_neg": int(len(va_p) - va_p["label_v2"].sum()),
            "val_mean_vols_per_patient": round(float(va_p["n_vols"].mean()), 2),
            "val_multi_study_patients": int((va_p["n_studies"] > 1).sum()),
            "val_chest_or_lung_patients": int(va_p["has_chest_or_lung"].sum()),
            "val_contrast_tag_patients": int(va_p["has_contrast"].sum()),
            "val_body_fg_cov_mean": round(float(va_p["body_fg_cov_mean"].mean()), 4),
            "val_manufacturers": dict(Counter(va_p["manufacturer"])),
            "val_sites_absent_in_train": unseen_sites,
            "rare_or_absent_mfg_label_in_train": rare_mfg_lbl,
        })

    # 20-seed per-patient ranking consistency (from Phase 9 stability_20seed at 480 steps)
    stab_dir = REPO_ROOT / "runs" / "phase9" / "stability_20seed"
    pat_probs_20 = defaultdict(list)
    pat_meta = {}
    for pfile in sorted(stab_dir.glob("s*_f*.json")):
        rec = json.loads(pfile.read_text())
        f = rec["fold"]
        for row in rec["budgets"]["480"]["val_patient_table"]:
            pid = row["patient_id"]
            pat_probs_20[pid].append(row["predicted_prob"])
            pat_meta[pid] = {"fold": f, "true_label": row["true_label"]}

    # Identify patients consistently misranked across 20 seeds (e.g. mean prob < 0.5 for label=1 or > 0.5 for label=0, or extreme error)
    misranked = []
    for pid, probs in pat_probs_20.items():
        y = pat_meta[pid]["true_label"]
        mp = float(np.mean(probs))
        err = abs(y - mp)
        if (y == 1 and mp < 0.45) or (y == 0 and mp > 0.65):
            misranked.append({
                "fold": pat_meta[pid]["fold"],
                "true_label": y,
                "mean_prob_20seeds": round(mp, 4),
                "std_prob_20seeds": round(float(np.std(probs)), 4),
                "abs_error": round(err, 4),
            })
    misranked_by_fold = Counter(m["fold"] for m in misranked)

    return {
        "sampler_weighting": sampler_stats,
        "fold_profiles": fold_profiles,
        "consistently_misranked_patients_count": len(misranked),
        "consistently_misranked_by_fold": dict(sorted(misranked_by_fold.items())),
    }


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase10a"
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_df = run_crop_and_timing_audit(out_dir)
    wf = audit_patient_weighting_and_folds(vol_df, out_dir)

    summary = {
        "n_volumes_audited": len(vol_df),
        "n_patients_audited": int(vol_df["anon_pid"].nunique()),
        "repro_max_abs_diff_overall": float(vol_df["repro_max_abs_diff"].max()),
        "scan_cov_frac_mean_min_max": [
            round(float(vol_df["scan_cov_frac"].mean()), 4),
            round(float(vol_df["scan_cov_frac"].min()), 4),
            round(float(vol_df["scan_cov_frac"].max()), 4),
        ],
        "body_fg_cov_frac_mean_min_max": [
            round(float(vol_df["body_fg_cov_frac"].mean()), 4),
            round(float(vol_df["body_fg_cov_frac"].min()), 4),
            round(float(vol_df["body_fg_cov_frac"].max()), 4),
        ],
        "p1_eff_iso_mm_median_min_max": [
            round(float(vol_df["p1_eff_iso_mm"].median()), 3),
            round(float(vol_df["p1_eff_iso_mm"].min()), 3),
            round(float(vol_df["p1_eff_iso_mm"].max()), 3),
        ],
        "role_tag_counts": dict(Counter(vol_df["role_tag"])),
        "chest_or_lung_volumes_count": int(vol_df["is_chest_or_lung_series"].sum()),
        "localizer_volumes_count": int(vol_df["is_localizer"].sum()),
        "contrast_tag_recorded_count": int(vol_df["has_contrast_tag"].sum()),
        **wf,
    }
    (out_dir / "phase10a_audit_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

