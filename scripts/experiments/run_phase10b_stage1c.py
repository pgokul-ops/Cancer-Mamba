#!/usr/bin/env python3
"""Phase 10B Stage 1C: Patient count reconciliation, 23 repeated-position stack resolution,
3 large-gap investigations, blinded anatomy review, and selection_manifest_v3."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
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

from preprocessing.dicom import get_sorted_dicom_files
from preprocessing.resampling import standardize_volume


def _reconcile_v2_patients(v2_df: pd.DataFrame) -> Dict[str, Any]:
    ret = v2_df[v2_df["included"] == True]
    c_1_flag, c_2_one_flag, c_2_both_flag, c_no_flag = 0, 0, 0, 0
    zero_if_excl = 0
    for ap, grp in ret.groupby("anon_pid"):
        n_ret = len(grp)
        n_flg = int((grp["stage1b_disposition"] == "unresolved").sum())
        if n_flg == 0:
            c_no_flag += 1
        elif n_ret == 1 and n_flg == 1:
            c_1_flag += 1
        elif n_ret == 2 and n_flg == 1:
            c_2_one_flag += 1
        elif n_ret == 2 and n_flg == 2:
            c_2_both_flag += 1
        if n_ret - n_flg == 0:
            zero_if_excl += 1
    return {
        "total_patients": int(ret["anon_pid"].nunique()),
        "one_retained_flagged": c_1_flag,
        "two_retained_one_flagged": c_2_one_flag,
        "two_retained_both_flagged": c_2_both_flag,
        "no_retained_flags": c_no_flag,
        "patients_with_zero_if_flagged_removed": zero_if_excl,
    }


def _check_stack_coherence(insts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check if a subset of DICOM instances forms an internally coherent ordered stack."""
    if len(insts) < 10:
        return {"coherent": False, "reason": f"too_few_slices ({len(insts)})"}
    # Consistent in-plane geometry
    shapes = {(r["rows"], r["cols"]) for r in insts}
    iops = {r["iop"] for r in insts}
    pxs = {r["px"] for r in insts}
    if len(shapes) > 1 or len(iops) > 1 or len(pxs) > 1:
        return {"coherent": False, "reason": "inconsistent_inplane_geometry"}

    insts_sorted = sorted(insts, key=lambda r: (r["pos"], r["inst"]))
    pos = np.array([r["pos"] for r in insts_sorted])
    diffs = np.diff(pos)
    num_dups = int(np.sum(diffs < 0.01))
    if num_dups > 0:
        return {"coherent": False, "reason": f"still_has_{num_dups}_duplicate_positions"}
    med_dz = float(np.median(diffs))
    max_dz = float(np.max(diffs))
    if med_dz > 0 and max_dz > 1.5 * med_dz and max_dz >= 15.0:
        return {"coherent": False, "reason": f"large_gap_{max_dz:.1f}mm"}
    return {
        "coherent": True,
        "n_slices": len(insts_sorted),
        "med_dz_mm": round(med_dz, 3),
        "max_dz_mm": round(max_dz, 3),
        "z_span_mm": round(float(pos[-1] - pos[0]), 2),
        "files": [r["file"] for r in insts_sorted],
    }


def investigate_23_repeated_pos(
    geom_df: pd.DataFrame,
    v2_df: pd.DataFrame,
    pindex: dict,
    smap: dict,
    rev_anon: dict,
    panels_dir: Path,
) -> List[Dict[str, Any]]:
    """Inspect per-instance metadata for the 23 repeated-position series and attempt coherent stack splitting."""
    rep_rows = geom_df[geom_df["disposition_reason"].str.startswith("duplicate_positions")]
    results = []
    panels_dir.mkdir(parents=True, exist_ok=True)

    for _, r in rep_rows.iterrows():
        ap = r["anon_pid"]
        v_idx = int(r["vol_idx"])
        pid = rev_anon[ap]
        v_entry = pindex[pid]["volumes"][v_idx - 1]
        sid = v_entry["series_id"]
        raw_dir = CM_ROOT / smap[sid]["path"]
        files = get_sorted_dicom_files(raw_dir, sid)

        insts = []
        normal = None
        for f in files:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            ipp = ds.get("ImagePositionPatient", None)
            iop = ds.get("ImageOrientationPatient", None)
            if normal is None and iop is not None and len(iop) == 6:
                rv, cv = np.array(iop[:3], float), np.array(iop[3:], float)
                cr = np.cross(rv, cv)
                if np.linalg.norm(cr) > 1e-6:
                    normal = cr / np.linalg.norm(cr)
            pos = float(np.dot(np.array(ipp, float), normal)) if (ipp is not None and normal is not None) else 0.0
            insts.append({
                "file": f,
                "pos": pos,
                "inst": int(ds.get("InstanceNumber", 0) or 0),
                "acq": str(ds.get("AcquisitionNumber", "")),
                "acq_time": str(ds.get("AcquisitionTime", ""))[:6],  # HHMMSS
                "temp_pos": str(ds.get("TemporalPositionIdentifier", "")),
                "kernel": str(ds.get("ConvolutionKernel", "")),
                "thick": str(ds.get("SliceThickness", "")),
                "img_type": str(ds.get("ImageType", "")),
                "rows": int(ds.Rows),
                "cols": int(ds.Columns),
                "iop": tuple(round(float(x), 3) for x in iop) if iop is not None else None,
                "px": tuple(round(float(x), 4) for x in ds.PixelSpacing) if "PixelSpacing" in ds else None,
                "slope": float(ds.get("RescaleSlope", 1.0)),
                "intercept": float(ds.get("RescaleIntercept", 0.0)),
            })

        # Try natural metadata grouping keys (never odd/even or first-at-pos):
        # 1. (acq, kernel, thick), 2. (acq, temp_pos), 3. (acq,)
        candidate_keys = [
            ("acq+kernel+thick", lambda x: (x["acq"], x["kernel"], x["thick"])),
            ("acq+temp_pos", lambda x: (x["acq"], x["temp_pos"])),
            ("acq_only", lambda x: (x["acq"],)),
            ("acq_time_only", lambda x: (x["acq_time"],)),
        ]
        resolved_stacks = None
        split_key_used = None
        for kname, kfn in candidate_keys:
            groups = defaultdict(list)
            for x in insts:
                groups[kfn(x)].append(x)
            if len(groups) > 1:
                coh_list = []
                for gk, ginsts in sorted(groups.items()):
                    chk = _check_stack_coherence(ginsts)
                    if chk["coherent"]:
                        coh_list.append((gk, chk))
                if coh_list:
                    resolved_stacks = coh_list
                    split_key_used = kname
                    break

        if resolved_stacks:
            # Frozen outcome-blinded preference: largest z_span_mm, then most slices, then lowest group key
            resolved_stacks.sort(key=lambda item: (-item[1]["z_span_mm"], -item[1]["n_slices"], str(item[0])))
            chosen_gk, chosen_info = resolved_stacks[0]
            disposition = "repaired_stack"
            reason = f"split_by_{split_key_used}_into_{len(resolved_stacks)}_coherent_stacks; selected={chosen_gk} ({chosen_info['n_slices']} slices, z={chosen_info['z_span_mm']}mm)"
            chosen_files = chosen_info["files"]

            # Save side-by-side contact sheet of competing stacks if >=2 stacks
            if len(resolved_stacks) >= 2:
                fig, axes = plt.subplots(1, min(3, len(resolved_stacks)), figsize=(9, 3.2))
                if len(resolved_stacks) == 2:
                    axes = list(axes)
                for ax, (gk, cinfo) in zip(axes, resolved_stacks[:3]):
                    mid_f = cinfo["files"][len(cinfo["files"]) // 2]
                    ds_m = pydicom.dcmread(mid_f)
                    hu = ds_m.pixel_array.astype(np.float32) * float(ds_m.get("RescaleSlope", 1.0)) + float(ds_m.get("RescaleIntercept", 0.0))
                    ax.imshow(np.clip((hu + 135.0) / 350.0, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
                    ax.set_title(f"Stack {gk}\n{cinfo['n_slices']}sl, z={cinfo['z_span_mm']}mm", fontsize=8)
                    ax.axis("off")
                fig.suptitle(f"{ap} vol{v_idx} competing coherent stacks ({split_key_used})", fontsize=9)
                fig.tight_layout()
                fig.savefig(panels_dir / f"{ap}_vol{v_idx}_stacks.png", dpi=110)
                plt.close(fig)
        else:
            disposition = "unresolved"
            # Summarize why metadata could not separate repeated positions
            n_acq = len({x["acq"] for x in insts})
            n_kern = len({x["kernel"] for x in insts})
            reason = f"cannot_split_by_metadata (unique_acq={n_acq}, unique_kernel={n_kern}, dups={r['num_dups']})"
            chosen_files = None

        results.append({
            "anon_pid": ap,
            "vol_idx": v_idx,
            "fold": int(r["fold"]),
            "num_dups": int(r["num_dups"]),
            "unique_acq": len({x["acq"] for x in insts}),
            "unique_acq_time": len({x["acq_time"] for x in insts}),
            "unique_kernel": len({x["kernel"] for x in insts}),
            "unique_thick": len({x["thick"] for x in insts}),
            "split_key_used": split_key_used,
            "num_coherent_stacks": len(resolved_stacks) if resolved_stacks else 0,
            "disposition": disposition,
            "reason": reason,
            "chosen_files": chosen_files,
        })
    return results


def investigate_3_large_gaps(
    pindex: dict,
    manifest: dict,
    meta_df: pd.DataFrame,
    v2_df: pd.DataFrame,
    rev_anon: dict,
    panels_dir: Path,
) -> List[Dict[str, Any]]:
    """Investigate P002 vol 1, P064 vol 2, P071 vol 1 in complete manifest + local download completeness."""
    meta_by_sid = meta_df.set_index("Series UID").to_dict(orient="index")
    targets = [("P002", 1), ("P064", 2), ("P071", 1)]
    out = []
    for ap, v_idx in targets:
        pid = rev_anon[ap]
        v_entry = pindex[pid]["volumes"][v_idx - 1]
        sid = v_entry["series_id"]
        st_id = v_entry["study_id"]
        local_files = get_sorted_dicom_files(CM_ROOT / [s["path"] for s in manifest["series"] if s["series_id"] == sid][0], sid)
        expected_imgs = int(meta_by_sid.get(sid, {}).get("Number of Images", -1))

        # Search complete manifest for any other CT series in the SAME study
        same_study_series = [
            {
                "series_desc": s.get("series_description", ""),
                "num_instances": s.get("num_instances", 0),
                "orientation": s.get("orientation", []),
            }
            for s in manifest["series"]
            if s["patient_id"] == pid and s["study_id"] == st_id and s["modality"] == "CT"
        ]
        # Check if patient has another eligible series in v2
        other_ret = v2_df[(v2_df["anon_pid"] == ap) & (v2_df["included"] == True) & (v2_df["vol_idx"] != v_idx)]

        # Plot pre-gap and post-gap slice panel
        pos_list = []
        normal = None
        for f in local_files:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            ipp, iop = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient")
            if normal is None and iop is not None and len(iop) == 6:
                rv, cv = np.array(iop[:3], float), np.array(iop[3:], float)
                normal = np.cross(rv, cv) / np.linalg.norm(np.cross(rv, cv))
            pos_list.append((float(np.dot(np.array(ipp, float), normal)), f))
        pos_list.sort(key=lambda x: x[0])
        diffs = np.diff([x[0] for x in pos_list])
        gap_i = int(np.argmax(diffs))
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.3))
        for ax, idx_s, lbl in [(axes[0], gap_i, f"Pre-gap z={pos_list[gap_i][0]:.1f}mm"), (axes[1], gap_i + 1, f"Post-gap z={pos_list[gap_i+1][0]:.1f}mm")]:
            dsm = pydicom.dcmread(pos_list[idx_s][1])
            hu = dsm.pixel_array.astype(np.float32) * float(dsm.get("RescaleSlope", 1.0)) + float(dsm.get("RescaleIntercept", 0.0))
            ax.imshow(np.clip((hu + 135.0) / 350.0, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(lbl, fontsize=8.5)
            ax.axis("off")
        fig.suptitle(f"{ap} vol{v_idx}: max_gap={diffs[gap_i]:.1f}mm", fontsize=9)
        fig.tight_layout()
        fig.savefig(panels_dir / f"{ap}_vol{v_idx}_gap.png", dpi=110)
        plt.close(fig)

        out.append({
            "anon_pid": ap,
            "vol_idx": v_idx,
            "local_files_count": len(local_files),
            "metadata_num_images": expected_imgs,
            "local_download_matches_metadata": len(local_files) == expected_imgs,
            "same_study_ct_series_in_manifest": same_study_series,
            "other_retained_eligible_series_count": int(len(other_ret)),
            "disposition": "unresolved",
        })
    return out


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase10b"
    panels_dir = out_dir / "stage1c_panels"
    repaired_dir = out_dir / "repaired_tensors"
    repaired_dir.mkdir(parents=True, exist_ok=True)

    v2_df = pd.read_csv(out_dir / "selection_manifest_v2.csv")
    geom_df = pd.read_csv(out_dir / "retained_geometry_review.csv")
    pindex = json.loads((CM_ROOT / "data/processed/patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data/manifests/manifest_v1.json").read_text())
    meta_df = pd.read_csv(CM_ROOT / "DATA/metadata.csv")
    smap = {s["series_id"]: s for s in manifest["series"]}

    elig_pids = sorted([pid for pid, info in pindex.items() if info.get("label_v2") is not None])
    anon_map = {pid: f"P{i+1:03d}" for i, pid in enumerate(elig_pids)}
    rev_anon = {v: k for k, v in anon_map.items()}

    # 1. Reconcile v2 patient counts
    reconcile = _reconcile_v2_patients(v2_df)

    # 2. Investigate 23 repeated-position series
    rep23 = investigate_23_repeated_pos(geom_df, v2_df, pindex, smap, rev_anon, panels_dir)

    # 3. Investigate 3 large-gap series
    gaps3 = investigate_3_large_gaps(pindex, manifest, meta_df, v2_df, rev_anon, panels_dir)

    # 4. Blinded anatomy check on 14 chest/lung exclusions (measure lung-air HU<-500 fraction) & 18 2-series pairs
    chest_excl = v2_df[v2_df["exclusion_reason"].isin(["excluded_role_chest_std", "excluded_role_lung_window"])]
    chest_anatomy = []
    for _, r in chest_excl.iterrows():
        pid = rev_anon[r["anon_pid"]]
        v_entry = pindex[pid]["volumes"][int(r["vol_idx"]) - 1]
        pt = torch.load(CM_ROOT / v_entry["cached_path"], map_location="cpu", weights_only=False)["volume"].squeeze().numpy()
        air_frac = float(np.mean(pt < 0.05))
        chest_anatomy.append({
            "anon_pid": r["anon_pid"], "vol_idx": int(r["vol_idx"]),
            "role_tag": r["role_tag"], "series_desc": r["series_desc"],
            "cropped_low_intensity_frac": round(air_frac, 4),
        })

    # 5. Build selection_manifest_v3.csv and regenerate matched P0/P1 for repaired stacks
    rep_map = {(x["anon_pid"], x["vol_idx"]): x for x in rep23}
    gap_set = {(x["anon_pid"], x["vol_idx"]) for x in gaps3}

    v3_df = v2_df.copy()
    v3_df["stage1c_status"] = "excluded"
    v3_df["stage1c_evidence"] = v3_df["exclusion_reason"].fillna("")
    v3_df["training_ready"] = False
    v3_df["repaired_tensor_path"] = ""

    for idx, row in v3_df.iterrows():
        if not bool(row["included"]):
            continue
        k = (row["anon_pid"], int(row["vol_idx"]))
        if k in gap_set:
            v3_df.at[idx, "stage1c_status"] = "unresolved"
            v3_df.at[idx, "stage1c_evidence"] = "large_internal_gap_inside_P0"
            v3_df.at[idx, "training_ready"] = False
        elif k in rep_map:
            info = rep_map[k]
            v3_df.at[idx, "stage1c_status"] = info["disposition"]
            v3_df.at[idx, "stage1c_evidence"] = info["reason"]
            if info["disposition"] == "repaired_stack" and info["chosen_files"]:
                v3_df.at[idx, "training_ready"] = True
                # Regenerate matched P0 from repaired stack (never overwrite Cancer-Mamba .pt!)
                reader = sitk.ImageSeriesReader()
                reader.SetFileNames(info["chosen_files"])
                img = reader.Execute()
                p0_np, sp = standardize_volume(img, target_shape=(80, 80, 80), resampling_mode="mode_a", roi_mode="full_volume")
                out_pt = repaired_dir / f"{row['anon_pid']}_vol{int(row['vol_idx']):02d}_p0.pt"
                torch.save({"volume": torch.from_numpy(p0_np).unsqueeze(0).float(), "spacing": sp, "n_source_slices": len(info["chosen_files"])}, out_pt)
                v3_df.at[idx, "repaired_tensor_path"] = str(out_pt.relative_to(REPO_ROOT))
            else:
                v3_df.at[idx, "training_ready"] = False
        else:
            v3_df.at[idx, "stage1c_status"] = "keep_as_is"
            v3_df.at[idx, "stage1c_evidence"] = "contiguous_abdominopelvic_soft_tissue"
            v3_df.at[idx, "training_ready"] = True

    v3_df.to_csv(out_dir / "selection_manifest_v3.csv", index=False)

    # Save unresolved review sheet (no outcomes/errors/folds/identifying text)
    unres_df = v3_df[v3_df["stage1c_status"] == "unresolved"][["anon_pid", "vol_idx", "role_tag", "series_desc", "n_slices", "stage1c_evidence"]]
    unres_df.to_csv(out_dir / "stage1c_review_sheet.csv", index=False)

    # Summarize v3 counts
    tr_ready = v3_df[v3_df["training_ready"] == True]
    pat_v3 = v3_df.groupby("anon_pid").agg(
        fold=("fold", "first"),
        n_ready=("training_ready", "sum"),
        n_unres=("stage1c_status", lambda s: int((s == "unresolved").sum())),
    ).reset_index()
    pat_v3["label_v2"] = pat_v3["anon_pid"].map(lambda ap: int(pindex[rev_anon[ap]]["label_v2"]))

    v3_fold_stats = []
    for f in range(5):
        va_p = pat_v3[(pat_v3["fold"] == f) & (pat_v3["n_ready"] > 0)]
        tr_p = pat_v3[(pat_v3["fold"] != f) & (pat_v3["n_ready"] > 0)]
        tr_v = tr_ready[tr_ready["fold"] != f].copy()
        tr_v["label_v2"] = tr_v["anon_pid"].map(lambda ap: int(pindex[rev_anon[ap]]["label_v2"]))
        v3_fold_stats.append({
            "fold": f,
            "val_ready_patients": int(len(va_p)),
            "val_pos": int(va_p["label_v2"].sum()),
            "val_neg": int((va_p["label_v2"] == 0).sum()),
            "train_ready_patients": int(len(tr_p)),
            "train_ready_vols": int(len(tr_v)),
            "patient_weighted_pos_prev": round(float(tr_p["label_v2"].mean()), 4),
            "volume_weighted_pos_prev": round(float(tr_v["label_v2"].mean()), 4),
        })

    out = {
        "v2_reconciliation": reconcile,
        "rep23_dispositions": dict(Counter(x["disposition"] for x in rep23)),
        "rep23_details": [{k: v for k, v in x.items() if k != "chosen_files"} for x in rep23],
        "large_gaps_3": gaps3,
        "chest_anatomy_check": chest_anatomy,
        "v3_candidate_series": int(v3_df["included"].sum()),
        "v3_training_ready_series": int(len(tr_ready)),
        "v3_unresolved_series": int((v3_df["stage1c_status"] == "unresolved").sum()),
        "v3_patient_ready_counts_0_1_2": {str(k): int(v) for k, v in sorted(Counter(pat_v3["n_ready"]).items())},
        "v3_patients_lost": int((pat_v3["n_ready"] == 0).sum()),
        "v3_fold_stats": v3_fold_stats,
        "b00_b01_b10_b11_distinct": any(pat_v3["n_ready"] > 1),
    }
    (out_dir / "phase10b_stage1c_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rep23_details", "chest_anatomy_check")}, indent=2))


if __name__ == "__main__":
    main()

