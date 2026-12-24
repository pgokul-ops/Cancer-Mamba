#!/usr/bin/env python3
"""Phase 10B Stage 2 Preflight:
  1. Verify 23 repaired stacks (candidate count, selected stack, rule, instance manifest SHA-256).
  2. Inspect 15 retained 2-series pairs (distinct acquisitions/contrast phases vs alt reconstructions).
  3. Build matched P0 and P1 (body-bbox largest-CC, aspect-preserving 80^3) tensors locally.
  4. Freeze runs/phase10b/frozen_v3_training_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
import torch
from scipy.ndimage import label as cc_label

REPO_ROOT = Path(__file__).resolve().parents[2]
CM_ROOT = Path("/home/gokul-p/Project/Cancer-Mamba")
for p in (str(REPO_ROOT), str(CM_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocessing.dicom import get_sorted_dicom_files
from preprocessing.resampling import crop_or_pad_3d, resample_image_sitk, standardize_volume


def build_p1_from_sitk(image: sitk.Image, target_shape: int = 80, air_threshold: float = -500.0) -> Dict[str, Any]:
    """
    Build P1: largest connected component body bounding box (excludes isolated table/noise),
    isotropic aspect-preserving resampling to fit inside 80^3, HU [-135, 215] -> [0, 1], zero-padded.
    """
    arr_hu = sitk.GetArrayFromImage(image)  # (Z, Y, X)
    orig_sp = image.GetSpacing()            # (X, Y, Z)
    mask = arr_hu > air_threshold
    labeled, n_comp = cc_label(mask)
    if n_comp > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        largest_lbl = int(np.argmax(sizes)) + 1
        body_mask = labeled == largest_lbl
        removed_isolated_voxels = int(np.sum(mask) - np.sum(body_mask))
    else:
        body_mask = mask
        removed_isolated_voxels = 0

    if np.any(body_mask):
        zs = np.where(body_mask.any(axis=(1, 2)))[0]
        ys = np.where(body_mask.any(axis=(0, 2)))[0]
        xs = np.where(body_mask.any(axis=(0, 1)))[0]
        z0, z1 = max(0, int(zs[0]) - 2), min(arr_hu.shape[0], int(zs[-1]) + 3)
        y0, y1 = max(0, int(ys[0]) - 2), min(arr_hu.shape[1], int(ys[-1]) + 3)
        x0, x1 = max(0, int(xs[0]) - 2), min(arr_hu.shape[2], int(xs[-1]) + 3)
        cropped_img = sitk.RegionOfInterest(image, [x1 - x0, y1 - y0, z1 - z0], [x0, y0, z0])
    else:
        cropped_img = image

    c_sz = cropped_img.GetSize()
    bbox_mm = [c_sz[i] * orig_sp[i] for i in range(3)]
    eff_iso = max(bbox_mm) / float(target_shape)
    resampled = resample_image_sitk(
        cropped_img, target_spacing=(eff_iso, eff_iso, eff_iso), default_value=-1024.0, interpolator=sitk.sitkLinear
    )
    res_hu = sitk.GetArrayFromImage(resampled)
    fg_retained_after_resamp = float(np.mean(res_hu > air_threshold))

    clipped = np.clip(res_hu, -135.0, 215.0).astype(np.float32)
    norm = (clipped + 135.0) / 350.0
    final_np = crop_or_pad_3d(norm, target_shape=(target_shape, target_shape, target_shape), pad_val=0.0)
    pad_frac = float(np.mean(final_np == 0.0))

    return {
        "volume": torch.from_numpy(final_np).unsqueeze(0).float(),
        "eff_iso_mm": round(float(eff_iso), 3),
        "removed_isolated_voxels": removed_isolated_voxels,
        "fg_frac_after_resamp": round(fg_retained_after_resamp, 4),
        "pad_frac_80cube": round(pad_frac, 4),
    }


def _select_repaired_files(raw_dir: Path, sid: str) -> Dict[str, Any]:
    """Reproduce Stage 1C outcome-blinded coherent stack selection."""
    files = get_sorted_dicom_files(raw_dir, sid)
    insts = []
    normal = None
    for f in files:
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        ipp, iop = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient")
        if normal is None and iop is not None and len(iop) == 6:
            rv, cv = np.array(iop[:3], float), np.array(iop[3:], float)
            normal = np.cross(rv, cv) / np.linalg.norm(np.cross(rv, cv))
        pos = float(np.dot(np.array(ipp, float), normal)) if (ipp is not None and normal is not None) else 0.0
        insts.append({
            "file": f, "pos": pos, "inst": int(ds.get("InstanceNumber", 0) or 0),
            "acq": str(ds.get("AcquisitionNumber", "")),
            "acq_time": str(ds.get("AcquisitionTime", ""))[:6],
            "temp_pos": str(ds.get("TemporalPositionIdentifier", "")),
            "kernel": str(ds.get("ConvolutionKernel", "")),
            "thick": str(ds.get("SliceThickness", "")),
            "sop": str(ds.get("SOPInstanceUID", "")),
        })

    for kname, kfn in [
        ("acq+kernel+thick", lambda x: (x["acq"], x["kernel"], x["thick"])),
        ("acq+temp_pos", lambda x: (x["acq"], x["temp_pos"])),
        ("acq_only", lambda x: (x["acq"],)),
        ("acq_time_only", lambda x: (x["acq_time"],)),
    ]:
        groups = defaultdict(list)
        for x in insts:
            groups[kfn(x)].append(x)
        if len(groups) > 1:
            coh = []
            for gk, ginsts in sorted(groups.items()):
                if len(ginsts) < 10:
                    continue
                gs = sorted(ginsts, key=lambda r: (r["pos"], r["inst"]))
                pos = np.array([r["pos"] for r in gs])
                diffs = np.diff(pos)
                if np.sum(diffs < 0.01) > 0:
                    continue
                med_dz = float(np.median(diffs))
                if med_dz > 0 and np.max(diffs) > 1.5 * med_dz and np.max(diffs) >= 15.0:
                    continue
                coh.append((gk, round(float(pos[-1] - pos[0]), 2), gs))
            if coh:
                coh.sort(key=lambda item: (-item[1], -len(item[2]), str(item[0])))
                sel_gk, sel_z, sel_gs = coh[0]
                return {
                    "num_candidate_stacks": len(coh),
                    "selected_stack": str(sel_gk),
                    "selection_rule": f"{kname}: largest z_span, then most slices",
                    "files": [r["file"] for r in sel_gs],
                    "sops_hash": hashlib.sha256("|".join(r["sop"] for r in sel_gs).encode()).hexdigest(),
                }
    raise RuntimeError(f"Could not reproduce stack split for {sid}")


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "phase10b"
    p0_dir = out_dir / "p0_tensors"
    p1_dir = out_dir / "p1_tensors"
    p0_dir.mkdir(parents=True, exist_ok=True)
    p1_dir.mkdir(parents=True, exist_ok=True)

    v3_df = pd.read_csv(out_dir / "selection_manifest_v3.csv")
    ready_df = v3_df[v3_df["training_ready"] == True].copy()
    pindex = json.loads((CM_ROOT / "data/processed/patient_index.json").read_text())
    manifest = json.loads((CM_ROOT / "data/manifests/manifest_v1.json").read_text())
    smap = {s["series_id"]: s for s in manifest["series"]}

    elig_pids = sorted([pid for pid, info in pindex.items() if info.get("label_v2") is not None])
    anon_map = {pid: f"P{i+1:03d}" for i, pid in enumerate(elig_pids)}
    rev_anon = {v: k for k, v in anon_map.items()}

    repaired_records = []
    p1_qa_rows = []
    frozen_entries = []

    for _, row in ready_df.iterrows():
        ap = row["anon_pid"]
        v_idx = int(row["vol_idx"])
        pid = rev_anon[ap]
        pinfo = pindex[pid]
        v_entry = pinfo["volumes"][v_idx - 1]
        sid = v_entry["series_id"]
        raw_dir = CM_ROOT / smap[sid]["path"]
        status = row["stage1c_status"]

        if status == "repaired_stack":
            sel = _select_repaired_files(raw_dir, sid)
            files = sel["files"]
            repaired_records.append({
                "anon_pid": ap, "vol_idx": v_idx,
                "num_candidate_stacks": sel["num_candidate_stacks"],
                "selected_stack": sel["selected_stack"],
                "selection_rule": sel["selection_rule"],
                "source_instance_manifest_hash": sel["sops_hash"],
            })
        else:
            files = get_sorted_dicom_files(raw_dir, sid)
            sel = {
                "sops_hash": hashlib.sha256("|".join(Path(f).name for f in files).encode()).hexdigest()
            }

        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(files)
        img = reader.Execute()

        # P0
        p0_np, p0_sp = standardize_volume(img, target_shape=(80, 80, 80), resampling_mode="mode_a", roi_mode="full_volume")
        p0_t = torch.from_numpy(p0_np).unsqueeze(0).float()
        hist_pt = torch.load(CM_ROOT / v_entry["cached_path"], map_location="cpu", weights_only=False)["volume"].float()
        diff_vs_hist = float((p0_t - hist_pt).abs().max())
        mae_vs_hist = float((p0_t - hist_pt).abs().mean())
        if status == "keep_as_is":
            assert diff_vs_hist < 1e-6, f"Unchanged P0 mismatch for {ap} vol{v_idx}: {diff_vs_hist}"

        # P1 from exact same sitk Image (same selected instances in same physical order)
        p1_res = build_p1_from_sitk(img, target_shape=80)

        p0_path = p0_dir / f"{ap}_vol{v_idx:02d}.pt"
        p1_path = p1_dir / f"{ap}_vol{v_idx:02d}.pt"
        torch.save({"volume": p0_t, "spacing": p0_sp}, p0_path)
        torch.save({"volume": p1_res["volume"], "eff_iso_mm": p1_res["eff_iso_mm"]}, p1_path)

        p1_qa_rows.append({
            "anon_pid": ap, "vol_idx": v_idx, "status": status,
            "mae_vs_hist_p0": round(mae_vs_hist, 5),
            "eff_iso_mm": p1_res["eff_iso_mm"],
            "removed_isolated_voxels": p1_res["removed_isolated_voxels"],
            "fg_frac_after_resamp": p1_res["fg_frac_after_resamp"],
            "pad_frac_80cube": p1_res["pad_frac_80cube"],
        })

        frozen_entries.append({
            "anon_pid": ap,
            "patient_id": pid,
            "volume_id": f"{ap}_vol{v_idx:02d}",
            "fold": int(pinfo["fold"]),
            "label": int(pinfo["label_v2"]),
            "role_tag": row["role_tag"],
            "stage1c_status": status,
            "p0_rel_path": str(p0_path.relative_to(REPO_ROOT)),
            "p1_rel_path": str(p1_path.relative_to(REPO_ROOT)),
            "source_instance_hash": sel["sops_hash"],
        })

    # Inspect the 15 retained 2-series pairs
    pair_details = []
    for ap, grp in ready_df.groupby("anon_pid"):
        if len(grp) == 2:
            pid = rev_anon[ap]
            infos = []
            for _, gr in grp.iterrows():
                ve = pindex[pid]["volumes"][int(gr["vol_idx"]) - 1]
                fs = get_sorted_dicom_files(CM_ROOT / smap[ve["series_id"]]["path"], ve["series_id"])
                ds0 = pydicom.dcmread(fs[0], stop_before_pixels=True)
                infos.append({
                    "vol_idx": int(gr["vol_idx"]),
                    "role": gr["role_tag"],
                    "acq": str(ds0.get("AcquisitionNumber", "")),
                    "acq_time": str(ds0.get("AcquisitionTime", ""))[:6],
                    "kernel": str(ds0.get("ConvolutionKernel", "")),
                    "contrast": str(ds0.get("ContrastBolusAgent", "")),
                    "n_slices": int(gr["n_slices"]),
                })
            pair_details.append({"anon_pid": ap, "pair": infos})

    manifest_obj = {
        "cohort_description": "earliest-available imaging (v3 training-ready, 87 series / 72 patients; NOT verified pretreatment CT)",
        "excluded_unresolved": ["P002_vol01", "P064_vol02", "P071_vol01"],
        "n_patients": 72,
        "n_series": len(frozen_entries),
        "repaired_23": repaired_records,
        "retained_15_pairs": pair_details,
        "entries": frozen_entries,
    }
    m_bytes = json.dumps(manifest_obj, indent=2).encode()
    m_hash = hashlib.sha256(m_bytes).hexdigest()
    manifest_obj["manifest_sha256"] = m_hash
    (out_dir / "frozen_v3_training_manifest.json").write_text(json.dumps(manifest_obj, indent=2))
    pd.DataFrame(p1_qa_rows).to_csv(out_dir / "p1_qa_summary.csv", index=False)

    qa_df = pd.DataFrame(p1_qa_rows)
    print(f"Frozen v3 manifest SHA256: {m_hash}")
    print(f"Total entries: {len(frozen_entries)}, Repaired: {len(repaired_records)}, Pairs: {len(pair_details)}")
    print(f"P1 eff_iso_mm median={qa_df['eff_iso_mm'].median():.3f} [{qa_df['eff_iso_mm'].min():.3f}, {qa_df['eff_iso_mm'].max():.3f}]")
    print(f"P1 fg_frac_after_resamp mean={qa_df['fg_frac_after_resamp'].mean():.4f}, pad_frac mean={qa_df['pad_frac_80cube'].mean():.4f}")
    print(f"Repaired P0 MAE vs historical min/max: [{qa_df[qa_df['status']=='repaired_stack']['mae_vs_hist_p0'].min():.5f}, {qa_df[qa_df['status']=='repaired_stack']['mae_vs_hist_p0'].max():.5f}]")


if __name__ == "__main__":
    main()

